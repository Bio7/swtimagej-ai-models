package ijai;

import java.io.IOException;
import java.io.InputStream;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.security.MessageDigest;
import java.time.Duration;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.function.DoublePredicate;
import java.util.regex.Pattern;

import ij.Prefs;
import ijai.core.Yaml;

/*
 * The model stores: JSON files that list models with their files, sizes and SHA-256 checksums. The store of this
 * plugin is bundled (ijai/models.json); users can add their own (https or a file on this computer). A model is
 * downloaded into ~/.swtimagej/ai-models/<id>; a file that is already there with the same checksum is not loaded
 * again. Only the files of the store are ever deleted.
 *
 * {"name": "...", "description": "...", "models": [{"id": "folder-name", "name": "...", "type": "sam|sam-video|onnx|torch|example",
 *   "description": "...", "licence": "...", "homepage": "https://...", "url": "https://host/path/{path}",
 *   "model": "file to use (empty: the folder)", "sample": "an image of the files (optional)",
 *   "files": [{"path": "a/b.onnx", "size": 123, "sha256": "..."}]}]}
 */
final class ModelStore {

	static final String KEY_STORES = "ai.stores", KEY_BUILT_IN = "ai.stores.builtin", KEY_ZOO = "ai.stores.bioimageio";
	static final String BUILT_IN = "built in";
	/* The sections of the manager, in this order */
	static final List<String> TYPES = List.of("sam", "sam-video", "onnx", "torch", "example");
	private static final Pattern ID = Pattern.compile("[A-Za-z0-9][A-Za-z0-9._-]{0,99}");
	private static final Pattern SHA256 = Pattern.compile("[0-9a-f]{64}");
	private static final int MAX_STORE = 4 << 20;

	static String typeTitle(String type) {
		return switch(type) {
			case "sam" -> "Segment Anything: objects in images";
			case "sam-video" -> "Segment Anything with memory: through the stack";
			case "onnx" -> "ONNX models";
			case "torch" -> "PyTorch models (TorchScript)";
			default -> "Examples (simulated images)";
		};
	}

	/* Where the models of a type are used */
	static String usedIn(String type) {
		return switch(type) {
			case "sam" -> "Plugins > AI Models > Segment Anything > Segment Object at Selection... and Segment All Objects...,\n  Segment Anything Tool, and Run AI Model... on a folder of images";
			case "sam-video" -> "Plugins > AI Models > Segment Anything > Segment Through Stack...";
			case "torch" -> "Plugins > AI Models > Run AI Model... (needs PyTorch: Plugins > AI Models > Setup > PyTorch...)";
			default -> "Plugins > AI Models > Run AI Model...";
		};
	}

	/* size -1, sha256 null: not known yet (bioimage.io: read before the download; without a checksum only the size is
	   checked); source: the name on the server if it is another one */
	record File(String path, long size, String sha256, String source) {

		File(String path, long size, String sha256) {
			this(path, size, sha256, null);
		}
	}

	/* listing: where the sizes of the files are read before the download (bioimage.io), else null */
	record Entry(String id, String name, String type, String description, String licence, String homepage, String url, String model, String sample, List<File> files, String store, String origin,
			String listing) {

		Entry(String id, String name, String type, String description, String licence, String homepage, String url, String model, String sample, List<File> files, String store, String origin) {
			this(id, name, type, description, licence, homepage, url, model, sample, files, store, origin, null);
		}

		/* -1 if not known yet */
		long size() {
			long s = 0;
			for(File f : files) {
				if(f.size < 0)
					return -1;
				s += f.size;
			}
			return s;
		}

		boolean sizesKnown() {
			return size() >= 0;
		}

		URI uri(File f) {
			String p = encode(f.source != null ? f.source : f.path);
			return URI.create(url.contains("{path}") ? url.replace("{path}", p) : url + (url.endsWith("/") ? "" : "/") + p);
		}

		String host() {
			try {
				return URI.create(url.replace("{path}", "x")).getHost();
			} catch(IllegalArgumentException e) {
				return url;
			}
		}

		Path dir() {
			return root().resolve(id);
		}

		/* The file or folder that the dialogs use */
		Path modelPath() {
			return model.isEmpty() ? dir() : dir().resolve(model);
		}
	}

	/* A store; problem: why it could not be read (then it has no entries, or those of the cached copy) */
	record Store(String name, String description, String origin, List<Entry> entries, String problem) {

		boolean builtIn() {
			return origin.equals(BUILT_IN);
		}
	}

	enum State {
		NOT_DOWNLOADED, INCOMPLETE, DOWNLOADED
	}

	private ModelStore() {
	}

	static Path root() {
		return Path.of(System.getProperty("user.home"), ".swtimagej", "ai-models");
	}

	/* ---- the stores of the user ---- */

	static List<String> userStores() {
		List<String> l = new ArrayList<>();
		for(String s : Prefs.get(KEY_STORES, "").split("\n"))
			if(!s.isBlank())
				l.add(s.strip());
		return l;
	}

	static boolean builtInShown() {
		return Prefs.get(KEY_BUILT_IN, true);
	}

	static boolean zooShown() {
		return Prefs.get(KEY_ZOO, true);
	}

	static void save(boolean builtIn, boolean zoo, List<String> stores) {
		Prefs.set(KEY_BUILT_IN, builtIn);
		Prefs.set(KEY_ZOO, zoo);
		Prefs.set(KEY_STORES, String.join("\n", stores));
	}

	static List<Store> load() {
		return load(true);
	}

	/*
	 * The stores: the one of this plugin, the bioimage.io model zoo, those of the user. A store that cannot be read is
	 * listed with its problem. fresh: read the stores of the network again, else a copy of the last 24 hours is used.
	 */
	static List<Store> load(boolean fresh) {
		List<Store> stores = new ArrayList<>();
		Set<String> ids = new HashSet<>();
		if(builtInShown())
			try (InputStream in = ModelStore.class.getResourceAsStream("models.json")) {
				stores.add(parse(new String(in.readAllBytes(), StandardCharsets.UTF_8), BUILT_IN, ids));
			} catch(IOException | RuntimeException e) {
				stores.add(new Store("AI Models", "", BUILT_IN, List.of(), String.valueOf(e.getMessage())));
			}
		if(zooShown()) {
			String[] problem = {null};
			String text = text(ModelZoo.LIST, fresh, problem);
			Store s = null;
			if(text != null)
				try {
					s = ModelZoo.parse(text, ids, stores);
				} catch(IOException | RuntimeException e) {
					problem[0] = (problem[0] == null ? "" : problem[0] + "; ") + e.getMessage();
				}
			stores.add(s == null ? new Store(ModelZoo.NAME, "", ModelZoo.ORIGIN, List.of(), problem[0])
					: problem[0] == null ? s : new Store(s.name, s.description, s.origin, s.entries, problem[0]));
		}
		for(String origin : userStores()) {
			String[] p = {null};
			String text = text(origin, fresh, p), problem = p[0];
			Store s = null;
			if(text != null)
				try {
					s = parse(text, origin, ids);
				} catch(IOException | RuntimeException e) {
					problem = (problem == null ? "" : problem + "; ") + e.getMessage();
				}
			if(s == null)
				s = new Store(origin, "", origin, List.of(), problem);
			else if(problem != null)
				s = new Store(s.name, s.description, origin, s.entries, s.problem == null ? problem : problem + "; " + s.problem);
			stores.add(s);
		}
		return stores;
	}

	/* The text of a store: the copy of the last 24 hours (not fresh), else read; if that fails the last copy (problem[0] says so) */
	private static String text(String origin, boolean fresh, String[] problem) {
		boolean remote = origin.regionMatches(true, 0, "https://", 0, 8);
		if(remote && !fresh)
			try {
				if(Files.getLastModifiedTime(cacheFile(origin)).toMillis() > System.currentTimeMillis() - 24 * 3600_000L)
					return Files.readString(cacheFile(origin));
			} catch(IOException e) {
				// read it
			}
		String text = null;
		try {
			text = read(origin);
			cache(origin, text);
		} catch(IOException | RuntimeException e) {
			problem[0] = e.getMessage();
			text = cached(origin);
			if(text != null)
				problem[0] += " (the copy of the last visit is shown)";
		} catch(InterruptedException e) {
			Thread.currentThread().interrupt();
			problem[0] = "interrupted";
		}
		return text;
	}

	static Entry find(List<Store> stores, String idOrName) {
		for(Store s : stores)
			for(Entry e : s.entries)
				if(e.id.equals(idOrName) || e.name.equalsIgnoreCase(idOrName))
					return e;
		return null;
	}

	/* An https URL or a file on this computer */
	static String read(String origin) throws IOException, InterruptedException {
		if(origin.regionMatches(true, 0, "https://", 0, 8)) {
			try (HttpClient c = HttpClient.newBuilder().followRedirects(HttpClient.Redirect.NORMAL).connectTimeout(Duration.ofSeconds(15)).build()) {
				HttpResponse<InputStream> r = c.send(HttpRequest.newBuilder(URI.create(origin)).timeout(Duration.ofSeconds(30)).build(), HttpResponse.BodyHandlers.ofInputStream());
				try (InputStream in = r.body()) {
					if(r.statusCode() != 200)
						throw new IOException("The server answered " + r.statusCode());
					byte[] b = in.readNBytes(MAX_STORE + 1);
					if(b.length > MAX_STORE)
						throw new IOException("The store is larger than 4 MB");
					return new String(b, StandardCharsets.UTF_8);
				}
			}
		}
		if(origin.regionMatches(true, 0, "http://", 0, 7))
			throw new IOException("Only https addresses are used (or files on this computer)");
		Path p = origin.regionMatches(true, 0, "file:", 0, 5) ? Path.of(URI.create(origin)) : Path.of(origin);
		if(Files.size(p) > MAX_STORE)
			throw new IOException("The store is larger than 4 MB");
		return Files.readString(p);
	}

	static Path cacheFile(String origin) {
		try {
			byte[] h = MessageDigest.getInstance("SHA-256").digest(origin.getBytes(StandardCharsets.UTF_8));
			return root().resolve(".stores").resolve(HexFormat.of().formatHex(h, 0, 8) + ".json");
		} catch(java.security.NoSuchAlgorithmException e) {
			throw new IllegalStateException(e);
		}
	}

	private static void cache(String origin, String text) {
		try {
			Files.createDirectories(cacheFile(origin).getParent());
			Files.writeString(cacheFile(origin), text);
		} catch(IOException e) {
			// without a copy for later
		}
	}

	private static String cached(String origin) {
		try {
			return Files.readString(cacheFile(origin));
		} catch(IOException e) {
			return null;
		}
	}

	/* Reads and checks a store; ids: the ids of the stores before (a later model with the same id is left out) */
	static Store parse(String text, String origin, Set<String> ids) throws IOException {
		if(!(Yaml.parse(text) instanceof Map<?, ?> m))
			throw new IOException("Not a model store (a JSON object with \"models\")");
		String name = text(m.get("name"), origin);
		Store store = new Store(name, text(m.get("description"), ""), origin, new ArrayList<>(), null);
		List<String> problems = new ArrayList<>();
		if(!(m.get("models") instanceof List<?> models))
			throw new IOException("The store has no \"models\"");
		for(Object o : models) {
			try {
				Entry e = entry(o, name, origin);
				if(!ids.add(e.id.toLowerCase(Locale.ROOT)))
					problems.add(e.id + ": a model with this id is already in another store");
				else
					store.entries.add(e);
			} catch(IOException | RuntimeException x) {
				problems.add(x.getMessage());
			}
		}
		return problems.isEmpty() ? store : new Store(name, store.description, origin, store.entries, String.join("; ", problems));
	}

	private static Entry entry(Object o, String store, String origin) throws IOException {
		if(!(o instanceof Map<?, ?> m))
			throw new IOException("A model is not a JSON object");
		String id = text(m.get("id"), "");
		if(!ID.matcher(id).matches())
			throw new IOException("Invalid id \"" + id + "\" (letters, digits, . _ -)");
		String type = text(m.get("type"), "onnx").toLowerCase(Locale.ROOT);
		if(!TYPES.contains(type))
			throw new IOException(id + ": unknown type \"" + type + "\" (" + String.join(", ", TYPES) + ")");
		String url = text(m.get("url"), "");
		if(!url.regionMatches(true, 0, "https://", 0, 8))
			throw new IOException(id + ": the url must start with https://");
		URI.create(url.replace("{path}", "x"));
		if(!(m.get("files") instanceof List<?> fl) || fl.isEmpty())
			throw new IOException(id + ": no files");
		Map<String, File> files = new LinkedHashMap<>();
		for(Object f : fl) {
			if(!(f instanceof Map<?, ?> fm))
				throw new IOException(id + ": a file is not a JSON object");
			String path = text(fm.get("path"), "");
			if(!validPath(path))
				throw new IOException(id + ": invalid file path \"" + path + "\"");
			long size = fm.get("size") instanceof Double d && d > 0 && d == Math.rint(d) ? d.longValue() : -1;
			String sha = text(fm.get("sha256"), "").toLowerCase(Locale.ROOT);
			if(size < 0 || !SHA256.matcher(sha).matches())
				throw new IOException(id + ": " + path + " needs \"size\" and \"sha256\"");
			if(files.put(path, new File(path, size, sha)) != null)
				throw new IOException(id + ": " + path + " is listed twice");
		}
		String model = text(m.get("model"), ""), sample = text(m.get("sample"), "");
		if(!model.isEmpty() && !files.containsKey(model))
			throw new IOException(id + ": the model " + model + " is not one of the files");
		if(!sample.isEmpty() && !files.containsKey(sample))
			throw new IOException(id + ": the sample " + sample + " is not one of the files");
		return new Entry(id, text(m.get("name"), id), type, text(m.get("description"), ""), text(m.get("licence"), text(m.get("license"), "")),
				text(m.get("homepage"), ""), url, model, sample, List.copyOf(files.values()), store, origin);
	}

	/* A relative path inside the folder of the model */
	static boolean validPath(String path) {
		try {
			return !(path.isEmpty() || path.startsWith("/") || path.contains("\\") || path.contains(":") || path.endsWith(".part") || Path.of(path).isAbsolute()
					|| !Path.of("x").resolve(path).normalize().startsWith(Path.of("x")) || Path.of(path).normalize().toString().isEmpty());
		} catch(RuntimeException e) {
			return false;
		}
	}

	static String text(Object o, String otherwise) {
		return o instanceof String s && !s.isBlank() ? s.strip() : o instanceof Double d ? (d == Math.rint(d) ? String.valueOf(d.longValue()) : String.valueOf(d)) : otherwise;
	}

	static String encode(String path) {
		StringBuilder b = new StringBuilder();
		for(byte c : path.getBytes(StandardCharsets.UTF_8)) {
			int u = c & 0xff;
			if(u >= 'a' && u <= 'z' || u >= 'A' && u <= 'Z' || u >= '0' && u <= '9' || "-._~/".indexOf(u) >= 0)
				b.append((char)u);
			else
				b.append('%').append(HexFormat.of().withUpperCase().toHexDigits((byte)u));
		}
		return b.toString();
	}

	/* ---- the files ---- */

	/* By the sizes of the files (fast); the checksums are tested when downloading */
	static State state(Entry e) {
		int there = 0;
		boolean any = false;
		for(File f : e.files) {
			Path p = e.dir().resolve(f.path);
			try {
				if(Files.isRegularFile(p)) {
					any = true;
					if(f.size < 0 || Files.size(p) == f.size)
						there++;
				}
			} catch(IOException x) {
				// as missing
			}
		}
		return there == e.files.size() ? State.DOWNLOADED : any ? State.INCOMPLETE : State.NOT_DOWNLOADED;
	}

	/**
	 * Downloads the files that are missing or different into the folder of the entry.
	 *
	 * @param progress
	 *            gets 0 - 1 for all files, false: cancel
	 * @return the folder, or null if cancelled
	 */
	static Path download(Entry e, DoublePredicate progress) throws IOException, InterruptedException {
		if(!e.sizesKnown())
			throw new IOException("The sizes of the files are not known yet");
		Path dir = e.dir();
		long total = Math.max(1, e.size()), done = 0;
		for(File f : e.files) {
			Path target = dir.resolve(f.path).normalize();
			if(!target.startsWith(dir))
				throw new IOException("Invalid path in the store: " + f.path);
			if(!matches(target, f)) {
				Files.createDirectories(target.getParent());
				Path part = target.resolveSibling(target.getFileName() + ".part");
				long before = done;
				try {
					if(!RuntimeInstaller.download(e.uri(f), f.size, f.sha256, part, p -> progress.test((before + p * f.size) / total)))
						return null;
					Files.move(part, target, StandardCopyOption.REPLACE_EXISTING);
				} finally {
					Files.deleteIfExists(part);
				}
			}
			done += f.size;
			if(!progress.test((double)done / total))
				return null;
		}
		return dir;
	}

	/* Deletes the files of the store (nothing else) and the folders that are then empty */
	static void delete(Entry e) throws IOException {
		Path dir = e.dir();
		for(File f : e.files) {
			Path p = dir.resolve(f.path).normalize();
			if(p.startsWith(dir)) {
				Files.deleteIfExists(p);
				Files.deleteIfExists(p.resolveSibling(p.getFileName() + ".part"));
				for(Path d = p.getParent(); d != null && d.startsWith(dir); d = d.getParent())
					try (var s = Files.list(d)) {
						if(s.findAny().isPresent())
							break;
						Files.delete(d);
					} catch(java.nio.file.NoSuchFileException x) {
						// already gone
					}
			}
		}
	}

	static boolean matches(Path p, File f) throws IOException {
		if(!Files.isRegularFile(p) || Files.size(p) != f.size)
			return false;
		if(f.sha256 == null)
			return true;
		try (InputStream in = Files.newInputStream(p)) {
			MessageDigest d = MessageDigest.getInstance("SHA-256");
			byte[] b = new byte[1 << 16];
			for(int n; (n = in.read(b)) >= 0;)
				d.update(b, 0, n);
			return HexFormat.of().formatHex(d.digest()).equals(f.sha256);
		} catch(java.security.NoSuchAlgorithmException x) {
			throw new IOException(x);
		}
	}

	static String mb(long bytes) {
		if(bytes < 0)
			return "size known at the download";
		return bytes < 1_000_000 ? Math.max(1, Math.round(bytes / 1e3)) + " kB" : Math.round(bytes / 1e6) + " MB";
	}
}
