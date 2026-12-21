package ijai;

import java.io.BufferedInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.security.MessageDigest;
import java.util.HexFormat;
import java.util.Locale;
import java.util.function.DoublePredicate;
import java.util.stream.Stream;
import java.util.zip.GZIPInputStream;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;

/**
 * Finds the library ONNX Runtime and installs the official release from GitHub (only when the user
 * asks for it). The archive must have the SHA-256 that is written here.
 */
final class RuntimeInstaller {

	static final String VERSION = "1.32.0";

	/** A release archive for a system. */
	record Archive(String system, String name, long size, String sha256) {

		URI uri() {
			return URI.create("https://github.com/microsoft/onnxruntime/releases/download/v" + VERSION + "/" + name);
		}
	}

	private static final Archive[] ARCHIVES = { //
			new Archive("mac-aarch64", "onnxruntime-osx-arm64-1.32.0.tgz", 38721388, "8ddca23f532b9d4fbb279ba9b08dab6c0ac94fdc9aec2eb44a1db7049216c043"),
			new Archive("linux-x64", "onnxruntime-linux-x64-1.32.0.tgz", 13425244, "bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503"),
			new Archive("linux-aarch64", "onnxruntime-linux-aarch64-1.32.0.tgz", 11167120, "81a46251dd90da4122f4b9ceb4433f836fbc79ee1eddffca7c09033af81a1939"),
			new Archive("windows-x64", "onnxruntime-win-x64-1.32.0.zip", 96945131, "aaa1d04fcf86bd31e84b90bc0cbde80e632bd0720dcc5d8ba05c4fe45c09d127"),
			new Archive("windows-aarch64", "onnxruntime-win-arm64-1.32.0.zip", 97544700, "5eacf4eb3bee0cc99e280ddef563c90c561de61b1e08809fe648922326e3ce50")};

	private RuntimeInstaller() {
	}

	static String system() {
		String os = System.getProperty("os.name").toLowerCase(Locale.ROOT), arch = System.getProperty("os.arch").toLowerCase(Locale.ROOT);
		return (os.contains("mac") ? "mac" : os.contains("win") ? "windows" : "linux") + "-" + (arch.equals("aarch64") || arch.equals("arm64") ? "aarch64" : "x64");
	}

	/** The archive for this system, or null. */
	static Archive archive() {
		for(Archive a : ARCHIVES)
			if(a.system.equals(system()))
				return a;
		return null;
	}

	static Path folder() {
		return Path.of(System.getProperty("user.home"), ".swtimagej", "onnxruntime", VERSION);
	}

	/** The library in a folder (the one that install has written), or null. */
	static Path find(Path dir) throws IOException {
		if(!Files.isDirectory(dir))
			return null;
		try (Stream<Path> s = Files.list(dir)) {
			return s.filter(p -> isLibrary(p.getFileName().toString())).sorted().findFirst().orElse(null);
		}
	}

	private static boolean isLibrary(String n) {
		return n.equals("onnxruntime.dll") || n.matches("libonnxruntime(\\.[\\d.]+)?\\.dylib") || n.matches("libonnxruntime\\.so(\\.[\\d.]+)?");
	}

	/**
	 * Downloads the archive, checks it and writes the library to the folder.
	 *
	 * @param progress
	 *            gets 0 - 1, false: cancel
	 * @return the library, or null if cancelled
	 */
	static Path install(URI uri, long size, String sha256, Path dir, DoublePredicate progress) throws IOException, InterruptedException {
		Files.createDirectories(dir);
		Path file = Files.createTempFile(dir, "download", ".tmp");
		try {
			if(!download(uri, size, sha256, file, progress))
				return null;
			try (InputStream in = new BufferedInputStream(Files.newInputStream(file), 1 << 16)) {
				if(uri.getPath().endsWith(".zip"))
					unzip(in, dir);
				else
					untar(new GZIPInputStream(in, 1 << 16), dir);
			}
		} finally {
			Files.deleteIfExists(file);
		}
		Path library = find(dir);
		if(library == null)
			throw new IOException("No library in " + uri);
		return library;
	}

	/** Downloads a file and tests its checksum (SHA-256 or SHA-1); false: cancelled. */
	static boolean download(URI uri, long size, String checksum, Path file, DoublePredicate progress) throws IOException, InterruptedException {
		MessageDigest digest;
		try {
			digest = MessageDigest.getInstance(checksum != null && checksum.length() == 40 ? "SHA-1" : "SHA-256");
		} catch(java.security.NoSuchAlgorithmException e) {
			throw new IOException(e);
		}
		long sum = 0;
		try (HttpClient client = HttpClient.newBuilder().followRedirects(HttpClient.Redirect.NORMAL).build()) {
			HttpResponse<InputStream> r = client.send(HttpRequest.newBuilder(uri).build(), HttpResponse.BodyHandlers.ofInputStream());
			try (InputStream in = r.body(); OutputStream out = Files.newOutputStream(file)) {
				if(r.statusCode() != 200)
					throw new IOException("The server answered " + r.statusCode() + " for " + uri);
				byte[] b = new byte[1 << 16];
				for(int n; (n = in.read(b)) >= 0;) {
					out.write(b, 0, n);
					digest.update(b, 0, n);
					sum += n;
					if(sum > size)
						throw new IOException("The file is larger than expected: " + uri);
					if(!progress.test((double)sum / size))
						return false;
				}
			}
		}
		if(sum != size)
			throw new IOException("The file is incomplete (" + sum + " of " + size + " bytes): " + uri);
		String hex = HexFormat.of().formatHex(digest.digest());
		if(checksum != null && !hex.equals(checksum))
			throw new IOException("The downloaded file is not the expected one (checksum " + hex + "), it was deleted");
		return true;
	}

	/* The libraries and the licences; only the last part of the name is used */
	private static String wanted(String name) {
		String[] p = name.split("/");
		String n = p[p.length - 1];
		if(p.length == 3 && p[1].equals("lib") && (n.endsWith(".dll") || isLibrary(n) || n.matches("lib[\\w.]+\\.(so|dylib)[\\d.]*")))
			return n;
		return p.length == 2 && (n.equals("LICENSE") || n.equals("ThirdPartyNotices.txt")) ? n : null;
	}

	private static void unzip(InputStream in, Path dir) throws IOException {
		ZipInputStream z = new ZipInputStream(in);
		for(ZipEntry e; (e = z.getNextEntry()) != null;) {
			String n = e.isDirectory() ? null : wanted(e.getName());
			if(n != null)
				Files.copy(z, dir.resolve(n), StandardCopyOption.REPLACE_EXISTING);
		}
	}

	/* A tar archive: 512 bytes with the name, size and type before each file */
	private static void untar(InputStream in, Path dir) throws IOException {
		byte[] h = new byte[512];
		boolean library = false;
		while(in.readNBytes(h, 0, 512) == 512 && h[0] != 0) {
			String name = text(h, 0, 100), prefix = text(h, 257, 5).equals("ustar") && h[262] == 0 ? text(h, 345, 155) : "";
			long size;
			try {
				size = Long.parseLong(text(h, 124, 12).strip(), 8);
			} catch(NumberFormatException e) {
				throw new IOException("Not a tar archive");
			}
			String n = h[156] == '0' || h[156] == 0 ? wanted(prefix.isEmpty() ? name : prefix + "/" + name) : null;
			/* The library is there twice (with and without the version) */
			if(n != null && isLibrary(n)) {
				if(library)
					n = null;
				library = true;
			}
			long left = size;
			if(n != null)
				try (OutputStream out = Files.newOutputStream(dir.resolve(n))) {
					byte[] b = new byte[1 << 16];
					while(left > 0) {
						int k = in.read(b, 0, (int)Math.min(b.length, left));
						if(k < 0)
							throw new IOException("The archive is incomplete");
						out.write(b, 0, k);
						left -= k;
					}
				}
			in.skipNBytes(left + (512 - size % 512) % 512);
		}
	}

	private static String text(byte[] b, int from, int length) {
		int n = 0;
		while(n < length && b[from + n] != 0)
			n++;
		return new String(b, from, n, StandardCharsets.UTF_8);
	}
}
