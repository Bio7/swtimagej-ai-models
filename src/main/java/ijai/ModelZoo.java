package ijai;

import java.io.IOException;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

import ijai.core.ModelSpec;
import ijai.core.Yaml;

/*
 * The bioimage.io model zoo as a store: the models of the collection that this plugin can run. A model is offered if
 * it has ONNX or TorchScript weights with a SHA-256, the plugin reads its description (one input ...) and the output
 * is an image (it has an x axis). The files: the description (saved as bioimageio.yaml), the weights (ONNX if there are some, else TorchScript)
 * and a sample image (tif, png) if there is one, all of the last version. The sizes are read from the list of the
 * files of the model before the download; the description and the sample are checked with their SHA-256 if
 * bioimage.io gives one, else by their size.
 */
final class ModelZoo {

	static final String NAME = "bioimage.io", ORIGIN = "bioimage.io model zoo";
	private static final String ARTIFACTS = "https://hypha.aicell.io/bioimage-io/artifacts/";
	static final String LIST = ARTIFACTS + "bioimage.io/children?limit=1000&filters=%7B%22type%22%3A%22model%22%7D";
	private static final String DESCRIPTION = "bioimageio.yaml";

	private ModelZoo() {
	}

	/* The store of the collection; ids: of the stores before (a model with the same homepage as one of them is left out) */
	static ModelStore.Store parse(String text, Set<String> ids, List<ModelStore.Store> before) throws IOException {
		if(!(Yaml.parse(text) instanceof List<?> items))
			throw new IOException("Not the list of the bioimage.io models");
		Set<String> pages = new HashSet<>();
		for(ModelStore.Store s : before)
			for(ModelStore.Entry e : s.entries())
				pages.add(e.homepage());
		List<ModelStore.Entry> entries = new ArrayList<>();
		int all = 0, weights = 0;
		for(Object o : items) {
			if(!(o instanceof Map<?, ?> item) || !(item.get("manifest") instanceof Map<?, ?> m))
				continue;
			all++;
			ModelStore.Entry e;
			try {
				e = entry(item, m);
			} catch(RuntimeException x) {
				continue; // a description that the plugin cannot read
			}
			if(e == null)
				continue;
			weights++;
			if(pages.contains(e.homepage()) || !ids.add(e.id().toLowerCase(Locale.ROOT)))
				continue;
			entries.add(e);
		}
		entries.sort(Comparator.comparing(e -> e.name().toLowerCase(Locale.ROOT)));
		String d = "The models of bioimage.io that this plugin can run: " + weights + " of " + all
				+ " (ONNX or TorchScript weights with a checksum, a description that the plugin reads). Not every one was tested with the plugin; please cite their authors.";
		return new ModelStore.Store(NAME, d, ORIGIN, entries, null);
	}

	/* A model of the collection, null if the plugin cannot run it */
	private static ModelStore.Entry entry(Map<?, ?> item, Map<?, ?> m) {
		String alias = ModelStore.text(item.get("alias"), "");
		if(!alias.matches("[a-z0-9][a-z0-9-]{0,80}"))
			return null;
		String version = null;
		if(item.get("versions") instanceof List<?> vs)
			for(Object v : vs)
				if(v instanceof Map<?, ?> vm && vm.get("version") instanceof String s)
					version = s;
		if(version == null || !version.matches("[A-Za-z0-9._-]+"))
			return null;
		Map<?, ?> w = map(m.get("weights"));
		Map<?, ?> onnx = map(w.get("onnx")), torch = map(w.get("torchscript"));
		boolean useOnnx = usable(onnx);
		Map<?, ?> chosen = useOnnx ? onnx : usable(torch) ? torch : null;
		if(chosen == null)
			return null;
		ModelSpec spec = ModelSpec.ofBioimage(m); // throws if the plugin cannot run it
		if(spec.outputAxes == null || !spec.outputAxes.contains("x"))
			return null; // e.g. a class or a vector for the whole image: no image as result
		Map<?, ?> sums = map(m.get("file_sha256"));
		List<ModelStore.File> files = new ArrayList<>();
		String remote = sums.containsKey(DESCRIPTION) ? DESCRIPTION : sums.containsKey("rdf.yaml") ? "rdf.yaml" : null;
		files.add(new ModelStore.File(DESCRIPTION, -1, remote == null ? null : sha(sums.get(remote)), remote));
		String weightsFile = ModelStore.text(chosen.get("source"), "");
		files.add(new ModelStore.File(weightsFile, -1, sha(chosen.get("sha256"))));
		String sample = sample(m);
		if(sample != null && !sample.equals(weightsFile) && !sample.equals(DESCRIPTION)) {
			Object sum = sums.get(sample);
			if(sum == null && m.get("inputs") instanceof List<?> in && !in.isEmpty() && map(in.get(0)).get("sample_tensor") instanceof Map<?, ?> st)
				sum = st.get("sha256");
			files.add(new ModelStore.File(sample, -1, sha(sum)));
		} else
			sample = null;
		String name = ModelStore.text(m.get("name"), alias);
		StringBuilder d = new StringBuilder(ModelStore.text(m.get("description"), spec.description == null ? "" : spec.description));
		List<String> authors = new ArrayList<>();
		if(m.get("authors") instanceof List<?> al)
			for(Object a : al)
				if(map(a).get("name") instanceof String n)
					authors.add(n);
		if(!authors.isEmpty())
			d.append(d.isEmpty() ? "" : " ").append("Authors: ").append(String.join(", ", authors)).append('.');
		if(m.get("tags") instanceof List<?> tags && !tags.isEmpty()) {
			List<String> t = new ArrayList<>();
			for(Object x : tags)
				if(x instanceof String s)
					t.add(s);
			d.append(" Tags: ").append(String.join(", ", t)).append('.');
		}
		String files0 = ARTIFACTS + alias + "/files/";
		return new ModelStore.Entry("bioimageio-" + alias, name, useOnnx ? "onnx" : "torch", d.toString(), ModelStore.text(m.get("license"), ""), "https://bioimage.io/#/artifacts/" + alias,
				files0 + "{path}?version=" + version, DESCRIPTION, sample == null ? "" : sample, files, NAME, ORIGIN, files0 + "?version=" + version);
	}

	private static boolean usable(Map<?, ?> weights) {
		String source = ModelStore.text(weights.get("source"), "");
		return !source.isEmpty() && ModelStore.validPath(source) && sha(weights.get("sha256")) != null;
	}

	/* A sample image that SWTImageJ opens: the sample tensor (format 0.5) or the first sample input (0.4) */
	private static String sample(Map<?, ?> m) {
		String s = null;
		if(m.get("inputs") instanceof List<?> in && !in.isEmpty() && map(in.get(0)).get("sample_tensor") instanceof Map<?, ?> st)
			s = ModelStore.text(st.get("source"), null);
		if(s == null && m.get("sample_inputs") instanceof List<?> si && !si.isEmpty() && si.get(0) instanceof String x)
			s = x;
		return s != null && s.toLowerCase(Locale.ROOT).matches(".*\\.(tif|tiff|png)") && ModelStore.validPath(s) ? s : null;
	}

	private static String sha(Object o) {
		return o instanceof String s && s.toLowerCase(Locale.ROOT).matches("[0-9a-f]{64}") ? s.toLowerCase(Locale.ROOT) : null;
	}

	private static Map<?, ?> map(Object o) {
		return o instanceof Map<?, ?> m ? m : Map.of();
	}

	/* The entry with the sizes of its files (and the name of its description on the server), read from bioimage.io */
	static ModelStore.Entry resolve(ModelStore.Entry e) throws IOException, InterruptedException {
		if(e.listing() == null || e.sizesKnown())
			return e;
		Map<String, Long> sizes = new HashMap<>();
		Set<String> folders = new HashSet<>();
		for(ModelStore.File f : e.files()) {
			String path = f.source() != null ? f.source() : f.path();
			int slash = path.lastIndexOf('/');
			folders.add(slash < 0 ? "" : path.substring(0, slash + 1));
		}
		for(String folder : folders) {
			String url = e.listing().replace("/files/?", "/files/" + ModelStore.encode(folder) + "?");
			if(!(Yaml.parse(ModelStore.read(url)) instanceof List<?> list))
				throw new IOException("bioimage.io did not list the files of " + e.name());
			for(Object o : list)
				if(o instanceof Map<?, ?> f && f.get("name") instanceof String n && f.get("size") instanceof Double d)
					sizes.put(folder + n, d.longValue());
		}
		List<ModelStore.File> files = new ArrayList<>();
		for(ModelStore.File f : e.files()) {
			String source = f.source();
			if(f.path().equals(DESCRIPTION) && source == null)
				source = sizes.containsKey(DESCRIPTION) ? DESCRIPTION : sizes.containsKey("rdf.yaml") ? "rdf.yaml" : null;
			String name = source != null ? source : f.path();
			Long size = sizes.get(name);
			if(size == null)
				throw new IOException(e.name() + ": bioimage.io has no file " + name);
			files.add(new ModelStore.File(f.path(), size, f.sha256(), source));
		}
		return new ModelStore.Entry(e.id(), e.name(), e.type(), e.description(), e.licence(), e.homepage(), e.url(), e.model(), e.sample(), files, e.store(), e.origin(), e.listing());
	}
}
