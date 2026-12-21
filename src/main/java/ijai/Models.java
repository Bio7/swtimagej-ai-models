package ijai;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import ij.Prefs;

/*
 * The models that the dialogs offer by name: the files and folders that were used or added, as long as they exist.
 * The name is that of the file, or of its folder if the file has a general name (model.onnx, encoder.onnx ...).
 */
final class Models {

	static final String KEY_LIST = "ai.models";
	private static final String SEPARATOR = "|";

	private Models() {
	}

	/* The models that exist, the last used first */
	static List<Path> list() {
		List<Path> list = new ArrayList<>();
		for(String s : Prefs.get(KEY_LIST, "").split("\\" + SEPARATOR)) {
			if(s.isBlank())
				continue;
			try {
				Path p = Path.of(s.strip());
				if(Files.exists(p) && !list.contains(p))
					list.add(p);
			} catch(RuntimeException e) {
				// not a path on this system
			}
		}
		return list;
	}

	/* Puts a model at the top of the list */
	static void use(Path model) {
		if(model == null || model.toString().isBlank())
			return;
		Path p = model.toAbsolutePath().normalize();
		List<Path> list = list();
		list.remove(p);
		list.add(0, p);
		save(list);
	}

	/* Adds a model at the end of the list if it is not in it (the manager: models downloaded before) */
	static void add(Path model) {
		Path p = model.toAbsolutePath().normalize();
		List<Path> list = list();
		if(!list.contains(p) && java.nio.file.Files.exists(p)) {
			list.add(p);
			save(list);
		}
	}

	static void remove(Path model) {
		List<Path> list = list();
		list.remove(model);
		save(list);
	}

	private static void save(List<Path> list) {
		StringBuilder b = new StringBuilder();
		for(Path p : list.subList(0, Math.min(list.size(), 40)))
			b.append(b.length() > 0 ? SEPARATOR : "").append(p);
		Prefs.set(KEY_LIST, b.toString());
	}

	/* The models by their names; equal names get the name of the folder above */
	static Map<String, Path> named(List<Path> models) {
		Map<String, Path> named = new LinkedHashMap<>();
		for(Path p : models) {
			String n = name(p);
			if(named.containsKey(n) && p.getParent() != null && p.getParent().getParent() != null)
				n = n + " (" + p.getParent().getParent().getFileName() + ")";
			for(int i = 2; named.containsKey(n); i++)
				n = name(p) + " (" + i + ")";
			named.put(n, p);
		}
		return named;
	}

	static String name(Path p) {
		Path f = p.getFileName();
		if(f == null)
			return p.toString();
		String n = f.toString();
		if(Files.isDirectory(p))
			return n;
		int dot = n.lastIndexOf('.');
		String base = dot > 0 ? n.substring(0, dot) : n;
		boolean general = base.matches("(?i)model|weights|encoder|decoder|vision_encoder|mask_decoder|rdf|bioimageio|torchscript|model_quantized|.*\\.bioimageio");
		Path parent = p.getParent();
		if(general && parent != null && parent.getFileName() != null) {
			String dir = parent.getFileName().toString();
			/* SAM exports keep their graphs in a folder onnx, packages of bioimage.io on Hugging Face in a folder package */
			if(dir.matches("(?i)onnx|package|model|models|weights") && parent.getParent() != null && parent.getParent().getFileName() != null)
				dir = parent.getParent().getFileName().toString();
			return dir;
		}
		return base;
	}

	/* The path of a model given by its name or its path (macros), or null */
	static Path find(String nameOrPath, Map<String, Path> named) {
		if(nameOrPath == null || nameOrPath.isBlank())
			return null;
		Path p = named.get(nameOrPath.strip());
		if(p != null)
			return p;
		try {
			p = Path.of(nameOrPath.strip());
			return Files.exists(p) ? p : null;
		} catch(RuntimeException e) {
			return null;
		}
	}
}
