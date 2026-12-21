package ijai.core;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * What has to be known to use a model: the order of its axes, how the input is scaled, the size of the
 * tiles and what its output means. From
 * <ul>
 * <li>a JSON file beside the model ({@code name.json} for {@code name.onnx}, or {@code model.json}),</li>
 * <li>the description of a bioimage.io model (bioimageio.yaml, rdf.yaml),</li>
 * <li>or guessed from the shapes of the model (see {@link #guess}).</li>
 * </ul>
 * The steps of the preprocessing have the names of bioimage.io.
 */
public final class ModelSpec {

	/** The meaning of the output. */
	public enum Output {

		/** A class for each pixel or point of a signal: scores per class (the largest wins), or class numbers. */
		CLASSES("classes"),
		/** Objects as star-convex polygons: the probability and the distances to the edge (StarDist). */
		STARDIST("stardist"),
		/** Objects as boxes, with or without masks: detection and segmentation models of the YOLO family. */
		YOLO("yolo"),
		/** Objects as boxes: YOLOX. */
		YOLOX("yolox"),
		/** Objects as boxes: RT-DETR and models with the same output. */
		RTDETR("rtdetr"),
		/** One value per pixel: objects are the connected pixels above a threshold. */
		PROBABILITY("probability"),
		/** The borders of objects and (or not) the objects: separate objects that may touch each other. */
		BOUNDARIES("boundaries"),
		/** The numbers as they are (e.g. denoising, regression). */
		MAP("map");

		public final String id;

		Output(String id) {
			this.id = id;
		}

		/** True for models which give a list of boxes. */
		public boolean isDetector() {
			return this == YOLO || this == YOLOX || this == RTDETR;
		}

		static Output of(String s) {
			for(Output o : values())
				if(o.id.equalsIgnoreCase(s))
					return o;
			throw new OnnxException("Unknown output type \"" + s + "\" (classes, stardist, yolo, yolox, rtdetr, probability, boundaries, map)");
		}
	}

	/** A step of the preprocessing: e.g. scale_range with min_percentile. */
	public static final class Step {

		public final String id;
		public final Map<String, Object> options;

		public Step(String id, Map<String, Object> options) {
			this.id = id;
			this.options = options;
		}

		double number(String key, double missing) {
			return options.get(key) instanceof Double d ? d : missing;
		}

		/* A number for each channel (one number: for all) */
		double number(String key, int channel, double missing) {
			Object o = options.get(key);
			if(o instanceof List<?> l && !l.isEmpty())
				o = l.get(Math.min(channel, l.size() - 1));
			return o instanceof Double d ? d : missing;
		}

		@Override
		public String toString() {
			return id + (options.isEmpty() ? "" : " " + options);
		}
	}

	public String name = "", description = "", license = "";
	/** The model file. */
	public Path file;
	/** The names of the input and output of the model (null: the first). */
	public String input, output;
	/** The axes: b (batch), c (channel), y, x; other letters have the size 1. 1D models: without y. */
	public String inputAxes, outputAxes;
	/** The number of channels of the input. */
	public int channels = 1;
	public List<Step> preprocessing = new ArrayList<>();
	/** Applied to the output: "softmax", "sigmoid" or "". */
	public String activation = "";
	public Output type = Output.MAP;
	/** The names and colours (RGB) of the classes; names may be fewer than the classes. */
	public List<String> classNames = new ArrayList<>();
	public List<Integer> classColors = new ArrayList<>();
	/** The number of the background class (not shown), or -1. */
	public int background = -1;
	/** STARDIST with stacks: the size of the objects in z, y, x relative to each other, as used for the training. */
	public double[] anisotropy = {1, 1, 1};
	/** The probability threshold of objects, the overlap allowed between StarDist objects. */
	public double threshold = 0.5, overlapThreshold = 0.4;
	/** BOUNDARIES: the channels of the output with the objects (-1: none) and their borders. */
	public int objects = 0, borders = 1;
	/** BOUNDARIES: two parts are separate if the gap in the border between them is narrower than this part of the smaller one (0: no gaps). */
	public double gap;
	/** The smallest object (pixels, or points of a signal). */
	public int minSize = 1;
	/** The sides of a tile must be at least minTile and a multiple of multiple; or fixed (0: any). */
	public int minTile = 1, multiple = 1, fixedWidth, fixedHeight;
	/** The tiles of large images and their overlap on each side. */
	public int tile = 1024, overlap = 64;
	/** The same for the slices of 3D models. */
	public int minDepth = 1, multipleDepth = 1, fixedDepth, tileDepth = 64, overlapDepth = 8;
	/** 3D models: the usual tile and overlap. */
	public static final int TILE_3D = 256, OVERLAP_3D = 32;
	/** The channels are blue, green, red (as of OpenCV). */
	public boolean bgr;
	/** Detection models: the whole image is scaled to the size of the model (else: tiles in full resolution). */
	public boolean fit = true;
	/** YOLO: the output has no duplicates any more and the corners of the boxes (set from the metadata). */
	boolean noDuplicates;
	/** MAP: the output is multiplied by it. */
	public double outputScale = 1;
	/** The size of a pixel in cm the model was trained with, 0: not known. */
	public double resolution;
	/** BOUNDARIES: the usual minSize. */
	public static final int SMALLEST = 20;
	/** BOUNDARIES with the borders alone: the usual gap and threshold. */
	public static final double GAP = 0.6, WALLS = 0.25;
	/** Where the description is from. */
	public String source = "";

	public boolean isSignal() {
		return inputAxes.indexOf('y') < 0;
	}

	/** True if the fixed mean and standard deviation of the first step are those of images with values from 0 to 1. */
	public boolean isFrom0To1() {
		if(preprocessing.isEmpty() || !preprocessing.get(0).id.equals("fixed_zero_mean_unit_variance"))
			return false;
		for(int c = 0; c < Math.max(1, channels); c++) {
			double mean = preprocessing.get(0).number("mean", c, 0), std = preprocessing.get(0).number("std", c, 1);
			if(mean <= 0 || mean >= 1 || std >= 1)
				return false;
		}
		return true;
	}

	/** True for models that use all slices of a stack together. */
	public boolean is3D() {
		return inputAxes != null && inputAxes.indexOf('z') >= 0;
	}

	/**
	 * Makes the tiles of a 3D model smaller if the computer has not enough memory for them; memory: of the computer in
	 * bytes. Only for tiles of the usual size, not for others in the description. True if they are smaller now.
	 */
	public boolean fitTiles(int width, int height, int depth, double memory) {
		if(!is3D() || tile != TILE_3D || fixedWidth > 0 || memory <= 0)
			return false;
		/* Measured with U-Nets: up to 10 KB for each voxel; a part of the memory is for the others */
		double voxels = memory * 0.65 / 10000;
		int step = Math.max(16, multiple), d = fixedDepth > 0 ? fixedDepth : Math.max(minDepth, Math.min(tileDepth, depth));
		int t = tile;
		while(t - step >= Math.max(64, minTile) && (double)Math.min(t, width) * Math.min(t, height) * d > voxels)
			t -= step;
		if(t == tile)
			return false;
		tile = t;
		overlap = Math.min(overlap, t / 4);
		return true;
	}

	public String getClassName(int i) {
		return i < classNames.size() ? classNames.get(i) : "class " + i;
	}

	private static final int[] COLORS = {0x1f77b4, 0xff7f0e, 0x2ca02c, 0xd62728, 0x9467bd, 0x8c564b, 0xe377c2, 0xbcbd22, 0x17becf, 0xaec7e8, 0xffbb78,
			0x98df8a, 0xff9896, 0xc5b0d5, 0xc49c94, 0xf7b6d2, 0xdbdb8d, 0x9edae5};

	/** The colour of a class (RGB). */
	public int getClassColor(int i) {
		return i < classColors.size() && classColors.get(i) != null ? classColors.get(i) : COLORS[i % COLORS.length];
	}

	/** Finds the description of a model: the file itself, or the one beside a model file; null if there is none. */
	public static Path findDescription(Path file) {
		String n = file.getFileName().toString();
		if(!Model.isModel(file))
			return file;
		Path dir = file.toAbsolutePath().getParent();
		for(String s : new String[]{n.substring(0, n.lastIndexOf('.')) + ".json", "model.json", "bioimageio.yaml", "rdf.yaml"}) {
			Path p = dir.resolve(s);
			if(Files.isRegularFile(p))
				return p;
		}
		return null;
	}

	/** Reads a description. */
	public static ModelSpec read(Path file) throws IOException {
		Object o = Yaml.parse(Files.readString(file));
		if(!(o instanceof Map<?, ?> m))
			throw new OnnxException("Not a description of a model: " + file);
		Path dir = file.toAbsolutePath().getParent();
		ModelSpec s = m.containsKey("weights") ? bioimage(m, dir) : json(m);
		s.file = dir.resolve(s.file).normalize();
		s.source = file.getFileName().toString();
		if(s.name.isEmpty())
			s.name = s.file.getFileName().toString().replaceFirst("\\.\\w+$", "");
		s.check();
		return s;
	}

	/**
	 * Reads a bioimage.io description given as a map (e.g. the manifest of the bioimage.io collection) and checks it as
	 * {@link #read} does: whether this plugin can run the model. The file of the weights stays relative.
	 */
	public static ModelSpec ofBioimage(Map<?, ?> m) {
		ModelSpec s = bioimage(m, Path.of(""));
		if(s.name.isEmpty())
			s.name = s.file.getFileName().toString().replaceFirst("\\.\\w+$", "");
		s.check();
		return s;
	}

	private void check() {
		if(type == Output.BOUNDARIES && (borders < 0 || objects == borders))
			throw new OnnxException("The output channel of the borders is missing in the description of the model");
		if(inputAxes != null && (!inputAxes.contains("x") || !inputAxes.matches("[a-z]+")))
			throw new OnnxException("The input axes \"" + inputAxes + "\" are not supported: they need an x, e.g. \"bcyx\", \"byxc\" or \"bcx\" (a signal)");
		if(is3D() && (isSignal() || type.isDetector()))
			throw new OnnxException("3D models (axes \"" + inputAxes + "\") of the type " + type.id + " are not supported");
		if(anisotropy.length != 3 || !(Math.min(anisotropy[0], Math.min(anisotropy[1], anisotropy[2])) > 0))
			throw new OnnxException("The anisotropy in the description of the model needs three values above 0 (z, y, x)");
		if(multiple < 1 || tile < 1 || overlap < 0 || multipleDepth < 1 || tileDepth < 1 || overlapDepth < 0)
			throw new OnnxException("Wrong tile sizes in the description of the model");
	}

	/* ---- the JSON format ---- */

	private static ModelSpec json(Map<?, ?> m) {
		ModelSpec s = new ModelSpec();
		s.name = text(m.get("name"), "");
		s.description = text(m.get("description"), "");
		s.license = text(m.get("license"), "");
		String model = text(m.get("model"), null);
		if(model == null)
			throw new OnnxException("The description has no \"model\" (the .onnx or .pt file)");
		s.file = Path.of(model);
		Map<?, ?> in = map(m.get("input")), out = map(m.get("output")), tiles = map(m.get("tiles"));
		s.input = text(in.get("name"), null);
		s.inputAxes = text(in.get("axes"), null);
		s.channels = (int)number(in.get("channels"), 0);
		s.preprocessing = steps(in.get("preprocessing"), "");
		s.output = text(out.get("name"), null);
		s.outputAxes = text(out.get("axes"), null);
		s.type = Output.of(text(out.get("type"), "map"));
		s.activation = text(out.get("activation"), "").toLowerCase(Locale.ROOT);
		if(!s.activation.isEmpty() && !s.activation.equals("softmax") && !s.activation.equals("sigmoid"))
			throw new OnnxException("Unknown activation \"" + s.activation + "\" (softmax, sigmoid)");
		if(s.type.isDetector())
			s.detector();
		s.bgr = in.get("bgr") instanceof Boolean b ? b : s.type == Output.YOLOX;
		s.threshold = number(out.get("threshold"), s.threshold);
		s.overlapThreshold = number(out.get("overlap_threshold"), s.overlapThreshold);
		if(out.get("anisotropy") != null)
			s.anisotropy = numbers(out.get("anisotropy"));
		s.minSize = (int)number(out.get("min_size"), s.type == Output.BOUNDARIES ? SMALLEST : 1);
		s.objects = (int)number(out.get("objects"), 0);
		s.borders = (int)number(out.get("borders"), 1);
		s.gap = number(out.get("gap"), s.objects < 0 ? GAP : 0);
		if(s.type == Output.BOUNDARIES && s.objects < 0)
			s.threshold = number(out.get("threshold"), WALLS);
		s.outputScale = number(out.get("scale"), 1);
		s.resolution = number(in.get("resolution"), 0);
		s.background = (int)number(out.get("background"), -1);
		if(out.get("classes") instanceof List<?> l)
			for(Object c : l) {
				Map<?, ?> cm = c instanceof Map<?, ?> x ? x : Map.of("name", String.valueOf(c));
				String n = text(cm.get("name"), "class " + s.classNames.size());
				if(s.background < 0 && n.equalsIgnoreCase("background"))
					s.background = s.classNames.size();
				s.classNames.add(n);
				s.classColors.add(color(text(cm.get("color"), null)));
			}
		s.minTile = (int)number(tiles.get("min"), 1);
		s.multiple = (int)number(tiles.get("multiple"), 1);
		s.tile = (int)number(tiles.get("size"), s.is3D() ? TILE_3D : s.tile);
		s.overlap = (int)number(tiles.get("overlap"), s.is3D() ? OVERLAP_3D : s.overlap);
		s.minDepth = (int)number(tiles.get("min_depth"), 1);
		s.multipleDepth = (int)number(tiles.get("multiple_depth"), 1);
		s.tileDepth = (int)number(tiles.get("depth"), s.tileDepth);
		s.overlapDepth = (int)number(tiles.get("overlap_depth"), s.overlapDepth);
		s.fit = tiles.get("fit") instanceof Boolean b ? b : s.type.isDetector();
		return s;
	}

	private static double[] numbers(Object o) {
		return o instanceof List<?> l ? l.stream().mapToDouble(v -> number(v, 0)).toArray() : new double[0];
	}

	private static Integer color(String c) {
		if(c == null)
			return null;
		if(!c.matches("#[0-9a-fA-F]{6}"))
			throw new OnnxException("A colour is written as \"#rrggbb\", not \"" + c + "\"");
		return Integer.parseInt(c.substring(1), 16);
	}

	/** The description as JSON, to be saved beside the model and edited. */
	public String toJson() {
		StringBuilder b = new StringBuilder("{\n");
		b.append("  \"name\": ").append(quote(name)).append(",\n");
		b.append("  \"description\": ").append(quote(description)).append(",\n");
		b.append("  \"license\": ").append(quote(license)).append(",\n");
		b.append("  \"model\": ").append(quote(file.getFileName().toString())).append(",\n");
		b.append("  \"input\": {\n    \"axes\": ").append(quote(inputAxes)).append(",\n    \"channels\": ").append(channels)
				.append(bgr || type == Output.YOLOX ? ",\n    \"bgr\": " + bgr : "")
				.append(resolution > 0 ? ",\n    \"resolution\": " + value(resolution) : "");
		if(input != null)
			b.append(",\n    \"name\": ").append(quote(input));
		b.append(",\n    \"preprocessing\": [");
		for(int i = 0; i < preprocessing.size(); i++) {
			Map<String, Object> step = new LinkedHashMap<>();
			step.put("id", preprocessing.get(i).id);
			step.putAll(preprocessing.get(i).options);
			b.append(i > 0 ? "," : "").append("\n      ").append(value(step));
		}
		b.append(preprocessing.isEmpty() ? "]" : "\n    ]").append("\n  },\n");
		b.append("  \"output\": {\n    \"type\": ").append(quote(type.id));
		if(output != null)
			b.append(",\n    \"name\": ").append(quote(output));
		if(outputAxes != null)
			b.append(",\n    \"axes\": ").append(quote(outputAxes));
		b.append(",\n    \"activation\": ").append(quote(activation));
		b.append(",\n    \"threshold\": ").append(value(threshold)).append(",\n    \"overlap_threshold\": ").append(value(overlapThreshold));
		b.append(",\n    \"min_size\": ").append(minSize).append(",\n    \"background\": ").append(background);
		if(type == Output.BOUNDARIES)
			b.append(",\n    \"objects\": ").append(objects).append(",\n    \"borders\": ").append(borders).append(",\n    \"gap\": ").append(value(gap));
		if(type == Output.STARDIST && is3D())
			b.append(",\n    \"anisotropy\": [").append(value(anisotropy[0])).append(", ").append(value(anisotropy[1])).append(", ").append(value(anisotropy[2])).append("]");
		if(outputScale != 1)
			b.append(",\n    \"scale\": ").append(value(outputScale));
		b.append(",\n    \"classes\": [");
		for(int i = 0; i < classNames.size(); i++)
			b.append(i > 0 ? "," : "").append("\n      { \"name\": ").append(quote(classNames.get(i))).append(", \"color\": \"")
					.append(String.format("#%06x", getClassColor(i))).append("\" }");
		b.append(classNames.isEmpty() ? "]" : "\n    ]").append("\n  },\n");
		b.append("  \"tiles\": { \"size\": ").append(tile).append(", \"overlap\": ").append(overlap).append(", \"multiple\": ").append(multiple)
				.append(", \"min\": ").append(minTile)
				.append(is3D() ? ", \"depth\": " + tileDepth + ", \"overlap_depth\": " + overlapDepth + ", \"multiple_depth\": " + multipleDepth + ", \"min_depth\": " + minDepth : "")
				.append(type.isDetector() ? ", \"fit\": " + fit : "").append(" }\n}\n");
		return b.toString();
	}

	private static String value(Object o) {
		if(o instanceof Map<?, ?> m) {
			StringBuilder b = new StringBuilder("{ ");
			for(Map.Entry<?, ?> e : m.entrySet())
				b.append(b.length() > 2 ? ", " : "").append(quote(String.valueOf(e.getKey()))).append(": ").append(value(e.getValue()));
			return b.append(" }").toString();
		}
		if(o instanceof List<?> l) {
			StringBuilder b = new StringBuilder("[");
			for(Object e : l)
				b.append(b.length() > 1 ? ", " : "").append(value(e));
			return b.append("]").toString();
		}
		if(o instanceof Double d)
			return d == Math.rint(d) && Math.abs(d) < 1e15 ? String.valueOf(d.longValue()) : d.toString();
		return o instanceof String s ? quote(s) : String.valueOf(o);
	}

	private static String quote(String s) {
		StringBuilder b = new StringBuilder("\"");
		for(char c : (s == null ? "" : s).toCharArray())
			if(c == '"' || c == '\\')
				b.append('\\').append(c);
			else if(c < 32)
				b.append(c == '\n' ? "\\n" : " ");
			else
				b.append(c);
		return b.append('"').toString();
	}

	/* ---- bioimage.io ---- */

	private static ModelSpec bioimage(Map<?, ?> m, Path dir) {
		ModelSpec s = new ModelSpec();
		s.name = text(m.get("name"), "");
		s.description = text(m.get("description"), "");
		s.license = text(m.get("license"), "");
		Map<?, ?> weights = map(m.get("weights"));
		String onnx = weights(weights, "onnx"), torch = weights(weights, "torchscript");
		if(onnx == null && torch == null)
			throw new OnnxException("The model " + s.name + " has neither ONNX nor TorchScript weights (only " + weights.keySet() + ")"
					+ (map(m.get("config")).containsKey("stardist") ? ": convert it with tools/stardist2onnx.py" : ""));
		s.file = Path.of(onnx == null || torch != null && !Files.exists(dir.resolve(onnx)) && Files.exists(dir.resolve(torch)) ? torch : onnx);
		List<?> inputs = m.get("inputs") instanceof List<?> l ? l : List.of(), outputs = m.get("outputs") instanceof List<?> l ? l : List.of();
		if(inputs.size() != 1 || outputs.isEmpty())
			throw new OnnxException("The model " + s.name + " has " + inputs.size() + " inputs: only models with one are supported");
		Map<?, ?> in = map(inputs.get(0)), out = map(outputs.get(0));
		s.input = text(in.get("id"), text(in.get("name"), null));
		s.output = text(out.get("id"), text(out.get("name"), null));
		List<Map<?, ?>> axes = new ArrayList<>();
		s.inputAxes = axes(in.get("axes"), axes);
		s.channels = 0;
		for(int i = 0; i < axes.size(); i++) {
			Map<?, ?> a = axes.get(i);
			char c = s.inputAxes.charAt(i);
			if(c == 'c')
				s.channels = a.get("channel_names") instanceof List<?> l ? l.size() : (int)number(a.get("size"), 0);
			if(c == 'b' || c == 'c')
				continue;
			if(a.get("size") instanceof Double d)
				s.fixed(c, d.intValue());
			else {
				Map<?, ?> size = map(a.get("size"));
				s.size(c, (int)number(size.get("min"), 1), (int)number(size.get("step"), 1));
			}
		}
		/* Format 0.4: shape as a list, or min and step for each axis */
		if(in.get("shape") instanceof List<?> l)
			for(int i = 0; i < Math.min(l.size(), s.inputAxes.length()); i++)
				s.fixed(s.inputAxes.charAt(i), (int)number(l.get(i), 0));
		else if(map(in.get("shape")).get("min") instanceof List<?> min)
			for(int i = 0; i < Math.min(min.size(), s.inputAxes.length()); i++) {
				char c = s.inputAxes.charAt(i);
				Object step = map(in.get("shape")).get("step") instanceof List<?> st && i < st.size() ? st.get(i) : null;
				if(c == 'c')
					s.channels = (int)number(min.get(i), 0);
				else
					s.size(c, (int)number(min.get(i), 1), (int)number(step, 1));
			}
		s.preprocessing = steps(in.get("preprocessing"), s.inputAxes);
		/* The output: the postprocessing and the number of channels */
		List<Map<?, ?>> outAxes = new ArrayList<>();
		s.outputAxes = axes(out.get("axes"), outAxes);
		int halo = 0, haloDepth = 0, outChannels = 0;
		for(int i = 0; i < outAxes.size(); i++) {
			Map<?, ?> a = outAxes.get(i);
			if(s.outputAxes.charAt(i) == 'z')
				haloDepth = (int)number(a.get("halo"), 0);
			else
				halo = Math.max(halo, (int)number(a.get("halo"), 0));
			if(s.outputAxes.charAt(i) == 'c' && a.get("channel_names") instanceof List<?> l) {
				outChannels = l.size();
				for(Object n : l)
					s.classNames.add(String.valueOf(n));
			}
			/* Format 0.4: the shape as a list, or relative to the input */
			if(s.outputAxes.charAt(i) == 'c' && outChannels == 0) {
				Map<?, ?> shape = map(out.get("shape"));
				if(out.get("shape") instanceof List<?> l && i < l.size())
					outChannels = (int)number(l.get(i), 0);
				else if(shape.get("scale") instanceof List<?> f && i < f.size())
					outChannels = (int)Math.round(number(f.get(i), 0) * s.channels + 2 * (shape.get("offset") instanceof List<?> o && i < o.size() ? number(o.get(i), 0) : 0));
			}
		}
		if(out.get("halo") instanceof List<?> l)
			for(int i = 0; i < l.size(); i++)
				if(i < s.outputAxes.length() && s.outputAxes.charAt(i) == 'z')
					haloDepth = (int)number(l.get(i), 0);
				else
					halo = Math.max(halo, (int)number(l.get(i), 0));
		if(s.is3D()) {
			s.tile = TILE_3D;
			s.overlap = Math.max(halo, OVERLAP_3D);
			s.overlapDepth = Math.max(haloDepth, s.overlapDepth);
		} else if(halo > 0)
			s.overlap = Math.max(halo, 32); // some models give 8, which leaves seams
		Map<?, ?> star = map(map(m.get("config")).get("stardist"));
		for(Step p : steps(out.get("postprocessing"), s.outputAxes)) {
			if(p.id.equals("stardist_postprocessing")) {
				s.type = Output.STARDIST;
				s.threshold = p.number("prob_threshold", s.threshold);
				s.overlapThreshold = p.number("nms_threshold", s.overlapThreshold);
			} else if(p.id.equals("sigmoid") || p.id.equals("softmax"))
				s.activation = p.id;
		}
		if(!star.isEmpty() && s.type != Output.STARDIST) {
			s.type = Output.STARDIST;
			Map<?, ?> th = map(star.get("thresholds"));
			s.threshold = number(th.get("prob"), s.threshold);
			s.overlapThreshold = number(th.get("nms"), s.overlapThreshold);
		}
		if(s.type == Output.STARDIST) {
			s.classNames.clear();
			Map<?, ?> rays = map(map(star.get("config")).get("rays_json")), a = map(rays.get("kwargs"));
			if(s.is3D() && !text(rays.get("name"), "Rays_GoldenSpiral").equals("Rays_GoldenSpiral"))
				throw new OnnxException("StarDist models with rays of the type " + rays.get("name") + " are not supported (only Rays_GoldenSpiral)");
			if(a.get("anisotropy") != null)
				s.anisotropy = numbers(a.get("anisotropy"));
			if(s.is3D()) // enough room between the overlaps
				s.tileDepth = Math.max(s.tileDepth, 3 * s.overlapDepth);
		} else {
			String about = (s.name + " " + s.description + " " + m.get("tags")).toLowerCase(Locale.ROOT);
			boolean semantic = String.valueOf(m.get("tags")).contains("semantic-segmentation");
			if(outChannels == 2 && about.contains("nuclei and their boundaries"))
				s.boundaries(about, outChannels);
			else if(s.activation.equals("softmax") || semantic && outChannels > 1)
				s.type = Output.CLASSES;
			else if(s.activation.equals("sigmoid") && outChannels <= 1)
				s.type = Output.PROBABILITY;
			else
				s.boundaries(about, outChannels);
			for(int i = 0; i < s.classNames.size(); i++)
				if(s.classNames.get(i).equalsIgnoreCase("background"))
					s.background = i;
		}
		return s;
	}

	/* The models of bioimage.io that give the borders of objects; the format has no field for it */
	private void boundaries(String tags, int n) {
		/* The names of the channels say it best */
		int b = -1, f = -1;
		for(int i = classNames.size() - 1; i >= 0; i--) {
			String c = classNames.get(i).toLowerCase(Locale.ROOT);
			if(c.matches("boundar(y|ies)|borders?|membranes?"))
				b = i;
			if(c.equals("foreground"))
				f = i;
		}
		if(b >= 0) {
			objects = f;
			borders = b;
			if(f < 0) {
				gap = GAP;
				threshold = WALLS;
			}
			type = Output.BOUNDARIES;
			minSize = SMALLEST;
			return;
		}
		if(n == 2 && (tags.contains("instance-segmentation") || tags.contains("their boundaries") || tags.contains("foreground and boundary"))) {
			objects = 0;
			borders = 1;
		} else if(n == 3 && tags.contains("nucleus-segmentation")) { // HPA: background, borders, cells or nuclei
			objects = 2;
			borders = 1;
			gap = GAP;
		} else if(n == 1 && (tags.contains("cell-membrane") || tags.contains("cell-boundaries") || tags.contains("instance-segmentation"))) { // PlantSeg, MorphoGraphX
			objects = -1;
			borders = 0;
			gap = GAP;
			threshold = WALLS;
		} else {
			if(n == 1 && name.toLowerCase(Locale.ROOT).contains("nuclei") && tags.contains("semantic-segmentation"))
				type = Output.PROBABILITY;
			return;
		}
		type = Output.BOUNDARIES;
		minSize = SMALLEST;
	}

	/* The name of a file with weights, or null */
	private static String weights(Map<?, ?> weights, String format) {
		String file = text(map(weights.get(format)).get("source"), null);
		return file == null || !file.startsWith("http") ? file : file.replaceFirst("[?#].*", "").replaceFirst("/content$", "").replaceFirst(".*/", "");
	}

	private void size(char axis, int min, int step) {
		if(axis == 'z') {
			multipleDepth = Math.max(1, step);
			minDepth = Math.max(1, min);
		} else if(axis == 'x' || axis == 'y') {
			multiple = Math.max(multiple, Math.max(1, step));
			minTile = Math.max(minTile, min);
		}
	}

	private void fixed(char axis, int n) {
		if(axis == 'c')
			channels = n;
		else if(axis == 'x')
			fixedWidth = n;
		else if(axis == 'y')
			fixedHeight = n;
		else if(axis == 'z')
			fixedDepth = n;
		else if(axis != 'b' && n > 1)
			throw new OnnxException("The axis " + axis + " of the input has the size " + n + ": not supported");
	}

	/* The axes as letters: a text "bcyx", or a list of maps with id and type */
	private static String axes(Object o, List<Map<?, ?>> list) {
		if(o instanceof String s) {
			for(int i = 0; i < s.length(); i++)
				list.add(Map.of());
			return s;
		}
		StringBuilder b = new StringBuilder();
		if(o instanceof List<?> l)
			for(Object a : l) {
				Map<?, ?> m = map(a);
				String id = text(m.get("id"), text(m.get("type"), "?"));
				b.append(id.equals("batch") ? 'b' : id.equals("channel") ? 'c' : id.charAt(0));
				list.add(m);
			}
		return b.toString();
	}

	/* A list of {id: .., kwargs: {..}} (bioimage.io, formerly name) or {id: .., option: value, ..} */
	private static List<Step> steps(Object o, String axes) {
		List<Step> list = new ArrayList<>();
		if(!(o instanceof List<?> l))
			return list;
		for(Object e : l) {
			Map<?, ?> m = map(e);
			Map<String, Object> options = new LinkedHashMap<>();
			Map<?, ?> from = m.get("kwargs") instanceof Map<?, ?> k ? k : m;
			for(Map.Entry<?, ?> x : from.entrySet())
				if(!List.of("id", "name", "kwargs").contains(x.getKey()))
					options.put(String.valueOf(x.getKey()), x.getValue());
			String id = text(m.get("id"), text(m.get("name"), ""));
			if(id.equals("ensure_dtype"))
				continue;
			if(id.equals("zero_mean_unit_variance") && "fixed".equals(options.remove("mode"))) // format 0.4
				id = "fixed_zero_mean_unit_variance";
			list.add(new Step(id, options));
		}
		return list;
	}

	/* ---- a model without a description ---- */

	/**
	 * Fills in what the description leaves open, from the shapes of the model: the order of the axes,
	 * the channels, a fixed tile size.
	 */
	public void complete(Model model) {
		int in = type.isDetector() ? Detector.imageInput(model) : 0;
		for(int i = 0; i < model.getInputs().size(); i++)
			if(model.getInputs().get(i).name.equals(input))
				in = i;
		long[] shape = model.getInputs().get(in).shape;
		if(inputAxes == null) {
			inputAxes = guessAxes(shape);
			if(is3D()) {
				tile = TILE_3D;
				overlap = OVERLAP_3D;
			}
		}
		if(inputAxes.length() != shape.length)
			throw new OnnxException("The input of the model has " + shape.length + " axes, the description \"" + inputAxes + "\"");
		for(int i = 0; i < shape.length; i++)
			if(shape[i] > 0) {
				char c = inputAxes.charAt(i);
				fixed(c, (int)shape[i]);
			}
		if(channels < 1)
			channels = type.isDetector() ? 3 : 1;
		if(type.isDetector()) {
			metadata(model);
			check();
			return;
		}
		long[] out = model.getOutputs().get(model.findOutput(output)).shape;
		if(outputAxes == null || outputAxes.length() != out.length) {
			if(out.length == inputAxes.length())
				outputAxes = inputAxes;
			else {
				/* Without the axis of the channels or the batch */
				String a = inputAxes.replace("c", "");
				outputAxes = out.length == a.length() ? a : out.length == a.length() - 1 ? a.replace("b", "") : null;
				if(outputAxes == null)
					throw new OnnxException("The output " + model.getOutputs().get(model.findOutput(output)) + " is not an image or a signal:"
							+ " its axes are unknown (the description can give them: \"output\": { \"axes\": ... })");
			}
		}
		check();
	}

	/** The source of a model whose own metadata are a description (YOLO models exported by ultralytics). */
	public static final String METADATA = "the metadata of the model";

	/** True if nothing had to be guessed. */
	public boolean isDescribed() {
		return !source.equals("guessed");
	}

	/* The metadata of models for the QGIS plugin Deepness; false: it is not such a model */
	private boolean deepness(Model model) {
		String kind = text(value(model, "model_type"), "");
		switch(kind) {
			case "Detector" -> type = Output.YOLO;
			case "Segmentor" -> type = Output.CLASSES;
			case "Regressor", "Superresolution" -> type = Output.MAP;
			case "Recognition" -> throw new OnnxException("Models of Deepness for recognition are not supported");
			default -> {
				return false;
			}
		}
		source = METADATA;
		if(type == Output.YOLO) {
			detector();
			if(text(value(model, "det_type"), "").contains("obb"))
				throw new OnnxException("YOLO models for rotated boxes are not supported");
		}
		fit = false;
		Object names = value(model, "class_names");
		if(names == null)
			names = value(model, "names");
		if(names instanceof List<?> l)
			names = l.isEmpty() ? null : l.get(0); // of the first output
		Map<?, ?> m = map(names);
		for(int i = 0; i < m.size(); i++)
			classNames.add(text(m.get(String.valueOf(i)), "class " + i));
		if(type == Output.CLASSES) {
			threshold = number(value(model, "seg_thresh"), 0.5);
			if(classNames.size() == 1)
				classNames.add(0, "background"); // one output: the probability
			if(!classNames.isEmpty() && classNames.get(0).replace("_", "").equalsIgnoreCase("background"))
				background = 0;
		}
		preprocessing.add(new Step("scale_linear", Map.of("gain", 1.0 / 255)));
		if(value(model, "standardization_mean") instanceof List<?> mean && value(model, "standardization_std") instanceof List<?> std)
			preprocessing.add(new Step("fixed_zero_mean_unit_variance", Map.of("mean", mean, "std", std)));
		tile = (int)number(value(model, "tiles_size"), type == Output.YOLO ? 640 : 512);
		overlap = (int)(tile * Math.max(0, Math.min(50, number(value(model, "tiles_overlap"), 15))) / 100);
		multiple = 32;
		threshold = type == Output.YOLO ? number(value(model, "det_conf"), threshold) : threshold;
		overlapThreshold = number(value(model, "det_iou_thresh"), overlapThreshold);
		outputScale = number(value(model, "reg_output_scaling"), 1);
		resolution = number(value(model, "resolution"), 0);
		return true;
	}

	private static Object value(Model model, String key) {
		String s = model.getMetadata(key);
		return s == null ? null : Yaml.parse(s);
	}

	/* The files that models of transformers (Hugging Face) have: config.json and preprocessor_config.json, beside the model or above "onnx" */
	private void transformers() {
		Path dir = file.toAbsolutePath().getParent();
		if(!Files.isRegularFile(dir.resolve("config.json")) && dir.getParent() != null && "onnx".equals(String.valueOf(dir.getFileName())))
			dir = dir.getParent();
		Path config = dir.resolve("config.json"), images = dir.resolve("preprocessor_config.json");
		if(!Files.isRegularFile(config))
			return;
		try {
			Map<?, ?> c = map(Yaml.parse(Files.readString(config))), labels = map(c.get("id2label"));
			String model = text(c.get("model_type"), "");
			if(!List.of("rt_detr", "rt_detr_v2", "d_fine").contains(model))
				throw new OnnxException("Detection models of the type \"" + model + "\" are not supported (rt_detr, rt_detr_v2, d_fine)");
			for(int i = 0; i < labels.size(); i++)
				classNames.add(text(labels.get(String.valueOf(i)), "class " + i));
			source = config.getFileName().toString();
			if(!Files.isRegularFile(images))
				return;
			Map<?, ?> p = map(Yaml.parse(Files.readString(images)));
			tile = (int)number(map(p.get("size")).get("width"), tile);
			preprocessing.clear();
			if(!Boolean.FALSE.equals(p.get("do_rescale")))
				preprocessing.add(new Step("scale_linear", Map.of("gain", number(p.get("rescale_factor"), 1.0 / 255))));
			if(Boolean.TRUE.equals(p.get("do_normalize")))
				preprocessing.add(new Step("fixed_zero_mean_unit_variance", Map.of("mean", p.get("image_mean"), "std", p.get("image_std"))));
		} catch(IOException e) {
			throw new OnnxException("The description of the model can't be read: " + e.getMessage(), e);
		}
	}

	/** Sets the usual values of the detection model. */
	public void detector() {
		threshold = type == Output.RTDETR ? 0.5 : type == Output.YOLOX ? 0.3 : 0.25;
		overlapThreshold = type == Output.YOLOX ? 0.45 : 0.7;
		tile = 640;
		overlap = 128;
		multiple = 32;
	}

	/* What the export of ultralytics writes into the model: names {0: 'person', 1: ...}, task, imgsz [640, 640], stride */
	private void metadata(Model model) {
		String task = model.getMetadata("task"), names = names(model);
		if(task != null && !task.equals("detect") && !task.equals("segment"))
			throw new OnnxException("YOLO models for the task \"" + task + "\" are not supported (detect, segment)");
		if(names != null && classNames.isEmpty()) {
			Object o = Yaml.parse(names);
			if(o instanceof List<?> l)
				for(Object n : l)
					classNames.add(text(n, ""));
			else if(o instanceof Map<?, ?> m)
				for(int i = 0; i < m.size(); i++)
					classNames.add(text(m.get(String.valueOf(i)), "class " + i));
		}
		if(source.equals(METADATA)) {
			if(Yaml.parse(String.valueOf(model.getMetadata("imgsz"))) instanceof List<?> l && !l.isEmpty())
				tile = (int)number(l.get(0), tile);
			multiple = (int)Math.max(1, number(Yaml.parse(String.valueOf(model.getMetadata("stride"))), multiple));
			overlap = Math.min(overlap, tile / 4);
		}
		noDuplicates = "true".equalsIgnoreCase(model.getMetadata("end2end")) || String.valueOf(model.getMetadata("args")).contains("'nms': True");
	}

	/* The names of the classes in the file: "names" of ultralytics, "class_names" of Deepness */
	private static String names(Model model) {
		String s = model.getMetadata("names");
		return s != null ? s : model.getMetadata("class_names");
	}

	private static String guessAxes(long[] s) {
		if(s.length == 5)
			return s[4] > 0 && s[4] <= 4 && !(s[1] > 0 && s[1] <= 4) ? "bzyxc" : "bczyx";
		if(s.length == 4)
			return s[3] > 0 && s[3] <= 4 && !(s[1] > 0 && s[1] <= 4) ? "byxc" : "bcyx";
		if(s.length == 3)
			return s[2] > 0 && s[2] <= 4 && !(s[1] > 0 && s[1] <= 4) ? "bxc" : "bcx";
		if(s.length == 2)
			return "bx";
		throw new OnnxException("A model with an input of " + s.length + " axes is not supported");
	}

	/** A first description for a TorchScript model, whose file says nothing about its input. */
	public static ModelSpec start(Path file) {
		ModelSpec s = new ModelSpec();
		s.file = file;
		s.name = file.getFileName().toString().replaceFirst("\\.\\w+$", "");
		s.source = "guessed";
		s.inputAxes = "bcyx";
		return s;
	}

	/** A description for a model without one; the scaling of the input can't be guessed: the values are used as they are. */
	public static ModelSpec guess(Model model) {
		ModelSpec s = new ModelSpec();
		s.file = model.getFile();
		s.name = s.file.getFileName().toString().replaceFirst("\\.onnx$", "");
		s.source = "guessed";
		s.channels = 0;
		if(model.getMetadata("model_type") != null && s.deepness(model)) {
			s.complete(model);
			return s;
		}
		Output detector = Detector.find(model);
		if(detector != null) {
			s.type = detector;
			s.detector();
			s.bgr = detector == Output.YOLOX;
			if(detector != Output.YOLOX)
				s.preprocessing.add(new Step("scale_linear", Map.of("gain", 1.0 / 255)));
			if(names(model) != null) {
				s.source = METADATA;
				s.fit = model.getMetadata("names") != null; // class_names: older models of Deepness, for tiles
			}
			else if(detector == Output.RTDETR)
				s.transformers();
			s.complete(model);
			return s;
		}
		Model.Port out = model.getOutputs().get(0);
		s.complete(model);
		int c = s.outputAxes.indexOf('c');
		long n = c < 0 ? 1 : out.shape[c];
		s.type = out.isInteger() || n > 1 ? Output.CLASSES : Output.MAP;
		return s;
	}

	static Map<?, ?> map(Object o) {
		return o instanceof Map<?, ?> m ? m : Map.of();
	}

	static String text(Object o, String missing) {
		return o == null ? missing : o instanceof Double d ? value(d) : o.toString();
	}

	static double number(Object o, double missing) {
		return o instanceof Double d ? d : missing;
	}
}
