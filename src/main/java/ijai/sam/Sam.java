package ijai.sam;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.stream.Stream;

import ijai.core.Model;
import ijai.core.OnnxException;
import ijai.core.OnnxModel;
import ijai.core.Ort;
import ijai.core.Tensor;

/**
 * Segment Anything: an image encoder and a decoder of prompts (points, a box) in the ONNX format. The image is encoded
 * once ({@link #encode}), each prompt then takes some milliseconds ({@link #segment}). Three layouts of the files are
 * read; which one it is is told by the names of the inputs:
 * <ul>
 * <li>{@link Kind#SAM}: SAM, SlimSAM of Hugging Face (transformers.js): {@code vision_encoder.onnx},
 * {@code prompt_encoder_mask_decoder.onnx}. No boxes.</li>
 * <li>{@link Kind#SAM2}: SAM 2 and 2.1 of Hugging Face (onnx-community): the same names, three levels of features.</li>
 * <li>{@link Kind#ORIGINAL}: the layout of the original SAM decoder (MobileSAM, exports of segment-anything): an encoder
 * that gets the image (height, width, 3) and a decoder with {@code point_coords} and {@code orig_im_size}.</li>
 * </ul>
 * This package needs neither ImageJ nor SWT.
 */
public final class Sam implements AutoCloseable {

	public enum Kind {
		SAM("SAM (Hugging Face)"), SAM2("SAM 2 (Hugging Face)"), ORIGINAL("SAM (original decoder)");

		public final String label;

		Kind(String label) {
			this.label = label;
		}
	}

	/** The size of the input of the encoders */
	public static final int SIZE = 1024;
	private static final float[] MEAN = {0.485f, 0.456f, 0.406f}, STD = {0.229f, 0.224f, 0.225f};

	private final Model encoder, decoder;
	private final Kind kind;
	private final String name;
	private final boolean boxes;

	/** The encoded image: the features for the decoder and the sizes */
	public static final class Embedding {

		final Tensor[] features;
		/** The size of the image */
		public final int width, height;
		/* The size of the image in the input of the encoder (SAM: the longest side 1024, the rest is padding) */
		final int inWidth, inHeight;

		Embedding(Tensor[] features, int width, int height, int inWidth, int inHeight) {
			this.features = features;
			this.width = width;
			this.height = height;
			this.inWidth = inWidth;
			this.inHeight = inHeight;
		}
	}

	/** Points in pixels of the image (centre of a pixel: + 0.5) with their labels (1: object, 0: not the object), and/or a box. */
	public static final class Prompt {

		final List<float[]> points = new ArrayList<>();
		float[] box;

		public Prompt point(double x, double y, boolean object) {
			points.add(new float[]{(float)x, (float)y, object ? 1 : 0});
			return this;
		}

		/** The corners of a box */
		public Prompt box(double x0, double y0, double x1, double y1) {
			box = new float[]{(float)Math.min(x0, x1), (float)Math.min(y0, y1), (float)Math.max(x0, x1), (float)Math.max(y0, y1)};
			return this;
		}

		public boolean isEmpty() {
			return points.isEmpty() && box == null;
		}
	}

	/** A mask: the logits of each pixel of the image (> 0: in the object), the predicted IoU and, for SAM 2, the score that there is an object. */
	public static final class Mask {

		public final float[] logits;
		public final int width, height;
		public final float iou;
		/** SAM 2: the logit that there is an object (< 0: none); NaN for the others */
		public final float objectScore;

		Mask(float[] logits, int width, int height, float iou, float objectScore) {
			this.logits = logits;
			this.width = width;
			this.height = height;
			this.iou = iou;
			this.objectScore = objectScore;
		}

		/** 255 inside, 0 outside */
		public byte[] toBytes() {
			byte[] b = new byte[logits.length];
			for(int i = 0; i < b.length; i++)
				if(logits[i] > 0)
					b[i] = (byte)255;
			return b;
		}

		public int area() {
			int n = 0;
			for(float v : logits)
				if(v > 0)
					n++;
			return n;
		}
	}

	/** Loads the encoder and the decoder: file is one of both (the other is beside it), or their folder. */
	public Sam(Ort ort, Path file, OnnxModel.Device device) throws IOException {
		Path[] pair = findPair(file);
		Model e = null, d = null;
		try {
			e = new OnnxModel(ort, pair[0], device);
			d = new OnnxModel(ort, pair[1], device);
			if(!has(e, "pixel_values") && !has(e, "input_image")) {
				Model t = e; // swapped
				e = d;
				d = t;
			}
			if(has(d, "point_coords") && has(d, "orig_im_size") && has(e, "input_image"))
				kind = Kind.ORIGINAL;
			else if(has(e, "pixel_values") && has(d, "image_embeddings.0"))
				kind = Kind.SAM2;
			else if(has(e, "pixel_values") && has(d, "image_positional_embeddings"))
				kind = Kind.SAM;
			else
				throw new OnnxException("Not a Segment Anything model that can be read:\n" + pair[0].getFileName() + " " + e.getInputs() + " -> " + e.getOutputs() + "\n"
						+ pair[1].getFileName() + " " + d.getInputs() + " -> " + d.getOutputs());
		} catch(RuntimeException x) {
			if(e != null)
				e.close();
			if(d != null)
				d.close();
			throw x;
		}
		encoder = e;
		decoder = d;
		boxes = kind != Kind.SAM || has(d, "input_boxes");
		name = name(pair[0]);
	}

	private static String name(Path encoder) {
		Path folder = encoder.toAbsolutePath().getParent();
		if(folder.getFileName() != null && folder.getFileName().toString().equals("onnx") && folder.getParent() != null)
			folder = folder.getParent();
		String n = encoder.getFileName().toString().replaceFirst("(?i)\\.onnx$", "");
		return n.matches("(?i)vision_encoder.*") && folder.getFileName() != null ? folder.getFileName() + (n.length() > 14 ? " " + n.substring(15) : "") : n;
	}

	private static boolean has(Model m, String input) {
		return m.getInputs().stream().anyMatch(p -> p.name.equals(input));
	}

	private static int input(Model m, String name) {
		for(int i = 0; i < m.getInputs().size(); i++)
			if(m.getInputs().get(i).name.equals(name))
				return i;
		throw new OnnxException("The model " + m.getFile().getFileName() + " has no input " + name);
	}

	private static int output(Model m, String name) {
		for(int i = 0; i < m.getOutputs().size(); i++)
			if(m.getOutputs().get(i).name.equals(name))
				return i;
		throw new OnnxException("The model " + m.getFile().getFileName() + " has no output " + name);
	}

	/** True if the files (or the folder) are those of a Segment Anything model, by their names. */
	public static boolean isSam(Path file) {
		try {
			findPair(file);
			return true;
		} catch(IOException | OnnxException e) {
			return false;
		}
	}

	/** The encoder and the decoder: the file is one of both, or their folder (also the folder above "onnx"). */
	public static Path[] findPair(Path file) throws IOException {
		Path folder = Files.isDirectory(file) ? file : file.toAbsolutePath().getParent();
		if(Files.isDirectory(file) && Files.isDirectory(file.resolve("onnx")))
			folder = file.resolve("onnx");
		List<Path> onnx;
		try (Stream<Path> s = Files.list(folder)) {
			onnx = s.filter(f -> f.getFileName().toString().toLowerCase(Locale.ROOT).endsWith(".onnx")).sorted().toList();
		}
		String chosen = Files.isDirectory(file) ? null : file.getFileName().toString();
		/* Hugging Face: vision_encoder[_variant].onnx and prompt_encoder_mask_decoder[_variant].onnx */
		String variant = chosen == null ? "" : chosen.replaceFirst("^(vision_encoder|prompt_encoder_mask_decoder)", "").replaceFirst("\\.onnx$", "");
		if(chosen == null || chosen.startsWith("vision_encoder") || chosen.startsWith("prompt_encoder_mask_decoder")) {
			Path e = folder.resolve("vision_encoder" + variant + ".onnx"), d = folder.resolve("prompt_encoder_mask_decoder" + variant + ".onnx");
			if(Files.isRegularFile(e) && Files.isRegularFile(d))
				return new Path[]{e, d};
		}
		/* Others: x.encoder.onnx / x.decoder.onnx, x_image_encoder.onnx / x_mask_decoder.onnx, ... */
		if(chosen != null) {
			String low = chosen.toLowerCase(Locale.ROOT);
			if(!low.contains("encoder") && !low.contains("decoder"))
				throw new OnnxException(chosen + " is not an encoder or decoder of Segment Anything");
			boolean isEncoder = low.contains("encoder") && !low.contains("decoder");
			List<Path> partners = new ArrayList<>();
			for(Path f : onnx) {
				String n = f.getFileName().toString().toLowerCase(Locale.ROOT);
				if(!f.getFileName().toString().equals(chosen) && (isEncoder ? n.contains("decoder") : n.contains("encoder") && !n.contains("decoder")))
					partners.add(f);
			}
			if(!partners.isEmpty()) {
				/* The one with most of the same name */
				Path best = partners.get(0);
				int most = -1;
				for(Path f : partners) {
					int c = common(low, f.getFileName().toString().toLowerCase(Locale.ROOT));
					if(c > most) {
						most = c;
						best = f;
					}
				}
				Path f = folder.resolve(chosen);
				return isEncoder ? new Path[]{f, best} : new Path[]{best, f};
			}
		} else {
			List<Path> enc = onnx.stream().filter(f -> f.getFileName().toString().toLowerCase(Locale.ROOT).matches(".*encoder.*") && !f.getFileName().toString().toLowerCase(Locale.ROOT).contains("decoder")).toList();
			List<Path> dec = onnx.stream().filter(f -> f.getFileName().toString().toLowerCase(Locale.ROOT).contains("decoder")).toList();
			if(enc.size() == 1 && !dec.isEmpty())
				return new Path[]{enc.get(0), dec.get(0)};
		}
		throw new OnnxException("No encoder and decoder of Segment Anything found " + (chosen != null ? "beside " + chosen : "in " + folder));
	}

	private static int common(String a, String b) {
		int i = 0;
		while(i < a.length() && i < b.length() && a.charAt(i) == b.charAt(i))
			i++;
		return i;
	}

	public Kind getKind() {
		return kind;
	}

	public String getName() {
		return name;
	}

	/** False if the model has no input for boxes */
	public boolean hasBoxes() {
		return boxes;
	}

	public Path getEncoderFile() {
		return encoder.getFile();
	}

	/** Encodes an image: the channels red, green, blue with values from 0 to 255. */
	public Embedding encode(float[][] rgb, int width, int height) {
		if(rgb.length != 3)
			throw new OnnxException("The image needs 3 channels (red, green, blue)");
		int iw, ih;
		if(kind == Kind.SAM2) {
			iw = SIZE;
			ih = SIZE;
		} else {
			double s = (double)SIZE / Math.max(width, height);
			iw = Math.max(1, (int)(width * s + 0.5));
			ih = Math.max(1, (int)(height * s + 0.5));
		}
		float[][] r = new float[3][];
		for(int c = 0; c < 3; c++)
			r[c] = Resize.image8(rgb[c], width, height, iw, ih);
		Tensor[] features;
		if(kind == Kind.ORIGINAL) {
			/* (height, width, 3), 0 - 255: the encoder normalizes and pads */
			float[] v = new float[iw * ih * 3];
			for(int i = 0; i < iw * ih; i++)
				for(int c = 0; c < 3; c++)
					v[i * 3 + c] = r[c][i];
			Tensor out = encoder.run(new Tensor(v, ih, iw, 3), output(encoder, "image_embeddings"));
			features = new Tensor[]{out};
		} else {
			float[] v = new float[3 * SIZE * SIZE]; // padded with 0 (SAM) after the normalization
			for(int c = 0; c < 3; c++)
				for(int y = 0; y < ih; y++)
					for(int x = 0; x < iw; x++)
						v[c * SIZE * SIZE + y * SIZE + x] = (r[c][y * iw + x] / 255f - MEAN[c]) / STD[c];
			int[] outs = new int[encoder.getOutputs().size()];
			for(int i = 0; i < outs.length; i++)
				outs[i] = i;
			features = encoder.run(new Tensor[]{new Tensor(v, 1, 3, SIZE, SIZE)}, outs);
		}
		return new Embedding(features, width, height, iw, ih);
	}

	/** The mask of the object of a prompt: of the masks of the model the one with the best predicted IoU (original decoder: as its predictor). */
	public Mask segment(Embedding e, Prompt p) {
		if(p.isEmpty())
			throw new OnnxException("No points or box");
		if(p.box != null && !boxes)
			throw new OnnxException(name + " has no input for boxes: use points, or a model of SAM 2");
		Low low = decode(e, List.of(p));
		int best;
		if(kind == Kind.ORIGINAL && low.count == 4)
			/* 4 masks: the first for several points or a box, the others for one point */
			best = p.points.size() == 1 && p.box == null ? best(low.iou, 1, 4) : 0;
		else
			best = best(low.iou, 0, low.count);
		return new Mask(logits(e, low, best), e.width, e.height, low.iou[best], low.object == null ? Float.NaN : low.object[0]);
	}

	/* The masks of the decoder in low resolution (256 x 256): for each prompt count masks with their predicted IoU */
	private static final class Low {

		int count, width, height;
		float[] iou, masks, object;

		float[] mask(int i) {
			float[] m = new float[width * height];
			System.arraycopy(masks, i * m.length, m, 0, m.length);
			return m;
		}
	}

	/* The coordinates in the input of the encoder */
	private static float sx(Embedding e, float x) {
		return x * e.inWidth / e.width;
	}

	private static float sy(Embedding e, float y) {
		return y * e.inHeight / e.height;
	}

	/* Decodes prompts (SAM: all with the same number of points, run together; the others one after the other) */
	private Low decode(Embedding e, List<Prompt> prompts) {
		Low low = new Low();
		if(kind == Kind.SAM) {
			int b = prompts.size(), n = prompts.get(0).points.size();
			float[] xy = new float[b * n * 2], labels = new float[b * n];
			for(int k = 0; k < b; k++) {
				Prompt p = prompts.get(k);
				if(p.points.size() != n)
					throw new IllegalArgumentException("The prompts need the same number of points");
				for(int i = 0; i < n; i++) {
					float[] q = p.points.get(i);
					xy[(k * n + i) * 2] = sx(e, q[0]);
					xy[(k * n + i) * 2 + 1] = sy(e, q[1]);
					labels[k * n + i] = q[2];
				}
			}
			Tensor[] in = new Tensor[decoder.getInputs().size()];
			in[input(decoder, "input_points")] = new Tensor(xy, 1, b, n, 2);
			in[input(decoder, "input_labels")] = new Tensor(labels, 1, b, n);
			in[input(decoder, "image_embeddings")] = e.features[output(encoder, "image_embeddings")];
			in[input(decoder, "image_positional_embeddings")] = e.features[output(encoder, "image_positional_embeddings")];
			if(has(decoder, "input_boxes")) {
				Prompt p = prompts.get(0);
				in[input(decoder, "input_boxes")] = p.box == null ? new Tensor(new float[0], 1, 0, 4) : new Tensor(new float[]{sx(e, p.box[0]), sy(e, p.box[1]), sx(e, p.box[2]), sy(e, p.box[3])}, 1, 1, 4);
			}
			Tensor[] out = decoder.run(in, output(decoder, "iou_scores"), output(decoder, "pred_masks"));
			long[] s = out[1].shape;
			low.count = (int)s[s.length - 3];
			low.height = (int)s[s.length - 2];
			low.width = (int)s[s.length - 1];
			low.iou = out[0].data;
			low.masks = out[1].data;
			return low;
		}
		int size = 0;
		List<Tensor[]> outs = new ArrayList<>();
		for(Prompt p : prompts) {
			Tensor[] out = kind == Kind.SAM2 ? decodeSam2(e, p) : decodeOriginal(e, p);
			outs.add(out);
			long[] s = out[1].shape;
			low.count = (int)s[s.length - 3];
			low.height = (int)s[s.length - 2];
			low.width = (int)s[s.length - 1];
			size = low.count * low.width * low.height;
		}
		low.iou = new float[prompts.size() * low.count];
		low.masks = new float[prompts.size() * size];
		if(outs.get(0).length > 2)
			low.object = new float[prompts.size()];
		for(int k = 0; k < outs.size(); k++) {
			Tensor[] out = outs.get(k);
			System.arraycopy(out[0].data, 0, low.iou, k * low.count, low.count);
			System.arraycopy(out[1].data, 0, low.masks, k * size, size);
			if(low.object != null)
				low.object[k] = out[2].data[0];
		}
		return low;
	}

	private Tensor[] decodeSam2(Embedding e, Prompt p) {
		int n = p.points.size();
		float[] xy = new float[n * 2], labels = new float[n];
		for(int i = 0; i < n; i++) {
			float[] q = p.points.get(i);
			xy[2 * i] = sx(e, q[0]);
			xy[2 * i + 1] = sy(e, q[1]);
			labels[i] = q[2];
		}
		Tensor[] in = new Tensor[decoder.getInputs().size()];
		in[input(decoder, "input_points")] = new Tensor(xy, 1, 1, n, 2);
		in[input(decoder, "input_labels")] = new Tensor(labels, 1, 1, n);
		in[input(decoder, "input_boxes")] = p.box == null ? new Tensor(new float[0], 1, 0, 4) : new Tensor(new float[]{sx(e, p.box[0]), sy(e, p.box[1]), sx(e, p.box[2]), sy(e, p.box[3])}, 1, 1, 4);
		for(int i = 0; i < 3; i++)
			in[input(decoder, "image_embeddings." + i)] = e.features[output(encoder, "image_embeddings." + i)];
		int object = decoder.findOutput("object_score_logits");
		if(decoder.getOutputs().get(object).name.equals("object_score_logits"))
			return decoder.run(in, output(decoder, "iou_scores"), output(decoder, "pred_masks"), object);
		return decoder.run(in, output(decoder, "iou_scores"), output(decoder, "pred_masks"));
	}

	private Tensor[] decodeOriginal(Embedding e, Prompt p) {
		List<float[]> q = new ArrayList<>();
		for(float[] point : p.points)
			q.add(new float[]{sx(e, point[0]), sy(e, point[1]), point[2]});
		if(p.box != null) {
			q.add(new float[]{sx(e, p.box[0]), sy(e, p.box[1]), 2});
			q.add(new float[]{sx(e, p.box[2]), sy(e, p.box[3]), 3});
		} else
			q.add(new float[]{0, 0, -1}); // the padding of the original predictor
		int n = q.size();
		float[] xy = new float[n * 2], labels = new float[n];
		for(int i = 0; i < n; i++) {
			xy[2 * i] = q.get(i)[0];
			xy[2 * i + 1] = q.get(i)[1];
			labels[i] = q.get(i)[2];
		}
		Tensor[] in = new Tensor[decoder.getInputs().size()];
		in[input(decoder, "image_embeddings")] = e.features[0];
		in[input(decoder, "point_coords")] = new Tensor(xy, 1, n, 2);
		in[input(decoder, "point_labels")] = new Tensor(labels, 1, n);
		in[input(decoder, "mask_input")] = new Tensor(new float[256 * 256], 1, 1, 256, 256);
		in[input(decoder, "has_mask_input")] = new Tensor(new float[1], 1);
		/* The masks in this size are not used (low_res_masks are): small, that it is fast */
		double s = 64.0 / Math.max(e.width, e.height);
		in[input(decoder, "orig_im_size")] = new Tensor(new float[]{Math.max(1, Math.round(e.height * s)), Math.max(1, Math.round(e.width * s))}, 2);
		return decoder.run(in, output(decoder, "iou_predictions"), output(decoder, "low_res_masks"));
	}

	/* A mask of the decoder scaled to the image (as post_process_masks of transformers and the original decoder) */
	private float[] logits(Embedding e, Low low, int index) {
		return logits(e, low.mask(index), low.width, low.height, 0, 0, e.width, e.height);
	}

	/* The part (x, y, w, h) of a mask of the decoder (lw x lh) scaled to the image */
	private float[] logits(Embedding e, float[] m, int lw, int lh, int x, int y, int w, int h) {
		if(kind == Kind.SAM2)
			return Resize.part(m, 0, 0, lw, lw, lh, e.width, e.height, x, y, w, h);
		/* To the input of the encoder, without the padding, to the image: only the part of the input that is needed */
		int[] rx = Resize.range(e.inWidth, e.width, x, w), ry = Resize.range(e.inHeight, e.height, y, h);
		int iw = rx[1] - rx[0] + 1, ih = ry[1] - ry[0] + 1;
		float[] input = Resize.part(m, 0, 0, lw, lw, lh, SIZE, SIZE, rx[0], ry[0], iw, ih);
		return Resize.part(input, rx[0], ry[0], iw, e.inWidth, e.inHeight, e.width, e.height, x, y, w, h);
	}

	private static int best(float[] v, int from, int to) {
		int b = from;
		for(int i = from + 1; i < to; i++)
			if(v[i] > v[b])
				b = i;
		return b;
	}

	/* ---- all objects of an image ---- */

	/** The settings of {@link #everything}, with the values of the automatic mask generator of SAM. */
	public static final class Everything {

		/** The points of the grid in each direction */
		public int pointsPerSide = 32;
		/** The least predicted IoU (0: as the mask generator of the model, SAM 0.88, SAM 2 0.8) and stability of a mask */
		public float iou = 0, stability = 0.95f;
		/** Of masks whose boxes overlap more (IoU) only the one with the best predicted IoU is kept */
		public float overlap = 0.7f;
		/** Smaller objects (pixels) are left out */
		public int minArea = 0;
		/** The prompts decoded together (SAM of Hugging Face) */
		public int batch = 16;
	}

	/** An object found by {@link #everything}: the mask (255: in the object) in its bounds. */
	public static final class Region {

		public final int x, y, width, height, area;
		public final byte[] mask;
		public final float iou, stability;
		/* The position in the grid (point, mask) */
		int order;

		Region(int x, int y, int width, int height, byte[] mask, int area, float iou, float stability) {
			this.x = x;
			this.y = y;
			this.width = width;
			this.height = height;
			this.mask = mask;
			this.area = area;
			this.iou = iou;
			this.stability = stability;
		}
	}

	/** The progress (0 - 1) of {@link #everything}; false: cancel. */
	public interface Progress {

		boolean update(double done);
	}

	/**
	 * All objects of an image, as the automatic mask generator of SAM (without crops): a grid of points, 3 masks for each,
	 * those with a high predicted IoU and stability, of those whose boxes overlap the one with the best predicted IoU;
	 * sorted by the area, largest first. The masks are scaled to the image only in their bounds.
	 */
	public List<Region> everything(Embedding e, Everything s, Progress progress) {
		int n = s.pointsPerSide;
		float minIou = s.iou > 0 ? s.iou : kind == Kind.SAM2 ? 0.8f : 0.88f;
		List<Prompt> grid = new ArrayList<>();
		for(int j = 0; j < n; j++)
			for(int i = 0; i < n; i++)
				grid.add(new Prompt().point((i + 0.5) * e.width / n, (j + 0.5) * e.height / n, true));
		int batch = kind == Kind.SAM ? Math.max(1, s.batch) : 1;
		/* The masks are scaled in other threads while the decoder runs; at most some batches wait (memory) */
		List<Region> candidates = java.util.Collections.synchronizedList(new ArrayList<>());
		List<java.util.concurrent.Future<?>> tasks = new ArrayList<>();
		java.util.concurrent.Semaphore waiting = new java.util.concurrent.Semaphore(Math.max(4, 64 / batch));
		int threads = Math.max(1, Math.min(8, Runtime.getRuntime().availableProcessors() / 2));
		java.util.concurrent.ExecutorService pool = java.util.concurrent.Executors.newFixedThreadPool(threads, r -> {
			Thread t = new Thread(r, "SAM masks");
			t.setDaemon(true);
			return t;
		});
		try {
			for(int from = 0; from < grid.size(); from += batch) {
				if(progress != null && !progress.update((double)from / grid.size()))
					throw new OnnxException("Cancelled");
				List<Prompt> part = grid.subList(from, Math.min(grid.size(), from + batch));
				Low low = decode(e, part);
				/* The original decoder: the 3 masks for one point, not the first */
				int first = kind == Kind.ORIGINAL && low.count == 4 ? 1 : 0;
				int count = part.size(), fromIndex = from;
				waiting.acquireUninterruptibly();
				tasks.add(pool.submit(() -> {
					try {
						for(int k = 0; k < count; k++) {
							if(low.object != null && low.object[k] < 0)
								continue;
							for(int m = first; m < low.count; m++) {
								float iou = low.iou[k * low.count + m];
								if(iou < minIou)
									continue;
								Region r = candidate(e, low, k * low.count + m, iou, s.stability);
								if(r != null) {
									r.order = (fromIndex + k) * low.count + m;
									candidates.add(r);
								}
							}
						}
					} finally {
						waiting.release();
					}
				}));
			}
			for(java.util.concurrent.Future<?> t : tasks)
				t.get();
		} catch(InterruptedException x) {
			Thread.currentThread().interrupt();
			throw new OnnxException("Cancelled");
		} catch(java.util.concurrent.ExecutionException x) {
			throw x.getCause() instanceof RuntimeException r ? r : new OnnxException(String.valueOf(x.getCause()));
		} finally {
			pool.shutdownNow();
		}
		/* The same order as without threads */
		candidates.sort((a, b) -> a.order - b.order);
		/* Non-maximum suppression of the boxes (as torchvision.ops.nms), the best predicted IoU first */
		candidates.sort((a, b) -> Float.compare(b.iou, a.iou));
		List<Region> kept = new ArrayList<>();
		for(Region c : candidates) {
			boolean keep = c.area >= Math.max(1, s.minArea);
			for(int i = 0; keep && i < kept.size(); i++)
				if(boxIou(c, kept.get(i)) > s.overlap)
					keep = false;
			if(keep)
				kept.add(c);
		}
		if(progress != null)
			progress.update(1);
		kept.sort((a, b) -> Integer.compare(b.area, a.area));
		return kept;
	}

	/*
	 * A mask in the image if its stability (the area above the logit 1 by the one above -1) is high enough; null if not or
	 * if it is empty. It is scaled only in the box of its logits above -1 in low resolution (outside of it all are lower).
	 */
	private Region candidate(Embedding e, Low low, int index, float iou, float minStability) {
		int w = low.width, h = low.height, offset = index * w * h;
		int lx0 = w, ly0 = h, lx1 = -1, ly1 = -1;
		for(int y = 0; y < h; y++)
			for(int x = 0; x < w; x++)
				if(low.masks[offset + y * w + x] > -1) {
					lx0 = Math.min(lx0, x);
					ly0 = Math.min(ly0, y);
					lx1 = Math.max(lx1, x);
					ly1 = Math.max(ly1, y);
				}
		if(lx1 < 0)
			return null;
		/* With a margin of a pixel of the low resolution, in pixels of the image */
		double fx = (double)SIZE / w * e.width / e.inWidth, fy = (double)SIZE / h * e.height / e.inHeight;
		int x0 = Math.max(0, (int)Math.floor((lx0 - 1) * fx)), y0 = Math.max(0, (int)Math.floor((ly0 - 1) * fy));
		int x1 = Math.min(e.width, (int)Math.ceil((lx1 + 2) * fx)), y1 = Math.min(e.height, (int)Math.ceil((ly1 + 2) * fy));
		if(x1 <= x0 || y1 <= y0)
			return null;
		int pw = x1 - x0, ph = y1 - y0;
		float[] m = new float[w * h];
		System.arraycopy(low.masks, offset, m, 0, m.length);
		float[] v = logits(e, m, w, h, x0, y0, pw, ph);
		int high = 0, wide = 0;
		for(float f : v) {
			if(f > -1)
				wide++;
			if(f > 1)
				high++;
		}
		if(wide == 0 || (float)high / wide < minStability)
			return null;
		return region(v, pw, ph, x0, y0, iou, (float)high / wide);
	}

	/* The box of a region as torchvision: from the first to the last pixel */
	private static float boxIou(Region a, Region b) {
		int ax1 = a.x + a.width - 1, ay1 = a.y + a.height - 1, bx1 = b.x + b.width - 1, by1 = b.y + b.height - 1;
		float w = Math.min(ax1, bx1) - Math.max(a.x, b.x), h = Math.min(ay1, by1) - Math.max(a.y, b.y);
		if(w <= 0 || h <= 0)
			return 0;
		float inter = w * h, areaA = (float)(a.width - 1) * (a.height - 1), areaB = (float)(b.width - 1) * (b.height - 1);
		return inter / (areaA + areaB - inter);
	}

	/* The mask in its bounds; null if it is empty. v: the logits of the part (pw x ph) at x0, y0 */
	private static Region region(float[] v, int pw, int ph, int px, int py, float iou, float stability) {
		int x0 = pw, y0 = ph, x1 = -1, y1 = -1, area = 0;
		for(int i = 0; i < v.length; i++)
			if(v[i] > 0) {
				int x = i % pw, y = i / pw;
				x0 = Math.min(x0, x);
				y0 = Math.min(y0, y);
				x1 = Math.max(x1, x);
				y1 = Math.max(y1, y);
				area++;
			}
		if(area == 0)
			return null;
		int rw = x1 - x0 + 1, rh = y1 - y0 + 1;
		byte[] m = new byte[rw * rh];
		for(int y = 0; y < rh; y++)
			for(int x = 0; x < rw; x++)
				if(v[(y0 + y) * pw + x0 + x] > 0)
					m[y * rw + x] = (byte)255;
		return new Region(px + x0, py + y0, rw, rh, m, area, iou, stability);
	}

	/** A label image (1, 2, 3 ...) of regions: the larger first, smaller ones on them. */
	public static int[] labels(List<Region> regions, int w, int h) {
		int[] labels = new int[w * h];
		List<Region> sorted = new ArrayList<>(regions);
		sorted.sort((a, b) -> Integer.compare(b.area, a.area));
		for(int i = 0; i < sorted.size(); i++) {
			Region r = sorted.get(i);
			for(int y = 0; y < r.height; y++)
				for(int x = 0; x < r.width; x++)
					if(r.mask[y * r.width + x] != 0)
						labels[(r.y + y) * w + r.x + x] = i + 1;
		}
		return labels;
	}

	@Override
	public void close() {
		encoder.close();
		decoder.close();
	}
}
