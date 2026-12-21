package ijai.sam;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import ijai.core.Model;
import ijai.core.OnnxException;
import ijai.core.OnnxModel;
import ijai.core.Ort;
import ijai.core.Tensor;
import ijai.core.Yaml;

/**
 * SAM 2 / 2.1 with its memory: an object of one slice (points, a box) is followed through the other slices of a stack
 * or the frames of a series, as propagate_in_video_iterator of transformers (Sam2VideoModel). Four graphs in a folder:
 * {@code vision_encoder.onnx}, {@code mask_decoder.onnx} (optionally {@code mask_decoder_single.onnx}),
 * {@code memory_encoder.onnx}, {@code memory_attention.onnx}, and {@code bank_constants.json} (the learned values used
 * by the memory bank; for jax-image-tools/sam21-tiny-video-onnx they are in the jar, checked by the SHA-256 of the
 * memory graphs). The memory bank is kept here: the conditioning slice (the prompt), up to 6 tracked slices before
 * the current one and the object pointers of up to 16 slices. Exports: jax-image-tools/microsam2-*-onnx (micro-sam,
 * with constants.json: longest side 1024 and padding) and jax-image-tools/sam21-tiny-video-onnx (stretched to
 * 1024 x 1024 as the processor of transformers).
 */
public final class SamVideo implements AutoCloseable {

	public static final int SIZE = 1024;
	private static final int FEAT = 64, TOKENS = FEAT * FEAT, HIDDEN = 256, MEM = 64, MASKMEM = 7, POINTERS = 16, LOW = 256;
	private static final float[] MEAN = {0.485f, 0.456f, 0.406f}, STD = {0.229f, 0.224f, 0.225f};

	private final Model encoder, decoder, single, memoryEncoder, memoryAttention;
	private final float[] noMemory, tposBias;
	private final float[][] temporal, tposWeight;
	private final boolean padded, microsam;
	private final String name;

	/** An encoded slice: the features for the decoder and the memory */
	public static final class Frame {

		final float[] feats0, feats1, feats2, pos2;
		/** The size of the image */
		public final int width, height;
		final int inWidth, inHeight;

		Frame(float[] feats0, float[] feats1, float[] feats2, float[] pos2, int width, int height, int inWidth, int inHeight) {
			this.feats0 = feats0;
			this.feats1 = feats1;
			this.feats2 = feats2;
			this.pos2 = pos2;
			this.width = width;
			this.height = height;
			this.inWidth = inWidth;
			this.inHeight = inHeight;
		}
	}

	/** The mask of a slice: logits of each pixel of the image (> 0: in the object), predicted IoU, object score (< 0: no object). */
	public static final class Result {

		public final float[] logits;
		public final int width, height;
		public final float iou, objectScore;

		Result(float[] logits, int width, int height, float iou, float objectScore) {
			this.logits = logits;
			this.width = width;
			this.height = height;
			this.iou = iou;
			this.objectScore = objectScore;
		}

		public int area() {
			int n = 0;
			for(float v : logits)
				if(v > 0)
					n++;
			return n;
		}
	}

	/* The memory of a slice: the spatial memory (null if not needed any more) and the object pointer */
	private static final class Memory {

		float[] tokens, pos;
		final float[] pointer;

		Memory(float[] tokens, float[] pos, float[] pointer) {
			this.tokens = tokens;
			this.pos = pos;
			this.pointer = pointer;
		}
	}

	/** Loads the graphs of the folder (or of the folder of the file; also its subfolder "onnx"). */
	public SamVideo(Ort ort, Path file, OnnxModel.Device device) throws IOException {
		Path folder = folder(file);
		Map<?, ?> b = (Map<?, ?>)Yaml.parse(bankConstants(folder));
		noMemory = floats(b.get("no_memory_embedding"));
		temporal = matrix(b.get("memory_temporal_positional_encoding"));
		tposWeight = matrix(b.get("tpos_proj_weight"));
		tposBias = floats(b.get("tpos_proj_bias"));
		if(noMemory.length != HIDDEN || temporal.length != MASKMEM || temporal[0].length != MEM || tposWeight.length != MEM || tposWeight[0].length != HIDDEN || tposBias.length != MEM)
			throw new OnnxException("bank_constants.json: unexpected sizes");
		Path constants = Files.isRegularFile(folder.resolve("constants.json")) ? folder.resolve("constants.json") : folder.getParent().resolve("constants.json");
		boolean pad = false, micro = false;
		if(Files.isRegularFile(constants)) {
			Map<?, ?> c = (Map<?, ?>)Yaml.parse(Files.readString(constants));
			micro = c.containsKey("microsam");
			if(c.get("preprocessing") instanceof Map<?, ?> p)
				pad = String.valueOf(p.get("resize")).contains("longest");
		}
		padded = pad;
		microsam = micro;
		List<Model> open = new ArrayList<>();
		try {
			encoder = open(ort, folder.resolve("vision_encoder.onnx"), device, open);
			decoder = open(ort, folder.resolve("mask_decoder.onnx"), device, open);
			single = Files.isRegularFile(folder.resolve("mask_decoder_single.onnx")) ? open(ort, folder.resolve("mask_decoder_single.onnx"), device, open) : null;
			memoryEncoder = open(ort, folder.resolve("memory_encoder.onnx"), device, open);
			memoryAttention = open(ort, folder.resolve("memory_attention.onnx"), device, open);
		} catch(RuntimeException | IOException x) {
			for(Model m : open)
				m.close();
			throw x;
		}
		Path n = folder.getFileName() != null && folder.getFileName().toString().equals("onnx") ? folder.getParent() : folder;
		name = n.getFileName().toString();
	}

	/*
	 * Exports whose learned values of the memory are in the jar (they are not in their download): the file of the values
	 * and the size and SHA-256 of memory_attention.onnx and memory_encoder.onnx. The values are only right for these
	 * weights, so they are used only if both graphs are exactly these.
	 */
	private record Bundled(String name, String resource, long attentionSize, String attentionSha, long encoderSize, String encoderSha) {
	}

	private static final Bundled[] BUNDLED = {
			new Bundled("jax-image-tools/sam21-tiny-video-onnx (facebook/sam2.1-hiera-tiny)", "sam2.1-hiera-tiny.bank_constants.json.gz", 32364264,
					"afd5045a8fe48628d4da49a82b77351a43f7554f1f101a5052ab74aae69e3737", 5586836, "3a97e8ba25180b39e938ab52a0c4d085007b25f3e919f5672d4ecbcdd2ab9ee3")};

	/* The text of bank_constants.json: beside the graphs (or above "onnx"), else the values in the jar for a known export */
	private static String bankConstants(Path folder) throws IOException {
		for(Path f : new Path[]{folder.resolve("bank_constants.json"), folder.getParent() == null ? null : folder.getParent().resolve("bank_constants.json")})
			if(f != null && Files.isRegularFile(f))
				return Files.readString(f);
		Path attention = folder.resolve("memory_attention.onnx"), encoder = folder.resolve("memory_encoder.onnx");
		long as = Files.size(attention), es = Files.size(encoder);
		for(Bundled b : BUNDLED)
			if(b.attentionSize == as && b.encoderSize == es && b.attentionSha.equals(sha256(attention)) && b.encoderSha.equals(sha256(encoder)))
				try (java.io.InputStream in = SamVideo.class.getResourceAsStream(b.resource)) {
					if(in == null)
						throw new OnnxException("The values of " + b.name + " are missing in the jar");
					return new String(new java.util.zip.GZIPInputStream(in).readAllBytes(), java.nio.charset.StandardCharsets.UTF_8);
				}
		throw new OnnxException("bank_constants.json is missing beside " + attention + ".\nThe memory needs its learned values (no_memory_embedding, memory_temporal_positional_encoding,\n"
				+ "tpos_proj_weight, tpos_proj_bias) that belong to the weights of this model. They are in the jar only for\n"
				+ "jax-image-tools/sam21-tiny-video-onnx; micro-sam (jax-image-tools/microsam2-*-onnx) brings them along.");
	}

	private static String sha256(Path f) throws IOException {
		try {
			java.security.MessageDigest md = java.security.MessageDigest.getInstance("SHA-256");
			try (java.io.InputStream in = Files.newInputStream(f)) {
				byte[] buf = new byte[1 << 20];
				for(int r; (r = in.read(buf)) > 0;)
					md.update(buf, 0, r);
			}
			return java.util.HexFormat.of().formatHex(md.digest());
		} catch(java.security.NoSuchAlgorithmException e) {
			throw new IllegalStateException(e);
		}
	}

	private static Model open(Ort ort, Path f, OnnxModel.Device device, List<Model> open) throws IOException {
		if(!Files.isRegularFile(f))
			throw new OnnxException("Missing: " + f);
		Model m = new OnnxModel(ort, f, device);
		open.add(m);
		return m;
	}

	private static Path folder(Path file) {
		Path folder = Files.isDirectory(file) ? file : file.toAbsolutePath().getParent();
		if(!Files.isRegularFile(folder.resolve("memory_attention.onnx")) && Files.isDirectory(folder.resolve("onnx")))
			folder = folder.resolve("onnx");
		return folder;
	}

	/** True if the file (or folder) belongs to a model with memory (the four graphs) */
	public static boolean isVideo(Path file) {
		Path folder = folder(file);
		return Files.isRegularFile(folder.resolve("memory_attention.onnx")) && Files.isRegularFile(folder.resolve("memory_encoder.onnx"))
				&& Files.isRegularFile(folder.resolve("vision_encoder.onnx")) && Files.isRegularFile(folder.resolve("mask_decoder.onnx"));
	}

	private static float[] floats(Object o) {
		if(!(o instanceof List<?> l))
			throw new OnnxException("bank_constants.json: a list is missing");
		float[] v = new float[l.size()];
		for(int i = 0; i < v.length; i++)
			v[i] = ((Number)l.get(i)).floatValue();
		return v;
	}

	private static float[][] matrix(Object o) {
		if(!(o instanceof List<?> l))
			throw new OnnxException("bank_constants.json: a list is missing");
		float[][] v = new float[l.size()][];
		for(int i = 0; i < v.length; i++)
			v[i] = floats(l.get(i));
		return v;
	}

	public String getName() {
		return name;
	}

	/** micro-sam: its intensities are scaled to the 2nd - 98th percentile (see {@link #percentiles}) */
	public boolean isMicroSam() {
		return microsam;
	}

	/** Several points or a box: the decoder with one mask (micro-sam), else the best of three masks */
	public boolean hasSingleMaskDecoder() {
		return single != null;
	}

	/** The 2nd and 98th percentile of values (micro-sam: of the image, or of the whole volume) */
	public static float[] percentiles(float[] v) {
		float[] s = v.clone();
		java.util.Arrays.sort(s);
		return new float[]{quantile(s, 0.02), quantile(s, 0.98)};
	}

	/* As numpy.percentile (linear) */
	private static float quantile(float[] sorted, double q) {
		double p = q * (sorted.length - 1);
		int i = (int)Math.floor(p);
		int j = Math.min(i + 1, sorted.length - 1);
		return (float)(sorted[i] + (sorted[j] - sorted[i]) * (p - i));
	}

	/**
	 * Encodes a slice: the channels red, green, blue with values from 0 to 1; round8: as an image of 8 bit (as Pillow
	 * and the processor of transformers, micro-sam for images), else in float (micro-sam for volumes and series).
	 */
	public Frame encode(float[][] rgb, int width, int height, boolean round8) {
		int iw = SIZE, ih = SIZE;
		if(padded) {
			double s = (double)SIZE / Math.max(width, height);
			iw = Math.max(1, (int)(width * s + 0.5));
			ih = Math.max(1, (int)(height * s + 0.5));
		}
		float[] v = new float[3 * SIZE * SIZE];
		for(int c = 0; c < 3; c++) {
			float[] src = new float[rgb[c].length];
			for(int i = 0; i < src.length; i++)
				src[i] = round8 ? rgb[c][i] * 255 : rgb[c][i];
			float[] r = Resize.image(src, width, height, iw, ih, round8);
			float pad = -MEAN[c] / STD[c]; // padded with 0 before the normalization
			int o = c * SIZE * SIZE;
			java.util.Arrays.fill(v, o, o + SIZE * SIZE, pad);
			for(int y = 0; y < ih; y++)
				for(int x = 0; x < iw; x++) {
					float p = r[y * iw + x];
					v[o + y * SIZE + x] = ((round8 ? p / 255f : p) - MEAN[c]) / STD[c];
				}
		}
		return encode(v, width, height, iw, ih);
	}

	/** Encodes the input of the encoder (3 x 1024 x 1024, normalized); inWidth x inHeight: the image in it (the rest is padding) */
	public Frame encode(float[] pixelValues, int width, int height, int inWidth, int inHeight) {
		Tensor[] out = encoder.run(new Tensor[]{new Tensor(pixelValues, 1, 3, SIZE, SIZE)}, output(encoder, "feats0"), output(encoder, "feats1"), output(encoder, "feats2"),
				output(encoder, "pos2"));
		return new Frame(out[0].data, out[1].data, out[2].data, out[3].data, width, height, inWidth, inHeight);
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

	/** Follows one object through the slices (0 - frames-1) */
	public Tracker tracker(int frames) {
		return new Tracker(frames);
	}

	/** The memory of one object; first {@link #add} on the slice with the prompt, then {@link #track} slice after slice. */
	public final class Tracker {

		private final int frames;
		private int condition = -1;
		private Memory conditionMemory;
		private final Map<Integer, Memory> tracked = new HashMap<>();

		private Tracker(int frames) {
			if(frames < 1)
				throw new IllegalArgumentException("frames: " + frames);
			this.frames = frames;
		}

		/** The slice with the prompt (points, box) */
		public Result add(Frame f, int index, Sam.Prompt p) {
			if(p == null || p.isEmpty())
				throw new OnnxException("No points or box");
			float[] feats2 = f.feats2.clone();
			for(int c = 0; c < HIDDEN; c++)
				for(int i = 0; i < TOKENS; i++)
					feats2[c * TOKENS + i] += noMemory[c];
			Decoded d = decode(f, feats2, p);
			condition = index;
			conditionMemory = memory(f, d, !microsam);
			tracked.remove(index);
			return d.result;
		}

		/** The next slice: forward (index after the ones before) or reverse (index before) */
		public Result track(Frame f, int index, boolean reverse) {
			if(condition < 0)
				throw new IllegalStateException("No slice with a prompt");
			Decoded d = decode(f, condition(f, index, reverse), null);
			tracked.put(index, memory(f, d, false));
			/* The spatial memory is used for 6 slices */
			for(Map.Entry<Integer, Memory> e : tracked.entrySet())
				if(Math.abs(e.getKey() - index) >= MASKMEM) {
					e.getValue().tokens = null;
					e.getValue().pos = null;
				}
			return d.result;
		}

		/** Forgets the tracked slices from - to (micro-sam: those within 7 slices after the prompt before going backward) */
		public void forget(int from, int to) {
			for(int i = from; i <= to; i++)
				tracked.remove(i);
		}

		/* The features of the slice conditioned on the memory */
		private float[] condition(Frame f, int index, boolean reverse) {
			int sign = reverse ? -1 : 1;
			List<float[]> tokens = new ArrayList<>(), pos = new ArrayList<>();
			/* Spatial memory: the slice with the prompt (temporal encoding: last row), then those 6 - 1 slices before */
			tokens.add(conditionMemory.tokens);
			pos.add(withTemporal(conditionMemory.pos, temporal[MASKMEM - 1]));
			for(int offset = MASKMEM - 1; offset > 0; offset--) {
				Memory m = tracked.get(index - sign * offset);
				if(m != null && m.tokens != null) {
					tokens.add(m.tokens);
					pos.add(withTemporal(m.pos, temporal[offset - 1]));
				}
			}
			/* Object pointers: the slice with the prompt if it is not after this one, then up to 15 slices before */
			int most = Math.min(frames, POINTERS);
			List<float[]> pointers = new ArrayList<>();
			List<Integer> offsets = new ArrayList<>();
			if(reverse ? condition >= index : condition <= index) {
				pointers.add(conditionMemory.pointer);
				offsets.add((index - condition) * sign);
			}
			for(int t = 1; t < most; t++) {
				int r = index - sign * t;
				if(r < 0 || r >= frames)
					break;
				Memory m = tracked.get(r);
				if(m != null) {
					pointers.add(m.pointer);
					offsets.add(t);
				}
			}
			int s = tokens.size() * TOKENS, splits = HIDDEN / MEM, np = pointers.size() * splits;
			float[] spatial = new float[s * MEM], spatialPos = new float[s * MEM];
			for(int k = 0; k < tokens.size(); k++) {
				System.arraycopy(tokens.get(k), 0, spatial, k * TOKENS * MEM, TOKENS * MEM);
				System.arraycopy(pos.get(k), 0, spatialPos, k * TOKENS * MEM, TOKENS * MEM);
			}
			float[] pointer = new float[np * MEM], pointerPos = new float[np * MEM];
			for(int k = 0; k < pointers.size(); k++) {
				float[] pe = pointerEncoding(offsets.get(k) / (float)Math.max(1, most - 1));
				for(int j = 0; j < splits; j++) {
					System.arraycopy(pointers.get(k), j * MEM, pointer, (k * splits + j) * MEM, MEM);
					System.arraycopy(pe, 0, pointerPos, (k * splits + j) * MEM, MEM);
				}
			}
			Tensor[] in = new Tensor[memoryAttention.getInputs().size()];
			in[input(memoryAttention, "current_vision_features")] = new Tensor(tokens(f.feats2), TOKENS, 1, HIDDEN);
			in[input(memoryAttention, "current_vision_position_embeddings")] = new Tensor(tokens(f.pos2), TOKENS, 1, HIDDEN);
			in[input(memoryAttention, "spatial_memory")] = new Tensor(spatial, s, 1, MEM);
			in[input(memoryAttention, "spatial_memory_position_embeddings")] = new Tensor(spatialPos, s, 1, MEM);
			in[input(memoryAttention, "pointer_memory")] = new Tensor(pointer, np, 1, MEM);
			in[input(memoryAttention, "pointer_memory_position_embeddings")] = new Tensor(pointerPos, np, 1, MEM);
			float[] out = memoryAttention.run(in, output(memoryAttention, "conditioned_features"))[0].data;
			/* (1, 1, 4096, 256) -> (1, 256, 64, 64) */
			float[] c = new float[HIDDEN * TOKENS];
			for(int i = 0; i < TOKENS; i++)
				for(int ch = 0; ch < HIDDEN; ch++)
					c[ch * TOKENS + i] = out[i * HIDDEN + ch];
			return c;
		}
	}

	private static float[] withTemporal(float[] pos, float[] row) {
		float[] v = new float[pos.length];
		for(int i = 0; i < TOKENS; i++)
			for(int c = 0; c < MEM; c++)
				v[i * MEM + c] = pos[i * MEM + c] + row[c];
		return v;
	}

	/* (1, C, 64, 64) -> (4096, 1, C) */
	private static float[] tokens(float[] f) {
		float[] t = new float[f.length];
		int ch = f.length / TOKENS;
		for(int c = 0; c < ch; c++)
			for(int i = 0; i < TOKENS; i++)
				t[i * ch + c] = f[c * TOKENS + i];
		return t;
	}

	/* The temporal encoding of an object pointer: 1D sine encoding (256) of the normalized offset, projected to 64 */
	private float[] pointerEncoding(float pos) {
		int half = HIDDEN / 2;
		float[] pe = new float[HIDDEN];
		for(int j = 0; j < half; j++) {
			float dim = (float)Math.pow(10000, 2 * (j / 2) / (double)half);
			float a = pos / dim;
			pe[j] = (float)Math.sin(a);
			pe[j + half] = (float)Math.cos(a);
		}
		float[] p = new float[MEM];
		for(int o = 0; o < MEM; o++) {
			double s = tposBias[o];
			for(int j = 0; j < HIDDEN; j++)
				s += tposWeight[o][j] * pe[j];
			p[o] = (float)s;
		}
		return p;
	}

	/* The output of the decoder for the slice: the result, the mask of 1024 x 1024 for the memory, the object pointer */
	private static final class Decoded {

		Result result;
		float[] high, pointer;
		float objectScore;
	}

	private Decoded decode(Frame f, float[] feats2, Sam.Prompt p) {
		List<float[]> q = new ArrayList<>();
		int user = 0;
		if(p == null)
			q.add(new float[]{0, 0, -1}); // no prompt: a padding point
		else {
			if(p.box != null) {
				q.add(new float[]{sx(f, p.box[0]), sy(f, p.box[1]), 2});
				q.add(new float[]{sx(f, p.box[2]), sy(f, p.box[3]), 3});
			}
			for(float[] point : p.points)
				q.add(new float[]{sx(f, point[0]), sy(f, point[1]), point[2]});
			user = q.size();
		}
		/* As SAM 2: three masks (the best one) for none or one point, else one */
		Model m = user > 1 && single != null ? single : decoder;
		int n = q.size();
		float[] xy = new float[n * 2], labels = new float[n];
		for(int i = 0; i < n; i++) {
			xy[2 * i] = q.get(i)[0];
			xy[2 * i + 1] = q.get(i)[1];
			labels[i] = q.get(i)[2];
		}
		Tensor[] in = new Tensor[m.getInputs().size()];
		in[input(m, "feats0")] = new Tensor(f.feats0, 1, 32, 256, 256);
		in[input(m, "feats1")] = new Tensor(f.feats1, 1, 64, 128, 128);
		in[input(m, "feats2")] = new Tensor(feats2, 1, HIDDEN, FEAT, FEAT);
		in[input(m, "input_points")] = new Tensor(xy, 1, 1, n, 2);
		in[input(m, "input_labels")] = new Tensor(labels, 1, 1, n);
		Tensor[] out = m.run(in, output(m, "pred_masks"), output(m, "high_res_masks"), output(m, "iou_scores"), output(m, "object_pointer"), output(m, "object_score_logits"));
		int count = out[0].data.length / (LOW * LOW);
		/* The best predicted IoU; if the graph gives one mask, it has chosen it already */
		float[] iou = out[2].data;
		int best = 0;
		for(int i = 1; i < (count > 1 ? count : iou.length); i++)
			if(iou[i] > iou[best])
				best = i;
		int mi = count > 1 ? best : 0;
		Decoded d = new Decoded();
		float[] low = java.util.Arrays.copyOfRange(out[0].data, mi * LOW * LOW, (mi + 1) * LOW * LOW);
		d.high = java.util.Arrays.copyOfRange(out[1].data, mi * SIZE * SIZE, (mi + 1) * SIZE * SIZE);
		int pointers = out[3].data.length / HIDDEN;
		d.pointer = java.util.Arrays.copyOfRange(out[3].data, (pointers > 1 ? mi : 0) * HIDDEN, ((pointers > 1 ? mi : 0) + 1) * HIDDEN);
		d.objectScore = out[4].data[0];
		d.result = new Result(logits(f, low), f.width, f.height, iou[best], d.objectScore);
		return d;
	}

	/* The memory of a slice; fromPoints: the mask is binarized (transformers for the prompt, not micro-sam) */
	private Memory memory(Frame f, Decoded d, boolean fromPoints) {
		Tensor[] in = new Tensor[memoryEncoder.getInputs().size()];
		in[input(memoryEncoder, "vision_features")] = new Tensor(f.feats2, 1, HIDDEN, FEAT, FEAT);
		in[input(memoryEncoder, "pred_masks_high_res")] = new Tensor(d.high, 1, 1, SIZE, SIZE);
		in[input(memoryEncoder, "object_score_logits")] = new Tensor(new float[]{d.objectScore}, 1, 1);
		in[input(memoryEncoder, "is_mask_from_pts")] = new Tensor(new float[]{fromPoints ? 1 : 0}, 1);
		Tensor[] out = memoryEncoder.run(in, output(memoryEncoder, "memory_tokens"), output(memoryEncoder, "memory_pos_enc"));
		float[] t = out[0].data;
		for(int i = 0; i < t.length; i++)
			t[i] = bfloat16(t[i]); // as transformers stores it
		return new Memory(t, out[1].data, d.pointer);
	}

	/* Rounded to bfloat16 (to the nearest, ties to even) */
	static float bfloat16(float v) {
		int b = Float.floatToRawIntBits(v);
		if((b & 0x7f800000) == 0x7f800000)
			return v; // NaN, infinite
		b += 0x7fff + ((b >>> 16) & 1);
		return Float.intBitsToFloat(b & 0xffff0000);
	}

	private static float sx(Frame f, float x) {
		return x * f.inWidth / f.width;
	}

	private static float sy(Frame f, float y) {
		return y * f.inHeight / f.height;
	}

	/*
	 * The mask (256 x 256) to the image: stretched (transformers, post_process_masks of its processor) in one step;
	 * padded (micro-sam) to 1024 x 1024, without the padding, to the image
	 */
	private float[] logits(Frame f, float[] m) {
		int w = f.width, h = f.height;
		if(!padded)
			return Resize.part(m, 0, 0, LOW, LOW, LOW, w, h, 0, 0, w, h);
		int[] rx = Resize.range(f.inWidth, w, 0, w), ry = Resize.range(f.inHeight, h, 0, h);
		int iw = rx[1] - rx[0] + 1, ih = ry[1] - ry[0] + 1;
		float[] input = Resize.part(m, 0, 0, LOW, LOW, LOW, SIZE, SIZE, rx[0], ry[0], iw, ih);
		return Resize.part(input, rx[0], ry[0], iw, f.inWidth, f.inHeight, w, h, 0, 0, w, h);
	}

	@Override
	public void close() {
		for(Model m : new Model[]{encoder, decoder, single, memoryEncoder, memoryAttention})
			if(m != null)
				m.close();
	}
}
