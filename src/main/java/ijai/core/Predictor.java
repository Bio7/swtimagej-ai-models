package ijai.core;

import java.util.Arrays;

/**
 * Runs a model on an image or a signal of any size: scales the values, cuts overlapping tiles, runs the
 * model and puts the results together. Doesn't need ImageJ, e.g. for a chromatogram:
 *
 * <pre>
 * Ort ort = Ort.load(library);
 * ModelSpec spec = ModelSpec.read(Path.of("peaks.json"));
 * try (Model model = new OnnxModel(ort, spec.file, OnnxModel.Device.CPU)) {
 * 	Result r = new Predictor(model, spec).predict(Source.signal(intensities), null);
 * 	for(Result.Range peak : r.getRanges())
 * 		...
 * }
 * </pre>
 */
public final class Predictor {

	/** Gets the progress (0 - 1); returns false to cancel. */
	public interface Progress {

		boolean update(double fraction);
	}

	private final Model model;
	private final ModelSpec spec;
	private final int[] outputs;
	private final Detector detector;
	/* The positions of the axes in the shapes; -1: none */
	private final int inB, inC, inX, inY;

	public Predictor(Model model, ModelSpec spec) {
		this.model = model;
		this.spec = spec;
		spec.complete(model);
		inB = spec.inputAxes.indexOf('b');
		inC = spec.inputAxes.indexOf('c');
		inX = spec.inputAxes.indexOf('x');
		inY = spec.inputAxes.indexOf('y');
		if(spec.type.isDetector()) {
			detector = new Detector(model, spec);
			outputs = null;
			return;
		}
		if(model.getInputs().size() != 1)
			throw new OnnxException("The model has " + model.getInputs().size() + " inputs " + model.getInputs() + ": only models with one input are supported");
		detector = null;
		int out = model.findOutput(spec.output);
		if(spec.type == ModelSpec.Output.STARDIST && model.getOutputs().size() > 1 && channels(out) <= 1) {
			/* The probability and the distances as two outputs */
			int distances = -1;
			for(int i = 0; i < model.getOutputs().size(); i++)
				if(channels(i) >= 8)
					distances = i;
			if(distances < 0)
				throw new OnnxException("The outputs of the model are not those of StarDist: " + model.getOutputs());
			outputs = new int[]{out, distances};
		} else
			outputs = new int[]{out};
	}

	private long channels(int output) {
		long[] s = model.getOutputs().get(output).shape;
		int c = spec.outputAxes.indexOf('c');
		return c < 0 || c >= s.length ? 1 : s[c];
	}

	public ModelSpec getSpec() {
		return spec;
	}

	/* The tiles along an axis: their starts, size, and the limits of the parts that are used */
	static final class Tiles {

		final int size;
		final int[] start, limit;

		Tiles(int length, int fixed, int tile, int min, int multiple, int overlap) {
			int s = fixed > 0 ? fixed : length <= tile ? Math.max(min, up(length, multiple)) : Math.max(min, up(Math.max(tile, 2 * overlap + multiple), multiple));
			s = fixed > 0 ? s : up(s, multiple);
			size = s;
			if(length <= s) {
				start = new int[]{0};
				limit = new int[]{0, length};
				return;
			}
			int step = Math.max(multiple, (s - Math.min(2 * overlap, s / 2)) / multiple * multiple);
			int last = up(length - s, multiple), n = (last + step - 1) / step + 1;
			start = new int[n];
			limit = new int[n + 1];
			for(int i = 0; i < n; i++)
				start[i] = Math.min(last, i * step);
			for(int i = 1; i < n; i++)
				limit[i] = (start[i] + start[i - 1] + s) / 2 / multiple * multiple;
			limit[n] = length;
		}

		static int up(int v, int multiple) {
			return (v + multiple - 1) / multiple * multiple;
		}
	}

	/** Runs the model on the image or signal (one that is closed or cancelled by progress: an exception). */
	public Result predict(Source source, Progress progress) {
		int w = source.getWidth(), h = source.getHeight(), n = spec.channels;
		if(spec.isSignal() && h != 1)
			throw new OnnxException("The model " + spec.name + " is for signals (one row), not for images");
		if(spec.isSignal() && spec.type == ModelSpec.Output.BOUNDARIES)
			throw new OnnxException("Objects from borders are for images, not for signals");
		if((long)w * h > Integer.MAX_VALUE - 8)
			throw new OnnxException("The image is too large: " + w + " x " + h);
		int[] channel = new int[n];
		if(source.getChannels() != n && source.getChannels() != 1)
			throw new OnnxException("The model needs " + n + " channels, the image has " + source.getChannels());
		for(int i = 0; i < n; i++)
			channel[i] = source.getChannels() == 1 ? 0 : spec.bgr ? n - 1 - i : i;
		Preprocessing scale = new Preprocessing(spec.preprocessing, source, channel);
		if(detector != null)
			return detector.predict(source, scale, channel, progress);
		int multiple = spec.multiple;
		while(true) {
			Tiles tx = new Tiles(w, spec.fixedWidth, spec.tile, spec.minTile, multiple, spec.overlap);
			Tiles ty = spec.isSignal() ? new Tiles(1, 1, 1, 1, 1, 0) : new Tiles(h, spec.fixedHeight, spec.tile, spec.minTile, multiple, spec.overlap);
			Collector all = new Collector(w, h);
			int count = tx.start.length * ty.start.length, grid = 1;
			for(int i = 0; i < count && grid > 0; i++) {
				if(progress != null && !progress.update((double)i / count))
					throw new OnnxException("Cancelled");
				int cx = i % tx.start.length, cy = i / tx.start.length;
				Tensor[] out = model.run(new Tensor[]{input(source, scale, channel, tx.start[cx], ty.start[cy], tx.size, ty.size)}, outputs);
				grid = all.add(out, tx, ty, cx, cy, multiple);
			}
			if(grid <= 0) {
				multiple *= -grid; // StarDist with a grid: the tiles must fit it
				continue;
			}
			if(progress != null)
				progress.update(1);
			return all.result();
		}
	}

	/* A tile of the input; outside of the image its mirrored pixels */
	private Tensor input(Source source, Preprocessing scale, int[] channel, int x0, int y0, int tw, int th) {
		long[] shape = new long[spec.inputAxes.length()];
		Arrays.fill(shape, 1);
		int n = channel.length;
		shape[inX] = tw;
		if(inY >= 0)
			shape[inY] = th;
		if(inC >= 0)
			shape[inC] = n;
		else if(n != 1)
			throw new OnnxException("The input of the model has no axis for " + n + " channels");
		if(inB >= 0)
			shape[inB] = 1;
		int sx = step(shape, inX), sy = inY < 0 ? 0 : step(shape, inY), sc = inC < 0 ? 0 : step(shape, inC);
		if((long)tw * th * n > Integer.MAX_VALUE - 8)
			throw new OnnxException("The tiles are too large: " + tw + " x " + th);
		float[] data = new float[tw * th * n];
		int w = source.getWidth(), h = source.getHeight(), rw = Math.min(tw, w - x0), rh = Math.min(th, h - y0);
		/* The mirrored pixels may be before the tile (the last one of a row) */
		int ax = Math.max(0, Math.min(x0, w - (tw - rw) - 1)), ay = Math.max(0, Math.min(y0, h - (th - rh) - 1));
		int aw = x0 + rw - ax, ah = y0 + rh - ay;
		float[] region = null;
		for(int c = 0; c < n; c++) {
			if(c == 0 || channel[c] != channel[c - 1])
				region = source.read(channel[c], ax, ay, aw, ah);
			for(int y = 0; y < th; y++) {
				int row = (mirror(y0 + y, h) - ay) * aw, to = c * sc + y * sy;
				for(int x = 0; x < tw; x++)
					data[to + x * sx] = scale.apply(region[row + mirror(x0 + x, w) - ax], c);
			}
		}
		return new Tensor(data, shape);
	}

	/* ... 2 1 0 1 2 ... (as "reflect" of numpy) */
	private static int mirror(int i, int n) {
		if(i < n)
			return i;
		if(n == 1)
			return 0;
		int p = 2 * (n - 1);
		i %= p;
		return i < n ? i : p - i;
	}

	static int step(long[] shape, int axis) {
		long s = 1;
		for(int i = axis + 1; i < shape.length; i++)
			s *= shape[i];
		return (int)s;
	}

	/* Puts the parts of the tiles together */
	private final class Collector {

		final Result r;
		final int w, h;
		StarDist stars;

		Collector(int w, int h) {
			this.w = w;
			this.h = h;
			r = new Result(spec, w, h);
		}

		/* Returns the grid of the output (1), or the negative factor that the tiles must be a multiple of */
		int add(Tensor[] out, Tiles tx, Tiles ty, int cx, int cy, int multiple) {
			Tensor t = out[0];
			String axes = spec.outputAxes;
			if(t.shape.length != axes.length())
				throw new OnnxException("The output " + t + " doesn't fit the axes \"" + axes + "\"");
			int iX = axes.indexOf('x'), iY = axes.indexOf('y'), iC = axes.indexOf('c');
			if(iX < 0)
				throw new OnnxException("The output axes \"" + axes + "\" have no x");
			int ow = (int)t.shape[iX], oh = iY < 0 ? 1 : (int)t.shape[iY], n = iC < 0 ? 1 : (int)t.shape[iC];
			if((long)ow * oh * n != t.data.length)
				throw new OnnxException("The output " + t + " doesn't fit the axes \"" + axes + "\"");
			int sx = step(t.shape, iX), sy = iY < 0 ? 0 : step(t.shape, iY), sc = iC < 0 ? 0 : step(t.shape, iC);
			int x0 = tx.limit[cx], x1 = tx.limit[cx + 1], y0 = ty.limit[cy], y1 = ty.limit[cy + 1], ox = tx.start[cx], oy = ty.start[cy];
			if(spec.type == ModelSpec.Output.STARDIST) {
				int grid = tx.size / ow;
				if(grid < 1 || grid * ow != tx.size || grid * oh != ty.size)
					throw new OnnxException("The output " + t + " doesn't fit the tile " + tx.size + " x " + ty.size);
				if(multiple % grid != 0 && tx.start.length * ty.start.length > 1)
					return -grid;
				Tensor d = out.length > 1 ? out[1] : t;
				int rays = out.length > 1 ? (int)d.shape[iC] : n - 1, dx = step(d.shape, iX), dy = step(d.shape, iY), dc = step(d.shape, iC);
				if(rays < 3)
					throw new OnnxException("The output " + t + " is not the one of a StarDist model (the probability and the distances)");
				if(stars == null)
					stars = new StarDist(spec.threshold, rays);
				for(int y = (y0 + grid - 1) / grid * grid; y < y1; y += grid)
					for(int x = (x0 + grid - 1) / grid * grid; x < x1; x += grid) {
						/* As in StarDist: not at the outermost 2 pixels of the output */
						if(x < 2 * grid || y < 2 * grid || x >= w - 2 * grid || y >= h - 2 * grid)
							continue;
						int px = (x - ox) / grid, py = (y - oy) / grid;
						stars.add(x, y, t.data[py * sy + px * sx], d.data, py * dy + px * dx + (out.length > 1 ? 0 : dc), dc);
					}
				return 1;
			}
			boolean classes = spec.type == ModelSpec.Output.CLASSES, numbers = classes && n == 1 && model.getOutputs().get(outputs[0]).isInteger();
			if(classes && r.classes == null) {
				r.classes = new short[w * h];
				r.confidence = new float[w * h];
				r.classCount = Math.max(n == 1 ? 2 : n, spec.classNames.size());
			} else if(!classes && r.maps == null) {
				if((long)w * h * n * 4 > Runtime.getRuntime().maxMemory())
					throw new OnnxException("The output (" + n + " x " + w + " x " + h + " values) is too large for the memory");
				r.maps = new float[n][w * h];
			}
			double fx = (double)ow / tx.size, fy = (double)oh / ty.size;
			boolean same = ow == tx.size && oh == ty.size;
			float[] v = new float[n];
			for(int y = y0; y < y1; y++)
				for(int x = x0; x < x1; x++) {
					int to = y * w + x;
					if(same) {
						int from = (y - oy) * sy + (x - ox) * sx;
						for(int c = 0; c < n; c++)
							v[c] = t.data[from + c * sc];
					} else
						sample(t.data, ow, oh, sx, sy, sc, (x - ox + 0.5) * fx - 0.5, (y - oy + 0.5) * fy - 0.5, numbers, v);
					if(classes)
						classify(v, numbers, to);
					else {
						activate(v);
						for(int c = 0; c < n; c++)
							r.maps[c][to] = (float)(v[c] * (spec.type == ModelSpec.Output.MAP ? spec.outputScale : 1));
					}
				}
			return 1;
		}

		/* The output is smaller (or larger) than the image: between its pixels */
		private void sample(float[] d, int ow, int oh, int sx, int sy, int sc, double x, double y, boolean nearest, float[] v) {
			x = Math.max(0, Math.min(ow - 1, x));
			y = Math.max(0, Math.min(oh - 1, y));
			if(nearest) {
				v[0] = d[(int)Math.round(y) * sy + (int)Math.round(x) * sx];
				return;
			}
			int ix = (int)x, iy = (int)y, nx = ix + 1 < ow ? sx : 0, ny = iy + 1 < oh ? sy : 0, p = iy * sy + ix * sx;
			double ax = x - ix, ay = y - iy;
			for(int c = 0; c < v.length; c++, p += sc)
				v[c] = (float)((d[p] * (1 - ax) + d[p + nx] * ax) * (1 - ay) + (d[p + ny] * (1 - ax) + d[p + ny + nx] * ax) * ay);
		}

		private void classify(float[] v, boolean numbers, int to) {
			int best = 0;
			if(numbers) {
				best = Math.max(0, Math.min(Short.MAX_VALUE, Math.round(v[0])));
				r.confidence[to] = 1;
				r.classCount = Math.max(r.classCount, best + 1);
			} else {
				activate(v);
				if(v.length == 1) {
					best = v[0] > spec.threshold ? 1 : 0; // two classes as one probability
					r.confidence[to] = best == 1 ? v[0] : 1 - v[0];
				} else {
					for(int c = 1; c < v.length; c++)
						if(v[c] > v[best])
							best = c;
					r.confidence[to] = v[best];
				}
			}
			r.classes[to] = (short)best;
		}

		private void activate(float[] v) {
			if(spec.activation.equals("sigmoid"))
				for(int c = 0; c < v.length; c++)
					v[c] = (float)(1 / (1 + Math.exp(-v[c])));
			else if(spec.activation.equals("softmax")) {
				double max = Double.NEGATIVE_INFINITY, sum = 0;
				for(float x : v)
					max = Math.max(max, x);
				for(float x : v)
					sum += Math.exp(x - max);
				for(int c = 0; c < v.length; c++)
					v[c] = (float)(Math.exp(v[c] - max) / sum);
			}
		}

		Result result() {
			if(spec.type == ModelSpec.Output.BOUNDARIES && Math.max(spec.objects, spec.borders) >= r.maps.length)
				throw new OnnxException("The model has only " + r.maps.length + " output channels, the description says: objects " + spec.objects + ", borders " + spec.borders + " (the first: 0)");
			if(spec.type == ModelSpec.Output.STARDIST) {
				r.stars = stars.select(spec.overlapThreshold);
				if(spec.minSize > 1)
					r.stars.removeIf(s -> s.getArea() < spec.minSize);
			}
			return r;
		}
	}
}
