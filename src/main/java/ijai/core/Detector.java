package ijai.core;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;

/**
 * Objects from detection and segmentation models. The layouts of the output of YOLO models (n
 * boxes, c classes, m mask coefficients):
 * <ul>
 * <li>[1, 4 + c + m, n]: x, y, width, height, the scores of the classes (versions 8, 9, 11, 12),</li>
 * <li>[1, n, 5 + c + m]: the same with the score of an object before the classes (versions 5, 7),</li>
 * <li>[1, n, 6 + m]: x0, y0, x1, y1, score, class: without duplicates (exported with them removed).</li>
 * </ul>
 * Segmentation models have a second output [1, m, h, w]: the mask of an object is the sum of these
 * images times its coefficients, where it is larger than 0.
 * <p>
 * YOLOX: [1, n, 5 + c] with the boxes relative to the cells of grids with the distances 8, 16 and 32.
 * <p>
 * RT-DETR: 300 objects without duplicates, as
 * <ul>
 * <li>labels [1, n], boxes [1, n, 4] (corners) and scores [1, n], with the size of the image as a second input,</li>
 * <li>logits [1, n, c] and boxes [1, n, 4] (x, y, width, height from 0 to 1), as of transformers,</li>
 * <li>one output [1, n, 4 + c]: the boxes from 0 to 1 and the scores.</li>
 * </ul>
 * The whole image is scaled to the size of the model: with its aspect ratio and grey borders, YOLOX in
 * the upper left corner, RT-DETR without its aspect ratio. Or it is cut into overlapping tiles in full
 * resolution, for small objects in large images. An independent implementation.
 */
final class Detector {

	/* The grey of the borders (of 255), the side of the model input if it is not fixed, the most objects of a tile */
	private static final int GREY = 114, SIZE = 640, MAX_OBJECTS = 1000;

	private final Model model;
	private final ModelSpec spec;
	private final ModelSpec.Output type;
	/* The inputs: the image, the size (-1: none) */
	private final int image;
	/* The outputs with the boxes, the mask images, RT-DETR: the scores or logits, the labels (-1: none) */
	private int boxes = -1, masks = -1, scores = -1, labels = -1;

	Detector(Model model, ModelSpec spec) {
		this.model = model;
		this.spec = spec;
		type = spec.type;
		image = imageInput(model);
		if(spec.inputAxes.length() != 4 || spec.isSignal())
			throw new OnnxException("Detection models have an input with 4 axes, this one has \"" + spec.inputAxes + "\"");
		int inputs = model.getInputs().size();
		if(inputs > 2 || inputs == 2 && (type != ModelSpec.Output.RTDETR || model.getInputs().get(1 - image).shape.length != 2))
			throw new OnnxException("The inputs of the model are not supported: " + model.getInputs());
		if(type == ModelSpec.Output.RTDETR && model.getOutputs().size() > 1) {
			boxes = detrBoxes(model);
			for(int i = 0; i < model.getOutputs().size() && boxes >= 0; i++) {
				Model.Port p = model.getOutputs().get(i);
				if(i != boxes && p.shape.length == 3 && scores < 0)
					scores = i;
				if(p.shape.length == 2 && p.isInteger())
					labels = i;
			}
			for(int i = 0; i < model.getOutputs().size() && labels >= 0; i++)
				if(model.getOutputs().get(i).shape.length == 2 && i != labels)
					scores = i;
			if(boxes < 0 || scores < 0)
				throw new OnnxException("The outputs of the model are not those of RT-DETR: " + model.getOutputs());
			return;
		}
		for(int i = model.getOutputs().size() - 1; i >= 0; i--) {
			int rank = model.getOutputs().get(i).shape.length;
			if(rank == 3)
				boxes = i;
			else if(rank == 4)
				masks = i;
		}
		if(boxes < 0)
			throw new OnnxException("The outputs of the model are not those of a detection model: " + model.getOutputs());
	}

	/* The input with the image: the first one with 4 axes */
	static int imageInput(Model model) {
		for(int i = 0; i < model.getInputs().size(); i++)
			if(model.getInputs().get(i).shape.length == 4)
				return i;
		return 0;
	}

	/* The output of RT-DETR with the boxes, or -1 */
	private static int detrBoxes(Model model) {
		for(int i = 0; i < model.getOutputs().size(); i++) {
			Model.Port p = model.getOutputs().get(i);
			if(p.shape.length == 3 && (p.shape[2] == 4 || p.name.contains("boxes")))
				return i;
		}
		return -1;
	}

	/** The type of a detection model by its shapes and metadata, or null if it is none. */
	static ModelSpec.Output find(Model model) {
		long[] in = model.getInputs().get(imageInput(model)).shape;
		List<Model.Port> out = model.getOutputs();
		if(in.length != 4)
			return null;
		if(String.valueOf(model.getMetadata("description")).contains("RT-DETR") && out.size() == 1)
			return ModelSpec.Output.RTDETR;
		if(model.getMetadata("names") != null)
			return ModelSpec.Output.YOLO;
		if(out.size() > 1 && detrBoxes(model) >= 0)
			return ModelSpec.Output.RTDETR;
		if(out.size() == 1 && out.get(0).shape.length == 3 && in[2] > 0 && in[3] > 0 && out.get(0).shape[1] == cells((int)in[3], (int)in[2]))
			return ModelSpec.Output.YOLOX;
		return fits(model) ? ModelSpec.Output.YOLO : null;
	}

	/* The number of cells of the grids of YOLOX */
	private static int cells(int w, int h) {
		return (w / 8) * (h / 8) + (w / 16) * (h / 16) + (w / 32) * (h / 32);
	}

	private static boolean fits(Model model) {
		long[] in = model.getInputs().get(0).shape, out = model.getOutputs().get(0).shape;
		return in.length == 4 && out.length == 3 && model.getOutputs().size() <= 2 && !model.getOutputs().get(0).isInteger()
				&& Math.min(out[1], out[2]) >= 6 && Math.max(out[1], out[2]) >= 20;
	}

	/* The part of the image in a run: pixel = (x - padX) / scaleX + startX */
	private static final class View {

		double scaleX = 1, scaleY = 1;
		int startX, startY, padX, padY, width, height, tile;
		/* The size of the scaled image within the input */
		int usedW, usedH;
	}

	Result predict(Source source, Preprocessing scale, int[] channel, Predictor.Progress progress) {
		int w = source.getWidth(), h = source.getHeight();
		int side = Predictor.Tiles.up(spec.tile > 0 ? spec.tile : SIZE, spec.multiple);
		int tw = spec.fixedWidth > 0 ? spec.fixedWidth : side, th = spec.fixedHeight > 0 ? spec.fixedHeight : side;
		List<View> views = new ArrayList<>();
		if(spec.fit) {
			View v = new View();
			double r = Math.min((double)tw / w, (double)th / h);
			boolean corner = type == ModelSpec.Output.YOLOX, stretch = type == ModelSpec.Output.RTDETR;
			v.usedW = stretch ? tw : Math.max(1, corner ? (int)(w * r) : (int)Math.rint(w * r));
			v.usedH = stretch ? th : Math.max(1, corner ? (int)(h * r) : (int)Math.rint(h * r));
			v.scaleX = (double)v.usedW / w;
			v.scaleY = (double)v.usedH / h;
			v.padX = corner ? 0 : (int)Math.rint((tw - v.usedW) / 2.0 - 0.1);
			v.padY = corner ? 0 : (int)Math.rint((th - v.usedH) / 2.0 - 0.1);
			v.width = w;
			v.height = h;
			views.add(v);
		} else {
			int[] xs = starts(w, tw, spec.overlap), ys = starts(h, th, spec.overlap);
			for(int y : ys)
				for(int x : xs) {
					View v = new View();
					v.startX = x;
					v.startY = y;
					v.width = v.usedW = Math.min(tw, w - x);
					v.height = v.usedH = Math.min(th, h - y);
					v.tile = views.size();
					views.add(v);
				}
		}
		List<Detection> all = new ArrayList<>();
		for(View v : views) {
			if(progress != null && !progress.update((double)v.tile / views.size()))
				throw new OnnxException("Cancelled");
			Tensor in = input(source, scale, channel, v, tw, th);
			Tensor[] inputs = {in};
			if(model.getInputs().size() == 2) {
				/* The boxes are wanted in pixels of the input */
				inputs = new Tensor[2];
				inputs[image] = in;
				inputs[1 - image] = new Tensor(new float[]{tw, th}, 1, 2);
			}
			if(scores >= 0) {
				Tensor[] out = model.run(inputs, labels < 0 ? new int[]{boxes, scores} : new int[]{boxes, scores, labels});
				all.addAll(objects(detr(out, tw, th), null, null, null, v, tw, th, w, h));
			} else {
				Tensor[] out = model.run(inputs, masks < 0 ? new int[]{boxes} : new int[]{boxes, masks});
				all.addAll(decode(out[0], masks < 0 ? null : out[1], v, tw, th, w, h));
			}
		}
		if(progress != null)
			progress.update(1);
		all.sort(Comparator.comparingDouble(d -> -d.score));
		Result r = new Result(spec, w, h, 1, 1);
		r.detections = views.size() > 1 ? merge(all) : all;
		if(spec.minSize > 1)
			r.detections.removeIf(d -> d.getSize() < spec.minSize);
		return r;
	}

	/* The starts of the tiles: equal distances, at least the overlap (at most half a tile) */
	static int[] starts(int length, int tile, int overlap) {
		if(length <= tile)
			return new int[]{0};
		int step = Math.max(1, tile - Math.min(overlap, tile / 2)), n = (length - tile + step - 1) / step + 1;
		int[] s = new int[n];
		for(int i = 0; i < n; i++)
			s[i] = (int)((long)(length - tile) * i / (n - 1));
		return s;
	}

	private Tensor input(Source source, Preprocessing scale, int[] channel, View v, int tw, int th) {
		int n = channel.length;
		long[] shape = {1, 1, 1, 1};
		int iC = spec.inputAxes.indexOf('c'), iX = spec.inputAxes.indexOf('x'), iY = spec.inputAxes.indexOf('y');
		if(iC < 0)
			throw new OnnxException("The input axes \"" + spec.inputAxes + "\" have no channels");
		shape[iC] = n;
		shape[iX] = tw;
		shape[iY] = th;
		int sc = Predictor.step(shape, iC), sx = Predictor.step(shape, iX), sy = Predictor.step(shape, iY);
		float[] data = new float[Math.multiplyExact(Math.multiplyExact(tw, th), n)];
		boolean same = v.scaleX == 1 && v.scaleY == 1;
		float[] region = null;
		for(int c = 0; c < n; c++) {
			float grey = scale.apply(GREY, c);
			if(c == 0 || channel[c] != channel[c - 1])
				region = source.read(channel[c], v.startX, v.startY, v.width, v.height);
			if(type == ModelSpec.Output.RTDETR && !same) {
				float[] p = smooth(region, v.width, v.height, tw, th);
				for(int y = 0; y < th; y++)
					for(int x = 0; x < tw; x++)
						data[c * sc + y * sy + x * sx] = scale.apply(p[y * tw + x], c);
				continue;
			}
			float[] p = region;
			int cc = c;
			java.util.stream.IntStream.range(0, th).parallel().forEach(y -> {
				for(int x = 0; x < tw; x++) {
					int ux = x - v.padX, uy = y - v.padY;
					float q = grey;
					if(ux >= 0 && uy >= 0 && ux < v.usedW && uy < v.usedH)
						q = scale.apply(same ? p[uy * v.width + ux] : bilinear(p, v.width, v.height, (ux + 0.5) / v.scaleX - 0.5, (uy + 0.5) / v.scaleY - 0.5), cc);
					data[cc * sc + y * sy + x * sx] = q;
				}
			});
		}
		return new Tensor(data, shape);
	}

	/* Scaled with a triangle filter which is as wide as a pixel of the result (as Pillow and torchvision) */
	static float[] smooth(float[] p, int w, int h, int tw, int th) {
		float[][] kx = weights(w, tw), ky = weights(h, th);
		float[] a = new float[tw * h], b = new float[tw * th];
		java.util.stream.IntStream.range(0, h).parallel().forEach(y -> {
			for(int x = 0; x < tw; x++) {
				float s = 0;
				for(int k = 1, from = y * w + (int)kx[x][0]; k < kx[x].length; k++)
					s += kx[x][k] * p[from + k - 1];
				a[y * tw + x] = s;
			}
		});
		java.util.stream.IntStream.range(0, th).parallel().forEach(y -> {
			for(int k = 1, from = (int)ky[y][0]; k < ky[y].length; k++)
				for(int x = 0; x < tw; x++)
					b[y * tw + x] += ky[y][k] * a[(from + k - 1) * tw + x];
		});
		return b;
	}

	/* For each pixel of the result: the first pixel and the weights */
	private static float[][] weights(int n, int t) {
		float[][] k = new float[t][];
		double scale = (double)n / t, support = Math.max(1, scale);
		for(int i = 0; i < t; i++) {
			double centre = (i + 0.5) * scale, sum = 0;
			int from = Math.max(0, (int)(centre - support + 0.5)), to = Math.min(n, (int)(centre + support + 0.5));
			double[] v = new double[to - from];
			for(int j = 0; j < v.length; j++)
				sum += v[j] = Math.max(0, 1 - Math.abs(from + j + 0.5 - centre) / support);
			k[i] = new float[v.length + 1];
			k[i][0] = from;
			for(int j = 0; j < v.length; j++)
				k[i][j + 1] = (float)(v[j] / sum);
		}
		return k;
	}

	private static float bilinear(float[] p, int w, int h, double x, double y) {
		x = Math.max(0, Math.min(w - 1, x));
		y = Math.max(0, Math.min(h - 1, y));
		int ix = (int)x, iy = (int)y, nx = Math.min(w - 1, ix + 1), ny = Math.min(h - 1, iy + 1);
		double ax = x - ix, ay = y - iy;
		return (float)((p[iy * w + ix] * (1 - ax) + p[iy * w + nx] * ax) * (1 - ay) + (p[ny * w + ix] * (1 - ax) + p[ny * w + nx] * ax) * ay);
	}

	/* ---- the output ---- */

	/* The objects of RT-DETR: x0, y0, x1, y1 in the input, the score, the class, the number; out: boxes, scores, labels */
	private List<double[]> detr(Tensor[] out, int tw, int th) {
		int n = out[0].data.length / 4, classes = out[1].data.length / Math.max(1, n);
		float[] b = out[0].data, s = out[1].data;
		if(classes < 1 || classes * n != s.length || out.length > 2 && (out[2].data.length != n || classes != 1))
			throw new OnnxException("The outputs " + out[0] + ", " + out[1] + " are not those of RT-DETR");
		List<double[]> found = new ArrayList<>();
		for(int i = 0; i < n; i++) {
			int best = 0;
			for(int c = 1; c < classes; c++)
				if(s[i * classes + c] > s[i * classes + best])
					best = c;
			double score = value(s[i * classes + best], out.length == 2);
			if(score > spec.threshold)
				found.add(out.length > 2 ? new double[]{b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3], score, out[2].data[i], i}
						: centred(b[4 * i] * tw, b[4 * i + 1] * th, b[4 * i + 2] * tw, b[4 * i + 3] * th, score, best, i));
		}
		found.sort(Comparator.comparingDouble(q -> -q[4]));
		return found;
	}

	private static double[] centred(double x, double y, double w, double h, double score, int c, int i) {
		return new double[]{x - w / 2, y - h / 2, x + w / 2, y + h / 2, score, c, i};
	}

	/* The objects of a run, the best first, in pixels of the image */
	private List<Detection> decode(Tensor t, Tensor protos, View v, int tw, int th, int w, int h) {
		if(t.shape.length != 3 || t.shape[0] != 1)
			throw new OnnxException("The output " + t + " is not the one of a detection model");
		int a = (int)t.shape[1], b = (int)t.shape[2], m = protos == null ? 0 : (int)protos.shape[1], nc = spec.classNames.size();
		boolean rows, object = false, ready = false; // rows: [n, features]; object: the score of an object; ready: without duplicates
		if(type != ModelSpec.Output.YOLO) {
			rows = true;
			object = type == ModelSpec.Output.YOLOX;
			if(nc > 0 && b != (object ? 5 : 4) + nc)
				throw new OnnxException("The output " + t + " doesn't fit " + nc + " classes: are all classes in the description?");
		} else if(spec.noDuplicates && b >= 6 + m)
			rows = ready = true;
		else if(nc > 0 && a == 4 + nc + m)
			rows = false;
		else if(b == 6 + m && a <= 1000)
			rows = ready = true;
		else if(nc > 0 && b == 5 + nc + m)
			rows = object = true;
		else if(nc > 0 && b == 4 + nc + m)
			rows = true;
		else if(nc > 0)
			throw new OnnxException("The output " + t + " doesn't fit " + nc + " classes" + (m > 0 ? " and " + m + " mask images" : "")
					+ ": are all classes in the description?");
		else {
			/* The classes are not known: versions 5 and 7 have the boxes in rows */
			rows = a > b;
			object = rows;
		}
		int n = rows ? a : b, features = rows ? b : a, stepBox = rows ? b : 1, stepFeature = rows ? 1 : b;
		int first = object ? 5 : 4, classes = ready ? 1 : features - first - m;
		if(classes < 1)
			throw new OnnxException("The output " + t + " is not the one of a detection model");
		float[] d = t.data;
		if(type == ModelSpec.Output.YOLOX)
			ungrid(d, n, b, tw, th);
		boolean relative = type == ModelSpec.Output.RTDETR;
		boolean sigmoid = spec.activation.equals("sigmoid");
		/* x0, y0, x1, y1 in the input, the score, the class, the number of the box */
		List<double[]> found = new ArrayList<>();
		for(int i = 0; i < n; i++) {
			int p = i * stepBox, best = 0;
			double score;
			if(ready) {
				score = d[p + 4 * stepFeature];
				best = Math.round(d[p + 5 * stepFeature]);
			} else {
				for(int c = 1; c < classes; c++)
					if(d[p + (first + c) * stepFeature] > d[p + (first + best) * stepFeature])
						best = c;
				score = value(d[p + (first + best) * stepFeature], sigmoid);
				if(object)
					score *= value(d[p + 4 * stepFeature], sigmoid);
			}
			if(!(score > spec.threshold))
				continue;
			double x = d[p], y = d[p + stepFeature], x1 = d[p + 2 * stepFeature], y1 = d[p + 3 * stepFeature];
			if(ready)
				found.add(new double[]{x, y, x1, y1, score, best, i});
			else
				found.add(relative ? centred(x * tw, y * th, x1 * tw, y1 * th, score, best, i) : centred(x, y, x1, y1, score, best, i));
		}
		found.sort(Comparator.comparingDouble(q -> -q[4]));
		List<double[]> kept = ready || relative ? found : suppress(found);
		return objects(kept, t, protos, new int[]{stepBox, stepFeature, ready ? 6 : first + classes, m}, v, tw, th, w, h);
	}

	/* YOLOX: from positions in the cells to pixels of the input (if the model doesn't do it) */
	private static void ungrid(float[] d, int n, int step, int tw, int th) {
		if(n != cells(tw, th))
			throw new OnnxException("The output of the model (" + n + " boxes) is not the one of YOLOX for " + tw + " x " + th + " pixels");
		float max = 0;
		for(int i = 0; i < n; i++)
			max = Math.max(max, Math.max(d[i * step], d[i * step + 1]));
		if(max > Math.min(tw, th) / 4f) // the centres of the last cells
			return;
		int i = 0;
		for(int s = 8; s <= 32; s *= 2)
			for(int y = 0; y < th / s; y++)
				for(int x = 0; x < tw / s; x++, i += step) {
					d[i] = (d[i] + x) * s;
					d[i + 1] = (d[i + 1] + y) * s;
					d[i + 2] = (float)Math.exp(d[i + 2]) * s;
					d[i + 3] = (float)Math.exp(d[i + 3]) * s;
				}
	}

	/* From the input to the image, with the masks; layout: the steps in t, the first and the number of the coefficients */
	private List<Detection> objects(List<double[]> kept, Tensor t, Tensor protos, int[] layout, View v, int tw, int th, int w, int h) {
		if(kept.size() > MAX_OBJECTS)
			kept = kept.subList(0, MAX_OBJECTS);
		Detection[] result = new Detection[kept.size()];
		List<double[]> list = kept;
		java.util.stream.IntStream.range(0, result.length).parallel().forEach(k -> {
			double[] q = list.get(k);
			double x0 = Math.max(0, Math.min(w, (q[0] - v.padX) / v.scaleX + v.startX)), y0 = Math.max(0, Math.min(h, (q[1] - v.padY) / v.scaleY + v.startY));
			double x1 = Math.max(0, Math.min(w, (q[2] - v.padX) / v.scaleX + v.startX)), y1 = Math.max(0, Math.min(h, (q[3] - v.padY) / v.scaleY + v.startY));
			/* Cut by an inner edge of the tile: the next tile has the whole object (if it isn't larger than the overlap) */
			if(!spec.fit && (cut(q[0], q[2], v.startX > 0, v.startX + tw < w, tw) && q[2] - q[0] < spec.overlap
					|| cut(q[1], q[3], v.startY > 0, v.startY + th < h, th) && q[3] - q[1] < spec.overlap))
				return;
			int[] bounds = Detection.bounds(x0, y0, x1, y1, w, h);
			if(bounds[2] < 1 || bounds[3] < 1)
				return;
			byte[] mask = null;
			if(protos != null) {
				float[] coefficients = new float[layout[3]];
				for(int c = 0; c < coefficients.length; c++)
					coefficients[c] = t.data[(int)q[6] * layout[0] + (layout[2] + c) * layout[1]];
				mask = mask(protos, coefficients, bounds, v, tw, th);
			}
			result[k] = new Detection(x0, y0, x1, y1, (float)q[4], (int)q[5], v.tile, bounds, mask);
		});
		List<Detection> out = new ArrayList<>(Arrays.asList(result));
		out.removeIf(o -> o == null);
		return out;
	}

	private static boolean cut(double from, double to, boolean before, boolean after, int size) {
		return before && from < 2 || after && to > size - 2;
	}

	private static double value(double v, boolean sigmoid) {
		return sigmoid ? 1 / (1 + Math.exp(-v)) : v;
	}

	/* Of the boxes of a class that overlap (common area / area of both) only the one with the best score */
	private List<double[]> suppress(List<double[]> list) {
		List<double[]> kept = new ArrayList<>();
		for(double[] q : list) {
			boolean keep = true;
			double area = (q[2] - q[0]) * (q[3] - q[1]);
			for(double[] k : kept) {
				if(k[5] != q[5])
					continue;
				double cw = Math.min(q[2], k[2]) - Math.max(q[0], k[0]), ch = Math.min(q[3], k[3]) - Math.max(q[1], k[1]);
				if(cw > 0 && ch > 0 && cw * ch > spec.overlapThreshold * (area + (k[2] - k[0]) * (k[3] - k[1]) - cw * ch)) {
					keep = false;
					break;
				}
			}
			if(keep)
				kept.add(q);
			if(kept.size() >= MAX_OBJECTS)
				break;
		}
		return kept;
	}

	/* The same object in several tiles (sorted by the score): also a part of it within a larger box */
	private List<Detection> merge(List<Detection> list) {
		double largest = 1;
		for(Detection d : list)
			largest = Math.max(largest, Math.max(d.x1 - d.x0, d.y1 - d.y0));
		/* The kept ones in cells of a grid by their centres */
		java.util.Map<Long, List<Detection>> cells = new java.util.HashMap<>();
		List<Detection> kept = new ArrayList<>();
		for(Detection d : list) {
			long cx = (long)((d.x0 + d.x1) / 2 / largest), cy = (long)((d.y0 + d.y1) / 2 / largest);
			boolean keep = true;
			for(long y = cy - 1; y <= cy + 1 && keep; y++)
				for(long x = cx - 1; x <= cx + 1 && keep; x++)
					for(Detection k : cells.getOrDefault(y << 32 | x & 0xffffffffL, List.of())) {
						if(k.tile == d.tile || k.classNumber != d.classNumber)
							continue;
						double common = k.common(d);
						if(common > 0.5 * Math.min(k.area(), d.area())) {
							keep = false;
							break;
						}
					}
			if(keep) {
				kept.add(d);
				cells.computeIfAbsent(cy << 32 | cx & 0xffffffffL, q -> new ArrayList<>()).add(d);
			}
		}
		return kept;
	}

	/* The pixels of the box where the sum of the mask images times the coefficients is larger than 0 */
	private static byte[] mask(Tensor protos, float[] coefficients, int[] b, View v, int tw, int th) {
		int ph = (int)protos.shape[2], pw = (int)protos.shape[3];
		double fx = (double)pw / tw, fy = (double)ph / th;
		/* The part of the mask images under the box */
		double left = px(b[0], v.startX, v.scaleX, v.padX, fx), right = px(b[0] + b[2] - 1, v.startX, v.scaleX, v.padX, fx);
		double top = px(b[1], v.startY, v.scaleY, v.padY, fy), bottom = px(b[1] + b[3] - 1, v.startY, v.scaleY, v.padY, fy);
		int x0 = clamp((int)Math.floor(left), pw), x1 = clamp((int)Math.floor(right) + 1, pw), y0 = clamp((int)Math.floor(top), ph), y1 = clamp((int)Math.floor(bottom) + 1, ph);
		int cw = x1 - x0 + 1, ch = y1 - y0 + 1;
		float[] sum = new float[cw * ch];
		for(int c = 0; c < coefficients.length; c++)
			for(int y = 0; y < ch; y++)
				for(int x = 0, from = (c * ph + y0 + y) * pw + x0; x < cw; x++)
					sum[y * cw + x] += coefficients[c] * protos.data[from + x];
		byte[] mask = new byte[b[2] * b[3]];
		for(int y = 0; y < b[3]; y++)
			for(int x = 0; x < b[2]; x++)
				if(bilinear(sum, cw, ch, px(b[0] + x, v.startX, v.scaleX, v.padX, fx) - x0, px(b[1] + y, v.startY, v.scaleY, v.padY, fy) - y0) > 0)
					mask[y * b[2] + x] = (byte)255;
		return mask;
	}

	/* The position of a pixel of the image in the mask images */
	private static double px(int pixel, int start, double scale, int pad, double factor) {
		return ((pixel - start + 0.5) * scale + pad) * factor - 0.5;
	}

	private static int clamp(int i, int n) {
		return Math.max(0, Math.min(n - 1, i));
	}
}
