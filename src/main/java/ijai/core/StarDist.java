package ijai.core;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.stream.IntStream;

/**
 * Objects from the output of a StarDist model (Schmidt, Weigert et al., "Cell Detection with
 * Star-convex Polygons", MICCAI 2018): each pixel has the probability of an object and the distances
 * to its edge along n rays. Of the polygons that overlap, the one with the highest probability is
 * kept. An independent implementation of the published method.
 */
public final class StarDist {

	/** An object: its centre, probability and polygon (pixel centres have whole numbers). */
	public static final class Star {

		public final int x, y;
		public final float probability;
		public final float[] px, py;
		final double area, inner, outer;

		Star(int x, int y, float probability, float[] distances, int from, int rays) {
			this.x = x;
			this.y = y;
			this.probability = probability;
			px = new float[rays];
			py = new float[rays];
			double in = Double.MAX_VALUE, out = 0;
			for(int i = 0; i < rays; i++) {
				double d = distances[from + i], phi = 2 * Math.PI * i / rays;
				px[i] = (float)(x + d * Math.cos(phi));
				py[i] = (float)(y + d * Math.sin(phi));
				in = Math.min(in, d);
				out = Math.max(out, d);
			}
			/* A circle within the polygon (its sides are chords, for similar distances) and one around it */
			inner = in * Math.cos(Math.PI / rays);
			outer = out;
			double a = 0;
			for(int i = 0, j = rays - 1; i < rays; j = i++)
				a += (double)(px[j] - x) * (py[i] - y) - (double)(px[i] - x) * (py[j] - y);
			area = Math.abs(a) / 2;
		}

		/** The area of the polygon in pixels. */
		public double getArea() {
			return area;
		}
	}

	private final double threshold;
	private final int rays;
	/* The candidates: x, y, the probability, the distances */
	private int count;
	private int[] cx = new int[1024], cy = new int[1024];
	private float[] cp = new float[1024], cd;

	StarDist(double threshold, int rays) {
		this.threshold = threshold;
		this.rays = rays;
		cd = new float[1024 * rays];
	}

	/* A pixel of the output; its distances start at from with a step */
	void add(int x, int y, float probability, float[] d, int from, int step) {
		if(!(probability > threshold))
			return;
		if(count == cx.length) {
			int n = (int)Math.min((Integer.MAX_VALUE - 8L) / rays, count * 2L);
			if(n <= count)
				throw new OnnxException("Too many candidates for objects (" + count + "): use a higher threshold or a part of the image");
			cx = Arrays.copyOf(cx, n);
			cy = Arrays.copyOf(cy, n);
			cp = Arrays.copyOf(cp, n);
			cd = Arrays.copyOf(cd, n * rays);
		}
		cx[count] = x;
		cy[count] = y;
		cp[count] = probability;
		for(int i = 0; i < rays; i++)
			cd[count * rays + i] = Math.max(1e-3f, d[from + i * step]);
		count++;
	}

	/** The objects, those with the highest probability first. */
	List<Star> select(double overlap) {
		int n = count;
		Integer[] order = new Integer[n];
		Arrays.setAll(order, i -> i);
		Arrays.parallelSort(order, (a, b) -> Float.compare(cp[b], cp[a]));
		Star[] s = new Star[n];
		IntStream.range(0, n).parallel().forEach(i -> s[i] = new Star(cx[order[i]], cy[order[i]], cp[order[i]], cd, order[i] * rays, rays));
		double largest = 0;
		int width = 0, height = 0;
		for(Star t : s) {
			largest = Math.max(largest, t.outer);
			width = Math.max(width, t.x + 1);
			height = Math.max(height, t.y + 1);
		}
		/* The candidates in cells of a grid */
		int cell = Math.max(8, (int)Math.ceil(largest / 2)), across = width / cell + 1, down = height / cell + 1;
		int[] first = new int[across * down + 1], list = new int[n];
		for(Star t : s)
			first[t.y / cell * across + t.x / cell + 1]++;
		for(int i = 0; i < across * down; i++)
			first[i + 1] += first[i];
		int[] next = first.clone();
		for(int i = 0; i < n; i++)
			list[next[s[i].y / cell * across + s[i].x / cell]++] = i;
		boolean[] suppressed = new boolean[n];
		List<Star> kept = new ArrayList<>();
		for(int i = 0; i < n; i++) {
			if(suppressed[i])
				continue;
			Star a = s[i];
			kept.add(a);
			double reach = a.outer + largest;
			int x0 = (int)Math.max(0, (a.x - reach) / cell), x1 = (int)Math.min(across - 1, (a.x + reach) / cell);
			int y0 = (int)Math.max(0, (a.y - reach) / cell), y1 = (int)Math.min(down - 1, (a.y + reach) / cell);
			int self = i, columns = x1 - x0 + 1;
			IntStream cells = IntStream.range(0, columns * (y1 - y0 + 1));
			/* Each cell is written by one thread only */
			cells.parallel().forEach(k -> {
				int c = (y0 + k / columns) * across + x0 + k % columns;
				for(int q = first[c]; q < first[c + 1]; q++) {
					int j = list[q];
					if(j > self && !suppressed[j] && overlaps(a, s[j], overlap))
						suppressed[j] = true;
				}
			});
		}
		return kept;
	}

	/* True if the common area is more than the fraction of the smaller polygon */
	private static boolean overlaps(Star a, Star b, double fraction) {
		double d = Math.hypot(a.x - b.x, a.y - b.y);
		if(d >= a.outer + b.outer)
			return false;
		double limit = fraction * Math.min(a.area, b.area);
		if(circles(a.inner, b.inner, d) > limit)
			return true;
		if(circles(a.outer, b.outer, d) <= limit)
			return false;
		return common(a, b) > limit;
	}

	/* The common area of two circles with the distance d */
	private static double circles(double r, double q, double d) {
		if(d >= r + q)
			return 0;
		double small = Math.min(r, q);
		if(d <= Math.abs(r - q))
			return Math.PI * small * small;
		double a = (d * d + r * r - q * q) / (2 * d), b = d - a;
		return r * r * Math.acos(Math.max(-1, Math.min(1, a / r))) - a * Math.sqrt(Math.max(0, r * r - a * a))
				+ q * q * Math.acos(Math.max(-1, Math.min(1, b / q))) - b * Math.sqrt(Math.max(0, q * q - b * b));
	}

	/* The common area of two polygons: the common lengths of at least 32 lines across them */
	static double common(Star a, Star b) {
		double y0 = Math.max(min(a.py), min(b.py)), y1 = Math.min(max(a.py), max(b.py));
		if(y0 >= y1)
			return 0;
		int lines = (int)Math.max(32, Math.ceil((y1 - y0) * 2));
		double step = (y1 - y0) / lines, sum = 0;
		double[] u = new double[a.px.length + 1], v = new double[b.px.length + 1];
		for(int i = 0; i < lines; i++) {
			double y = y0 + (i + 0.5) * step;
			int n = crossings(a, y, u), m = crossings(b, y, v);
			for(int j = 0; j + 1 < n; j += 2)
				for(int k = 0; k + 1 < m; k += 2)
					sum += Math.max(0, Math.min(u[j + 1], v[k + 1]) - Math.max(u[j], v[k]));
		}
		return sum * step;
	}

	/* The sorted x of the edges at y */
	private static int crossings(Star s, double y, double[] x) {
		int n = 0, rays = s.px.length;
		for(int i = 0, j = rays - 1; i < rays; j = i++)
			if(s.py[i] <= y != s.py[j] <= y)
				x[n++] = s.px[i] + (y - s.py[i]) * (s.px[j] - s.px[i]) / (s.py[j] - s.py[i]);
		for(int i = 1; i < n; i++) {
			double v = x[i];
			int j = i - 1;
			for(; j >= 0 && x[j] > v; j--)
				x[j + 1] = x[j];
			x[j + 1] = v;
		}
		return n;
	}

	private static double min(float[] v) {
		double m = v[0];
		for(float x : v)
			m = Math.min(m, x);
		return m;
	}

	private static double max(float[] v) {
		double m = v[0];
		for(float x : v)
			m = Math.max(m, x);
		return m;
	}

	/** The label image: 0 the background, i + 1 the pixels of the object i; at overlaps the one with the higher probability. */
	static int[] labels(List<Star> objects, int width, int height) {
		int[] labels = new int[width * height];
		for(int i = objects.size() - 1; i >= 0; i--) {
			Star s = objects.get(i);
			double[] x = new double[s.px.length + 1];
			int y0 = (int)Math.max(0, Math.ceil(min(s.py))), y1 = (int)Math.min(height - 1, Math.floor(max(s.py)));
			for(int y = y0; y <= y1; y++) {
				int n = crossings(s, y, x);
				for(int k = 0; k + 1 < n; k += 2)
					for(int c = (int)Math.max(0, Math.ceil(x[k])); c <= Math.min(width - 1, Math.floor(x[k + 1])); c++)
						labels[y * width + c] = i + 1;
			}
		}
		return labels;
	}
}
