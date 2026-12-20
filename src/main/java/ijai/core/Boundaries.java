package ijai.core;

import java.util.Arrays;
import java.util.stream.IntStream;

/**
 * Separate objects from models that give the borders of objects, which may touch each other.
 * <ul>
 * <li>Objects and borders: where the objects are clearly stronger than the borders are the cores, they grow up to
 * the borders within the objects (the method of the models of bioimage.io for nuclei and cells). With a gap above 0
 * also the cores are divided at their narrow parts.</li>
 * <li>Borders alone (e.g. cell walls): the space between them is divided at its narrow parts, so that small gaps in
 * a border don't join two cells, and grows into the borders.</li>
 * </ul>
 */
final class Boundaries {

	/* The inner part: this part of the largest distance to the border */
	private static final float INNER = 0.5f;

	private Boundaries() {
	}

	/**
	 * The labels 1, 2, ... (0: background); objects: their scores, or null; d: the slices, dz: their distance in
	 * pixels; gap: two parts are separate if the gap between them is narrower than this part of the smaller one (0 - 1).
	 */
	static int[] segment(float[] objects, float[] borders, int w, int h, int d, double dz, float threshold, float gap, int minSize) {
		int n = w * h * d;
		int[] labels = new int[n];
		boolean[] mask = null;
		if(objects != null) {
			mask = new boolean[n];
			boolean[] core = new boolean[n];
			for(int i = 0; i < n; i++) {
				mask[i] = objects[i] > threshold;
				core[i] = mask[i] && objects[i] - borders[i] > threshold;
			}
			if(gap > 0)
				spaces(core, labels, w, h, d, dz, gap, 1);
			else
				components(core, labels, w, h, d);
		} else {
			boolean[] space = new boolean[n];
			for(int i = 0; i < n; i++)
				space[i] = borders[i] < threshold;
			spaces(space, labels, w, h, d, dz, gap, minSize); // what is too small grows into them
		}
		grow(labels, borders, mask, w, h, d);
		remove(labels, minSize);
		return labels;
	}

	/* The connected pixels (8 neighbours, in a stack 26) */
	private static void components(boolean[] in, int[] labels, int w, int h, int d) {
		int[] stack = new int[1024];
		int next = 0, wh = w * h;
		for(int i = 0; i < in.length; i++) {
			if(!in[i] || labels[i] != 0)
				continue;
			int top = 0;
			labels[i] = ++next;
			stack[top++] = i;
			while(top > 0) {
				int p = stack[--top], z = p / wh, y = p % wh / w, x = p % wh % w;
				for(int zz = Math.max(0, z - 1); zz <= Math.min(d - 1, z + 1); zz++)
					for(int yy = Math.max(0, y - 1); yy <= Math.min(h - 1, y + 1); yy++)
						for(int xx = Math.max(0, x - 1); xx <= Math.min(w - 1, x + 1); xx++) {
							int q = zz * wh + yy * w + xx;
							if(!in[q] || labels[q] != 0)
								continue;
							labels[q] = next;
							if(top == stack.length)
								stack = Arrays.copyOf(stack, top * 2);
							stack[top++] = q;
						}
			}
		}
	}

	/*
	 * The parts between the borders: from the points far from a border outwards. Only their inner parts get labels: near
	 * a gap the distance doesn't tell to which one a pixel belongs, there the watershed follows the borders.
	 */
	private static void spaces(boolean[] space, int[] labels, int w, int h, int d, double dz, float gap, int minSize) {
		float[] distance = distance(space, w, h, d, dz);
		int count = 0, wh = w * h;
		for(float v : distance)
			if(v > 0)
				count++;
		long[] order = new long[count];
		for(int i = 0, k = 0; i < distance.length; i++)
			if(distance[i] > 0)
				order[k++] = (long)(Integer.MAX_VALUE - Float.floatToIntBits(distance[i])) << 32 | i;
		Arrays.parallelSort(order);
		int[] parent = new int[1024];
		float[] peak = new float[1024];
		int next = 0;
		for(long o : order) {
			int i = (int)o, z = i / wh, y = i % wh / w, x = i % wh % w, own = 0;
			for(int zz = Math.max(0, z - 1); zz <= Math.min(d - 1, z + 1); zz++)
				for(int yy = Math.max(0, y - 1); yy <= Math.min(h - 1, y + 1); yy++)
					for(int xx = Math.max(0, x - 1); xx <= Math.min(w - 1, x + 1); xx++) {
						int l = labels[zz * wh + yy * w + xx];
						if(l == 0)
							continue;
						l = root(parent, l);
						if(own == 0)
							own = l;
						else if(l != own && distance[i] >= gap * Math.min(peak[l], peak[own])) {
							int a = peak[own] >= peak[l] ? own : l, b = a == own ? l : own;
							parent[b] = a;
							own = a;
						} else if(peak[l] > peak[own])
							own = l;
					}
			if(own == 0) {
				own = ++next;
				if(next == parent.length) {
					parent = Arrays.copyOf(parent, next * 2);
					peak = Arrays.copyOf(peak, next * 2);
				}
				parent[own] = own;
				peak[own] = distance[i];
			}
			labels[i] = own;
		}
		for(int i = 0; i < labels.length; i++)
			if(labels[i] != 0)
				labels[i] = root(parent, labels[i]);
		remove(labels, minSize);
		Arrays.fill(peak, 0);
		for(int i = 0; i < labels.length; i++)
			peak[labels[i]] = Math.max(peak[labels[i]], distance[i]);
		for(int i = 0; i < labels.length; i++)
			if(distance[i] < INNER * peak[labels[i]])
				labels[i] = 0;
	}

	private static int root(int[] parent, int i) {
		while(parent[i] != i)
			i = parent[i] = parent[parent[i]];
		return i;
	}

	/* The distance of each pixel to the next border (0: a border); P. Felzenszwalb, D. Huttenlocher 2012 */
	private static float[] distance(boolean[] space, int w, int h, int d, double dz) {
		float far = (float)(4.0 * (w + h + d * dz) * (w + h + d * dz));
		float[] squares = new float[space.length];
		for(int i = 0; i < squares.length; i++)
			squares[i] = space[i] ? far : 0;
		int wh = w * h;
		IntStream.range(0, d).parallel().forEach(z -> {
			for(int x = 0; x < w; x++)
				line(squares, z * wh + x, w, h, 1);
			for(int y = 0; y < h; y++)
				line(squares, z * wh + y * w, 1, w, 1);
		});
		if(d > 1)
			IntStream.range(0, wh).parallel().forEach(i -> line(squares, i, wh, d, dz));
		for(int i = 0; i < squares.length; i++)
			squares[i] = (float)Math.sqrt(squares[i]);
		return squares;
	}

	/* n values from start on, step: the distance of two values in the array, size: in the image */
	private static void line(float[] values, int start, int step, int n, double size) {
		double[] f = new double[n], z = new double[n + 1];
		int[] v = new int[n];
		double s2 = size * size;
		for(int i = 0; i < n; i++)
			f[i] = values[start + i * step] / s2;
		int k = 0;
		z[0] = Double.NEGATIVE_INFINITY;
		z[1] = Double.POSITIVE_INFINITY;
		for(int q = 1; q < n; q++) {
			double s = cut(f, q, v[k]);
			while(s <= z[k])
				s = cut(f, q, v[--k]);
			v[++k] = q;
			z[k] = s;
			z[k + 1] = Double.POSITIVE_INFINITY;
		}
		k = 0;
		for(int q = 0; q < n; q++) {
			while(z[k + 1] < q)
				k++;
			values[start + q * step] = (float)(((double)(q - v[k]) * (q - v[k]) + f[v[k]]) * s2);
		}
	}

	private static double cut(double[] f, int q, int p) {
		return (f[q] + (double)q * q - f[p] - (double)p * p) / (2.0 * q - 2.0 * p);
	}

	/* Watershed: the labels grow over the pixels (4 neighbours, 6 in a stack) with the weakest borders first, within the mask */
	private static void grow(int[] labels, float[] borders, boolean[] mask, int w, int h, int d) {
		Heap heap = new Heap();
		int wh = w * h, n = labels.length;
		for(int i = 0; i < n; i++) {
			if(labels[i] == 0)
				continue;
			int x = i % wh % w, y = i % wh / w;
			if(i >= wh && free(i - wh, labels, mask) || y > 0 && free(i - w, labels, mask) || x > 0 && free(i - 1, labels, mask) || x < w - 1 && free(i + 1, labels, mask)
					|| y < h - 1 && free(i + w, labels, mask) || i < n - wh && free(i + wh, labels, mask))
				heap.add(borders[i], i);
		}
		while(heap.size > 0) {
			int i = heap.remove(), x = i % wh % w, y = i % wh / w;
			if(i >= wh)
				grow(i - wh, i, labels, borders, mask, heap);
			if(y > 0)
				grow(i - w, i, labels, borders, mask, heap);
			if(x > 0)
				grow(i - 1, i, labels, borders, mask, heap);
			if(x < w - 1)
				grow(i + 1, i, labels, borders, mask, heap);
			if(y < h - 1)
				grow(i + w, i, labels, borders, mask, heap);
			if(i < n - wh)
				grow(i + wh, i, labels, borders, mask, heap);
		}
	}

	private static boolean free(int i, int[] labels, boolean[] mask) {
		return labels[i] == 0 && (mask == null || mask[i]);
	}

	private static void grow(int to, int from, int[] labels, float[] borders, boolean[] mask, Heap heap) {
		if(free(to, labels, mask)) {
			labels[to] = labels[from];
			heap.add(borders[to], to);
		}
	}

	/* The smallest value first, of the same ones the oldest */
	private static final class Heap {

		long[] key = new long[4096];
		int[] pixel = new int[4096];
		int size, age;

		void add(float value, int p) {
			if(size == key.length) {
				key = Arrays.copyOf(key, size * 2);
				pixel = Arrays.copyOf(pixel, size * 2);
			}
			long k = (long)Float.floatToIntBits(value > 0 ? value : 0) << 32 | age++ & 0xffffffffL;
			int i = size++;
			while(i > 0 && key[(i - 1) / 2] > k) {
				key[i] = key[(i - 1) / 2];
				pixel[i] = pixel[(i - 1) / 2];
				i = (i - 1) / 2;
			}
			key[i] = k;
			pixel[i] = p;
		}

		int remove() {
			int first = pixel[0], p = pixel[--size], i = 0;
			long k = key[size];
			while(2 * i + 1 < size) {
				int c = 2 * i + 1;
				if(c + 1 < size && key[c + 1] < key[c])
					c++;
				if(key[c] >= k)
					break;
				key[i] = key[c];
				pixel[i] = pixel[c];
				i = c;
			}
			key[i] = k;
			pixel[i] = p;
			return first;
		}
	}

	/* Without the small ones, numbered from 1 in the order of their first pixels */
	private static void remove(int[] labels, int minSize) {
		int max = 0;
		for(int l : labels)
			max = Math.max(max, l);
		int[] size = new int[max + 1], number = new int[max + 1];
		for(int l : labels)
			size[l]++;
		int next = 0;
		for(int i = 0; i < labels.length; i++) {
			int l = labels[i];
			if(l == 0)
				continue;
			if(number[l] == 0 && size[l] >= minSize)
				number[l] = ++next;
			labels[i] = number[l];
		}
	}
}
