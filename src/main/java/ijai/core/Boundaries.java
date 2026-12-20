package ijai.core;

import java.util.Arrays;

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

	private Boundaries() {
	}

	/**
	 * The labels 1, 2, ... (0: background); objects: their scores, or null; gap: two parts are separate if the gap
	 * between them is narrower than this part of the smaller one (0 - 1).
	 */
	static int[] segment(float[] objects, float[] borders, int w, int h, float threshold, float gap, int minSize) {
		int n = w * h;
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
				spaces(core, labels, w, h, gap);
			else
				components(core, labels, w, h);
		} else {
			boolean[] space = new boolean[n];
			for(int i = 0; i < n; i++)
				space[i] = borders[i] < threshold;
			spaces(space, labels, w, h, gap);
			remove(labels, minSize); // what is left there grows into them
		}
		grow(labels, borders, mask, w, h);
		remove(labels, minSize);
		return labels;
	}

	/* The connected pixels (8 neighbours) */
	private static void components(boolean[] in, int[] labels, int w, int h) {
		int[] stack = new int[1024];
		int next = 0;
		for(int i = 0; i < in.length; i++) {
			if(!in[i] || labels[i] != 0)
				continue;
			int top = 0;
			labels[i] = ++next;
			stack[top++] = i;
			while(top > 0) {
				int p = stack[--top], x = p % w, y = p / w;
				for(int yy = Math.max(0, y - 1); yy <= Math.min(h - 1, y + 1); yy++)
					for(int xx = Math.max(0, x - 1); xx <= Math.min(w - 1, x + 1); xx++) {
						int q = yy * w + xx;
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

	/* The parts between the borders: from the points far from a border outwards */
	private static void spaces(boolean[] space, int[] labels, int w, int h, float gap) {
		float[] distance = distance(space, w, h);
		int count = 0;
		for(float d : distance)
			if(d > 0)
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
			int i = (int)o, x = i % w, y = i / w, own = 0;
			for(int yy = Math.max(0, y - 1); yy <= Math.min(h - 1, y + 1); yy++)
				for(int xx = Math.max(0, x - 1); xx <= Math.min(w - 1, x + 1); xx++) {
					int l = labels[yy * w + xx];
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
	}

	private static int root(int[] parent, int i) {
		while(parent[i] != i)
			i = parent[i] = parent[parent[i]];
		return i;
	}

	/* The distance of each pixel to the next border (0: a border); P. Felzenszwalb, D. Huttenlocher 2012 */
	private static float[] distance(boolean[] space, int w, int h) {
		double far = 4.0 * (w + h) * (w + h);
		float[] d = new float[w * h];
		int m = Math.max(w, h);
		double[] f = new double[m], g = new double[m], z = new double[m + 1];
		int[] v = new int[m];
		double[] squares = new double[w * h];
		for(int i = 0; i < squares.length; i++)
			squares[i] = space[i] ? far : 0;
		for(int x = 0; x < w; x++) {
			for(int y = 0; y < h; y++)
				f[y] = squares[y * w + x];
			line(f, g, v, z, h);
			for(int y = 0; y < h; y++)
				squares[y * w + x] = g[y];
		}
		for(int y = 0; y < h; y++) {
			System.arraycopy(squares, y * w, f, 0, w);
			line(f, g, v, z, w);
			for(int x = 0; x < w; x++)
				d[y * w + x] = (float)Math.sqrt(g[x]);
		}
		return d;
	}

	private static void line(double[] f, double[] g, int[] v, double[] z, int n) {
		int k = 0;
		v[0] = 0;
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
			g[q] = (double)(q - v[k]) * (q - v[k]) + f[v[k]];
		}
	}

	private static double cut(double[] f, int q, int p) {
		return (f[q] + (double)q * q - f[p] - (double)p * p) / (2.0 * q - 2.0 * p);
	}

	/* Watershed: the labels grow over the pixels (4 neighbours) with the weakest borders first, within the mask */
	private static void grow(int[] labels, float[] borders, boolean[] mask, int w, int h) {
		Heap heap = new Heap();
		for(int i = 0; i < labels.length; i++)
			if(labels[i] != 0)
				heap.add(borders[i], i);
		while(heap.size > 0) {
			int i = heap.remove(), x = i % w;
			if(i >= w)
				grow(i - w, i, labels, borders, mask, heap);
			if(x > 0)
				grow(i - 1, i, labels, borders, mask, heap);
			if(x < w - 1)
				grow(i + 1, i, labels, borders, mask, heap);
			if(i < labels.length - w)
				grow(i + w, i, labels, borders, mask, heap);
		}
	}

	private static void grow(int to, int from, int[] labels, float[] borders, boolean[] mask, Heap heap) {
		if(labels[to] == 0 && (mask == null || mask[to])) {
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
