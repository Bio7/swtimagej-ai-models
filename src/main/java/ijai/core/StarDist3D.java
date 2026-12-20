package ijai.core;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.stream.IntStream;

/**
 * Objects from the output of a StarDist model for stacks (Weigert, Schmidt et al., "Star-convex Polyhedra for 3D
 * Object Detection and Segmentation in Microscopy", WACV 2020): each voxel has the probability of an object and the
 * distances to its surface along n rays. Of the polyhedra that overlap, the one with the highest probability is kept.
 * An own implementation of the published method; the directions of the rays are those of the stardist package
 * (BSD 3-clause licence, see THIRD-PARTY-NOTICES.md), as the models need them.
 */
public final class StarDist3D {

	/** The directions of the rays (z, y, x) on a spiral around a sphere, and the triangles between them. */
	static final class Rays {

		final int count;
		final double[] z, y, x;
		final int[][] faces;

		/* anisotropy: the size of the objects in z, y, x in voxels, relative to each other, e.g. 0.5, 1, 1 */
		Rays(int n, double[] anisotropy) {
			count = n;
			z = new double[n];
			y = new double[n];
			x = new double[n];
			double golden = (3 - Math.sqrt(5)) * Math.PI;
			for(int i = 0; i < n; i++) {
				z[i] = -1 + 2.0 * i / (n - 1);
				double r = Math.sqrt(Math.max(0, 1 - z[i] * z[i]));
				y[i] = r * Math.sin(golden * i);
				x[i] = r * Math.cos(golden * i);
			}
			faces = hull(); // stretching doesn't change which points are neighbours
			for(int i = 0; i < n; i++) {
				double a = z[i] / anisotropy[0], b = y[i] / anisotropy[1], c = x[i] / anisotropy[2], l = Math.sqrt(a * a + b * b + c * c);
				z[i] = (float)(a / l);
				y[i] = (float)(b / l);
				x[i] = (float)(c / l);
			}
		}

		/* The triangles with all other points on one side; all points are on a sphere */
		private int[][] hull() {
			List<int[]> list = new ArrayList<>();
			for(int a = 0; a < count; a++)
				for(int b = a + 1; b < count; b++)
					for(int c = b + 1; c < count; c++) {
						double uz = z[b] - z[a], uy = y[b] - y[a], ux = x[b] - x[a], vz = z[c] - z[a], vy = y[c] - y[a], vx = x[c] - x[a];
						double nz = uy * vx - ux * vy, ny = ux * vz - uz * vx, nx = uz * vy - uy * vz;
						boolean above = false, below = false;
						for(int i = 0; i < count && !(above && below); i++) {
							if(i == a || i == b || i == c)
								continue;
							double s = nz * (z[i] - z[a]) + ny * (y[i] - y[a]) + nx * (x[i] - x[a]);
							above |= s > 0;
							below |= s <= 0;
						}
						if(!(above && below))
							list.add(new int[]{a, b, c});
					}
			if(list.size() != 2 * count - 4)
				throw new OnnxException("The surface of " + count + " rays can't be made");
			return list.toArray(new int[0][]);
		}
	}

	/** An object: its centre, probability and the corners of its polyhedron relative to the centre. */
	public static final class Body {

		public final int x, y, z;
		public final float probability;
		final float[] px, py, pz;
		final double volume, inner, outer;

		Body(int x, int y, int z, float probability, float[] distances, int from, Rays rays) {
			this.x = x;
			this.y = y;
			this.z = z;
			this.probability = probability;
			int n = rays.count;
			px = new float[n];
			py = new float[n];
			pz = new float[n];
			double out = 0, in = Double.MAX_VALUE, v = 0;
			for(int i = 0; i < n; i++) {
				float d = distances[from + i];
				pz[i] = (float)(d * rays.z[i]);
				py[i] = (float)(d * rays.y[i]);
				px[i] = (float)(d * rays.x[i]);
				out = Math.max(out, d);
			}
			double[] m = new double[3];
			for(int[] f : rays.faces) {
				int a = f[0], b = f[1], c = f[2];
				normal(pz[b] - pz[a], py[b] - py[a], px[b] - px[a], pz[c] - pz[a], py[c] - py[a], px[c] - px[a], m);
				double det = Math.abs(m[0] * pz[a] + m[1] * py[a] + m[2] * px[a]), l = Math.sqrt(m[0] * m[0] + m[1] * m[1] + m[2] * m[2]);
				v += det / 6;
				in = Math.min(in, l > 0 ? det / l : 0);
			}
			/* A ball within the polyhedron and one around it */
			inner = in;
			outer = out;
			volume = v;
		}

		/** The volume of the polyhedron in voxels. */
		public double getVolume() {
			return volume;
		}
	}

	private static void normal(double uz, double uy, double ux, double vz, double vy, double vx, double[] n) {
		n[0] = uy * vx - ux * vy;
		n[1] = ux * vz - uz * vx;
		n[2] = uz * vy - uy * vz;
	}

	/** The voxels of a polyhedron within a box. */
	private static final class Mask {

		final int x0, y0, z0, w, h, d;
		final long[] bits;

		/* The part of the polyhedron within the limits (included) */
		Mask(Body b, int[][] faces, int lx, int ly, int lz, int hx, int hy, int hz) {
			x0 = Math.max(lx, b.x + (int)Math.ceil(min(b.px)));
			y0 = Math.max(ly, b.y + (int)Math.ceil(min(b.py)));
			z0 = Math.max(lz, b.z + (int)Math.ceil(min(b.pz)));
			w = Math.max(0, Math.min(hx, b.x + (int)Math.floor(max(b.px))) - x0 + 1);
			h = Math.max(0, Math.min(hy, b.y + (int)Math.floor(max(b.py))) - y0 + 1);
			d = Math.max(0, Math.min(hz, b.z + (int)Math.floor(max(b.pz))) - z0 + 1);
			bits = new long[(int)(((long)w * h * d + 63) / 64)];
			if(bits.length == 0)
				return;
			double[][] n = new double[4][3];
			double[] at = new double[4];
			for(int[] f : faces)
				fill(b, f[0], f[1], f[2], n, at);
		}

		/* The tetrahedron of the centre and a triangle: row by row the x that are on the inner side of its 4 planes */
		private void fill(Body b, int i, int j, int k, double[][] n, double[] at) {
			double az = b.pz[i], ay = b.py[i], ax = b.px[i], bz = b.pz[j], by = b.py[j], bx = b.px[j], cz = b.pz[k], cy = b.py[k], cx = b.px[k];
			normal(az, ay, ax, bz, by, bx, n[0]);
			normal(bz, by, bx, cz, cy, cx, n[1]);
			normal(cz, cy, cx, az, ay, ax, n[2]);
			normal(bz - az, by - ay, bx - ax, cz - az, cy - ay, cx - ax, n[3]);
			double det = n[0][0] * cz + n[0][1] * cy + n[0][2] * cx;
			if(det == 0)
				return;
			at[3] = n[3][0] * az + n[3][1] * ay + n[3][2] * ax;
			double side = Math.signum(det);
			int z1 = Math.max(z0, b.z + (int)Math.ceil(Math.min(0, Math.min(az, Math.min(bz, cz))))), z2 = Math.min(z0 + d - 1, b.z + (int)Math.floor(Math.max(0, Math.max(az, Math.max(bz, cz)))));
			int y1 = Math.max(y0, b.y + (int)Math.ceil(Math.min(0, Math.min(ay, Math.min(by, cy))))), y2 = Math.min(y0 + h - 1, b.y + (int)Math.floor(Math.max(0, Math.max(ay, Math.max(by, cy)))));
			for(int z = z1; z <= z2; z++)
				for(int y = y1; y <= y2; y++) {
					double low = x0 - b.x, high = x0 + w - 1 - b.x;
					for(int p = 0; p < 4 && low <= high; p++) {
						/* s * x + t >= 0; the outer plane has the centre on its inner side */
						double g = p < 3 ? side : -Math.signum(at[3]), s = g * n[p][2], t = g * (n[p][0] * (z - b.z) + n[p][1] * (y - b.y) - (p < 3 ? 0 : at[3]));
						if(s > 1e-12)
							low = Math.max(low, -t / s - 1e-6);
						else if(s < -1e-12)
							high = Math.min(high, -t / s + 1e-6);
						else if(t < -1e-9)
							high = Double.NEGATIVE_INFINITY;
					}
					if(low <= high)
						set(((z - z0) * h + y - y0) * w - x0 + b.x, (int)Math.ceil(low), (int)Math.floor(high));
				}
		}

		private void set(int row, int from, int to) {
			for(int x = from; x <= to; x++)
				bits[row + x >> 6] |= 1L << (row + x);
		}

		boolean get(int x, int y, int z) {
			int i = ((z - z0) * h + y - y0) * w + x - x0;
			return (bits[i >> 6] >>> i & 1) != 0;
		}

		/* The number of voxels that are in both; o: within the box of this one */
		long common(Mask o) {
			long n = 0;
			for(int z = 0; z < o.d; z++)
				for(int y = 0; y < o.h; y++)
					for(int x = 0; x < o.w; x++)
						if(o.get(x + o.x0, y + o.y0, z + o.z0) && get(x + o.x0, y + o.y0, z + o.z0))
							n++;
			return n;
		}
	}

	private final double threshold;
	private final Rays rays;
	/* The candidates: x, y, z, the probability, the distances */
	private int count;
	private int[] position = new int[3 * 256];
	private float[] cp = new float[256], cd;

	StarDist3D(double threshold, int rays, double[] anisotropy) {
		this.threshold = threshold;
		this.rays = new Rays(rays, anisotropy);
		cd = new float[256 * rays];
	}

	/* A voxel of the output; its distances start at from with a step */
	void add(int x, int y, int z, float probability, float[] d, int from, int step) {
		if(!(probability > threshold))
			return;
		if(count == cp.length) {
			int n = (int)Math.min((Integer.MAX_VALUE - 8L) / rays.count, count * 2L);
			if(n <= count || 4.0 * n * rays.count > Runtime.getRuntime().maxMemory())
				throw new OnnxException("Too many candidates for objects (" + count + "): use a higher threshold or a part of the image");
			position = Arrays.copyOf(position, 3 * n);
			cp = Arrays.copyOf(cp, n);
			cd = Arrays.copyOf(cd, n * rays.count);
		}
		position[3 * count] = x;
		position[3 * count + 1] = y;
		position[3 * count + 2] = z;
		cp[count] = probability;
		for(int i = 0; i < rays.count; i++)
			cd[count * rays.count + i] = Math.max(1e-3f, d[from + i * step]);
		count++;
	}

	/** The objects, those with the highest probability first. */
	List<Body> select(double overlap) {
		int n = count;
		Integer[] order = new Integer[n];
		Arrays.setAll(order, i -> i);
		Arrays.parallelSort(order, (a, b) -> Float.compare(cp[b], cp[a]));
		Body[] s = new Body[n];
		IntStream.range(0, n).parallel().forEach(i -> {
			int k = order[i];
			s[i] = new Body(position[3 * k], position[3 * k + 1], position[3 * k + 2], cp[k], cd, k * rays.count, rays);
		});
		cd = null; // the bodies have them
		double largest = 0;
		int width = 0, height = 0, depth = 0;
		for(Body t : s) {
			largest = Math.max(largest, t.outer);
			width = Math.max(width, t.x);
			height = Math.max(height, t.y);
			depth = Math.max(depth, t.z);
		}
		/* The candidates in cells of a grid */
		int cell = Math.max(8, (int)Math.ceil(largest / 2)), across = width / cell + 1, down = height / cell + 1, deep = depth / cell + 1;
		int[] first = new int[across * down * deep + 1], list = new int[n], place = new int[n];
		for(int i = 0; i < n; i++) {
			place[i] = (s[i].z / cell * down + s[i].y / cell) * across + s[i].x / cell;
			first[place[i] + 1]++;
		}
		for(int i = 0; i + 1 < first.length; i++)
			first[i + 1] += first[i];
		int[] next = first.clone();
		for(int i = 0; i < n; i++)
			list[next[place[i]]++] = i;
		boolean[] suppressed = new boolean[n];
		List<Body> kept = new ArrayList<>();
		for(int i = 0; i < n; i++) {
			if(suppressed[i])
				continue;
			Body a = s[i];
			kept.add(a);
			double reach = a.outer + largest;
			int x0 = (int)Math.max(0, (a.x - reach) / cell), x1 = (int)Math.min(across - 1, (a.x + reach) / cell);
			int y0 = (int)Math.max(0, (a.y - reach) / cell), y1 = (int)Math.min(down - 1, (a.y + reach) / cell);
			int z0 = (int)Math.max(0, (a.z - reach) / cell), z1 = (int)Math.min(deep - 1, (a.z + reach) / cell);
			List<Integer> near = new ArrayList<>();
			for(int z = z0; z <= z1; z++)
				for(int y = y0; y <= y1; y++)
					for(int c = (z * down + y) * across + x0; c <= (z * down + y) * across + x1; c++)
						for(int q = first[c]; q < first[c + 1]; q++)
							if(list[q] > i && !suppressed[list[q]])
								near.add(list[q]);
			if(near.isEmpty())
				continue;
			Mask mask = new Mask(a, rays.faces, Integer.MIN_VALUE, Integer.MIN_VALUE, Integer.MIN_VALUE, Integer.MAX_VALUE, Integer.MAX_VALUE, Integer.MAX_VALUE);
			near.parallelStream().forEach(j -> {
				if(overlaps(a, mask, s[j], overlap))
					suppressed[j] = true;
			});
		}
		return kept;
	}

	/* True if the common volume is more than the fraction of the smaller one */
	private boolean overlaps(Body a, Mask mask, Body b, double fraction) {
		double dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z, d = Math.sqrt(dx * dx + dy * dy + dz * dz);
		if(d >= a.outer + b.outer)
			return false;
		double limit = fraction * Math.min(a.volume, b.volume);
		if(balls(a.inner, b.inner, d) > limit)
			return true;
		if(balls(a.outer, b.outer, d) <= limit)
			return false;
		return mask.common(new Mask(b, rays.faces, mask.x0, mask.y0, mask.z0, mask.x0 + mask.w - 1, mask.y0 + mask.h - 1, mask.z0 + mask.d - 1)) > limit;
	}

	/* The common volume of two balls with the distance d */
	private static double balls(double r, double q, double d) {
		if(d >= r + q)
			return 0;
		double small = Math.min(r, q);
		if(d <= Math.abs(r - q))
			return 4 * Math.PI / 3 * small * small * small;
		double c = r + q - d;
		return Math.PI * c * c * (d * d + 2 * d * (r + q) - 3 * (r - q) * (r - q)) / (12 * d);
	}

	private static float min(float[] v) {
		float m = 0;
		for(float x : v)
			m = Math.min(m, x);
		return m;
	}

	private static float max(float[] v) {
		float m = 0;
		for(float x : v)
			m = Math.max(m, x);
		return m;
	}

	/** The label stack: 0 the background, i + 1 the voxels of the object i; at overlaps the one with the higher probability. */
	int[] labels(List<Body> objects, int width, int height, int depth) {
		int[] labels = new int[width * height * depth];
		/* Slices by turns: no voxel is written by two threads */
		int parts = Math.min(depth, 4 * Runtime.getRuntime().availableProcessors());
		IntStream.range(0, parts).parallel().forEach(p -> {
			int from = (int)((long)depth * p / parts), to = (int)((long)depth * (p + 1) / parts) - 1;
			for(int i = objects.size() - 1; i >= 0; i--) {
				Mask m = new Mask(objects.get(i), rays.faces, 0, 0, from, width - 1, height - 1, to);
				for(int z = m.z0; z < m.z0 + m.d; z++)
					for(int y = m.y0; y < m.y0 + m.h; y++)
						for(int x = m.x0; x < m.x0 + m.w; x++)
							if(m.get(x, y, z))
								labels[(z * height + y) * width + x] = i + 1;
			}
		});
		return labels;
	}
}
