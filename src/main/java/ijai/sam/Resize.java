package ijai.sam;

/** Scaling of images and masks as the processors of the models do it. */
final class Resize {

	private Resize() {
	}

	/**
	 * An image with values 0 - 255 scaled bilinear with antialiasing as Pillow does it (Image.resize, BILINEAR): first the rows,
	 * then the columns, each time rounded to 8 bit.
	 */
	static float[] image8(float[] src, int w, int h, int nw, int nh) {
		return image(src, w, h, nw, nh, true);
	}

	/** As {@link #image8}; round8 false: in float, not rounded (torch interpolate, bilinear, antialias). */
	static float[] image(float[] src, int w, int h, int nw, int nh, boolean round8) {
		float[] v = src;
		if(nw != w) {
			Coeffs c = new Coeffs(w, nw);
			float[] o = new float[nw * h];
			for(int y = 0; y < h; y++)
				for(int x = 0; x < nw; x++) {
					double s = 0;
					for(int k = 0; k < c.size[x]; k++)
						s += v[y * w + c.min[x] + k] * c.weights[x][k];
					o[y * nw + x] = round8 ? clip8(s) : (float)s;
				}
			v = o;
		} else if(v == src) {
			v = new float[w * h];
			for(int i = 0; i < v.length; i++)
				v[i] = round8 ? clip8(src[i]) : src[i];
		}
		if(nh != h) {
			Coeffs c = new Coeffs(h, nh);
			float[] o = new float[nw * nh];
			for(int y = 0; y < nh; y++)
				for(int x = 0; x < nw; x++) {
					double s = 0;
					for(int k = 0; k < c.size[y]; k++)
						s += v[(c.min[y] + k) * nw + x] * c.weights[y][k];
					o[y * nw + x] = round8 ? clip8(s) : (float)s;
				}
			v = o;
		}
		return v;
	}

	private static float clip8(double v) {
		return (float)Math.max(0, Math.min(255, Math.floor(v + 0.5)));
	}

	/* The weights of the input pixels for each output pixel (Pillow: precompute_coeffs, triangle filter) */
	private static final class Coeffs {

		final int[] min, size;
		final double[][] weights;

		Coeffs(int in, int out) {
			double scale = (double)in / out, filterScale = Math.max(1, scale), support = filterScale;
			min = new int[out];
			size = new int[out];
			weights = new double[out][];
			for(int i = 0; i < out; i++) {
				double centre = (i + 0.5) * scale;
				int lo = Math.max((int)(centre - support + 0.5), 0), hi = Math.min((int)(centre + support + 0.5), in);
				double[] k = new double[Math.max(0, hi - lo)];
				double sum = 0;
				for(int x = 0; x < k.length; x++) {
					double t = Math.abs((x + lo - centre + 0.5) / filterScale);
					k[x] = t < 1 ? 1 - t : 0;
					sum += k[x];
				}
				if(sum != 0)
					for(int x = 0; x < k.length; x++)
						k[x] /= sum;
				min[i] = lo;
				size[i] = k.length;
				weights[i] = k;
			}
		}
	}

	/**
	 * Bilinear as torch.nn.functional.interpolate (align_corners=False, no antialiasing) to the size nw x nh; returns its
	 * top left part of the size cw x ch.
	 */
	static float[] bilinear(float[] src, int w, int h, int nw, int nh, int cw, int ch) {
		return part(src, 0, 0, w, w, h, nw, nh, 0, 0, cw, ch);
	}

	/**
	 * As {@link #bilinear}, the part (x0, y0, cw, ch) of the scaled image; src is the part of the image w x h at sx0, sy0
	 * with the width sw that has all pixels needed (see {@link #range}).
	 */
	static float[] part(float[] src, int sx0, int sy0, int sw, int w, int h, int nw, int nh, int x0, int y0, int cw, int ch) {
		int[] ax0 = new int[cw], ax1 = new int[cw];
		float[] fx = new float[cw];
		axis(w, nw, x0, cw, ax0, ax1, fx);
		int[] ay0 = new int[ch], ay1 = new int[ch];
		float[] fy = new float[ch];
		axis(h, nh, y0, ch, ay0, ay1, fy);
		for(int i = 0; i < cw; i++) {
			ax0[i] -= sx0;
			ax1[i] -= sx0;
		}
		float[] o = new float[cw * ch];
		for(int y = 0; y < ch; y++) {
			int r0 = (ay0[y] - sy0) * sw, r1 = (ay1[y] - sy0) * sw;
			float b = fy[y], a = 1 - b;
			for(int x = 0; x < cw; x++) {
				float top = src[r0 + ax0[x]] * (1 - fx[x]) + src[r0 + ax1[x]] * fx[x];
				float bottom = src[r1 + ax0[x]] * (1 - fx[x]) + src[r1 + ax1[x]] * fx[x];
				o[y * cw + x] = a * top + b * bottom;
			}
		}
		return o;
	}

	/** The first and last pixel of the input (length in) needed for the pixels from .. from + count - 1 of the output (length out) */
	static int[] range(int in, int out, int from, int count) {
		int[] i0 = new int[count], i1 = new int[count];
		float[] f = new float[count];
		axis(in, out, from, count, i0, i1, f);
		return new int[]{i0[0], i1[count - 1]};
	}

	private static void axis(int in, int out, int from, int count, int[] i0, int[] i1, float[] f) {
		double scale = (double)in / out;
		for(int i = 0; i < count; i++) {
			double s = Math.max(0, (from + i + 0.5) * scale - 0.5);
			int a = Math.min((int)s, in - 1);
			i0[i] = a;
			i1[i] = Math.min(a + 1, in - 1);
			f[i] = (float)(s - a);
		}
	}
}
