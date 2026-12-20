package ijai.core;

import java.util.Arrays;
import java.util.List;

/**
 * The scaling of the input as the model expects it. Steps that depend on the image (percentiles, mean)
 * use the whole image, so that all its tiles are scaled in the same way.
 */
final class Preprocessing {

	/* Images with more values: the percentiles and means of every n-th row and column */
	private static final long MAX_VALUES = 64L << 20;

	/* For each step and channel: v = clamp((v - subtract) * factor, min, max), or a threshold */
	private final double[][] subtract, factor, min, max, threshold;
	private final int steps;

	/* channel[c]: the channel of the source for the channel c of the model */
	Preprocessing(List<ModelSpec.Step> list, Source source, int[] channel) {
		steps = list.size();
		int n = channel.length;
		subtract = new double[steps][n];
		factor = new double[steps][n];
		min = new double[steps][n];
		max = new double[steps][n];
		threshold = new double[steps][n];
		float[][] values = null;
		for(int i = 0; i < steps; i++) {
			ModelSpec.Step s = list.get(i);
			Arrays.fill(factor[i], 1);
			Arrays.fill(min[i], Double.NEGATIVE_INFINITY);
			Arrays.fill(max[i], Double.POSITIVE_INFINITY);
			Arrays.fill(threshold[i], Double.NaN);
			if(s.id.equals("scale_range") || s.id.equals("zero_mean_unit_variance")) {
				if(values == null)
					values = values(source, channel);
				statistics(s, i, values);
				continue;
			}
			for(int c = 0; c < n; c++)
				switch(s.id) {
					case "scale_linear":
						factor[i][c] = s.number("gain", c, 1);
						if(factor[i][c] == 0)
							throw new OnnxException("scale_linear: the gain is 0");
						subtract[i][c] = -s.number("offset", c, 0) / factor[i][c];
						break;
					case "fixed_zero_mean_unit_variance":
						subtract[i][c] = s.number("mean", c, 0);
						factor[i][c] = 1 / s.number("std", c, 1);
						break;
					case "clip":
						min[i][c] = s.number("min", c, Double.NEGATIVE_INFINITY);
						max[i][c] = s.number("max", c, Double.POSITIVE_INFINITY);
						break;
					case "binarize":
						threshold[i][c] = s.number("threshold", c, 0);
						break;
					default:
						throw new OnnxException("The step \"" + s.id + "\" of the preprocessing is not supported (scale_range, zero_mean_unit_variance,"
								+ " fixed_zero_mean_unit_variance, scale_linear, clip, binarize)");
				}
		}
	}

	private static float[][] values(Source source, int[] channel) {
		int w = source.getWidth(), h = source.getHeight(), d = source.getDepth();
		int step = (int)Math.ceil(Math.sqrt((double)w * h * d / MAX_VALUES));
		float[][] v = new float[channel.length][];
		for(int c = 0; c < channel.length; c++) {
			for(int k = 0; k < c && v[c] == null; k++)
				if(channel[k] == channel[c])
					v[c] = v[k];
			if(v[c] != null)
				continue;
			if(step <= 1) {
				v[c] = source.read(channel[c], 0, 0, 0, w, h, d);
				continue;
			}
			int cols = (w + step - 1) / step, rows = (h + step - 1) / step;
			v[c] = new float[cols * rows * d];
			for(int z = 0, i = 0; z < d; z++)
				for(int y = 0; y < rows; y++) {
					float[] row = source.read(channel[c], 0, y * step, z, w, 1, 1);
					for(int x = 0; x < cols; x++)
						v[c][i++] = row[x * step];
				}
		}
		return v;
	}

	/* The percentiles or the mean, for each channel or (axes with the channel, or no axes) for all together */
	private void statistics(ModelSpec.Step s, int i, float[][] values) {
		int n = values.length;
		Object axes = s.options.get("axes");
		boolean joint = axes == null || axes instanceof String t && t.contains("c") || axes instanceof List<?> l && l.contains("channel");
		for(int c = 0; c < (joint ? 1 : n); c++) {
			int length = 0;
			for(int k = c; k < (joint ? n : c + 1); k++)
				length = Math.addExact(length, values[k].length);
			float[] v = new float[length];
			int at = 0;
			for(int k = c; k < (joint ? n : c + 1); k++)
				for(float x : values[k]) {
					float y = (float)apply(x, k, i);
					if(!Float.isNaN(y))
						v[at++] = y;
				}
			if(at < length)
				v = Arrays.copyOf(v, at);
			double sub, f;
			if(s.id.equals("scale_range")) {
				Arrays.parallelSort(v);
				double lo = percentile(v, s.number("min_percentile", 0)), hi = percentile(v, s.number("max_percentile", 100));
				sub = lo;
				f = 1 / (hi - lo + s.number("eps", 1e-6));
			} else {
				double sum = 0, squares = 0;
				for(float x : v)
					sum += x;
				double mean = at == 0 ? 0 : sum / at;
				for(float x : v)
					squares += (x - mean) * (x - mean);
				sub = mean;
				f = 1 / (Math.sqrt(at == 0 ? 0 : squares / at) + s.number("eps", 1e-6));
			}
			for(int k = c; k < (joint ? n : c + 1); k++) {
				subtract[i][k] = sub;
				factor[i][k] = f;
			}
		}
	}

	/* As numpy: linear between the two nearest values */
	private static double percentile(float[] sorted, double p) {
		if(sorted.length == 0)
			return 0;
		double at = (sorted.length - 1) * Math.max(0, Math.min(100, p)) / 100;
		int i = (int)at;
		return i + 1 >= sorted.length ? sorted[sorted.length - 1] : sorted[i] + (at - i) * ((double)sorted[i + 1] - sorted[i]);
	}

	private double apply(double v, int c, int count) {
		for(int i = 0; i < count; i++)
			if(!Double.isNaN(threshold[i][c]))
				v = v > threshold[i][c] ? 1 : 0;
			else
				v = Math.max(min[i][c], Math.min(max[i][c], (v - subtract[i][c]) * factor[i][c]));
		return v;
	}

	/** The scaled value of a pixel of the channel c of the model (a missing value, NaN: as 0). */
	float apply(float v, int c) {
		return (float)apply(Float.isNaN(v) ? 0 : v, c, steps);
	}
}
