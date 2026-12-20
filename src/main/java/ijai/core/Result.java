package ijai.core;

import java.util.ArrayList;
import java.util.List;

/** The result of a model for an image or a signal (height 1); which fields are set depends on the type of the output. */
public final class Result {

	/** A part of a signal with the same class, e.g. a peak: the points start - end (included). */
	public static final class Range {

		public final int start, end, classNumber;
		/** The mean score of the class. */
		public final double confidence;

		Range(int start, int end, int classNumber, double confidence) {
			this.start = start;
			this.end = end;
			this.classNumber = classNumber;
			this.confidence = confidence;
		}

		/** The index of the largest value of the signal within the range. */
		public int getMaximum(float[] signal) {
			int m = start;
			for(int i = start; i <= end; i++)
				if(signal[i] > signal[m])
					m = i;
			return m;
		}

		/** The area (trapezoids; x: the positions of the points, null: 1 apart) above the line between both ends, or above 0. */
		public double getArea(double[] x, float[] signal, boolean baseline) {
			double area = 0;
			for(int i = start; i < end; i++)
				area += (x == null ? 1 : x[i + 1] - x[i]) * ((double)signal[i] + signal[i + 1]) / 2;
			return baseline ? area - (x == null ? end - start : x[end] - x[start]) * ((double)signal[start] + signal[end]) / 2 : area;
		}
	}

	public final ModelSpec spec;
	public final int width, height;
	/** The slices of a stack (3D models, else 1), and their distance in pixels. */
	public final int depth;
	final double distance;
	/** CLASSES: the class of each pixel, and the score of the class. */
	public short[] classes;
	public float[] confidence;
	/** CLASSES: the number of classes. */
	public int classCount;
	/** MAP, PROBABILITY and BOUNDARIES: the channels of the output. */
	public float[][] maps;
	/** True if the model gave raw values instead of probabilities, without saying so: the maps have the sigmoid of them. */
	public boolean raw;
	/** STARDIST: the objects. */
	public List<StarDist.Star> stars;
	/** STARDIST with stacks: the objects. */
	public List<StarDist3D.Body> bodies;
	StarDist3D polyhedra;

	/** Detection models: the objects, the one with the best score first. */
	public List<Detection> detections;

	private int[] labels;

	Result(ModelSpec spec, int width, int height, int depth, double distance) {
		this.spec = spec;
		this.width = width;
		this.height = height;
		this.depth = depth;
		this.distance = distance;
	}

	/**
	 * The objects as a label image (0: background): STARDIST, detection models (at overlaps the better one), the connected pixels above the threshold
	 * (PROBABILITY, the first channel), separated by their borders (BOUNDARIES) or of the same class (CLASSES, without the background class).
	 * Objects with less than minSize pixels are left out.
	 */
	public int[] getLabels() {
		if(labels == null)
			labels = labels();
		return labels;
	}

	/** A slice (from 0) of the result of a 3D model as an image, with the labels of the stack. */
	public Result getSlice(int z) {
		Result r = new Result(spec, width, height, 1, 1);
		int from = z * width * height, to = from + width * height;
		if(classes != null) {
			r.classes = java.util.Arrays.copyOfRange(classes, from, to);
			r.confidence = java.util.Arrays.copyOfRange(confidence, from, to);
			r.classCount = classCount;
		}
		if(maps != null) {
			r.maps = new float[maps.length][];
			for(int c = 0; c < maps.length; c++)
				r.maps[c] = java.util.Arrays.copyOfRange(maps[c], from, to);
		}
		if(labels != null)
			r.labels = java.util.Arrays.copyOfRange(labels, from, to);
		return r;
	}

	/** The score of a pixel of an object: PROBABILITY, BOUNDARIES, STARDIST with stacks. */
	public float getScore(int i) {
		if(bodies != null)
			return bodies.get(getLabels()[i] - 1).probability;
		if(spec.type == ModelSpec.Output.BOUNDARIES)
			return spec.objects < 0 ? 1 - maps[spec.borders][i] : maps[spec.objects][i];
		return maps[0][i];
	}

	private int[] labels() {
		if(spec.type == ModelSpec.Output.BOUNDARIES)
			return Boundaries.segment(spec.objects < 0 ? null : maps[spec.objects], maps[spec.borders], width, height, depth, distance, (float)spec.threshold, (float)spec.gap, spec.minSize);
		if(stars != null)
			return StarDist.labels(stars, width, height);
		if(bodies != null)
			return polyhedra.labels(bodies, width, height, depth);
		if(detections != null) {
			int[] labels = new int[width * height];
			for(int i = detections.size() - 1; i >= 0; i--) {
				Detection d = detections.get(i);
				for(int y = d.getY(); y < d.getY() + d.getHeight(); y++)
					for(int x = d.getX(); x < d.getX() + d.getWidth(); x++)
						if(d.contains(x, y))
							labels[y * width + x] = i + 1;
			}
			return labels;
		}
		int n = width * height * depth;
		short[] group = new short[n];
		if(classes != null)
			for(int i = 0; i < n; i++)
				group[i] = classes[i] == spec.background ? -1 : classes[i];
		else
			for(int i = 0; i < n; i++)
				group[i] = (short)(maps[0][i] > spec.threshold ? 0 : -1);
		return components(group);
	}

	/* The connected pixels (8 neighbours, 26 in a stack) with the same number; negative: background */
	private int[] components(short[] group) {
		int n = group.length, next = 0, wh = width * height;
		int[] labels = new int[n], stack = new int[1024];
		for(int i = 0; i < n; i++) {
			if(group[i] < 0 || labels[i] != 0)
				continue;
			int label = ++next, size = 0, top = 0;
			labels[i] = label;
			stack[top++] = i;
			while(top > 0) {
				int p = stack[--top], z = p / wh, y = p % wh / width, x = p % wh % width;
				size++;
				for(int zz = Math.max(0, z - 1); zz <= Math.min(depth - 1, z + 1); zz++)
					for(int yy = Math.max(0, y - 1); yy <= Math.min(height - 1, y + 1); yy++)
						for(int xx = Math.max(0, x - 1); xx <= Math.min(width - 1, x + 1); xx++) {
							int q = zz * wh + yy * width + xx;
							if(labels[q] != 0 || group[q] != group[i])
								continue;
							labels[q] = label;
							if(top == stack.length)
								stack = java.util.Arrays.copyOf(stack, top * 2);
							stack[top++] = q;
						}
			}
			if(size < spec.minSize) {
				/* Too small: marked, and the number is used again */
				int min = i, left = size;
				for(int p = min; left > 0; p++)
					if(labels[p] == label) {
						labels[p] = -1;
						left--;
					}
				next--;
			}
		}
		for(int i = 0; i < n; i++)
			if(labels[i] < 0)
				labels[i] = 0;
		return labels;
	}

	/** The number of pixels of each class. */
	public long[] getClassSizes() {
		long[] sizes = new long[classCount];
		for(short c : classes)
			sizes[c]++;
		return sizes;
	}

	/**
	 * A signal: the ranges of the classes (without the background), or above the threshold
	 * (PROBABILITY), with at least minSize points.
	 */
	public List<Range> getRanges() {
		List<Range> ranges = new ArrayList<>();
		int start = 0;
		for(int i = 1; i <= width; i++)
			if(i == width || group(i) != group(start)) {
				int g = group(start);
				if(g >= 0 && i - start >= spec.minSize) {
					double sum = 0;
					for(int k = start; k < i; k++)
						sum += classes != null ? confidence[k] : maps[0][k];
					ranges.add(new Range(start, i - 1, g, sum / (i - start)));
				}
				start = i;
			}
		return ranges;
	}

	private int group(int i) {
		if(classes != null)
			return classes[i] == spec.background ? -1 : classes[i];
		return maps[0][i] > spec.threshold ? 0 : -1;
	}
}
