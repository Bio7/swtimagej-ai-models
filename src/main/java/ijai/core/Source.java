package ijai.core;

/** The image (or the signal: height 1) that a model gets, e.g. read block by block from a file. */
public interface Source {

	int getWidth();

	int getHeight();

	int getChannels();

	/** The values of a region of a channel, row by row (the region is within the image). */
	float[] read(int channel, int x, int y, int width, int height);

	/** The number of slices of a stack, for 3D models. */
	default int getDepth() {
		return 1;
	}

	/** The distance of two slices, in pixels. */
	default double getSliceDistance() {
		return 1;
	}

	/** The values of a part of a stack, slice by slice. */
	default float[] read(int channel, int x, int y, int z, int width, int height, int depth) {
		if(z != 0 || depth != 1)
			throw new OnnxException("The image is not a stack");
		return read(channel, x, y, width, height);
	}

	/** A stack in memory: the channels with width * height * depth values each; distance: of two slices, in pixels. */
	static Source stack(int width, int height, int depth, double distance, float[]... channels) {
		for(float[] c : channels)
			if(c.length != (long)width * height * depth)
				throw new OnnxException("A channel has " + c.length + " values, not " + width + " x " + height + " x " + depth);
		return new Source() {

			@Override
			public int getWidth() {
				return width;
			}

			@Override
			public int getHeight() {
				return height;
			}

			@Override
			public int getDepth() {
				return depth;
			}

			@Override
			public double getSliceDistance() {
				return distance;
			}

			@Override
			public int getChannels() {
				return channels.length;
			}

			@Override
			public float[] read(int c, int x, int y, int w, int h) {
				return read(c, x, y, 0, w, h, 1);
			}

			@Override
			public float[] read(int c, int x, int y, int z, int w, int h, int d) {
				float[] r = new float[w * h * d];
				for(int k = 0; k < d; k++)
					for(int j = 0; j < h; j++)
						System.arraycopy(channels[c], ((z + k) * height + y + j) * width + x, r, (k * h + j) * w, w);
				return r;
			}
		};
	}

	/** An image in memory: the channels with width * height values each. */
	static Source of(int width, int height, float[]... channels) {
		for(float[] c : channels)
			if(c.length != width * height)
				throw new OnnxException("A channel has " + c.length + " values, not " + width + " x " + height);
		return new Source() {

			@Override
			public int getWidth() {
				return width;
			}

			@Override
			public int getHeight() {
				return height;
			}

			@Override
			public int getChannels() {
				return channels.length;
			}

			@Override
			public float[] read(int c, int x, int y, int w, int h) {
				float[] r = new float[w * h];
				for(int j = 0; j < h; j++)
					System.arraycopy(channels[c], (y + j) * width + x, r, j * w, w);
				return r;
			}
		};
	}

	/** A signal, e.g. a chromatogram: one or more channels of the same length. */
	static Source signal(float[]... channels) {
		return of(channels[0].length, 1, channels);
	}
}
