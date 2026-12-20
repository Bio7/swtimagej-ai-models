package ijai.core;

/** The image (or the signal: height 1) that a model gets, e.g. read block by block from a file. */
public interface Source {

	int getWidth();

	int getHeight();

	int getChannels();

	/** The values of a region of a channel, row by row (the region is within the image). */
	float[] read(int channel, int x, int y, int width, int height);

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
