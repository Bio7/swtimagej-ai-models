package ijai.core;

import java.util.Arrays;

/** An array with a shape: the input or an output of a model, as 32-bit float. */
public final class Tensor {

	public final float[] data;
	public final long[] shape;

	public Tensor(float[] data, long... shape) {
		if(count(shape) != data.length)
			throw new OnnxException("The shape " + Arrays.toString(shape) + " doesn't fit " + data.length + " values");
		this.data = data;
		this.shape = shape;
	}

	static long count(long[] shape) {
		long n = 1;
		for(long s : shape)
			n *= s;
		return n;
	}

	@Override
	public String toString() {
		return "Tensor" + Arrays.toString(shape);
	}
}
