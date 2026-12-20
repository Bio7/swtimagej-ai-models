package ijai.core;

import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;

/** A loaded model: its inputs and outputs, and {@link #run}. {@link OnnxModel} or {@link TorchModel}. */
public interface Model extends AutoCloseable {

	/** An input or output: its name and shape (-1: any size). */
	final class Port {

		public final String name;
		public final long[] shape;
		final int type;

		Port(String name, long[] shape, int type) {
			this.name = name;
			this.shape = shape;
			this.type = type;
		}

		/** True if the values are integers (e.g. the numbers of classes). */
		public boolean isInteger() {
			return type != Ort.FLOAT && type != Ort.FLOAT16 && type != Ort.DOUBLE;
		}

		@Override
		public String toString() {
			return name + Arrays.toString(shape).replace("-1", "?");
		}
	}

	/** True for the files of TorchScript models (.pt, .pth, .torchscript). */
	static boolean isTorch(Path file) {
		return file.getFileName().toString().toLowerCase(Locale.ROOT).matches(".*\\.(pt|pth|torchscript)");
	}

	/** True for the files of models, false for descriptions. */
	static boolean isModel(Path file) {
		return isTorch(file) || file.getFileName().toString().toLowerCase(Locale.ROOT).endsWith(".onnx");
	}

	Path getFile();

	List<Port> getInputs();

	List<Port> getOutputs();

	/** A text that the program which made the model has stored in it, or null. */
	String getMetadata(String key);

	/** The index of an output by its name, or 0 if the name is null or unknown. */
	default int findOutput(String name) {
		List<Port> outputs = getOutputs();
		for(int i = 0; i < outputs.size(); i++)
			if(outputs.get(i).name.equals(name))
				return i;
		return 0;
	}

	/** Runs a model with one input; returns the output with the index. */
	default Tensor run(Tensor input, int output) {
		return run(new Tensor[]{input}, new int[]{output})[0];
	}

	/** Runs the model: the inputs in the order of the model, the outputs with the indices given. */
	Tensor[] run(Tensor[] in, int... out);

	@Override
	void close();
}
