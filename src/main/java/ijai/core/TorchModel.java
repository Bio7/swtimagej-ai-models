package ijai.core;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.zip.ZipFile;

/**
 * A TorchScript model (the network and its weights in one file) loaded with PyTorch. The file doesn't say which
 * inputs and outputs it has: they are taken from the description. Doesn't need ImageJ.
 */
public final class TorchModel implements Model {

	private static final Class<?>[] NONE = {};

	private final Torch torch;
	private final Path file;
	private boolean gpu;
	private Object model, predictor;
	private final List<Port> inputs = new ArrayList<>(), outputs = new ArrayList<>();

	/** True if this system has a GPU that is used: the one of Macs with Apple processor. */
	public static boolean hasGpu() {
		return System.getProperty("os.name").toLowerCase(Locale.ROOT).contains("mac") && System.getProperty("os.arch").equals("aarch64");
	}

	/** Loads the model file of a description. */
	public TorchModel(Torch torch, ModelSpec spec, boolean gpu) {
		this.torch = torch;
		this.file = spec.file;
		this.gpu = gpu;
		check(file);
		if(gpu && !hasGpu())
			throw new OnnxException("TorchScript models run on the GPU only on Macs with Apple processor: use the CPU");
		if(spec.type.isDetector())
			throw new OnnxException("Detection models are supported as ONNX models only");
		String in = spec.inputAxes == null ? "bcyx" : spec.inputAxes, out = spec.outputAxes == null ? in : spec.outputAxes;
		inputs.add(new Port(spec.input == null ? "input" : spec.input, any(in.length()), Ort.FLOAT));
		outputs.add(new Port(spec.output == null ? "output" : spec.output, any(out.length()), Ort.FLOAT));
		load();
	}

	/** True if the model runs on the GPU: if an operation is missing there, the CPU is used instead. */
	public synchronized boolean isGpu() {
		return gpu;
	}

	private void load() {
		Class<?> type = torch.type("ai.djl.Model"), device = torch.type("ai.djl.Device"), engine = torch.type("ai.djl.engine.Engine");
		Object d = torch.call(device, null, "fromName", new Class<?>[]{String.class, engine}, gpu ? "mps" : "cpu", torch.getEngine());
		model = torch.call(type, null, "newInstance", new Class<?>[]{String.class, device, String.class}, "model", d, "PyTorch");
		try {
			torch.call(type, model, "load", new Class<?>[]{Path.class, String.class}, file.toAbsolutePath().getParent(), file.getFileName().toString());
			Object translator = torch.type("ai.djl.translate.NoopTranslator").getConstructor().newInstance();
			predictor = torch.call(type, model, "newPredictor", new Class<?>[]{torch.type("ai.djl.translate.Translator")}, translator);
		} catch(ReflectiveOperationException e) {
			close();
			throw new OnnxException("The PyTorch library has another version than expected: " + e, e);
		} catch(RuntimeException e) {
			close();
			throw e;
		}
	}

	private static long[] any(int n) {
		long[] s = new long[n];
		Arrays.fill(s, -1);
		return s;
	}

	/* TorchScript files are zip files with the code of the network; those with the weights alone have none */
	private static void check(Path file) {
		if(!Files.isRegularFile(file))
			throw new OnnxException("The model file is missing: " + file);
		try (ZipFile z = new ZipFile(file.toFile())) {
			if(z.stream().noneMatch(e -> e.getName().contains("/code/")))
				throw new OnnxException(file.getFileName() + " has only the weights of a PyTorch model, not its network: "
						+ "the authors or a Python program must export it as TorchScript or ONNX");
		} catch(IOException e) {
			throw new OnnxException(file.getFileName() + " is not a TorchScript model", e);
		}
	}

	@Override
	public Path getFile() {
		return file;
	}

	@Override
	public List<Port> getInputs() {
		return List.copyOf(inputs);
	}

	@Override
	public synchronized List<Port> getOutputs() {
		return List.copyOf(outputs);
	}

	@Override
	public String getMetadata(String key) {
		return null;
	}

	@Override
	public synchronized Tensor[] run(Tensor[] in, int... out) {
		try {
			return compute(in, out);
		} catch(OnnxException e) {
			if(!gpu)
				throw e;
			if(!String.valueOf(e.getMessage()).matches("(?s).*(not currently implemented for the MPS device|not supported on MPS).*"))
				throw new OnnxException(e.getMessage() + "\n(on the GPU; the CPU may work)", e);
		}
		/* PyTorch has no 3D pooling and no transposed 3D convolution for this GPU, for instance */
		close();
		gpu = false;
		load();
		return compute(in, out);
	}

	private Tensor[] compute(Tensor[] in, int... out) {
		if(model == null)
			throw new OnnxException("The model is closed");
		Class<?> managers = torch.type("ai.djl.ndarray.NDManager"), list = torch.type("ai.djl.ndarray.NDList"), array = torch.type("ai.djl.ndarray.NDArray"),
				shapes = torch.type("ai.djl.ndarray.types.Shape"), types = torch.type("ai.djl.ndarray.types.DataType");
		Object manager = torch.call(managers, torch.call(torch.type("ai.djl.Model"), model, "getNDManager", NONE), "newSubManager", NONE), result = null;
		try {
			Object values = list.getConstructor().newInstance();
			for(Tensor t : in) {
				Object shape = shapes.getConstructor(long[].class).newInstance((Object)t.shape);
				torch.call(list, values, "add", new Class<?>[]{Object.class}, torch.call(managers, manager, "create", new Class<?>[]{float[].class, shapes}, t.data, shape));
			}
			result = torch.call(torch.type("ai.djl.inference.Predictor"), predictor, "predict", new Class<?>[]{Object.class}, values);
			int n = (int)torch.call(list, result, "size", NONE);
			Tensor[] r = new Tensor[out.length];
			for(int i = 0; i < out.length; i++) {
				if(out[i] >= n)
					throw new OnnxException("The model has only " + n + " outputs");
				Object a = torch.call(list, result, "get", new Class<?>[]{int.class}, out[i]);
				long[] shape = (long[])torch.call(shapes, torch.call(array, a, "getShape", NONE), "getShape", NONE);
				Object type = torch.call(array, a, "getDataType", NONE);
				boolean integer = !(boolean)torch.call(types, type, "isFloating", NONE);
				if(!type.toString().equalsIgnoreCase("float32"))
					a = torch.call(array, a, "toType", new Class<?>[]{types, boolean.class}, types.getField("FLOAT32").get(null), false);
				r[i] = new Tensor((float[])torch.call(array, a, "toFloatArray", NONE), shape);
				/* Now it is known whether the output has numbers of classes */
				Port p = outputs.get(out[i]);
				outputs.set(out[i], new Port(p.name, p.shape, integer ? Ort.INT64 : Ort.FLOAT));
			}
			return r;
		} catch(ReflectiveOperationException e) {
			throw new OnnxException("The PyTorch library has another version than expected: " + e, e);
		} finally {
			if(result != null)
				torch.call(list, result, "close", NONE);
			torch.call(managers, manager, "close", NONE);
		}
	}

	@Override
	public synchronized void close() {
		if(predictor != null)
			torch.call(torch.type("ai.djl.inference.Predictor"), predictor, "close", NONE);
		predictor = null;
		if(model != null)
			torch.call(torch.type("ai.djl.Model"), model, "close", NONE);
		model = null;
	}
}
