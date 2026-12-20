package ijai.core;

import static java.lang.foreign.ValueLayout.ADDRESS;
import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static java.lang.foreign.ValueLayout.JAVA_DOUBLE;
import static java.lang.foreign.ValueLayout.JAVA_FLOAT;
import static java.lang.foreign.ValueLayout.JAVA_INT;
import static java.lang.foreign.ValueLayout.JAVA_LONG;
import static java.lang.foreign.ValueLayout.JAVA_SHORT;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.invoke.MethodHandle;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;

/**
 * An ONNX model loaded with ONNX Runtime: its inputs and outputs, and {@link #run}. The values are
 * 32-bit float on the Java side and converted to the type of the model. Doesn't need ImageJ.
 */
public final class OnnxModel implements Model {

	/** Where a model is computed. */
	public enum Device {

		CPU("CPU", null, Map.of()),
		/**
		 * The GPU with WebGPU (Metal, Direct3D 12, Vulkan), if the library has it. Not offered: Core ML, which
		 * crashes in ONNX Runtime 1.32 with some models (also in Python), and with it Java.
		 */
		GPU("GPU (WebGPU)", "WebGPU", Map.of());

		public final String label;
		final String provider;
		final Map<String, String> options;

		Device(String label, String provider, Map<String, String> options) {
			this.label = label;
			this.provider = provider;
			this.options = options;
		}

		/** True if the loaded library can use the device. */
		public boolean isAvailable(Ort ort) {
			return provider == null || ort.getProviders().stream().anyMatch(p -> p.equalsIgnoreCase(provider + "ExecutionProvider"));
		}
	}

	private final Ort ort;
	private final Path file;
	private final Device device;
	private MemorySegment session;
	private final List<Port> inputs = new ArrayList<>(), outputs = new ArrayList<>();
	private MemorySegment running;
	private boolean cancelled;

	/** Loads a model file (a file with external data needs that file beside it). */
	public OnnxModel(Ort ort, Path file, Device device) {
		this.ort = ort;
		this.file = file;
		this.device = device;
		if(!Files.isRegularFile(file))
			throw new OnnxException("The model file is missing: " + file);
		try (Arena arena = Arena.ofConfined()) {
			MemorySegment out = arena.allocate(ADDRESS);
			ort.check(ort.createSessionOptions, out);
			MemorySegment options = out.get(ADDRESS, 0);
			try {
				ort.check(ort.setLogSeverity, options, 3);
				ort.check(ort.setOptimization, options, 99); // all
				if(device.provider != null) {
					MemorySegment keys = arena.allocate(ADDRESS, device.options.size() + 1L), values = arena.allocate(ADDRESS, device.options.size() + 1L);
					int i = 0;
					for(Map.Entry<String, String> e : device.options.entrySet()) {
						keys.setAtIndex(ADDRESS, i, arena.allocateFrom(e.getKey()));
						values.setAtIndex(ADDRESS, i++, arena.allocateFrom(e.getValue()));
					}
					ort.check(ort.appendProvider, options, arena.allocateFrom(device.provider), keys, values, (long)i);
				}
				ort.check(ort.createSession, ort.env, Ort.path(arena, file), options, out);
				session = out.get(ADDRESS, 0);
			} finally {
				ort.release(ort.releaseOptions, options);
			}
			ports(arena, ort.inputCount, ort.inputName, ort.inputType, inputs);
			ports(arena, ort.outputCount, ort.outputName, ort.outputType, outputs);
		} catch(RuntimeException e) {
			close();
			throw e;
		}
	}

	private void ports(Arena arena, MethodHandle count, MethodHandle name, MethodHandle type, List<Port> list) {
		MemorySegment n = arena.allocate(JAVA_LONG), out = arena.allocate(ADDRESS);
		ort.check(count, session, n);
		for(long i = 0; i < n.get(JAVA_LONG, 0); i++) {
			ort.check(name, session, i, ort.allocator, out);
			MemorySegment s = out.get(ADDRESS, 0);
			String text = Ort.string(s);
			ort.check(ort.allocatorFree, ort.allocator, s);
			ort.check(type, session, i, out);
			MemorySegment info = out.get(ADDRESS, 0);
			try {
				ort.check(ort.castTensorInfo, info, out);
				MemorySegment tensor = out.get(ADDRESS, 0);
				if(tensor.address() == 0)
					list.add(new Port(text, new long[0], 0)); // not a tensor (a sequence or map)
				else
					list.add(new Port(text, shape(arena, tensor), type(arena, tensor)));
			} finally {
				ort.release(ort.releaseTypeInfo, info);
			}
		}
	}

	private long[] shape(Arena arena, MemorySegment info) {
		MemorySegment n = arena.allocate(JAVA_LONG);
		ort.check(ort.dimensionCount, info, n);
		int rank = (int)n.get(JAVA_LONG, 0);
		MemorySegment d = arena.allocate(JAVA_LONG, Math.max(1, rank));
		ort.check(ort.dimensions, info, d, (long)rank);
		long[] shape = new long[rank];
		for(int i = 0; i < rank; i++)
			shape[i] = d.getAtIndex(JAVA_LONG, i);
		return shape;
	}

	private int type(Arena arena, MemorySegment info) {
		MemorySegment t = arena.allocate(JAVA_INT);
		ort.check(ort.elementType, info, t);
		return t.get(JAVA_INT, 0);
	}

	@Override
	public Path getFile() {
		return file;
	}

	public Device getDevice() {
		return device;
	}

	@Override
	public List<Port> getInputs() {
		return List.copyOf(inputs);
	}

	@Override
	public List<Port> getOutputs() {
		return List.copyOf(outputs);
	}

	@Override
	public synchronized String getMetadata(String key) {
		if(session == null)
			throw new OnnxException("The model is closed");
		try (Arena arena = Arena.ofConfined()) {
			MemorySegment out = arena.allocate(ADDRESS);
			ort.check(ort.modelMetadata, session, out);
			MemorySegment metadata = out.get(ADDRESS, 0);
			try {
				ort.check(ort.lookupMetadata, metadata, ort.allocator, arena.allocateFrom(key), out);
				MemorySegment s = out.get(ADDRESS, 0);
				if(s.address() == 0)
					return null;
				String text = Ort.string(s);
				ort.check(ort.allocatorFree, ort.allocator, s);
				return text;
			} finally {
				ort.release(ort.releaseMetadata, metadata);
			}
		}
	}

	@Override
	public synchronized Tensor[] run(Tensor[] in, int... out) {
		if(session == null)
			throw new OnnxException("The model is closed");
		if(in.length != inputs.size())
			throw new OnnxException("The model has " + inputs.size() + " inputs " + inputs + ", not " + in.length);
		MemorySegment inValues, outValues, runOptions = null;
		try (Arena arena = Arena.ofShared()) {
			MemorySegment inNames = arena.allocate(ADDRESS, in.length), outNames = arena.allocate(ADDRESS, out.length);
			inValues = arena.allocate(ADDRESS, in.length);
			outValues = arena.allocate(ADDRESS, out.length);
			MemorySegment p = arena.allocate(ADDRESS);
			try {
				for(int i = 0; i < in.length; i++) {
					Port port = inputs.get(i);
					inNames.setAtIndex(ADDRESS, i, arena.allocateFrom(port.name));
					MemorySegment data = toNative(arena, in[i].data, port.type, port.name);
					MemorySegment shape = arena.allocate(JAVA_LONG, Math.max(1, in[i].shape.length));
					for(int k = 0; k < in[i].shape.length; k++)
						shape.setAtIndex(JAVA_LONG, k, in[i].shape[k]);
					ort.check(ort.createTensor, ort.cpuMemory, data, data.byteSize(), shape, (long)in[i].shape.length, port.type, p);
					inValues.setAtIndex(ADDRESS, i, p.get(ADDRESS, 0));
				}
				for(int i = 0; i < out.length; i++)
					outNames.setAtIndex(ADDRESS, i, arena.allocateFrom(outputs.get(out[i]).name));
				ort.check(ort.createRunOptions, p);
				runOptions = p.get(ADDRESS, 0);
				synchronized(inputs) {
					if(cancelled)
						throw new OnnxException("Cancelled");
					running = runOptions;
				}
				ort.check(ort.run, session, runOptions, inNames, inValues, (long)in.length, outNames, (long)out.length, outValues);
				Tensor[] results = new Tensor[out.length];
				for(int i = 0; i < out.length; i++)
					results[i] = fromNative(arena, outValues.getAtIndex(ADDRESS, i));
				return results;
			} finally {
				synchronized(inputs) {
					running = null;
				}
				for(int i = 0; i < out.length; i++)
					ort.release(ort.releaseValue, outValues.getAtIndex(ADDRESS, i));
				for(int i = 0; i < in.length; i++)
					ort.release(ort.releaseValue, inValues.getAtIndex(ADDRESS, i));
				ort.release(ort.releaseRunOptions, runOptions);
			}
		}
	}

	/** Ends a running {@link #run} of another thread (it throws an exception); the model can't be run again. */
	public void cancel() {
		synchronized(inputs) {
			cancelled = true;
			if(running != null)
				ort.check(ort.terminate, running);
		}
	}

	public boolean isCancelled() {
		synchronized(inputs) {
			return cancelled;
		}
	}

	private static MemorySegment toNative(Arena arena, float[] v, int type, String name) {
		int n = v.length;
		switch(type) {
			case Ort.FLOAT: {
				MemorySegment s = arena.allocate(Math.max(4, 4L * n), 64);
				MemorySegment.copy(v, 0, s, JAVA_FLOAT, 0, n);
				return s.asSlice(0, 4L * n);
			}
			case Ort.FLOAT16: {
				MemorySegment s = arena.allocate(JAVA_SHORT, n);
				for(int i = 0; i < n; i++)
					s.setAtIndex(JAVA_SHORT, i, Float.floatToFloat16(v[i]));
				return s;
			}
			case Ort.DOUBLE: {
				MemorySegment s = arena.allocate(JAVA_DOUBLE, n);
				for(int i = 0; i < n; i++)
					s.setAtIndex(JAVA_DOUBLE, i, v[i]);
				return s;
			}
			case Ort.UINT8:
			case Ort.INT8:
			case Ort.BOOL: {
				int min = type == Ort.INT8 ? -128 : 0, max = type == Ort.INT8 ? 127 : type == Ort.BOOL ? 1 : 255;
				MemorySegment s = arena.allocate(JAVA_BYTE, n);
				for(int i = 0; i < n; i++)
					s.set(JAVA_BYTE, i, (byte)Math.max(min, Math.min(max, Math.round(v[i]))));
				return s;
			}
			case Ort.UINT16:
			case Ort.INT16: {
				int min = type == Ort.INT16 ? -32768 : 0, max = type == Ort.INT16 ? 32767 : 65535;
				MemorySegment s = arena.allocate(JAVA_SHORT, n);
				for(int i = 0; i < n; i++)
					s.setAtIndex(JAVA_SHORT, i, (short)Math.max(min, Math.min(max, Math.round(v[i]))));
				return s;
			}
			case Ort.INT32: {
				MemorySegment s = arena.allocate(JAVA_INT, n);
				for(int i = 0; i < n; i++)
					s.setAtIndex(JAVA_INT, i, Math.round(v[i]));
				return s;
			}
			case Ort.INT64: {
				MemorySegment s = arena.allocate(JAVA_LONG, n);
				for(int i = 0; i < n; i++)
					s.setAtIndex(JAVA_LONG, i, Math.round((double)v[i]));
				return s;
			}
			default:
				throw new OnnxException("The type of the input " + name + " is not supported (element type " + type + ")");
		}
	}

	private Tensor fromNative(Arena arena, MemorySegment value) {
		MemorySegment p = arena.allocate(ADDRESS);
		ort.check(ort.tensorInfo, value, p);
		MemorySegment info = p.get(ADDRESS, 0);
		long[] shape;
		int type;
		try {
			shape = shape(arena, info);
			type = type(arena, info);
		} finally {
			ort.release(ort.releaseTensorInfo, info);
		}
		long count = Tensor.count(shape);
		if(count > Integer.MAX_VALUE - 8)
			throw new OnnxException("The output is too large: " + Arrays.toString(shape));
		int n = (int)count;
		float[] v = new float[n];
		if(n == 0)
			return new Tensor(v, shape);
		ort.check(ort.tensorData, value, p);
		MemorySegment d = p.get(ADDRESS, 0).reinterpret(8L * n);
		switch(type) {
			case Ort.FLOAT:
				MemorySegment.copy(d, JAVA_FLOAT, 0, v, 0, n);
				break;
			case Ort.FLOAT16:
				for(int i = 0; i < n; i++)
					v[i] = Float.float16ToFloat(d.getAtIndex(JAVA_SHORT, i));
				break;
			case Ort.DOUBLE:
				for(int i = 0; i < n; i++)
					v[i] = (float)d.getAtIndex(JAVA_DOUBLE, i);
				break;
			case Ort.UINT8:
			case Ort.BOOL:
				for(int i = 0; i < n; i++)
					v[i] = d.get(JAVA_BYTE, i) & 255;
				break;
			case Ort.INT8:
				for(int i = 0; i < n; i++)
					v[i] = d.get(JAVA_BYTE, i);
				break;
			case Ort.UINT16:
				for(int i = 0; i < n; i++)
					v[i] = d.getAtIndex(JAVA_SHORT, i) & 65535;
				break;
			case Ort.INT16:
				for(int i = 0; i < n; i++)
					v[i] = d.getAtIndex(JAVA_SHORT, i);
				break;
			case Ort.INT32:
				for(int i = 0; i < n; i++)
					v[i] = d.getAtIndex(JAVA_INT, i);
				break;
			case Ort.UINT32:
				for(int i = 0; i < n; i++)
					v[i] = d.getAtIndex(JAVA_INT, i) & 0xffffffffL;
				break;
			case Ort.INT64:
			case Ort.UINT64:
				for(int i = 0; i < n; i++)
					v[i] = d.getAtIndex(JAVA_LONG, i);
				break;
			default:
				throw new OnnxException("The type of the output is not supported (element type " + type + ")");
		}
		return new Tensor(v, shape);
	}

	@Override
	public synchronized void close() {
		if(session != null) {
			ort.release(ort.releaseSession, session);
			session = null;
		}
	}
}
