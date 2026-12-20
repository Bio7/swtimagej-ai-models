package ijai.core;

import static java.lang.foreign.ValueLayout.ADDRESS;
import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static java.lang.foreign.ValueLayout.JAVA_INT;
import static java.lang.foreign.ValueLayout.JAVA_LONG;

import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemoryLayout;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SymbolLookup;
import java.lang.invoke.MethodHandle;
import java.nio.charset.Charset;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * The C API of ONNX Runtime (onnxruntime_c_api.h) called with the Foreign Function &amp; Memory
 * API of Java. Internal: use {@link OnnxModel}.
 * <p>
 * The library exports one function, OrtGetApiBase; all others are in a table of function
 * pointers (struct OrtApi). New functions are only added at its end, so the positions below are
 * valid for this and all later versions.
 */
public final class Ort {

	/** The version of the API requested (ONNX Runtime 1.17 or newer). */
	static final int API_VERSION = 17;

	/* The element types of tensors (ONNXTensorElementDataType) */
	static final int FLOAT = 1, UINT8 = 2, INT8 = 3, UINT16 = 4, INT16 = 5, INT32 = 6, INT64 = 7, BOOL = 9, FLOAT16 = 10, DOUBLE = 11,
			UINT32 = 12, UINT64 = 13;

	private static final MemoryLayout INT = JAVA_INT, LONG = JAVA_LONG, PTR = ADDRESS;
	private static final Linker LINKER = Linker.nativeLinker();
	private static Ort instance;
	private static Path loaded;

	private final MemorySegment api;
	private final String version;
	final MemorySegment env, allocator, cpuMemory;

	private final MethodHandle getErrorMessage, releaseStatus;
	final MethodHandle createSession, run, createSessionOptions, setLogSeverity, setOptimization, setThreads;
	final MethodHandle inputCount, outputCount, inputType, outputType, inputName, outputName;
	final MethodHandle createTensor, tensorData, castTensorInfo, elementType, dimensionCount, dimensions, tensorInfo, allocatorFree;
	final MethodHandle createRunOptions, terminate, appendProvider, modelMetadata, lookupMetadata;
	final MethodHandle releaseSession, releaseValue, releaseRunOptions, releaseTypeInfo, releaseTensorInfo, releaseOptions, releaseMetadata;

	/**
	 * Loads the library (once; it can't be unloaded or replaced while Java runs).
	 *
	 * @param library the file: libonnxruntime.dylib, libonnxruntime.so or onnxruntime.dll
	 */
	public static synchronized Ort load(Path library) {
		if(instance == null) {
			Path file = library.toAbsolutePath();
			if(!Files.isRegularFile(file))
				throw new OnnxException("The ONNX Runtime library is missing: " + file);
			instance = new Ort(file);
			loaded = file;
		}
		return instance;
	}

	/** ONNX Runtime, if it has been loaded, else null. */
	public static synchronized Ort get() {
		return instance;
	}

	/** The file of the loaded library, or null. */
	public static synchronized Path getLibrary() {
		return loaded;
	}

	private Ort(Path file) {
		try {
			SymbolLookup lib = SymbolLookup.libraryLookup(file, Arena.global());
			MemorySegment getBase = lib.find("OrtGetApiBase").orElseThrow(() -> new OnnxException("Not an ONNX Runtime library: " + file));
			MemorySegment base = ((MemorySegment)LINKER.downcallHandle(getBase, FunctionDescriptor.of(PTR)).invoke()).reinterpret(16);
			MethodHandle getApi = LINKER.downcallHandle(base.get(ADDRESS, 0), FunctionDescriptor.of(PTR, INT));
			MethodHandle getVersion = LINKER.downcallHandle(base.get(ADDRESS, 8), FunctionDescriptor.of(PTR));
			version = string((MemorySegment)getVersion.invoke());
			MemorySegment a = (MemorySegment)getApi.invoke(API_VERSION);
			if(a.address() == 0)
				throw new OnnxException("ONNX Runtime " + version + " is too old: 1." + API_VERSION + " or newer is needed");
			api = a.reinterpret(8 * 217);
			getErrorMessage = handle(2, FunctionDescriptor.of(PTR, PTR));
			releaseStatus = release(93);
			createSession = status(7, PTR, PTR, PTR, PTR);
			run = status(9, PTR, PTR, PTR, PTR, LONG, PTR, LONG, PTR);
			createSessionOptions = status(10, PTR);
			setLogSeverity = status(22, PTR, INT);
			setOptimization = status(23, PTR, INT);
			setThreads = status(24, PTR, INT);
			inputCount = status(30, PTR, PTR);
			outputCount = status(31, PTR, PTR);
			inputType = status(33, PTR, LONG, PTR);
			outputType = status(34, PTR, LONG, PTR);
			inputName = status(36, PTR, LONG, PTR, PTR);
			outputName = status(37, PTR, LONG, PTR, PTR);
			createRunOptions = status(39, PTR);
			terminate = status(46, PTR);
			createTensor = status(49, PTR, PTR, LONG, PTR, LONG, INT, PTR);
			tensorData = status(51, PTR, PTR);
			castTensorInfo = status(55, PTR, PTR);
			elementType = status(60, PTR, PTR);
			dimensionCount = status(61, PTR, PTR);
			dimensions = status(62, PTR, PTR, LONG);
			tensorInfo = status(65, PTR, PTR);
			allocatorFree = status(76, PTR, PTR);
			modelMetadata = status(111, PTR, PTR);
			lookupMetadata = status(116, PTR, PTR, PTR, PTR);
			appendProvider = status(216, PTR, PTR, PTR, PTR, LONG);
			releaseSession = release(95);
			releaseValue = release(96);
			releaseRunOptions = release(97);
			releaseTypeInfo = release(98);
			releaseTensorInfo = release(99);
			releaseOptions = release(100);
			releaseMetadata = release(118);
			try (Arena arena = Arena.ofConfined()) {
				MemorySegment out = arena.allocate(ADDRESS);
				check(status(3, INT, PTR, PTR), 3, Arena.global().allocateFrom("ijai"), out); // errors only
				env = out.get(ADDRESS, 0);
				check(status(78, PTR), out);
				allocator = out.get(ADDRESS, 0);
				check(status(69, INT, INT, PTR), 1, 0, out); // the arena allocator, default memory
				cpuMemory = out.get(ADDRESS, 0);
			}
		} catch(OnnxException e) {
			throw e;
		} catch(Throwable e) {
			throw new OnnxException("ONNX Runtime can't be loaded from " + file + ": " + e.getMessage(), e);
		}
	}

	private MethodHandle handle(int index, FunctionDescriptor d) {
		return LINKER.downcallHandle(api.get(ADDRESS, index * 8L), d);
	}

	/* A function that returns an OrtStatus* */
	private MethodHandle status(int index, MemoryLayout... arguments) {
		return handle(index, FunctionDescriptor.of(PTR, arguments));
	}

	private MethodHandle release(int index) {
		return handle(index, FunctionDescriptor.ofVoid(PTR));
	}

	/** Calls a function; throws an exception with the message of ONNX Runtime if it fails. */
	void check(MethodHandle function, Object... arguments) {
		String message;
		try {
			MemorySegment status = (MemorySegment)function.invokeWithArguments(arguments);
			if(status.address() == 0)
				return;
			message = string((MemorySegment)getErrorMessage.invoke(status));
			releaseStatus.invoke(status);
		} catch(Throwable e) {
			throw new OnnxException("ONNX Runtime: " + e, e);
		}
		throw new OnnxException("ONNX Runtime: " + message);
	}

	void release(MethodHandle function, MemorySegment object) {
		if(object == null || object.address() == 0)
			return;
		try {
			function.invoke(object);
		} catch(Throwable e) {
			throw new OnnxException("ONNX Runtime: " + e, e);
		}
	}

	static String string(MemorySegment s) {
		return s.address() == 0 ? "" : s.reinterpret(Long.MAX_VALUE).getString(0);
	}

	/** The file name as ONNX Runtime expects it: wchar_t on Windows, else UTF-8. */
	static MemorySegment path(Arena arena, Path file) {
		boolean windows = System.getProperty("os.name").toLowerCase().contains("win");
		Charset c = windows ? StandardCharsets.UTF_16LE : StandardCharsets.UTF_8;
		byte[] b = file.toAbsolutePath().toString().getBytes(c);
		MemorySegment s = arena.allocate(b.length + 2L, 8);
		MemorySegment.copy(b, 0, s, JAVA_BYTE, 0, b.length);
		return s;
	}

	/** The version of the library, e.g. "1.32.0". */
	public String getVersion() {
		return version;
	}

	/** The execution providers of this library, e.g. CoreMLExecutionProvider, CPUExecutionProvider. */
	public List<String> getProviders() {
		List<String> names = new ArrayList<>();
		try (Arena arena = Arena.ofConfined()) {
			MemorySegment out = arena.allocate(ADDRESS), n = arena.allocate(JAVA_INT);
			check(status(125, PTR, PTR), out, n);
			int count = n.get(JAVA_INT, 0);
			MemorySegment list = out.get(ADDRESS, 0).reinterpret(8L * count);
			for(int i = 0; i < count; i++)
				names.add(string(list.getAtIndex(ADDRESS, i)));
			check(status(126, PTR, INT), list, count);
		}
		return names;
	}
}
