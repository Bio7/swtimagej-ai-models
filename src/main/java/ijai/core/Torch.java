package ijai.core;

import java.io.IOException;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.net.URL;
import java.net.URLClassLoader;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.stream.Stream;

/**
 * The library PyTorch, called with the Deep Java Library (DJL). Its jars are in a folder and loaded by a class
 * loader of their own: nothing of them is needed for compiling, and they can't disturb other jars. Doesn't need
 * ImageJ. Internal: use {@link TorchModel}.
 */
public final class Torch {

	private static Torch instance;

	private final ClassLoader loader;
	private final Object engine;
	private final String version;

	/** The library if it was loaded, or null. */
	public static synchronized Torch get() {
		return instance;
	}

	/** Loads the library from the folder with its jars; it can be loaded only once, a second call returns the first one. */
	public static synchronized Torch load(Path folder) {
		if(instance == null)
			instance = new Torch(folder);
		return instance;
	}

	private Torch(Path folder) {
		List<URL> jars = new ArrayList<>();
		try (Stream<Path> files = Files.list(folder)) {
			for(Path p : files.filter(f -> f.toString().endsWith(".jar")).sorted().toList())
				jars.add(p.toUri().toURL());
		} catch(IOException e) {
			throw new OnnxException("The PyTorch library is missing: " + folder, e);
		}
		/* Nothing is downloaded by DJL, and nothing is reported to its authors */
		System.setProperty("ai.djl.offline", "true");
		System.setProperty("OPT_OUT_TRACKING", "true");
		System.setProperty("DJL_CACHE_DIR", folder.resolve("native").toString());
		System.setProperty("ENGINE_CACHE_DIR", folder.resolve("native").toString());
		if(System.getProperty("slf4j.internal.verbosity") == null)
			System.setProperty("slf4j.internal.verbosity", "ERROR");
		loader = new URLClassLoader(jars.toArray(new URL[0]), ClassLoader.getPlatformClassLoader());
		engine = call(type("ai.djl.engine.Engine"), null, "getEngine", new Class<?>[]{String.class}, "PyTorch");
		version = String.valueOf(call(type("ai.djl.engine.Engine"), engine, "getVersion", new Class<?>[0]));
	}

	public String getVersion() {
		return version;
	}

	Object getEngine() {
		return engine;
	}

	Class<?> type(String name) {
		try {
			return Class.forName(name, false, loader); // initialised in call(), with the class loader of the thread
		} catch(ClassNotFoundException | LinkageError e) {
			throw new OnnxException("The PyTorch library is not complete: " + e, e);
		}
	}

	/* Calls a public method of a class or interface of DJL */
	Object call(Class<?> type, Object object, String name, Class<?>[] parameters, Object... values) {
		Thread t = Thread.currentThread();
		ClassLoader before = t.getContextClassLoader();
		t.setContextClassLoader(loader); // DJL looks for its parts with it
		try {
			Method m = type.getMethod(name, parameters);
			return m.invoke(object, values);
		} catch(InvocationTargetException e) {
			throw new OnnxException("PyTorch: " + message(e.getCause()), e.getCause());
		} catch(ReflectiveOperationException e) {
			throw new OnnxException("The PyTorch library has another version than expected: " + e, e);
		} finally {
			t.setContextClassLoader(before);
		}
	}

	/* The lines that say what happened: without the calls in the model and in C++ */
	private static String message(Throwable e) {
		while(e.getCause() != null && e.getCause() != e)
			e = e.getCause();
		String s = e.getMessage() == null ? e.toString() : e.getMessage();
		int i = s.lastIndexOf("RuntimeError: ");
		s = i >= 0 ? s.substring(i + 14) : s;
		s = s.replaceFirst("(?s)\nException raised from .*", "").strip();
		return s.length() > 400 ? s.substring(0, 400) + "..." : s;
	}
}
