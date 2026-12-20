package ijai;

import java.io.IOException;
import java.net.URI;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.function.DoublePredicate;

/**
 * Finds the library PyTorch (with the Deep Java Library, DJL) and installs the official files from Maven Central (only
 * when the user asks for it). Each file must have the checksum that is written here.
 */
final class TorchInstaller {

	static final String VERSION = "2.7.1", DJL = "0.41.0";
	private static final String URL = "https://repo1.maven.org/maven2/";

	/** A file: its path at Maven Central, the size and the checksum (SHA-256, or SHA-1 where the server has no other). */
	private record Jar(String path, long size, String checksum) {

		String name() {
			return path.substring(path.lastIndexOf('/') + 1);
		}
	}

	private static final Jar[] JARS = { //
			new Jar("ai/djl/api/0.41.0/api-0.41.0.jar", 1011087, "4d41d5af687acbf6b1fd2a1563c8bc5905d76e48bbe332f570f2bc2e88f01a6c"),
			new Jar("ai/djl/pytorch/pytorch-engine/0.41.0/pytorch-engine-0.41.0.jar", 99934, "c9186454af192b26925625affcdd4c9e219a62d54ccdc34606cd173f5c75b12e"),
			new Jar("ai/djl/pytorch/pytorch-jni/2.7.1-0.41.0/pytorch-jni-2.7.1-0.41.0.jar", 3380122, "e0157c9b0027f49657a26224413c87d34123b50818200c5fd19581c46d9642bd"),
			new Jar("org/slf4j/slf4j-api/2.0.17/slf4j-api-2.0.17.jar", 69908, "7b751d952061954d5abfed7181c1f645d336091b679891591d63329c622eb832")};

	private TorchInstaller() {
	}

	/* The library itself for this system, or null */
	private static Jar library() {
		String base = "ai/djl/pytorch/pytorch-native-cpu/2.7.1/pytorch-native-cpu-2.7.1-";
		return switch(RuntimeInstaller.system()) {
			case "mac-aarch64" -> new Jar(base + "osx-aarch64.jar", 41611143, "e1ca6c377750d31a2a791d9d2dac9efb09e39181faf84338ef0e140214979ff2");
			case "linux-x64" -> new Jar(base + "linux-x86_64.jar", 111597418, "be5582982bac9dbb7187a6efacb4e0c533e4ad9b");
			case "linux-aarch64" -> new Jar(base + "linux-aarch64.jar", 71387151, "e9daccdf25ceb5140e2557d3265e94c2c5cc6521");
			case "windows-x64" -> new Jar(base + "win-x86_64.jar", 75502000, "9a1b8ddfda6c900ab44cd5287f7839e1cb34bb66");
			default -> null;
		};
	}

	private static List<Jar> jars() {
		List<Jar> list = new ArrayList<>(List.of(JARS));
		list.add(library());
		return list;
	}

	static boolean isAvailable() {
		return library() != null;
	}

	static long size() {
		long sum = 0;
		for(Jar j : jars())
			sum += j.size;
		return sum;
	}

	static Path folder() {
		return Path.of(System.getProperty("user.home"), ".swtimagej", "pytorch", VERSION + "-" + DJL);
	}

	/** True if all files are there. */
	static boolean isInstalled() throws IOException {
		if(!isAvailable())
			return false;
		for(Jar j : jars()) {
			Path p = folder().resolve(j.name());
			if(!Files.isRegularFile(p) || Files.size(p) != j.size)
				return false;
		}
		return true;
	}

	/** Downloads what is missing; false: cancelled. */
	static boolean install(DoublePredicate progress) throws IOException, InterruptedException {
		Path dir = folder();
		Files.createDirectories(dir);
		long all = size(), done = 0;
		for(Jar j : jars()) {
			Path p = dir.resolve(j.name());
			if(!Files.isRegularFile(p) || Files.size(p) != j.size) {
				long before = done;
				Path part = Files.createTempFile(dir, "download", ".tmp");
				try {
					if(!RuntimeInstaller.download(URI.create(URL + j.path), j.size, j.checksum, part, f -> progress.test((before + f * j.size) / all)))
						return false;
					Files.move(part, p, java.nio.file.StandardCopyOption.REPLACE_EXISTING);
				} finally {
					Files.deleteIfExists(part);
				}
			}
			done += j.size;
		}
		return true;
	}
}
