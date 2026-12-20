package ijai;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.Map;

import ijai.core.ModelSpec;
import ijai.core.OnnxModel;
import ijai.core.Ort;
import ijai.core.Predictor;
import ijai.core.Result;
import ijai.core.Source;

/**
 * Compares the results with those of Python (onnxruntime, numpy and the stardist package).
 * Arguments: the ONNX Runtime library, the folder with the reference data, the StarDist model, the device
 * (CPU or GPU). manifest.txt has for each case the name, width, height, channels, kind and further values.
 */
public class CompareWithPython {

	public static void main(String[] a) throws Exception {
		Ort ort = Ort.load(Path.of(a[0]));
		Path dir = Path.of(a[1]);
		OnnxModel.Device device = OnnxModel.Device.valueOf(a.length > 3 ? a[3] : "CPU");
		int bad = 0, n = 0;
		for(String line : Files.readAllLines(dir.resolve("manifest.txt"))) {
			String[] m = line.split("\t");
			String problem;
			StringBuilder info = new StringBuilder();
			try {
				problem = compare(ort, dir, m, Path.of(a[2]), device, info);
			} catch(Throwable e) {
				problem = e.toString();
			}
			n++;
			if(problem != null)
				bad++;
			System.out.println((problem == null ? "OK   " : "BAD  ") + m[0] + " " + m[1] + " x " + m[2] + " " + m[4] + info + (problem == null ? "" : ": " + problem));
		}
		System.out.println(n + " cases, " + bad + " different");
		System.exit(bad);
	}

	private static float[] floats(Path f) throws Exception {
		ByteBuffer b = ByteBuffer.wrap(Files.readAllBytes(f)).order(ByteOrder.LITTLE_ENDIAN);
		float[] v = new float[b.remaining() / 4];
		b.asFloatBuffer().get(v);
		return v;
	}

	private static String compare(Ort ort, Path dir, String[] m, Path stardist, OnnxModel.Device device, StringBuilder info) throws Exception {
		int w = Integer.parseInt(m[1]), h = Integer.parseInt(m[2]), c = Integer.parseInt(m[3]), n = w * h;
		float[] src = floats(dir.resolve(m[0] + ".src")), exp = floats(dir.resolve(m[0] + ".exp"));
		float[][] channels = new float[c][n];
		for(int i = 0; i < c; i++)
			System.arraycopy(src, i * n, channels[i], 0, n);
		Path file = m[4].equals("stardist") ? stardist : dir.resolve(m[0] + ".json");
		Path description = Files.exists(file) ? ModelSpec.findDescription(file) : null;
		ModelSpec spec = description == null ? null : ModelSpec.read(description);
		/* Written and read again: the same */
		if(spec != null && description.toString().endsWith(".json")) {
			Path copy = dir.resolve("copy.json");
			try (OnnxModel model = new OnnxModel(ort, spec.file, device)) {
				spec.complete(model);
			}
			Files.writeString(copy, spec.toJson());
			String again = ModelSpec.read(copy).toJson();
			if(!again.equals(spec.toJson()))
				return "JSON: " + again;
			spec = ModelSpec.read(copy);
		}
		try (OnnxModel model = new OnnxModel(ort, spec == null ? dir.resolve(m[0] + ".onnx") : spec.file, device)) {
			if(spec == null)
				spec = ModelSpec.guess(model);
			long t = System.nanoTime();
			Result r = new Predictor(model, spec).predict(Source.of(w, h, channels), null);
			info.append(" ").append((System.nanoTime() - t) / 1000000).append(" ms");
			switch(m[4]) {
				case "classes": {
					int wrong = 0;
					double max = 0;
					for(int i = 0; i < n; i++) {
						if(r.classes[i] != (int)exp[i])
							wrong++;
						max = Math.max(max, Math.abs(r.confidence[i] - exp[n + i]));
					}
					info.append(", score difference ").append(max).append(", other class ").append(wrong);
					return wrong > n / 10000 || max > 2e-3 ? wrong + " pixels, " + max : null;
				}
				case "map": {
					double max = 0;
					for(int i = 0; i < n * r.maps.length; i++)
						max = Math.max(max, Math.abs(r.maps[i / n][i % n] - exp[i]));
					info.append(", difference ").append(max);
					if(m.length > 5) {
						Map<Integer, Integer> sizes = sizes(r.getLabels());
						int sum = sizes.values().stream().mapToInt(x -> x).sum();
						info.append(", objects ").append(sizes.size()).append(", pixels ").append(sum);
						if(sizes.size() != Integer.parseInt(m[5]) || Math.abs(sum - Integer.parseInt(m[6])) > 3)
							return "objects, expected " + m[5] + ", " + m[6];
					}
					return max > 2e-3 ? "" + max : null;
				}
				default: {
					int[] l = r.getLabels(), e = new int[n];
					for(int i = 0; i < n; i++)
						e[i] = (int)exp[i];
					Map<Integer, Integer> a = sizes(l), b = sizes(e);
					Map<Long, Integer> common = new HashMap<>();
					for(int i = 0; i < n; i++)
						if(l[i] > 0 && e[i] > 0)
							common.merge((long)l[i] << 32 | e[i], 1, Integer::sum);
					int same = 0;
					double sum = 0;
					for(Map.Entry<Long, Integer> x : common.entrySet()) {
						double iou = (double)x.getValue() / (a.get((int)(x.getKey() >> 32)) + b.get((int)(long)x.getKey()) - x.getValue());
						if(iou > 0.5) {
							same++;
							sum += iou;
						}
					}
					info.append(", objects ").append(r.stars.size()).append(" (Python ").append(m[5]).append("), found in both ").append(same).append(", mean IoU ")
							.append(String.format("%.4f", sum / same));
					return Math.abs(r.stars.size() - Integer.parseInt(m[5])) > 0.01 * r.stars.size() || same < 0.99 * b.size() ? "objects" : null;
				}
			}
		}
	}

	private static Map<Integer, Integer> sizes(int[] labels) {
		Map<Integer, Integer> s = new HashMap<>();
		for(int l : labels)
			if(l > 0)
				s.merge(l, 1, Integer::sum);
		return s;
	}
}
