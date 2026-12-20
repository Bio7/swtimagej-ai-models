package ijai;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;

import ijai.core.Detection;
import ijai.core.ModelSpec;
import ijai.core.OnnxException;
import ijai.core.OnnxModel;
import ijai.core.Ort;
import ijai.core.Predictor;
import ijai.core.Result;
import ijai.core.Source;

/**
 * Compares the objects of YOLO models with those of Python (src/test/python/yolo.py), and in tiles with
 * the discs that were drawn. Arguments: the ONNX Runtime library, the folder with the reference data, the device.
 */
public class CompareYolo {

	public static void main(String[] a) throws Exception {
		Ort ort = Ort.load(Path.of(a[0]));
		Path dir = Path.of(a[1]);
		OnnxModel.Device device = OnnxModel.Device.valueOf(a.length > 2 ? a[2] : "CPU");
		int bad = 0;
		for(String line : Files.readAllLines(dir.resolve("yolo.txt"))) {
			String[] m = line.split(" ");
			int w = Integer.parseInt(m[2]), h = Integer.parseInt(m[3]), n = Integer.parseInt(m[4]);
			byte[] rgb = Files.readAllBytes(dir.resolve(m[1] + ".rgb"));
			float[][] c = new float[3][w * h];
			for(int i = 0; i < w * h * 3; i++)
				c[i % 3][i / 3] = rgb[i] & 255;
			double[] e = new double[(int)(Files.size(dir.resolve(m[1] + ".exp")) / 8)];
			ByteBuffer.wrap(Files.readAllBytes(dir.resolve(m[1] + ".exp"))).order(ByteOrder.LITTLE_ENDIAN).asDoubleBuffer().get(e);
			try (OnnxModel model = new OnnxModel(ort, dir.resolve(m[0] + ".onnx"), device)) {
				ModelSpec spec = ModelSpec.guess(model);
				/* RT-DETR has no duplicates itself, these test models have: each disc must be found */
				boolean duplicates = spec.type == ModelSpec.Output.RTDETR;
				boolean field = m[1].equals("field");
				spec.fit = !field;
				long t = System.nanoTime();
				Result r = new Predictor(model, spec).predict(Source.of(w, h, c), null);
				double ms = (System.nanoTime() - t) / 1e6, box = 0, score = 0;
				int wrong = 0, pixels = 0;
				if(field) {
					/* Each disc exactly duplicates: centre, class, area */
					int[] hits = new int[n];
					for(Detection d : r.detections) {
						int best = -1;
						for(int i = 0; i < n; i++)
							if(Math.hypot((d.x0 + d.x1) / 2 - e[4 * i], (d.y0 + d.y1) / 2 - e[4 * i + 1]) < 4 && d.classNumber == (int)e[4 * i + 3]
									&& Math.abs((d.x1 - d.x0) / (2 * e[4 * i + 2]) - 1) < 0.15)
								best = i;
						if(best < 0)
							wrong += duplicates ? 0 : 1;
						else
							hits[best]++;
					}
					for(int k : hits)
						if(k != 1 && (!duplicates || k == 0))
							wrong++;
				} else {
					/* Sorted by the score: x0, y0, x1, y1, score, class, pixels */
					for(int i = 0; i < Math.min(n, r.detections.size()); i++) {
						double[] q = java.util.Arrays.copyOfRange(e, 7 * i, 7 * i + 7);
						Detection d = r.detections.get(i);
						box = Math.max(box, Math.max(Math.max(Math.abs(d.x0 - q[0]), Math.abs(d.y0 - q[1])), Math.max(Math.abs(d.x1 - q[2]), Math.abs(d.y1 - q[3]))));
						score = Math.max(score, Math.abs(d.score - q[4]));
						pixels = Math.max(pixels, (int)Math.abs(d.getSize() - q[6]));
						wrong += d.classNumber != (int)q[5] ? 1 : 0;
					}
				}
				boolean ok = (r.detections.size() == n || field && duplicates) && wrong == 0 && box < 0.01 && score < 1e-4 && pixels <= 2;
				bad += ok ? 0 : 1;
				System.out.printf("%s %-10s %d x %d: %d objects (expected %d), box %.1e, score %.1e, mask %d pixels, wrong %d, %.0f ms%n", ok ? "OK  " : "BAD ", m[1], w,
						h, r.detections.size(), n, box, score, pixels, wrong, ms);
			}
		}
		try (OnnxModel model = new OnnxModel(ort, dir.resolve("ypose.onnx"), device)) {
			ModelSpec.guess(model);
			bad++;
			System.out.println("BAD  a pose model was accepted");
		} catch(OnnxException e) {
			System.out.println("OK   " + e.getMessage());
		}
		System.out.println(bad + " different");
		System.exit(bad);
	}
}
