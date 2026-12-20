package ijai;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;

import ijai.core.ModelSpec;
import ijai.core.OnnxModel;
import ijai.core.Ort;
import ijai.core.Predictor;
import ijai.core.Result;
import ijai.core.Source;

/** Compares the results of 3D models with those of volume.py. Arguments: the ONNX Runtime library, the folder of volume.py, CPU or GPU. */
public class CompareVolumes {

	public static void main(String[] a) throws Exception {
		Ort ort = Ort.load(Path.of(a[0]));
		Path dir = Path.of(a[1]);
		int bad = 0;
		for(String line : Files.readAllLines(dir.resolve("volumes.txt"))) {
			String[] m = line.split(" ");
			int w = Integer.parseInt(m[1]), h = Integer.parseInt(m[2]), d = Integer.parseInt(m[3]), c = Integer.parseInt(m[4]), n = w * h * d;
			float[] src = floats(dir.resolve(m[0] + ".src")), e = floats(dir.resolve(m[0] + ".exp"));
			float[][] v = new float[c][];
			for(int i = 0; i < c; i++)
				v[i] = Arrays.copyOfRange(src, i * n, (i + 1) * n);
			ModelSpec s = ModelSpec.read(dir.resolve(m[0] + ".json"));
			Files.writeString(dir.resolve("copy.json"), s.toJson());
			boolean ok = ModelSpec.read(dir.resolve("copy.json")).toJson().equals(s.toJson());
			String info = ok ? "" : "JSON differs, ";
			try (OnnxModel model = new OnnxModel(ort, s.file, OnnxModel.Device.valueOf(a[2]))) {
				long t = System.nanoTime();
				Result r = new Predictor(model, s).predict(Source.stack(w, h, d, Double.parseDouble(m[5]), v), null);
				if(m[6].equals("map")) {
					double max = 0;
					for(int i = 0; i < e.length; i++)
						max = Math.max(max, Math.abs(e[i] - r.maps[i / n][i % n]));
					ok &= max < 1e-4 && e.length == n * r.maps.length;
					info += "largest difference " + max;
				} else if(m[6].equals("classes")) {
					int wrong = 0;
					for(int i = 0; i < n; i++)
						if(r.classes[i] != (int)e[i])
							wrong++;
					ok &= wrong <= n / 100000;
					info += wrong + " of " + n + " voxels with another class";
				} else {
					/* Each object of the reference and the one that covers it */
					int[] l = r.getLabels();
					int count = Arrays.stream(l).max().orElse(0), cells = 0, other = 0, size = 0;
					for(float x : e)
						cells = Math.max(cells, (int)x);
					int[][] common = new int[cells + 1][count + 1];
					for(int i = 0; i < n; i++)
						common[(int)e[i]][l[i]]++;
					int expected = 0;
					for(int k = 0; k <= cells; k++) {
						int sum = Arrays.stream(common[k]).sum(), most = k == 0 ? common[0][0] : Arrays.stream(common[k]).skip(1).max().orElse(0);
						if(k > 0 && sum > 0)
							expected++;
						other += sum - most;
						size += sum;
					}
					ok &= count == expected && (m[6].equals("same") ? other <= size / 100000 : // a voxel on the surface
							 other < 0.03 * size);
					info += count + " objects (expected " + expected + "), " + other + " of " + size + " voxels in another one";
				}
				System.out.println((ok ? "OK   " : "BAD  ") + m[0] + " " + w + " x " + h + " x " + d + ": " + info + ", " + (System.nanoTime() - t) / 1000000 + " ms");
			}
			if(!ok)
				bad++;
		}
		System.out.println(bad + " different");
	}

	private static float[] floats(Path f) throws Exception {
		ByteBuffer b = ByteBuffer.wrap(Files.readAllBytes(f)).order(ByteOrder.LITTLE_ENDIAN);
		float[] v = new float[b.remaining() / 4];
		b.asFloatBuffer().get(v);
		return v;
	}
}
