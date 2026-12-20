package ijai;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;

import ijai.core.ModelSpec;
import ijai.core.Predictor;
import ijai.core.Result;
import ijai.core.Source;
import ijai.core.Torch;
import ijai.core.TorchModel;

/**
 * Runs TorchScript models of bioimage.io with their own test input and compares with their test output.
 * Arguments: the folder of the PyTorch jars, CPU or GPU, then for each model rdf.yaml, input.npy, output.npy. The labels
 * and the output are written beside the output (.labels, 32 bit), for boundaries.py.
 */
public class CompareTorch {

	public static void main(String[] a) throws Exception {
		Torch torch = Torch.load(Path.of(a[0]));
		int bad = 0;
		for(int i = 2; i < a.length; i += 3) {
			ModelSpec s = ModelSpec.read(Path.of(a[i]));
			int[][] shape = new int[2][];
			float[] in = npy(Path.of(a[i + 1]), shape, 0), expected = npy(Path.of(a[i + 2]), shape, 1);
			int n = shape[0][1], h = shape[0][2], w = shape[0][3];
			float[][] c = new float[n][];
			for(int k = 0; k < n; k++)
				c[k] = Arrays.copyOfRange(in, k * w * h, (k + 1) * w * h);
			try (TorchModel m = new TorchModel(torch, s, a[1].equals("GPU"))) {
				Predictor p = new Predictor(m, s);
				p.predict(Source.of(w, h, c), null);
				long t = System.nanoTime();
				Result r = p.predict(Source.of(w, h, c), null);
				t = (System.nanoTime() - t) / 1000000;
				double max = 0;
				for(int k = 0; k < expected.length; k++)
					max = Math.max(max, Math.abs(r.maps[k / (w * h)][k % (w * h)] - expected[k]));
				long t2 = System.nanoTime();
				int[] labels = r.getLabels();
				t2 = (System.nanoTime() - t2) / 1000000;
				ByteBuffer b = ByteBuffer.allocate(labels.length * 4).order(ByteOrder.LITTLE_ENDIAN);
				b.asIntBuffer().put(labels);
				Files.write(Path.of(a[i + 2] + ".labels"), b.array());
				boolean ok = max < 0.001;
				if(!ok)
					bad++;
				System.out.printf("%s %s: %s, output %d x %d x %d, largest difference %.2g, %d objects, %d + %d ms%n", ok ? "OK  " : "BAD ", s.name, s.type, r.maps.length, w, h, max,
						Arrays.stream(labels).max().orElse(0), t, t2);
			}
		}
		System.out.println(bad + " different");
	}

	private static float[] npy(Path file, int[][] shape, int k) throws Exception {
		byte[] b = Files.readAllBytes(file);
		int n = b[8] & 255 | (b[9] & 255) << 8;
		String head = new String(b, 10, n);
		if(!head.contains("'<f4'") || head.contains("'fortran_order': True"))
			throw new IllegalArgumentException(head);
		String[] s = head.replaceFirst(".*'shape': \\(", "").replaceFirst("\\).*", "").strip().split(", *");
		shape[k] = Arrays.stream(s).mapToInt(Integer::parseInt).toArray();
		FloatBuffer f = ByteBuffer.wrap(b, 10 + n, b.length - 10 - n).slice().order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer();
		float[] v = new float[f.remaining()];
		f.get(v);
		return v;
	}
}
