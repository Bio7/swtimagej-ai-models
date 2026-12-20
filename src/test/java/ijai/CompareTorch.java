package ijai;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;

import ijai.core.Model;
import ijai.core.ModelSpec;
import ijai.core.OnnxModel;
import ijai.core.Ort;
import ijai.core.Predictor;
import ijai.core.Result;
import ijai.core.Source;
import ijai.core.Torch;
import ijai.core.TorchModel;

/**
 * Runs TorchScript models of bioimage.io with their own test input and compares with their test output.
 * ONNX weights are used if their file is there: -Dort=the ONNX Runtime library. Arguments: the folder of the PyTorch jars, CPU or GPU, then for each model rdf.yaml, input.npy, output.npy. The labels
 * and the output are written beside the output (.labels, 32 bit), for boundaries.py.
 */
public class CompareTorch {

	public static void main(String[] a) throws Exception {
		Torch torch = Torch.load(Path.of(a[0]));
		Ort ort = null;
		int bad = 0;
		for(int i = 2; i < a.length; i += 3) {
			ModelSpec s = ModelSpec.read(Path.of(a[i]));
			int[][] shape = new int[2][];
			float[] in = npy(Path.of(a[i + 1]), shape, 0), expected = npy(Path.of(a[i + 2]), shape, 1);
			int[] q = shape[0];
			int n = q[1], d = q.length > 4 ? q[2] : 1, h = q[q.length - 2], w = q[q.length - 1], size = w * h * d;
			float[][] c = new float[n][];
			for(int k = 0; k < n; k++)
				c[k] = Arrays.copyOfRange(in, k * size, (k + 1) * size);
			Source source = d > 1 ? Source.stack(w, h, d, 1, c) : Source.of(w, h, c);
			s.tile = Math.max(s.tile, Math.max(w, h)); // the test data are made in one piece
			s.tileDepth = Math.max(s.tileDepth, d);
			boolean onnx = !Model.isTorch(s.file);
			if(onnx && ort == null)
				ort = Ort.load(Path.of(System.getProperty("ort")));
			try (Model m = onnx ? new OnnxModel(ort, s.file, OnnxModel.Device.valueOf(a[1])) : new TorchModel(torch, s, a[1].equals("GPU"))) {
				Predictor p = new Predictor(m, s);
				p.predict(source, null);
				long t = System.nanoTime();
				Result r = p.predict(source, null);
				t = (System.nanoTime() - t) / 1000000;
				double max = 0;
				for(int k = 0; r.raw && k < expected.length; k++)
					expected[k] = (float)(1 / (1 + Math.exp(-expected[k])));
				for(int k = 0; k < expected.length; k++)
					max = Math.max(max, Math.abs(r.maps[k / size][k % size] - expected[k]));
				long t2 = System.nanoTime();
				int[] labels = r.getLabels();
				t2 = (System.nanoTime() - t2) / 1000000;
				ByteBuffer b = ByteBuffer.allocate(labels.length * 4).order(ByteOrder.LITTLE_ENDIAN);
				b.asIntBuffer().put(labels);
				Files.write(Path.of(a[i + 2] + ".labels"), b.array());
				boolean ok = max < 0.001;
				if(!ok)
					bad++;
				System.out.printf("%s %s%s: %s, output %d x %d x %d x %d, largest difference %.2g, %d objects, %d + %d ms%n", ok ? "OK  " : "BAD ", s.name + " " + s.file.getFileName(), m instanceof TorchModel t3 && a[1].equals("GPU") && !t3.isGpu() ? " (on the CPU)" : "", s.type, r.maps.length, w, h, d, max,
						Arrays.stream(labels).max().orElse(0), t, t2);
			}
		}
		System.out.println(bad + " different");
	}

	private static float[] npy(Path file, int[][] shape, int k) throws Exception {
		byte[] b = Files.readAllBytes(file);
		int n = b[8] & 255 | (b[9] & 255) << 8;
		String head = new String(b, 10, n);
		boolean bytes = head.contains("'|u1'");
		if(!bytes && !head.contains("'<f4'") || head.contains("'fortran_order': True"))
			throw new IllegalArgumentException(head);
		String[] s = head.replaceFirst(".*'shape': \\(", "").replaceFirst("\\).*", "").strip().split(", *");
		shape[k] = Arrays.stream(s).mapToInt(Integer::parseInt).toArray();
		if(bytes) {
			float[] v = new float[b.length - 10 - n];
			for(int i = 0; i < v.length; i++)
				v[i] = b[10 + n + i] & 255;
			return v;
		}
		FloatBuffer f = ByteBuffer.wrap(b, 10 + n, b.length - 10 - n).slice().order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer();
		float[] v = new float[f.remaining()];
		f.get(v);
		return v;
	}
}
