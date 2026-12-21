package ijai;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import ij.IJ;
import ij.Macro;
import ij.plugin.PlugIn;
import ijai.core.Model;
import ijai.sam.Sam;
import ijai.sam.SamVideo;

/**
 * Plugins &gt; AI Models &gt; Models...: the window with the models of the stores (download, delete) and the
 * models of the user. In macros, without a window:
 *
 * <pre>
 * run("Models...", "download=sam2.1-hiera-tiny-ONNX");   // id or name of a model of the stores
 * run("Models...", "add=[C:/models/nuclei.onnx]");        // a file or the folder of a Segment Anything model
 * run("Models...", "remove=sam2.1-hiera-tiny-ONNX");     // deletes downloaded files; a model of the user: only from the list
 * </pre>
 */
public class Model_Manager implements PlugIn {

	private static final String TITLE = "AI Models";

	@Override
	public void run(String arg) {
		String options = Macro.getOptions();
		if(options == null) {
			new ModelWindow();
			return;
		}
		try {
			macro(options);
		} catch(IOException e) {
			IJ.showProgress(1);
			IJ.error(TITLE, String.valueOf(e.getMessage()));
		} catch(InterruptedException e) {
			Thread.currentThread().interrupt();
		}
	}

	private static void macro(String options) throws IOException, InterruptedException {
		String download = Macro.getValue(options, "download", null), add = Macro.getValue(options, "add", null), remove = Macro.getValue(options, "remove", null);
		if(download != null) {
			ModelStore.Entry found = ModelStore.find(ModelStore.load(false), download);
			if(found == null)
				throw new IOException("Not in the model stores: " + download);
			ModelStore.Entry e = ModelZoo.resolve(found);
			IJ.resetEscape();
			long t = System.nanoTime();
			Path dir = ModelStore.download(e, p -> {
				IJ.showProgress(p);
				IJ.showStatus("Downloading " + e.name() + ": " + Math.round(p * e.size() / 1e6) + " of " + Math.round(e.size() / 1e6) + " MB (Esc cancels)");
				return !IJ.escapePressed();
			});
			IJ.showProgress(1);
			if(dir == null) {
				IJ.showStatus("Download cancelled: " + e.name());
				return;
			}
			Models.use(e.modelPath());
			IJ.showStatus(e.name() + ": in the list of models (" + IJ.d2s((System.nanoTime() - t) / 1e9, 1) + " s)");
			IJ.log("AI models: " + e.name() + " in " + e.dir() + (e.licence().isEmpty() ? "" : "\n  Licence: " + e.licence()) + (e.homepage().isEmpty() ? "" : ", " + e.homepage()));
		} else if(add != null) {
			Path p = Path.of(add.strip());
			check(p);
			Models.use(p);
			IJ.showStatus("AI models: added " + Models.name(p.toAbsolutePath().normalize()));
		} else if(remove != null) {
			ModelStore.Entry e = ModelStore.find(ModelStore.load(false), remove);
			if(e != null) {
				ModelStore.delete(e);
				Models.remove(e.modelPath());
				IJ.showStatus("AI models: deleted the files of " + e.name());
				return;
			}
			List<Path> list = Models.list();
			Path p = Models.find(remove, Models.named(list));
			if(p == null)
				throw new IOException("Not in the list of models: " + remove);
			Models.remove(p);
			IJ.showStatus("AI models: removed " + remove + " from the list (the files stay)");
		} else
			throw new IOException("Give download=, add= or remove=");
	}

	/* A model file, a description or the folder of a Segment Anything model */
	static void check(Path p) throws IOException {
		if(!Files.exists(p))
			throw new IOException("Not found: " + p);
		if(Files.isDirectory(p) && !Sam.isSam(p) && !SamVideo.isVideo(p))
			throw new IOException("The folder has no Segment Anything model (encoder and decoder): " + p);
		if(Files.isRegularFile(p) && !Model.isModel(p) && !p.toString().matches("(?i).*\\.(json|ya?ml)"))
			throw new IOException("Not a model file (.onnx, .pt, .json, .yaml): " + p.getFileName());
	}
}
