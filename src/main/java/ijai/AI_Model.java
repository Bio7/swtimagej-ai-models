package ijai;

/* Plugins > AI Models: runs a model in the ONNX or TorchScript format (a trained neural network) on an image, a stack or a
   signal. The model can be one for cells, for plants in a drone image, for a signal: its
   description (see README.md) says how the image is prepared and what the output means.
   Macro: run("Run AI Model...", "model=/path/model.json run=[this image] image overlay table");
   A folder: run("Run AI Model...", "model=/path/model.json run=[a folder of images] input=/images files=*.tif output=/results image add table");
*/
import java.awt.Color;
import java.awt.Rectangle;
import java.io.BufferedOutputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.file.FileSystems;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.PathMatcher;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.stream.Stream;
import java.util.zip.ZipEntry;
import java.util.zip.ZipOutputStream;

import ij.IJ;
import ij.ImagePlus;
import ij.ImageStack;
import ij.Macro;
import ij.Prefs;
import ij.WindowManager;
import ij.gui.GenericDialog;
import ij.gui.ImageRoi;
import ij.gui.Overlay;
import ij.gui.Plot;
import ij.gui.PolygonRoi;
import ij.gui.ProfilePlot;
import ij.gui.Roi;
import ij.io.FileSaver;
import ij.io.RoiEncoder;
import ij.measure.Calibration;
import ij.measure.ResultsTable;
import ij.plugin.PlugIn;
import ij.plugin.filter.ThresholdToSelection;
import ij.plugin.frame.RoiManager;
import ij.process.ByteProcessor;
import ij.process.ColorProcessor;
import ij.process.FloatPolygon;
import ij.process.FloatProcessor;
import ij.process.ImageProcessor;
import ij.process.LUT;
import ij.process.ShortProcessor;
import ijai.core.Detection;
import ijai.core.Model;
import ijai.core.ModelSpec;
import ijai.core.OnnxException;
import ijai.core.OnnxModel;
import ijai.core.Ort;
import ijai.core.Predictor;
import ijai.core.Result;
import ijai.core.Source;
import ijai.core.StarDist;
import ijai.core.Torch;
import ijai.core.TorchModel;

public class AI_Model implements PlugIn {

	private static final String TITLE = "AI Model", KEY_LIBRARY = "ai.library", KEY_MODEL = "ai.model";
	static final String KEY_DEVICE = "ai.device";
	private static boolean image = true, overlay = true, manager, table = true, scores;

	/* Where the results of an image go: shown, or saved into a folder (batch) */
	private static final class Dest {

		final boolean image, overlay, manager, table, scores;
		/* The folder of the files and their name without the extension; null: the results are shown */
		final Path folder;
		final String name;
		/* For the summary of a batch: the number of objects, the pixels of each class */
		int objects;
		final Map<String, Long> classes = new java.util.LinkedHashMap<>();
		long pixels;

		Dest(boolean image, boolean overlay, boolean manager, boolean table, boolean scores, Path folder, String name) {
			this.image = image;
			this.overlay = overlay && folder == null;
			this.manager = manager;
			this.table = table;
			this.scores = scores;
			this.folder = folder;
			this.name = name;
		}

		boolean saves() {
			return folder != null;
		}

		Path file(String suffix) {
			return folder.resolve(name + suffix);
		}

		void count(Result res) {
			long[] n = res.getClassSizes();
			for(int c = 0; c < n.length; c++)
				classes.merge(res.spec.getClassName(c), n[c], Long::sum);
			pixels += res.classes.length;
		}
	}

	/* The model of the last run stays loaded */
	private static Model loaded;
	private static String loadedKey;
	private static Model cpuNote; // the model for which the log has the message

	@Override
	public void run(String arg) {
		try {
			if(arg.equals("runtime"))
				runtime();
			else if(arg.equals("torch"))
				torch(true);
			else if(arg.equals("describe"))
				describe();
			else if(arg.equals("models"))
				new Model_Manager().run("");
			else
				model(arg.equals("batch"));
		} catch(OnnxException | IOException e) {
			IJ.showProgress(1);
			if("Cancelled".equals(e.getMessage()))
				IJ.showStatus("AI model: cancelled");
			else
				IJ.error(TITLE, e instanceof java.nio.file.NoSuchFileException ? "File not found:\n" + e.getMessage() : String.valueOf(e.getMessage()));
		} catch(InterruptedException e) {
			Thread.currentThread().interrupt();
		}
	}

	/* ---- ONNX Runtime ---- */

	/* The library, or null if there is none yet */
	private static Ort ort() throws IOException {
		Ort o = Ort.get();
		if(o != null)
			return o;
		String path = Prefs.get(KEY_LIBRARY, "");
		Path library = !path.isEmpty() && Files.isRegularFile(Path.of(path)) ? Path.of(path) : RuntimeInstaller.find(RuntimeInstaller.folder());
		return library == null ? null : Ort.load(library);
	}

	private static Ort runtime() throws IOException, InterruptedException {
		Ort o = null;
		String state;
		try {
			o = ort();
			state = o == null ? "ONNX Runtime is not installed yet." : "ONNX Runtime " + o.getVersion() + ": " + Ort.getLibrary();
		} catch(OnnxException e) {
			state = e.getMessage();
		}
		RuntimeInstaller.Archive a = RuntimeInstaller.archive();
		String download = a == null ? null : "Download " + RuntimeInstaller.VERSION + " (" + Math.round(a.size() / 1e6) + " MB)";
		String file = "Use the file below", keep = "Keep the installed one";
		List<String> list = new ArrayList<>();
		if(o != null)
			list.add(keep);
		if(download != null)
			list.add(download);
		list.add(file);
		String[] choices = list.toArray(new String[0]);
		GenericDialog gd = new GenericDialog("ONNX Runtime");
		gd.addMessage(state + "\n \nAI models are run by ONNX Runtime, a library of Microsoft (MIT licence).\n"
				+ (a == null ? "There is no official build for this system (" + RuntimeInstaller.system() + ")."
						: "The download is the official release:\n" + a.uri() + "\ninto " + RuntimeInstaller.folder()));
		gd.addChoice("Library:", choices, choices[0]);
		gd.addFileField("File (libonnxruntime):", Prefs.get(KEY_LIBRARY, ""));
		gd.showDialog();
		if(gd.wasCanceled())
			return o;
		String choice = gd.getNextChoice();
		if(choice.equals(keep))
			return o;
		Path library;
		if(choice.equals(file)) {
			library = Path.of(gd.getNextString().strip());
			if(!Files.isRegularFile(library))
				throw new OnnxException("File not found: " + library);
		} else {
			IJ.resetEscape();
			try {
				library = RuntimeInstaller.install(a.uri(), a.size(), a.sha256(), RuntimeInstaller.folder(), p -> {
					IJ.showStatus("Downloading ONNX Runtime " + Math.round(p * 100) + "% (Esc: cancel)");
					IJ.showProgress(p);
					return !IJ.escapePressed();
				});
			} finally {
				IJ.showProgress(1);
			}
			if(library == null)
				throw new OnnxException("Cancelled");
		}
		if(o != null && !library.equals(Ort.getLibrary())) {
			Prefs.set(KEY_LIBRARY, library.toString());
			Prefs.savePreferences();
			IJ.showMessage("ONNX Runtime", "The library is used after a restart:\n" + library);
			return o;
		}
		o = Ort.load(library);
		Prefs.set(KEY_LIBRARY, library.toString());
		Prefs.savePreferences();
		IJ.showStatus("ONNX Runtime " + o.getVersion() + " (" + String.join(", ", o.getProviders()) + ")");
		return o;
	}

	static Ort needRuntime() throws IOException, InterruptedException {
		Ort o = ort();
		if(o == null && Macro.getOptions() != null)
			throw new OnnxException("ONNX Runtime is not installed: Plugins > AI Models > Setup > ONNX Runtime...");
		return o == null ? runtime() : o;
	}

	/* ---- PyTorch ---- */

	/* The library; it is installed if the user wants it; null: not */
	private static Torch torch(boolean show) throws IOException, InterruptedException {
		Torch t = Torch.get();
		boolean installed = t != null || TorchInstaller.isInstalled();
		if(installed && !show)
			return t != null ? t : startTorch();
		if(!TorchInstaller.isAvailable())
			throw new OnnxException("There is no PyTorch library for this system (" + RuntimeInstaller.system() + ").\nONNX models can be used.");
		if(Macro.getOptions() != null && !installed)
			throw new OnnxException("PyTorch is not installed: Plugins > AI Models > Setup > PyTorch...");
		if(installed) {
			t = t != null ? t : startTorch();
			IJ.showMessage("PyTorch", "PyTorch " + t.getVersion() + " is installed:\n" + TorchInstaller.folder());
			return t;
		}
		GenericDialog gd = new GenericDialog("PyTorch");
		gd.addMessage("TorchScript models (.pt) are run by the library PyTorch (BSD licence), which is called\nwith the Deep Java Library (Apache License 2.0). ONNX models don't need it.\n \n"
				+ "Download PyTorch " + TorchInstaller.VERSION + " (" + Math.round(TorchInstaller.size() / 1e6) + " MB, more when unpacked) from Maven Central\n(repo1.maven.org) into "
				+ TorchInstaller.folder() + "?");
		gd.setOKLabel("Download");
		gd.showDialog();
		if(gd.wasCanceled())
			return null;
		IJ.resetEscape();
		try {
			if(!TorchInstaller.install(p -> {
				IJ.showStatus("Downloading PyTorch " + Math.round(p * 100) + "% (Esc: cancel)");
				IJ.showProgress(p);
				return !IJ.escapePressed();
			}))
				throw new OnnxException("Cancelled");
		} finally {
			IJ.showProgress(1);
		}
		return startTorch();
	}

	private static Torch startTorch() {
		IJ.showStatus("Starting PyTorch...");
		Torch t = Torch.load(TorchInstaller.folder());
		IJ.showStatus("PyTorch " + t.getVersion());
		return t;
	}

	/* The devices have the same names for both libraries */
	static final String CPU = "CPU", GPU = "GPU";

	private static Model load(ModelSpec spec, Path file, boolean gpu) throws IOException, InterruptedException {
		if(Model.isTorch(file)) {
			Torch t = torch(false);
			return t == null ? null : load(null, t, spec, file, gpu);
		}
		Ort o = needRuntime();
		if(o != null && gpu && !OnnxModel.Device.GPU.isAvailable(o))
			throw new OnnxException("ONNX Runtime has no support for the GPU on this system: use the CPU");
		return o == null ? null : load(o, null, spec, file, gpu);
	}

	private static synchronized Model load(Ort ort, Torch torch, ModelSpec spec, Path file, boolean gpu) throws IOException {
		if(!Files.isRegularFile(file))
			throw new OnnxException("The model file is missing: " + file);
		String device = gpu ? GPU : CPU;
		String key = file.toAbsolutePath() + "|" + Files.getLastModifiedTime(file) + "|" + Files.size(file) + "|" + device;
		if(loaded == null || !key.equals(loadedKey)) {
			if(loaded != null)
				loaded.close();
			loaded = null;
			IJ.showStatus("Loading " + file.getFileName() + "...");
			loaded = torch != null ? new TorchModel(torch, spec, gpu) : new OnnxModel(ort, file, gpu ? OnnxModel.Device.GPU : OnnxModel.Device.CPU);
			/* The results of 3D convolutions are wrong with WebGPU in ONNX Runtime 1.32 */
			if(gpu && torch == null && loaded.getInputs().stream().anyMatch(p -> p.shape.length > 4)) {
				loaded.close();
				loaded = new OnnxModel(ort, file, OnnxModel.Device.CPU);
				IJ.log("AI model: " + file.getFileName() + " is a 3D model: it runs on the CPU (the GPU of ONNX Runtime gives wrong results for 3D)");
			}
			loadedKey = key;
		}
		return loaded;
	}

	/* ---- the description ---- */

	static final String[] DETECTION_SIZES = {"as described", "whole image scaled", "tiles in full resolution"};
	private static int detectionSize;
	static final String[] BORDERS = {"as described", "channel 1 objects, channel 2 borders", "channel 1 borders", "not separated (output as it is)"};
	private static int borders;
	private static final String[] SCALINGS = {"Values as they are", "8-bit: 0 - 255 to 0 - 1", "RGB 8-bit, ImageNet mean and deviation", "Percentiles 1 and 99.8 to 0 - 1",
			"Minimum and maximum to 0 - 1", "Mean 0, standard deviation 1"};
	private static final String[] ACTIVATIONS = {"none", "softmax", "sigmoid"};

	private static List<ModelSpec.Step> scaling(int i) {
		List<ModelSpec.Step> s = new ArrayList<>();
		if(i == 1 || i == 2)
			s.add(new ModelSpec.Step("scale_linear", Map.of("gain", 1.0 / 255)));
		if(i == 2)
			s.add(new ModelSpec.Step("fixed_zero_mean_unit_variance", Map.of("mean", List.of(0.485, 0.456, 0.406), "std", List.of(0.229, 0.224, 0.225))));
		if(i == 3)
			s.add(new ModelSpec.Step("scale_range", Map.of("min_percentile", 1.0, "max_percentile", 99.8)));
		if(i == 4)
			s.add(new ModelSpec.Step("scale_range", Map.of("min_percentile", 0.0, "max_percentile", 100.0)));
		if(i == 5)
			s.add(new ModelSpec.Step("zero_mean_unit_variance", Map.of()));
		return s;
	}

	private static final String[] ORDERS = {"red, green, blue", "blue, green, red"};

	/* ---- Models: the list of the dialogs ---- */

	/* What a model is, for the list */
	static String kind(Path p) {
		if(ijai.sam.SamVideo.isVideo(p))
			return "Segment Anything 2 with memory";
		if(ijai.sam.Sam.isSam(p))
			return "Segment Anything";
		String n = p.getFileName() == null ? "" : p.getFileName().toString().toLowerCase(Locale.ROOT);
		if(n.endsWith(".json") || n.endsWith(".yaml") || n.endsWith(".yml"))
			return "description";
		if(Files.isRegularFile(p.resolveSibling(base(p) + ".json")) || Files.isRegularFile(p.resolveSibling(base(p) + ".yaml")))
			return "model with description";
		return n.endsWith(".pt") ? "TorchScript model" : "ONNX model";
	}

	private static void describe() throws IOException, InterruptedException {
		GenericDialog gd = new GenericDialog("Describe AI Model");
		gd.addFileField("Model (.onnx, .pt):", Prefs.get(KEY_MODEL, ""));
		gd.showDialog();
		if(gd.wasCanceled())
			return;
		describe(Path.of(gd.getNextString().strip()));
	}

	/* Asks for what the model file doesn't say, and saves it beside the model; null: cancelled */
	private static Path describe(Path file) throws IOException, InterruptedException {
		if(!Model.isModel(file))
			throw new OnnxException("A description is made for a model file (.onnx, .pt), not for " + file.getFileName());
		ModelSpec s;
		String ports;
		if(Model.isTorch(file)) {
			if(!Files.isRegularFile(file))
				throw new OnnxException("File not found: " + file);
			s = ModelSpec.start(file);
			ports = "The file of a TorchScript model doesn't say which input and output it has.";
		} else {
			Ort ort = needRuntime();
			if(ort == null)
				return null;
			try (OnnxModel m = new OnnxModel(ort, file, OnnxModel.Device.CPU)) {
				s = ModelSpec.guess(m);
				ports = "Input: " + m.getInputs() + "\nOutput: " + m.getOutputs();
			}
		}
		String[] types = new String[ModelSpec.Output.values().length];
		for(int i = 0; i < types.length; i++)
			types[i] = ModelSpec.Output.values()[i].id;
		GenericDialog gd = new GenericDialog("Describe AI Model");
		gd.addMessage(file.getFileName() + "\n" + ports + "\n \nHow the image must be prepared and what the output means is written\n"
				+ "by the authors of the model. It is saved as a text file (JSON) beside the model.");
		gd.addStringField("Name:", s.name, 30);
		gd.addStringField("Axes (b, c, y, x; 3D: b, c, z, y, x):", s.inputAxes, 8);
		gd.addNumericField("Input channels (grey: 1, RGB: 3)", s.channels, 0);
		gd.addChoice("Scaling of the input:", SCALINGS, SCALINGS[s.type == ModelSpec.Output.YOLOX ? 0 : s.type.isDetector() ? 1 : s.channels == 3 ? 2 : 0]);
		gd.addChoice("Order of the channels:", ORDERS, ORDERS[s.bgr ? 1 : 0]);
		gd.addChoice("Output:", types, s.type.id);
		gd.addChoice("Activation:", ACTIVATIONS, s.type == ModelSpec.Output.CLASSES ? "softmax" : "none");
		gd.addStringField("Classes (comma separated):", String.join(", ", s.classNames), 30);
		gd.addNumericField("Background class (-1: none)", s.background, 0);
		gd.addNumericField("Objects in output channel (first: 0, none: -1)", s.objects, 0);
		gd.addNumericField("Borders in output channel (type boundaries)", s.borders, 0);
		gd.addNumericField("Threshold", s.threshold, 3);
		gd.addNumericField("Tile size", s.tile, 0);
		gd.addNumericField("Tile overlap", s.overlap, 0);
		gd.addNumericField("Slices of a tile (3D, axes with z)", s.tileDepth, 0);
		gd.addStringField("Anisotropy z, y, x (3D stardist):", IJ.d2s(s.anisotropy[0], 2) + ", " + IJ.d2s(s.anisotropy[1], 2) + ", " + IJ.d2s(s.anisotropy[2], 2), 12);
		gd.addNumericField("Size multiple of", s.isSignal() ? 1 : 32, 0);
		gd.showDialog();
		if(gd.wasCanceled())
			return null;
		s.name = gd.getNextString().strip();
		s.inputAxes = gd.getNextString().strip();
		s.outputAxes = null;
		s.channels = (int)gd.getNextNumber();
		s.preprocessing = scaling(gd.getNextChoiceIndex());
		s.bgr = gd.getNextChoiceIndex() == 1;
		s.type = ModelSpec.Output.values()[gd.getNextChoiceIndex()];
		if(s.type.isDetector())
			s.detector();
		int a = gd.getNextChoiceIndex();
		s.activation = a == 0 ? "" : ACTIVATIONS[a];
		s.classNames.clear();
		for(String c : gd.getNextString().split(","))
			if(!c.isBlank())
				s.classNames.add(c.strip());
		s.background = (int)gd.getNextNumber();
		s.objects = (int)gd.getNextNumber();
		s.borders = (int)gd.getNextNumber();
		if(s.type == ModelSpec.Output.BOUNDARIES)
			s.minSize = ModelSpec.SMALLEST;
		s.gap = s.objects < 0 ? ModelSpec.GAP : 0;
		s.threshold = gd.getNextNumber();
		s.tile = (int)gd.getNextNumber();
		s.overlap = (int)gd.getNextNumber();
		s.tileDepth = (int)gd.getNextNumber();
		if(s.is3D()) {
			s.multipleDepth = 8;
			if(s.tile == 1024) { // the one for images
				s.tile = ModelSpec.TILE_3D;
				s.overlap = ModelSpec.OVERLAP_3D;
			}
		}
		try {
			s.anisotropy = Arrays.stream(gd.getNextString().split(",")).mapToDouble(v -> Double.parseDouble(v.strip())).toArray();
		} catch(NumberFormatException e) {
			throw new OnnxException("The anisotropy needs three numbers: z, y, x");
		}
		if(s.anisotropy.length != 3)
			throw new OnnxException("The anisotropy needs three numbers: z, y, x");
		s.multiple = (int)gd.getNextNumber();
		if(gd.invalidNumber())
			throw new OnnxException("Invalid number");
		Path json = file.resolveSibling(file.getFileName().toString().replaceFirst("\\.\\w+$", ".json"));
		if(Files.exists(json) && Macro.getOptions() == null && !IJ.showMessageWithCancel("Describe AI Model", "Replace " + json.getFileName() + "?"))
			return null;
		Files.writeString(json, s.toJson());
		ModelSpec.read(json); // an error is shown now
		IJ.log("Description of the model: " + json);
		return json;
	}

	/* ---- run ---- */

	/* ---- Run AI Model: this image, all slices or a folder ---- */

	private static final String[] RUN_ON = {"this image", "all slices of the stack", "a folder of images"};
	private static final String OTHER_MODEL = "Other file...";
	private static int runOn = -1; // -1: by the image
	private static boolean more;
	/* More options: remembered for their dialog; without it the model decides */
	private static double moreThreshold;
	private static int moreDetection, moreBorders;

	/* A flag (checkbox) of the options of a macro */
	static boolean flag(String options, String key) {
		return options != null && (" " + options + " ").contains(" " + key + " ");
	}

	/* A key with a value in the options of a macro */
	static boolean has(String options, String key) {
		return options != null && (" " + options).contains(" " + key + "=");
	}

	/* The models for a choice: by name, the last used first; a model of a macro (its name or path) at the top */
	static Map<String, Path> namedModels(String last) {
		if(!last.isBlank() && Models.list().isEmpty())
			try {
				Models.use(Path.of(last));
			} catch(RuntimeException e) {
				// not a path
			}
		return Models.named(Models.list());
	}

	static String[] modelItems(Map<String, Path> named, String macroModel, boolean other) {
		List<String> items = new ArrayList<>(named.keySet());
		if(macroModel != null && !named.containsKey(macroModel))
			items.add(0, macroModel);
		if(other || items.isEmpty())
			items.add(OTHER_MODEL);
		return items.toArray(new String[0]);
	}

	/* The model of the choice; OTHER_MODEL: a file chosen now; null: cancelled */
	static Path chosenModel(String item, Map<String, Path> named) throws OnnxException {
		if(item.equals(OTHER_MODEL)) {
			ij.io.OpenDialog od = new ij.io.OpenDialog("Model (.onnx, .pt, .json, .yaml)");
			return od.getPath() == null ? null : Path.of(od.getPath());
		}
		Path p = Models.find(item, named);
		if(p == null)
			throw new OnnxException("Model not found: " + item + "\nGive its path, or add it with Plugins > AI Models > Models...");
		return p;
	}

	private void model(boolean folderFirst) throws IOException, InterruptedException {
		ImagePlus imp = WindowManager.getCurrentImage();
		String options = Macro.getOptions();
		Map<String, Path> named = namedModels(Prefs.get(KEY_MODEL, ""));
		RunDialog.Result r;
		if(options != null)
			r = macroSettings(options, folderFirst, imp, named);
		else {
			boolean stack0 = imp != null && imp.getNSlices() * imp.getNFrames() > 1 && !(imp.getProperty(Plot.PROPERTY_KEY) instanceof Plot);
			int on = folderFirst || imp == null ? 2 : runOn >= 0 && (runOn != 1 || stack0) ? runOn : stack0 ? 1 : 0;
			r = RunDialog.open(new RunDialog.Result(imp, named.isEmpty() ? null : named.values().iterator().next(), on, Prefs.get(KEY_INPUT, ""), Prefs.get(KEY_FILES, "*.tif"), subfolders,
					Prefs.get(KEY_OUTPUT, ""), image, overlay, manager, table, scores, device(devices()), moreThreshold, moreDetection, moreBorders, more));
			if(r != null) {
				runOn = r.on();
				more = r.more();
				moreThreshold = r.threshold();
				moreDetection = r.detection();
				moreBorders = r.borders();
				record(r, named);
			}
		}
		if(r == null || r.model() == null)
			return;
		imp = r.imp();
		image = r.image();
		overlay = r.overlay();
		manager = r.manager();
		table = r.table();
		scores = r.scores();
		subfolders = r.subfolders();
		Path file = r.model();
		int sel = r.on();
		String device = r.device(), in = r.input(), pattern = r.files(), outText = r.output();
		double threshold = r.threshold();
		detectionSize = r.detection();
		borders = r.borders();
		boolean signal = imp != null && imp.getProperty(Plot.PROPERTY_KEY) instanceof Plot;
		boolean hasStack = imp != null && !signal && imp.getNSlices() * imp.getNFrames() > 1;
		Prefs.set(KEY_DEVICE, device);
		if(sel == 2) {
			folder(file, device, threshold, in, pattern, outText);
			return;
		}
		if(imp == null) {
			IJ.noImage();
			return;
		}
		if(!Files.isRegularFile(file) || ijai.sam.Sam.isSam(file))
			throw new OnnxException(Models.name(file) + " is a Segment Anything model: use Plugins > AI Models > Segment Anything\n(Run on a folder of images segments all objects of each image.)");
		Described d = described(file);
		if(d == null)
			return;
		Prefs.set(KEY_MODEL, file.toString());
		Models.use(file);
		boolean all = !hasStack || sel == 1;
		synchronized(AI_Model.class) {
			Predictor p = predictor(d, device, threshold, imp);
			if(p == null)
				return;
			ModelSpec spec = p.getSpec();
			check(imp, spec);
			IJ.resetEscape();
			long t = System.nanoTime();
			if(spec.isSignal())
				signal(imp, p);
			else if(spec.is3D() && imp.getNSlices() == 1 && imp.getNFrames() > 1)
				throw new OnnxException("The model " + spec.name + " needs a stack of slices (z), the image has only time points (t):\nswap them in Image > Properties...");
			else {
				if(!imp.lock())
					return;
				try {
					Dest dest = new Dest(image, overlay, manager, table, scores, null, null);
					if(spec.is3D())
						volumes(imp, p, all, dest, null);
					else
						images(imp, p, all, dest, null);
				} finally {
					imp.unlock();
				}
			}
			IJ.showStatus(spec.name + ": " + (System.nanoTime() - t) / 1000000 + " ms (" + ranOn(p, device) + ")");
		}
	}

	/* Macros: the GenericDialog with the keys of earlier versions (model, run, input, files, include, output, image,
	   overlay, add, table, scores; device, threshold, detection, borders open the second dialog). Null: cancelled */
	private static RunDialog.Result macroSettings(String options, boolean folderFirst, ImagePlus imp, Map<String, Path> named) throws IOException {
		String[] items = modelItems(named, Macro.getValue(options, "model", null), true);
		int on = folderFirst ? 2 : flag(options, "process") ? 1 : 0; // the checkbox "Process entire stack", the command "Run AI Model on Folder..."
		GenericDialog gd = new GenericDialog("Run AI Model");
		gd.addChoice("Model:", items, items[0]);
		gd.addRadioButtonGroup("Run on:", RUN_ON, 3, 1, RUN_ON[on]);
		gd.addDirectoryField("Input folder:", Prefs.get(KEY_INPUT, ""), 36);
		gd.addStringField("Files (e.g. *.tif or *.{png,jpg}):", Prefs.get(KEY_FILES, "*.tif"), 16);
		gd.addCheckbox("Include subfolders", subfolders);
		gd.addDirectoryField("Output folder:", Prefs.get(KEY_OUTPUT, ""), 36);
		gd.addCheckbox("Image of the classes or objects", image);
		gd.addCheckbox("Overlay", overlay);
		gd.addCheckbox("Add objects to the ROI Manager (folder: ROIs as .zip)", manager);
		gd.addCheckbox("Table", table);
		gd.addCheckbox("Scores (map)", scores);
		gd.addCheckbox("More options (device, threshold, detection size, borders)", false);
		gd.showDialog();
		if(gd.wasCanceled())
			return null;
		String item = gd.getNextChoice();
		int sel = Math.max(0, Arrays.asList(RUN_ON).indexOf(gd.getNextRadioButton()));
		String in = gd.getNextString().strip(), pattern = gd.getNextString().strip();
		boolean sub = gd.getNextBoolean();
		String outText = gd.getNextString().strip();
		boolean img = gd.getNextBoolean(), over = gd.getNextBoolean(), man = gd.getNextBoolean() || flag(options, "rois"), tab = gd.getNextBoolean(), sco = gd.getNextBoolean();
		boolean m = gd.getNextBoolean();
		Path file = chosenModel(item, named);
		if(file == null)
			return null;
		List<String> devices = devices();
		String device = device(devices);
		double threshold = 0;
		int detection = 0, border = 0;
		if(m || has(options, "device") || has(options, "threshold") || has(options, "detection") || has(options, "borders")) {
			GenericDialog g2 = new GenericDialog("Run AI Model: More Options");
			g2.addChoice("Device:", devices.toArray(new String[0]), device);
			g2.addNumericField("Threshold (0: of the model)", 0, 3);
			g2.addChoice("Detection models:", DETECTION_SIZES, DETECTION_SIZES[0]);
			g2.addChoice("Borders of objects:", BORDERS, BORDERS[0]);
			g2.showDialog();
			if(g2.wasCanceled())
				return null;
			device = g2.getNextChoice();
			threshold = g2.getNextNumber();
			detection = g2.getNextChoiceIndex();
			border = g2.getNextChoiceIndex();
			if(g2.invalidNumber())
				throw new OnnxException("Invalid number");
		}
		return new RunDialog.Result(imp, file, sel, in, pattern, sub, outText, img, over, man, tab, sco, device, threshold, detection, border, m);
	}

	/* The macro recorder: the keys of the macro dialog */
	private static void record(RunDialog.Result r, Map<String, Path> named) {
		if(!ij.plugin.frame.Recorder.record)
			return;
		String name = null;
		for(Map.Entry<String, Path> e : named.entrySet())
			if(e.getValue().equals(r.model()))
				name = e.getKey();
		ij.plugin.frame.Recorder.recordOption("model", name != null ? name : r.model().toString());
		ij.plugin.frame.Recorder.recordOption("run", RUN_ON[r.on()]);
		if(r.on() == 2) {
			ij.plugin.frame.Recorder.recordOption("input", r.input());
			ij.plugin.frame.Recorder.recordOption("files", r.files());
			if(r.subfolders())
				ij.plugin.frame.Recorder.recordOption("include");
			ij.plugin.frame.Recorder.recordOption("output", r.output());
		}
		String[] keys = {"image", "overlay", "add", "table", "scores"};
		boolean[] on = {r.image(), r.overlay() && r.on() != 2, r.manager(), r.table(), r.scores()};
		for(int i = 0; i < keys.length; i++)
			if(on[i])
				ij.plugin.frame.Recorder.recordOption(keys[i]);
		if(!r.device().equals(CPU) || r.threshold() != 0 || r.detection() != 0 || r.borders() != 0) {
			ij.plugin.frame.Recorder.recordOption("device", r.device());
			ij.plugin.frame.Recorder.recordOption("threshold", IJ.d2s(r.threshold(), 3));
			ij.plugin.frame.Recorder.recordOption("detection", DETECTION_SIZES[r.detection()]);
			ij.plugin.frame.Recorder.recordOption("borders", BORDERS[r.borders()]);
		}
	}

	/* The number of files of a folder that the pattern matches (at most 10000), -1: invalid pattern */
	static int count(Path dir, String pattern, boolean subfolders) {
		PathMatcher matcher;
		try {
			matcher = FileSystems.getDefault().getPathMatcher("glob:" + pattern);
		} catch(IllegalArgumentException e) {
			return -1;
		}
		try (Stream<Path> s = Files.walk(dir, subfolders ? 8 : 1)) {
			return (int)s.filter(f -> matcher.matches(f.getFileName()) && Files.isRegularFile(f)).limit(10000).count();
		} catch(IOException | java.io.UncheckedIOException e) {
			return 0;
		}
	}

	static List<String> devices() {
		List<String> devices = new ArrayList<>(List.of(CPU));
		if(hasGpu())
			devices.add(GPU);
		return devices;
	}

	/* The device of the last run, if there is still one */
	static String device(List<String> devices) {
		String device = Prefs.get(KEY_DEVICE, CPU);
		return devices.contains(device) ? device : CPU;
	}

	/* ---- a folder of images ---- */

	private static final String KEY_INPUT = "ai.batch.input", KEY_OUTPUT = "ai.batch.output", KEY_FILES = "ai.batch.files";
	private static boolean subfolders;

	/* Runs a model on the images of a folder (all slices of stacks) and saves the results into another folder */
	private void folder(Path model, String device, double threshold, String in, String pattern, String outText) throws IOException, InterruptedException {
		if(in.isEmpty() || outText.isEmpty())
			throw new OnnxException("Choose the input and the output folder");
		Path input = Path.of(in).toAbsolutePath().normalize(), output = Path.of(outText).toAbsolutePath().normalize();
		if(!Files.isDirectory(input))
			throw new OnnxException("Folder not found: " + input);
		if(output.equals(input))
			throw new OnnxException("The output folder must not be the input folder");
		if(pattern.isEmpty())
			pattern = "*";
		List<Path> files = files(input, output, pattern, subfolders);
		if(files.isEmpty())
			throw new OnnxException("No files " + pattern + " in " + input + (subfolders ? " and its subfolders" : ""));
		/* Segment Anything: all objects of each image, with the settings of the last run for all objects */
		boolean sam = !Files.isRegularFile(model) || ijai.sam.Sam.isSam(model);
		if(sam && !ijai.sam.Sam.isSam(model))
			throw new OnnxException("Not a model: " + model);
		Described d = sam ? null : described(model);
		if(d == null && !sam)
			return;
		Prefs.set(KEY_MODEL, model.toString());
		Models.use(model);
		Prefs.set(KEY_INPUT, input.toString());
		Prefs.set(KEY_OUTPUT, output.toString());
		Prefs.set(KEY_FILES, pattern);
		Files.createDirectories(output);
		Map<Path, String> names = names(files);
		List<Row> rows = new ArrayList<>();
		int done = 0, failed = 0;
		boolean cancelled = false, checked = false;
		long start = System.nanoTime();
		String name = sam ? "Segment Anything" : null;
		synchronized(AI_Model.class) {
			Predictor p = null;
			IJ.resetEscape();
			for(int i = 0; i < files.size() && !cancelled; i++) {
				if(IJ.escapePressed()) {
					cancelled = true;
					break;
				}
				Path f = files.get(i), rel = input.relativize(f);
				String status = (i + 1) + "/" + files.size() + " " + f.getFileName();
				IJ.showStatus(status);
				long t = System.nanoTime();
				ImagePlus imp = null;
				String error = null;
				try {
					imp = IJ.openImage(f.toString());
				} catch(RuntimeException e) {
					error = "can't be opened: " + e;
				}
				if(imp == null && error == null)
					error = "can't be opened";
				double[] size = imp == null ? new double[]{Double.NaN, Double.NaN, Double.NaN} : new double[]{imp.getWidth(), imp.getHeight(), imp.getStackSize()};
				Dest dest = null;
				if(imp != null)
					try {
						imp.deleteRoi(); // a selection stored in the file would limit the work
						if(sam) {
							Path folder = output.resolve(rel).getParent();
							Files.createDirectories(folder);
							dest = new Dest(image, false, manager, table, false, folder, names.get(f));
							try {
								dest.objects = Segment_Anything.batch(imp, model, device, folder, names.get(f), image, manager, table, status);
							} catch(OnnxException | IOException e) {
								if("Cancelled".equals(e.getMessage())) {
									cancelled = true;
									error = "cancelled";
								} else
									error = e instanceof IOException ? "can't write the results: " + e : e.getMessage();
								dest = null;
							}
						} else {
						if(p == null) {
							/* Errors of the model end the batch */
							p = predictor(d, device, threshold, imp);
							if(p == null)
								return;
							name = p.getSpec().name;
							if(p.getSpec().isSignal())
								throw new OnnxException(name + " is a model for signals: they are not read from folders");
						} else
							fitTiles(imp, p.getSpec());
						ModelSpec spec = p.getSpec();
						try {
							if(spec.is3D() && imp.getNSlices() == 1 && imp.getNFrames() > 1)
								throw new OnnxException("the model needs a stack of slices (z), the image has only time points (t)");
							if(!checked && check(imp, spec)) {
								IJ.log("AI model: (the note above is about " + rel + "; the other images are not checked)");
								checked = true;
							}
							Path folder = output.resolve(rel).getParent();
							Files.createDirectories(folder);
							dest = new Dest(image, false, manager, table, scores, folder, names.get(f));
							if(spec.is3D())
								volumes(imp, p, true, dest, status);
							else
								images(imp, p, true, dest, status);
						} catch(OnnxException | IOException e) {
							if("Cancelled".equals(e.getMessage())) {
								cancelled = true;
								error = "cancelled";
							} else
								error = e instanceof IOException ? "can't write the results: " + e : e.getMessage();
							dest = null;
						}
						}
					} finally {
						imp.flush();
					}
				rows.add(new Row(rel.toString(), size, dest, (System.nanoTime() - t) / 1e9, error));
				if(error == null)
					done++;
				else if(!cancelled) {
					failed++;
					IJ.log("AI model: " + rel + ": " + error);
				}
			}
			if(!rows.isEmpty()) {
				ResultsTable summary = summary(rows, sam || p != null && objects(p.getSpec()));
				summary.saveAs(output.resolve("summary.csv").toString());
				if(IJ.getInstance() != null)
					summary.show("Summary of " + (name != null ? name : "AI model"));
			}
		}
		IJ.showProgress(1);
		String text = (name != null ? name : "AI model") + ": " + done + " of " + files.size() + " images in " + IJ.d2s((System.nanoTime() - start) / 1e9, 1) + " s"
				+ (failed > 0 ? ", " + failed + " with errors (see the log)" : "") + (cancelled ? ", cancelled" : "");
		IJ.showStatus(text);
		if(failed > 0 || cancelled)
			IJ.log(text);
	}

	/* An image of a batch: its size (NaN: not opened), the results, the time in seconds, the error or null */
	private record Row(String file, double[] size, Dest dest, double time, String error) {
	}

	/* The summary of a batch: a row for each image, with the same columns */
	private static ResultsTable summary(List<Row> rows, boolean objects) {
		List<String> classes = new ArrayList<>();
		for(Row r : rows)
			if(r.dest != null)
				for(String c : r.dest.classes.keySet())
					if(!classes.contains(c))
						classes.add(c);
		ResultsTable rt = new ResultsTable();
		rt.showRowNumbers(false);
		for(Row r : rows) {
			rt.incrementCounter();
			rt.addValue("File", r.file);
			rt.addValue("Width", r.size[0]);
			rt.addValue("Height", r.size[1]);
			rt.addValue("Slices", r.size[2]);
			if(objects)
				rt.addValue("Objects", r.dest == null ? Double.NaN : r.dest.objects);
			for(String c : classes) {
				Long n = r.dest == null ? null : r.dest.classes.get(c);
				rt.addValue("% " + c, r.dest == null ? Double.NaN : n == null ? 0 : 100.0 * n / Math.max(1, r.dest.pixels));
			}
			rt.addValue("Time (s)", r.time);
			rt.addValue("Error", r.error == null ? "" : r.error);
		}
		return rt;
	}

	/* The files of a folder whose names match the pattern (glob), sorted; not those in the output folder */
	private static List<Path> files(Path input, Path output, String pattern, boolean subfolders) throws IOException {
		PathMatcher matcher;
		try {
			matcher = FileSystems.getDefault().getPathMatcher("glob:" + pattern);
		} catch(IllegalArgumentException e) {
			throw new OnnxException("Invalid pattern of the files: " + pattern);
		}
		try (Stream<Path> s = Files.walk(input, subfolders ? Integer.MAX_VALUE : 1)) {
			return s.filter(f -> !f.startsWith(output) && Files.isRegularFile(f) && !f.getFileName().toString().startsWith(".") && matcher.matches(f.getFileName()))
					.sorted().toList();
		}
	}

	/* The names of the result files: the name of the image without its extension, with it if another image has the same */
	private static Map<Path, String> names(List<Path> files) {
		Map<Path, String> names = new java.util.HashMap<>();
		Map<String, Integer> count = new java.util.HashMap<>();
		for(Path f : files)
			count.merge(f.resolveSibling(base(f)).toString(), 1, Integer::sum);
		for(Path f : files)
			names.put(f, count.get(f.resolveSibling(base(f)).toString()) > 1 ? f.getFileName().toString() : base(f));
		return names;
	}

	private static String base(Path f) {
		String n = f.getFileName().toString();
		int dot = n.lastIndexOf('.');
		return dot > 0 ? n.substring(0, dot) : n;
	}

	/* The description of a model (spec null: the model has none and is used as it is) */
	private record Described(Path file, ModelSpec spec, boolean known) {
	}

	/* Finds or reads the description of a model; asks for one if there is none (not in macros). Null if cancelled */
	private static Described described(Path file) throws IOException, InterruptedException {
		if(!Files.isRegularFile(file))
			throw new OnnxException("File not found: " + file);
		Path description = ModelSpec.findDescription(file);
		boolean known = false;
		if(description == null && !Model.isTorch(file)) {
			Ort ort = needRuntime();
			if(ort == null)
				return null;
			try (OnnxModel m = new OnnxModel(ort, file, OnnxModel.Device.CPU)) {
				known = ModelSpec.guess(m).isDescribed(); // detection models with the names of the classes
			}
		}
		if(description == null && Model.isTorch(file) && Macro.getOptions() != null)
			throw new OnnxException(file.getFileName() + " has no description: Plugins > AI Models > Setup > Describe AI Model...");
		if(description == null && !known && Macro.getOptions() == null) {
			description = describe(file);
			if(description == null)
				return null;
		}
		ModelSpec spec = description == null ? null : ModelSpec.read(description);
		if(spec != null && Model.isModel(file))
			spec.file = file; // the one that was chosen (e.g. bioimage.io has several formats)
		if(spec != null && spec.type != ModelSpec.Output.STARDIST && !spec.type.isDetector() && borders > 0)
			borders(spec);
		return new Described(file, spec, known);
	}

	/* Loads the model (call it with the lock of the class); null if the library is missing. imp: for the size of the tiles */
	private static Predictor predictor(Described d, String device, double threshold, ImagePlus imp) throws IOException, InterruptedException {
		ModelSpec spec = d.spec;
		Model m = load(spec, spec == null ? d.file : spec.file, device.equals(GPU));
		if(m == null)
			return null;
		if(spec == null) {
			spec = ModelSpec.guess(m);
			if(!d.known)
				IJ.log("AI model: " + d.file.getFileName() + (spec.type.isDetector() ? " has no description, it is used as a model of the type " + spec.type.id + " without names of the classes"
					: " has no description, the values of the image are used as they are"));
		}
		if(threshold > 0)
			spec.threshold = threshold;
		if(detectionSize > 0)
			spec.fit = detectionSize == 1;
		fitTiles(imp, spec);
		return new Predictor(m, spec);
	}

	/* Smaller tiles for 3D models on computers with less memory */
	private static void fitTiles(ImagePlus imp, ModelSpec spec) {
		Rectangle part = imp.getRoi() != null && imp.getRoi().isArea() ? imp.getRoi().getBounds() : new Rectangle(0, 0, imp.getWidth(), imp.getHeight());
		if(spec.fitTiles(part.width, part.height, imp.getNSlices(), memory()))
			IJ.log("AI model: " + spec.name + " runs with smaller tiles (" + spec.tile + " pixels) because of the memory of this computer: "
					+ "models that need a wide surrounding can be less exact. Set the size in the description to change it");
	}

	/* Notes in the log if the image doesn't fit the model; true if there was one */
	private static boolean check(ImagePlus imp, ModelSpec spec) {
		boolean note = false;
		double cm = centimetres(imp.getCalibration());
		if(spec.resolution > 0 && (cm <= 0 || Math.abs(Math.log(cm / spec.resolution)) > 0.2)) {
			IJ.log("AI model: " + spec.name + " was trained with " + spec.resolution + " cm per pixel, the image has "
					+ (cm > 0 ? String.format(Locale.ROOT, "%.3g", cm) + " cm: scale it (Image > Scale...) for good results" : "no such scale (Image > Properties...)"));
			note = true;
		}
		if(spec.isFrom0To1() && !spec.isSignal() && imp.getStatistics().max > 10) {
			IJ.log("AI model: " + spec.name + " expects values from 0 to 1, the image has up to " + IJ.d2s(imp.getStatistics().max, 0)
					+ ": convert it to 32 bit and divide it (e.g. by 255) for good results");
			note = true;
		}
		return note;
	}

	/* The device on which the model ran; a note in the log if PyTorch used the CPU instead of the GPU */
	private static String ranOn(Predictor p, String device) {
		Model m = loaded;
		boolean cpu = device.equals(GPU) && m instanceof TorchModel tm && !tm.isGpu();
		if(cpu && cpuNote != m) {
			cpuNote = m;
			IJ.log("AI model: " + p.getSpec().name + " ran on the CPU: PyTorch can't compute a part of it on this GPU");
		}
		return cpu ? CPU : device;
	}

	/* The memory of the computer in bytes; 0: unknown */
	private static double memory() {
		try {
			return java.lang.management.ManagementFactory.getOperatingSystemMXBean() instanceof com.sun.management.OperatingSystemMXBean b ? b.getTotalMemorySize() : 0;
		} catch(RuntimeException | LinkageError e) {
			return 0;
		}
	}

	private static boolean hasGpu() {
		try {
			Ort o = ort();
			return TorchModel.hasGpu() || o != null && OnnxModel.Device.GPU.isAvailable(o);
		} catch(OnnxException | IOException e) {
			return TorchModel.hasGpu(); // the message is shown when the library is needed
		}
	}

	private static void borders(ModelSpec s) {
		boolean was = s.type == ModelSpec.Output.BOUNDARIES;
		if(borders == 3) {
			if(was)
				s.type = ModelSpec.Output.MAP;
			return;
		}
		s.type = ModelSpec.Output.BOUNDARIES;
		s.objects = borders == 1 ? 0 : -1;
		s.borders = borders == 1 ? 1 : 0;
		s.gap = borders == 1 ? 0 : ModelSpec.GAP;
		s.threshold = borders == 1 ? 0.5 : ModelSpec.WALLS;
		if(!was)
			s.minSize = ModelSpec.SMALLEST;
	}

	private static Predictor.Progress progress(String name, int i, int n) {
		return f -> {
			IJ.showStatus(name + (n > 1 ? ": " + (i + 1) + "/" + n : "") + " (Esc: cancel)");
			IJ.showProgress((i + f) / n);
			return !IJ.escapePressed();
		};
	}

	/* ---- images ---- */

	/* The image as the model needs it: RGB or the channels, or the grey values; display: 16 and 32 bit as displayed, 0 - 255 */
	private static Source source(ImagePlus imp, int channels, int z, int t, Rectangle r, boolean display) {
		ImageStack st = imp.getStack();
		List<float[]> list = new ArrayList<>();
		int nc = imp.getNChannels();
		ImageProcessor first = st.getProcessor(imp.getStackIndex(imp.getC(), z, t));
		if(first instanceof ColorProcessor cp) {
			int[] rgb = (int[])cp.getPixels();
			if(channels != 1 && channels != 3)
				throw new OnnxException("The model needs " + channels + " channels, the image is RGB");
			for(int c = 0; c < channels; c++) {
				float[] v = new float[r.width * r.height];
				for(int y = 0, i = 0; y < r.height; y++)
					for(int x = 0; x < r.width; x++, i++) {
						int p = rgb[(r.y + y) * cp.getWidth() + r.x + x];
						int red = p >> 16 & 255, green = p >> 8 & 255, blue = p & 255;
						v[i] = channels == 1 ? (red + green + blue) / 3f : c == 0 ? red : c == 1 ? green : blue;
					}
				list.add(v);
			}
		} else {
			if(channels > 1 && nc != 1 && nc != channels)
				throw new OnnxException("The model needs " + channels + " channels, the image has " + nc);
			int n = channels == 1 ? 1 : nc;
			for(int c = 0; c < n; c++) {
				ImageProcessor ip = channels == 1 || nc == 1 ? first : st.getProcessor(imp.getStackIndex(c + 1, z, t));
				float[] v = new float[r.width * r.height];
				for(int y = 0, i = 0; y < r.height; y++)
					for(int x = 0; x < r.width; x++, i++)
						v[i] = ip.getf(r.x + x, r.y + y);
				if(display && ip.getBitDepth() > 8) {
					double min = imp.getDisplayRangeMin(), max = imp.getDisplayRangeMax();
					for(int i = 0; i < v.length; i++)
						v[i] = (float)Math.max(0, Math.min(255, (v[i] - min) * 255 / Math.max(1e-30, max - min)));
				}
				list.add(v);
			}
		}
		return Source.of(r.width, r.height, list.toArray(new float[0][]));
	}

	private void images(ImagePlus imp, Predictor p, boolean all, Dest dest, String status) {
		ModelSpec spec = p.getSpec();
		Roi roi = imp.getRoi();
		Rectangle r = new Rectangle(0, 0, imp.getWidth(), imp.getHeight());
		if(roi != null && roi.isArea())
			r = roi.getBounds().intersection(r);
		if(r.isEmpty())
			throw new OnnxException("The selection is outside of the image");
		int nz = imp.getNSlices(), nt = imp.getNFrames(), frames = all ? nz * nt : 1;
		boolean hyper = imp.getNChannels() > 1 || nz > 1 && nt > 1;
		String title = imp.getShortTitle();
		ImageStack out = new ImageStack(r.width, r.height), map = new ImageStack(r.width, r.height);
		Overlay o = new Overlay();
		ResultsTable rt = new ResultsTable(), counts = new ResultsTable();
		List<Roi> rois = new ArrayList<>();
		int most = 0, maps = 0;
		for(int i = 0; i < frames; i++) {
			int z = all ? i % nz + 1 : imp.getZ(), t = all ? i / nz + 1 : imp.getT();
			Result res = p.predict(source(imp, spec.channels, z, t, r, spec.type.isDetector()), progress(status != null ? status : spec.name, i, frames));
			int slice = frames > 1 ? (nt > 1 && nz > 1 ? i + 1 : Math.max(z, t)) : 0;
			String label = frames > 1 ? nt > 1 ? "z" + z + " t" + t : "z" + z : null;
			List<Roi> found = new ArrayList<>();
			if(spec.type == ModelSpec.Output.CLASSES) {
				if(dest.image)
					out.addSlice(label, classImage(res));
				if(dest.scores)
					map.addSlice(label, new FloatProcessor(r.width, r.height, res.confidence));
				if(dest.table)
					classTable(rt, res, imp.getCalibration(), slice);
				if(dest.saves())
					dest.count(res);
				if(dest.overlay) {
					ImageRoi ir = new ImageRoi(r.x, r.y, classColors(res));
					ir.setZeroTransparent(true);
					ir.setOpacity(0.4);
					ir.setName(spec.name);
					found.add(ir);
				}
			} else {
				if(dest.scores || spec.type == ModelSpec.Output.MAP)
					if(res.maps != null) {
						maps = res.maps.length;
						for(int c = 0; c < maps; c++)
							map.addSlice(spec.type == ModelSpec.Output.BOUNDARIES ? c == spec.objects ? "objects" : c == spec.borders ? "borders" : spec.getClassName(c)
									: spec.classNames.size() > c ? spec.classNames.get(c) : label, new FloatProcessor(r.width, r.height, res.maps[c]));
					}
				if(spec.type == ModelSpec.Output.MAP)
					continue;
				int[] labels = res.getLabels();
				int n = 0;
				for(int l : labels)
					n = Math.max(n, l);
				most = Math.max(most, n);
				dest.objects += res.detections != null ? res.detections.size() : n;
				if(dest.image)
					out.addSlice(label, new FloatProcessor(r.width, r.height, toFloat(labels)));
				if(res.detections != null) {
					for(Detection d : res.detections)
						found.add(detection(d, res.spec, r, found.size() + 1));
					if(dest.table)
						detectionTable(rt, counts, res, source(imp, 1, z, t, r, false), r, imp.getCalibration(), slice);
				} else if(res.stars != null) {
					for(StarDist.Star s : res.stars)
						found.add(star(s, r, found.size() + 1));
				} else if(spec.type == ModelSpec.Output.BOUNDARIES) {
					if(dest.overlay || dest.manager)
						outlines(found, labels, n, r);
				} else if(dest.overlay) {
					ImageRoi ir = new ImageRoi(r.x, r.y, labelColors(labels, r.width, r.height));
					ir.setZeroTransparent(true);
					ir.setOpacity(0.4);
					found.add(ir);
				}
				if(dest.table && res.detections == null)
					objectTable(rt, res, labels, n, source(imp, 1, z, t, r, false), r, imp.getCalibration(), slice);
			}
			for(Roi f : found) {
				if(frames > 1 || imp.getStackSize() > 1)
					if(hyper)
						f.setPosition(0, z, t);
					else
						f.setPosition(imp.getStackIndex(1, z, t));
				if(dest.overlay)
					o.add(f);
				if(!(f instanceof ImageRoi))
					rois.add(f);
			}
		}
		IJ.showProgress(1);
		if(out.getSize() > 0)
			result(dest, imp, objects(spec) ? labelStack(out, most) : out, objects(spec) ? "-objects" : "-classes", r, 1, objects(spec) ? most : 0, nz, nt, all);
		if(map.getSize() > 0)
			result(dest, imp, map, spec.type == ModelSpec.Output.MAP ? "-output" : "-scores", r, Math.max(1, maps), 0, nz, nt, all);
		finish(dest, imp, o, rois, rt, counts, objects(spec));
		if(spec.type.isDetector() && rois.isEmpty())
			IJ.log(spec.name + ": no objects with a score above " + spec.threshold + " in " + imp.getTitle());
	}

	/* All slices of a time point together, for 3D models */
	private static Source volume(ImagePlus imp, int channels, int t, Rectangle r) {
		int nz = imp.getNSlices(), wh = r.width * r.height;
		if((double)wh * nz > Integer.MAX_VALUE - 8)
			throw new OnnxException("The stack is too large: use a selection");
		float[][] all = null;
		for(int z = 1; z <= nz; z++) {
			Source s = source(imp, channels, z, t, r, false);
			if(all == null)
				all = new float[s.getChannels()][wh * nz];
			for(int c = 0; c < all.length; c++)
				System.arraycopy(s.read(c, 0, 0, r.width, r.height), 0, all[c], (z - 1) * wh, wh);
		}
		Calibration cal = imp.getCalibration();
		double distance = cal.pixelDepth / cal.pixelWidth;
		return Source.stack(r.width, r.height, nz, distance > 0 && !Double.isInfinite(distance) ? distance : 1, all);
	}

	private void volumes(ImagePlus imp, Predictor p, boolean all, Dest dest, String status) {
		ModelSpec spec = p.getSpec();
		Roi roi = imp.getRoi();
		Rectangle r = new Rectangle(0, 0, imp.getWidth(), imp.getHeight());
		if(roi != null && roi.isArea())
			r = roi.getBounds().intersection(r);
		if(r.isEmpty())
			throw new OnnxException("The selection is outside of the image");
		int nz = imp.getNSlices(), nt = all ? imp.getNFrames() : 1, most = 0, maps = 1, wh = r.width * r.height;
		boolean hyper = imp.getNChannels() > 1 || imp.getNFrames() > 1 && nz > 1, objects = objects(spec);
		String title = imp.getShortTitle();
		ImageStack out = new ImageStack(r.width, r.height), map = new ImageStack(r.width, r.height);
		Overlay o = new Overlay();
		ResultsTable rt = new ResultsTable();
		List<Roi> rois = new ArrayList<>();
		for(int i = 0; i < nt; i++) {
			int t = all ? i + 1 : imp.getT(), frame = nt > 1 ? t : 0;
			Result res = p.predict(volume(imp, spec.channels, t, r), progress(status != null ? status : spec.name, i, nt));
			int n = 0;
			if(objects) {
				IJ.showStatus(spec.name + ": objects...");
				for(int l : res.getLabels())
					n = Math.max(n, l);
				most = Math.max(most, n);
				dest.objects += n;
			} else if(dest.saves() && res.classes != null)
				dest.count(res);
			if(res.maps != null)
				maps = res.maps.length;
			for(int z = 1; z <= nz; z++) {
				Result s = res.getSlice(z - 1);
				String label = "z" + z + (nt > 1 ? " t" + t : "");
				if(dest.image && spec.type != ModelSpec.Output.MAP)
					out.addSlice(label, objects ? new FloatProcessor(r.width, r.height, toFloat(s.getLabels())) : classImage(s));
				if(dest.scores && s.confidence != null)
					map.addSlice(label, new FloatProcessor(r.width, r.height, s.confidence));
				if((dest.scores || spec.type == ModelSpec.Output.MAP) && s.maps != null)
					for(int c = 0; c < maps; c++)
						map.addSlice(label, new FloatProcessor(r.width, r.height, s.maps[c]));
				List<Roi> found = new ArrayList<>();
				if(dest.overlay && spec.type != ModelSpec.Output.MAP) {
					ImageRoi ir = new ImageRoi(r.x, r.y, objects ? labelColors(s.getLabels(), r.width, r.height) : classColors(s));
					ir.setZeroTransparent(true);
					ir.setOpacity(0.4);
					ir.setName(spec.name);
					found.add(ir);
				}
				if(dest.manager && objects) {
					int before = found.size();
					outlines(found, s.getLabels(), n, r);
					for(Roi f : found.subList(before, found.size()))
						f.setName(f.getName() + " z" + z);
				}
				for(Roi f : found) {
					if(hyper)
						f.setPosition(0, z, t);
					else
						f.setPosition(imp.getStackIndex(1, z, t));
					if(f instanceof ImageRoi)
						o.add(f);
					else
						rois.add(f);
				}
			}
			if(dest.table && objects)
				volumeTable(rt, res, n, volume(imp, 1, t, r), r, imp.getCalibration(), frame);
			else if(dest.table && res.classes != null)
				classTable(rt, res, imp.getCalibration(), frame);
		}
		IJ.showProgress(1);
		if(out.getSize() > 0)
			result(dest, imp, objects ? labelStack(out, most) : out, objects ? "-objects" : "-classes", r, 1, objects ? most : 0, nz, nt, true);
		if(map.getSize() > 0)
			result(dest, imp, map, spec.type == ModelSpec.Output.MAP ? "-output" : "-scores", r, maps, 0, nz, nt, true);
		finish(dest, imp, o, rois, rt, null, objects);
	}

	/* Shows the overlay, the objects in the ROI Manager and the tables, or saves the objects (.zip) and the tables (.csv) */
	private static void finish(Dest dest, ImagePlus imp, Overlay o, List<Roi> rois, ResultsTable rt, ResultsTable counts, boolean objects) {
		String title = imp.getShortTitle();
		if(!dest.saves()) {
			if(dest.overlay && o.size() > 0)
				imp.setOverlay(o);
			if(dest.manager && !rois.isEmpty()) {
				RoiManager rm = RoiManager.getRoiManager();
				for(Roi f : rois)
					rm.addRoi((Roi)f.clone());
			}
			if(dest.table && rt.size() > 0)
				rt.show((objects ? "Objects of " : "Classes of ") + title);
			if(dest.table && counts != null && counts.size() > 0)
				counts.show("Counts of " + title);
			return;
		}
		try {
			if(dest.manager && !rois.isEmpty())
				saveRois(rois, dest.file("-rois.zip"));
			if(dest.table && rt.size() > 0)
				rt.saveAs(dest.file(objects ? "-objects.csv" : "-classes.csv").toString());
			if(dest.table && counts != null && counts.size() > 0)
				counts.saveAs(dest.file("-counts.csv").toString());
		} catch(IOException e) {
			throw new OnnxException("Can't write into " + dest.folder + ": " + e.getMessage());
		}
	}

	/* The selections in a file that the ROI Manager opens, with their positions in the stack */
	static void saveRois(List<Roi> rois, Path file) throws IOException {
		try (ZipOutputStream zos = new ZipOutputStream(new BufferedOutputStream(Files.newOutputStream(file)))) {
			DataOutputStream out = new DataOutputStream(zos);
			RoiEncoder re = new RoiEncoder(out);
			int i = 0;
			for(Roi roi : rois) {
				String name = roi.getName() == null ? "object" : roi.getName().replaceAll("[\\\\/:*?\"<>|]", "_");
				zos.putNextEntry(new ZipEntry(String.format(Locale.ROOT, "%05d-%s.roi", ++i, name)));
				re.write(roi);
				out.flush();
				zos.closeEntry();
			}
		}
	}

	private static String volume(Calibration cal) {
		return "Volume (" + (cal.getUnit().isBlank() ? "pixel" : cal.getUnit()) + "^3)";
	}

	private static void volumeTable(ResultsTable rt, Result res, int n, Source src, Rectangle r, Calibration cal, int frame) {
		int w = res.width, h = res.height;
		int[] labels = res.getLabels(), first = new int[n + 1], last = new int[n + 1];
		float[] v = src.read(0, 0, 0, 0, w, h, res.depth);
		double[] count = new double[n + 1], x = new double[n + 1], y = new double[n + 1], z = new double[n + 1], sum = new double[n + 1], score = new double[n + 1];
		for(int i = 0; i < labels.length; i++) {
			int l = labels[i], s = i / (w * h);
			if(l == 0)
				continue;
			if(count[l]++ == 0)
				first[l] = s + 1;
			last[l] = s + 1;
			x[l] += i % w + 0.5;
			y[l] += i / w % h + 0.5;
			z[l] += s;
			sum[l] += v[i];
			score[l] += res.getScore(i);
		}
		for(int l = 1; l <= n; l++) {
			if(count[l] == 0)
				continue; // covered by others
			rt.incrementCounter();
			if(frame > 0)
				rt.addValue("Frame", frame);
			rt.addValue("Object", l);
			rt.addValue(volume(cal), count[l] * cal.pixelWidth * cal.pixelHeight * cal.pixelDepth);
			rt.addValue("Voxels", count[l]);
			rt.addValue("Mean", sum[l] / count[l]);
			rt.addValue("X", cal.getX(x[l] / count[l] + r.x));
			rt.addValue("Y", cal.getY(y[l] / count[l] + r.y));
			rt.addValue("Z", cal.getZ(z[l] / count[l]));
			rt.addValue("First slice", first[l]);
			rt.addValue("Last slice", last[l]);
			rt.addValue("Score", score[l] / count[l]);
		}
	}

	private static boolean objects(ModelSpec spec) {
		return spec.type == ModelSpec.Output.STARDIST || spec.type.isDetector() || spec.type == ModelSpec.Output.PROBABILITY
				|| spec.type == ModelSpec.Output.BOUNDARIES;
	}

	/* Shows the image of the results, or saves it (TIFF) */
	private static void result(Dest dest, ImagePlus imp, ImageStack s, String suffix, Rectangle r, int channels, int labels, int nz, int nt, boolean all) {
		ImagePlus out = new ImagePlus((dest.saves() ? dest.name : imp.getShortTitle()) + suffix, s);
		Calibration cal = imp.getCalibration().copy();
		cal.disableDensityCalibration();
		cal.xOrigin -= r.x;
		cal.yOrigin -= r.y;
		out.setCalibration(cal);
		if(s.getSize() > 1)
			out.setDimensions(channels, all ? nz : 1, all ? nt : 1);
		if(channels > 1 || all && nz > 1 && nt > 1)
			out.setOpenAsHyperStack(true);
		if(labels > 0) {
			out.setLut(labelLut());
			out.setDisplayRange(0, Math.max(255, labels));
		} else if(s.getProcessor(1) instanceof FloatProcessor)
			out.resetDisplayRange();
		if(!dest.saves())
			out.show();
		else if(!new FileSaver(out).saveAsTiff(dest.file(suffix + ".tif").toString()))
			throw new OnnxException("Can't write " + dest.file(suffix + ".tif"));
	}

	/* Label images with up to 65535 objects as 16 bit */
	private static ImageStack labelStack(ImageStack s, int most) {
		if(most > 65535)
			return s;
		ImageStack o = new ImageStack(s.getWidth(), s.getHeight());
		for(int i = 1; i <= s.getSize(); i++) {
			float[] f = (float[])s.getPixels(i);
			short[] v = new short[f.length];
			for(int k = 0; k < v.length; k++)
				v[k] = (short)(int)f[k];
			o.addSlice(s.getSliceLabel(i), new ShortProcessor(s.getWidth(), s.getHeight(), v, null));
		}
		return o;
	}

	private static float[] toFloat(int[] v) {
		float[] f = new float[v.length];
		for(int i = 0; i < f.length; i++)
			f[i] = v[i];
		return f;
	}

	/* 8 bit with the colours of the classes (or 16 bit) */
	private static ImageProcessor classImage(Result res) {
		int n = res.classes.length;
		if(res.classCount > 256)
			return new ShortProcessor(res.width, res.height, res.classes.clone(), null);
		byte[] b = new byte[n];
		for(int i = 0; i < n; i++)
			b[i] = (byte)res.classes[i];
		byte[][] rgb = new byte[3][256];
		for(int i = 0; i < 256; i++) {
			int c = i >= res.classCount || i == res.spec.background ? 0 : res.spec.getClassColor(i);
			rgb[0][i] = (byte)(c >> 16);
			rgb[1][i] = (byte)(c >> 8);
			rgb[2][i] = (byte)c;
		}
		return new ByteProcessor(res.width, res.height, b, new LUT(rgb[0], rgb[1], rgb[2]));
	}

	private static ColorProcessor classColors(Result res) {
		int[] v = new int[res.classes.length];
		for(int i = 0; i < v.length; i++)
			v[i] = res.classes[i] == res.spec.background ? 0 : visible(res.spec.getClassColor(res.classes[i]));
		return new ColorProcessor(res.width, res.height, v);
	}

	/* Black (0) is transparent in the overlay */
	private static int visible(int rgb) {
		return 0xff000000 | (rgb == 0 ? 0x010101 : rgb);
	}

	static int labelColor(int label) {
		return Color.HSBtoRGB(label * 0.618034f % 1, 0.55f + 0.45f * (label * 0.381966f % 1), 1);
	}

	private static ColorProcessor labelColors(int[] labels, int w, int h) {
		int[] v = new int[labels.length];
		for(int i = 0; i < v.length; i++)
			v[i] = labels[i] == 0 ? 0 : labelColor(labels[i]);
		return new ColorProcessor(w, h, v);
	}

	static LUT labelLut() {
		byte[][] rgb = new byte[3][256];
		for(int i = 1; i < 256; i++) {
			int c = labelColor(i);
			rgb[0][i] = (byte)(c >> 16);
			rgb[1][i] = (byte)(c >> 8);
			rgb[2][i] = (byte)c;
		}
		return new LUT(rgb[0], rgb[1], rgb[2]);
	}

	/* The centre of a pixel has .5 in a selection */
	private static Roi star(StarDist.Star s, Rectangle r, int number) {
		float[] x = new float[s.px.length], y = new float[x.length];
		for(int i = 0; i < x.length; i++) {
			x[i] = s.px[i] + 0.5f + r.x;
			y[i] = s.py[i] + 0.5f + r.y;
		}
		PolygonRoi p = new PolygonRoi(new FloatPolygon(x, y), Roi.POLYGON);
		p.setName("object " + number);
		p.setStrokeColor(new Color(labelColor(number)));
		return p;
	}

	/* The outline of each object of a label image */
	private static void outlines(List<Roi> list, int[] labels, int n, Rectangle r) {
		int w = r.width, h = r.height;
		int[][] b = new int[n + 1][];
		for(int i = 0; i < labels.length; i++) {
			int l = labels[i], x = i % w, y = i / w;
			if(l == 0)
				continue;
			if(b[l] == null)
				b[l] = new int[]{x, y, x, y};
			b[l][0] = Math.min(b[l][0], x);
			b[l][2] = Math.max(b[l][2], x);
			b[l][3] = y;
		}
		for(int l = 1; l <= n; l++) {
			if(b[l] == null)
				continue; // not in this slice of a stack
			int bw = b[l][2] - b[l][0] + 1, bh = b[l][3] - b[l][1] + 1;
			ByteProcessor bp = new ByteProcessor(bw, bh);
			for(int y = 0; y < bh; y++)
				for(int x = 0; x < bw; x++)
					if(labels[(b[l][1] + y) * w + b[l][0] + x] == l)
						bp.set(x, y, 255);
			bp.setThreshold(255, 255, ImageProcessor.NO_LUT_UPDATE);
			Roi roi = new ThresholdToSelection().convert(bp);
			roi.setLocation(roi.getXBase() + b[l][0] + r.x, roi.getYBase() + b[l][1] + r.y);
			roi.setName("object " + l);
			roi.setStrokeColor(new Color(labelColor(l)));
			list.add(roi);
		}
	}

	/* The outline of the mask, or the box */
	private static Roi detection(Detection d, ModelSpec spec, Rectangle r, int number) {
		Roi roi = null;
		if(d.mask != null) {
			ByteProcessor bp = new ByteProcessor(d.getWidth(), d.getHeight(), d.mask);
			bp.setThreshold(255, 255, ImageProcessor.NO_LUT_UPDATE);
			roi = new ThresholdToSelection().convert(bp);
			if(roi != null)
				roi.setLocation(roi.getXBase() + d.getX() + r.x, roi.getYBase() + d.getY() + r.y);
		}
		if(roi == null)
			roi = new Roi(d.x0 + r.x, d.y0 + r.y, d.x1 - d.x0, d.y1 - d.y0);
		roi.setName(spec.getClassName(d.classNumber) + " " + number);
		roi.setStrokeColor(new Color(spec.getClassColor(d.classNumber)));
		return roi;
	}

	private static void detectionTable(ResultsTable rt, ResultsTable counts, Result res, Source src, Rectangle r, Calibration cal, int slice) {
		float[] v = src.read(0, 0, 0, res.width, res.height);
		java.util.Map<Integer, double[]> classes = new java.util.TreeMap<>(); // the number, sum of the areas
		int number = 0;
		for(Detection d : res.detections) {
			int n = 0;
			double sum = 0;
			for(int y = d.getY(); y < d.getY() + d.getHeight(); y++)
				for(int x = d.getX(); x < d.getX() + d.getWidth(); x++)
					if(d.contains(x, y)) {
						n++;
						sum += v[y * res.width + x];
					}
			double area = n * cal.pixelWidth * cal.pixelHeight;
			double[] c = classes.computeIfAbsent(d.classNumber, k -> new double[2]);
			c[0]++;
			c[1] += area;
			rt.incrementCounter();
			if(slice > 0)
				rt.addValue("Slice", slice);
			rt.addValue("Object", ++number);
			rt.addValue("Class", d.classNumber);
			rt.addValue("Name", res.spec.getClassName(d.classNumber));
			rt.addValue("Score", d.score);
			rt.addValue(area(cal), area);
			rt.addValue("Mean", n == 0 ? Double.NaN : sum / n);
			rt.addValue("X", cal.getX((d.x0 + d.x1) / 2 + r.x));
			rt.addValue("Y", cal.getY((d.y0 + d.y1) / 2 + r.y));
			rt.addValue("Width", (d.x1 - d.x0) * cal.pixelWidth);
			rt.addValue("Height", (d.y1 - d.y0) * cal.pixelHeight);
		}
		for(Map.Entry<Integer, double[]> e : classes.entrySet()) {
			counts.incrementCounter();
			if(slice > 0)
				counts.addValue("Slice", slice);
			counts.addValue("Class", e.getKey());
			counts.addValue("Name", res.spec.getClassName(e.getKey()));
			counts.addValue("Count", e.getValue()[0]);
			counts.addValue("Sum of " + area(cal), e.getValue()[1]);
		}
	}

	/* The width of a pixel in cm, or 0 if it is not known */
	private static double centimetres(Calibration cal) {
		return cal.pixelWidth * switch(cal.getUnit()) {
			case "m", "meter", "metre" -> 100;
			case "cm" -> 1;
			case "mm" -> 0.1;
			default -> 0;
		};
	}

	private static String area(Calibration cal) {
		return "Area (" + (cal.getUnit().isBlank() ? "pixel" : cal.getUnit()) + "^2)";
	}

	private static void classTable(ResultsTable rt, Result res, Calibration cal, int slice) {
		long[] n = res.getClassSizes();
		double[] sum = new double[n.length];
		for(int i = 0; i < res.classes.length; i++)
			sum[res.classes[i]] += res.confidence[i];
		for(int c = 0; c < n.length; c++) {
			rt.incrementCounter();
			if(slice > 0)
				rt.addValue(res.depth > 1 ? "Frame" : "Slice", slice);
			rt.addValue("Class", c);
			rt.addValue("Name", res.spec.getClassName(c));
			rt.addValue("Pixels", n[c]);
			rt.addValue("Percent", 100.0 * n[c] / res.classes.length);
			rt.addValue(res.depth > 1 ? volume(cal) : area(cal), n[c] * cal.pixelWidth * cal.pixelHeight * (res.depth > 1 ? cal.pixelDepth : 1));
			rt.addValue("Mean score", n[c] == 0 ? Double.NaN : sum[c] / n[c]);
		}
	}

	private static void objectTable(ResultsTable rt, Result res, int[] labels, int n, Source src, Rectangle r, Calibration cal, int slice) {
		int w = res.width, h = res.height;
		float[] v = src.read(0, 0, 0, w, h);
		double[] area = new double[n + 1], x = new double[n + 1], y = new double[n + 1], sum = new double[n + 1], score = new double[n + 1];
		for(int i = 0; i < labels.length; i++) {
			int l = labels[i];
			if(l == 0)
				continue;
			area[l]++;
			x[l] += i % w + 0.5;
			y[l] += i / w + 0.5;
			sum[l] += v[i];
			if(res.maps != null)
				score[l] += res.getScore(i);
		}
		for(int l = 1; l <= n; l++) {
			rt.incrementCounter();
			if(slice > 0)
				rt.addValue("Slice", slice);
			rt.addValue("Object", l);
			rt.addValue(area(cal), area[l] * cal.pixelWidth * cal.pixelHeight);
			rt.addValue("Mean", sum[l] / area[l]);
			rt.addValue("X", cal.getX(x[l] / area[l] + r.x));
			rt.addValue("Y", cal.getY(y[l] / area[l] + r.y));
			rt.addValue("Score", res.stars != null ? res.stars.get(l - 1).probability : score[l] / area[l]);
		}
	}

	/* ---- signals ---- */

	/* The curve of a plot, the profile of a line selection, or an image with one row */
	private void signal(ImagePlus imp, Predictor p) {
		ModelSpec spec = p.getSpec();
		double[] x;
		float[] y;
		String xl = "Point", yl = "Value";
		if(imp.getProperty(Plot.PROPERTY_KEY) instanceof Plot plot) {
			float[][] xy = plot.getDataObjectArrays(0);
			if(xy == null || xy.length < 2 || xy[1] == null)
				throw new OnnxException("The plot has no curve");
			y = xy[1];
			x = new double[y.length];
			for(int i = 0; i < x.length; i++)
				x[i] = xy[0] == null ? i : xy[0][i];
			xl = plot.getLabel('x');
			yl = plot.getLabel('y');
		} else {
			double[] v;
			Roi roi = imp.getRoi();
			double step = 1;
			if(roi != null && roi.isLine()) {
				v = new ProfilePlot(imp).getProfile();
				step = imp.getCalibration().pixelWidth;
				xl = "Distance (" + (imp.getCalibration().getUnits().isBlank() ? "pixels" : imp.getCalibration().getUnits()) + ")";
			} else if(imp.getHeight() == 1 && imp.getType() != ImagePlus.COLOR_RGB)
				v = imp.getProcessor().getLine(0, 0, imp.getWidth() - 1, 0);
			else
				throw new OnnxException("The model " + spec.name + " is for signals: it needs a plot,\na line selection or an image with one row");
			if(v == null || v.length < 2)
				throw new OnnxException("The profile is empty");
			y = new float[v.length];
			x = new double[v.length];
			for(int i = 0; i < x.length; i++) {
				x[i] = i * step;
				y[i] = (float)v[i];
			}
		}
		Result res = p.predict(Source.signal(y), progress(spec.name, 0, 1));
		IJ.showProgress(1);
		String title = imp.getShortTitle();
		if(scores || spec.type == ModelSpec.Output.MAP) {
			Plot m = new Plot(title + "-output", xl, spec.type == ModelSpec.Output.MAP ? "Output" : "Score");
			float[][] curves = res.maps != null ? res.maps : new float[][]{res.confidence};
			for(int c = 0; c < curves.length; c++) {
				m.setColor(new Color(spec.getClassColor(c)));
				m.addPoints(x, toDouble(curves[c], 0, curves[c].length - 1), Plot.LINE);
			}
			m.show();
		}
		if(spec.type == ModelSpec.Output.MAP)
			return;
		if(spec.type == ModelSpec.Output.STARDIST || spec.type.isDetector())
			throw new OnnxException("This model is for images");
		List<Result.Range> ranges = res.getRanges();
		if(image || overlay) {
			Plot o = new Plot(title + "-ranges", xl, yl);
			o.setColor(Color.gray);
			o.addPoints(x, toDouble(y, 0, y.length - 1), Plot.LINE);
			o.setLineWidth(2);
			for(Result.Range g : ranges) {
				o.setColor(new Color(spec.getClassColor(g.classNumber)));
				o.addPoints(java.util.Arrays.copyOfRange(x, g.start, g.end + 1), toDouble(y, g.start, g.end), Plot.LINE);
			}
			o.show();
		}
		if(table) {
			ResultsTable rt = new ResultsTable();
			for(Result.Range g : ranges) {
				int m = g.getMaximum(y);
				rt.incrementCounter();
				rt.addValue("Class", g.classNumber);
				rt.addValue("Name", spec.type == ModelSpec.Output.PROBABILITY && spec.classNames.isEmpty() ? "object" : spec.getClassName(g.classNumber));
				rt.addValue("Start", x[g.start]);
				rt.addValue("End", x[g.end]);
				rt.addValue("Maximum at", x[m]);
				rt.addValue("Maximum", y[m]);
				rt.addValue("Area", g.getArea(x, y, false));
				rt.addValue("Area above baseline", g.getArea(x, y, true));
				rt.addValue("Score", g.confidence);
			}
			rt.show("Ranges of " + title);
		}
	}

	private static double[] toDouble(float[] v, int from, int to) {
		double[] d = new double[to - from + 1];
		for(int i = 0; i < d.length; i++)
			d[i] = v[from + i];
		return d;
	}
}
