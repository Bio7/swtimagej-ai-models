package ijai;

/* Plugins > AI Models: runs a model in the ONNX or TorchScript format (a trained neural network) on an image, a stack or a
   signal. The model can be one for cells, for plants in a drone image, for the peaks of a chromatogram: its
   description (see README.md) says how the image is prepared and what the output means.
   Macro: run("Run AI Model...", "model=/path/model.json device=CPU threshold=0 image overlay table");
*/
import java.awt.Color;
import java.awt.Rectangle;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.Map;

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

	private static final String TITLE = "AI Model", KEY_LIBRARY = "ai.library", KEY_MODEL = "ai.model", KEY_DEVICE = "ai.device";
	private static boolean image = true, overlay = true, manager, table = true, scores, stack = true;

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
			else
				model();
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

	private static Ort needRuntime() throws IOException, InterruptedException {
		Ort o = ort();
		if(o == null && Macro.getOptions() != null)
			throw new OnnxException("ONNX Runtime is not installed: Plugins > AI Models > ONNX Runtime...");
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
			throw new OnnxException("PyTorch is not installed: Plugins > AI Models > PyTorch...");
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
	private static final String CPU = "CPU", GPU = "GPU";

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

	private static final String[] DETECTION_SIZES = {"as described", "whole image scaled", "tiles in full resolution"};
	private static int detectionSize;
	private static final String[] BORDERS = {"as described", "channel 1 objects, channel 2 borders", "channel 1 borders", "not separated (output as it is)"};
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

	private void model() throws IOException, InterruptedException {
		ImagePlus imp = WindowManager.getCurrentImage();
		if(imp == null) {
			IJ.noImage();
			return;
		}
		List<String> devices = new ArrayList<>(List.of(CPU));
		if(hasGpu())
			devices.add(GPU);
		String device = Prefs.get(KEY_DEVICE, CPU);
		if(!devices.contains(device))
			device = CPU;
		boolean signal = imp.getProperty(Plot.PROPERTY_KEY) instanceof Plot;
		GenericDialog gd = new GenericDialog("Run AI Model");
		gd.addFileField("Model (.onnx, .pt, .json, .yaml):", Prefs.get(KEY_MODEL, ""), 40);
		gd.addChoice("Device:", devices.toArray(new String[0]), device);
		gd.addNumericField("Threshold (0: of the model)", 0, 3);
		gd.addChoice("Detection models:", DETECTION_SIZES, DETECTION_SIZES[detectionSize]);
		gd.addChoice("Borders of objects:", BORDERS, BORDERS[borders]);
		gd.addCheckbox("Image of the classes or objects", image);
		gd.addCheckbox("Overlay", overlay);
		gd.addCheckbox("Add objects to the ROI Manager", manager);
		gd.addCheckbox("Table", table);
		gd.addCheckbox("Scores (map)", scores);
		boolean frames = !signal && imp.getNSlices() * imp.getNFrames() > 1;
		if(frames)
			gd.addCheckbox("Process entire stack", stack);
		gd.showDialog();
		if(gd.wasCanceled())
			return;
		Path file = Path.of(gd.getNextString().strip());
		device = gd.getNextChoice();
		double threshold = gd.getNextNumber();
		detectionSize = gd.getNextChoiceIndex();
		borders = gd.getNextChoiceIndex();
		image = gd.getNextBoolean();
		overlay = gd.getNextBoolean();
		manager = gd.getNextBoolean();
		table = gd.getNextBoolean();
		scores = gd.getNextBoolean();
		if(frames)
			stack = gd.getNextBoolean();
		if(gd.invalidNumber())
			throw new OnnxException("Invalid number");
		if(!Files.isRegularFile(file))
			throw new OnnxException("File not found: " + file);
		Path description = ModelSpec.findDescription(file);
		boolean known = false;
		if(description == null && !Model.isTorch(file)) {
			Ort ort = needRuntime();
			if(ort == null)
				return;
			try (OnnxModel m = new OnnxModel(ort, file, OnnxModel.Device.CPU)) {
				known = ModelSpec.guess(m).isDescribed(); // detection models with the names of the classes
			}
		}
		if(description == null && Model.isTorch(file) && Macro.getOptions() != null)
			throw new OnnxException(file.getFileName() + " has no description: Plugins > AI Models > Describe AI Model...");
		if(description == null && !known && Macro.getOptions() == null) {
			description = describe(file);
			if(description == null)
				return;
		}
		Prefs.set(KEY_MODEL, file.toString());
		Prefs.set(KEY_DEVICE, device);
		ModelSpec spec = description == null ? null : ModelSpec.read(description);
		if(spec != null && Model.isModel(file))
			spec.file = file; // the one that was chosen (e.g. bioimage.io has several formats)
		if(spec != null && spec.type != ModelSpec.Output.STARDIST && !spec.type.isDetector() && borders > 0)
			borders(spec);
		synchronized(AI_Model.class) {
			Model m = load(spec, spec == null ? file : spec.file, device.equals(GPU));
			if(m == null)
				return;
			if(spec == null) {
				spec = ModelSpec.guess(m);
				if(!known)
					IJ.log("AI model: " + file.getFileName() + (spec.type.isDetector() ? " has no description, it is used as a model of the type " + spec.type.id + " without names of the classes"
						: " has no description, the values of the image are used as they are"));
			}
			if(threshold > 0)
				spec.threshold = threshold;
			if(detectionSize > 0)
				spec.fit = detectionSize == 1;
			double cm = centimetres(imp.getCalibration());
			if(spec.resolution > 0 && (cm <= 0 || Math.abs(Math.log(cm / spec.resolution)) > 0.2))
				IJ.log("AI model: " + spec.name + " was trained with " + spec.resolution + " cm per pixel, the image has "
						+ (cm > 0 ? String.format(Locale.ROOT, "%.3g", cm) + " cm: scale it (Image > Scale...) for good results" : "no such scale (Image > Properties...)"));
			Rectangle part = imp.getRoi() != null && imp.getRoi().isArea() ? imp.getRoi().getBounds() : new Rectangle(0, 0, imp.getWidth(), imp.getHeight());
			if(spec.fitTiles(part.width, part.height, imp.getNSlices(), memory()))
				IJ.log("AI model: " + spec.name + " runs with smaller tiles (" + spec.tile + " pixels) because of the memory of this computer: "
						+ "models that need a wide surrounding can be less exact. Set the size in the description to change it");
			Predictor p = new Predictor(m, spec);
			if(spec.isFrom0To1() && !spec.isSignal() && imp.getStatistics().max > 10)
				IJ.log("AI model: " + spec.name + " expects values from 0 to 1, the image has up to " + IJ.d2s(imp.getStatistics().max, 0)
						+ ": convert it to 32 bit and divide it (e.g. by 255) for good results");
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
					if(spec.is3D())
						volumes(imp, p, !frames || stack);
					else
						images(imp, p, !frames || stack);
				} finally {
					imp.unlock();
				}
			}
			boolean cpu = device.equals(GPU) && m instanceof TorchModel tm && !tm.isGpu();
			if(cpu && cpuNote != m) {
				cpuNote = m;
				IJ.log("AI model: " + spec.name + " ran on the CPU: PyTorch can't compute a part of it on this GPU");
			}
			IJ.showStatus(spec.name + ": " + (System.nanoTime() - t) / 1000000 + " ms (" + (cpu ? CPU : device) + ")");
		}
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

	private void images(ImagePlus imp, Predictor p, boolean all) {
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
			Result res = p.predict(source(imp, spec.channels, z, t, r, spec.type.isDetector()), progress(spec.name, i, frames));
			int slice = frames > 1 ? (nt > 1 && nz > 1 ? i + 1 : Math.max(z, t)) : 0;
			String label = frames > 1 ? nt > 1 ? "z" + z + " t" + t : "z" + z : null;
			List<Roi> found = new ArrayList<>();
			if(spec.type == ModelSpec.Output.CLASSES) {
				if(image)
					out.addSlice(label, classImage(res));
				if(scores)
					map.addSlice(label, new FloatProcessor(r.width, r.height, res.confidence));
				if(table)
					classTable(rt, res, imp.getCalibration(), slice);
				if(overlay) {
					ImageRoi ir = new ImageRoi(r.x, r.y, classColors(res));
					ir.setZeroTransparent(true);
					ir.setOpacity(0.4);
					ir.setName(spec.name);
					found.add(ir);
				}
			} else {
				if(scores || spec.type == ModelSpec.Output.MAP)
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
				if(image)
					out.addSlice(label, new FloatProcessor(r.width, r.height, toFloat(labels)));
				if(res.detections != null) {
					for(Detection d : res.detections)
						found.add(detection(d, res.spec, r, found.size() + 1));
					if(table)
						detectionTable(rt, counts, res, source(imp, 1, z, t, r, false), r, imp.getCalibration(), slice);
				} else if(res.stars != null) {
					for(StarDist.Star s : res.stars)
						found.add(star(s, r, found.size() + 1));
				} else if(spec.type == ModelSpec.Output.BOUNDARIES) {
					if(overlay || manager)
						outlines(found, labels, n, r);
				} else if(overlay) {
					ImageRoi ir = new ImageRoi(r.x, r.y, labelColors(labels, r.width, r.height));
					ir.setZeroTransparent(true);
					ir.setOpacity(0.4);
					found.add(ir);
				}
				if(table && res.detections == null)
					objectTable(rt, res, labels, n, source(imp, 1, z, t, r, false), r, imp.getCalibration(), slice);
			}
			for(Roi f : found) {
				if(frames > 1 || imp.getStackSize() > 1)
					if(hyper)
						f.setPosition(0, z, t);
					else
						f.setPosition(imp.getStackIndex(1, z, t));
				if(overlay)
					o.add(f);
				if(!(f instanceof ImageRoi))
					rois.add(f);
			}
		}
		IJ.showProgress(1);
		if(out.getSize() > 0)
			show(imp, objects(spec) ? labelStack(out, most) : out, title + (objects(spec) ? "-objects" : "-classes"), r, 1, objects(spec) ? most : 0, nz, nt, all);
		if(map.getSize() > 0)
			show(imp, map, title + (spec.type == ModelSpec.Output.MAP ? "-output" : "-scores"), r, Math.max(1, maps), 0, nz, nt, all);
		if(overlay && o.size() > 0)
			imp.setOverlay(o);
		if(manager && !rois.isEmpty()) {
			RoiManager rm = RoiManager.getRoiManager();
			for(Roi f : rois)
				rm.addRoi((Roi)f.clone());
		}
		if(table && rt.size() > 0)
			rt.show((objects(spec) ? "Objects of " : "Classes of ") + title);
		if(table && counts.size() > 0)
			counts.show("Counts of " + title);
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

	private void volumes(ImagePlus imp, Predictor p, boolean all) {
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
			Result res = p.predict(volume(imp, spec.channels, t, r), progress(spec.name, i, nt));
			int n = 0;
			if(objects) {
				IJ.showStatus(spec.name + ": objects...");
				for(int l : res.getLabels())
					n = Math.max(n, l);
				most = Math.max(most, n);
			}
			if(res.maps != null)
				maps = res.maps.length;
			for(int z = 1; z <= nz; z++) {
				Result s = res.getSlice(z - 1);
				String label = "z" + z + (nt > 1 ? " t" + t : "");
				if(image && spec.type != ModelSpec.Output.MAP)
					out.addSlice(label, objects ? new FloatProcessor(r.width, r.height, toFloat(s.getLabels())) : classImage(s));
				if(scores && s.confidence != null)
					map.addSlice(label, new FloatProcessor(r.width, r.height, s.confidence));
				if((scores || spec.type == ModelSpec.Output.MAP) && s.maps != null)
					for(int c = 0; c < maps; c++)
						map.addSlice(label, new FloatProcessor(r.width, r.height, s.maps[c]));
				List<Roi> found = new ArrayList<>();
				if(overlay && spec.type != ModelSpec.Output.MAP) {
					ImageRoi ir = new ImageRoi(r.x, r.y, objects ? labelColors(s.getLabels(), r.width, r.height) : classColors(s));
					ir.setZeroTransparent(true);
					ir.setOpacity(0.4);
					ir.setName(spec.name);
					found.add(ir);
				}
				if(manager && objects) {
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
			if(table && objects)
				volumeTable(rt, res, n, volume(imp, 1, t, r), r, imp.getCalibration(), frame);
			else if(table && res.classes != null)
				classTable(rt, res, imp.getCalibration(), frame);
		}
		IJ.showProgress(1);
		if(out.getSize() > 0)
			show(imp, objects ? labelStack(out, most) : out, title + (objects ? "-objects" : "-classes"), r, 1, objects ? most : 0, nz, nt, true);
		if(map.getSize() > 0)
			show(imp, map, title + (spec.type == ModelSpec.Output.MAP ? "-output" : "-scores"), r, maps, 0, nz, nt, true);
		if(overlay && o.size() > 0)
			imp.setOverlay(o);
		if(!rois.isEmpty()) {
			RoiManager rm = RoiManager.getRoiManager();
			for(Roi f : rois)
				rm.addRoi(f);
		}
		if(table && rt.size() > 0)
			rt.show((objects ? "Objects of " : "Classes of ") + title);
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

	private static void show(ImagePlus imp, ImageStack s, String title, Rectangle r, int channels, int labels, int nz, int nt, boolean all) {
		ImagePlus out = new ImagePlus(title, s);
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
		out.show();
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

	private static int labelColor(int label) {
		return Color.HSBtoRGB(label * 0.618034f % 1, 0.55f + 0.45f * (label * 0.381966f % 1), 1);
	}

	private static ColorProcessor labelColors(int[] labels, int w, int h) {
		int[] v = new int[labels.length];
		for(int i = 0; i < v.length; i++)
			v[i] = labels[i] == 0 ? 0 : labelColor(labels[i]);
		return new ColorProcessor(w, h, v);
	}

	private static LUT labelLut() {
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
