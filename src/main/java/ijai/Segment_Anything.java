package ijai;

/* Plugins > AI Models > Segment Anything > Segment Object at Selection..., Segment All Objects..., Segment Through Stack...:
   one dialog for the three tasks (Find), preset by the command. With a Segment Anything model (SAM, SAM 2, MobileSAM ...) in the ONNX format
   (ijai.sam.Sam, ijai.sam.SamVideo): the object at points or in a box (the selection, or each selection of the ROI Manager),
   all objects (a grid of points), or the object through a stack (SAM 2 with memory).
   Macro: makeSelection("point", newArray(120, 300), newArray(80, 95));
          run("Segment Object at Selection...", "model=[/models/sam2.1-hiera-tiny-ONNX] points=[one object from all points] outline table");
   All objects: run("Segment All Objects...", "model=[/models/sam2.1-hiera-tiny-ONNX] grid=32 smallest=0 label outline table");
   Through a stack: makePoint(98, 26); run("Segment Through Stack...", "model=[/models/microsam2-hvit-t-cells-onnx] label table");
   find= chooses another task than the one of the command.
   More options (device=, iou=, stability=, overlap=, linking=) are read without "more" too. The model: its name in the list or its path.
*/
import java.awt.Color;
import java.awt.Rectangle;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import ij.CompositeImage;
import ij.IJ;
import ij.ImagePlus;
import ij.ImageStack;
import ij.Macro;
import ij.Prefs;
import ij.WindowManager;
import ij.gui.GenericDialog;
import ij.gui.ImageRoi;
import ij.gui.Overlay;
import ij.gui.PointRoi;
import ij.gui.Roi;
import ij.measure.Calibration;
import ij.measure.ResultsTable;
import ij.plugin.PlugIn;
import ij.plugin.filter.ThresholdToSelection;
import ij.plugin.frame.RoiManager;
import ij.process.ByteProcessor;
import ij.process.ColorProcessor;
import ij.process.FloatPolygon;
import ij.process.ImageProcessor;
import ij.process.LUT;
import ij.process.ShortProcessor;
import ijai.core.OnnxException;
import ijai.core.OnnxModel;
import ijai.core.Ort;
import ijai.sam.Sam;
import ijai.sam.SamVideo;

public class Segment_Anything implements PlugIn {

	private static final String TITLE = "Segment Anything";
	static final String KEY_MODEL = "ai.sam.model";
	private static final String[] POINTS = {"one object from all points", "an object for each point"};
	private static int points;
	private static boolean useManager, add, labels = true, table = true;
	/* The class of an object: from the name or the group of its selection; and only the inside of an area selection */
	private static final String[] CLASS_FROM = {"none", "the name of the selection", "the group of the selection"};
	private static int classFrom;
	private static boolean inside = true;

	/* The model stays loaded, the encoded images of the last slices are kept */
	private static Sam sam;
	private static String samKey;
	private static final int CACHED = 8;
	private static final Map<String, Sam.Embedding> embeddings = new LinkedHashMap<>(16, 0.75f, true) {

		private static final long serialVersionUID = 1L;

		@Override
		protected boolean removeEldestEntry(Map.Entry<String, Sam.Embedding> eldest) {
			return size() > CACHED;
		}
	};

	@Override
	public void run(String arg) {
		try {
			dialog(arg.equals("object") ? 0 : arg.equals("everything") ? 1 : arg.equals("propagate") ? 2 : -1);
		} catch(OnnxException | IOException e) {
			IJ.showProgress(1);
			if("Cancelled".equals(e.getMessage()))
				IJ.showStatus(TITLE + ": cancelled");
			else
				IJ.error(TITLE, e instanceof java.nio.file.NoSuchFileException ? "File not found:\n" + e.getMessage() : String.valueOf(e.getMessage()));
		} catch(InterruptedException e) {
			Thread.currentThread().interrupt();
		}
	}

	/* ---- The dialog: the image, the model, the task, its fields, the results; a preview of the selection ---- */

	static final String[] TASKS = {"the object at the selection", "all objects", "the object through the stack"};
	private static int task = -1; // -1: by the selection
	private static boolean outline = true, more, preview = true;

	/* The SAM models of the list (image models and SAM 2 with memory); the models of earlier versions are added */
	static Map<String, Path> samModels() {
		for(String key : new String[]{KEY_MODEL, KEY_VIDEO}) {
			String s = Prefs.get(key, "");
			if(!s.isBlank())
				try {
					Path p = Path.of(s).toAbsolutePath().normalize();
					if(Files.exists(p) && !Models.list().contains(p))
						Models.use(p);
				} catch(RuntimeException e) {
					// not a path
				}
		}
		List<Path> sam = new ArrayList<>();
		for(Path p : Models.list())
			if(SamVideo.isVideo(p) || Sam.isSam(p))
				sam.add(p);
		return Models.named(sam);
	}

	private void dialog(int preset) throws IOException, InterruptedException {
		ImagePlus current = WindowManager.getCurrentImage();
		if(current == null) {
			IJ.noImage();
			return;
		}
		String options = Macro.getOptions();
		boolean macro = options != null;
		RoiManager rm = RoiManager.getInstance();
		int[] ids = WindowManager.getIDList(); // in the order of the image choice
		Map<String, Path> named = samModels();
		String[] items = AI_Model.modelItems(named, macro ? Macro.getValue(options, "model", null) : null, false);
		boolean stack0 = current.getNSlices() * current.getNFrames() > 1;
		Roi roi = current.getRoi();
		int t0 = preset >= 0 ? preset : macro ? 0 : task >= 0 && (task != 2 || stack0) ? task : roi == null && (rm == null || rm.getCount() == 0) ? 1 : 0;
		/* The model: the last of the task */
		String model0 = items[0];
		String lastOfTask = Prefs.get(t0 == 2 ? KEY_VIDEO : KEY_MODEL, "");
		for(Map.Entry<String, Path> e : named.entrySet())
			if(e.getValue().toString().equals(lastOfTask))
				model0 = e.getKey();
		Sam.Everything s = settings();
		/* Without a macro the dialog doesn't block the images: the selection can be made and changed while it is open */
		GenericDialog gd = macro ? new GenericDialog(TITLE) : new ij.gui.NonBlockingGenericDialog(TITLE);
		gd.addImageChoice("Image:", current.getTitle());
		gd.addChoice("Model:", items, model0);
		gd.addRadioButtonGroup("Find:", TASKS, 3, 1, TASKS[t0]);
		gd.addChoice("Points:", POINTS, POINTS[points]);
		gd.addCheckbox("Each selection of the ROI Manager is an object (on its slice)", useManager && rm != null && rm.getCount() > 0);
		gd.addChoice("Class from:", CLASS_FROM, CLASS_FROM[classFrom]);
		gd.addCheckbox("Keep only the inside of an area selection", inside);
		gd.addChoice("Axis (stacks with slices and frames):", AXES, AXES[axis]);
		gd.addNumericField("Grid: points per side", s.pointsPerSide, 0);
		gd.addNumericField("Smallest object (pixels)", s.minArea, 0);
		gd.addCheckbox("All slices of the stack", allSlices);
		gd.addCheckbox("Link the objects through the slices (3D)", Prefs.get(KEY_LINK, false));
		gd.addCheckbox("Label image", labels);
		gd.addCheckbox("Outline on the image (selection or overlay)", outline);
		gd.addCheckbox("Add objects to the ROI Manager", add);
		gd.addCheckbox("Table", table);
		gd.addCheckbox("More options (device, IoU, stability, overlap, linking)", more);
		gd.addCheckbox("Show the object while selecting (preview)", preview);
		gd.addMessage("\n\n ");
		gd.setOKLabel("Run");
		Preview pv = null;
		if(!macro) {
			Map<String, Boolean> video = new java.util.HashMap<>();
			for(Map.Entry<String, Path> e : named.entrySet())
				video.put(e.getKey(), SamVideo.isVideo(e.getValue()));
			pv = new Preview(gd, ids, named, video, rm, AI_Model.device(AI_Model.devices()));
			DialogParts.ui(pv::wire);
		}
		try {
			gd.showDialog();
		} finally {
			if(pv != null)
				pv.close();
		}
		if(gd.wasCanceled())
			return;
		ImagePlus imp = gd.getNextImage();
		if(imp == null)
			throw new OnnxException("The image is closed");
		int nz = imp.getNSlices(), nt = imp.getNFrames();
		boolean stack = nz * nt > 1, slices = nz > 1, both = nz > 1 && nt > 1;
		String item = gd.getNextChoice();
		int k = Math.max(0, Arrays.asList(TASKS).indexOf(gd.getNextRadioButton()));
		points = gd.getNextChoiceIndex();
		useManager = gd.getNextBoolean();
		classFrom = gd.getNextChoiceIndex();
		inside = gd.getNextBoolean();
		axis = gd.getNextChoiceIndex();
		double grid = gd.getNextNumber(), smallest = gd.getNextNumber();
		allSlices = gd.getNextBoolean();
		boolean linkBox = gd.getNextBoolean(), link = slices && linkBox; // always read: the order of the fields
		labels = gd.getNextBoolean();
		outline = gd.getNextBoolean();
		add = gd.getNextBoolean();
		table = gd.getNextBoolean();
		boolean m = gd.getNextBoolean();
		boolean pre = gd.getNextBoolean();
		if(gd.invalidNumber() || grid < 1 || grid > 256)
			throw new OnnxException("Points per side: 1 - 256");
		if(!macro) {
			task = k;
			more = m;
			preview = pre;
		}
		Path file = AI_Model.chosenModel(item, named);
		if(file == null)
			return;
		List<String> devices = AI_Model.devices();
		String device = AI_Model.device(devices);
		double linkIou = Prefs.get(KEY_LINK_IOU, 0.5);
		if(m || AI_Model.has(options, "device") || AI_Model.has(options, "iou") || AI_Model.has(options, "stability") || AI_Model.has(options, "overlap")
				|| AI_Model.has(options, "linking")) {
			GenericDialog g2 = new GenericDialog(TITLE + ": More Options");
			g2.addChoice("Device:", devices.toArray(new String[0]), device);
			g2.addNumericField("IoU (least predicted; 0: of the model)", s.iou, 2);
			g2.addNumericField("Stability (least)", s.stability, 2);
			g2.addNumericField("Overlap of the boxes (most)", s.overlap, 2);
			g2.addNumericField("Linking: least IoU", linkIou, 2);
			g2.addMessage("IoU, stability and overlap: for all objects. Linking: for all objects through the slices.");
			g2.showDialog();
			if(g2.wasCanceled())
				return;
			device = g2.getNextChoice();
			double iou = g2.getNextNumber(), stability = g2.getNextNumber(), overlap = g2.getNextNumber();
			linkIou = g2.getNextNumber();
			if(g2.invalidNumber())
				throw new OnnxException("Invalid number");
			Prefs.set(KEY_IOU, iou);
			Prefs.set(KEY_STABILITY, stability);
			Prefs.set(KEY_OVERLAP, overlap);
			Prefs.set(KEY_LINK_IOU, linkIou);
		}
		if(!Files.exists(file))
			throw new OnnxException("File not found: " + file);
		Prefs.set(AI_Model.KEY_DEVICE, device);
		Models.use(file);
		if(k == 2) {
			if(!stack)
				throw new OnnxException("Through the stack needs a stack (slices or frames)");
			if(!SamVideo.isVideo(file))
				throw new OnnxException(Models.name(file) + " has no memory: through the stack needs a SAM 2 model with memory,\ne.g. jax-image-tools/microsam2-hvit-t-cells-onnx (cells) or sam21-tiny-video-onnx");
			propagate(imp, file, device, nz == 1 || both && axis == 1);
			return;
		}
		Prefs.set(KEY_MODEL, file.toString());
		if(k == 1) {
			Prefs.set(KEY_POINTS, (int)grid);
			Prefs.set(KEY_SMALLEST, (int)smallest);
			if(slices)
				Prefs.set(KEY_LINK, link);
			boolean all = stack && allSlices;
			everything(imp, file, device, all, link && all, linkIou);
		} else
			segment(imp, file, device);
	}

	/*
	 * The live part of the dialog: the fields of the task, the status line, and the preview: at each change of the
	 * selection (or of the fields) the object is segmented in a thread and shown as overlay; the newest change wins.
	 * The overlays of the images come back when the dialog closes.
	 */
	private static final class Preview implements ij.gui.RoiListener {

		private static final Color COLOR = new Color(255, 200, 0);
		private final GenericDialog gd;
		private final int[] ids;
		private final Map<String, Path> named;
		private final Map<String, Boolean> video;
		private final RoiManager rm;
		private final String device;
		private final java.util.concurrent.ExecutorService worker = java.util.concurrent.Executors.newSingleThreadExecutor(r -> {
			Thread t = new Thread(r, "Segment Anything preview");
			t.setDaemon(true);
			return t;
		});
		private final java.util.concurrent.atomic.AtomicLong generation = new java.util.concurrent.atomic.AtomicLong();
		private final Map<ImagePlus, Overlay> saved = new java.util.HashMap<>();
		private boolean closed;
		private volatile String previewText = "";
		private volatile ImagePlus target;
		private org.eclipse.swt.widgets.Combo image, model, pts, ax;
		private org.eclipse.swt.widgets.Button[] find;
		private org.eclipse.swt.widgets.Text grid, small;
		private org.eclipse.swt.widgets.Button manager, keep, all, link, out, show;

		Preview(GenericDialog gd, int[] ids, Map<String, Path> named, Map<String, Boolean> video, RoiManager rm, String device) {
			this.gd = gd;
			this.ids = ids == null ? new int[0] : ids;
			this.named = named;
			this.video = video;
			this.rm = rm;
			this.device = device;
		}

		/* On the display thread */
		void wire() {
			image = DialogParts.choice(gd, 0);
			model = DialogParts.choice(gd, 1);
			pts = DialogParts.choice(gd, 2);
			ax = DialogParts.choice(gd, 4);
			find = DialogParts.radios(gd, 0);
			grid = DialogParts.number(gd, 0);
			small = DialogParts.number(gd, 1);
			manager = DialogParts.checkbox(gd, 0);
			keep = DialogParts.checkbox(gd, 1);
			all = DialogParts.checkbox(gd, 2);
			link = DialogParts.checkbox(gd, 3);
			out = DialogParts.checkbox(gd, 5);
			show = DialogParts.checkbox(gd, 9);
			if(find.length < 3)
				return;
			Runnable both = () -> {
				schedule();
				update();
			};
			DialogParts.onChange(both, image, model, pts, manager, keep, show);
			DialogParts.onChange(both, find);
			DialogParts.onChange(this::update, all, grid);
			Roi.addRoiListener(this);
			both.run();
		}

		private ImagePlus image() {
			int i = image == null ? -1 : image.getSelectionIndex();
			return i < 0 || i >= ids.length ? null : WindowManager.getImage(ids[i]);
		}

		@Override
		public void roiModified(ImagePlus imp, int id) {
			if(imp == null || imp != target)
				return;
			later(() -> {
				schedule();
				update();
			});
		}

		/* On the display thread, if the dialog is still open */
		private void later(Runnable r) {
			org.eclipse.swt.widgets.Display.getDefault().asyncExec(() -> {
				org.eclipse.swt.widgets.Shell sh = gd.getShell();
				if(sh != null && !sh.isDisposed() && sh.isVisible())
					r.run();
			});
		}

		private void update() {
			ImagePlus imp = image();
			target = imp;
			int k = DialogParts.selected(find);
			boolean stack = imp != null && imp.getNSlices() * imp.getNFrames() > 1, slices = imp != null && imp.getNSlices() > 1;
			boolean both = imp != null && imp.getNSlices() > 1 && imp.getNFrames() > 1;
			DialogParts.enable(stack, find[2]);
			if(k == 2 && !stack) {
				DialogParts.select(find, 0);
				k = 0;
			}
			boolean prompt = k != 1;
			DialogParts.enable(prompt, pts, manager, DialogParts.choice(gd, 3), keep);
			DialogParts.enable(k == 2 && both, ax);
			DialogParts.enable(k == 1, grid, small);
			DialogParts.enable(k == 1 && stack, all);
			DialogParts.enable(k == 1 && slices && DialogParts.on(all), link);
			DialogParts.enable(k != 2, out);
			DialogParts.enable(k == 0, show);
			String m = model == null ? "" : model.getText();
			boolean isVideo = Boolean.TRUE.equals(video.get(m));
			/* Through the stack needs a model with memory: the first of the list */
			if(k == 2 && !isVideo && model != null)
				for(int i = 0; i < model.getItemCount(); i++)
					if(Boolean.TRUE.equals(video.get(model.getItem(i)))) {
						model.select(i);
						m = model.getItem(i);
						isVideo = true;
						break;
					}
			String first = m.isEmpty() ? "No model yet: download or add one with Plugins > AI Models > Models..." : "Model: " + m + (isVideo ? " (SAM 2 with memory)." : ".");
			String what;
			if(imp == null)
				what = "The image is closed.";
			else {
				int n = rm == null ? 0 : rm.getCount();
				Roi r = imp.getRoi();
				boolean each = pts != null && pts.getSelectionIndex() == 1;
				String prompts = DialogParts.on(manager) ? (n == 1 ? "the object" : n + " objects") + " of the ROI Manager's selection" + (n == 1 ? "" : "s")
						: r == null ? null
						: r.getType() == Roi.POINT ? (each && r.size() > 1 ? r.size() + " objects, one for each point," : "the object at " + r.size() + " point" + (r.size() == 1 ? "" : "s"))
								+ " on slice " + imp.getCurrentSlice()
						: "the object in the " + (DialogParts.on(keep) && r.getType() != Roi.RECTANGLE ? "selection" : "box of the selection") + " on slice " + imp.getCurrentSlice();
				if(k == 2) {
					if(!isVideo)
						what = "Through the stack needs a SAM 2 model with memory (microsam2-hvit-t-cells, sam21-tiny-video).";
					else if(prompts == null)
						what = "Select the object on one slice (points or a rectangle): the dialog stays open.";
					else
						what = "Follows " + prompts + " through " + imp.getNSlices() * imp.getNFrames() + " slices: about 2 s for each slice and object. Esc cancels.";
				} else if(k == 1) {
					int g = 32;
					try {
						g = Integer.parseInt(DialogParts.text(grid).strip());
					} catch(NumberFormatException e) {
						// the default
					}
					int sl = DialogParts.on(all) ? imp.getNSlices() * imp.getNFrames() : 1;
					what = g + " x " + g + " points on " + (sl == 1 ? "this slice" : sl + " slices") + ": about " + Math.max(1, Math.round(45.0 * g * g / 1024 * sl)) + " s on the processor. Esc cancels.";
				} else if(isVideo && !Sam.isSam(named.getOrDefault(m, Path.of(""))))
					what = m + " works only through the stack: choose a model for images (e.g. sam2.1-hiera-tiny-ONNX).";
				else
					what = prompts == null ? "Select the object: points (multi-point tool), a rectangle or another area; the dialog stays open." : "Finds " + prompts + ".";
			}
			String p = k == 0 && DialogParts.on(show) ? previewText : "";
			DialogParts.status(gd, first + "\n" + what + "\n" + (p.isEmpty() ? " " : p));
		}

		private void text(String s) {
			previewText = s;
			later(this::update);
		}

		/* On the display thread: the prompts of now, segmented in the thread */
		private void schedule() {
			long g = generation.incrementAndGet();
			ImagePlus imp = image();
			boolean on = DialogParts.selected(find) == 0 && DialogParts.on(show);
			restoreOthers(on ? imp : null);
			if(!on || imp == null) {
				previewText = "";
				return;
			}
			Path file = Models.find(model.getText(), named);
			Roi r = imp.getRoi();
			int slice = imp.getCurrentSlice();
			List<Roi> rois = new ArrayList<>();
			if(DialogParts.on(manager)) {
				if(rm != null)
					for(Roi x : rm.getRoisAsArray())
						if(index(imp, x) == slice)
							rois.add(x);
			} else if(r != null && (r.getType() == Roi.POINT || r.isArea()))
				rois.add((Roi)r.clone());
			if(file == null || rois.isEmpty()) {
				show(imp, List.of(), slice);
				previewText = file == null ? "" : "Preview: no selection" + (DialogParts.on(manager) ? " of the ROI Manager on this slice" : "") + ".";
				return;
			}
			boolean each = pts.getSelectionIndex() == 1, clip = DialogParts.on(keep);
			worker.submit(() -> run(g, imp, file, slice, rois, each, clip));
		}

		private void run(long g, ImagePlus imp, Path file, int slice, List<Roi> rois, boolean each, boolean clip) {
			if(generation.get() != g)
				return;
			try {
				List<Job> jobs = new ArrayList<>();
				for(Roi x : rois)
					jobs(jobs, x, slice, each);
				if(!cached(imp, slice))
					text("Preview: encoding slice " + slice + " (some seconds) ...");
				long t = System.nanoTime();
				List<Roi> found = new ArrayList<>();
				long pixels = 0;
				double score = 0;
				for(Job j : jobs) {
					if(generation.get() != g)
						return;
					Sam.Mask m = segment(imp, file, device, slice, j.prompt);
					if(m == null)
						return;
					if(clip)
						clip(m.logits, j.from, imp.getWidth(), imp.getHeight());
					if(!Float.isNaN(m.objectScore) && m.objectScore < 0 || m.area() == 0)
						continue;
					Roi o = outline(m);
					if(o == null)
						continue;
					found.add(o);
					pixels += m.area();
					score = Math.max(score, m.iou);
				}
				if(generation.get() != g)
					return;
				show(imp, found, slice);
				long ms = (System.nanoTime() - t) / 1000000;
				text(found.isEmpty() ? "Preview: no object here." : "Preview: " + (found.size() == 1 ? pixels + " pixels, score " + IJ.d2s(score, 2) : found.size() + " objects, " + pixels + " pixels") + " (" + ms + " ms).");
			} catch(OnnxException | IOException e) {
				show(imp, List.of(), slice);
				text("Preview: " + e.getMessage());
			} catch(InterruptedException e) {
				Thread.currentThread().interrupt();
			} catch(RuntimeException e) {
				text("Preview: " + e);
			}
		}

		/* The overlay of the image before the preview, and the outlines */
		private synchronized void show(ImagePlus imp, List<Roi> rois, int slice) {
			if(closed)
				return;
			if(!saved.containsKey(imp)) {
				if(rois.isEmpty())
					return;
				saved.put(imp, imp.getOverlay() == null ? null : imp.getOverlay().duplicate());
			}
			Overlay base = saved.get(imp);
			Overlay o = base == null ? new Overlay() : base.duplicate();
			for(Roi r : rois) {
				r.setStrokeColor(COLOR);
				r.setStrokeWidth(2);
				r.setName("Segment Anything preview");
				if(imp.getStackSize() > 1)
					r.setPosition(slice);
				o.add(r);
			}
			imp.setOverlay(o.size() == 0 ? null : o);
		}

		private synchronized void restoreOthers(ImagePlus keepIt) {
			for(java.util.Iterator<Map.Entry<ImagePlus, Overlay>> it = saved.entrySet().iterator(); it.hasNext();) {
				Map.Entry<ImagePlus, Overlay> e = it.next();
				if(e.getKey() != keepIt) {
					e.getKey().setOverlay(e.getValue());
					it.remove();
				}
			}
		}

		void close() {
			generation.incrementAndGet();
			Roi.removeRoiListener(this);
			worker.shutdown();
			try {
				worker.awaitTermination(30, java.util.concurrent.TimeUnit.SECONDS);
			} catch(InterruptedException e) {
				Thread.currentThread().interrupt();
			}
			synchronized(this) {
				closed = true;
				restoreOthers(null);
			}
		}
	}

	/* An object and the slice (stack index) of its prompt */
	private record Job(Sam.Prompt prompt, int index, Roi from) {
	}

	private void segment(ImagePlus imp, Path file, String device) throws IOException, InterruptedException {
		RoiManager rm = RoiManager.getInstance();
		List<Job> jobs = new ArrayList<>();
		if(useManager) {
			if(rm == null || rm.getCount() == 0)
				throw new OnnxException("The ROI Manager has no selections");
			for(Roi r : rm.getRoisAsArray())
				jobs(jobs, r, index(imp, r));
		} else {
			Roi r = imp.getRoi();
			if(r == null)
				throw new OnnxException("Select points (multi-point tool) or a rectangle on the object");
			jobs(jobs, r, imp.getCurrentSlice());
		}
		if(jobs.isEmpty())
			throw new OnnxException("No points or areas in the selection");
		synchronized(Segment_Anything.class) {
			Sam s = load(file, device.equals(AI_Model.GPU));
			if(s == null)
				return;
			long t = System.nanoTime();
			int w = imp.getWidth(), h = imp.getHeight();
			Calibration cal = imp.getCalibration();
			ImageStack labelStack = labels ? new ImageStack(w, h, imp.getStackSize()) : null;
			ImageStack classStack = null;
			Map<String, Integer> classes = new LinkedHashMap<>();
			ResultsTable rt = table ? new ResultsTable() : null;
			List<Roi> found = new ArrayList<>();
			Roi last = null;
			int n = 0;
			for(int i = 0; i < jobs.size(); i++) {
				Job job = jobs.get(i);
				IJ.showProgress(i, jobs.size());
				Sam.Embedding e = embedding(s, imp, job.index);
				Sam.Mask m = s.segment(e, job.prompt);
				if(inside)
					clip(m.logits, job.from, w, h);
				if(!Float.isNaN(m.objectScore) && m.objectScore < 0 || m.area() == 0) {
					IJ.log(TITLE + ": no object at " + describe(job.from) + (imp.getStackSize() > 1 ? " in slice " + job.index : ""));
					continue;
				}
				n++;
				Roi roi = outline(m);
				if(roi == null)
					continue;
				String c = className(job.from);
				int ci = c.isEmpty() ? 0 : classes.computeIfAbsent(c, k -> classes.size() + 1);
				roi.setName(c.isEmpty() ? "object " + n : c + " " + n);
				roi.setStrokeColor(new Color(AI_Model.labelColor(ci > 0 ? ci : n)));
				if(classFrom == 2 && job.from.getGroup() > 0)
					roi.setGroup(job.from.getGroup());
				if(ci > 0 && labels) {
					if(classStack == null)
						classStack = new ImageStack(w, h, imp.getStackSize());
					if(classStack.getPixels(job.index) == null)
						classStack.setPixels(new byte[w * h], job.index);
					byte[] v = (byte[])classStack.getPixels(job.index);
					for(int k = 0; k < v.length; k++)
						if(m.logits[k] > 0 && v[k] == 0)
							v[k] = (byte)Math.min(ci, 255);
				}
				if(imp.getStackSize() > 1) {
					int[] p = imp.convertIndexToPosition(job.index);
					if(imp.isHyperStack())
						roi.setPosition(0, p[1], p[2]);
					else
						roi.setPosition(job.index);
				}
				found.add(roi);
				last = roi;
				if(labelStack != null) {
					if(labelStack.getPixels(job.index) == null)
						labelStack.setPixels(new short[w * h], job.index);
					short[] v = (short[])labelStack.getPixels(job.index);
					for(int k = 0; k < v.length; k++)
						if(m.logits[k] > 0 && v[k] == 0)
							v[k] = (short)Math.min(n, 65535);
				}
				if(rt != null) {
					row(rt, m, n, imp.getStackSize() > 1 ? job.index : 0, imp, job.index, cal);
					if(!classes.isEmpty() || !c.isEmpty())
						rt.addValue("Class", c);
				}
			}
			IJ.showProgress(1);
			if(outline && last != null && !useManager) {
				if(found.size() == 1)
					imp.setRoi(last);
				else {
					Overlay o = new Overlay();
					for(Roi r : found)
						o.add(r);
					imp.setOverlay(o);
				}
			}
			if(add && !found.isEmpty()) {
				RoiManager manager = RoiManager.getRoiManager();
				for(Roi r : found)
					manager.addRoi((Roi)r.clone());
			}
			if(labelStack != null && n > 0)
				showLabels(imp, labelStack, n);
			if(classStack != null)
				showClasses(imp, classStack, classes);
			if(rt != null && rt.size() > 0)
				rt.show("Objects of " + imp.getShortTitle() + " (SAM)");
			IJ.showStatus(s.getName() + ": " + n + (n == 1 ? " object" : " objects") + " in " + (System.nanoTime() - t) / 1000000 + " ms");
		}
	}

	/* ---- all objects ---- */

	/* The settings for all objects, kept in the preferences (also for the batch of AI Model) */
	private static final String KEY_POINTS = "ai.sam.points", KEY_IOU = "ai.sam.iou", KEY_STABILITY = "ai.sam.stability", KEY_OVERLAP = "ai.sam.overlap",
			KEY_SMALLEST = "ai.sam.smallest", KEY_LINK = "ai.sam.link", KEY_LINK_IOU = "ai.sam.link_iou";
	private static boolean allSlices = true;

	/* The objects of the slices: label image, overlay, selections, table; number: of the objects */
	private static final class Objects {

		final ImageStack labels;
		final Overlay overlay = new Overlay();
		final List<Roi> rois = new ArrayList<>();
		ResultsTable table;
		int number;

		Objects(int w, int h) {
			labels = new ImageStack(w, h);
		}
	}

	private static Sam.Everything settings() {
		Sam.Everything s = new Sam.Everything();
		s.pointsPerSide = (int)Prefs.get(KEY_POINTS, 32);
		s.iou = (float)Prefs.get(KEY_IOU, 0);
		s.stability = (float)Prefs.get(KEY_STABILITY, 0.95);
		s.overlap = (float)Prefs.get(KEY_OVERLAP, 0.7);
		s.minArea = (int)Prefs.get(KEY_SMALLEST, 0);
		return s;
	}

	/* All objects of the image (or of all slices) with a grid of points, as the automatic mask generator of SAM */
	private void everything(ImagePlus imp, Path file, String device, boolean all, boolean link, double linkIou) throws IOException, InterruptedException {
		synchronized(Segment_Anything.class) {
			Sam sam = load(file, device.equals(AI_Model.GPU));
			if(sam == null)
				return;
			IJ.resetEscape();
			long start = System.nanoTime();
			Objects o = allObjects(sam, imp, all, link, linkIou, settings(), outline, add, table, null);
			IJ.showProgress(1);
			if(labels && o.number > 0)
				labelImage(imp, o, all).show();
			if(outline && o.overlay.size() > 0)
				imp.setOverlay(o.overlay);
			if(!o.rois.isEmpty()) {
				RoiManager manager = RoiManager.getRoiManager();
				for(Roi r : o.rois)
					manager.addRoi(r);
			}
			if(o.table != null && o.table.size() > 0)
				o.table.show("Objects of " + imp.getShortTitle() + " (SAM)");
			IJ.showStatus(sam.getName() + ": " + o.number + (link ? " 3D" : "") + " objects in " + IJ.d2s((System.nanoTime() - start) / 1e9, 1) + " s");
		}
	}

	/* The slices: of the current channel all z and t, or the current one */
	private static List<Integer> indices(ImagePlus imp, boolean all) {
		List<Integer> indices = new ArrayList<>();
		if(all) {
			for(int t = 1; t <= imp.getNFrames(); t++)
				for(int z = 1; z <= imp.getNSlices(); z++)
					indices.add(imp.getStackIndex(imp.getC(), z, t));
		} else
			indices.add(imp.getCurrentSlice());
		return indices;
	}

	/*
	 * All objects of the slices. link: objects of neighbouring slices (z) are the same 3D object if their masks overlap
	 * (IoU) at least linkIou, one to one, the best pairs first. status: the start of the text of the progress, or null.
	 */
	private static Objects allObjects(Sam sam, ImagePlus imp, boolean all, boolean link, double linkIou, Sam.Everything settings, boolean overlay,
			boolean rois, boolean table, String status) {
		List<Integer> indices = indices(imp, all);
		int w = imp.getWidth(), h = imp.getHeight(), nz = imp.getNSlices();
		long start = System.nanoTime();
		/* Each slice: its regions (largest first) and its labels 1, 2, 3 ... (smaller on larger) */
		List<List<Sam.Region>> regions = new ArrayList<>();
		List<int[]> local = new ArrayList<>();
		for(int i = 0; i < indices.size(); i++) {
			int index = indices.get(i), slice = i;
			Sam.Embedding e = embedding(sam, imp, index);
			List<Sam.Region> r = sam.everything(e, settings, f -> {
				double done = (slice + f) / indices.size(), seconds = (System.nanoTime() - start) / 1e9;
				String left = done > 0.02 ? ", about " + Math.round(seconds / done * (1 - done)) + " s left" : "";
				IJ.showStatus((status != null ? status + " " : "") + sam.getName() + (indices.size() > 1 ? ": slice " + (slice + 1) + "/" + indices.size() : "") + ", "
						+ Math.round(f * 100) + " %" + left + " (Esc: cancel)");
				IJ.showProgress(done);
				return !IJ.escapePressed();
			});
			regions.add(r);
			local.add(Sam.labels(r, w, h));
		}
		/* The numbers of the objects in all slices: different, or the same for linked ones */
		List<int[]> ids = new ArrayList<>();
		int number = 0;
		for(int i = 0; i < indices.size(); i++) {
			int n = regions.get(i).size();
			int[] id = new int[n + 1];
			boolean first = !link || i % nz == 0; // the first slice of a time point
			if(!first) {
				int[] prev = ids.get(i - 1);
				int[] match = link(local.get(i - 1), regions.get(i - 1).size(), local.get(i), n, linkIou);
				for(int k = 1; k <= n; k++)
					id[k] = match[k] > 0 ? prev[match[k]] : 0;
			}
			for(int k = 1; k <= n; k++)
				if(id[k] == 0)
					id[k] = ++number;
			ids.add(id);
		}
		Objects o = new Objects(w, h);
		o.number = number;
		if(table)
			o.table = new ResultsTable();
		Calibration cal = imp.getCalibration();
		for(int i = 0; i < indices.size(); i++) {
			int index = indices.get(i);
			int[] l = local.get(i), id = ids.get(i), p = imp.convertIndexToPosition(index);
			float[] v = new float[w * h];
			for(int k = 0; k < v.length; k++)
				if(l[k] > 0)
					v[k] = id[l[k]];
			o.labels.addSlice(all ? "z" + p[1] + (imp.getNFrames() > 1 ? " t" + p[2] : "") : null, new ij.process.FloatProcessor(w, h, v));
			List<Sam.Region> r = regions.get(i);
			if(overlay && !r.isEmpty()) {
				int[] c = new int[w * h];
				for(int k = 0; k < c.length; k++)
					if(l[k] > 0)
						c[k] = AI_Model.labelColor(id[l[k]]);
				ImageRoi ir = new ImageRoi(0, 0, new ColorProcessor(w, h, c));
				ir.setZeroTransparent(true);
				ir.setOpacity(0.4);
				ir.setName(sam.getName());
				position(ir, imp, index, p);
				o.overlay.add(ir);
			}
			for(int k = 0; k < r.size(); k++) {
				int label = id[k + 1];
				if(rois) {
					Roi roi = outline(r.get(k));
					if(roi != null) {
						roi.setName("object " + label + (all ? " z" + p[1] : ""));
						roi.setStrokeColor(new Color(AI_Model.labelColor(label)));
						position(roi, imp, index, p);
						o.rois.add(roi);
					}
				}
				if(o.table != null && !link)
					row(o.table, r.get(k), label, all ? i + 1 : 0, imp.getStack().getProcessor(index), cal);
			}
		}
		if(o.table != null && link)
			volumeTable(o.table, o, imp, indices, regions, ids);
		return o;
	}

	/* For each object of a slice (1 - n) the one of the slice before (1 - np) with which it is linked; 0: none */
	private static int[] link(int[] prev, int np, int[] cur, int n, double least) {
		/* The overlaps of all pairs */
		Map<Long, int[]> inter = new java.util.HashMap<>();
		int[] areaP = new int[np + 1], areaC = new int[n + 1];
		for(int k = 0; k < cur.length; k++) {
			areaP[prev[k]]++;
			areaC[cur[k]]++;
			if(prev[k] > 0 && cur[k] > 0)
				inter.computeIfAbsent((long)cur[k] << 32 | prev[k], x -> new int[1])[0]++;
		}
		List<double[]> pairs = new ArrayList<>();
		for(Map.Entry<Long, int[]> e : inter.entrySet()) {
			int c = (int)(e.getKey() >> 32), p = (int)(long)e.getKey();
			double iou = (double)e.getValue()[0] / (areaC[c] + areaP[p] - e.getValue()[0]);
			if(iou >= least)
				pairs.add(new double[]{iou, c, p});
		}
		pairs.sort((a, b) -> Double.compare(b[0], a[0]));
		int[] match = new int[n + 1];
		boolean[] used = new boolean[np + 1];
		for(double[] q : pairs) {
			int c = (int)q[1], p = (int)q[2];
			if(match[c] == 0 && !used[p]) {
				match[c] = p;
				used[p] = true;
			}
		}
		return match;
	}

	/* A row for each 3D object: volume, voxels, mean, centre, first and last slice, mean score */
	private static void volumeTable(ResultsTable rt, Objects o, ImagePlus imp, List<Integer> indices, List<List<Sam.Region>> regions, List<int[]> ids) {
		int n = o.number, nz = imp.getNSlices();
		double[] voxels = new double[n + 1], x = new double[n + 1], y = new double[n + 1], z = new double[n + 1], sum = new double[n + 1], score = new double[n + 1];
		int[] first = new int[n + 1], last = new int[n + 1], frame = new int[n + 1], parts = new int[n + 1];
		for(int i = 0; i < indices.size(); i++) {
			ImageProcessor ip = imp.getStack().getProcessor(indices.get(i));
			float[] l = (float[])o.labels.getPixels(i + 1);
			int w = o.labels.getWidth(), slice = i % nz + 1;
			for(int k = 0; k < l.length; k++) {
				int id = (int)l[k];
				if(id == 0)
					continue;
				if(voxels[id]++ == 0)
					first[id] = slice;
				last[id] = slice;
				frame[id] = i / nz + 1;
				x[id] += k % w + 0.5;
				y[id] += k / w + 0.5;
				z[id] += slice - 1;
				sum[id] += ip.getf(k);
			}
			List<Sam.Region> r = regions.get(i);
			for(int k = 0; k < r.size(); k++) {
				score[ids.get(i)[k + 1]] += r.get(k).iou;
				parts[ids.get(i)[k + 1]]++;
			}
		}
		Calibration cal = imp.getCalibration();
		String unit = cal.getUnit().isBlank() ? "pixel" : cal.getUnit();
		for(int id = 1; id <= n; id++) {
			if(voxels[id] == 0)
				continue; // covered by others
			rt.incrementCounter();
			if(imp.getNFrames() > 1)
				rt.addValue("Frame", frame[id]);
			rt.addValue("Object", id);
			rt.addValue("Volume (" + unit + "^3)", voxels[id] * cal.pixelWidth * cal.pixelHeight * cal.pixelDepth);
			rt.addValue("Voxels", voxels[id]);
			rt.addValue("Mean", sum[id] / voxels[id]);
			rt.addValue("X", cal.getX(x[id] / voxels[id]));
			rt.addValue("Y", cal.getY(y[id] / voxels[id]));
			rt.addValue("Z", cal.getZ(z[id] / voxels[id]));
			rt.addValue("First slice", first[id]);
			rt.addValue("Last slice", last[id]);
			rt.addValue("Score", score[id] / Math.max(1, parts[id]));
		}
	}

	/* The label image of the objects (16 bit up to 65535 objects) */
	private static ImagePlus labelImage(ImagePlus imp, Objects o, boolean all) {
		ImageStack ls = o.number <= 65535 ? shortStack(o.labels) : o.labels;
		ImagePlus out = new ImagePlus(imp.getShortTitle() + "-objects", ls);
		if(ls.getSize() > 1)
			out.setDimensions(1, all ? imp.getNSlices() : 1, all ? imp.getNFrames() : 1);
		Calibration c = imp.getCalibration().copy();
		c.disableDensityCalibration();
		out.setCalibration(c);
		out.setLut(AI_Model.labelLut());
		out.setDisplayRange(0, Math.max(255, o.number));
		return out;
	}

	/**
	 * For the batch of AI Model (Run AI Model on a folder): all objects of all slices of an image with the settings of the
	 * last run for all objects; saves name-objects.tif, name-rois.zip and name-objects.csv into the folder. Returns the
	 * number of objects.
	 */
	static int batch(ImagePlus imp, Path model, String device, Path folder, String name, boolean image, boolean rois, boolean table, String status)
			throws IOException, InterruptedException {
		synchronized(Segment_Anything.class) {
			Sam sam = load(model, device.equals(AI_Model.GPU));
			if(sam == null)
				throw new OnnxException("ONNX Runtime is missing: Plugins > AI Models > Setup > ONNX Runtime...");
			boolean link = imp.getNSlices() > 1 && Prefs.get(KEY_LINK, false);
			Objects o = allObjects(sam, imp, true, link, Prefs.get(KEY_LINK_IOU, 0.5), settings(), false, rois, table, status);
			if(image && !new ij.io.FileSaver(labelImage(imp, o, true)).saveAsTiff(folder.resolve(name + "-objects.tif").toString()))
				throw new OnnxException("Can't write " + folder.resolve(name + "-objects.tif"));
			if(rois && !o.rois.isEmpty())
				AI_Model.saveRois(o.rois, folder.resolve(name + "-rois.zip"));
			if(table && o.table.size() > 0)
				o.table.saveAs(folder.resolve(name + "-objects.csv").toString());
			/* Not kept for the next image of the batch */
			embeddings.clear();
			return o.number;
		}
	}

	private static void position(Roi roi, ImagePlus imp, int index, int[] p) {
		if(imp.getStackSize() == 1)
			return;
		if(imp.isHyperStack())
			roi.setPosition(0, p[1], p[2]);
		else
			roi.setPosition(index);
	}

	private static ImageStack shortStack(ImageStack s) {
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

	/* The outline of a region */
	static Roi outline(Sam.Region r) {
		ByteProcessor bp = new ByteProcessor(r.width, r.height, r.mask.clone());
		bp.setThreshold(255, 255, ImageProcessor.NO_LUT_UPDATE);
		Roi roi = new ThresholdToSelection().convert(bp);
		if(roi != null)
			roi.setLocation(roi.getXBase() + r.x, roi.getYBase() + r.y);
		return roi;
	}

	private static void row(ResultsTable rt, Sam.Region r, int label, int slice, ImageProcessor ip, Calibration cal) {
		double x = 0, y = 0, sum = 0;
		for(int j = 0; j < r.height; j++)
			for(int i = 0; i < r.width; i++)
				if(r.mask[j * r.width + i] != 0) {
					x += r.x + i + 0.5;
					y += r.y + j + 0.5;
					sum += ip.getf(r.x + i, r.y + j);
				}
		rt.incrementCounter();
		rt.addValue("Object", label);
		if(slice > 0)
			rt.addValue("Slice", slice);
		rt.addValue("Area (" + (cal.getUnit().isBlank() ? "pixel" : cal.getUnit()) + "^2)", r.area * cal.pixelWidth * cal.pixelHeight);
		rt.addValue("Mean", sum / r.area);
		rt.addValue("X", cal.getX(x / r.area));
		rt.addValue("Y", cal.getY(y / r.area));
		rt.addValue("Score", r.iou);
		rt.addValue("Stability", r.stability);
	}

	/* ---- objects followed through a stack (SAM 2 with memory) ---- */

	static final String KEY_VIDEO = "ai.sam.video";
	private static final String[] AXES = {"z (slices)", "t (frames)"};
		private static int axis;
	private static SamVideo video;
	private static String videoKey;
	/* The encoded slices of the forward pass kept for the backward pass */
	private static final int KEPT = 16;

	private static SamVideo loadVideo(Path file, boolean gpu) throws IOException, InterruptedException {
		Ort ort = AI_Model.needRuntime();
		if(ort == null)
			return null;
		if(gpu && !OnnxModel.Device.GPU.isAvailable(ort))
			throw new OnnxException("ONNX Runtime has no support for the GPU on this system: use the CPU");
		if(!SamVideo.isVideo(file))
			throw new OnnxException("Not a SAM 2 model with memory: " + file
					+ "\nIts folder needs vision_encoder.onnx, mask_decoder.onnx, memory_encoder.onnx, memory_attention.onnx\nand bank_constants.json (e.g. jax-image-tools/microsam2-hvit-t-cells-onnx).");
		Path f = Files.isDirectory(file) ? file : file.toAbsolutePath().getParent();
		String key = f.toAbsolutePath() + "|" + gpu;
		if(video == null || !key.equals(videoKey)) {
			if(video != null)
				video.close();
			video = null;
			IJ.showStatus("Loading " + f.getFileName() + "...");
			video = new SamVideo(ort, file, gpu ? OnnxModel.Device.GPU : OnnxModel.Device.CPU);
			videoKey = key;
		}
		return video;
	}

	/* Objects of prompts on slices followed forward and backward through the slices (z) or frames (t) */
	private void propagate(ImagePlus imp, Path file, String device, boolean alongT) throws IOException, InterruptedException {
		int nz = imp.getNSlices(), nt = imp.getNFrames();
		RoiManager rm = RoiManager.getInstance();
		List<Job> jobs = new ArrayList<>();
		if(useManager) {
			if(rm == null || rm.getCount() == 0)
				throw new OnnxException("The ROI Manager has no selections");
			for(Roi r : rm.getRoisAsArray())
				jobs(jobs, r, index(imp, r));
		} else {
			Roi r = imp.getRoi();
			if(r == null)
				throw new OnnxException("Select points (multi-point tool) or a rectangle on the object");
			jobs(jobs, r, imp.getCurrentSlice());
		}
		if(jobs.isEmpty())
			throw new OnnxException("No points or areas in the selection");
		/* The slices (stack indices) of the series: of the channel and the other position of the first prompt */
		int[] p0 = imp.convertIndexToPosition(jobs.get(0).index);
		int n = alongT ? nt : nz;
		int[] indices = new int[n];
		for(int k = 0; k < n; k++)
			indices[k] = alongT ? imp.getStackIndex(p0[0], p0[1], k + 1) : imp.getStackIndex(p0[0], k + 1, p0[2]);
		int[] start = new int[jobs.size()];
		for(int j = 0; j < jobs.size(); j++) {
			int[] p = imp.convertIndexToPosition(jobs.get(j).index);
			if(p[0] != p0[0] || (alongT ? p[1] != p0[1] : p[2] != p0[2]))
				throw new OnnxException("The prompts must be in the same channel and " + (alongT ? "slice" : "frame") + " (" + describe(jobs.get(j).from) + ")");
			start[j] = (alongT ? p[2] : p[1]) - 1;
		}
		Prefs.set(KEY_VIDEO, file.toString());
		synchronized(Segment_Anything.class) {
			SamVideo v = loadVideo(file, device.equals(AI_Model.GPU));
			if(v == null)
				return;
			IJ.resetEscape();
			long t0 = System.nanoTime();
			int w = imp.getWidth(), h = imp.getHeight(), objects = jobs.size();
			float[][] scale = intensities(v, imp, indices);
			short[][] labels = new short[n][];
			float[][] best = new float[n][];
			double[] objectScore = new double[objects];
			int[] present = new int[objects];
			SamVideo.Tracker[] trackers = new SamVideo.Tracker[objects];
			for(int j = 0; j < objects; j++)
				trackers[j] = v.tracker(n);
			int minStart = Arrays.stream(start).min().getAsInt(), maxStart = Arrays.stream(start).max().getAsInt();
			/* The steps for the progress: encodings and decodings */
			int steps = 0, done = 0;
			for(int k = minStart; k < n; k++)
				steps += 1 + count(start, k, true);
			for(int k = maxStart - 1; k >= 0; k--)
				steps += (k < minStart || k - minStart >= KEPT ? 1 : 0) + count(start, k, false);
			Map<Integer, SamVideo.Frame> kept = new java.util.HashMap<>();
			for(int k = minStart; k < n; k++) {
				SamVideo.Frame f = frame(v, imp, indices[k], scale);
				progress(v, "forward", k, n, ++done, steps, t0);
				if(k < maxStart && k - minStart < KEPT)
					kept.put(k, f);
				for(int j = 0; j < objects; j++)
					if(start[j] <= k) {
						SamVideo.Result r = start[j] == k ? trackers[j].add(f, k, jobs.get(j).prompt) : trackers[j].track(f, k, false);
						if(start[j] == k && inside)
							clip(r.logits, jobs.get(j).from, w, h);
						paint(labels, best, k, j, r, objectScore, present, w, h);
						progress(v, "forward", k, n, ++done, steps, t0);
					}
			}
			/* micro-sam: before going backward the tracked slices within 7 after the prompt are forgotten */
			for(int j = 0; j < objects; j++)
				trackers[j].forget(start[j] + 1, start[j] + 7);
			for(int k = maxStart - 1; k >= 0; k--) {
				SamVideo.Frame f = kept.remove(k);
				if(f == null) {
					f = frame(v, imp, indices[k], scale);
					progress(v, "backward", k, n, ++done, steps, t0);
				}
				for(int j = 0; j < objects; j++)
					if(start[j] > k) {
						paint(labels, best, k, j, trackers[j].track(f, k, true), objectScore, present, w, h);
						progress(v, "backward", k, n, ++done, steps, t0);
					}
			}
			IJ.showProgress(1);
			String[] names = new String[objects];
			for(int j = 0; j < objects; j++)
				names[j] = className(jobs.get(j).from);
			showPropagated(imp, v, labels, indices, start, objectScore, present, alongT, objects, names);
			IJ.showStatus(v.getName() + ": " + objects + (objects == 1 ? " object" : " objects") + " through " + n + (alongT ? " frames" : " slices") + " in "
					+ IJ.d2s((System.nanoTime() - t0) / 1e9, 1) + " s");
		}
	}

	private static int count(int[] start, int k, boolean forward) {
		int c = 0;
		for(int s : start)
			if(forward ? s <= k : s > k)
				c++;
		return c;
	}

	private static void progress(SamVideo v, String pass, int k, int n, int done, int steps, long t0) {
		if(IJ.escapePressed())
			throw new OnnxException("Cancelled");
		double f = (double)done / steps, s = (System.nanoTime() - t0) / 1e9;
		IJ.showProgress(f);
		IJ.showStatus(v.getName() + ": " + pass + ", slice " + (k + 1) + "/" + n + (f > 0.05 ? ", about " + Math.round(s / f * (1 - f)) + " s left" : "") + " (Esc: cancel)");
	}

	/*
	 * The scaling of the values for each channel (grey: one) to 0 - 1: micro-sam the 2nd - 98th percentile of the whole
	 * series, the others the display range (as Segment Anything); RGB: 0 - 255
	 */
	private static float[][] intensities(SamVideo v, ImagePlus imp, int[] indices) {
		int channels = imp.getBitDepth() == 24 ? 3 : 1;
		float[][] s = new float[channels][];
		if(!v.isMicroSam()) {
			double[] r = range(imp, indices[0]);
			for(int c = 0; c < channels; c++)
				s[c] = channels == 3 ? new float[]{0, 255} : new float[]{(float)r[0], (float)r[1]};
			return s;
		}
		long total = (long)indices.length * imp.getWidth() * imp.getHeight();
		int step = (int)Math.max(1, (total + (1 << 24) - 1) >> 24); // at most 16 M values
		for(int c = 0; c < channels; c++) {
			float[] all = new float[(int)((total + step - 1) / step)];
			long i = 0;
			int m = 0;
			for(int index : indices) {
				ImageProcessor ip = imp.getStack().getProcessor(index);
				int[] rgb = channels == 3 ? (int[])ip.getPixels() : null;
				for(int k = 0; k < ip.getPixelCount(); k++, i++)
					if(i % step == 0 && m < all.length)
						all[m++] = rgb != null ? rgb[k] >> (16 - 8 * c) & 255 : ip.getf(k);
			}
			s[c] = SamVideo.percentiles(m == all.length ? all : Arrays.copyOf(all, m));
		}
		return s;
	}

	private static SamVideo.Frame frame(SamVideo v, ImagePlus imp, int index, float[][] scale) {
		ImageProcessor ip = imp.getStack().getProcessor(index);
		int n = ip.getPixelCount();
		float[][] rgb = new float[3][];
		int[] px = scale.length == 3 ? (int[])ip.getPixels() : null;
		for(int c = 0; c < scale.length; c++) {
			float[] g = new float[n];
			float min = scale[c][0], d = Math.max(1e-30f, scale[c][1] - scale[c][0]);
			for(int k = 0; k < n; k++) {
				float value = px != null ? px[k] >> (16 - 8 * c) & 255 : ip.getf(k);
				g[k] = Math.max(0, Math.min(1, (value - min) / d));
			}
			rgb[c] = g;
		}
		if(scale.length == 1)
			rgb[1] = rgb[2] = rgb[0];
		return v.encode(rgb, imp.getWidth(), imp.getHeight(), !v.isMicroSam());
	}

	/* The object j in slice k where its logit is > 0 and higher than that of the other objects */
	private static void paint(short[][] labels, float[][] best, int k, int j, SamVideo.Result r, double[] score, int[] present, int w, int h) {
		if(r.objectScore < 0 || r.area() == 0)
			return;
		if(labels[k] == null) {
			labels[k] = new short[w * h];
			best[k] = new float[w * h];
		}
		short[] l = labels[k];
		float[] b = best[k];
		for(int i = 0; i < l.length; i++) {
			float x = r.logits[i];
			if(x > 0 && (l[i] == 0 || x > b[i])) {
				l[i] = (short)(j + 1);
				b[i] = x;
			}
		}
		score[j] += r.objectScore;
		present[j]++;
	}

	private static void showPropagated(ImagePlus imp, SamVideo v, short[][] labels, int[] indices, int[] start, double[] score, int[] present, boolean alongT, int objects,
			String[] names) {
		/* The classes: 1, 2, ... in the order of the objects */
		Map<String, Integer> classes = new LinkedHashMap<>();
		int[] classOf = new int[objects + 1];
		for(int o = 1; o <= objects; o++)
			if(!names[o - 1].isEmpty())
				classOf[o] = classes.computeIfAbsent(names[o - 1], k -> classes.size() + 1);
		int w = imp.getWidth(), h = imp.getHeight(), n = labels.length;
		Calibration cal = imp.getCalibration();
		ImageStack ls = new ImageStack(w, h);
		for(int k = 0; k < n; k++)
			ls.addSlice((alongT ? "t" : "z") + (k + 1), new ShortProcessor(w, h, labels[k] != null ? labels[k] : new short[w * h], null));
		/* Per object: voxels, sum of the values, centre, first and last slice; the outlines */
		double[] voxels = new double[objects + 1], sum = new double[objects + 1], x = new double[objects + 1], y = new double[objects + 1], z = new double[objects + 1];
		int[] first = new int[objects + 1], last = new int[objects + 1];
		List<Roi> rois = new ArrayList<>();
		for(int k = 0; k < n; k++) {
			if(labels[k] == null)
				continue;
			ImageProcessor ip = imp.getStack().getProcessor(indices[k]);
			short[] l = labels[k];
			boolean[] here = new boolean[objects + 1];
			for(int i = 0; i < l.length; i++) {
				int o = l[i];
				if(o == 0)
					continue;
				if(!here[o] && voxels[o] == 0)
					first[o] = k + 1;
				here[o] = true;
				last[o] = k + 1;
				voxels[o]++;
				sum[o] += ip.getf(i);
				x[o] += i % w + 0.5;
				y[o] += i / w + 0.5;
				z[o] += k;
			}
			if(add)
				for(int o = 1; o <= objects; o++)
					if(here[o]) {
						ByteProcessor bp = new ByteProcessor(w, h);
						byte[] b = (byte[])bp.getPixels();
						for(int i = 0; i < l.length; i++)
							if(l[i] == o)
								b[i] = (byte)255;
						bp.setThreshold(255, 255, ImageProcessor.NO_LUT_UPDATE);
						Roi roi = new ThresholdToSelection().convert(bp);
						if(roi != null) {
							roi.setName((names[o - 1].isEmpty() ? "object " : names[o - 1] + " ") + o + (alongT ? " t" : " z") + (k + 1));
							roi.setStrokeColor(new Color(AI_Model.labelColor(classOf[o] > 0 ? classOf[o] : o)));
							position(roi, imp, indices[k], imp.convertIndexToPosition(indices[k]));
							rois.add(roi);
						}
					}
		}
		if(Segment_Anything.labels) {
			ImagePlus out = new ImagePlus(imp.getShortTitle() + "-objects", ls);
			if(n > 1)
				out.setDimensions(1, alongT ? 1 : n, alongT ? n : 1);
			Calibration c = cal.copy();
			c.disableDensityCalibration();
			out.setCalibration(c);
			out.setLut(AI_Model.labelLut());
			out.setDisplayRange(0, Math.max(255, objects));
			out.show();
			if(!classes.isEmpty()) {
				ImageStack cs = new ImageStack(w, h);
				for(int k = 0; k < n; k++) {
					byte[] b = new byte[w * h];
					if(labels[k] != null)
						for(int i = 0; i < b.length; i++)
							b[i] = (byte)Math.min(255, classOf[labels[k][i]]);
					cs.addSlice(ls.getSliceLabel(k + 1), new ByteProcessor(w, h, b, null));
				}
				ImagePlus co = new ImagePlus(imp.getShortTitle() + "-classes", cs);
				if(n > 1)
					co.setDimensions(1, alongT ? 1 : n, alongT ? n : 1);
				co.setCalibration(c);
				co.setLut(AI_Model.labelLut());
				co.setDisplayRange(0, 255);
				co.setProperty("Info", "Classes: " + classesText(classes));
				co.show();
				IJ.log(co.getTitle() + ": " + classesText(classes));
			}
		}
		if(!rois.isEmpty()) {
			RoiManager manager = RoiManager.getRoiManager();
			for(Roi r : rois)
				manager.addRoi(r);
		}
		if(table) {
			ResultsTable rt = new ResultsTable();
			String unit = cal.getUnit().isBlank() ? "pixel" : cal.getUnit();
			for(int o = 1; o <= objects; o++) {
				rt.incrementCounter();
				rt.addValue("Object", o);
				if(!classes.isEmpty())
					rt.addValue("Class", names[o - 1]);
				rt.addValue(alongT ? "Start frame" : "Start slice", start[o - 1] + 1);
				rt.addValue(alongT ? "First frame" : "First slice", first[o]);
				rt.addValue(alongT ? "Last frame" : "Last slice", last[o]);
				if(alongT)
					rt.addValue("Area (" + unit + "^2, all frames)", voxels[o] * cal.pixelWidth * cal.pixelHeight);
				else {
					rt.addValue("Volume (" + unit + "^3)", voxels[o] * cal.pixelWidth * cal.pixelHeight * cal.pixelDepth);
					rt.addValue("Voxels", voxels[o]);
				}
				rt.addValue("Mean", voxels[o] > 0 ? sum[o] / voxels[o] : Double.NaN);
				rt.addValue("X", voxels[o] > 0 ? cal.getX(x[o] / voxels[o]) : Double.NaN);
				rt.addValue("Y", voxels[o] > 0 ? cal.getY(y[o] / voxels[o]) : Double.NaN);
				if(!alongT)
					rt.addValue("Z", voxels[o] > 0 ? cal.getZ(z[o] / voxels[o]) : Double.NaN);
				rt.addValue("Object score", present[o - 1] > 0 ? score[o - 1] / present[o - 1] : Double.NaN);
			}
			rt.show("Objects of " + imp.getShortTitle() + " (" + v.getName() + ")");
		}
	}

	/** For the tool: the mask of a prompt in a slice; null if ONNX Runtime is missing */
	static Sam.Mask segment(ImagePlus imp, Path file, String device, int index, Sam.Prompt prompt) throws IOException, InterruptedException {
		synchronized(Segment_Anything.class) {
			Sam s = load(file, device.equals(AI_Model.GPU));
			return s == null ? null : s.segment(embedding(s, imp, index), prompt);
		}
	}

	/* The class of an object from its selection: its name (not one the ROI Manager made: 0016-0098-0026) or its group */
	static String className(Roi r) {
		if(r == null || classFrom == 0)
			return "";
		if(classFrom == 2) {
			int g = r.getGroup();
			if(g <= 0)
				return "";
			String name = Roi.getGroupName(g);
			return name == null || name.isBlank() ? "group " + g : name.strip();
		}
		String name = r.getName();
		return name == null || name.isBlank() || name.strip().matches("\\d+(-\\d+)+") ? "" : name.strip();
	}

	/* Only the inside of an area selection: the logits outside it become negative */
	static void clip(float[] logits, Roi r, int w, int h) {
		if(r == null || !r.isArea())
			return;
		ByteProcessor mask = new ByteProcessor(w, h);
		mask.setColor(255);
		mask.fill(r);
		byte[] m = (byte[])mask.getPixels();
		for(int i = 0; i < logits.length; i++)
			if(m[i] == 0 && logits[i] > 0)
				logits[i] = -1;
	}

	/* The image of the classes (1, 2, ... in the order of their first object) */
	private static void showClasses(ImagePlus imp, ImageStack s, Map<String, Integer> classes) {
		for(int i = 1; i <= s.getSize(); i++)
			if(s.getPixels(i) == null)
				s.setPixels(new byte[s.getWidth() * s.getHeight()], i);
		ImagePlus out = new ImagePlus(imp.getShortTitle() + "-classes", s);
		if(s.getSize() > 1)
			out.setDimensions(imp.getNChannels(), imp.getNSlices(), imp.getNFrames());
		Calibration c = imp.getCalibration().copy();
		c.disableDensityCalibration();
		out.setCalibration(c);
		out.setLut(AI_Model.labelLut());
		out.setDisplayRange(0, 255);
		out.setProperty("Info", "Classes: " + classesText(classes));
		out.show();
		IJ.log(imp.getShortTitle() + "-classes: " + classesText(classes));
	}

	private static String classesText(Map<String, Integer> classes) {
		StringBuilder b = new StringBuilder();
		for(Map.Entry<String, Integer> e : classes.entrySet())
			b.append(b.length() > 0 ? ", " : "").append(e.getValue()).append(" = ").append(e.getKey());
		return b.toString();
	}

	/* The prompts of a selection: points (counter 0 the object, 1 not the object), or the box of an area */
	private static void jobs(List<Job> jobs, Roi r, int index) {
		jobs(jobs, r, index, points == 1);
	}

	private static void jobs(List<Job> jobs, Roi r, int index, boolean each) {
		if(r instanceof PointRoi pr) {
			/* The centre of the pixel of a point */
			FloatPolygon fp = pr.getFloatPolygon();
			if(each) {
				for(int i = 0; i < fp.npoints; i++)
					if(pr.getCounter(i) == 0)
						jobs.add(new Job(new Sam.Prompt().point(fp.xpoints[i] + 0.5, fp.ypoints[i] + 0.5, true), index, r));
			} else {
				Sam.Prompt prompt = new Sam.Prompt();
				boolean object = false;
				for(int i = 0; i < fp.npoints; i++) {
					boolean in = pr.getCounter(i) == 0;
					object |= in;
					prompt.point(fp.xpoints[i] + 0.5, fp.ypoints[i] + 0.5, in);
				}
				if(!object)
					throw new OnnxException("At least one point must be on the object (counter 0)");
				jobs.add(new Job(prompt, index, r));
			}
		} else if(r.isArea()) {
			Rectangle b = r.getBounds();
			jobs.add(new Job(new Sam.Prompt().box(b.x, b.y, b.x + b.width, b.y + b.height), index, r));
		}
	}

	/* The stack index of a selection of the ROI Manager; the current slice if it has no position */
	private static int index(ImagePlus imp, Roi r) {
		if(imp.getStackSize() == 1)
			return 1;
		if(r.hasHyperStackPosition())
			return imp.getStackIndex(r.getCPosition() > 0 ? r.getCPosition() : imp.getC(), r.getZPosition() > 0 ? r.getZPosition() : imp.getZ(),
					r.getTPosition() > 0 ? r.getTPosition() : imp.getT());
		return r.getPosition() > 0 && r.getPosition() <= imp.getStackSize() ? r.getPosition() : imp.getCurrentSlice();
	}

	private static String describe(Roi r) {
		Rectangle b = r.getBounds();
		return r instanceof PointRoi ? "the points at " + b.x + ", " + b.y : "the box " + b.x + ", " + b.y + ", " + b.width + " x " + b.height;
	}

	private static Sam load(Path file, boolean gpu) throws IOException, InterruptedException {
		Ort ort = AI_Model.needRuntime();
		if(ort == null)
			return null;
		if(gpu && !OnnxModel.Device.GPU.isAvailable(ort))
			throw new OnnxException("ONNX Runtime has no support for the GPU on this system: use the CPU");
		Path[] pair = Sam.findPair(file);
		String key = pair[0].toAbsolutePath() + "|" + Files.getLastModifiedTime(pair[0]) + "|" + pair[1].toAbsolutePath() + "|" + Files.getLastModifiedTime(pair[1]) + "|" + gpu;
		if(sam == null || !key.equals(samKey)) {
			if(sam != null)
				sam.close();
			sam = null;
			embeddings.clear();
			IJ.showStatus("Loading " + pair[0].getFileName() + "...");
			sam = new Sam(ort, file, gpu ? OnnxModel.Device.GPU : OnnxModel.Device.CPU);
			samKey = key;
		}
		return sam;
	}

	/* The encoded slice; from the cache if the pixels and the display range are the same */
	/* Whether a slice was encoded already (for the text of the preview) */
	private static boolean cached(ImagePlus imp, int index) {
		String start = imp.getID() + "|" + index + "|";
		synchronized(Segment_Anything.class) {
			for(String k : embeddings.keySet())
				if(k.startsWith(start))
					return true;
		}
		return false;
	}

	private static Sam.Embedding embedding(Sam s, ImagePlus imp, int index) {
		ImageProcessor ip = imp.getStack().getProcessor(index);
		double[] range = range(imp, index);
		String key = imp.getID() + "|" + index + "|" + imp.getWidth() + "x" + imp.getHeight() + "|" + hash(ip.getPixels()) + "|" + range[0] + "|" + range[1];
		Sam.Embedding e = embeddings.get(key);
		if(e == null) {
			IJ.showStatus(s.getName() + ": encoding" + (imp.getStackSize() > 1 ? " slice " + index : "") + "...");
			e = s.encode(rgb(ip, range), imp.getWidth(), imp.getHeight());
			embeddings.put(key, e);
		}
		return e;
	}

	private static int hash(Object pixels) {
		return switch(pixels) {
			case byte[] b -> Arrays.hashCode(b);
			case short[] s -> Arrays.hashCode(s);
			case float[] f -> Arrays.hashCode(f);
			case int[] i -> Arrays.hashCode(i);
			default -> System.identityHashCode(pixels);
		};
	}

	/* The display range of a slice (of its channel) */
	private static double[] range(ImagePlus imp, int index) {
		if(imp.getBitDepth() == 24)
			return new double[]{0, 255};
		if(imp instanceof CompositeImage ci && imp.getNChannels() > 1) {
			LUT lut = ci.getChannelLut(imp.convertIndexToPosition(index)[0]);
			return new double[]{lut.min, lut.max};
		}
		return new double[]{imp.getDisplayRangeMin(), imp.getDisplayRangeMax()};
	}

	/* Red, green, blue with values 0 - 255: RGB as it is, grey values scaled with the display range */
	static float[][] rgb(ImageProcessor ip, double[] range) {
		int n = ip.getPixelCount();
		float[][] rgb = new float[3][];
		if(ip instanceof ColorProcessor cp) {
			int[] px = (int[])cp.getPixels();
			for(int c = 0; c < 3; c++)
				rgb[c] = new float[n];
			for(int i = 0; i < n; i++) {
				rgb[0][i] = px[i] >> 16 & 255;
				rgb[1][i] = px[i] >> 8 & 255;
				rgb[2][i] = px[i] & 255;
			}
		} else {
			float[] g = new float[n];
			double min = range[0], scale = 255 / Math.max(1e-30, range[1] - range[0]);
			for(int i = 0; i < n; i++)
				g[i] = (float)Math.max(0, Math.min(255, (ip.getf(i) - min) * scale));
			rgb[0] = rgb[1] = rgb[2] = g;
		}
		return rgb;
	}

	/* The outline of a mask */
	static Roi outline(Sam.Mask m) {
		ByteProcessor bp = new ByteProcessor(m.width, m.height, m.toBytes());
		bp.setThreshold(255, 255, ImageProcessor.NO_LUT_UPDATE);
		return new ThresholdToSelection().convert(bp);
	}

	private static void row(ResultsTable rt, Sam.Mask m, int n, int slice, ImagePlus imp, int index, Calibration cal) {
		ImageProcessor ip = imp.getStack().getProcessor(index);
		double area = 0, x = 0, y = 0, sum = 0;
		for(int i = 0; i < m.logits.length; i++)
			if(m.logits[i] > 0) {
				area++;
				x += i % m.width + 0.5;
				y += i / m.width + 0.5;
				sum += ip.getf(i);
			}
		rt.incrementCounter();
		rt.addValue("Object", n);
		if(slice > 0)
			rt.addValue("Slice", slice);
		rt.addValue("Area (" + (cal.getUnit().isBlank() ? "pixel" : cal.getUnit()) + "^2)", area * cal.pixelWidth * cal.pixelHeight);
		rt.addValue("Mean", sum / area);
		rt.addValue("X", cal.getX(x / area));
		rt.addValue("Y", cal.getY(y / area));
		rt.addValue("Score", m.iou);
	}

	private static void showLabels(ImagePlus imp, ImageStack s, int n) {
		for(int i = 1; i <= s.getSize(); i++)
			if(s.getPixels(i) == null)
				s.setPixels(new short[s.getWidth() * s.getHeight()], i);
		ImagePlus out = new ImagePlus(imp.getShortTitle() + "-objects", s);
		if(s.getSize() > 1)
			out.setDimensions(imp.getNChannels(), imp.getNSlices(), imp.getNFrames());
		Calibration cal = imp.getCalibration().copy();
		cal.disableDensityCalibration();
		out.setCalibration(cal);
		out.setLut(AI_Model.labelLut());
		out.setDisplayRange(0, Math.max(255, n));
		out.show();
	}
}
