package ijai;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.eclipse.swt.SWT;
import org.eclipse.swt.graphics.Color;
import org.eclipse.swt.graphics.Font;
import org.eclipse.swt.graphics.FontData;
import org.eclipse.swt.graphics.Point;
import org.eclipse.swt.graphics.RGB;
import org.eclipse.swt.graphics.Rectangle;
import org.eclipse.swt.layout.GridData;
import org.eclipse.swt.layout.GridLayout;
import org.eclipse.swt.widgets.Button;
import org.eclipse.swt.widgets.Combo;
import org.eclipse.swt.widgets.Composite;
import org.eclipse.swt.widgets.Control;
import org.eclipse.swt.widgets.DirectoryDialog;
import org.eclipse.swt.widgets.Display;
import org.eclipse.swt.widgets.FileDialog;
import org.eclipse.swt.widgets.Label;
import org.eclipse.swt.widgets.Shell;
import org.eclipse.swt.widgets.Text;

import ij.ImagePlus;
import ij.WindowManager;
import ij.gui.Plot;
import ijai.core.Model;
import ijai.core.ModelSpec;
import ijai.sam.Sam;
import ijai.sam.SamVideo;

/*
 * The dialog of Run AI Model... (not in macros, they use the GenericDialog with the same keys): the model with what
 * its description says, where to run it (this image, all slices, a folder), the results and the options of the model.
 * It doesn't block the other windows: Models... can add or download a model meanwhile, another image can be chosen.
 */
final class RunDialog {

	/* The settings; also the start values of the dialog */
	record Result(ImagePlus imp, Path model, int on, String input, String files, boolean subfolders, String output, boolean image, boolean overlay, boolean manager, boolean table,
			boolean scores, String device, double threshold, int detection, int borders, boolean more) {
	}

	/* Widget data key for tests: the role of a control */
	static final String ROLE = "ijai.run.role";
	private static final String[] ON = {"This image", "All slices of the stack", "A folder of images"};

	private final Shell shell;
	private final Icons icons;
	private final Font bold;
	private final Color muted, warning;
	private final Map<String, Path> models = new LinkedHashMap<>();
	private ImagePlus imp;
	private Combo model, device, detection, borders;
	private Label modelIcon, modelInfo, imageInfo, count, status, moreToggle;
	private final Button[] on = new Button[3];
	private Text input, files, output, threshold;
	private Button subfolders, image, overlay, manager, table, scores, run, browseIn, browseOut;
	private Composite folderPart, morePart;
	private boolean more;
	private Result result;

	/* Opens the dialog; null if cancelled. On any thread. */
	static Result open(Result start) {
		Result[] r = new Result[1];
		Runnable open = () -> r[0] = new RunDialog(start).loop();
		if(Display.getCurrent() != null)
			open.run();
		else
			Display.getDefault().syncExec(open);
		return r[0];
	}

	private RunDialog(Result s) {
		Display display = Display.getDefault();
		Shell parent = ij.IJ.getInstance() != null ? ij.IJ.getInstance().getShell() : null;
		shell = parent != null ? new Shell(parent, SWT.DIALOG_TRIM | SWT.RESIZE) : new Shell(display, SWT.DIALOG_TRIM | SWT.RESIZE);
		shell.setText("Run AI Model");
		icons = new Icons(display);
		RGB bg = display.getSystemColor(SWT.COLOR_WIDGET_BACKGROUND).getRGB(), fg = display.getSystemColor(SWT.COLOR_WIDGET_FOREGROUND).getRGB();
		boolean dark = (bg.red * 299 + bg.green * 587 + bg.blue * 114) / 1000 < 128;
		muted = new Color(new RGB((int)(bg.red + (fg.red - bg.red) * 0.6), (int)(bg.green + (fg.green - bg.green) * 0.6), (int)(bg.blue + (fg.blue - bg.blue) * 0.6)));
		warning = new Color(dark ? new RGB(0xF0, 0xA8, 0x4B) : new RGB(0xB8, 0x62, 0x00));
		FontData[] fd = shell.getFont().getFontData();
		for(FontData f : fd)
			f.setStyle(SWT.BOLD);
		bold = new Font(display, fd);
		shell.addDisposeListener(e -> {
			icons.dispose();
			bold.dispose();
		});
		/* Not on macOS: there the icon of a window is the icon of the application in the Dock */
		if(icons.get("model-onnx") != null && !ij.IJ.isMacOSX())
			shell.setImage(icons.get("model-onnx"));
		imp = s.imp;
		more = s.more;
		build(s);
	}

	/* ---- the widgets ---- */

	private void build(Result s) {
		GridLayout layout = new GridLayout(2, false);
		layout.marginWidth = layout.marginHeight = 12;
		layout.horizontalSpacing = 12;
		layout.verticalSpacing = 10;
		shell.setLayout(layout);
		// model
		heading("Model");
		Composite m = row(shell, 4);
		modelIcon = new Label(m, SWT.NONE);
		modelIcon.setLayoutData(new GridData(16, 16));
		model = new Combo(m, SWT.READ_ONLY);
		model.setData(ROLE, "model");
		GridData md = new GridData(SWT.FILL, SWT.CENTER, true, false);
		md.widthHint = 300;
		model.setLayoutData(md);
		button(m, "Browse...", null, "A model file: .onnx, .pt, or its description (.json, .yaml)", this::browseModel);
		button(m, "Models...", "sources", "Download models, add your own (Plugins > AI Models > Models...)", () -> new ModelWindow());
		new Label(shell, SWT.NONE);
		modelInfo = note(shell);
		// where
		heading("Run on");
		Composite w = row(shell, 3);
		for(int i = 0; i < 3; i++) {
			on[i] = new Button(w, SWT.RADIO);
			on[i].setText(ON[i]);
			on[i].setData(ROLE, "on" + i);
			on[i].addListener(SWT.Selection, e -> update(true));
		}
		on[Math.max(0, Math.min(2, s.on))].setSelection(true);
		new Label(shell, SWT.NONE);
		imageInfo = note(shell);
		// folder
		Label fh = heading("Folder");
		folderPart = new Composite(shell, SWT.NONE);
		folderPart.setData("heading", fh);
		GridLayout fl = new GridLayout(3, false);
		fl.marginWidth = fl.marginHeight = 0;
		folderPart.setLayout(fl);
		folderPart.setLayoutData(new GridData(SWT.FILL, SWT.CENTER, true, false));
		new Label(folderPart, SWT.NONE).setText("Input:");
		input = text(folderPart, s.input, "input");
		browseIn = button(folderPart, "Browse...", "folder", "The folder of the images", () -> browseFolder(input, "The folder of the images"));
		new Label(folderPart, SWT.NONE).setText("Files:");
		Composite fr = row(folderPart, 2);
		((GridData)fr.getLayoutData()).horizontalSpan = 2;
		files = new Text(fr, SWT.BORDER);
		files.setText(s.files);
		files.setData(ROLE, "files");
		files.setToolTipText("e.g. *.tif or *.{png,jpg}");
		GridData pd = new GridData(SWT.LEFT, SWT.CENTER, false, false);
		pd.widthHint = 120;
		files.setLayoutData(pd);
		files.addListener(SWT.Modify, e -> update(false));
		subfolders = check(fr, "Include subfolders", s.subfolders, "subfolders");
		new Label(folderPart, SWT.NONE).setText("Output:");
		output = text(folderPart, s.output, "output");
		browseOut = button(folderPart, "Browse...", "folder", "The folder for the results and summary.csv", () -> browseFolder(output, "The folder for the results"));
		new Label(folderPart, SWT.NONE);
		count = note(folderPart);
		((GridData)count.getLayoutData()).horizontalSpan = 2;
		// results
		heading("Results");
		Composite r = row(shell, 2);
		((GridLayout)r.getLayout()).horizontalSpacing = 24;
		image = check(r, "Image of the classes or objects", s.image, "image");
		overlay = check(r, "Overlay", s.overlay, "overlay");
		manager = check(r, "Add objects to the ROI Manager", s.manager, "manager");
		table = check(r, "Table", s.table, "table");
		scores = check(r, "Scores (map)", s.scores, "scores");
		manager.setToolTipText("For a folder: the ROIs of each image as .zip");
		// options
		new Label(shell, SWT.NONE);
		moreToggle = new Label(shell, SWT.NONE);
		moreToggle.setData(ROLE, "more");
		moreToggle.setCursor(shell.getDisplay().getSystemCursor(SWT.CURSOR_HAND));
		moreToggle.addListener(SWT.MouseUp, e -> {
			more = !more;
			showParts();
		});
		new Label(shell, SWT.NONE);
		morePart = new Composite(shell, SWT.NONE);
		GridLayout ml = new GridLayout(4, false);
		ml.marginWidth = ml.marginHeight = 0;
		ml.horizontalSpacing = 8;
		morePart.setLayout(ml);
		morePart.setLayoutData(new GridData(SWT.FILL, SWT.CENTER, true, false));
		new Label(morePart, SWT.NONE).setText("Device:");
		List<String> devices = AI_Model.devices();
		device = combo(morePart, devices.toArray(new String[0]), Math.max(0, devices.indexOf(s.device)), "device");
		new Label(morePart, SWT.NONE).setText("Threshold:");
		threshold = new Text(morePart, SWT.BORDER);
		threshold.setText(s.threshold == 0 ? "0" : String.valueOf(s.threshold));
		threshold.setData(ROLE, "threshold");
		threshold.setToolTipText("0: the threshold of the model's description");
		GridData td = new GridData(SWT.LEFT, SWT.CENTER, false, false);
		td.widthHint = 60;
		threshold.setLayoutData(td);
		threshold.addListener(SWT.Modify, e -> update(false));
		new Label(morePart, SWT.NONE).setText("Detection:");
		detection = combo(morePart, AI_Model.DETECTION_SIZES, s.detection, "detection");
		detection.setToolTipText("Detection models (boxes): the whole image scaled, or tiles in full resolution");
		new Label(morePart, SWT.NONE).setText("Borders:");
		borders = combo(morePart, AI_Model.BORDERS, s.borders, "borders");
		borders.setToolTipText("Models of borders: which channel has the objects and which the borders");
		Label hint = note(morePart);
		((GridData)hint.getLayoutData()).horizontalSpan = 4;
		hint.setText("\"as described\" and 0: the values of the model's description.");
		// status and buttons
		Label sep = new Label(shell, SWT.SEPARATOR | SWT.HORIZONTAL);
		sep.setLayoutData(new GridData(SWT.FILL, SWT.CENTER, true, false, 2, 1));
		Composite b = new Composite(shell, SWT.NONE);
		b.setLayoutData(new GridData(SWT.FILL, SWT.CENTER, true, false, 2, 1));
		GridLayout bl = new GridLayout(3, false);
		bl.marginWidth = bl.marginHeight = 0;
		b.setLayout(bl);
		status = new Label(b, SWT.WRAP);
		status.setData(ROLE, "status");
		GridData sd = new GridData(SWT.FILL, SWT.CENTER, true, false);
		sd.widthHint = 300;
		status.setLayoutData(sd);
		run = new Button(b, SWT.PUSH);
		run.setText("Run");
		Button cancel = new Button(b, SWT.PUSH);
		cancel.setText("Cancel");
		int width = Math.max(run.computeSize(SWT.DEFAULT, SWT.DEFAULT).x, cancel.computeSize(SWT.DEFAULT, SWT.DEFAULT).x) + 24;
		for(Button x : new Button[]{run, cancel})
			x.setLayoutData(new GridData(width, SWT.DEFAULT));
		run.addListener(SWT.Selection, e -> finish());
		cancel.addListener(SWT.Selection, e -> shell.close());
		shell.setDefaultButton(run);
		// the models; again when the dialog is activated (Models... may have added one), also the current image
		fillModels(s.model);
		model.addListener(SWT.Selection, e -> update(false));
		shell.addListener(SWT.Activate, e -> {
			fillModels(selectedModel());
			ImagePlus current = WindowManager.getCurrentImage();
			if(current != null && current != imp) {
				imp = current;
				update(true);
			} else
				update(false);
		});
		update(true);
		showParts();
	}

	private Label heading(String text) {
		Label l = new Label(shell, SWT.NONE);
		l.setText(text);
		l.setFont(bold);
		l.setLayoutData(new GridData(SWT.LEFT, SWT.TOP, false, false));
		return l;
	}

	private Label note(Composite parent) {
		Label l = new Label(parent, SWT.WRAP);
		l.setForeground(muted);
		GridData gd = new GridData(SWT.FILL, SWT.CENTER, true, false);
		gd.widthHint = 300;
		l.setLayoutData(gd);
		return l;
	}

	private static Composite row(Composite parent, int columns) {
		Composite c = new Composite(parent, SWT.NONE);
		GridLayout l = new GridLayout(columns, false);
		l.marginWidth = l.marginHeight = 0;
		c.setLayout(l);
		c.setLayoutData(new GridData(SWT.FILL, SWT.CENTER, true, false));
		return c;
	}

	private Button button(Composite parent, String text, String icon, String tooltip, Runnable action) {
		Button b = new Button(parent, SWT.PUSH);
		b.setText(text);
		if(icon != null && icons.get(icon) != null)
			b.setImage(icons.get(icon));
		b.setToolTipText(tooltip == null ? null : ModelList.wrap(tooltip, 70));
		b.addListener(SWT.Selection, e -> action.run());
		return b;
	}

	private Text text(Composite parent, String value, String role) {
		Text t = new Text(parent, SWT.BORDER);
		t.setText(value);
		t.setData(ROLE, role);
		GridData gd = new GridData(SWT.FILL, SWT.CENTER, true, false);
		gd.widthHint = 300;
		t.setLayoutData(gd);
		t.addListener(SWT.Modify, e -> update(false));
		return t;
	}

	private Button check(Composite parent, String text, boolean value, String role) {
		Button b = new Button(parent, SWT.CHECK);
		b.setText(text);
		b.setSelection(value);
		b.setData(ROLE, role);
		b.addListener(SWT.Selection, e -> update(false));
		return b;
	}

	private Combo combo(Composite parent, String[] items, int index, String role) {
		Combo c = new Combo(parent, SWT.READ_ONLY);
		c.setItems(items);
		c.select(Math.max(0, Math.min(items.length - 1, index)));
		c.setData(ROLE, role);
		return c;
	}

	/* ---- the models ---- */

	private void fillModels(Path keep) {
		Map<String, Path> named = Models.named(Models.list());
		Path extra = keep != null && !named.containsValue(keep) ? keep : null; // chosen with Browse... and not used yet
		models.clear();
		if(extra != null)
			models.put(extra.getFileName() + " (" + extra.getParent() + ")", extra);
		models.putAll(named);
		String[] items = models.keySet().toArray(new String[0]);
		if(!java.util.Arrays.equals(items, model.getItems()))
			model.setItems(items);
		int i = 0, sel = 0;
		for(Path p : models.values()) {
			if(p.equals(keep))
				sel = i;
			i++;
		}
		if(items.length > 0)
			model.select(sel);
	}

	private Path selectedModel() {
		int i = model.getSelectionIndex();
		return i < 0 ? null : models.get(model.getItem(i));
	}

	private void browseModel() {
		FileDialog d = new FileDialog(shell, SWT.OPEN);
		d.setText("Model");
		d.setFilterExtensions(new String[]{"*.onnx;*.pt;*.pth;*.torchscript;*.json;*.yaml;*.yml", "*.*"});
		d.setFilterNames(new String[]{"Models and descriptions (*.onnx, *.pt, *.json, *.yaml)", "All files"});
		String s = d.open();
		if(s != null) {
			fillModels(Path.of(s).toAbsolutePath().normalize());
			update(false);
		}
	}

	private void browseFolder(Text field, String message) {
		DirectoryDialog d = new DirectoryDialog(shell);
		d.setMessage(message);
		if(!field.getText().isBlank())
			d.setFilterPath(field.getText().strip());
		String s = d.open();
		if(s != null)
			field.setText(s);
	}

	/* What the model is, from its description */
	private String describe(Path p, String[] icon) {
		icon[0] = "onnx";
		if(p == null)
			return "No model yet: Models... downloads one, Browse... chooses a file.";
		if(!Files.exists(p))
			return "Not found: " + p;
		if(SamVideo.isVideo(p) && !Sam.isSam(p)) {
			icon[0] = "sam-video";
			return "Segment Anything with memory: Plugins > AI Models > Segment Anything > Segment Through Stack...";
		}
		if(Files.isDirectory(p) || Sam.isSam(p)) {
			icon[0] = "sam";
			return "Segment Anything: here on a folder of images (all objects of each image); for an image use Plugins > AI Models > Segment Anything.";
		}
		icon[0] = ModelWindow.type(p);
		try {
			Path d = ModelSpec.findDescription(p);
			if(d == null)
				return (Model.isTorch(p) ? "TorchScript" : "ONNX") + " model without a description: Run asks for one (saved beside the model).";
			ModelSpec s = ModelSpec.read(d);
			StringBuilder b = new StringBuilder(s.name.isEmpty() ? Models.name(p) : s.name);
			b.append(": ").append(kind(s)).append(s.is3D() ? ", 3D" : s.isSignal() ? ", signal" : ", 2D");
			if(s.inputAxes != null)
				b.append(", input ").append(s.inputAxes);
			if(s.channels > 1)
				b.append(", ").append(s.channels).append(" channels");
			if(!s.classNames.isEmpty())
				b.append(", classes: ").append(String.join(", ", s.classNames.subList(0, Math.min(8, s.classNames.size())))).append(s.classNames.size() > 8 ? " ..." : "");
			if(!s.license.isEmpty())
				b.append(" (").append(s.license).append(')');
			if(Model.isTorch(s.file != null ? s.file : p))
				icon[0] = "torch";
			return b.toString();
		} catch(IOException | RuntimeException e) {
			return "The description cannot be read: " + e.getMessage();
		}
	}

	private static String kind(ModelSpec s) {
		return switch(s.type) {
			case CLASSES -> "a class for each pixel";
			case STARDIST -> "objects (StarDist)";
			case YOLO, YOLOX, RTDETR -> "objects as boxes (detection)";
			case PROBABILITY -> "objects from probabilities";
			case BOUNDARIES -> "objects from their borders";
			default -> "an image (map)";
		};
	}

	/* ---- state ---- */

	private int where() {
		for(int i = 0; i < 3; i++)
			if(on[i].getSelection())
				return i;
		return 0;
	}

	private void select(int i) {
		for(int k = 0; k < 3; k++)
			on[k].setSelection(k == i);
	}

	/* Enables the fields, says what will run; image: the image may have changed */
	private void update(boolean imageChanged) {
		if(shell.isDisposed())
			return;
		if(imp != null && imp.getWindow() == null && WindowManager.getImage(imp.getID()) == null)
			imp = WindowManager.getCurrentImage();
		boolean signal = imp != null && imp.getProperty(Plot.PROPERTY_KEY) instanceof Plot;
		boolean stack = imp != null && !signal && imp.getNSlices() * imp.getNFrames() > 1;
		on[0].setEnabled(imp != null);
		on[1].setEnabled(stack);
		int w = where();
		if(w == 1 && !stack || w == 0 && imp == null) {
			select(imp == null ? 2 : 0);
			w = where();
		}
		boolean folder = w == 2;
		imageInfo.setText(imp == null ? "No image is open." : imp.getTitle() + " (" + imp.getWidth() + " x " + imp.getHeight() + (stack ? ", " + imp.getNSlices() * imp.getNFrames() + " slices" : "") + ")"
				+ (imp.getRoi() != null && imp.getRoi().isArea() && !folder ? ": only the box of the selection" : ""));
		Path p = selectedModel();
		String[] icon = new String[1];
		modelInfo.setText(describe(p, icon));
		modelIcon.setImage(icons.get("model-" + icon[0] + "-16"));
		overlay.setEnabled(!folder);
		boolean sam = p != null && (Files.isDirectory(p) || Sam.isSam(p) || SamVideo.isVideo(p));
		boolean samVideo = p != null && SamVideo.isVideo(p) && !Sam.isSam(p);
		for(Button b : new Button[]{image, table, scores})
			b.setEnabled(!sam || folder);
		String problem = null, text;
		String name = p == null ? "" : model.getText();
		if(p == null)
			problem = "Choose a model.";
		else if(!Files.exists(p))
			problem = "The model is not found.";
		else if(samVideo)
			problem = name + " follows objects through a stack: use Segment Anything > Segment Through Stack...";
		else if(sam && !folder)
			problem = name + " is a Segment Anything model: use Plugins > AI Models > Segment Anything, or run it on a folder.";
		if(folder) {
			Path in = path(input.getText()), out = path(output.getText());
			int n = in == null || !Files.isDirectory(in) ? -2 : AI_Model.count(in, files.getText().isBlank() ? "*" : files.getText().strip(), subfolders.getSelection());
			count.setText(n == -2 ? "" : n < 0 ? "Invalid pattern of the files." : (n >= 10000 ? "10000 or more" : n) + (n == 1 ? " image" : " images") + " found");
			if(problem == null)
				problem = in == null ? "Choose the folder of the images." : !Files.isDirectory(in) ? "The input folder is not found." : n == 0 ? "No images in the input folder." : n < 0 ? "Invalid pattern of the files."
						: out == null ? "Choose the output folder." : out.toAbsolutePath().normalize().equals(in.toAbsolutePath().normalize()) ? "The output folder must not be the input folder." : null;
			text = "Runs " + name + " on " + (n >= 10000 ? "10000 or more images" : n + (n == 1 ? " image" : " images")) + "; the results and summary.csv go to the output folder.";
		} else
			text = "Runs " + name + " on " + (imp == null ? "" : w == 1 ? "all " + imp.getNSlices() * imp.getNFrames() + " slices of " + imp.getTitle() : imp.getTitle() + (stack ? " (this slice)" : "")) + ".";
		if(problem == null && !folder && !image.getSelection() && !overlay.getSelection() && !manager.getSelection() && !table.getSelection() && !scores.getSelection())
			problem = "Choose at least one result.";
		if(problem == null && !threshold.getText().isBlank())
			try {
				Double.parseDouble(threshold.getText().strip());
			} catch(NumberFormatException e) {
				problem = "The threshold is not a number.";
			}
		status.setText(problem != null ? problem : text);
		status.setForeground(problem != null ? warning : null);
		run.setEnabled(problem == null);
		if(folderPart.getVisible() != folder)
			showParts();
		else
			shell.layout(true, true);
	}

	private static Path path(String s) {
		try {
			return s.isBlank() ? null : Path.of(s.strip());
		} catch(RuntimeException e) {
			return null;
		}
	}

	/* Shows the folder fields and the options only when they are needed or wanted */
	private void showParts() {
		boolean folder = where() == 2;
		show(folderPart, folder);
		show((Control)folderPart.getData("heading"), folder);
		show(morePart, more);
		moreToggle.setText((more ? "\u25be  " : "\u25b8  ") + "More options (device, threshold, detection, borders)");
		int width = shell.isVisible() ? shell.getSize().x : SWT.DEFAULT;
		Point size = shell.computeSize(width == SWT.DEFAULT ? SWT.DEFAULT : width - shell.computeTrim(0, 0, 0, 0).width, SWT.DEFAULT);
		shell.setSize(shell.isVisible() ? width : size.x, size.y);
		shell.layout(true, true);
	}

	private static void show(Control c, boolean visible) {
		c.setVisible(visible);
		((GridData)c.getLayoutData()).exclude = !visible;
	}

	private void finish() {
		double t = 0;
		try {
			t = threshold.getText().isBlank() ? 0 : Double.parseDouble(threshold.getText().strip());
		} catch(NumberFormatException e) {
			return;
		}
		result = new Result(imp, selectedModel(), where(), input.getText().strip(), files.getText().strip(), subfolders.getSelection(), output.getText().strip(), image.getSelection(),
				overlay.getSelection(), manager.getSelection(), table.getSelection(), scores.getSelection(), device.getText(), t, detection.getSelectionIndex(), borders.getSelectionIndex(), more);
		shell.close();
	}

	private Result loop() {
		Shell parent = (Shell)shell.getParent();
		Point size = shell.getSize();
		Rectangle area = parent != null ? parent.getBounds() : shell.getDisplay().getPrimaryMonitor().getClientArea();
		shell.setLocation(area.x + Math.max(0, (area.width - size.x) / 2), parent != null ? area.y + area.height + 20 : area.y + (area.height - size.y) / 3);
		Rectangle screen = shell.getMonitor().getClientArea();
		Point at = shell.getLocation();
		if(at.y + size.y > screen.y + screen.height)
			shell.setLocation(at.x, Math.max(screen.y, screen.y + (screen.height - size.y) / 3));
		shell.open();
		Display display = shell.getDisplay();
		while(!shell.isDisposed())
			if(!display.readAndDispatch())
				display.sleep();
		return result;
	}
}
