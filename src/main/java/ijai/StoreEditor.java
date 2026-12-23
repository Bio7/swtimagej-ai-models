package ijai;

import java.io.IOException;
import java.io.InputStream;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.time.Duration;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.HexFormat;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.stream.Stream;

import org.eclipse.swt.SWT;
import org.eclipse.swt.custom.BusyIndicator;
import org.eclipse.swt.custom.SashForm;
import org.eclipse.swt.graphics.Color;
import org.eclipse.swt.graphics.Font;
import org.eclipse.swt.graphics.FontData;
import org.eclipse.swt.graphics.RGB;
import org.eclipse.swt.layout.GridData;
import org.eclipse.swt.layout.GridLayout;
import org.eclipse.swt.widgets.Button;
import org.eclipse.swt.widgets.Combo;
import org.eclipse.swt.widgets.Composite;
import org.eclipse.swt.widgets.DirectoryDialog;
import org.eclipse.swt.widgets.Display;
import org.eclipse.swt.widgets.FileDialog;
import org.eclipse.swt.widgets.Label;
import org.eclipse.swt.widgets.Shell;
import org.eclipse.swt.widgets.Table;
import org.eclipse.swt.widgets.TableColumn;
import org.eclipse.swt.widgets.TableItem;
import org.eclipse.swt.widgets.Text;

import ijai.core.Model;
import ijai.core.Yaml;
import ijai.sam.Sam;
import ijai.sam.SamVideo;

/*
 * A form for a model store (Stores... > New Store...): the models with their files, whose sizes and SHA-256 checksums
 * are computed from local copies. The addresses of the files: a base address (e.g. the models folder of a GitHub
 * repository) and the id of each model, or any address with {path}. Saved as a JSON file that can be added to the
 * stores or put on a web server or a repository; Check Addresses tests the uploaded files (status and size).
 */
final class StoreEditor {

	/* A model of the form */
	static final class Item {

		String id = "", name = "", type = "onnx", description = "", licence = "", homepage = "", url = "", model = "", sample = "";
		final List<ModelStore.File> files = new ArrayList<>();
		Path folder; // the local copy (for the checksums), null if the store was opened
	}

	private static final String[] TYPES = ModelStore.TYPES.toArray(new String[0]);
	private static final String[] TYPE_NAMES = {"Segment Anything (sam)", "Segment Anything with memory (sam-video)", "ONNX (onnx)", "PyTorch, TorchScript (torch)", "Example (example)"};
	private static final String FOLDER_ITEM = "(the folder: Segment Anything)", NO_SAMPLE = "(none)";

	private final Shell shell;
	private final Icons icons;
	private final Font bold;
	private final Color muted, warning, good;
	final List<Item> items = new ArrayList<>();
	private Item current;
	private Path file;
	private boolean filling;
	private Text storeName, storeDescription, base, id, name, description, licence, homepage, url;
	private Combo type, model, sample;
	private Table models, files;
	private Label status, folderLabel;
	private Button addToStores;
	boolean addedToStores;

	private StoreEditor(Shell parent) {
		shell = new Shell(parent, SWT.DIALOG_TRIM | SWT.RESIZE | SWT.MAX);
		shell.setText("New Model Store");
		Display display = shell.getDisplay();
		icons = new Icons(display);
		RGB bg = display.getSystemColor(SWT.COLOR_WIDGET_BACKGROUND).getRGB(), fg = display.getSystemColor(SWT.COLOR_WIDGET_FOREGROUND).getRGB();
		boolean dark = (bg.red * 299 + bg.green * 587 + bg.blue * 114) / 1000 < 128;
		muted = new Color(new RGB((int)(bg.red + (fg.red - bg.red) * 0.6), (int)(bg.green + (fg.green - bg.green) * 0.6), (int)(bg.blue + (fg.blue - bg.blue) * 0.6)));
		warning = new Color(dark ? new RGB(0xF0, 0xA8, 0x4B) : new RGB(0xB8, 0x62, 0x00));
		good = new Color(dark ? new RGB(0x6C, 0xC6, 0x7D) : new RGB(0x23, 0x80, 0x36));
		FontData[] fd = shell.getFont().getFontData();
		for(FontData f : fd)
			f.setStyle(SWT.BOLD);
		bold = new Font(display, fd);
		shell.addDisposeListener(e -> {
			icons.dispose();
			bold.dispose();
		});
		/* Not on macOS: there the icon of a window is the icon of the application in the Dock */
		if(icons.get("sources") != null && !ij.IJ.isMacOSX())
			shell.setImage(icons.get("sources"));
		build();
	}

	/* Opens the form (modal to the parent); true if the store was added to the stores of the user */
	static boolean open(Shell parent) {
		StoreEditor e = new StoreEditor(parent);
		e.shell.setSize(980, 720);
		org.eclipse.swt.graphics.Rectangle p = parent.getBounds();
		e.shell.setLocation(p.x + (p.width - 980) / 2, Math.max(0, p.y + (p.height - 720) / 3));
		e.shell.open();
		Display d = e.shell.getDisplay();
		while(!e.shell.isDisposed())
			if(!d.readAndDispatch())
				d.sleep();
		return e.addedToStores;
	}

	/* For tests: the form without showing it */
	static StoreEditor create(Shell parent) {
		return new StoreEditor(parent);
	}

	/* For tests */
	void setBase(String text) {
		base.setText(text);
	}

	void select(Item it) {
		select(items.indexOf(it));
	}

	Shell shell() {
		return shell;
	}

	/* ---- the widgets ---- */

	private void build() {
		GridLayout layout = new GridLayout(1, false);
		layout.marginWidth = layout.marginHeight = 10;
		layout.verticalSpacing = 8;
		shell.setLayout(layout);
		// the store
		Composite top = grid(shell, 2);
		storeName = field(top, "Store name:", "The name shown in the Models window, e.g. \"Models of our lab\"");
		storeDescription = field(top, "Description:", "What the store offers (optional)");
		base = field(top, "Base address:", "Where the folders of the models are, e.g. https://raw.githubusercontent.com/owner/repo/main/models");
		new Label(top, SWT.NONE);
		note(top, "A model in the folder \"<base address>/<id>\" gets the address \"<base address>/<id>/{path}\". GitHub: the \"raw\" address of a branch,\n"
				+ "a tag or (best, it never changes) a commit. Any other web server works too (https).");
		// models and the form of the selected model
		SashForm sash = new SashForm(shell, SWT.HORIZONTAL);
		sash.setLayoutData(new GridData(SWT.FILL, SWT.FILL, true, true));
		Composite left = grid(sash, 1);
		heading(left, "Models");
		models = new Table(left, SWT.BORDER | SWT.FULL_SELECTION | SWT.SINGLE);
		models.setHeaderVisible(true);
		models.setLinesVisible(true);
		models.setLayoutData(new GridData(SWT.FILL, SWT.FILL, true, true));
		column(models, "Name", 150);
		column(models, "Type", 70);
		column(models, "Size", 70);
		models.addListener(SWT.Selection, e -> select(models.getSelectionIndex()));
		Composite lb = grid(left, 3);
		button(lb, "Add Folder...", "install", "A folder with the files of a model: id, type, model file, sample, sizes and checksums are filled in", this::addFolder);
		button(lb, "New", null, "An empty model", () -> add(new Item()));
		button(lb, "Remove", "remove", "Remove the selected model from the store", this::removeModel);
		Composite right = grid(sash, 2);
		heading(right, "Model");
		new Label(right, SWT.NONE);
		id = field(right, "Id:", "The folder of the model (letters, digits, . _ -), e.g. lab-nuclei");
		name = field(right, "Name:", "The name in the Models window");
		new Label(right, SWT.NONE).setText("Type:");
		type = new Combo(right, SWT.READ_ONLY);
		type.setItems(TYPE_NAMES);
		type.addListener(SWT.Selection, e -> changed());
		top(right, "Description:");
		description = new Text(right, SWT.BORDER | SWT.MULTI | SWT.WRAP | SWT.V_SCROLL);
		GridData dd = new GridData(SWT.FILL, SWT.FILL, true, false);
		dd.heightHint = 3 * description.getLineHeight();
		description.setLayoutData(dd);
		description.addListener(SWT.Modify, e -> changed());
		licence = field(right, "Licence:", "e.g. CC-BY-4.0, MIT; also the authors");
		homepage = field(right, "Homepage:", "A page about the model (optional)");
		new Label(right, SWT.NONE).setText("Address:");
		Composite ur = grid(right, 2);
		url = new Text(ur, SWT.BORDER);
		url.setLayoutData(new GridData(SWT.FILL, SWT.CENTER, true, false));
		url.setToolTipText("The address of the files; {path} is replaced by the path of each file");
		url.addListener(SWT.Modify, e -> changed());
		button(ur, "From Base", null, "<base address>/<id>/{path}", this::urlFromBase);
		new Label(right, SWT.NONE).setText("Model file:");
		model = new Combo(right, SWT.READ_ONLY);
		model.setLayoutData(new GridData(SWT.FILL, SWT.CENTER, true, false));
		model.setToolTipText("The file the dialogs use: the model (.onnx, .pt) or its description\n(.json, .yaml); the folder for Segment Anything");
		model.addListener(SWT.Selection, e -> changed());
		new Label(right, SWT.NONE).setText("Sample image:");
		sample = new Combo(right, SWT.READ_ONLY);
		sample.setLayoutData(new GridData(SWT.FILL, SWT.CENTER, true, false));
		sample.addListener(SWT.Selection, e -> changed());
		top(right, "Files:");
		Composite fr = grid(right, 1);
		fr.setLayoutData(new GridData(SWT.FILL, SWT.FILL, true, true));
		files = new Table(fr, SWT.BORDER | SWT.FULL_SELECTION | SWT.MULTI);
		files.setHeaderVisible(true);
		files.setLinesVisible(true);
		files.setLayoutData(new GridData(SWT.FILL, SWT.FILL, true, true));
		column(files, "Path", 220);
		column(files, "Size", 80);
		column(files, "SHA-256", 140);
		Composite fb = grid(fr, 3);
		button(fb, "Add Files...", "install", "Files of the folder of the model (the size and checksum are computed)", this::addFiles);
		button(fb, "Remove Files", "remove", "Remove the selected files", this::removeFiles);
		folderLabel = note(fb);
		sash.setWeights(32, 68);
		// status and buttons
		status = new Label(shell, SWT.WRAP);
		status.setLayoutData(new GridData(SWT.FILL, SWT.CENTER, true, false));
		new Label(shell, SWT.SEPARATOR | SWT.HORIZONTAL).setLayoutData(new GridData(SWT.FILL, SWT.CENTER, true, false));
		Composite bottom = grid(shell, 6);
		button(bottom, "Open...", "folder", "Open a store file to change it", this::openFile);
		button(bottom, "Save As...", null, "Save the store as a JSON file", () -> save(true));
		button(bottom, "Check Addresses", "link", "Test the addresses of all files (after the upload): do they answer, with the right size?", this::checkAddresses);
		addToStores = new Button(bottom, SWT.CHECK);
		addToStores.setText("Add to my stores when saved");
		addToStores.setSelection(true);
		addToStores.setToolTipText("The file (or its address, once it is on the web) in Stores...");
		new Label(bottom, SWT.NONE).setLayoutData(new GridData(SWT.FILL, SWT.CENTER, true, false));
		button(bottom, "Close", null, null, shell::close);
		storeName.setText("Models of our lab");
		show(null);
		validate();
	}

	private Composite grid(Composite parent, int columns) {
		Composite c = new Composite(parent, SWT.NONE);
		GridLayout l = new GridLayout(columns, false);
		l.marginWidth = l.marginHeight = 0;
		c.setLayout(l);
		c.setLayoutData(new GridData(SWT.FILL, SWT.FILL, true, false));
		return c;
	}

	private Text field(Composite parent, String label, String tooltip) {
		new Label(parent, SWT.NONE).setText(label);
		Text t = new Text(parent, SWT.BORDER);
		t.setLayoutData(new GridData(SWT.FILL, SWT.CENTER, true, false));
		t.setToolTipText(ModelList.wrap(tooltip, 70));
		t.setMessage(tooltip.replaceFirst(" \\(optional\\)", ""));
		t.addListener(SWT.Modify, e -> changed());
		return t;
	}

	private static void top(Composite parent, String text) {
		Label l = new Label(parent, SWT.NONE);
		l.setText(text);
		l.setLayoutData(new GridData(SWT.LEFT, SWT.TOP, false, false));
	}

	private void heading(Composite parent, String text) {
		Label l = new Label(parent, SWT.NONE);
		l.setText(text);
		l.setFont(bold);
	}

	private Label note(Composite parent) {
		Label l = new Label(parent, SWT.WRAP);
		l.setForeground(muted);
		l.setLayoutData(new GridData(SWT.FILL, SWT.CENTER, true, false));
		return l;
	}

	private void note(Composite parent, String text) {
		note(parent).setText(text);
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

	private static void column(Table t, String text, int width) {
		TableColumn c = new TableColumn(t, SWT.NONE);
		c.setText(text);
		c.setWidth(width);
	}

	/* ---- the models ---- */

	void add(Item item) {
		items.add(item);
		fillModels();
		models.select(items.size() - 1);
		select(items.size() - 1);
	}

	private void removeModel() {
		int i = models.getSelectionIndex();
		if(i < 0)
			return;
		items.remove(i);
		fillModels();
		select(Math.min(i, items.size() - 1));
	}

	private void fillModels() {
		models.removeAll();
		for(Item it : items) {
			TableItem t = new TableItem(models, SWT.NONE);
			long size = it.files.stream().mapToLong(ModelStore.File::size).sum();
			t.setText(new String[]{it.name.isEmpty() ? (it.id.isEmpty() ? "(new model)" : it.id) : it.name, it.type, it.files.isEmpty() ? "" : ModelStore.mb(size)});
			if(icons.get("model-" + it.type + "-16") != null)
				t.setImage(icons.get("model-" + it.type + "-16"));
		}
	}

	private void select(int i) {
		current = i >= 0 && i < items.size() ? items.get(i) : null;
		if(current != null)
			models.select(i);
		show(current);
		validate();
	}

	/* The form of a model */
	private void show(Item it) {
		filling = true;
		Item x = it != null ? it : new Item();
		id.setText(x.id);
		name.setText(x.name);
		type.select(Math.max(0, List.of(TYPES).indexOf(x.type)));
		description.setText(x.description);
		licence.setText(x.licence);
		homepage.setText(x.homepage);
		url.setText(x.url);
		fillFiles(x);
		for(org.eclipse.swt.widgets.Control c : new org.eclipse.swt.widgets.Control[]{id, name, type, description, licence, homepage, url, model, sample, files})
			c.setEnabled(it != null);
		filling = false;
	}

	private void fillFiles(Item x) {
		files.removeAll();
		List<String> paths = new ArrayList<>();
		for(ModelStore.File f : x.files) {
			TableItem t = new TableItem(files, SWT.NONE);
			t.setText(new String[]{f.path(), ModelStore.mb(f.size()), f.sha256() == null ? "" : f.sha256().substring(0, 16) + "..."});
			paths.add(f.path());
		}
		List<String> m = new ArrayList<>(List.of(FOLDER_ITEM));
		m.addAll(paths);
		model.setItems(m.toArray(new String[0]));
		model.select(x.model.isEmpty() ? 0 : Math.max(0, m.indexOf(x.model)));
		List<String> s = new ArrayList<>(List.of(NO_SAMPLE));
		for(String p : paths)
			if(p.toLowerCase(Locale.ROOT).matches(".*\\.(tif|tiff|png|jpg|jpeg)"))
				s.add(p);
		sample.setItems(s.toArray(new String[0]));
		sample.select(x.sample.isEmpty() ? 0 : Math.max(0, s.indexOf(x.sample)));
		folderLabel.setText(x.folder == null ? "" : "From " + x.folder);
		folderLabel.setToolTipText(x.folder == null ? null : "The sizes and checksums are computed from " + x.folder);
	}

	/* The form into the model */
	private void changed() {
		if(filling)
			return;
		if(current != null) {
			current.id = id.getText().strip();
			current.name = name.getText().strip();
			current.type = TYPES[Math.max(0, type.getSelectionIndex())];
			current.description = description.getText().strip();
			current.licence = licence.getText().strip();
			current.homepage = homepage.getText().strip();
			current.url = url.getText().strip();
			current.model = model.getSelectionIndex() <= 0 ? "" : model.getText();
			current.sample = sample.getSelectionIndex() <= 0 ? "" : sample.getText();
			int i = items.indexOf(current);
			if(i >= 0 && i < models.getItemCount()) {
				TableItem t = models.getItem(i);
				t.setText(0, current.name.isEmpty() ? (current.id.isEmpty() ? "(new model)" : current.id) : current.name);
				t.setText(1, current.type);
				t.setImage(icons.get("model-" + current.type + "-16"));
			}
		}
		validate();
	}

	private void urlFromBase() {
		if(current == null)
			return;
		String b = base.getText().strip();
		url.setText(b.isEmpty() ? "" : b.replaceAll("/+$", "") + "/" + current.id + "/{path}");
	}

	private void addFolder() {
		DirectoryDialog d = new DirectoryDialog(shell);
		d.setMessage("The folder with the files of a model");
		String s = d.open();
		if(s != null)
			BusyIndicator.showWhile(shell.getDisplay(), () -> {
				try {
					add(fromFolder(Path.of(s)));
				} catch(IOException e) {
					status(e.getMessage(), warning);
				}
			});
	}

	/* A model from a folder: all its files with sizes and checksums; the type, model file and sample are guessed */
	Item fromFolder(Path dir) throws IOException {
		Item it = new Item();
		it.folder = dir.toAbsolutePath().normalize();
		String n = dir.getFileName() == null ? "model" : dir.getFileName().toString();
		it.id = n.replaceAll("[^A-Za-z0-9._-]", "-").replaceAll("^[^A-Za-z0-9]+", "");
		it.name = n;
		List<Path> all;
		try (Stream<Path> s = Files.walk(dir, 6)) {
			all = s.filter(Files::isRegularFile).filter(p -> !p.getFileName().toString().startsWith(".") && !p.toString().endsWith(".part")).sorted().toList();
		}
		if(all.isEmpty())
			throw new IOException("The folder has no files: " + dir);
		for(Path p : all)
			it.files.add(file(it.folder, p));
		guess(it);
		if(!base.getText().isBlank())
			it.url = base.getText().strip().replaceAll("/+$", "") + "/" + it.id + "/{path}";
		return it;
	}

	/* The type, model file and sample of a model from its files */
	private static void guess(Item it) {
		Path dir = it.folder;
		boolean video = dir != null && SamVideo.isVideo(dir), sam = dir != null && Sam.isSam(dir);
		it.type = video && !sam ? "sam-video" : sam ? "sam" : "onnx";
		it.model = "";
		if(!sam && !video) {
			String described = null, weights = null;
			for(ModelStore.File f : it.files) {
				String p = f.path().toLowerCase(Locale.ROOT);
				if(described == null && (p.endsWith(".json") || p.endsWith(".yaml") || p.endsWith(".yml")) && !p.contains("/"))
					described = f.path();
				if(weights == null && (p.endsWith(".onnx") || p.endsWith(".pt") || p.endsWith(".pth") || p.endsWith(".torchscript")))
					weights = f.path();
			}
			it.model = described != null ? described : weights != null ? weights : "";
			Path m = it.model.isEmpty() ? null : dir.resolve(it.model);
			if(m != null && ModelWindow.type(m).equals("torch") || weights != null && Model.isTorch(Path.of(weights)) && it.files.stream().noneMatch(f -> f.path().endsWith(".onnx")))
				it.type = "torch";
		}
		for(ModelStore.File f : it.files)
			if(f.path().toLowerCase(Locale.ROOT).matches(".*\\.(tif|tiff|png|jpg|jpeg)")) {
				it.sample = f.path();
				break;
			}
	}

	private static ModelStore.File file(Path dir, Path p) throws IOException {
		String path = dir.relativize(p.toAbsolutePath().normalize()).toString().replace('\\', '/');
		if(!ModelStore.validPath(path))
			throw new IOException("Not inside the folder of the model: " + p);
		try (InputStream in = Files.newInputStream(p)) {
			MessageDigest d = MessageDigest.getInstance("SHA-256");
			byte[] b = new byte[1 << 16];
			for(int n; (n = in.read(b)) >= 0;)
				d.update(b, 0, n);
			return new ModelStore.File(path, Files.size(p), HexFormat.of().formatHex(d.digest()));
		} catch(java.security.NoSuchAlgorithmException e) {
			throw new IOException(e);
		}
	}

	private void addFiles() {
		if(current == null)
			return;
		FileDialog d = new FileDialog(shell, SWT.OPEN | SWT.MULTI);
		d.setText("Files of the model");
		if(current.folder != null)
			d.setFilterPath(current.folder.toString());
		if(d.open() == null)
			return;
		Path dir = Path.of(d.getFilterPath()).toAbsolutePath().normalize();
		if(current.folder == null)
			current.folder = dir;
		BusyIndicator.showWhile(shell.getDisplay(), () -> {
			try {
				for(String n : d.getFileNames()) {
					ModelStore.File f = file(current.folder, dir.resolve(n));
					current.files.removeIf(x -> x.path().equals(f.path()));
					current.files.add(f);
				}
				if(current.model.isEmpty() && current.sample.isEmpty())
					guess(current);
			} catch(IOException e) {
				status(e.getMessage() + " (the files have to be in the folder of the model or below it: " + current.folder + ")", warning);
			}
		});
		show(current);
		fillModels();
		models.select(items.indexOf(current));
		validate();
	}

	private void removeFiles() {
		if(current == null)
			return;
		int[] sel = files.getSelectionIndices();
		java.util.Arrays.sort(sel);
		for(int k = sel.length - 1; k >= 0; k--)
			current.files.remove(sel[k]);
		if(!current.files.stream().anyMatch(f -> f.path().equals(current.model)))
			current.model = "";
		if(!current.files.stream().anyMatch(f -> f.path().equals(current.sample)))
			current.sample = "";
		show(current);
		fillModels();
		validate();
	}

	/* ---- JSON ---- */

	String json() {
		StringBuilder b = new StringBuilder("{\n");
		b.append("  \"name\": ").append(q(storeName.getText().strip())).append(",\n");
		if(!storeDescription.getText().isBlank())
			b.append("  \"description\": ").append(q(storeDescription.getText().strip())).append(",\n");
		if(!base.getText().isBlank())
			b.append("  \"base\": ").append(q(base.getText().strip())).append(",\n");
		b.append("  \"models\": [");
		for(int i = 0; i < items.size(); i++) {
			Item it = items.get(i);
			b.append(i == 0 ? "\n" : ",\n").append("    {\n");
			b.append("      \"id\": ").append(q(it.id)).append(",\n");
			b.append("      \"name\": ").append(q(it.name)).append(",\n");
			b.append("      \"type\": ").append(q(it.type)).append(",\n");
			for(String[] kv : new String[][]{{"description", it.description}, {"licence", it.licence}, {"homepage", it.homepage}})
				if(!kv[1].isEmpty())
					b.append("      \"").append(kv[0]).append("\": ").append(q(kv[1])).append(",\n");
			b.append("      \"url\": ").append(q(it.url)).append(",\n");
			if(!it.model.isEmpty())
				b.append("      \"model\": ").append(q(it.model)).append(",\n");
			if(!it.sample.isEmpty())
				b.append("      \"sample\": ").append(q(it.sample)).append(",\n");
			b.append("      \"files\": [");
			for(int k = 0; k < it.files.size(); k++) {
				ModelStore.File f = it.files.get(k);
				b.append(k == 0 ? "\n" : ",\n").append("        {\"path\": ").append(q(f.path())).append(", \"size\": ").append(f.size()).append(", \"sha256\": ").append(q(f.sha256() == null ? "" : f.sha256())).append('}');
			}
			b.append(it.files.isEmpty() ? "]\n" : "\n      ]\n").append("    }");
		}
		b.append(items.isEmpty() ? "]\n" : "\n  ]\n").append("}\n");
		return b.toString();
	}

	private static String q(String s) {
		StringBuilder b = new StringBuilder("\"");
		for(char c : s.toCharArray())
			switch(c) {
				case '"' -> b.append("\\\"");
				case '\\' -> b.append("\\\\");
				case '\n' -> b.append("\\n");
				case '\r' -> {
				}
				case '\t' -> b.append("\\t");
				default -> {
					if(c < 0x20)
						b.append(String.format("\\u%04x", (int)c));
					else
						b.append(c);
				}
			}
		return b.append('"').toString();
	}

	/* The problems of the store as the Models window would find them; null if there are none */
	String problems() {
		if(storeName.getText().isBlank())
			return "Give the store a name.";
		if(items.isEmpty())
			return "Add a model (Add Folder... takes a folder with the files of a model).";
		for(Item it : items)
			if(it.url.isEmpty())
				return (it.name.isEmpty() ? it.id : it.name) + ": the address of the files is missing (Base address and From Base, or any https address with {path}).";
		try {
			ModelStore.Store s = ModelStore.parse(json(), "the form", new HashSet<>());
			return s.problem();
		} catch(IOException | RuntimeException e) {
			return e.getMessage();
		}
	}

	private void validate() {
		String p = problems();
		status(p == null ? items.size() + (items.size() == 1 ? " model" : " models") + ", ready to save. After the upload, Check Addresses tests the files." : p, p == null ? good : warning);
	}

	private void status(String text, Color color) {
		if(status.isDisposed())
			return;
		status.setText(text);
		status.setForeground(color);
		status.getParent().layout(true);
	}

	private void save(boolean ask) {
		String p = problems();
		if(p != null && !Dialogs.ask(shell, "Save", "The store has a problem:\n" + p + "\n\nSave it anyway?", "Save"))
			return;
		Path target = file;
		if(ask || target == null) {
			FileDialog d = new FileDialog(shell, SWT.SAVE);
			d.setText("Save the model store");
			d.setFilterExtensions(new String[]{"*.json"});
			d.setFileName(file != null ? file.getFileName().toString() : "models.json");
			d.setOverwrite(true);
			String s = d.open();
			if(s == null)
				return;
			target = Path.of(s);
		}
		try {
			saveTo(target);
		} catch(IOException e) {
			Dialogs.error(shell, "Save", "The store cannot be saved:\n" + e.getMessage());
			return;
		}
		status("Saved: " + target + (addToStores.getSelection() ? "; added to your stores. Once the file is on the web, replace it there by its https address." : ""), good);
	}

	void saveTo(Path target) throws IOException {
		Files.writeString(target, json());
		file = target;
		shell.setText("Model Store: " + target.getFileName());
		if(addToStores.getSelection()) {
			List<String> stores = new ArrayList<>(ModelStore.userStores());
			if(!stores.contains(target.toString())) {
				stores.add(target.toString());
				ModelStore.save(ModelStore.builtInShown(), ModelStore.zooShown(), stores);
			}
			addedToStores = true;
		}
	}

	private void openFile() {
		FileDialog d = new FileDialog(shell, SWT.OPEN);
		d.setText("Open a model store");
		d.setFilterExtensions(new String[]{"*.json", "*.*"});
		String s = d.open();
		if(s != null)
			try {
				load(Path.of(s));
			} catch(IOException | RuntimeException e) {
				Dialogs.error(shell, "Open", "Not a model store:\n" + e.getMessage());
			}
	}

	/* Reads a store into the form (also one with problems, to correct them) */
	void load(Path p) throws IOException {
		if(!(Yaml.parse(Files.readString(p)) instanceof Map<?, ?> m))
			throw new IOException("Not a JSON object");
		items.clear();
		storeName.setText(ModelStore.text(m.get("name"), ""));
		storeDescription.setText(ModelStore.text(m.get("description"), ""));
		base.setText(ModelStore.text(m.get("base"), ""));
		if(m.get("models") instanceof List<?> l)
			for(Object o : l)
				if(o instanceof Map<?, ?> x) {
					Item it = new Item();
					it.id = ModelStore.text(x.get("id"), "");
					it.name = ModelStore.text(x.get("name"), "");
					it.type = ModelStore.text(x.get("type"), "onnx");
					it.description = ModelStore.text(x.get("description"), "");
					it.licence = ModelStore.text(x.get("licence"), ModelStore.text(x.get("license"), ""));
					it.homepage = ModelStore.text(x.get("homepage"), "");
					it.url = ModelStore.text(x.get("url"), "");
					it.model = ModelStore.text(x.get("model"), "");
					it.sample = ModelStore.text(x.get("sample"), "");
					if(x.get("files") instanceof List<?> fl)
						for(Object f : fl)
							if(f instanceof Map<?, ?> fm)
								it.files.add(new ModelStore.File(ModelStore.text(fm.get("path"), ""), fm.get("size") instanceof Double dd ? dd.longValue() : 0, ModelStore.text(fm.get("sha256"), "")));
					items.add(it);
				}
		file = p;
		shell.setText("Model Store: " + p.getFileName());
		fillModels();
		select(items.isEmpty() ? -1 : 0);
	}

	/* ---- check the uploaded files ---- */

	private void checkAddresses() {
		String p = problems();
		if(p != null) {
			status(p, warning);
			return;
		}
		List<Item> copy = List.copyOf(items);
		status("Checking the addresses...", muted);
		Thread t = new Thread(() -> {
			String result = check(copy, (done, all) -> shell.getDisplay().asyncExec(() -> status("Checking the addresses: " + done + " of " + all + "...", muted)));
			shell.getDisplay().asyncExec(() -> {
				if(shell.isDisposed())
					return;
				boolean ok = result.startsWith("All ");
				status(ok ? result : "Problems: " + result.lines().findFirst().orElse(""), ok ? good : warning);
				if(!ok)
					Dialogs.error(shell, "Check Addresses", result);
			});
		}, "AI Models: check store");
		t.setDaemon(true);
		t.start();
	}

	/* Asks for the first byte of each file: the server has to answer, and with the size of the store */
	static String check(List<Item> items, java.util.function.BiConsumer<Integer, Integer> progress) {
		List<String> bad = new ArrayList<>();
		boolean lineEnds = false;
		int all = items.stream().mapToInt(i -> i.files.size()).sum(), done = 0;
		try (HttpClient c = HttpClient.newBuilder().followRedirects(HttpClient.Redirect.NORMAL).connectTimeout(Duration.ofSeconds(15)).build()) {
			for(Item it : items) {
				ModelStore.Entry e = new ModelStore.Entry(it.id, it.name, it.type, "", "", "", it.url, it.model, it.sample, it.files, "", "");
				for(ModelStore.File f : it.files) {
					URI u = e.uri(f);
					try {
						HttpResponse<Void> r = c.send(HttpRequest.newBuilder(u).header("Range", "bytes=0-0").timeout(Duration.ofSeconds(30)).build(), HttpResponse.BodyHandlers.discarding());
						long size = -1;
						if(r.statusCode() == 206)
							size = r.headers().firstValue("Content-Range").map(v -> v.substring(v.lastIndexOf('/') + 1)).map(v -> v.equals("*") ? -1L : Long.parseLong(v)).orElse(-1L);
						else if(r.statusCode() == 200)
							size = r.headers().firstValueAsLong("Content-Length").orElse(-1);
						if(r.statusCode() != 200 && r.statusCode() != 206)
							bad.add(u + ": the server answered " + r.statusCode());
						else if(size >= 0 && size != f.size()) {
							bad.add(u + ": " + size + " bytes instead of " + f.size());
							lineEnds |= size < f.size() && f.path().toLowerCase(Locale.ROOT).matches(".*\\.(json|ya?ml|ijm|txt|md|csv|py|js)");
						}
					} catch(IOException | RuntimeException x) {
						bad.add(u + ": " + x.getMessage());
					} catch(InterruptedException x) {
						Thread.currentThread().interrupt();
						return "Interrupted";
					}
					progress.accept(++done, all);
				}
			}
		}
		return bad.isEmpty() ? "All " + all + " files answer with the right size."
				: bad.size() + " of " + all + " files are not right:\n" + String.join("\n", bad) + (lineEnds
						? "\n\nText files that are smaller on the server: probably the line endings. Git on Windows (core.autocrlf) gives the files\n"
								+ "of a clone Windows line endings (CRLF), the server has those of the repository (LF). Add the files to the store\n"
								+ "from a copy with the line endings of the repository (e.g. downloaded from the server, or a clone with\n"
								+ "core.autocrlf=false), or keep them as they are with a .gitattributes line such as \"*.json -text\"."
						: "");
	}
}
