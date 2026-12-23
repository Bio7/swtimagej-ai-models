package ijai;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;

import org.eclipse.swt.SWT;
import org.eclipse.swt.custom.SashForm;
import org.eclipse.swt.layout.GridData;
import org.eclipse.swt.layout.GridLayout;
import org.eclipse.swt.program.Program;
import org.eclipse.swt.widgets.Button;
import org.eclipse.swt.widgets.Combo;
import org.eclipse.swt.widgets.Composite;
import org.eclipse.swt.widgets.DirectoryDialog;
import org.eclipse.swt.widgets.Display;
import org.eclipse.swt.widgets.FileDialog;
import org.eclipse.swt.widgets.Label;
import org.eclipse.swt.widgets.ProgressBar;
import org.eclipse.swt.widgets.Shell;
import org.eclipse.swt.widgets.Text;

import ij.IJ;
import ij.Prefs;
import ij.WindowManager;
import ij.gui.GUI;
import ij.plugin.frame.PlugInFrame;
import ijai.core.Model;
import ijai.sam.Sam;
import ijai.sam.SamVideo;

/*
 * Plugins > AI Models > Models...: the models of the stores in sections by type (Segment Anything, with memory,
 * ONNX, PyTorch, examples) and the models the user added; download, delete, open the sample image, details. As the
 * window of the Plugin Manager.
 */
final class ModelWindow extends PlugInFrame implements ModelList.Actions {

	/* Display data is shared by all class loaders: after "Refresh Menus" this class is loaded again */
	private static final String OPEN_SHELL_KEY = "ijai.models.shell";
	static final String[] FILTERS = {"All models", "Ready to use", "Not downloaded"};
	private final ExecutorService worker = Executors.newSingleThreadExecutor(r -> {
		Thread t = new Thread(r, "AI Models");
		t.setDaemon(true);
		return t;
	});
	private final AtomicBoolean cancel = new AtomicBoolean();
	private Icons icons;
	private ModelList list;
	private Text search;
	private LinkText details;
	private Label statusLabel;
	private ProgressBar progress;
	private Combo filter;
	private Button refreshButton, cancelButton, addButton, folderButton, storesButton;
	private List<ModelStore.Store> stores = List.of();
	private List<ModelList.Row> rows = List.of();
	private boolean busy, duplicate, onnx, torch;

	ModelWindow() {
		super("AI Models");
		Display.getDefault().syncExec(this::open);
		if(!duplicate) {
			WindowManager.addWindow(this);
			Display.getDefault().asyncExec(this::refresh);
		}
	}

	/* ---- window ---- */

	private void open() {
		Display display = shell.getDisplay();
		if(display.getData(OPEN_SHELL_KEY) instanceof Shell other && !other.isDisposed()) {
			duplicate = true;
			shell.dispose();
			worker.shutdown();
			other.setMinimized(false);
			other.forceActive();
			return;
		}
		display.setData(OPEN_SHELL_KEY, shell);
		icons = new Icons(display);
		shell.addDisposeListener(e -> {
			cancel.set(true);
			worker.shutdownNow();
			icons.dispose();
			if(display.getData(OPEN_SHELL_KEY) == shell)
				display.setData(OPEN_SHELL_KEY, null);
		});
		/* Not on macOS: there the icon of a window is the icon of the application in the Dock */
		if(icons.get("model-sam") != null && !ij.IJ.isMacOSX())
			shell.setImage(icons.get("model-sam"));
		GridLayout layout = new GridLayout(1, false);
		layout.marginWidth = layout.marginHeight = 10;
		layout.verticalSpacing = 8;
		shell.setLayout(layout);
		// search and filter
		Composite top = new Composite(shell, SWT.NONE);
		top.setLayoutData(new GridData(SWT.FILL, SWT.CENTER, true, false));
		GridLayout tl = new GridLayout(4, false);
		tl.marginWidth = tl.marginHeight = 0;
		top.setLayout(tl);
		search = new Text(top, SWT.SEARCH | SWT.ICON_SEARCH | SWT.ICON_CANCEL);
		search.setMessage("Search models");
		search.setLayoutData(new GridData(SWT.FILL, SWT.CENTER, true, false));
		search.addListener(SWT.Modify, e -> fillList());
		new Label(top, SWT.NONE).setText("  Show:");
		filter = new Combo(top, SWT.READ_ONLY);
		filter.setItems(FILTERS);
		filter.select(0);
		filter.addListener(SWT.Selection, e -> fillList());
		refreshButton = button(top, "Refresh", "refresh", "Read the model stores again", this::refresh);
		// list and details
		SashForm sash = new SashForm(shell, SWT.VERTICAL);
		sash.setLayoutData(new GridData(SWT.FILL, SWT.FILL, true, true));
		list = new ModelList(sash, icons, this);
		details = new LinkText(sash);
		sash.setWeights(68, 32);
		// status, progress and cancel
		Composite status = new Composite(shell, SWT.NONE);
		status.setLayoutData(new GridData(SWT.FILL, SWT.CENTER, true, false));
		GridLayout sl = new GridLayout(3, false);
		sl.marginWidth = sl.marginHeight = 0;
		status.setLayout(sl);
		statusLabel = new Label(status, SWT.NONE);
		statusLabel.setLayoutData(new GridData(SWT.FILL, SWT.CENTER, true, false));
		progress = new ProgressBar(status, SWT.SMOOTH);
		GridData pd = new GridData(SWT.RIGHT, SWT.CENTER, false, false);
		pd.widthHint = 160;
		progress.setLayoutData(pd);
		progress.setMaximum(1000);
		progress.setVisible(false);
		cancelButton = new Button(status, SWT.PUSH);
		cancelButton.setText("Cancel");
		cancelButton.setToolTipText("Stop the download (the files loaded so far are kept)");
		cancelButton.addListener(SWT.Selection, e -> cancel.set(true));
		cancelButton.setVisible(false);
		new Label(shell, SWT.SEPARATOR | SWT.HORIZONTAL).setLayoutData(new GridData(SWT.FILL, SWT.CENTER, true, false));
		// buttons
		Composite bottom = new Composite(shell, SWT.NONE);
		bottom.setLayoutData(new GridData(SWT.FILL, SWT.CENTER, true, false));
		GridLayout bl = new GridLayout(6, false);
		bl.marginWidth = bl.marginHeight = 0;
		bottom.setLayout(bl);
		addButton = button(bottom, "Add Model...", "install", "Add a model file of your own: .onnx, .pt, or its description (.json, .yaml)", this::addFile);
		folderButton = button(bottom, "Add Folder...", "install", "Add the folder of a Segment Anything model (encoder and decoder)", this::addFolder);
		storesButton = button(bottom, "Stores...", "sources", "The model stores: the one of this plugin and your own", this::editStores);
		Button open = button(bottom, "Models Folder", "folder", "Open the folder of the downloaded models", this::openFolder);
		new Label(bottom, SWT.NONE).setLayoutData(new GridData(SWT.FILL, SWT.CENTER, true, false));
		Button close = button(bottom, "Close", null, null, () -> shell.close());
		equalWidth(addButton, folderButton, storesButton, open, close);
		shell.setSize(900, 680);
		GUI.center(shell);
		list.show(List.of(), Map.of(), "Reading the model stores...");
		shell.open();
	}

	@Override
	public void close() {
		super.close();
		cancel.set(true);
		worker.shutdownNow();
	}

	private Button button(Composite parent, String text, String icon, String tooltip, Runnable action) {
		Button b = new Button(parent, SWT.PUSH);
		b.setText(text);
		if(icon != null && icons.get(icon) != null)
			b.setImage(icons.get(icon));
		if(tooltip != null)
			b.setToolTipText(tooltip == null ? null : ModelList.wrap(tooltip, 70));
		b.setLayoutData(new GridData(SWT.FILL, SWT.CENTER, false, false));
		b.addListener(SWT.Selection, e -> action.run());
		return b;
	}

	private static void equalWidth(Button... buttons) {
		int width = 0;
		for(Button b : buttons)
			width = Math.max(width, b.computeSize(SWT.DEFAULT, SWT.DEFAULT).x);
		for(Button b : buttons)
			((GridData)b.getLayoutData()).widthHint = width + 8;
	}

	/* ---- the list ---- */

	/* Reads the stores (network) and the states of the models, in the worker */
	private boolean opened;

	private void refresh() {
		if(busy || shell.isDisposed())
			return;
		setBusy(true, "Reading the model stores...");
		boolean fresh = opened;
		opened = true;
		worker.submit(() -> {
			List<ModelStore.Store> s = ModelStore.load(fresh);
			List<ModelList.Row> r = rows(s);
			boolean o = onnxInstalled(), t = torchInstalled();
			ui(() -> {
				stores = s;
				rows = r;
				onnx = o;
				torch = t;
				setBusy(false, null);
				fillList();
			});
		});
	}

	/* The rows of the stores and of the list of the dialogs; downloaded models are added to that list */
	private static List<ModelList.Row> rows(List<ModelStore.Store> stores) {
		List<ModelList.Row> rows = new ArrayList<>();
		Set<Path> ofStores = new HashSet<>();
		List<Path> listed = Models.list();
		for(ModelStore.Store s : stores)
			for(ModelStore.Entry e : s.entries()) {
				ModelList.Row row = new ModelList.Row(e);
				row.state = ModelStore.state(e);
				Path p = e.modelPath().toAbsolutePath().normalize();
				ofStores.add(p);
				if(row.state == ModelStore.State.DOWNLOADED && !listed.contains(p))
					Models.add(p);
				rows.add(row);
			}
		for(Path p : Models.list())
			if(!ofStores.contains(p))
				rows.add(new ModelList.Row(p, type(p), Models.name(p), p.toString()));
		return rows;
	}

	/* The section of a model the user added */
	static String type(Path p) {
		if(SamVideo.isVideo(p))
			return "sam-video";
		if(Sam.isSam(p))
			return "sam";
		if(Model.isTorch(p))
			return "torch";
		if(p.toString().matches("(?i).*\\.(json|ya?ml)"))
			try {
				String t = Files.readString(p);
				if(t.matches("(?s).*\\.(pt|pth|torchscript)\\b.*") && !t.contains(".onnx"))
					return "torch";
			} catch(IOException e) {
				// as ONNX
			}
		return "onnx";
	}

	private void fillList() {
		if(list == null || shell.isDisposed())
			return;
		String q = search.getText().strip().toLowerCase(Locale.ROOT);
		int f = filter.getSelectionIndex();
		List<ModelList.Row> shown = new ArrayList<>();
		for(ModelList.Row r : rows) {
			if(f == 1 && !r.there() || f == 2 && r.there())
				continue;
			String text = (r.name + " " + r.description + " " + ModelStore.typeTitle(r.type) + " " + (r.entry != null ? r.entry.id() + " " + r.entry.store() : "added")).toLowerCase(Locale.ROOT);
			if(q.isEmpty() || text.contains(q))
				shown.add(r);
		}
		Map<String, String> notes = new LinkedHashMap<>();
		if(!onnx)
			for(String t : List.of("sam", "sam-video", "onnx", "example"))
				notes.put(t, "ONNX Runtime is not installed yet: Plugins > AI Models > Setup > ONNX Runtime...");
		if(!torch)
			notes.put("torch", "PyTorch is not installed yet: Plugins > AI Models > Setup > PyTorch...");
		list.show(shown, notes, rows.isEmpty() ? "No models: add a store (Stores...) or a model of your own (Add Model...)." : "No model matches.");
		updateStatus(null);
	}

	private void updateStatus(String text) {
		if(text == null) {
			long down = rows.stream().filter(r -> r.entry != null && r.state == ModelStore.State.DOWNLOADED).count();
			long added = rows.stream().filter(r -> r.entry == null).count();
			long problems = stores.stream().filter(s -> s.problem() != null).count();
			text = rows.size() + " models, " + down + " downloaded" + (added > 0 ? ", " + added + " added by you" : "")
					+ (problems > 0 ? "; " + problems + (problems == 1 ? " store has" : " stores have") + " problems (see the overview)" : "");
		}
		statusLabel.setText(text);
	}

	private void setBusy(boolean value, String text) {
		busy = value;
		list.setEnabled(!value);
		for(Button b : new Button[]{refreshButton, addButton, folderButton, storesButton})
			b.setEnabled(!value);
		if(text != null)
			statusLabel.setText(text);
	}

	private void ui(Runnable r) {
		Display d = Display.getDefault();
		d.asyncExec(() -> {
			if(!shell.isDisposed())
				r.run();
		});
	}

	/* ---- details ---- */

	@Override
	public void selected(ModelList.Row row) {
		if(details == null || details.control().isDisposed())
			return;
		details.show(row == null ? overview() : details(row));
	}

	private String overview() {
		StringBuilder b = new StringBuilder("# Model stores\n");
		for(ModelStore.Store s : stores) {
			b.append("\n").append(s.name()).append(s.builtIn() ? " (built in)" : ": " + s.origin()).append(": ").append(s.entries().size()).append(s.entries().size() == 1 ? " model" : " models");
			if(!s.description().isEmpty())
				b.append("\n  ").append(s.description());
			if(s.problem() != null)
				b.append("\n  Problem: ").append(s.problem());
		}
		b.append("\n\nThe downloaded models are in ").append(ModelStore.root()).append(". Each file is checked with its size and SHA-256 checksum.");
		b.append("\nThe dialogs offer the models that are ready by their names. Select a model for its details.");
		return b.toString();
	}

	private static String details(ModelList.Row row) {
		StringBuilder b = new StringBuilder("# ").append(row.name).append('\n');
		ModelStore.Entry e = row.entry;
		if(e == null) {
			b.append(ModelStore.typeTitle(row.type)).append("  \u00b7  added by you\n\n");
			b.append("File: ").append(row.path).append('\n');
			b.append("\nType: ").append(ModelStore.typeTitle(row.type)).append(" (").append(AI_Model.kind(row.path)).append(')');
			b.append("\nUse it in: ").append(ModelStore.usedIn(row.type));
			b.append("\nRemove takes it from the list of the dialogs; the files stay.");
			if(Model.isModel(row.path) && !Files.exists(row.path.resolveSibling(base(row.path) + ".json")))
				b.append("\nWithout a description (.json) the model is described at the first run (or with Plugins > AI Models > Setup > Describe AI Model...).");
			return b.toString();
		}
		// the line under the headline: type, where it comes from (linked), licence
		b.append(ModelStore.typeTitle(e.type()));
		String site = site(e.homepage());
		if(site != null)
			b.append("  \u00b7  [").append(site).append("](").append(e.homepage()).append(')');
		if(!e.licence().isEmpty())
			b.append("  \u00b7  ").append(e.licence());
		b.append("\n\n");
		if(!e.description().isEmpty())
			b.append(e.description()).append('\n');
		b.append("\nType: ").append(ModelStore.typeTitle(e.type()));
		b.append("\nStatus: ").append(switch(row.state) {
			case DOWNLOADED -> "downloaded, in the list of the dialogs as " + Models.name(e.modelPath().toAbsolutePath().normalize());
			case INCOMPLETE -> "incomplete: download it again for the missing files";
			default -> "not downloaded" + (e.sizesKnown() ? " (" + ModelStore.mb(e.size()) + ")" : "");
		});
		b.append("\nUse it in: ").append(ModelStore.usedIn(e.type()));
		if(!e.licence().isEmpty())
			b.append("\nLicence: ").append(e.licence());
		if(!e.homepage().isEmpty())
			b.append("\nHomepage: ").append(e.homepage());
		b.append("\nStore: ").append(e.store()).append(e.origin().equals(ModelStore.BUILT_IN) ? " (built in)" : e.origin().equals(ModelZoo.ORIGIN) ? " (the model zoo; not every model was tested with this plugin)" : " (" + e.origin() + ")");
		b.append("\nFrom: ").append(e.host());
		b.append("\nFolder: ").append(e.dir());
		if(!e.model().isEmpty())
			b.append("\nModel: ").append(e.model());
		if(!e.sample().isEmpty())
			b.append("\nSample image: ").append(e.sample());
		b.append("\nFiles: ");
		for(int i = 0; i < e.files().size(); i++)
			b.append(i == 0 ? "" : ", ").append(e.files().get(i).path()).append(e.files().get(i).size() < 0 ? "" : " (" + ModelStore.mb(e.files().get(i).size()) + ")");
		return b.toString();
	}

	/* The name of the site of a homepage: bioimage.io, Hugging Face, GitHub ..., null without a homepage */
	static String site(String homepage) {
		if(homepage == null || homepage.isBlank())
			return null;
		String host;
		try {
			host = java.net.URI.create(homepage.strip()).getHost();
		} catch(IllegalArgumentException e) {
			return null;
		}
		if(host == null)
			return null;
		host = host.toLowerCase(Locale.ROOT).replaceFirst("^www\\.", "");
		return switch(host) {
			case "bioimage.io" -> "bioimage.io";
			case "huggingface.co" -> "Hugging Face";
			case "github.com", "raw.githubusercontent.com" -> "GitHub";
			case "gitlab.com" -> "GitLab";
			case "codeberg.org" -> "Codeberg";
			case "zenodo.org" -> "Zenodo";
			default -> host;
		};
	}

	private static String base(Path p) {
		String n = p.getFileName().toString();
		int dot = n.lastIndexOf('.');
		return dot > 0 ? n.substring(0, dot) : n;
	}

	/* ---- actions ---- */

	@Override
	public void download(ModelList.Row row) {
		if(busy || row.entry == null)
			return;
		if(row.entry.sizesKnown()) {
			download(row, row.entry);
			return;
		}
		// bioimage.io: the sizes of the files first
		setBusy(true, "Reading the files of " + row.name + "...");
		worker.submit(() -> {
			try {
				ModelStore.Entry e = ModelZoo.resolve(row.entry);
				ui(() -> {
					setBusy(false, null);
					updateStatus(null);
					download(row, e);
				});
			} catch(IOException | RuntimeException x) {
				String text = x.getMessage();
				ui(() -> {
					setBusy(false, null);
					updateStatus(null);
					error("The files of " + row.name + " cannot be read:\n" + text);
				});
			} catch(InterruptedException x) {
				// closed
			}
		});
	}

	private void download(ModelList.Row row, ModelStore.Entry e) {
		List<String> unchecked = new ArrayList<>();
		for(ModelStore.File f : e.files())
			if(f.sha256() == null)
				unchecked.add(f.path());
		if(!Dialogs.ask(shell, "Download", "Download " + e.name() + " (" + ModelStore.mb(e.size()) + ", " + e.files().size() + (e.files().size() == 1 ? " file" : " files") + ")?\n\nFrom: " + e.host()
				+ (e.licence().isEmpty() ? "" : "\nLicence: " + e.licence()) + "\nTo: " + e.dir() + "\n\n"
				+ (unchecked.isEmpty() ? "Each file is checked with its size and SHA-256 checksum."
						: "The files are checked with their size and SHA-256 checksum; " + String.join(", ", unchecked) + " only with the size (the store gives no checksum).")
				+ (e.origin().equals(ModelStore.BUILT_IN) ? "" : "\nThe model is offered by the store " + e.store() + (e.origin().equals(ModelZoo.ORIGIN) ? "." : " (" + e.origin() + ").")), "Download"))
			return;
		cancel.set(false);
		row.progress = "0 %";
		list.status(row);
		setBusy(true, "Downloading " + e.name() + "...");
		progress.setSelection(0);
		progress.setVisible(true);
		cancelButton.setVisible(true);
		long t0 = System.nanoTime();
		int[] last = {-1};
		worker.submit(() -> {
			String message;
			try {
				Path dir = ModelStore.download(e, p -> {
					int permille = (int)Math.round(p * 1000);
					if(permille != last[0]) {
						last[0] = permille;
						ui(() -> {
							progress.setSelection(permille);
							row.progress = permille / 10 + " %";
							list.status(row);
							statusLabel.setText("Downloading " + e.name() + ": " + Math.round(p * e.size() / 1e6) + " of " + Math.round(e.size() / 1e6) + " MB");
						});
					}
					return !cancel.get();
				});
				if(dir == null)
					message = "Download cancelled: " + e.name() + " (the files loaded so far are kept)";
				else {
					Models.use(e.modelPath());
					message = e.name() + " downloaded in " + IJ.d2s((System.nanoTime() - t0) / 1e9, 1) + " s and added to the dialogs";
					IJ.log("AI models: " + e.name() + " in " + e.dir() + (e.licence().isEmpty() ? "" : "\n  Licence: " + e.licence()) + (e.homepage().isEmpty() ? "" : ", " + e.homepage()));
				}
			} catch(IOException | RuntimeException x) {
				message = null;
				String text = x.getMessage();
				ui(() -> error("The download of " + e.name() + " failed:\n" + text));
			} catch(InterruptedException x) {
				return;
			}
			row.state = ModelStore.state(e);
			String done = message;
			ui(() -> {
				row.progress = null;
				progress.setVisible(false);
				cancelButton.setVisible(false);
				setBusy(false, null);
				fillList();
				if(done != null)
					updateStatus(done);
			});
		});
	}

	@Override
	public void remove(ModelList.Row row) {
		if(busy)
			return;
		if(row.entry == null) {
			Models.remove(row.path);
			rows = rows(stores);
			fillList();
			updateStatus(row.name + " removed from the list (the files stay)");
			return;
		}
		ModelStore.Entry e = row.entry;
		if(!Dialogs.ask(shell, "Delete", "Delete the downloaded files of " + e.name() + (e.sizesKnown() ? " (" + ModelStore.mb(e.size()) + ")" : "") + "?\n\n" + e.dir() + "\n\nOnly the files of the store are deleted. They can be downloaded again.", "Delete"))
			return;
		try {
			ModelStore.delete(e);
			Models.remove(e.modelPath());
		} catch(IOException x) {
			error("Not all files could be deleted (one may be in use):\n" + x.getMessage());
		}
		row.state = ModelStore.state(e);
		fillList();
		updateStatus(e.name() + ": files deleted");
	}

	@Override
	public void sample(ModelList.Row row) {
		Path p = row.entry.dir().resolve(row.entry.sample());
		new Thread(() -> IJ.open(p.toString()), "AI Models: sample").start();
	}

	private void addFile() {
		FileDialog d = new FileDialog(shell, SWT.OPEN);
		d.setText("Add a model");
		d.setFilterExtensions(new String[]{"*.onnx;*.pt;*.pth;*.torchscript;*.json;*.yaml;*.yml", "*.*"});
		d.setFilterNames(new String[]{"Models and descriptions (*.onnx, *.pt, *.json, *.yaml)", "All files"});
		String s = d.open();
		if(s != null)
			add(Path.of(s));
	}

	private void addFolder() {
		DirectoryDialog d = new DirectoryDialog(shell);
		d.setText("Add the folder of a Segment Anything model");
		d.setMessage("The folder with the encoder and the decoder (.onnx)");
		String s = d.open();
		if(s != null)
			add(Path.of(s));
	}

	private void add(Path p) {
		try {
			Model_Manager.check(p);
		} catch(IOException x) {
			error(x.getMessage());
			return;
		}
		Models.use(p);
		rows = rows(stores);
		fillList();
		updateStatus(Models.name(p.toAbsolutePath().normalize()) + " added to the list");
	}

	private void editStores() {
		if(StoresDialog.open(shell, icons))
			refresh();
	}

	private void openFolder() {
		try {
			Files.createDirectories(ModelStore.root());
		} catch(IOException x) {
			// shown as it is
		}
		Program.launch(ModelStore.root().toString());
	}

	private void error(String text) {
		Dialogs.error(shell, "AI Models", text);
	}

	/* ---- the libraries ---- */

	static boolean onnxInstalled() {
		String path = Prefs.get("ai.library", "");
		try {
			return !path.isEmpty() && Files.isRegularFile(Path.of(path)) || RuntimeInstaller.find(RuntimeInstaller.folder()) != null;
		} catch(IOException | RuntimeException e) {
			return false;
		}
	}

	static boolean torchInstalled() {
		try {
			return TorchInstaller.isInstalled();
		} catch(IOException | RuntimeException e) {
			return false;
		}
	}
}
