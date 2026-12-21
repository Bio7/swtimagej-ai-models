package ijai;

import java.util.ArrayList;
import java.util.List;

import org.eclipse.swt.SWT;
import org.eclipse.swt.layout.GridData;
import org.eclipse.swt.layout.GridLayout;
import org.eclipse.swt.widgets.Button;
import org.eclipse.swt.widgets.Composite;
import org.eclipse.swt.widgets.Display;
import org.eclipse.swt.widgets.FileDialog;
import org.eclipse.swt.widgets.Label;
import org.eclipse.swt.widgets.Shell;
import org.eclipse.swt.widgets.Text;

/* The model stores: the one of this plugin (can be hidden) and those of the user, as the sources of the Plugin Manager */
final class StoresDialog {

	private StoresDialog() {
	}

	/* True if something was saved. On the UI thread. */
	static boolean open(Shell parent, Icons icons) {
		Shell dialog = new Shell(parent, SWT.DIALOG_TRIM | SWT.APPLICATION_MODAL | SWT.RESIZE);
		dialog.setText("Model Stores");
		GridLayout layout = new GridLayout(1, false);
		layout.marginWidth = layout.marginHeight = 10;
		dialog.setLayout(layout);
		heading(dialog, "Offered by default");
		Button builtIn = new Button(dialog, SWT.CHECK);
		builtIn.setText("AI Models: Segment Anything, examples and models of bioimage.io (built into the plugin)");
		builtIn.setSelection(ModelStore.builtInShown());
		Button zoo = new Button(dialog, SWT.CHECK);
		zoo.setText("bioimage.io model zoo: the models that this plugin can run (the list is read once a day and with Refresh)");
		zoo.setSelection(ModelStore.zooShown());
		heading(dialog, "Your stores");
		note(dialog, "One per line: an https address or a file on this computer. A store is a JSON file that lists models with\n"
				+ "the address of their files, and the size and SHA-256 checksum of each file (see the README of the plugin):");
		Text stores = new Text(dialog, SWT.BORDER | SWT.MULTI | SWT.V_SCROLL | SWT.H_SCROLL);
		stores.setText(String.join("\n", ModelStore.userStores()));
		GridData sd = new GridData(SWT.FILL, SWT.FILL, true, true);
		sd.heightHint = 6 * stores.getLineHeight();
		sd.widthHint = 620;
		stores.setLayoutData(sd);
		note(dialog, "Example of a model in a store:\n" + "{\"name\": \"Our lab\", \"models\": [{\"id\": \"lab-nuclei\", \"name\": \"Nuclei\", \"type\": \"onnx\", \"url\": \"https://example.org/models/{path}\",\n"
				+ "  \"model\": \"nuclei.json\", \"files\": [{\"path\": \"nuclei.json\", \"size\": 605, \"sha256\": \"9d41...\"}, ...]}]}\n"
				+ "Types: sam, sam-video (with memory), onnx, torch, example. Optional: description, licence, homepage, sample (an image).");
		Composite buttons = new Composite(dialog, SWT.NONE);
		buttons.setLayoutData(new GridData(SWT.FILL, SWT.CENTER, true, false));
		GridLayout bl = new GridLayout(5, false);
		bl.marginWidth = 0;
		buttons.setLayout(bl);
		Button file = new Button(buttons, SWT.PUSH);
		file.setText("Add File...");
		file.setToolTipText("Add a store file of this computer");
		if(icons.get("folder") != null)
			file.setImage(icons.get("folder"));
		Button create = new Button(buttons, SWT.PUSH);
		create.setText("New Store...");
		create.setToolTipText(ModelList.wrap("A form for a store of your own: the models with their files, sizes and checksums; saved as JSON for a web server or a repository", 70));
		if(icons.get("sources") != null)
			create.setImage(icons.get("sources"));
		new Label(buttons, SWT.NONE).setLayoutData(new GridData(SWT.FILL, SWT.CENTER, true, false));
		Button save = new Button(buttons, SWT.PUSH);
		save.setText("Save");
		Button cancel = new Button(buttons, SWT.PUSH);
		cancel.setText("Cancel");
		int width = Math.max(save.computeSize(SWT.DEFAULT, SWT.DEFAULT).x, cancel.computeSize(SWT.DEFAULT, SWT.DEFAULT).x) + 24;
		for(Button b : new Button[]{save, cancel}) {
			GridData gd = new GridData(SWT.FILL, SWT.CENTER, false, false);
			gd.widthHint = width;
			b.setLayoutData(gd);
		}
		dialog.setDefaultButton(save);
		boolean[] saved = {false};
		create.addListener(SWT.Selection, e -> {
			if(StoreEditor.open(dialog)) {
				// the editor added the store to the preferences: show it here, and refresh the list also without Save
				List<String> now = new ArrayList<>(List.of(stores.getText().split("\\R")));
				for(String u : ModelStore.userStores())
					if(!now.contains(u))
						stores.append((stores.getText().isBlank() || stores.getText().endsWith("\n") ? "" : "\n") + u);
				saved[0] = true;
			}
		});
		file.addListener(SWT.Selection, e -> {
			FileDialog d = new FileDialog(dialog, SWT.OPEN);
			d.setFilterExtensions(new String[]{"*.json", "*.*"});
			String s = d.open();
			if(s != null)
				stores.append((stores.getText().isBlank() || stores.getText().endsWith("\n") ? "" : "\n") + s);
		});
		save.addListener(SWT.Selection, e -> {
			List<String> l = new ArrayList<>();
			for(String s : stores.getText().split("\\R"))
				if(!s.isBlank() && !l.contains(s.strip()))
					l.add(s.strip());
			ModelStore.save(builtIn.getSelection(), zoo.getSelection(), l);
			saved[0] = true;
			dialog.close();
		});
		cancel.addListener(SWT.Selection, e -> dialog.close());
		dialog.pack();
		org.eclipse.swt.graphics.Rectangle p = parent.getBounds();
		org.eclipse.swt.graphics.Point s = dialog.getSize();
		dialog.setLocation(p.x + (p.width - s.x) / 2, p.y + (p.height - s.y) / 3);
		dialog.open();
		Display display = dialog.getDisplay();
		while(!dialog.isDisposed())
			if(!display.readAndDispatch())
				display.sleep();
		return saved[0];
	}

	private static void heading(Composite parent, String text) {
		Label l = new Label(parent, SWT.NONE);
		l.setText(text);
		org.eclipse.swt.graphics.FontData[] fd = l.getFont().getFontData();
		for(org.eclipse.swt.graphics.FontData f : fd)
			f.setStyle(SWT.BOLD);
		org.eclipse.swt.graphics.Font bold = new org.eclipse.swt.graphics.Font(l.getDisplay(), fd);
		l.setFont(bold);
		l.addDisposeListener(e -> bold.dispose());
		GridData gd = new GridData(SWT.FILL, SWT.CENTER, true, false);
		gd.verticalIndent = 6;
		l.setLayoutData(gd);
	}

	private static void note(Composite parent, String text) {
		Label l = new Label(parent, SWT.WRAP);
		l.setText(text);
		l.setForeground(parent.getDisplay().getSystemColor(SWT.COLOR_WIDGET_DARK_SHADOW));
		l.setLayoutData(new GridData(SWT.FILL, SWT.CENTER, true, false));
	}
}
