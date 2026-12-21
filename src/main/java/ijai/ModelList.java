package ijai;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

import org.eclipse.swt.SWT;
import org.eclipse.swt.custom.ScrolledComposite;
import org.eclipse.swt.graphics.Color;
import org.eclipse.swt.graphics.Font;
import org.eclipse.swt.graphics.FontData;
import org.eclipse.swt.graphics.RGB;
import org.eclipse.swt.layout.GridData;
import org.eclipse.swt.layout.GridLayout;
import org.eclipse.swt.layout.RowLayout;
import org.eclipse.swt.widgets.Button;
import org.eclipse.swt.widgets.Composite;
import org.eclipse.swt.widgets.Control;
import org.eclipse.swt.widgets.Display;
import org.eclipse.swt.widgets.Label;
import org.eclipse.swt.widgets.Listener;

/*
 * The models as a list in sections by type (as the list of the Plugin Manager): per row an icon of the type (grey
 * if not downloaded), the name with the size and the state, a description, and round buttons (download, sample
 * image, remove, details).
 */
final class ModelList {

	/* Widget data keys (also for tests) */
	static final String ROW_KEY = "ijai.models.row", ACTION_KEY = "ijai.models.action";

	/* A model of a store, or one the user added (entry null) */
	static final class Row {

		final ModelStore.Entry entry;
		final Path path;
		final String type, name, description;
		ModelStore.State state;
		boolean listed;
		String progress; // while downloading: "34 %"

		Row(ModelStore.Entry e) {
			entry = e;
			path = e.modelPath();
			type = e.type();
			name = e.name();
			description = e.description();
		}

		Row(Path p, String type, String name, String description) {
			entry = null;
			path = p;
			this.type = type;
			this.name = name;
			this.description = description;
		}

		boolean there() {
			return entry == null || state == ModelStore.State.DOWNLOADED;
		}

		String key() {
			return entry != null ? "store:" + entry.id() : "file:" + path;
		}

		String summary() {
			return name + " | " + type + " | " + (entry == null ? "added" : state) + (progress != null ? " " + progress : "");
		}
	}

	interface Actions {

		void download(Row row);

		void remove(Row row);

		void sample(Row row);

		void selected(Row row);
	}

	private final ScrolledComposite scroll;
	private final Composite content;
	private final Icons icons;
	private final Actions actions;
	private final Font bold;
	private final Color background, alternate, selection, header, line, muted, green, orange;
	private final Map<String, Composite> rowWidgets = new LinkedHashMap<>();
	private final Map<String, Label> statusLabels = new LinkedHashMap<>();
	private final List<Button> actionButtons = new ArrayList<>();
	private final Set<String> collapsed = new HashSet<>();
	private Map<String, List<Row>> groups = new LinkedHashMap<>();
	private Row selected;
	private boolean enabled = true;

	ModelList(Composite parent, Icons icons, Actions actions) {
		this.icons = icons;
		this.actions = actions;
		Display display = parent.getDisplay();
		background = display.getSystemColor(SWT.COLOR_LIST_BACKGROUND);
		RGB bg = background.getRGB();
		RGB fg = display.getSystemColor(SWT.COLOR_LIST_FOREGROUND).getRGB();
		boolean dark = brightness(bg) < 128;
		alternate = new Color(mix(bg, fg, 0.03));
		header = new Color(mix(bg, fg, 0.07));
		line = new Color(mix(bg, fg, 0.14));
		muted = new Color(mix(bg, fg, 0.55));
		selection = new Color(mix(bg, display.getSystemColor(SWT.COLOR_LIST_SELECTION).getRGB(), dark ? 0.45 : 0.18));
		green = new Color(dark ? new RGB(0x6C, 0xC6, 0x7D) : new RGB(0x23, 0x80, 0x36));
		orange = new Color(dark ? new RGB(0xF0, 0xA8, 0x4B) : new RGB(0xB8, 0x62, 0x00));
		FontData[] fd = parent.getFont().getFontData();
		for(FontData f : fd)
			f.setStyle(SWT.BOLD);
		bold = new Font(display, fd);
		scroll = new ScrolledComposite(parent, SWT.V_SCROLL | SWT.BORDER);
		scroll.setExpandHorizontal(true);
		scroll.setExpandVertical(true);
		scroll.getVerticalBar().setIncrement(24);
		content = new Composite(scroll, SWT.NONE);
		content.setBackground(background);
		content.setBackgroundMode(SWT.INHERIT_FORCE);
		GridLayout layout = new GridLayout(1, false);
		layout.marginWidth = layout.marginHeight = 0;
		layout.verticalSpacing = 0;
		content.setLayout(layout);
		scroll.setContent(content);
		scroll.addListener(SWT.Resize, e -> updateSize());
		scroll.addDisposeListener(e -> bold.dispose());
	}

	Control control() {
		return scroll;
	}

	/* Shows the rows (already filtered) in the sections of their types; notes: a line under a section title */
	void show(List<Row> rows, Map<String, String> notes, String emptyText) {
		groups = new LinkedHashMap<>();
		for(String t : ModelStore.TYPES)
			for(Row row : rows)
				if(row.type.equals(t))
					groups.computeIfAbsent(t, k -> new ArrayList<>()).add(row);
		rebuild(notes, emptyText);
	}

	void setEnabled(boolean value) {
		enabled = value;
		for(Button b : actionButtons)
			if(!b.isDisposed())
				b.setEnabled(value && !Boolean.FALSE.equals(b.getData("possible")));
	}

	Row selected() {
		return selected;
	}

	/* The state text of a row, without building the list again (for the progress of a download) */
	void status(Row row) {
		Label l = statusLabels.get(row.key());
		if(l != null && !l.isDisposed()) {
			l.setText(statusText(row));
			l.setForeground(color(row));
			l.getParent().layout(true);
		}
	}

	private Map<String, String> notes = Map.of();
	private String emptyText = "";

	private void rebuild(Map<String, String> notes, String emptyText) {
		this.notes = notes;
		this.emptyText = emptyText;
		String selectedKey = selected != null ? selected.key() : null;
		selected = null;
		content.setRedraw(false);
		for(Control c : content.getChildren())
			c.dispose();
		rowWidgets.clear();
		statusLabels.clear();
		actionButtons.clear();
		if(groups.isEmpty()) {
			Label empty = new Label(content, SWT.CENTER | SWT.WRAP);
			empty.setText(emptyText);
			empty.setForeground(muted);
			GridData gd = new GridData(SWT.FILL, SWT.TOP, true, false);
			gd.verticalIndent = 40;
			empty.setLayoutData(gd);
		}
		for(Map.Entry<String, List<Row>> group : groups.entrySet()) {
			heading(group.getKey(), group.getValue());
			if(collapsed.contains(group.getKey()))
				continue;
			int index = 0;
			for(Row row : group.getValue()) {
				createRow(row, index++);
				if(row.key().equals(selectedKey))
					selected = row;
			}
		}
		paintSelection();
		content.setRedraw(true);
		updateSize();
		actions.selected(selected);
	}

	private void heading(String type, List<Row> rows) {
		Composite h = new Composite(content, SWT.NONE);
		h.setLayoutData(new GridData(SWT.FILL, SWT.CENTER, true, false));
		h.setBackground(header);
		GridLayout layout = new GridLayout(3, false);
		layout.marginWidth = 10;
		layout.marginHeight = 5;
		h.setLayout(layout);
		Label icon = new Label(h, SWT.NONE);
		icon.setImage(icons.get("model-" + type + "-16"));
		Label name = new Label(h, SWT.NONE);
		name.setText((collapsed.contains(type) ? "\u25b8  " : "\u25be  ") + ModelStore.typeTitle(type));
		name.setFont(bold);
		long there = rows.stream().filter(Row::there).count();
		Label number = new Label(h, SWT.NONE);
		number.setText(rows.size() + (rows.size() == 1 ? " model" : " models") + (there > 0 ? ", " + there + " ready" : ""));
		number.setForeground(muted);
		number.setLayoutData(new GridData(SWT.END, SWT.CENTER, true, false));
		h.addPaintListener(e -> {
			e.gc.setForeground(line);
			e.gc.drawLine(0, h.getSize().y - 1, h.getSize().x, h.getSize().y - 1);
		});
		Listener toggle = e -> {
			if(!collapsed.remove(type))
				collapsed.add(type);
			rebuild(notes, emptyText);
		};
		for(Control c : new Control[]{h, icon, name, number}) {
			c.addListener(SWT.MouseUp, toggle);
			c.setCursor(h.getDisplay().getSystemCursor(SWT.CURSOR_HAND));
		}
		h.setToolTipText("Click to show or hide these models");
		String note = notes.get(type);
		if(note != null && !collapsed.contains(type)) {
			Label n = new Label(content, SWT.WRAP);
			n.setText(note);
			n.setForeground(muted);
			GridData gd = new GridData(SWT.FILL, SWT.CENTER, true, false);
			gd.horizontalIndent = 12;
			gd.widthHint = 200;
			n.setLayoutData(gd);
		}
	}

	private void createRow(Row row, int index) {
		Composite c = new Composite(content, SWT.NONE);
		c.setData(ROW_KEY, row.summary());
		c.setLayoutData(new GridData(SWT.FILL, SWT.CENTER, true, false));
		c.setBackground(index % 2 == 0 ? background : alternate);
		c.setData("background", c.getBackground());
		GridLayout layout = new GridLayout(3, false);
		layout.marginWidth = 12;
		layout.marginHeight = 7;
		layout.horizontalSpacing = 12;
		c.setLayout(layout);
		c.addPaintListener(e -> {
			e.gc.setForeground(line);
			e.gc.drawLine(0, c.getSize().y - 1, c.getSize().x, c.getSize().y - 1);
		});
		Label icon = new Label(c, SWT.NONE);
		icon.setImage(icons.get("model-" + row.type + (row.there() ? "" : "-off")));
		icon.setLayoutData(new GridData(SWT.CENTER, SWT.CENTER, false, false));
		Composite text = new Composite(c, SWT.NONE);
		text.setLayoutData(new GridData(SWT.FILL, SWT.CENTER, true, false));
		GridLayout tl = new GridLayout(1, false);
		tl.marginWidth = tl.marginHeight = 0;
		tl.verticalSpacing = 2;
		text.setLayout(tl);
		Composite title = new Composite(text, SWT.NONE);
		GridLayout ll = new GridLayout(3, false);
		ll.marginWidth = ll.marginHeight = 0;
		ll.horizontalSpacing = 8;
		title.setLayout(ll);
		Label name = new Label(title, SWT.NONE);
		name.setText(row.name);
		name.setFont(bold);
		Label size = new Label(title, SWT.NONE);
		size.setText(row.entry != null && row.entry.sizesKnown() ? ModelStore.mb(row.entry.size()) : "");
		size.setForeground(muted);
		Label status = new Label(title, SWT.NONE);
		status.setText(statusText(row));
		status.setForeground(color(row));
		statusLabels.put(row.key(), status);
		Label description = new Label(text, SWT.NONE);
		String d = row.description != null ? row.description : "";
		description.setText(firstSentence(d));
		description.setToolTipText(d.isEmpty() ? null : wrap(d, 70));
		description.setForeground(muted);
		GridData dd = new GridData(SWT.FILL, SWT.CENTER, true, false);
		dd.widthHint = 120; // grows with the window, never forces it wider
		description.setLayoutData(dd);
		Composite buttons = new Composite(c, SWT.NONE);
		buttons.setLayoutData(new GridData(SWT.END, SWT.CENTER, false, false));
		RowLayout bl = new RowLayout(SWT.HORIZONTAL);
		bl.marginWidth = bl.marginHeight = 0;
		bl.marginLeft = bl.marginRight = bl.marginTop = bl.marginBottom = 0;
		bl.spacing = 4;
		bl.center = true;
		buttons.setLayout(bl);
		if(row.entry != null && row.state != ModelStore.State.DOWNLOADED)
			action(buttons, row, "download", (row.state == ModelStore.State.INCOMPLETE ? "Complete the download of " : "Download ") + row.name + " (" + (row.entry.sizesKnown() ? ModelStore.mb(row.entry.size()) + " " : "") + "from " + row.entry.host() + ")", row.progress == null,
					() -> actions.download(row));
		if(row.entry != null && !row.entry.sample().isEmpty() && row.state == ModelStore.State.DOWNLOADED)
			action(buttons, row, "sample", "Open the sample image " + row.entry.sample(), true, () -> actions.sample(row));
		if(row.entry == null || row.state != ModelStore.State.NOT_DOWNLOADED)
			action(buttons, row, "remove", row.entry == null ? "Remove " + row.name + " from the list (the files stay)" : "Delete the downloaded files of " + row.name, row.progress == null,
					() -> actions.remove(row));
		action(buttons, row, "info", "Details", true, () -> select(row));
		Listener select = e -> select(row);
		for(Control part : new Control[]{c, icon, text, title, name, size, status, description, buttons})
			part.addListener(SWT.MouseDown, select);
		rowWidgets.put(row.key(), c);
	}

	private void action(Composite parent, Row row, String kind, String tooltip, boolean possible, Runnable run) {
		Button b = new Button(parent, SWT.PUSH | SWT.FLAT);
		if(icons.get(kind) != null)
			b.setImage(icons.get(kind));
		else // SWT without SVG support
			b.setText(Character.toUpperCase(kind.charAt(0)) + kind.substring(1));
		b.setToolTipText(tooltip == null ? null : ModelList.wrap(tooltip, 70));
		b.setData(ACTION_KEY, kind);
		b.setData("possible", possible);
		b.setEnabled(enabled && possible);
		b.addListener(SWT.Selection, e -> {
			select(row);
			run.run();
		});
		actionButtons.add(b);
	}

	private static String statusText(Row row) {
		if(row.progress != null)
			return "downloading " + row.progress;
		if(row.entry == null)
			return "added by you";
		return switch(row.state) {
			case DOWNLOADED -> "downloaded";
			case INCOMPLETE -> "incomplete";
			default -> "";
		};
	}

	private Color color(Row row) {
		return row.progress != null || row.state == ModelStore.State.INCOMPLETE ? orange : row.there() ? green : muted;
	}

	private static String firstSentence(String s) {
		int dot = s.indexOf(". ");
		return dot > 0 && dot < 140 ? s.substring(0, dot + 1) : s;
	}

	void select(Row row) {
		selected = row;
		paintSelection();
		actions.selected(row);
	}

	private void paintSelection() {
		for(Map.Entry<String, Composite> e : rowWidgets.entrySet()) {
			Composite c = e.getValue();
			c.setBackground(selected != null && e.getKey().equals(selected.key()) ? selection : (Color)c.getData("background"));
		}
	}

	private void updateSize() {
		if(scroll.isDisposed())
			return;
		int width = scroll.getClientArea().width;
		scroll.setMinSize(content.computeSize(width, SWT.DEFAULT));
		content.layout(true, true);
	}

	private static RGB mix(RGB a, RGB b, double t) {
		return new RGB((int)Math.round(a.red + (b.red - a.red) * t), (int)Math.round(a.green + (b.green - a.green) * t), (int)Math.round(a.blue + (b.blue - a.blue) * t));
	}

	private static int brightness(RGB c) {
		return (c.red * 299 + c.green * 587 + c.blue * 114) / 1000;
	}

	/* Line breaks for a tooltip: the native tooltip shows a long text in one line, as wide as the screen */
	static String wrap(String text, int width) {
		StringBuilder b = new StringBuilder();
		for(String paragraph : text.strip().split("\\R")) {
			if(b.length() > 0)
				b.append('\n');
			int line = 0;
			for(String word : paragraph.strip().split("\\s+")) {
				if(word.isEmpty())
					continue;
				if(line > 0 && line + 1 + word.length() > width) {
					b.append('\n');
					line = 0;
				} else if(line > 0) {
					b.append(' ');
					line++;
				}
				b.append(word);
				line += word.length();
			}
		}
		return b.toString();
	}
}
