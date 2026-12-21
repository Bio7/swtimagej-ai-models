package ijai;

import java.util.ArrayList;
import java.util.List;
import java.util.Vector;

import org.eclipse.swt.SWT;
import org.eclipse.swt.widgets.Button;
import org.eclipse.swt.widgets.Combo;
import org.eclipse.swt.widgets.Composite;
import org.eclipse.swt.widgets.Control;
import org.eclipse.swt.widgets.Display;
import org.eclipse.swt.widgets.Label;
import org.eclipse.swt.widgets.Text;

import ij.gui.GenericDialog;

/*
 * The fields of a GenericDialog (SWT widgets), to enable them by the task and to show what will happen.
 * All calls on the display thread (ui()). In macros the dialog has no window: the fields exist, nothing is shown.
 */
final class DialogParts {

	private DialogParts() {
	}

	static void ui(Runnable r) {
		Display d = Display.getDefault();
		if(d.getThread() == Thread.currentThread())
			r.run();
		else
			d.syncExec(r);
	}

	private static <T> T at(Vector<?> v, int i, Class<T> type) {
		if(v == null || i < 0 || i >= v.size())
			return null;
		Object o = v.elementAt(i);
		return type.isInstance(o) ? type.cast(o) : null;
	}

	static Combo choice(GenericDialog gd, int i) {
		return at(gd.getChoices(), i, Combo.class);
	}

	static Button checkbox(GenericDialog gd, int i) {
		return at(gd.getCheckboxes(), i, Button.class);
	}

	static Text string(GenericDialog gd, int i) {
		return at(gd.getStringFields(), i, Text.class);
	}

	static Text number(GenericDialog gd, int i) {
		return at(gd.getNumericFields(), i, Text.class);
	}

	/* The buttons of a group of radio buttons */
	static Button[] radios(GenericDialog gd, int i) {
		Composite c = at(gd.getRadioButtonGroups(), i, Composite.class);
		List<Button> l = new ArrayList<>();
		if(c != null)
			for(Control k : c.getChildren())
				if(k instanceof Button b && (b.getStyle() & SWT.RADIO) != 0)
					l.add(b);
		return l.toArray(new Button[0]);
	}

	static int selected(Button[] radios) {
		for(int i = 0; i < radios.length; i++)
			if(radios[i].getSelection())
				return i;
		return 0;
	}

	static void select(Button[] radios, int index) {
		for(int i = 0; i < radios.length; i++)
			radios[i].setSelection(i == index);
	}

	static void enable(boolean on, Control... cs) {
		for(Control c : cs)
			if(c != null && !c.isDisposed())
				c.setEnabled(on);
	}

	static boolean on(Button b) {
		return b != null && b.getSelection() && b.isEnabled();
	}

	static String text(Text t) {
		return t == null ? "" : t.getText();
	}

	/* The Browse button of a file or folder field: in the panel that follows the field */
	static Button browse(Text field) {
		if(field == null)
			return null;
		Control[] cs = field.getParent().getChildren();
		boolean after = false;
		for(Control c : cs) {
			if(c == field) {
				after = true;
				continue;
			}
			if(!after)
				continue;
			if(c instanceof Button b && "Browse".equals(b.getText()))
				return b;
			if(c instanceof Composite k)
				for(Control x : k.getChildren())
					if(x instanceof Button b && "Browse".equals(b.getText()))
						return b;
		}
		return null;
	}

	/* A field at least this wide (pixels), also when it is empty */
	static void width(Text t, int pixels) {
		if(t != null && t.getLayoutData() instanceof org.eclipse.swt.layout.GridData g) {
			g.widthHint = Math.max(g.widthHint, pixels);
			g.minimumWidth = Math.max(g.minimumWidth, pixels);
			t.getParent().layout(true, true);
		}
	}

	/* Calls the update when one of the fields changes */
	static void onChange(Runnable update, Control... cs) {
		for(Control c : cs) {
			if(c == null)
				continue;
			if(c instanceof Text t)
				t.addModifyListener(e -> update.run());
			else
				c.addListener(SWT.Selection, e -> update.run());
		}
	}

	static void onChange(Runnable update, Button[] cs) {
		for(Button c : cs)
			c.addListener(SWT.Selection, e -> {
				if(c.getSelection())
					update.run();
			});
	}

	/* The text of the last message of the dialog (the status line) */
	static void status(GenericDialog gd, String text) {
		Label l = gd.getMessage();
		if(l == null || l.isDisposed() || text.equals(l.getText()))
			return;
		l.setText(text);
		l.getParent().layout(true, true);
	}
}
