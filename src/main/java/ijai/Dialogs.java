package ijai;

import org.eclipse.swt.SWT;
import org.eclipse.swt.layout.GridData;
import org.eclipse.swt.layout.GridLayout;
import org.eclipse.swt.widgets.Button;
import org.eclipse.swt.widgets.Composite;
import org.eclipse.swt.widgets.Display;
import org.eclipse.swt.widgets.Label;
import org.eclipse.swt.widgets.Shell;
import org.eclipse.swt.widgets.Text;

/**
 * Message and question dialogs (from the Plugin Manager). Unlike a native message box the text can be scrolled and copied (long file
 * lists, error messages with URLs).
 */
final class Dialogs {

	/** Shell data key: the kind of dialog ("question", "error", "info"). */
	static final String KIND = "ijai.models.dialog";

	private Dialogs() {
	}

	static boolean ask(Shell parent, String title, String message, String yes) {

		return open(parent, title, message, "question", SWT.ICON_QUESTION, yes, "Cancel");
	}

	static void error(Shell parent, String title, String message) {

		open(parent, title, message, "error", SWT.ICON_ERROR, "OK", null);
	}

	static void info(Shell parent, String title, String message) {

		open(parent, title, message, "info", SWT.ICON_INFORMATION, "OK", null);
	}

	/** Returns true if the first button was pressed. Call on the UI thread. */
	private static boolean open(Shell parent, String title, String message, String kind, int icon, String yes, String no) {

		Shell dialog = new Shell(parent, SWT.DIALOG_TRIM | SWT.APPLICATION_MODAL | SWT.RESIZE);
		dialog.setData(KIND, kind);
		dialog.setText(title);
		dialog.setLayout(new GridLayout(2, false));
		Label image = new Label(dialog, SWT.NONE);
		image.setImage(dialog.getDisplay().getSystemImage(icon));
		image.setLayoutData(new GridData(SWT.CENTER, SWT.TOP, false, false));
		Text text = new Text(dialog, SWT.MULTI | SWT.READ_ONLY | SWT.WRAP | SWT.V_SCROLL);
		text.setText(message);
		text.setBackground(dialog.getBackground());
		GridData td = new GridData(SWT.FILL, SWT.FILL, true, true);
		td.widthHint = 520;
		int lines = Math.min(18, Math.max(3, message.split("\n", -1).length + message.length() / 90));
		td.heightHint = lines * text.getLineHeight();
		text.setLayoutData(td);
		Composite buttons = new Composite(dialog, SWT.NONE);
		buttons.setLayoutData(new GridData(SWT.RIGHT, SWT.CENTER, false, false, 2, 1));
		buttons.setLayout(new GridLayout(no == null ? 1 : 2, true));
		boolean[] result = {false};
		Button first = new Button(buttons, SWT.PUSH);
		first.setText(yes);
		first.setLayoutData(new GridData(SWT.FILL, SWT.CENTER, true, false));
		first.addListener(SWT.Selection, e -> {
			result[0] = true;
			dialog.close();
		});
		if(no != null) {
			Button second = new Button(buttons, SWT.PUSH);
			second.setText(no);
			second.setLayoutData(new GridData(SWT.FILL, SWT.CENTER, true, false));
			second.addListener(SWT.Selection, e -> dialog.close());
		}
		dialog.setDefaultButton(first);
		dialog.pack();
		org.eclipse.swt.graphics.Rectangle p = parent.getBounds();
		org.eclipse.swt.graphics.Point size = dialog.getSize();
		dialog.setLocation(p.x + (p.width - size.x) / 2, p.y + (p.height - size.y) / 3);
		dialog.open();
		first.setFocus();
		Display display = dialog.getDisplay();
		while(!dialog.isDisposed()) {
			if(!display.readAndDispatch())
				display.sleep();
		}
		return result[0];
	}
}
