package ijai;

import java.io.IOException;
import java.io.InputStream;
import java.util.HashMap;
import java.util.Map;

import org.eclipse.swt.SWTException;
import org.eclipse.swt.graphics.Image;
import org.eclipse.swt.widgets.Display;

/**
 * The icons of the model manager (from the Plugin Manager): SVG files in this package's "icons" folder. SWT rasterizes them for each
 * screen zoom (100%, 125%, 150%, 200%, ...), so they are sharp everywhere. Disposed with the window.
 * <p>
 * Without SVG support in SWT (the org.eclipse.swt.svg fragment) {@link #get} returns null and the
 * window uses text instead.
 */
final class Icons {

	private final Display display;
	private final Map<String, Image> images = new HashMap<>();

	Icons(Display display) {
		this.display = display;
	}

	/** The icon, or null if it cannot be loaded. */
	Image get(String name) {

		if(images.containsKey(name))
			return images.get(name);
		Image image = null;
		// Relative to this package: unique, although all plugins share one class loader
		try (InputStream in = Icons.class.getResourceAsStream("icons/" + name + ".svg")) {
			if(in != null)
				image = new Image(display, in);
		} catch(IOException | SWTException | LinkageError e) {
			image = null; // no SVG support (or another version of its library)
		}
		images.put(name, image);
		return image;
	}

	void dispose() {

		for(Image image : images.values()) {
			if(image != null)
				image.dispose();
		}
		images.clear();
	}
}
