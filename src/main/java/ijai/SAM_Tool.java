package ijai;

/* Plugins > AI Models > Segment Anything Tool: a tool of the toolbar. A click on an object gives its outline as selection
   (Segment Anything); with Shift a further point of the same object, with Alt a point that is not the object.
   The key t adds the selection to the ROI Manager. A double click on the icon of the tool chooses the model. */
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

import org.eclipse.swt.SWT;
import org.eclipse.swt.events.MouseEvent;

import ij.IJ;
import ij.ImagePlus;
import ij.Prefs;
import ij.gui.GenericDialog;
import ij.gui.ImageCanvas;
import ij.gui.Roi;
import ij.plugin.tool.PlugInTool;
import ijai.core.OnnxException;
import ijai.sam.Sam;

public class SAM_Tool extends PlugInTool {

	/* One click after the other, not in the thread of the user interface */
	private static final ExecutorService worker = Executors.newSingleThreadExecutor(r -> {
		Thread t = new Thread(r, "Segment Anything Tool");
		t.setDaemon(true);
		return t;
	});

	/* The points of the current object: image, slice and x, y, object (1) or not (0) */
	private static int pointsImage, pointsSlice;
	private static final List<double[]> points = new ArrayList<>();

	@Override
	public String getToolName() {
		return "Segment Anything (click: object, Shift: another point, Alt: not the object; double click: model)";
	}

	@Override
	public String getToolIcon() {
		return "C037O11ccC0a0F5533C037T0f09S";
	}

	@Override
	public void showOptionsDialog() {
		List<String> devices = AI_Model.devices();
		java.util.Map<String, java.nio.file.Path> named = Segment_Anything.samModels();
		String[] items = AI_Model.modelItems(named, null, true);
		String current = items[0], last = Prefs.get(Segment_Anything.KEY_MODEL, "");
		for(var e : named.entrySet())
			if(e.getValue().toString().equals(last))
				current = e.getKey();
		GenericDialog gd = new GenericDialog("Segment Anything Tool");
		gd.addChoice("Model:", items, current);
		gd.addChoice("Device:", devices.toArray(new String[0]), AI_Model.device(devices));
		gd.addMessage("Click: the object, Shift-click: one more point of it, Alt-click: not the object, t: to the ROI Manager.");
		gd.showDialog();
		if(gd.wasCanceled())
			return;
		String item = gd.getNextChoice();
		Prefs.set(AI_Model.KEY_DEVICE, gd.getNextChoice());
		try {
			java.nio.file.Path model = AI_Model.chosenModel(item, named);
			if(model == null)
				return;
			Prefs.set(Segment_Anything.KEY_MODEL, model.toString());
			Models.use(model);
		} catch(ijai.core.OnnxException e) {
			ij.IJ.error("Segment Anything Tool", e.getMessage());
		}
	}

	@Override
	public void mouseDown(ImagePlus imp, MouseEvent e) {
		ImageCanvas ic = imp.getCanvas();
		if(ic == null)
			return;
		ic.calculateAspectRatio();
		int sx = (int)(e.x * ic.aspectRatioX), sy = (int)(e.y * ic.aspectRatioY);
		double x = ic.offScreenXD(sx), y = ic.offScreenYD(sy);
		boolean more = (e.stateMask & SWT.SHIFT) != 0, not = (e.stateMask & SWT.ALT) != 0;
		int slice = imp.getCurrentSlice();
		synchronized(points) {
			if(!(more || not) || pointsImage != imp.getID() || pointsSlice != slice)
				points.clear();
			if(points.isEmpty() && not)
				return; // the first point must be on the object
			pointsImage = imp.getID();
			pointsSlice = slice;
			points.add(new double[]{x, y, not ? 0 : 1});
		}
		String model = Prefs.get(Segment_Anything.KEY_MODEL, "");
		if(model.isEmpty() || !Files.exists(Path.of(model))) {
			showOptionsDialog();
			model = Prefs.get(Segment_Anything.KEY_MODEL, "");
			if(model.isEmpty())
				return;
		}
		Path file = Path.of(model);
		String device = Prefs.get(AI_Model.KEY_DEVICE, AI_Model.CPU);
		worker.submit(() -> segment(imp, file, device));
	}

	private static void segment(ImagePlus imp, Path file, String device) {
		Sam.Prompt prompt = new Sam.Prompt();
		int slice;
		synchronized(points) {
			if(points.isEmpty() || pointsImage != imp.getID())
				return;
			for(double[] p : points)
				prompt.point(p[0], p[1], p[2] > 0);
			slice = pointsSlice;
		}
		try {
			long t = System.nanoTime();
			Sam.Mask m = Segment_Anything.segment(imp, file, device, slice, prompt);
			if(m == null)
				return;
			if(!Float.isNaN(m.objectScore) && m.objectScore < 0 || m.area() == 0) {
				IJ.showStatus("Segment Anything: no object here");
				return;
			}
			Roi roi = Segment_Anything.outline(m);
			if(roi == null)
				return;
			roi.setName("SAM " + IJ.d2s(m.iou, 2));
			if(imp.getStackSize() > 1)
				roi.setPosition(slice);
			if(imp.getCurrentSlice() == slice)
				imp.setRoi(roi);
			IJ.showStatus("Segment Anything: " + m.area() + " pixels, score " + IJ.d2s(m.iou, 3) + ", " + (System.nanoTime() - t) / 1000000 + " ms (t: add to the ROI Manager)");
		} catch(OnnxException | java.io.IOException e) {
			IJ.error("Segment Anything Tool", String.valueOf(e.getMessage()));
		} catch(InterruptedException e) {
			Thread.currentThread().interrupt();
		} catch(RuntimeException e) {
			IJ.handleException(e);
		}
	}
}
