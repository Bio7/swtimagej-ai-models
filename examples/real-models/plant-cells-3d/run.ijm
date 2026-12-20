// Cells of a plant in a stack, from their walls
// Open this file in SWTImageJ (File > Open...) and run it (Macros > Run Macro). See README.md.

dir = folder("cells.tif");
open(dir + "cells.tif");
run("Run AI Model...", "model=[" + dir + "bioimageio.yaml] device=CPU threshold=0 image overlay table");

// The folder of this macro; it is asked for if the macro is started from somewhere else
function folder(image) {
	path = getInfo("macro.filepath");
	if (lengthOf(path) > 4) {
		dir = File.getParent(path) + File.separator;
		if (File.exists(dir + image)) return dir;
	}
	return getDirectory("The folder with " + image);
}
