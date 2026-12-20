// Nuclei in a fluorescence image
// Open this file in SWTImageJ (File > Open...) and run it (Macros > Run Macro). See README.md.

dir = folder("nuclei.tif");
open(dir + "nuclei.tif");
run("Run AI Model...", "model=[" + dir + "2d_versatile_fluo.onnx] device=CPU threshold=0 image overlay table");

// The folder of this macro; it is asked for if the macro is started from somewhere else
function folder(image) {
	path = getInfo("macro.filepath");
	if (lengthOf(path) > 4) {
		dir = File.getParent(path) + File.separator;
		if (File.exists(dir + image)) return dir;
	}
	return getDirectory("The folder with " + image);
}
