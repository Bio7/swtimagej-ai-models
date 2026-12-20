// Nuclei in a stack, with StarDist 3D
// Open this file in SWTImageJ (File > Open...) and run it (Macros > Run Macro). See README.md.

dir = folder("nuclei.tif");
open(dir + "nuclei.tif");
run("Run AI Model...", "model=[" + dir + "nuclei3d.json] device=CPU threshold=0 image overlay table");
selectImage("nuclei.tif");
setSlice(17);

// The folder of this macro; it is asked for if the macro is started from somewhere else
function folder(image) {
	path = getInfo("macro.filepath");
	if (lengthOf(path) > 4) {
		dir = File.getParent(path) + File.separator;
		if (File.exists(dir + image)) return dir;
	}
	return getDirectory("The folder with " + image);
}
