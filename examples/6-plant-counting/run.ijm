// Counts plants and flowers in a field
// Open this file in SWTImageJ (File > Open...) and run it (Macros > Run Macro). See README.md.

dir = folder("field.tif");
open(dir + "field.tif");
run("Run AI Model...", "model=[" + dir + "plants.json] device=CPU threshold=0 overlay table");

// The folder of this macro; it is asked for if the macro is started from somewhere else
function folder(image) {
	path = getInfo("macro.filepath");
	if (lengthOf(path) > 4) {
		dir = File.getParent(path) + File.separator;
		if (File.exists(dir + image)) return dir;
	}
	return getDirectory("The folder with " + image);
}
