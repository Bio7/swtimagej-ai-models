# AI models for SWTImageJ (ONNX and TorchScript)

A plugin for [SWTImageJ](https://github.com/Bio7/SWTImageJ) that runs trained neural networks on images, stacks and
signals: it finds nuclei and cells, segments any object you point at with *Segment Anything*, follows objects through
a stack, classifies land cover in drone images, counts plants and more. Models in the [ONNX](https://onnx.ai) and
TorchScript (PyTorch) formats run without Python: the library [ONNX Runtime](https://onnxruntime.ai) is called directly
with the Foreign Function & Memory API of Java, PyTorch is an optional download.

* **Ready models in one click**: a window like the Plugin Manager lists models by type (Segment Anything, ONNX,
  PyTorch, examples) from the store of this plugin, from the [bioimage.io](https://bioimage.io) model zoo and from
  stores of your own. Each file is checked with its SHA-256.
* **Segment Anything** (SAM 2.1, SlimSAM, micro-sam): an object at a point or box, all objects of an image, or an object
  through the slices or frames of a stack; also as a tool in the toolbar that segments at a click.
* **Your own models**: any ONNX or TorchScript model with one input, with a description of bioimage.io or a short JSON
  file (a dialog writes it): classes, objects (StarDist, YOLO, RT-DETR, cells with borders), maps and signals, 2D and 3D.
* **Results as ImageJ knows them**: label and class images, overlays, the ROI Manager, tables with area, mean and
  position; whole folders of images in one run; everything recordable as a macro.

## Examples

The folder [examples](examples) has images with models and macros that run at once: nuclei in images and stacks, land
cover, a signal, plant cells and the counting of plants.

![Results of the examples](examples/preview.png)

## Getting started

1. Copy `AI_Models.jar` of the [latest release](https://github.com/Bio7/swtimagej-ai-models/releases/latest) into the
   `plugins` folder of SWTImageJ (Java 22 or newer) and restart it. The commands are in **Plugins > AI Models**.
2. **Plugins > AI Models > Setup > ONNX Runtime...** downloads the library once (11 - 98 MB, the official release, its
   checksum is tested), or uses a library file that you have. There is no official build for Macs with an Intel
   processor.
3. **Plugins > AI Models > Models...** opens the list of models. Click the download button of a model, e.g.
   *StarDist nuclei (fluorescence)*; the sample button opens an image to try it on.
4. **Plugins > AI Models > Run AI Model...**: choose the model and *Run*. The objects appear on the image, in a table
   and, if wanted, in the ROI Manager.

The menu:

| Command | |
|---|---|
| *Run AI Model...* | a model on an image, a stack or a folder of images |
| *Segment Anything > Segment Object at Selection...* | the object at points or a box |
| *Segment Anything > Segment All Objects...* | all objects of an image (or of each slice) |
| *Segment Anything > Segment Through Stack...* | objects through the slices or frames, with the memory of SAM 2 |
| *Segment Anything > Segment Anything Tool* | a tool: click an object to get its outline |
| *Models...* | download models, add your own, manage the stores |
| *Setup > ONNX Runtime..., PyTorch..., Describe AI Model...* | the libraries; a description for a model of your own |

## User guide

### Which model for what?

| Task | Model (in *Models...*) | Command |
|---|---|---|
| Nuclei in fluorescence images | *StarDist nuclei (fluorescence)* | *Run AI Model...* |
| Any object you point at (cells, particles, leaves, ...) | *SAM 2.1 tiny* (fast) or *SAM 2.1 small* (a little more exact) | *Segment Object at Selection...* or the *Segment Anything Tool* |
| All objects of an image without a prompt | *SAM 2.1 tiny* or *small*; *SlimSAM* is the fastest | *Segment All Objects...* |
| A cell or nucleus through a z-stack or a time series | *micro-sam 2 for cells* (tiny or small) | *Segment Through Stack...* |
| Any other object through a stack | *SAM 2.1 tiny with memory* | *Segment Through Stack...* |
| Plant cells from their walls (confocal stacks) | *Plant cell boundaries 3D* | *Run AI Model...* |
| Something special (organelles, tissue, ...) | search the bioimage.io model zoo in *Models...*, or add your own model | *Run AI Model...* |

The details of a model (the *i* button) show its description, licence, homepage (a link) and files. Please cite the
authors of the models you use; their papers are named in the details.

### Find nuclei or cells in an image

1. Download *StarDist nuclei (fluorescence)* in *Models...* and open your image (one channel; for a composite image the
   channel of the nuclei, Image > Duplicate...).
2. *Run AI Model...*, model *stardist-2d-versatile-fluo*, *Run on: this image*; check *Overlay*, *Table* and, to edit or
   measure the outlines further, *ROI Manager*.
3. The result: an outline for each nucleus and a table with area, mean, centre and score. A rectangle selection limits
   the work to its bounds. *More options* sets the threshold: higher finds fewer, surer objects.

For a whole folder choose *Run on: a folder of images*: the label images, ROIs and tables of each image and a
`summary.csv` are saved into an output folder (see [A folder of images](#a-folder-of-images)).

### Segment an object with Segment Anything

1. Download *SAM 2.1 tiny* and open the image.
2. Select the object: a rectangle around it, or points of the multi-point tool on it (a point of counter 1 marks what
   is *not* the object).
3. *Segment Anything > Segment Object at Selection...*: with *Show the object while selecting* the outline follows each
   new selection while the dialog is open. *OK* gives the outline as a selection, in the ROI Manager, as a label image
   or a table.

Faster for many objects: the **Segment Anything Tool**. Click an object to get its outline, Shift-click adds a point of
the same object, Alt-click a point outside it, `t` adds it to the ROI Manager. The first click on a slice takes some
seconds (the slice is encoded), every further click about 0.1 s.

**Classes**: name the selections in the ROI Manager (e.g. "nucleus" and "debris") and choose *Each selection of the ROI
Manager is an object* and *Class from: the name*: each object gets its class in a class image and the table.

### All objects of an image

*Segment Anything > Segment All Objects...* puts a grid of points on the image and keeps the good masks (as the
automatic mask generator of SAM). 32 points per side take 30 - 60 s on the processor, 16 a quarter of it; use more
points for small objects and *Smallest object* to leave out specks. For a stack, *All slices* with *Link the objects
through the slices* gives 3D objects.

### Follow an object through a stack

1. Download *micro-sam 2 for cells* (or *SAM 2.1 tiny with memory* for other objects) and open the stack.
2. On one slice mark the object (points or a rectangle); for several objects add a selection for each to the ROI
   Manager, each on its slice.
3. *Segment Anything > Segment Through Stack...*: the objects are followed forward and backward. The result is a 3D
   label image, the outlines of each slice in the ROI Manager and a table with the first and last slice and the volume.

Set the size of the voxels (Image > Properties...) before, for the volumes.

### Use a model of your own

* *Models... > Add Model...* adds an `.onnx` or `.pt` file or its description (`.json`, `bioimageio.yaml`). A model of
  bioimage.io brings its description; for others, *Setup > Describe AI Model...* asks for the scaling of the input and
  the meaning of the output and writes the description (see [The description of a model](#the-description-of-a-model)).
* *Add Folder...* adds the folder of a Segment Anything model (an image encoder and a prompt decoder in ONNX).
* TorchScript models need PyTorch: *Setup > PyTorch...* downloads it once.

### Share models with a store

A lab or a course can offer its models in the list of *Models...*: a store is a JSON file on a web server or in a
repository. *Models... > Stores... > New Store...* makes one from the folders of the models (sizes and checksums are
computed), and *Check Addresses* tests the uploaded files. Others add the address of the JSON file in *Stores...* (see
[Models](#models)).

### Macros

The dialogs of *Run AI Model...* and *Segment Anything* are recorded (Plugins > Macros > Record...); a model is
downloaded in a macro with `run("Models...", "download=<id>")`. For example:

    run("Models...", "download=stardist-2d-versatile-fluo");
    run("Run AI Model...", "model=stardist-2d-versatile-fluo run=[this image] overlay table");
    makeRectangle(127, 324, 32, 34);
    run("Segment Object at Selection...", "model=sam2.1-hiera-tiny-ONNX outline");

## Reference

### Run AI Model

1. **Plugins > AI Models > Setup > ONNX Runtime...** downloads the library once (11 - 98 MB, the official release; its
   checksum is tested), or uses a library file that you have. There is no official build for Macs with Intel processor.
2. Open an image and choose **Plugins > AI Models > Run AI Model...**

| Field | |
|---|---|
| Model | by name: the models of the list (those used before, downloaded or added in *Models...*); *Browse...* chooses an `.onnx` or `.pt` file, or its description (`.json`, `bioimageio.yaml`); *Models...* opens the window of the models. The line below says what the description of the model says (type, 2D or 3D, input, classes, licence) |
| Run on | this image, all slices of the stack, or a folder of images (see below) |
| Image | the classes (8 bit, in their colours) or the objects (a label image: 1, 2, 3, ...) |
| Overlay, ROI Manager | the classes or objects on the image; StarDist objects as polygons, objects with borders as outlines, objects of detection models as boxes or outlines |
| Table | classes: pixels, percent, area, mean score; objects: area, mean, position, score |
| Scores | the score of each pixel |
| More options | (click to show) the device (`CPU`, or the `GPU` where the library supports it, e.g. on Macs with Apple processor), the threshold of the probability (0: the one of the description), detection models (the whole image scaled, or tiles in full resolution, see below), borders of objects (which channels of the output are the objects and the borders, see below). Without it the description of the model decides. |

The fields of a folder are shown only for a folder. The line at the bottom of the dialog says what will run (the model,
the image or the number of slices, the number of images found in a folder) or what is missing; *Run* is possible only
then. The dialog doesn't block the other windows: another image can be chosen, *Models...* can download a model meanwhile.
In macros the dialog of earlier versions is used, with the same keys (also as recorded). A rectangle or another area selection limits the work to its bounds. Large images are cut into overlapping tiles.
Esc cancels after the current tile.

Macro:

    run("Run AI Model...", "model=/models/landcover.json run=[this image] image overlay table");
    run("Run AI Model...", "model=landcover run=[all slices of the stack] more device=CPU threshold=0.5 image table");

The model is its name in the list or its path. The keys of earlier versions still work (`process` for all slices;
`device=`, `threshold=`, `detection=`, `borders=` without `more`).

### A folder of images

*Run on: a folder of images* in **Run AI Model...** runs a model on all images of a folder whose names match a
pattern (`*.tif`, `*.{png,jpg}`), with the subfolders if wanted, and saves the results into another folder (the
subfolders are made there too). The model is loaded once. All slices of stacks are used, 3D models get the stacks.

| File | |
|---|---|
| `name-objects.tif`, `name-classes.tif` | the label image or the classes |
| `name-scores.tif` | the scores (map) |
| `name-rois.zip` | the objects as selections, with their slices: open it in the ROI Manager |
| `name-objects.csv`, `name-classes.csv`, `name-counts.csv` | the tables |
| `summary.csv` | a row for each image: its size, the number of objects or the percent of each class, the time and errors |

A file that can't be opened or fails is noted in the summary and the log, the others are processed. A selection stored
in a file is not used. Esc cancels after the current tile. If two images have the same name with other extensions,
the extension stays in the names of the results (`name.png-objects.tif`). Models for signals are not supported here.

Of the results, *Add objects to the ROI Manager* saves the ROIs (`.zip`); the overlay is not used.

    run("Run AI Model...", "model=/models/nuclei2d.json run=[a folder of images] input=/images files=*.tif include output=/results image add table");

### Segment Anything

**Plugins > AI Models > Segment Anything** has a command for each task: *Segment Object at Selection...*, *Segment All
Objects...* and *Segment Through Stack...* (SAM 2 with memory). They open the same dialog with the task chosen in
*Find*, which can still be changed there. The fields of the other tasks are
off, the line at the bottom says what will run. *Image* is one of the open images (the current one first). The dialog
doesn't block the images: make or change the selection while it is open. *Show the object while selecting (preview)*
segments the object of each new or changed selection and shows its outline as overlay (the first time on a slice the
slice is encoded, some seconds; then about 50 - 100 ms); the overlay of the image comes back when the dialog closes. Models: by name from the list (*Models...* downloads models and adds the folder of a model,
or one of its two files: an image encoder and a decoder of the prompts in ONNX):

| Models | Files |
|---|---|
| SAM 2.1, SAM 2 (Hugging Face, *onnx-community*, e.g. `sam2.1-hiera-tiny-ONNX`) | `onnx/vision_encoder.onnx`, `onnx/prompt_encoder_mask_decoder.onnx` (also the variants `_fp16`, `_quantized`, ... in pairs) |
| SAM, SlimSAM (Hugging Face, *Xenova*) | the same names; no boxes |
| MobileSAM and other exports with the original SAM decoder | an encoder with the input `input_image` and a decoder with `point_coords` and `orig_im_size` |

* **Prompts**: points of the multi-point tool (counter 0: on the object, counter 1: not the object), or a rectangle or
  another area (its box). *An object for each point* segments each point alone. *Each selection of the ROI Manager is
  an object* uses all its selections, each on its slice.
* **Classes**: *Class from* the name or the group of the selection (e.g. several selections named "nucleus" and
  "debris" in the ROI Manager) gives each object its class: a class image (1, 2, ... in the order of the first object
  of each class, listed in the log and in the image info), a column *Class* in the table and the class in the names of
  the selections. Names that the ROI Manager makes itself (0016-0098-0026) are no class. *Keep only the inside of an
  area selection* cuts the object to the shape of a polygon, oval or freehand selection (else only its box counts);
  through the stack on the slice of the prompt.
* The image is encoded once for each slice (0.5 - 3 s on the processor, the last 8 slices are kept); then each prompt
  takes some 50 ms. Grey images are used as displayed (the display range), RGB images as they are, of composite images
  the channel of the selection.
* The results: the outline on the image (a selection; several objects as overlay), in the ROI Manager, a label image,
  a table with the area, mean, centre and the predicted score of each object.
* *More options*: the device, and for all objects the IoU, stability, overlap and the linking.

    makeSelection("point", newArray(120, 300), newArray(80, 95));
    run("Segment Object at Selection...", "image=cells.tif model=[/models/sam2.1-hiera-tiny-ONNX] points=[an object for each point] outline label table");

**All objects** (*Segment All Objects...*), as the automatic mask generator of SAM (without
crops): each point of a grid gets 3 masks; those with a high predicted IoU and stability are kept, of masks whose boxes
overlap the one with the best IoU. The result is a label image (smaller objects on larger ones), an overlay, the ROI
Manager and a table (area, mean, centre, score, stability); with *All slices of the stack* for each slice.

* *Grid: points per side*: 32 as SAM; smaller objects need more. Each point is decoded: 32 x 32 points take 30 - 60 s for an
  image on the processor, 16 x 16 a quarter.
* *Smallest object* in pixels. In *More options*: *IoU*: 0 is the value of the model (SAM 0.88, SAM 2 0.8).
  *Stability*: 0.95. *Overlap*: 0.7.

    run("Segment All Objects...", "model=[/models/sam2.1-hiera-tiny-ONNX] grid=32 smallest=0 all label outline table");
    run("Segment All Objects...", "model=sam2.1-hiera-tiny-ONNX grid=32 smallest=0 more iou=0 stability=0.95 overlap=0.7 label table");

* **Stacks in 3D**: SAM segments images. With *Link the objects through the slices* an object of a slice and one of
  the next slice are the same 3D object if their masks overlap enough (*Linking: least IoU* in *More options*, 0.5), one to one, the
  best pairs first. The table then has the volume, voxels, centre and the first and last slice of each object.
* **A folder**: *Run AI Model...* on a folder of images also takes a Segment Anything model: all objects of each image,
  with the settings of the last run for all objects (also the linking).

**Through the stack** (*Segment Through Stack...*) follows objects through the slices (z) or frames (t) with the
memory of SAM 2, as `propagate_in_video_iterator` of transformers: prompts on one slice (points of the multi-point
tool, a rectangle; with *Each selection of the ROI Manager* several objects, each on its own slice) are followed forward
and backward. The result is a 3D label image, the outlines in the ROI Manager and a table (first and last slice,
volume, mean, centre, object score). It needs a SAM 2 model with its memory, four graphs and `bank_constants.json` in
a folder (the dialog chooses the first such model of the list):

| Model | For |
|---|---|
| [jax-image-tools/microsam2-hvit-t-cells-onnx](https://huggingface.co/jax-image-tools/microsam2-hvit-t-cells-onnx) (micro-sam, MIT / Apache-2.0) | cells and nuclei in light microscopy |
| [jax-image-tools/microsam2-hvit-s-cells-onnx](https://huggingface.co/jax-image-tools/microsam2-hvit-s-cells-onnx) (micro-sam, MIT / Apache-2.0) | the same, the small model (more exact, a little slower) |
| [jax-image-tools/sam21-tiny-video-onnx](https://huggingface.co/jax-image-tools/sam21-tiny-video-onnx) (Apache-2.0) | everything else; its download has no `bank_constants.json`: the values of `facebook/sam2.1-hiera-tiny` are in the jar and are used if the memory graphs are exactly those of this export (SHA-256) |

On the processor each slice takes about 2 s to encode and 2 s for each object. With SAM 2.1 tiny the masks, object
scores and logits are the same as those of transformers (PyTorch) on all slices (largest difference of the logits
0.004). micro-sam scales the values to the 2nd - 98th percentile of the whole stack, the others use the display range.

    makePoint(98, 26);
    run("Segment Through Stack...", "model=[/models/microsam2-hvit-t-cells-onnx] points=[one object from all points] label table");

**Plugins > AI Models > Segment Anything > Segment Anything Tool** adds a tool to the toolbar: a click on an object gives its outline as
selection, Shift-click adds a point of the same object, Alt-click a point that is not the object. The key `t` adds the
selection to the ROI Manager. The first click on a slice encodes it (some seconds), the others take about 0.1 s. A
double click on the icon of the tool chooses the model (from the list).

### Models

**Plugins > AI Models > Models...** opens a window like the one of the Plugin Manager. The models are listed in sections
by type: *Segment Anything* (objects in images), *Segment Anything with memory* (through the stack), *ONNX models*,
*PyTorch models* and *Examples*. Each row shows the size and the state; its buttons download the model, open its sample
image, delete the downloaded files or show the details (description, licence, homepage, store, files). The search field
and *Show* filter the list; *Cancel* stops a download.

* A download asks first (size, server, licence, folder). The files go to `~/.swtimagej/ai-models/<id>`, each checked
  with its size and SHA-256; files that are already there are not loaded again, a damaged one is replaced. The model is
  then in the list of the dialogs (by its name).
* Delete removes only the files of the store (nothing else of the folder).
* *Add Model...* adds a model file of your own (`.onnx`, `.pt`, or its description `.json`, `.yaml`), *Add Folder...*
  the folder of a Segment Anything model. Remove takes such a model from the list; its files stay. Models that are used
  in a dialog are added by themselves.
* *Stores...*: the model stores (see below). *Models Folder* opens `~/.swtimagej/ai-models`.

The store of this plugin offers:

| Model | Size | Type | For | Licence |
|---|---|---|---|---|
| [SAM 2.1 tiny](https://huggingface.co/onnx-community/sam2.1-hiera-tiny-ONNX) | 156 MB | Segment Anything | objects in images: at the selection, all objects, folders | Apache-2.0 (Meta) |
| [SAM 2.1 small](https://huggingface.co/onnx-community/sam2.1-hiera-small-ONNX) | 184 MB | Segment Anything | the same, a little more exact | Apache-2.0 (Meta) |
| [SlimSAM](https://huggingface.co/Xenova/slimsam-77-uniform) | 40 MB | Segment Anything | objects in images, small and fast; points only, no boxes | Apache-2.0 |
| [SAM 2.1 tiny with memory](https://huggingface.co/jax-image-tools/sam21-tiny-video-onnx) | 165 MB | with memory | through the stack, all kinds of objects | Apache-2.0 (Meta) |
| [micro-sam 2 for cells](https://huggingface.co/jax-image-tools/microsam2-hvit-t-cells-onnx) | 184 MB | with memory | cells and nuclei through the stack (not yet for single images) | MIT (micro-sam) |
| [micro-sam 2 for cells (small)](https://huggingface.co/jax-image-tools/microsam2-hvit-s-cells-onnx) | 212 MB | with memory | the same, a little more exact | MIT (micro-sam), Apache-2.0 (SAM 2.1) |
| [StarDist nuclei (fluorescence)](https://huggingface.co/thefynnbe/stardist-2d-versatile-fluo) | 6 MB | ONNX | nuclei in 2D fluorescence images (StarDist 2D versatile fluo, the original weights as ONNX), with a sample image | BSD-3-Clause (Schmidt, Weigert) |
| [Plant cell boundaries 3D](https://bioimage.io/#/artifacts/fast-skunk) | 19 MB | ONNX | cells of plants in confocal stacks from their walls (BoundariesLight, MorphoGraphX), with a sample stack | CC-BY-4.0 |
| Plant cell boundaries 3D (TorchScript) | 19 MB | PyTorch | the same model as TorchScript | CC-BY-4.0 |
| Nuclei 2D, Nuclei 3D, Land cover, Signal pulses, Plant cells 3D, Plant counting | 0.03 - 4 MB | Examples | the [examples](examples) of this repository with their images | EPL-2.0 |

Each file is loaded from a fixed version (a commit of Hugging Face or GitHub, version `v0` of bioimage.io), from the
pages of the authors or of those who converted the models; the models are not part of this repository.

**The bioimage.io model zoo** is a second store: the models of [bioimage.io](https://bioimage.io) that this plugin can
run, in the sections *ONNX models* and *PyTorch models* (about 64 of 190: those with ONNX or TorchScript weights with a
SHA-256, one input, an image as output, and a description that the plugin reads; most are TorchScript and need PyTorch).
The list is read once a day and with *Refresh*. A download loads the description (as `bioimageio.yaml`), the weights
(ONNX if there are some) and the sample image if there is one, all of the last version; the sizes are read from
bioimage.io first. The weights are checked with their SHA-256; the description and the sample also, if bioimage.io
gives their checksum, else by their size (the window says which). Not every model of the zoo was tested with this
plugin; please cite their authors (homepage in the details). In macros: `run("Models...", "download=bioimageio-cheerful-elephant");`
(`bioimageio-` and the id of bioimage.io).

**Model stores.** A store is a JSON file that lists models; *Stores...* adds stores of your own (one per line: an
https address or a file on this computer) and can hide the store of this plugin and the bioimage.io model zoo. A lab or a course can offer its models
this way. A store that cannot be read is shown with its problem (and the copy of the last visit, if there is one).

```json
{
  "name": "Our lab",
  "description": "Models of our lab",
  "models": [
    {
      "id": "lab-nuclei",
      "name": "Nuclei",
      "type": "onnx",
      "description": "Nuclei in our fluorescence images.",
      "licence": "CC-BY-4.0",
      "homepage": "https://example.org/models",
      "url": "https://example.org/models/nuclei/{path}",
      "model": "nuclei.json",
      "sample": "nuclei.tif",
      "files": [
        {"path": "nuclei.json", "size": 605, "sha256": "9d417f47b7bc5d8023f904e6e1f2d0d6a276bdb99a1ec71cacbf07f83dd753e9"},
        {"path": "nuclei.onnx", "size": 1415704, "sha256": "37984d1b1d47afdbbc8415a7b84f878f0b80179ec7567e4fdb2d366d7eee2853"},
        {"path": "nuclei.tif", "size": 400336, "sha256": "e4d1c69bf14dc2eaec0e48b9de7139eab347d8260d1338969fb7e1640d04d8f9"}
      ]
    }
  ]
}
```

* `id`: the folder of the model (letters, digits, `.`, `_`, `-`); a model with the id of a model of a store above is
  left out.
* `type`: `sam` (Segment Anything), `sam-video` (with memory), `onnx`, `torch` or `example`: the section of the list.
* `url`: https only; `{path}` is replaced by the path of each file (without `{path}` the path is appended).
* `files`: relative paths, each with `size` and `sha256` (required).
* `model`: the file the dialogs use (a model or its description); empty for the folder of a Segment Anything model.
  `sample`: an image of the files that the window opens. `description`, `licence`, `homepage`: optional.

**A new store** is easiest made with the form of *Stores... > New Store...*:

1. *Base address*: where the folders of the models will be, e.g. `https://raw.githubusercontent.com/owner/repo/<commit>/models`
   (the "raw" address of a GitHub repository: a commit never changes, a branch does; any other https server works too).
2. *Add Folder...* for each model: a local folder with its files. The id (the folder name), the type, the model file, the
   sample image and the address (`<base address>/<id>/{path}`) are filled in, the size and SHA-256 of each file computed.
   Then the name, description, licence and homepage. *Add Files...* and *Remove Files* change the files.
3. *Save As...* writes the JSON file, checked as the Models window does; it is added to your stores if wanted.
4. Upload the folders of the models and the JSON file (e.g. to the repository), then *Check Addresses*: each file has to
   answer with its size. Put the https address of the JSON file into *Stores...* (or share it) instead of the local file.

The files have to be the same as on the server. Git on Windows often gives text files of a clone other line endings
(CRLF) than the repository has (LF): then their size and checksum differ, and *Check Addresses* says so. Add the files
from a copy with the line endings of the repository, or mark them as binary in `.gitattributes` (e.g. `*.json -text`).
*Open...* loads a store to change it.

In macros the window is not opened:

    run("Models...", "download=sam2.1-hiera-tiny-ONNX");   // the id or the name of a model of the stores
    run("Models...", "add=/models/nuclei2d.json");          // a file or the folder of a Segment Anything model
    run("Models...", "remove=sam2.1-hiera-tiny-ONNX");     // deletes the downloaded files; a model of your own: only from the list

### Objects with detection models

Detection models (boxes) and segmentation models (outlines) find and count objects, e.g. plants or trees:

| Models | Type | Description |
|---|---|---|
| YOLO 5, 7, 8, 9, 11, 12, also exported with the duplicates removed | `yolo` | not needed if exported by *ultralytics*: the names of the classes and the size are in the file |
| YOLOX | `yolox` | recognised, only the names of the classes are missing |
| RT-DETR, RT-DETRv2 and models with the same outputs (D-FINE) | `rtdetr` | not needed for models of *transformers* (Hugging Face) with their `config.json` beside the `.onnx` file or in the folder above `onnx`, and for those of *ultralytics* |

* **Whole image scaled**: for images in which the objects are large, as in the training.
* **Tiles in full resolution**: for small objects in large images, e.g. drone images. The objects should have about the
  same size in pixels as in the training (otherwise scale the image before). An object in several tiles is counted
  once. The overlap of the tiles (`overlap`) must be larger than the objects.

The tables have the class, score, area, position and size of each object, and the number of objects of each class.
8-bit and RGB images are used as they are, 16-bit and 32-bit images as displayed (the display range).
The usual threshold is 0.25 (YOLO), 0.3 (YOLOX) or 0.5 (RT-DETR): a higher one gives fewer wrong objects and misses more.
RT-DETR finds at most 300 objects in an image: use tiles for more.

Not supported: models for poses, rotated boxes and the classification of whole images. Note the licences: the models
and the package of *ultralytics* are published under the AGPL-3.0, YOLOX and RT-DETR under the Apache License 2.0. The
licence of a trained model can differ from the one of its program.

### Objects with borders

Many models for cells and nuclei give two images, the objects and their borders, so that objects that touch can be
separated. Models for cell walls give the borders alone. The objects are counted and measured:

* **Objects and borders**: the cores of the objects grow up to the borders (watershed, as usual for these models).
* **Borders alone**: the space between the walls is divided, also where a wall has small gaps. The space outside of
  the tissue becomes an object, too: delete it, or leave it out by its area.

These models of bioimage.io are recognised by their tags. For others choose the channels in the field *Borders of
objects*, or write them into the description (type `boundaries`).

### Stacks and 3D models

A model for images is run on each slice of a stack. A 3D model (axes `bczyx`) gets all slices of a time point together
and finds objects through the slices:

* The table has the volume, the number of voxels, the mean value, the centre, the first and last slice and the score of
  each object; the label image has the same number for an object in all its slices.
* Set the size of the voxels in Image > Properties... before: the volumes and the division of objects at gaps need the
  distance of the slices. Most models also expect about the size of the voxels they were trained with.
* Slices must be slices (z), not time points (t). A selection limits the work to its bounds, in all slices.
* The tiles are 256 x 256 pixels and 64 slices, if the model has no fixed size. Large models need up to 40 GB for one of
  them, so they are smaller on computers with less memory (the log tells it): then a model that needs a wide surrounding
  can find false objects. `tiles` in the description sets another size.
* Some models give raw values instead of probabilities without saying so. They are converted (sigmoid).
* 3D models are slow on the processor. ONNX models run there in any case: the GPU of ONNX Runtime
  can give wrong results for them. TorchScript models run there if PyTorch can't compute them on the GPU (the log tells it).
* With *Add objects to the ROI Manager* there is an outline for each object in each slice.

### StarDist models

StarDist finds roundish objects such as nuclei, in images (2D) and stacks (3D), also if they touch each other.
*StarDist nuclei (fluorescence)* in *Models...* is ready to use (2D fluorescence images of at least 208 x 208 pixels).

* The models are made with TensorFlow, which the plugin can't read. `tools/stardist2onnx.py` converts them, 2D and 3D:
  `python stardist2onnx.py <folder of the model>` (with `config.json`, `weights_best.h5` and `thresholds.json`) writes the
  `.onnx` file and its description into this folder. It needs the Python environment of StarDist and `pip install onnx`.
  For a StarDist model of bioimage.io put its `rdf.yaml` and `stardist_weights.h5` into a folder.
* The thresholds, the directions of the rays and the sizes of the tiles are in the description. The values are scaled to
  the percentiles 1 and 99.8 of the whole stack, as in the examples of StarDist: change `preprocessing` if the model was
  trained in another way.
* Use slices with about the distance of the training data: the model knows the shape of the objects in voxels.
* 3D: only models with the usual rays (`Rays_GoldenSpiral`). The classes of models with several are left out.

### TorchScript models

`.pt` files with the network and its weights (TorchScript) run without Python. **Plugins > AI Models > Setup > PyTorch...**, or the
first run of such a model, downloads the library PyTorch once (46 - 116 MB, several times more when unpacked) into
`.swtimagej/pytorch` in the home folder. Without internet the same files can be copied there.

* The file doesn't say which input it has: a description is needed (bioimage.io models have one).
* Files with the weights alone (*state dict*) can't be used: the network is Python code. Their authors, or a Python
  program, must export them as TorchScript or ONNX.
* Not for Macs with Intel processor and Windows on ARM. The GPU is used on Macs with Apple processor only.
* Detection models are read in the ONNX format only.
* Only open models that you trust: they contain a program, as ONNX models do.

### Collections of models

* **Deepness** (the QGIS plugin for aerial and satellite images): its
  [models](https://qgis-plugin-deepness.readthedocs.io/en/latest/main/main_model_zoo.html) for segmentation, regression
  and detection need no description, it is in the file. If the model says for which size of the pixels it was trained and
  the image has another one (Image > Properties...), a note is shown in the log.
* **bioimage.io**: models with ONNX or TorchScript weights and one input, 2D and 3D. Download the weights and the
  `rdf.yaml` (or `bioimageio.yaml`) into the same folder. More than half of the models there have neither of both
  formats.

### Signals

A model for signals gets the first curve of the active plot, the profile of a line selection, or an image with one row.
The result is a plot with the ranges in the colours of their classes and a table with the start, end, maximum, area and
the area above the line between both ends.

## The description of a model

An `.onnx` file says how large its input is, but not how the image must be scaled or what the output means.
This is in a description beside the model:

* **bioimage.io** models have one (`bioimageio.yaml`, formats 0.4 and 0.5). Put the `.onnx` or `.pt` file beside it.
* For other models use **Plugins > AI Models > Setup > Describe AI Model...**, or write a file with the name of the model and
  `.json`. The values are given by the authors of the model; with a wrong scaling a model runs, but its results are wrong.

```json
{
  "name": "Land cover",
  "model": "landcover.onnx",
  "input": {
    "axes": "bcyx",
    "preprocessing": [
      { "id": "scale_linear", "gain": 0.00392156862745098 },
      { "id": "fixed_zero_mean_unit_variance", "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225] }
    ]
  },
  "output": {
    "type": "classes",
    "activation": "softmax",
    "classes": [ { "name": "soil", "color": "#8c564b" }, { "name": "grass", "color": "#2ca02c" }, "tree" ]
  },
  "tiles": { "size": 1024, "overlap": 64, "multiple": 32 }
}
```

* **axes**: `b` batch, `c` channel, `y`, `x`, for 3D models also `z`. Signals have no `y`: `bcx`. Without it the order is guessed.
* **preprocessing**, in this order, with the names of bioimage.io: `scale_linear` (gain, offset), `scale_range`
  (min_percentile, max_percentile), `zero_mean_unit_variance`, `fixed_zero_mean_unit_variance` (mean, std), `clip` (min,
  max), `binarize` (threshold). `"axes": ["y", "x"]` takes percentiles and means for each channel alone.
* **type** of the output: `classes` (scores per class, or class numbers), `stardist`, `yolo`, `yolox`, `rtdetr`, `probability` (objects are
  connected pixels above the `threshold`), `boundaries` (see above) or `map` (the numbers as they are).
* **activation**: `softmax` or `sigmoid` if the model gives raw scores (logits).
* `background`: the number of a class that is not shown; a class with this name is used without it.
  `min_size`: leaves out smaller objects and ranges. `overlap_threshold`: of StarDist, YOLO and YOLOX objects.
  `anisotropy`: of 3D StarDist models, the three numbers z, y, x of their `config.json` (in `rays_json`).
* `"bgr": true` in **input**: the channels are blue, green, red (the default of `yolox`).
* `"resolution"` in **input**: the size of a pixel in cm the model was trained with. `"scale"` in **output**: the
  numbers of the type `map` are multiplied by it.
* `boundaries`: `"objects"` and `"borders"`, the channels of the output (the first: 0; objects -1: the borders alone),
  and `"gap"` (0 - 1): two parts are separate if the gap in the border between them is narrower than this part of the
  smaller one. 0: they are joined.
* `"fit"` in **tiles** (detection models): `true` for the whole image scaled (the default), `false` for tiles in full resolution.
* **tiles**: their `size` and `overlap`; the sides are a multiple of `multiple` (often 16 or 32) and at least `min`.
  For the slices of 3D models: `depth`, `overlap_depth`, `multiple_depth`, `min_depth`.

A model without a description runs in a macro with the values of the image as they are.

Not supported: models with several inputs, detection models in 3D, and models that need special steps afterwards (e.g. the flows of
Cellpose): with the type `map` their raw output is shown.

## Use in other programs

The package `ijai.core` needs neither ImageJ nor SWT, e.g. for a signal:

```java
Ort ort = Ort.load(Path.of("libonnxruntime.dylib"));
ModelSpec spec = ModelSpec.read(Path.of("signal.json"));
try (OnnxModel model = new OnnxModel(ort, spec.file, OnnxModel.Device.CPU)) {
	Result r = new Predictor(model, spec).predict(Source.signal(values), null);
	for (Result.Range range : r.getRanges())
		System.out.println(range.start + " - " + range.end + ": " + range.getArea(null, values, true));
}
```

`Source` can also read an image block by block from a file.

## Build

Copy the SWTImageJ jar to `lib/org.eclipse.swt.imagej.jar` (see `lib/README.txt`), then `mvn package`.

The test `CompareWithPython` compares with onnxruntime, numpy and the stardist package, `CompareYolo` the objects of
small models in the layouts of YOLO, YOLOX and RT-DETR; `reference.py` and `yolo.py` in `src/test/python` make the reference data.
`CompareTorch` runs models of bioimage.io with their own test data, `boundaries.py` compares the objects with
scikit-image. `CompareVolumes` tests 3D models, with the data of `volume.py`,
and StarDist with stacks (`star3d.py` trains small models and takes the results of the stardist package).

The images and models of the examples are made by `tools/make_examples.py`.

## Licence

Eclipse Public License 2.0, see `LICENSE` and `THIRD-PARTY-NOTICES.md`.
