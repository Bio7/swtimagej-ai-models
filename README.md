# AI models for SWTImageJ (ONNX and TorchScript)

Runs trained neural networks in the [ONNX](https://onnx.ai) and TorchScript (PyTorch) formats on images, stacks and signals: cells and nuclei,
plants and land cover in drone images, the peaks of a chromatogram, or any other model with one input. The library
[ONNX Runtime](https://onnxruntime.ai) is called directly with the Foreign Function & Memory API of Java: no Python
and no further jars are needed. TorchScript models need the library PyTorch, an optional download.

## Examples

The folder [examples](examples) has images with models and macros that run at once: nuclei in images and stacks, land
cover, a chromatogram, plant cells and the counting of plants.

![Results of the examples](examples/preview.png)

## Use

Copy `AI_Models.jar` of the [latest release](https://github.com/Bio7/swtimagej-ai-models/releases/latest) into the `plugins` folder
of SWTImageJ (Java 22 or newer).

1. **Plugins > AI Models > ONNX Runtime...** downloads the library once (11 - 98 MB, the official release; its
   checksum is tested), or uses a library file that you have. There is no official build for Macs with Intel processor.
2. Open an image and choose **Plugins > AI Models > Run AI Model...**

| Field | |
|---|---|
| Model | the `.onnx` or `.pt` file, or its description (`.json`, `bioimageio.yaml`) |
| Device | the processor (`CPU`), or the `GPU` where the library supports it (e.g. on Macs with Apple processor) |
| Threshold | of the probability; 0: the one of the description |
| Detection models | the whole image scaled to the size of the model, or tiles in full resolution (see below) |
| Borders of objects | for models that give borders: which channels of the output are the objects and the borders (see below) |
| Image | the classes (8 bit, in their colours) or the objects (a label image: 1, 2, 3, ...) |
| Overlay, ROI Manager | the classes or objects on the image; StarDist objects as polygons, objects with borders as outlines, objects of detection models as boxes or outlines |
| Table | classes: pixels, percent, area, mean score; objects: area, mean, position, score |
| Scores | the score of each pixel |

A rectangle or another area selection limits the work to its bounds. Large images are cut into overlapping tiles.
Esc cancels after the current tile.

Macro:

    run("Run AI Model...", "model=/models/landcover.json device=CPU threshold=0 image overlay table");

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

`.pt` files with the network and its weights (TorchScript) run without Python. **Plugins > AI Models > PyTorch...**, or the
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
* For other models use **Plugins > AI Models > Describe AI Model...**, or write a file with the name of the model and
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

The package `ijai.core` needs neither ImageJ nor SWT, e.g. for a chromatogram:

```java
Ort ort = Ort.load(Path.of("libonnxruntime.dylib"));
ModelSpec spec = ModelSpec.read(Path.of("peaks.json"));
try (OnnxModel model = new OnnxModel(ort, spec.file, OnnxModel.Device.CPU)) {
	Result r = new Predictor(model, spec).predict(Source.signal(intensities), null);
	for (Result.Range peak : r.getRanges())
		System.out.println(peak.start + " - " + peak.end + ": " + peak.getArea(minutes, intensities, true));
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
