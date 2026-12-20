# Examples

Each folder has an image, a model and a macro. All images are simulated and the models are trained with them or made by
hand (`tools/make_examples.py`): they show how the plugin works and are not for real images.

![Results](preview.png)

1. Copy `AI_Models.jar` into the `plugins` folder of SWTImageJ.
2. Install the library once: **Plugins > AI Models > ONNX Runtime...** (a download of 11 - 98 MB, depending on the system).
3. Open `run.ijm` of an example (**File > Open...**) and run it (**Macros > Run Macro**). If the macro asks for a folder,
   choose the one of the example.

Or open the image and choose the `.json` file of the folder in **Plugins > AI Models > Run AI Model...**

| Folder | Shows | Result |
|---|---|---|
| `1-nuclei-2d` | StarDist, objects that touch each other | 113 nuclei (116 simulated) |
| `2-nuclei-3d` | StarDist 3D in a stack, table with volumes | 131 nuclei (131 simulated) |
| `3-land-cover` | a class for each pixel, table with areas | water 11.9 %, soil 17.9 %, grass 35.0 %, shrub 15.2 %, tree 20.0 % (simulated 12, 18, 35, 15, 20) |
| `4-chromatogram` | a signal: an image with one row | 6 peaks (6 simulated) with their areas |
| `5-plant-cells-3d` | cells in a stack from their walls (type `boundaries`) | 70 cells (70 simulated) |
| `6-plant-counting` | a detection model (type `yolo`) in tiles | 77 plants, 33 flowers (77 and 33 simulated) |
| `real-models` | models of bioimage.io for real images, to be downloaded | see the `README.md` there |

The images, models and macros of the folders 1 - 6 are under the licence of this repository (EPL-2.0).
