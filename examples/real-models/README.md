# Examples with real models

The models and images are from [bioimage.io](https://bioimage.io). They are not part of this repository: download them
from the links and put them into the folders, then run `run.ijm`. They keep their own licences; please cite their authors.

| Folder | Model | Files | Licence |
|---|---|---|---|
| `nuclei-2d-stardist` | StarDist 2D Versatile Fluorescence (U. Schmidt, M. Weigert), as ONNX model | `2d_versatile_fluo.onnx`, `bioimageio.yaml`, an image as `nuclei.tif` | BSD-3-Clause |
| `plant-nuclei-3d-stardist` | [StarDist Plant Nuclei 3D ResNet](https://bioimage.io/#/artifacts/modest-octopus) (Qin Yu) | `rdf.yaml` and `stardist_weights.h5`, converted with `tools/stardist2onnx.py` to `plant3d.onnx` and `plant3d.json`; `test_input.npy`, saved as `nuclei.tif` | CC-BY-4.0 |
| `plant-cells-3d` | [MorphoGraphX 3D Plant Cell Boundaries (BoundariesLight)](https://bioimage.io/#/artifacts/fast-skunk) (N. Trozzi, G. Beemster, B. Lane, M. Majda, R. Smith) | `BoundariesLight.onnx`, `bioimageio.yaml`; `sample_input.tif` or `test_input.npy`, saved as `cells.tif` | CC-BY-4.0 |

`test_input.npy` to TIFF in Python:

```python
import numpy as np, tifffile
tifffile.imwrite("nuclei.tif", np.load("test_input.npy").squeeze().astype("float32"), imagej=True, metadata={"axes": "ZYX"})
```
