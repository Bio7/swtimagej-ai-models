# Third-party notices

The jar contains no third-party code.

* **ONNX Runtime** (Microsoft, MIT licence, https://github.com/microsoft/onnxruntime) runs the models. It is not
  part of the jar: the plugin downloads the official release when the user asks for it, or uses a library that is
  already there. Its `LICENSE` and `ThirdPartyNotices.txt` are stored beside the library.
* **PyTorch** (Meta and contributors, BSD 3-clause licence, https://github.com/pytorch/pytorch), the **Deep Java
  Library** (Amazon, Apache License 2.0, https://github.com/deepjavalibrary/djl) and **SLF4J** (QOS.ch, MIT licence)
  run TorchScript models. They are not part of the jar: the plugin downloads the official files from Maven Central when
  the user asks for it. The reports of DJL to its authors are switched off.
* **StarDist**: the objects are computed by an independent implementation of the published method: U. Schmidt,
  M. Weigert, C. Broaddus, G. Myers, *Cell Detection with Star-convex Polygons*, MICCAI 2018. Please cite it when
  you use StarDist models.
* **Models** have their own licences: see the description of the model.
