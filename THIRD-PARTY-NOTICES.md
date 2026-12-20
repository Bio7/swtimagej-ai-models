# Third-party notices

The jar contains no classes or libraries of others.

* **ONNX Runtime** (Microsoft, MIT licence, https://github.com/microsoft/onnxruntime) runs the models. It is not
  part of the jar: the plugin downloads the official release when the user asks for it, or uses a library that is
  already there. Its `LICENSE` and `ThirdPartyNotices.txt` are stored beside the library.
* **PyTorch** (Meta and contributors, BSD 3-clause licence, https://github.com/pytorch/pytorch), the **Deep Java
  Library** (Amazon, Apache License 2.0, https://github.com/deepjavalibrary/djl) and **SLF4J** (QOS.ch, MIT licence)
  run TorchScript models. They are not part of the jar: the plugin downloads the official files from Maven Central when
  the user asks for it. The reports of DJL to its authors are switched off.
* **StarDist** (U. Schmidt, M. Weigert, BSD 3-clause licence, https://github.com/stardist/stardist): the objects are
  computed by an own implementation in Java of the published methods. The directions of the rays in stacks and the rule
  for objects at the edge follow the source code of StarDist, as the models need them. Its licence is below. Please cite
  when you use StarDist models: U. Schmidt, M. Weigert, C. Broaddus, G. Myers, *Cell Detection with Star-convex Polygons*,
  MICCAI 2018; for stacks M. Weigert, U. Schmidt, R. Haase, K. Sugawara, G. Myers, *Star-convex Polyhedra for 3D Object
  Detection and Segmentation in Microscopy*, WACV 2020.
* **Models** have their own licences: see the description of the model. Those in `examples` are made for this repository,
  except the ones that `examples/real-models` links to.

## Licence of StarDist

```
BSD 3-Clause License

Copyright (c) 2018-2025, Uwe Schmidt, Martin Weigert
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```
