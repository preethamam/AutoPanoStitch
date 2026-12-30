# AutoPanoStitch: Automatic panorama stitching in MATLAB, C++ and Python

[![View Automatic panoramic image stitcher (AutoPanoStitch) on File Exchange](https://www.mathworks.com/matlabcentral/images/matlab-file-exchange.svg)](https://www.mathworks.com/matlabcentral/fileexchange/105850-automatic-panoramic-image-stitcher-autopanostitch) [![Open in MATLAB Online](https://www.mathworks.com/images/responsive/global/open-in-matlab-online.svg)](https://matlab.mathworks.com/open/github/v1?repo=preethamam/AutoPanoStitch)

AutoPanoStitch finds out which images belong together and stitches them into panoramas automatically. It handles photographs from a turning camera, up to full 360° views, as well as flat scans such as pavements, microscope images, documents and drone images. The method follows [Automatic Panoramic Image Stitching using Invariant Features](https://link.springer.com/article/10.1007/s11263-006-0002-3) by Brown and Lowe, the basis of [AutoStitch](https://mattabrown.github.io/autostitch.html). Apart from the feature detectors and the approximate nearest neighbor search (FLANN), the main algorithms are written from scratch.

<table>
  <tr>
    <td align="center" colspan="2"><a href="assets/comparison/grand_canyon_autopanostitch.jpeg"><img src="assets/comparison/grand_canyon_autopanostitch.jpeg" width="800" alt="Panorama of the Grand Canyon"></a><br>Grand Canyon, 35 images</td>
  </tr>
  <tr>
    <td align="center"><a href="assets/comparison/faculty_of_arts_and_design_2_autopanostitch.jpeg"><img src="assets/comparison/faculty_of_arts_and_design_2_autopanostitch.jpeg" width="480" alt="360 degree panorama of a road and a university building"></a><br>Faculty of Arts and Design II, a full turn of 360°, 56 images</td>
    <td align="center"><a href="assets/comparison/cracks_pavement_autopanostitch.jpeg"><img src="assets/comparison/cracks_pavement_autopanostitch.jpeg" width="300" alt="Mosaic of a cracked pavement"></a><br>Cracked pavement, 19 close-range images</td>
  </tr>
</table>

More examples, compared with AutoStitch, the OpenCV Stitcher and OpenPano, are in the [gallery](docs/gallery.md). The [AutoPanoStitch Stitching Datasets Compilation](https://1drv.ms/f/s!AlFYM4jwmzqrtaBpxVMpJegvN9QVZw?e=UIaYug) has more than 150 image sets to download ([samples](docs/image-sets.md#samples)). It is meant for qualitative analysis; for quantitative analysis, I recommend the [Quantitative Image Stitching Datasets](https://github.com/visionxiang/Image-Stitching-Dataset).

## Features

* Recognizes several panoramas in one image set
* Features: SIFT, HARRIS, FAST, SURF, BRISK, ORB and KAZE (vl_SIFT only in MATLAB, no SURF in Python)
* Image matching with RANSAC or MLESAC, and [bundle adjustment](docs/bundle-adjustment.md) of all cameras, tested with synthetic grids of up to 250,000 images
* Detects by itself whether the camera turned or moved over a flat scene
* [Projections](docs/settings.md#projections): planar, cylindrical, spherical, stereographic, Mercator, Vedutismo (Panini), fisheye, orthographic, little planet and more
* Gain compensation, graph-cut seams and multiband blending
* Panoramas from the [original, full-size images](docs/full-size-panoramas.md)
* Uses all processor cores and, if present, NVIDIA GPUs
* Reads image files, [HDF5 and Arrow files](docs/image-sets.md)

## Versions

All versions run the same steps with largely the same settings.

| Version                 | Folder                | Needs                                  | Guide                                           |
| ----------------------- | --------------------- | -------------------------------------- | ----------------------------------------------- |
| MATLAB, functional      | `matlab/functional` | MATLAB R2025b and four toolboxes       | [MATLAB](docs/matlab.md#functional-version)      |
| MATLAB, object-oriented | `matlab/oop`        | the same                               | [MATLAB](docs/matlab.md#object-oriented-version) |
| C++                     | `cpp`               | C++20 compiler, CMake, Ninja and vcpkg | [C++](docs/cpp.md)                               |
| Python                  | `python`            | 64-bit Python 3.12 or later            | [Python](docs/python.md)                         |

A GPU is optional in every version.

## Quick start

Install [Git LFS](https://git-lfs.com) before you clone: it downloads the OpenCV library that the MATLAB versions use on Windows.

```bash
git clone https://github.com/preethamam/AutoPanoStitch.git
cd AutoPanoStitch
```

Put the images of each panorama in a folder of their own, all inside one parent folder.

**MATLAB:** set `input.files.imageFolder`, `input.files.subfolder` and `input.files.saveFolder` in `matlab/functional/inputs.m`, choose the image sets with `selected` in `main.m`, and run `main.m`. On macOS and Linux, also set `input.matching.pairwise = true`, or [compile the MEX functions](docs/matlab.md#compile-the-mex-functions-on-macos-and-linux) first.

**Python** (Windows, PowerShell; other systems: [installation](docs/python.md#installation)):

```powershell
cd python
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install --no-cache-dir -r requirements.txt
pip install -e .
python examples/stitch_folder.py       # stitches three example photos
autopanostitch --files.imageFolder "D:/Pictures" --files.saveFolder "D:/Panoramas"
```

**C++** (Windows, x64 Native Tools Command Prompt for VS, with `VCPKG_ROOT` set; other systems: [build steps](docs/cpp.md#build-and-compile)):

```bat
cd cpp
cmake --preset release
cmake --build --preset release
build\release\bin\autopanostitch.exe --files.imageFolder "D:/Pictures" --files.saveFolder "D:/Panoramas"
```

## Documentation

| Page                                                                | Content                                                                               |
| ------------------------------------------------------------------- | ------------------------------------------------------------------------------------- |
| [Gallery](docs/gallery.md)                                           | Uses of image stitching, results and comparison with other programs                   |
| [MATLAB](docs/matlab.md), [C++](docs/cpp.md), [Python](docs/python.md) | Installation, build, usage and tests                                                  |
| [Settings](docs/settings.md)                                         | Camera motions, projections, where to find all settings                               |
| [Image sets](docs/image-sets.md)                                     | HDF5 and Arrow files, 16-bit images, public datasets to download                      |
| [Speed and GPU memory](docs/performance.md)                          | Measured times and memory, advice for large and for many sets                         |
| [Full-size panoramas](docs/full-size-panoramas.md)                   | Rendering from the original images, accuracy, ghosting                                |
| [Bundle adjustment](docs/bundle-adjustment.md)                       | Method, large panoramas, differences from the paper                                   |
| [Known issues](docs/known-issues.md)                                 | Limits and remedies, for all versions and for single ones                             |
| [Version history](docs/changelog.md)                                 | Changes of every release, new names of settings                                       |
| [Roadmap](docs/roadmap.md)                                           | Plans for the next version                                                            |

## Known issues

* **Parallax:** objects can look broken or appear twice if the camera moved between the shots.
* **Lens distortion** is not modeled, so small misalignments can remain.
* **Few or wrong matches** can split a set, lose an image or bend the panorama, mostly in flat scans with a repeated pattern.
* **Long lenses and flat scans** can be confused; set `input.panorama.cameraMotion` yourself if a panorama comes out wrong.
* **Pairwise matching** is strict and can lose images of low contrast; raise `input.matching.threshold`.
* **White image borders** can leave dark bands along the seams.

[Details and remedies](docs/known-issues.md), also for issues that concern only one version.

## Future work

Planned for version 4.1.0 ([details](docs/roadmap.md)):

* Image sets with thousands of images
* Panoramas in the Large Document Format of Photoshop (`.psb`)
* More accurate alignment: refinement at full size, lens distortion and parallax

## Citation

### Original work

1. Brown, Matthew, and David G. Lowe. "Automatic panoramic image stitching using invariant features." International journal of computer vision 74 (2007): 59-73.
2. Brown, Matthew, and David G. Lowe. "Recognising panoramas." In ICCV, vol. 3, p. 1218. 2003.

```bibtex
@article{brown2007automatic,
  title={Automatic panoramic image stitching using invariant features},
  author={Brown, Matthew and Lowe, David G},
  journal={International journal of computer vision},
  volume={74},
  pages={59--73},
  year={2007},
  publisher={Springer}
}

@inproceedings{brown2003recognising,
  title={Recognising panoramas.},
  author={Brown, Matthew and Lowe, David G and others},
  booktitle={ICCV},
  volume={3},
  pages={1218},
  year={2003}
}
```

### Cracks change detection datasets

Image stitching datasets for cracks are made available to the public. If you use the dataset related to the cracks in this compilation in your research, please use the following BibTeX entry to cite:

```bibtex
@PhdThesis{preetham2021vision,
author = {{Aghalaya Manjunatha}, Preetham},
title = {Vision-Based and Data-Driven Analytical and Experimental Studies into Condition Assessment and Change Detection of Evolving Civil, Mechanical and Aerospace Infrastructures},
school =  {University of Southern California},
year = 2021,
type = {Dissertations & Theses},
address = {3550 Trousdale Parkway Los Angeles, CA 90089},
month = {December},
note = {Condition assessment, Crack localization, Crack change detection, Synthetic crack generation, Sewer pipe condition assessment, Mechanical systems defect detection and quantification}
}
```

## Licensing

The original implementation of the automatic panaroma stitching by Dr. Matthew Brown was written in C++ and licensed under the University of British Columbia. This is being programmed and made available to public for academic and research purposes only. Please cite the relevant citations as provided in the main file.

Global matching uses [OpenCV](https://opencv.org) 4.12 (Apache License 2.0). The licenses of OpenCV and its components are in the file [`OPENCV_LICENSES`](OPENCV_LICENSES) in the root folder of the project; the MATLAB toolbox has a copy next to its MEX functions.

The licenses of the other libraries are listed in the guides for [C++](docs/cpp.md#licenses-of-the-libraries) and [Python](docs/python.md#licenses-of-the-packages).

## Acknowledgements

I express my sincere gratitude to Dr. Matthew Brown for his invaluable time in discussion and who provided clarifications on many questions. In addition, I am thankful to all the authors who made their image stitching datasets public.

## Feedback

Please rate and provide feedback for the further improvements.
