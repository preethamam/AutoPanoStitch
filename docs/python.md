# Python version

[Back to the README](../README.md)

The Python version runs the same steps as the MATLAB version, from the images to the finished panoramas, with the same settings and file names as the C++ version. OpenCV is used for the feature detectors, for the FLANN search and, where the MATLAB version can use functions of a MATLAB toolbox, for matching by pairs and image matching (`useOpenCV`). Everything else is code of this project. [Numba](https://numba.pydata.org) compiles it to machine code, and it runs on all processors and GPUs.

## Requirements

* 64-bit Python 3.12 or later, as far as Numba supports it (tested with 3.12, 3.13 and 3.14)
* `pip` installs all libraries, which are listed in `python/requirements.txt`: NumPy, SciPy, OpenCV with its extra modules, Numba, oneTBB, PyYAML, threadpoolctl and, for the GPU, CuPy
* Disk space: about 0.5 GB, or 2 GB with the libraries for the GPU
* Optional: an NVIDIA GPU with a current driver. `pip` installs [CuPy](https://cupy.dev) and the needed parts of the CUDA Toolkit; the toolkit itself and a compiler are not needed. Without a GPU, the program uses the CPU for everything. macOS always uses the CPU.

## Installation

Tested so far: the two `pip` commands and the example below on Windows 11 with Python 3.13 and on Ubuntu 24.04 (in WSL 2) with Python 3.12, both with NVIDIA GPUs. Not tested yet: the `apt` line, macOS, conda and CUDA 12.

**Windows** (PowerShell):

```powershell
cd python
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install --no-cache-dir -r requirements.txt
pip install -e .
```

**Ubuntu:**

```bash
sudo apt install python3-venv
cd python
python3 -m venv .venv
source .venv/bin/activate
pip install --no-cache-dir -r requirements.txt
pip install -e .
```

**macOS** (with [Miniforge](https://conda-forge.org/download/) or another conda):

```bash
cd python
conda create -n autopanostitch -c conda-forge python=3.13 llvm-openmp
conda activate autopanostitch
pip install --no-cache-dir -r requirements.txt
pip install -e .
```

Numba needs the OpenMP library for its threads on Macs with Apple silicon (M1 and later), and `pip` does not install it. This is why the commands use conda and the package `llvm-openmp`. Without it, the program stops with "No threading layer could be loaded".

The first `pip` command installs the libraries, the second one AutoPanoStitch itself. `-e` uses the program in this folder instead of copying it, and `--no-cache-dir` keeps no second copy of the downloads.

* **Without a GPU:** delete the line with `cupy` in `requirements.txt` first. This saves about 1.6 GB. On macOS, `pip` skips this line.
* **For a driver that supports only CUDA 12:** replace this line by the one in the comment above it.
* **conda on Windows or Ubuntu:** create and activate an environment with `conda create -n autopanostitch python=3.13` and `conda activate autopanostitch` instead of the two lines with `venv`.

Then stitch the three photos of a church that come with the project, to check the installation. The panorama is saved in the folder `results`:

```bash
python examples/stitch_folder.py
```

### Install it as a package

AutoPanoStitch can also be installed like any other Python package, for example to use it in your own program. `pip` then installs all needed libraries by itself, without `requirements.txt`:

| Install from                                                            | Command                                                                                                          |
| ----------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| The folder `python`, CPU only                                         | `pip install .`                                                                                                |
| The folder `python`, with GPU                                         | `pip install ".[gpu]"`                                                                                         |
| The folder `python`, with GPU and a driver that supports only CUDA 12 | `pip install ".[gpu-cuda12]"`                                                                                  |
| GitHub, CPU only                                                        | `pip install "autopanostitch @ git+https://github.com/preethamam/AutoPanoStitch.git#subdirectory=python"`      |
| GitHub, with GPU                                                        | `pip install "autopanostitch[gpu] @ git+https://github.com/preethamam/AutoPanoStitch.git#subdirectory=python"` |

The package is not on PyPI, so `pip install autopanostitch` without a folder or address does not install this program.

* **The GPU libraries are optional.** CuPy is installed only with `[gpu]` or `[gpu-cuda12]`. Without CuPy, the program uses the CPU for everything.
* **Use a new environment** if yours already contains another OpenCV package, such as `opencv-python` or `opencv-contrib-python`. AutoPanoStitch installs `opencv-contrib-python-headless` (version 4.10 or later, below 5). All these packages use the same folder `cv2`, so two of them in one environment can break OpenCV.
* **To uninstall the package,** run `pip uninstall autopanostitch`. The libraries stay installed.

### Remove everything

Delete the folder `.venv` (with conda: `conda env remove -n autopanostitch`) and the folder of compiled functions named in the next section.

## Build and compile

Nothing has to be compiled by hand. The first run compiles the functions and keeps them in a folder of the user (`%LOCALAPPDATA%\autopanostitch` on Windows, `~/.cache/autopanostitch` on Ubuntu, `~/Library/Caches/autopanostitch` on macOS). This took 73 s on the test PC and happens again only after a change of the program, of Python or of Numba. Other settings can take a few more seconds the first time.

To build a package file for other computers:

```bash
pip install build
python -m build
```

## Usage

`inputs.yaml` lists and describes all settings, for the C++ and the Python version. Set `files.imageFolder`, the folder with one subfolder per image set, and `files.saveFolder`, the folder for the panoramas. **Both versions use the same file names, so give each its own `files.saveFolder` and `files.logFolder`**; otherwise, one replaces the files of the other. In the folder `python`:

```bash
autopanostitch ../inputs.yaml --list                           # numbers of the image sets
autopanostitch ../inputs.yaml                                  # stitch all of them
autopanostitch ../inputs.yaml --sets 1,5,8-10                  # only these sets
autopanostitch ../inputs.yaml --features.detector ORB --images.maxHeight 1000
autopanostitch --files.imageFolder images --files.saveFolder results --panorama.projection all
```

Every setting can be given on the command line, where it replaces the one of the file. The exit code is 0 if all sets were stitched, 1 if some failed, and 2 for wrong settings. `python -m autopanostitch` does the same as `autopanostitch`.

### In your own program

```python
from autopanostitch import Settings, Stitcher

if __name__ == "__main__":
    settings = Settings()
    settings.files.save_folder = "results"
    settings.panorama.projection = ["cylindrical"]
    for result in Stitcher(settings).stitch("images/Church"):
        print(len(result.panorama.images), "images", result.pictures[0].panorama.shape)
```

The scripts in `examples` and `benchmarks` also run without `pip install -e .`, for example with the Run button of VS Code; only the libraries in `requirements.txt` must be installed. `examples/stitch_all_sets.py` stitches all image sets; change its folders first. `examples/stitch_folder.py` is a complete example, and `benchmarks/time_steps.py` measures the time of every step. The [differences of the C++ version from the MATLAB version](cpp.md#differences-from-the-matlab-version) apply to the Python version, too.

## Tests

```bash
pip install -e ".[gpu,dev]"
pytest
```

The tests take about one to two minutes, more in the first run. They use synthetic data and the three photos in `matlab/oop/images`, and write only to temporary folders. Tests of the GPU are skipped on computers without one, and the comparison with saved data of the MATLAB version (`test_reference.py`) without these data.

## Known issues

These concern only the Python version. For those of all versions, see [Settings](settings.md#known-issues).

1. **There is no SURF detector** with the OpenCV packages of `pip`, because it is patented. Setting `features.detector: SURF` stops with a message. The other detectors work.
2. **The first run is slow**, because Numba compiles the functions, see [Build and compile](#build-and-compile).

## Licenses of the packages

The Python version uses these packages, which `pip` downloads with their licenses:

| Package                                                                                                       | License                                            |
| ------------------------------------------------------------------------------------------------------------- | -------------------------------------------------- |
| [NumPy](https://numpy.org), [SciPy](https://scipy.org), [threadpoolctl](https://github.com/joblib/threadpoolctl) | BSD 3-Clause                                       |
| [OpenCV](https://opencv.org) and its extra modules                                                             | Apache License 2.0                                 |
| [Numba](https://numba.pydata.org)                                                                              | BSD 2-Clause                                       |
| [oneTBB](https://github.com/uxlfoundation/oneTBB)                                                              | Apache License 2.0                                 |
| [PyYAML](https://pyyaml.org)                                                                                   | MIT                                                |
| [h5py](https://www.h5py.org), optional                                                                         | BSD 3-Clause; the HDF5 library has the same        |
| [CuPy](https://cupy.dev), optional                                                                             | MIT; the CUDA libraries have the license of NVIDIA |
