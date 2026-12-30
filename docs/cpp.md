# C++ version

[Back to the README](../README.md)

The C++ version runs the same steps as the MATLAB version, from the images to the finished panoramas, with the same settings and file names. OpenCV is used for the feature detectors, for the FLANN search and, where the MATLAB version can use functions of a MATLAB toolbox, for matching by pairs and image matching (`useOpenCV`). Everything else is code of this project.

## Requirements and installation

* CMake 3.25 or later and Ninja
* A C++20 compiler: Visual Studio 2022 or later, GCC 11 or later, or a recent Clang
* [vcpkg](https://github.com/microsoft/vcpkg), which downloads and compiles the libraries listed in `vcpkg.json`: OpenCV with its extra modules, Eigen, oneTBB, yaml-cpp, libjpeg-turbo, libpng, libtiff, HDF5 and GoogleTest. The first time, this takes a while.
* A processor with AVX2 instructions (Intel since 2013, AMD since 2015). For older ones, add `-DAUTOPANOSTITCH_USE_AVX2=OFF` to the first `cmake` command.
* Optional: an NVIDIA GPU of the Turing generation or later (for example GeForce GTX 16 or RTX 20), a current driver, and the [CUDA Toolkit](https://developer.nvidia.com/cuda-toolkit) 13 to compile the GPU code. Without the toolkit, or with the preset `cpu-only`, the program uses the CPU for everything. macOS always uses the CPU.

The SURF detector is patented, and vcpkg marks its OpenCV module (`nonfree`) as not redistributable. Check this before you pass on a compiled program.

## Build and compile

Tested so far: the Windows commands on a new copy of the project (Windows 11, Visual Studio 2026 Build Tools, CUDA Toolkit 13), and on Ubuntu 24.04 (in WSL 2) with GCC 13 the commands below (without the CUDA Toolkit) and the presets `release` with CUDA 13.5 and `cpu-only`. Not tested yet: all macOS commands.

**Windows.** In the Visual Studio Installer, select the workload **Desktop development with C++**, which includes CMake and Ninja. Then open the **x64 Native Tools Command Prompt for VS** from the Start menu and go to the folder of this project:

```bat
git clone https://github.com/microsoft/vcpkg C:\vcpkg
C:\vcpkg\bootstrap-vcpkg.bat
set "VCPKG_ROOT=C:\vcpkg"

cd cpp
cmake --preset release
cmake --build --preset release
ctest --preset release
```

**Ubuntu:**

```bash
sudo apt install build-essential cmake ninja-build git curl zip unzip tar pkg-config nasm autoconf automake libtool
git clone https://github.com/microsoft/vcpkg ~/vcpkg
~/vcpkg/bootstrap-vcpkg.sh
export VCPKG_ROOT=~/vcpkg

cd cpp
cmake --preset release
cmake --build --preset release
ctest --preset release
```

**macOS** (with [Homebrew](https://brew.sh)):

```bash
xcode-select --install
brew install cmake ninja pkg-config nasm autoconf automake libtool
git clone https://github.com/microsoft/vcpkg ~/vcpkg
~/vcpkg/bootstrap-vcpkg.sh
export VCPKG_ROOT=~/vcpkg

cd cpp
cmake --preset cpu-only
cmake --build --preset cpu-only
ctest --preset cpu-only
```

To leave out the GPU code on Windows or Ubuntu, use `cpu-only` instead of `release` in all three commands. The program is in `build/release/bin` or `build/cpu-only/bin`.

**Disk space.** vcpkg keeps several GB of temporary files. After the build, you can delete the folders `buildtrees`, `packages` and `downloads` in the vcpkg folder, and its saved packages in `%LOCALAPPDATA%\vcpkg\archives` (Windows) or `~/.cache/vcpkg/archives` (Ubuntu and macOS). To run the program, only the folder `bin` is needed. vcpkg downloads and compiles the libraries again if you later build in a new folder.

| Problem                                                                       | Solution                                                                                      |
| ----------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| `cmake` is not found on Windows                                             | use the x64 Native Tools Command Prompt, and check that the workload is installed             |
| CMake cannot find `vcpkg.cmake`                                             | set `VCPKG_ROOT` in the same window                                                         |
| "CUDA Toolkit not found: the program will use the CPU only"                   | install the toolkit, open a new window and delete the folder `build`, or ignore the message |
| The program stops at once, or its first line is an error of a missing library | start it in its own folder, which contains the libraries                                      |

## Usage

`inputs.yaml` lists and describes all settings. Set `files.imageFolder`, the folder with one subfolder per image set, and `files.saveFolder`, the folder for the panoramas. Then start the program with this file:

```bat
build\release\bin\autopanostitch.exe ..\inputs.yaml
```

### Stitch all image sets

Without `--sets`, the program stitches every image set in `files.imageFolder`. Check the two folders in `inputs.yaml` first, then run these commands in the folder `cpp`:

**Windows** (PowerShell):

```powershell
.\build\release\bin\autopanostitch.exe ..\inputs.yaml --list     # show the image sets that were found
.\build\release\bin\autopanostitch.exe ..\inputs.yaml            # stitch all of them
```

**Ubuntu** (on macOS, use `build/cpu-only`):

```bash
./build/release/bin/autopanostitch ../inputs.yaml --list
./build/release/bin/autopanostitch ../inputs.yaml
```

At the end, the program prints the number of failed image sets and the total runtime. The messages are also in `log.txt` in `files.logFolder`, the folder `cpp` by default in `inputs.yaml`. Every run replaces `log.txt` and panoramas with the same name. Repeat single sets with their numbers from the list:

```powershell
.\build\release\bin\autopanostitch.exe ..\inputs.yaml --sets 28,54
```

### Change settings on the command line

Every setting can also be given on the command line, where it replaces the one of the file:

```bash
autopanostitch inputs.yaml --list                              # numbers of the image sets
autopanostitch inputs.yaml --sets 1,5,8-10                     # only these sets
autopanostitch inputs.yaml --features.detector ORB --images.maxHeight 1000
autopanostitch --files.imageFolder images --files.saveFolder results --panorama.projection all
```

The exit code is 0 if all sets were stitched, 1 if some failed, and 2 for wrong settings.

In your own C++ program, link the CMake target `autopanostitch`:

```cpp
#include <cstdio>

#include "autopanostitch/process_exit.h"
#include "autopanostitch/settings.h"
#include "autopanostitch/stitcher.h"

int main() {
  autopanostitch::Settings settings;
  settings.files.save_folder = "results";
  settings.panorama.projection = std::vector<std::string>{"cylindrical"};

  const autopanostitch::Stitcher stitcher{settings};
  for (const auto& result : stitcher.stitch("images/Church", 1, true))  // true: return the pictures, too
    std::printf("%zu images, %d pixels wide\n", result.panorama.images.size(), result.pictures.front().panorama.width());
  autopanostitch::ProcessExit::leave(0);  // instead of return: on Windows, an NVIDIA library can block the normal end
}
```

## Differences from the MATLAB version

* **`matching.bruteForce` works for all features**, not only for binary ones. `false` (default) searches with FLANN, as in MATLAB. `true` compares all features and finds the exact neighbors, on the GPUs with `matching.useGPU: true` and otherwise on the CPU. This is slower for large sets, and a few image pairs with little overlap are then linked differently.
* **Every run gives the same result**, because the random numbers start at `verification.seed`. The number of threads, GPUs and tiles does not change it either. The CPU and the GPU can differ by single gray levels.
* **`output.show`, `verification.showGraph` and `verification.showMatches`** open the pictures in the web browser. The pages are in the folder `AutoPanoStitch` of the temporary folder (`%TEMP%` on Windows, usually `/tmp` on Ubuntu), one subfolder each; the program prints the path. Showing the same set again replaces its page. The panoramas themselves are saved in `files.saveFolder` as usual.
* **`useOpenCV` replaces `useMATLAB`**, with the same defaults:

  | Setting                                                                         | `true`                                                                                                                                                                     | `false`                                           |
  | ------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------- |
  | `matching.useOpenCV` (default `true`, only for `matching.pairwise: true`) | the search functions of OpenCV with the rules of `matchFeatures`; SIFT, SURF and KAZE features are compared on the GPU if there is one and `matching.useGPU` is `true` | own code, as `matchFeaturesScratch`               |
  | `verification.useOpenCV` (default `false`)                                  | `findHomography` of OpenCV, set up like `estgeotform2d`                                                                                                                  | own code: `verification.method`, RANSAC or MLESAC |

  With `matching.method: Exhaustive`, the matches are those of `matchFeatures`. This is slow on the CPU for large sets. `Approximate` and `findHomography` use random numbers, so they can differ slightly from MATLAB.
* **Large sets are stitched at the same time as the others**, not one after another. The C++ version ignores `parallel.largeSet`; in the Python version, sets with more images get more threads.
* **Settings that do not exist:** `parallel.poolType`, and the detector `vl_SIFT`.

## Tests

`ctest --preset release` runs all tests in a few seconds. They use synthetic data and the three photos in `matlab/oop/images`, and write only to temporary folders. Tests of the GPU are skipped on computers without one.

## Known issues

These concern only the C++ version. For those of all versions, see [Settings](settings.md#known-issues).

1. **It can stop at the start if all GPUs are hidden.** The NVIDIA driver 621.24 crashes in its own start function when it finds no GPU, for example with `CUDA_VISIBLE_DEVICES=-1`. Add `--parallel.maxGPUs 0`, which does not use the driver.
2. **Many large sets at the same time need a lot of memory**, up to 13 GB of RAM for all 170 image sets. Set `parallel.imageSets` to a smaller number if that is too much.

## Licenses of the libraries

The C++ version uses these libraries, which vcpkg downloads; their licenses are in `share/<library>/copyright` of the folder `vcpkg_installed`:

| Library                                                                                                                            | License                                         |
| ---------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------- |
| [OpenCV](https://opencv.org) and its extra modules                                                                                  | Apache License 2.0; the SURF module is patented |
| [Eigen](https://eigen.tuxfamily.org)                                                                                                | MPL 2.0                                         |
| [oneTBB](https://github.com/uxlfoundation/oneTBB)                                                                                   | Apache License 2.0                              |
| [yaml-cpp](https://github.com/jbeder/yaml-cpp)                                                                                      | MIT                                             |
| [libjpeg-turbo](https://libjpeg-turbo.org)                                                                                          | IJG, BSD 3-Clause, zlib                         |
| [libpng](http://www.libpng.org)                                                                                                     | libpng License 2.0                              |
| [libtiff](https://libtiff.gitlab.io/libtiff)                                                                                        | libtiff license                                 |
| [HDF5](https://www.hdfgroup.org/solutions/hdf5)                                                                                     | BSD 3-Clause                                    |
| Libraries that these need: [hwloc](https://www.open-mpi.org/projects/hwloc), [libspng](https://libspng.org), [zlib](https://zlib.net) | BSD 3-Clause, BSD 2-Clause, zlib                |
| [GoogleTest](https://github.com/google/googletest), only for the tests                                                              | BSD 3-Clause                                    |
