# MATLAB versions

[Back to the README](../README.md)

There are two MATLAB versions with the same results: a functional one in `matlab/functional` and an object-oriented one in `matlab/oop`.

## Requirements

For both MATLAB versions (see also [C++ version](cpp.md) and [Python version](python.md)):

* MATLAB (developed and tested with R2025b)
* Computer Vision Toolbox
* Image Processing Toolbox
* Parallel Computing Toolbox
* Statistics and Machine Learning Toolbox

## Functional version

Run `main.m` in the `matlab/functional` folder. Before the first run, set these in `inputs.m`:

* `input.files.imageFolder`: the folder that contains your image sets, with one subfolder per set.
* `input.files.subfolder`: leave it empty (`''`) if the sets are directly in that folder.
* `input.files.saveFolder`: the folder for the finished panoramas. It is created if it does not exist.

In `main.m`, `selected` lists the numbers of the image sets to stitch: `1:numel(folders)` for all sets, or for example `28` or `[3 7 12]`. The numbers are the positions in the alphabetical list of folders. To stitch a set from your own code, run `inputs` and `addpath(genpath(pwd))` first, then call `stitchImageSet(input, folder, number)`; with an output argument, it returns the cameras and pictures as well.

The settings are fields of the struct `input`, grouped by stage, for example `input.matching.maxRatio` or `input.panorama.projection`. If you have an `inputs.m` from an older release, see the table of new names in the [Version history](changelog.md).

Several small image sets are stitched at the same time (`input.parallel.imageSets = 'auto'`, default); set it to `1` to stitch one after another. Sets with more than `input.parallel.largeSet` images are still stitched one by one, because they already use all workers. See [Speed and GPU memory](performance.md) for measured times and advice on this setting.

By default, panoramas are saved to `input.files.saveFolder` and not shown on the screen. Set `input.output.show = true` to show them, and `input.output.save = false` to stop saving them. A second copy with the image numbers and outlines is saved as well; set `input.output.imageNumbers` and `input.output.imageOutlines` to `false` to skip it.

You can download the whole Generic folder datasets in [AutoPanoStitch Stitching Datasets Compilation](https://1drv.ms/f/s!AlFYM4jwmzqrtaBpxVMpJegvN9QVZw?e=UIaYug).

Features can be matched in two ways:

* Global (`input.matching.pairwise = false`, default): matches the features of all images together, as in AutoStitch. `input.matching.k` applies only to this mode. It uses compiled MEX files, which are included for 64-bit Windows; on macOS and Linux, [compile them](#compile-the-mex-functions-on-macos-and-linux) first. On Windows, it also needs `opencv_world4120.dll` (about 61 MB, from [OpenCV 4.12.0](https://github.com/opencv/opencv/releases/tag/4.12.0)), which is in the root folder of the project and stored with [Git LFS](https://git-lfs.com):
  * Cloning: install Git LFS before you clone. In an existing clone, run `git lfs install` and then `git lfs pull`.
  * Downloading a ZIP file: if `opencv_world4120.dll` has only about 130 bytes, it is a placeholder. Replace it with the DLL from the assets of [release 3.2.3](https://github.com/preethamam/AutoPanoStitch/releases/tag/3.2.3).
* Pairwise (`input.matching.pairwise = true`): matches the images pair by pair and needs neither the MEX files nor the DLL.

`inputs.m` lists and describes all settings. For camera motions and projections, see [Settings](settings.md).

### Tests

To check the program after a change, run `runAllTests` in the folder `matlab/functional/tests`. The tests take one to two minutes, need no image sets and write only to a temporary folder.

## Object-oriented version

`matlab/oop` contains the same program as a MATLAB toolbox made of classes. With the same feature matches and random numbers, its panoramas are identical to those of the functional version, and it takes the same time.

### Installation

It needs the MATLAB release and toolboxes listed under [Requirements](#requirements). A GPU is optional: matching, warping and blending use every GPU that the Parallel Computing Toolbox supports, and the CPU if there is none. It was tested on 64-bit Windows.

To run `main.m`, clone the repository; nothing else is needed. To use the classes in your own code, either

* open the project `matlab/oop/AutoPanoStitch.prj` in MATLAB, which sets the path, or
* download `AutoPanoStitch.mltbx` from the assets of [release 4.0.0](https://github.com/preethamam/AutoPanoStitch/releases/tag/4.0.0) and open it in MATLAB to install it. `buildtool package` creates the same file in the folder `release`.

To try the installed toolbox, enter `openDemo` and click **Run** in `main.m`. It stitches three example images and saves the panorama in the folder `AutoPanoStitch Panoramas` inside your MATLAB folder. The demo is copied to `AutoPanoStitch Demo` next to it; later calls open your copy and never replace it, so you can change `inputs.m` there.

Global matching is the default. On macOS and Linux, [compile its MEX function](#compile-the-mex-functions-on-macos-and-linux). On Windows, it needs `opencv_world4120.dll`: the repository stores it with Git LFS, as described [above](#functional-version), and the toolbox file contains a copy. Without them, set `settings.Matching.Pairwise = true`.

### Usage

The quickest way is the same as in the functional version: set the folders in `matlab/oop/inputs.m`, open `matlab/oop/main.m` and click **Run**. `inputs.m` lists all settings, and `selected` in `main.m` the numbers of the image sets to stitch.

In your own code:

```matlab
settings = autopanostitch.Settings();              % default values
settings.Files.SaveFolder = "C:\Panoramas";        % must be set, unless Output.Save = false
settings.Panorama.Projection = ["planar", "spherical"];

stitcher = autopanostitch.Stitcher(settings);
panoramas = stitcher.stitch("C:\Pictures\Church"); % one folder of images
```

`panoramas` holds the cameras and pictures; without the output argument, the pictures are only saved. To stitch many folders, several at the same time:

```matlab
folders = autopanostitch.Stitcher.imageFolders("C:\Pictures"); % one subfolder per image set
failed = stitcher.stitchAll(folders);              % or stitchAll(folders, [3 7 12])
```

An image set that fails gives a warning, and the others continue. The scripts `stitchImageFolder` and `stitchAllImageSets` in `toolbox/examples` do the same: set the folders at the top of the script and click **Run**.

The settings have the same groups, names and defaults as in `inputs.m`, but every name starts with a capital letter: `input.matching.maxRatio` is `settings.Matching.MaxRatio`. A wrong value gives an error that lists the allowed ones. `help autopanostitch.Settings` explains all settings, and `help autopanostitch.settings.Matching` those of one group. These points differ from the functional version:

* `Files.ImageFolder` and `Files.SaveFolder` are empty by default; `inputs.m` sets them.
* `Verification.Seed` is new. RANSAC and MLESAC use one stream of random numbers per image pair, made from this number, so the same matches always give the same panorama.
* The colors of the image outlines are the same in every run.
* `Files.LogFolder` is new: the folder for `log.txt`. `inputs.m` sets it to the folder of `main.m`; if it is empty, the log is saved in `Files.SaveFolder`.

### Build and compile

Run these commands in the folder `matlab/oop`:

| Command                                                          | Task                                                                                                                                                                                                                                                                                                        |
| ---------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `buildtool`                                                    | check the code and run the tests                                                                                                                                                                                                                                                                            |
| `buildtool check`                                              | only check the code                                                                                                                                                                                                                                                                                         |
| `buildtool package`                                            | check, test and create `release/AutoPanoStitch.mltbx`: classes, MEX functions, OpenCV DLL, license, examples and the demo with default settings. Your own folders and settings in `main.m`, `inputs.m` and `stitchAllImageSets.m` stay out of it, and the finished file is checked for completeness |
| `buildtool package(Systems=["mexw64", "mexa64", "mexmaca64"])` | the same, but stop if a MEX function is missing for Windows, Linux or a Mac with an Apple chip (`mexmaci64`: Intel chip)                                                                                                                                                                                  |
| `buildtool mex`                                                | compile the MEX functions for binary features and the k-d tree                                                                                                                                                                                                                                              |
| `buildtool mex(OpenCV="C:\opencv\build")`                      | compile the MEX function of global matching as well                                                                                                                                                                                                                                                         |

The compiled MEX functions for 64-bit Windows are in the repository, so `buildtool mex` is only needed after a change of the C++ code, or on macOS and Linux. It needs a C++ compiler that MATLAB supports, and OpenCV 4.12 for global matching. It does not download anything. The finished files are also copied to `matlab/functional/mex`, under the names that the functional version uses.

Every system needs its own MEX files, compiled on that system: `.mexw64` for Windows, `.mexa64` for Linux, `.mexmaca64` for a Mac with an Apple chip and `.mexmaci64` for one with an Intel chip. They can be in the same folder, because MATLAB picks the right ones. To create one toolbox file for several systems, collect their files in `matlab/oop/toolbox/derived` and run `buildtool package` with `Systems`.

#### Compile the MEX functions on Windows

These steps have not been tested yet.

**1. Install the compiler.** MATLAB R2025b supports Visual Studio 2017, 2019 and 2022, but not 2026. The free Build Tools for Visual Studio 2022 are enough, and other versions of Visual Studio can stay installed. Run this in PowerShell:

```powershell
winget install -e --id Microsoft.VisualStudio.2022.BuildTools --override "--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
```

If you already have Visual Studio 2022, open the Visual Studio Installer instead and add the workload **Desktop development with C++**.

**2. Install OpenCV 4.12.0.** It is only needed for `flannKnnMex`, the function of global matching. Download [opencv-4.12.0-windows.exe](https://github.com/opencv/opencv/releases/download/4.12.0/opencv-4.12.0-windows.exe) (about 187 MB), run it and extract it to `C:\`. This creates the folder `C:\opencv`. Use exactly this version, because the MEX function is linked to `opencv_world4120.dll`. These two files must exist:

```text
C:\opencv\build\include\opencv2\opencv.hpp
C:\opencv\build\x64\vc16\lib\opencv_world4120.lib
```

**3. Select the compiler.** Restart MATLAB and enter:

```matlab
mex -setup C++
```

MATLAB should name Microsoft Visual C++ 2022. If it chose another compiler, such as MinGW, click the link for Visual C++ 2022: the OpenCV download cannot be linked with MinGW.

**4. Compile.** In the folder `matlab/oop`:

```matlab
clear mex                                   % release the old MEX files
buildtool mex(OpenCV="C:\opencv\build")     % all four MEX functions
```

`buildtool mex` without the folder compiles only the functions for binary features and the k-d tree and needs no OpenCV. The new files replace those in `matlab/oop/toolbox/derived`.

**5. Check the result:**

```matlab
buildtool test
```

Then create the toolbox file again with `buildtool package`. The DLL does not have to be copied: the one in the root folder of the project is used.

| Message                                       | Solution                                                                                                                   |
| --------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| No C++ compiler is set up                     | repeat steps 1 and 3                                                                                                       |
| No opencv_world4120.lib                       | give the folder `build` of OpenCV 4.12.0, not `C:\opencv`                                                              |
| The MEX file cannot be written or is in use   | close the parallel pool with `delete(gcp('nocreate'))`, enter `clear mex` or restart MATLAB, and compile again         |
| Invalid MEX-file, a module could not be found | check that `opencv_world4120.dll` in the root folder is about 61 MB; if it is only about 130 bytes, run `git lfs pull` |

#### Compile the MEX functions on macOS and Linux

The C++ code and the OpenCV script were tested on Ubuntu 24.04 with GCC 13, but not together with MATLAB. Nothing was tested on macOS yet.

**1. Install the compiler, CMake and Git.** On macOS, install Xcode from the App Store, open it once, and install CMake with [Homebrew](https://brew.sh): `brew install cmake`. On Ubuntu:

```bash
sudo apt install build-essential cmake git
```

**2. Build OpenCV 4.12.0.** It is only needed for `flannKnnMex`, the function of global matching. In the folder `matlab/oop`:

```bash
sh cpp/flannKnnMex/buildOpenCv.sh ~/opencv-static
```

The script downloads the source code and builds the few parts that are needed as static libraries. They become a part of the MEX file, so nobody who uses it has to install OpenCV. The OpenCV packages of Homebrew and Ubuntu do not work here.

**3. Compile and test.** In MATLAB, in the folder `matlab/oop`:

```matlab
mex -setup C++
buildtool mex(OpenCV="~/opencv-static")     % all four MEX functions
buildtool test
```

The approximate searches are partly random. On Ubuntu, they found slightly different matches than on Windows, but just as many correct ones.

### Tests

`buildtool test` runs all tests in two to three minutes. They need no image sets and write only to temporary folders. Tests of the GPU are skipped on computers without one.

## Known issues

These concern only the MATLAB versions. For those of all versions, see [Settings](settings.md#known-issues).

1. **They are much slower than the C++ and Python versions**, mostly for large image sets, see [Why the times differ](performance.md#why-the-times-differ).
2. **Results can differ between runs.** The functional version picks the matches for RANSAC and MLESAC at random. The object-oriented version starts from `Verification.Seed`, but the approximate searches can still find slightly different matches.
3. **MATLAB's own functions keep fewer matches.** `matchFeatures` and `estgeotform2d` are stricter than the functions written from scratch, so image pairs can stay unconnected. If a panorama is distorted or incomplete, try the other setting of `input.matching.useMATLAB` (pairwise matching only) and `input.verification.useMATLAB`. Pairwise matching without MATLAB's functions is slower.
