# Known issues

[Back to the README](../README.md)

The names of the settings are those of `inputs.m`. In `inputs.yaml`, for the C++ and Python versions, they are the same without `input.`.

## All versions

1. **Parallax.** If the camera moves between the shots, near and far objects shift by different amounts, and no single camera model can align both. Objects can then look broken at the seams or, with `input.blending.seamFinder = 'none'`, appear twice.
2. **Lens distortion** is not modeled, so small misalignments can remain.
3. **Few or wrong matches** can split a set, lose an image or bend the panorama. Flat scans with a repeated pattern are the most likely to be linked wrongly, for example the set Cracks - Experiment 4 (dark). Increase `input.verification.maxTrials`, align at a higher resolution (`input.images.maxHeight`, `input.images.maxWidth`), or try another `verification.seed` (not in the functional MATLAB version; run the set again there).
4. **Long lenses and flat scans can be confused** with `input.panorama.cameraMotion = 'auto'`, because they look nearly the same. If a panorama comes out wrong, set the motion yourself: `'rotating'` for a turned camera, or one of the planar motions for a scan.
5. **Pairwise matching is strict.** With `input.matching.threshold = 1.5`, low-contrast scans can lose images; try 5 or more. Binary features (HARRIS, FAST, BRISK and ORB) need at least 10. Global matching, the default, does not use this setting.
6. **White image borders can leave dark bands** along the seams with `input.blending.seamFinder = 'graphcut'`. Crop the borders from the images, or use `'none'`.

## MATLAB

1. **Both versions are much slower than the C++ and Python versions**, mostly for large image sets, see [Why the times differ](performance.md#why-the-times-differ).
2. **Results can differ between runs.** The functional version picks the matches for RANSAC and MLESAC at random. The object-oriented version starts from `Verification.Seed`, but the approximate searches can still find slightly different matches.
3. **MATLAB's own functions keep fewer matches.** `matchFeatures` and `estgeotform2d` are stricter than the functions written from scratch, so image pairs can stay unconnected. If a panorama is distorted or incomplete, try the other setting of `input.matching.useMATLAB` (pairwise matching only) and `input.verification.useMATLAB`. Pairwise matching without MATLAB's functions is slower.

## C++

1. **The program can stop at the start if all GPUs are hidden.** The NVIDIA driver 621.24 crashes in its own start function when it finds no GPU, for example with `CUDA_VISIBLE_DEVICES=-1`. Add `--parallel.maxGPUs 0`, which does not use the driver.
2. **Many large sets at the same time need a lot of memory**, up to 13 GB of RAM for all 170 image sets. Set `parallel.imageSets` to a smaller number if that is too much.

## Python

1. **There is no SURF detector** with the OpenCV packages of `pip`, because it is patented. Setting `features.detector: SURF` stops with a message. The other detectors work.
2. **The first run is slow**, because Numba compiles the functions, see [Build and compile](python.md#build-and-compile).
