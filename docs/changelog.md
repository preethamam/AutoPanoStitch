# Version history

[Back to the README](../README.md). Plans for the next version are under [Future work](#future-work).

* [AutoPanoStitch release 4.0.0](https://github.com/preethamam/AutoPanoStitch/releases/tag/4.0.0):

  **New**

  * Object-oriented MATLAB version in `matlab/oop`, see [MATLAB](matlab.md#object-oriented-version).
  * C++ version in `cpp`, see [C++](cpp.md), and Python version in `python`, see [Python](python.md). Both read their settings from `inputs.yaml`.
  * Image sets in [HDF5 and Arrow files](image-sets.md#image-sets-in-hdf5-and-arrow-files), lists of image sets (`files.setList`) and the full brightness range of 16-bit images.
  * MEX functions for [macOS and Linux](matlab.md#compile-the-mex-functions-on-macos-and-linux), which makes global matching available there.
  * `input.parallel.imageSets` stitches several small image sets at the same time (`'auto'` by default; `1`: one after another).
  * `input.matching.useGPU = true` runs pairwise matching on the GPUs. It compares all features, so the matches do not change between runs.
  * Sparse [bundle adjustment](bundle-adjustment.md) for large panoramas, from 100 images on in Python and C++ and from 1,000 in MATLAB.
  * Tests for the functional version: `runAllTests` in the folder `tests`.
  * Documentation in the folder `docs`, with a much shorter README, and new examples in the [gallery](gallery.md).

  **Changed**

  * The settings in `inputs.m` are grouped by stage and renamed, see the table below. An `inputs.m` from an older release does not work any more. On/off settings are `true` or `false` instead of 1 or 0.
  * Global matching is the default (`input.matching.pairwise = false`). Set it to `true` to do without the MEX functions and the OpenCV DLL.
  * Folders: `MATLAB/Procedural Program` is now `matlab/functional`, and `opencv_world4120.dll` is in the root folder of the project.
  * The image outlines follow the border of the warped images pixel by pixel, and their line width grows with the panorama. Panoramas above 715 megapixels are annotated, too.
  * The canvas of the orthographic, vedutismo and fisheye projections leaves out hidden points, so panoramas can move by a fraction of a pixel.
  * `main.m` calls the new functions `stitchImageSets` and `stitchImageSet`. `cropNsavePanorama` is now `savePanorama`.

  **Faster, with less memory**

  * RANSAC, bundle adjustment, image loading, block gains, the filter of global matching and the exhaustive search for binary features are faster, with the same result.
  * The `'kdtree'` search stops after the 200 most promising candidates, as in Lowe's SIFT paper. It is much faster, but misses 1-3% of the matches of the exact search. In MATLAB, this needs a new MEX function; without it, the old, slow search runs.
  * The workers share the features in a temporary file, and pictures are released as soon as they are saved. Image sets stitched at the same time use much less GPU memory.

  **Fixed**

  * RANSAC could lose an image pair with more than about 46,000 matches.
  * `estimateTransformationRANSAC` with `'rigid'` changed the scale. Panoramas are not affected.
  * Global matching stopped with an error for some binary features (BRISK, ORB) and for sets with fewer features than `input.matching.k`.
  * `matchFeaturesScratch` stopped with an error when an image had no features, or only one with the `'kdtree'` search.
  * `input.verification.showMatches` had no effect.

  **New names of the settings** (all are fields of `input`)

    | Old name                                                                                 | New name                                                                                                                           |
    | ---------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
    | `folderPath`, `folderName` (variables)                                               | `files.imageFolder`, `files.subfolder`                                                                                         |
    | `imageSaveFolder`, `writeCommandWindowOutput`                                        | `files.saveFolder`, `files.writeLog`                                                                                           |
    | `numCores`, `poolType`, `maxGPUs`                                                  | `parallel.numWorkers`, `parallel.poolType` (`'processes'` instead of `'numcores'`), `parallel.maxGPUs`                   |
    | `imageAutoOrientation`, `heightLimit`, `widthLimit`                                | `images.autoOrientation`, `images.maxHeight`, `images.maxWidth`                                                              |
    | `detector`, `Sigma`, `NumLayersInOctave`, `ContrastThreshold`, `EdgeThreshold` | `features.detector`, `features.sigma`, `features.layersInOctave`, `features.contrastThreshold`, `features.edgeThreshold` |
    | `matchFeaturesPairwise`, `useMATLABFeatureMatch`                                     | `matching.pairwise`, `matching.useMATLAB`                                                                                      |
    | `Ratiothreshold`, `Matchingthreshold`                                                | `matching.maxRatio`, `matching.threshold`                                                                                      |
    | `Matchingmethod`, `ApproxFloatNNMethod`                                              | `matching.method`, `matching.nearestNeighbor`                                                                                  |
    | `k`, `BFMatch`                                                                       | `matching.k`, `matching.bruteForce`                                                                                            |
    | `useMATLABImageMatching`, `imageMatchingMethod`, `mBrownLowe`                      | `verification.useMATLAB`, `verification.method`, `verification.maxCandidates`                                                |
    | `maxIter`, `maxDistance`, `inliersConfidence`                                      | `verification.maxTrials`, `verification.maxDistance`, `verification.confidence`                                              |
    | `showAdjacencyGraph`, `showKeypointsPlot`                                            | `verification.showGraph`, `verification.showMatches`                                                                           |
    | `maxIterLM`, `lambda`, `sigmaHuber`, `MaxMatches`                                | `adjustment.maxIterations`, `adjustment.lambda`, `adjustment.huberSigma`, `adjustment.maxMatches`                          |
    | `residualOneDirection`, `focalEstimateMethod`                                        | `adjustment.oneDirection`, `adjustment.focalMethod`                                                                            |
    | `verboseLM`, `verboseInitRKf`                                                        | `adjustment.verbose`, `adjustment.verboseInit`                                                                                 |
    | `straightenPanoramas`, `straighteningUpangleT`, `straighteningThetaT`              | `straightening.enabled`, `straightening.upAngles`, `straightening.maxRotation`                                               |
    | `cameraMotion`, `panoramaProjection`, `renderFullSize`                             | `panorama.cameraMotion`, `panorama.projection`, `panorama.fullSize`                                                          |
    | `panoramaScale`, `maxPanoramaWidth`, `maxPanoramaHeight`, `canvasColor`          | `panorama.scale`, `panorama.maxWidth`, `panorama.maxHeight`, `panorama.canvasColor`                                        |
    | `planarView`, `fullPlanarPanorama`, `planarWideAction`                             | `panorama.planarView`, `panorama.planarFullHeight`, `panorama.planarWideAction`                                              |
    | `gainCompensation`, `sigmaN`, `sigmag`, `blockGains`                             | `gains.enabled`, `gains.sigmaN`, `gains.sigmaG`, `gains.perBlock`                                                          |
    | `blending`, `seamFinder`, `seamBands`, `seamBase`                                | `blending.method`, `blending.seamFinder`, `blending.seamBands`, `blending.seamBase`                                        |
    | `bands`, `MBBsigma`                                                                  | `blending.bands`, `blending.sigma`                                                                                             |
    | `imageWrite`, `displayPanoramas`, `imageFormat`, `jpegQuality`                   | `output.save`, `output.show`, `output.format`, `output.jpegQuality`                                                        |
    | `showPanoramaImgsNums`, `showCropBoundingBox`                                        | `output.imageNumbers`, `output.imageOutlines`                                                                                  |
    | `cropPanorama`, `blackRange`, `whiteRange`                                         | `output.crop`, `output.blackRange`, `output.whiteRange`                                                                      |

  The older entries below use the names of their time.
* [AutoPanoStitch release 3.4.1](https://github.com/preethamam/AutoPanoStitch/releases/tag/3.4.1):

  * Comparison with AutoStitch, the OpenCV Stitcher and OpenPano on 22 image sets. No code changes.
* [AutoPanoStitch release 3.4.0](https://github.com/preethamam/AutoPanoStitch/releases/tag/3.4.0):

  * `input.cameraMotion = 'auto'` chooses the motion of a flat scan (`'translation'`, `'planar'`, `'planarSkew'` or `'planarPerspective'`) with the Bayesian information criterion (BIC). Before, it always used `'planarPerspective'`. File names contain the chosen motion.
  * Flat scans are detected more reliably: the limit for focal length / image size is 4 instead of 5. A narrow panorama taken with a long lens (about 145 mm or more, full-frame equivalent) can be taken for a flat scan; use `'rotating'` for it.
  * `estimateTransformationRANSAC` no longer turns all MATLAB warnings on.
* [AutoPanoStitch release 3.3.0](https://github.com/preethamam/AutoPanoStitch/releases/tag/3.3.0):

  **New**

  * `input.cameraMotion` replaces `input.AutoPlanar` and adds the planar models `'planar'`, `'planarSkew'` and `'translation'`. Use `'auto'` instead of `true` and `'rotating'` instead of `false`.
  * `input.panoramaProjection = "auto"`, the new default, chooses a planar, cylindrical or spherical projection. Set `"spherical"` for the previous default.
  * 13 new projections: `"mercator"`, `"vedutismo"` (Panini), `"fisheye"`, `"circularFisheye"`, `"orthographic"`, `"transverseCylindrical"`, `"transverseSpherical"`, `"transverseMercator"`, `"transverseVedutismo"`, `"stereographicDown"`, `"littlePlanet"`, `"cubeFace"` and `"fullSphere"`.
  * `input.renderFullSize = true` renders the panorama from the original images, after aligning them at a reduced size.
  * Multiband blending can cut seams between the images (`input.seamFinder = 'graphcut'`, the new default), so parallax and moving objects no longer appear twice. `'none'` blends as before. `input.blockGains`, `input.seamBands` and `input.seamBase` set the details.
  * `input.panoramaScale`, `input.maxPanoramaWidth` and `input.maxPanoramaHeight` set the size of the panorama.

  **Changed**

  * Rendering is several times faster and uses all supported GPUs (`input.maxGPUs` limits the number). Panoramas that do not fit into the GPU memory are blended in tiles.
  * Panoramas are saved but not shown by default, as JPEG (`input.imageFormat = 'jpg'`), with a second copy that has image numbers and outlines.
  * File names contain the camera motion instead of the transformation type, e.g. `spherical_rotating_1_1_<set name>.jpg`.
  * The canvas ends exactly at the outermost image pixels, without a black margin.
  * Flat scans use the same gain compensation as rotating cameras.
  * `input.showPanoramaImgsNums` and `input.showCropBoundingBox` work independently of each other.
  * Renamed: `input.panorama2DisplaynSave` is now `input.panoramaProjection`.
  * Removed: `input.transformationType` (pairs are always matched with a projective transform), `input.resizeImage` (set `input.heightLimit` and `input.widthLimit` to `Inf` instead), `input.resizeStitchedImage`, `input.useMATLABImwarp`, `input.ApproxNumTables`, `input.ApproxBitsPerKey` and `input.ApproxProbes`.

  **Fixed**

  * Captions, scale bars, logos and time stamps printed on every image no longer align the images.
  * Wrong matches between images with a narrow overlap are found and dropped.
  * Photos with the rare mirrored EXIF orientations 5 and 7 are loaded upright.
  * Automatic cropping no longer runs up to 2 pixels past the found rectangle.
  * `estimateTransformationRANSAC` fits rotated images with `'similarity'` and `'rigid'`, and `estimateTransformationMLESAC` no longer stops with an error when it finds no valid model.
* [AutoPanoStitch release 3.2.3](https://github.com/preethamam/AutoPanoStitch/releases/tag/3.2.3): Added `opencv_world4120.dll` for global matching on 64-bit Windows. No code changes.
* [AutoPanoStitch release 3.2.2](https://github.com/preethamam/AutoPanoStitch/releases/tag/3.2.2): New thumbnail on the MATLAB File Exchange. No code changes.
* [AutoPanoStitch release 3.2.1](https://github.com/preethamam/AutoPanoStitch/releases/tag/3.2.1): Documentation only. No code changes.
* [AutoPanoStitch release 3.2.0](https://github.com/preethamam/AutoPanoStitch/releases/tag/3.2.0):

  * Bundle adjustment: rewritten as `bundleAdjustmentRKfFast` (rotation and focal length) and `bundleAdjustmentHFast` (planar homography). Safeguards keep the focal length from collapsing, which used to give tiny or distorted panoramas.
  * Planar scenes: `input.AutoPlanar` detects a camera moving over a flat scene.
  * Image matching: `imageMatching` also finds the individual panoramas, and keeps a weak image pair that closes a loop.
  * Rendering: added `input.planarView`, `input.fullPlanarPanorama` and `input.planarWideAction`. The canvas is never wider than 360 degrees. Planar and stereographic panoramas above 50 megapixels are scaled down instead of cropped.
  * Annotations: image outlines continue correctly across the cut of a 360-degree panorama.
  * Straightening: vertical panoramas are straightened, too.
  * Image loading: added `input.imageAutoOrientation`. Resizing keeps the aspect ratio of every image.
  * Defaults: `input.maxIter` is now 1000 and `input.MaxMatches` is 500.
  * Fixed: `matchFeaturesScratch` failed with `'Exhaustive'` on non-binary features such as SIFT.
  * The Optimization Toolbox is no longer required.
  * Removed: `input.forcePlanarScan` and `input.resizeImagePanoramaCluster`.
* [AutoPanoStitch release 3.0.0](https://github.com/preethamam/AutoPanoStitch/releases) and later: Bundle adjustment solves for all camera parameters, [θ1,θ2,θ3,f], jointly.
* [AutoPanoStitch release 2.9.2](https://github.com/preethamam/AutoPanoStitch/releases/tag/2.9.2) and earlier: Bundle adjustment of the homography matrix.

## Future work

Planned for version 4.1.0:

**Image sets with thousands of images,** for example from one large HDF5 or Arrow file. The size of the file is not a problem today, but time and memory grow with the number of images in one set. The largest Arrow set tested has 235 images. If a file holds many separate scenes, save each scene in its own folder.

* **Image pairs:** keep only the pairs with matches instead of all possible ones.
* **Bundle adjustment:** avoid adjusting all images again after each added image.
* **Matching:** search the features in parts if they do not fit into the memory.
* **Images:** do not keep all of them in memory, and warn before the memory runs out.

**Large panoramas:** save them in the Large Document Format of Photoshop (`.psb`), with up to 300,000 pixels per side.

**More accurate alignment**

* **Full-size refinement:** with `input.panorama.fullSize = true`, locate the matched points again in the original images and adjust once more.
* **Lens distortion:** estimate it in the bundle adjustment and correct it in the panorama.
* **Parallax:** align the overlaps locally, so that fewer objects look broken or appear twice.
