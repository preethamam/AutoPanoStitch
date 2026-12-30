# Bundle adjustment

[Back to the README](../README.md)

Matching tells how two neighboring images fit together. If the images were simply attached one after another, small errors would add up, and a full turn would not close. Bundle adjustment moves all cameras together until the matches of all image pairs fit as well as possible. All four versions use the same method.

In short:

* It is based on Brown and Lowe, with [changes](#bundle-adjustment-compared-with-brown-and-lowe) for wide and 360-degree panoramas.
* It adjusts turning cameras and four kinds of flat scenes.
* Large panoramas use a sparse solver, tested with synthetic grids of up to 250,000 images.
* With real images, adding them one after another sets the limit, long before that number.

## How a panorama is adjusted

1. **Start with the best connected image.** It is the reference image: its rotation stays at the identity matrix (`R = I`), and only its focal length is adjusted. In a flat scene, its whole homography is the identity matrix. Straightening later turns all cameras together, so its final rotation can differ.
2. **Add the best matching image.** Its first rotation is fitted to the matches with all images already added.
3. **Adjust all cameras added so far** with up to 10 Levenberg-Marquardt steps. They reduce the distances between the matched points, in pixels in both images. The Huber error function limits the influence of wrong matches.
4. **Repeat** steps 2 and 3 until all images are added, then adjust everything once more with up to 100 steps.

## Turning camera or flat scene

What is adjusted depends on how the camera moved (`input.panorama.cameraMotion`):

| Camera motion       | Values per image | Adjusted                                             |
| ------------------- | ---------------- | ---------------------------------------------------- |
| `rotating`          | 4                | Three rotation angles and the focal length           |
| `translation`       | 2                | Shift                                                |
| `planar`            | 4                | Shift, rotation and scale                            |
| `planarSkew`        | 6                | As `planar`, with skew and unequal scale             |
| `planarPerspective` | 8                | As `planarSkew`, with perspective (full homography) |

With `'auto'`, the program starts with a turning camera. If the focal length exceeds 4 times the image size and the panorama spans less than 60 degrees, the scene is probably flat, and all four flat motions are fitted. The Bayesian information criterion (BIC) selects the simplest one that explains the matches well.

## Bundle adjustment compared with Brown and Lowe

The bundle adjustment (`bundleAdjustmentRKfFast`) is based on Section 4 of [Brown and Lowe (2007)](https://link.springer.com/article/10.1007/s11263-006-0002-3).

**Same as the paper**

| Topic                      | Paper and AutoPanoStitch                                                                         |
| -------------------------- | ------------------------------------------------------------------------------------------------ |
| Camera parameters          | Three rotation angles and one focal length per image, [θ1,θ2,θ3,f]                            |
| Residual (Eq. 14-15)       | Distance between a feature and its match projected from the other image, measured in both images |
| Error function (Eq. 16-17) | Sum of Huber errors over all matching image pairs, with σ = 2 pixels for the final solution     |
| Solver (Eq. 18-19)         | Levenberg-Marquardt, damped with σ_θ = π/16 and σ_f = mean focal length / 10                 |
| Linear system (Eq. 24-25)  | Built directly from the image pairs, without forming the full Jacobian                           |
| Order of images            | Added one by one, best match first, with all cameras optimized after each addition               |

**Different from the paper**

| Topic                           | Paper                                      | AutoPanoStitch                                                                                                                           |
| ------------------------------- | ------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------- |
| Rotation of a new image         | Copied from the best matching image        | Fitted to the matches with all images already added (the focal length is copied, as in the paper)                                        |
| Huber σ while images are added | Infinite                                   | 2 pixels (`input.adjustment.huberSigma`)                                                                                               |
| Rotation update                 | Derivative of the rotation vector (Eq. 23) | Small rotation multiplied onto the current one, with its exact derivative                                                                |
| Reference image                 | Not described as fixed                     | Rotation is fixed, only the focal length is optimized                                                                                    |
| Matches used                    | All consistent matches                     | Limited per image pair by `input.adjustment.maxMatches` (`Inf` uses all)                                                             |
| Accepted steps                  | The error must decrease                    | In addition, no focal length may change by more than a factor of 2, and no more points may fall behind a camera                          |
| Camera moving over a flat scene | Not covered                                | Detected automatically, switches to the planar model with the best BIC (`input.panorama.cameraMotion = 'auto'`), or chosen by the user |

The `'PaperExact'` option of `bundleAdjustmentRKfFast` (`false` by default) uses the paper's choices for the first four differences. It is only for comparison, because it can fail on wide and 360-degree panoramas. In the object-oriented MATLAB version, it is a property of `autopanostitch.adjustment.RotatingAdjuster`; Python and C++ do not have it.

## Lessons from difficult image sets

The method of the paper works well for most panoramas. These image sets needed more (measured during the development of the MATLAB version):

| Problem                                                                               | Solution                                                            | Before                        | After     |
| ------------------------------------------------------------------------------------- | ------------------------------------------------------------------- | ----------------------------- | --------- |
| The focal length collapsed, and the panorama was only a few pixels wide (Cracks sets) | Reject steps that change a focal length by more than a factor of 2  | 6 of 35 runs                  | 0 of 35   |
| The 360-degree panorama Grail was crooked                                             | Fit a new image to all its neighbors, not only to the best one      | 5 of 12 runs                  | 0 of 12   |
| Matches fell behind a camera while the loop was still open (Grail)                    | Reject steps that put more points behind a camera                   | Error of 155 pixels           | 1.1 pixels |

Together, they also reduced the error of the set Campus 2 from 40-46 to 1.5 pixels.

## Full and sparse equations

Every step solves a system of linear equations with one block for each pair of images, and only the blocks of linked images are not zero. In Aerial234, an aerial survey with 235 images and 844 links, these are 3.5%.

A full matrix stores the zeros, too: for 5,000 images, 3.2 GB for turning cameras and 12.8 GB for `planarPerspective`. The sparse solver leaves them out. It works for all camera motions, and the program switches to it by itself:

| Version            | Full matrix            | Sparse from  | Sparse solver                                            |
| ------------------ | ---------------------- | ------------ | -------------------------------------------------------- |
| MATLAB (both)      | Below 1,000 images     | 1,000 images | Sparse Cholesky factorization of MATLAB                  |
| C++                | Below 100 images       | 100 images   | Own block Cholesky factorization, without another library |
| Python             | Below 100 images       | 100 images   | The same as in C++, compiled by Numba                    |

The limit of MATLAB is higher because its full solver uses all processor cores, while those of C++ and Python use one.

**One solution of the equations, full / sparse.** Synthetic grids, each image linked to its neighbors to the right, below and diagonally:

| Images and motion                        | MATLAB         | C++             | Python          |
| ---------------------------------------- | -------------- | --------------- | --------------- |
| 100, `rotating`                          | 1.5 / 2.8 ms   | 1.8 / 0.5 ms    | 3.8 / 0.5 ms    |
| 240 (MATLAB: 235), `rotating`            | 6.2 / 8.6 ms   | 22 / 1.2 ms     | 60 / 2.1 ms     |
| 1,000, `rotating`                        | 157 / 55 ms    | 1,450 / 16 ms   | 7,470 / 27 ms   |
| 5,000, `rotating`                        | 14.7 / 0.76 s  | not run / 0.19 s | not run / 0.28 s |
| 1,000, `planarPerspective`               | 1.17 / 0.27 s  | 11.2 / 0.10 s   | 55.6 / 0.15 s   |

## Synthetic grids with up to 250,000 images

The bundle adjustment sees only camera positions and matched points, never pixels, so large tests need no photos:

* **True positions:** images of 800 x 600 pixels in a grid. For flat motions, they are 300 pixels apart in a row and 220 in a column, with a small random change. For `rotating`, the camera turns 9 degrees per column and 3 degrees per row, with a focal length of 2,000 pixels.
* **Matches:** every image is linked to its neighbors to the right, below and diagonally, with 150 random points per link (less those outside of the other image) and an error of 0.3 pixels (standard deviation).
* **Wrong start values:** positions are off by up to 2 pixels, or focal lengths by up to 2% and rotations by up to 0.3 degrees around each axis.

| Images  | Columns x rows | Links   |
| ------- | -------------- | ------- |
| 10,000  | 100 x 100      | 29,601  |
| 50,000  | 250 x 200      | 149,101 |
| 100,000 | 400 x 250      | 298,701 |
| 250,000 | 500 x 500      | 748,001 |

Time of one adjustment of all images together, and peak memory of the program:

| Images  | Motion              | MATLAB, functional | MATLAB, object-oriented | C++              | Python           |
| ------- | ------------------- | ------------------ | ----------------------- | ---------------- | ---------------- |
| 10,000  | `rotating`          | 13 s, 2.2 GB       | 10 s, 2.2 GB            | 4 s, 0.8 GB      | 6 s, 2.7 GB      |
| 10,000  | `translation`       | 15 s, 2.4 GB       | 13 s, 2.2 GB            | 1 s, 0.4 GB      | 2 s, 2.2 GB      |
| 10,000  | `planar`            | 23 s, 2.6 GB       | 20 s, 2.5 GB            | 4 s, 0.4 GB      | 8 s, 2.2 GB      |
| 10,000  | `planarSkew`        | 29 s, 3.0 GB       | 24 s, 2.8 GB            | 9 s, 0.5 GB      | 16 s, 2.3 GB     |
| 10,000  | `planarPerspective` | 48 s, 3.3 GB       | 38 s, 3.2 GB            | 39 s, 0.7 GB     | 45 s, 2.5 GB     |
| 50,000  | `rotating`          | 64 s, 7.2 GB       | 67 s, 7.2 GB            | 38 s, 4.0 GB     | 53 s, 5.9 GB     |
| 50,000  | `translation`       | 93 s, 7.9 GB       | 92 s, 7.5 GB            | 17 s, 1.9 GB     | 25 s, 4.0 GB     |
| 50,000  | `planar`            | 2.0 min, 8.8 GB    | 1.9 min, 8.4 GB         | 54 s, 2.3 GB     | 83 s, 4.0 GB     |
| 50,000  | `planarSkew`        | 3.1 min, 10.2 GB   | 3.1 min, 9.8 GB         | 3.0 min, 3.0 GB  | 4.5 min, 4.7 GB  |
| 50,000  | `planarPerspective` | 3.9 min, 12.1 GB   | 4.1 min, 11.7 GB        | 41 min, 4.0 GB   | 25 min, 5.8 GB   |
| 100,000 | `rotating`          | 2.5 min, 13.2 GB   | 2.5 min, 13.2 GB        | 2.0 min, 6.3 GB  | 2.9 min, 10.0 GB |
| 100,000 | `translation`       | 3.5 min, 14.7 GB   | 3.2 min, 13.9 GB        | 44 s, 3.8 GB     | 73 s, 6.2 GB     |
| 100,000 | `planar`            | 5.0 min, 16.4 GB   | 5.0 min, 15.7 GB        | 3.5 min, 4.8 GB  | 5.2 min, 6.2 GB  |
| 100,000 | `planarSkew`        | 6.0 min, 19.3 GB   | 5.6 min, 18.6 GB        | 9.0 min, 6.3 GB  | 14 min, 7.9 GB   |
| 100,000 | `planarPerspective` | 12 min, 23.0 GB    | 11 min, 22.3 GB         | 41 min, 8.5 GB   | 51 min, 10.3 GB  |
| 250,000 | `rotating`          | 5.5 min, 31.3 GB   | 5.7 min, 31.4 GB        | 8.2 min, 20.0 GB | 11 min, 22.5 GB  |
| 250,000 | `translation`       | 7.3 min, 34.1 GB   | 7.1 min, 32.3 GB        | 3.3 min, 9.9 GB  | 4.8 min, 12.9 GB |
| 250,000 | `planar`            | 12 min, 38.4 GB    | 11 min, 36.5 GB         | 17 min, 12.8 GB  | 22 min, 13.4 GB  |
| 250,000 | `planarSkew`        | 14 min, 46.2 GB    | 14 min, 44.3 GB         | 41 min, 17.5 GB  | 56 min, 18.6 GB  |
| 250,000 | `planarPerspective` | 25 min, 55.5 GB    | 25 min, 53.6 GB         | 3.0 h, 24.2 GB   | 7.1 h, 26.0 GB   |

Every run found the true positions: the corners of linked images were at most 1.9 pixels off, and usually less than 0.3. Several runs shared the computer, so the times are approximate. The number of steps varies with the random data: for 250,000 images and `planarPerspective`, C++ needed 5 and Python 8. MATLAB is ahead for most of the largest grids because its sparse solver uses all processor cores, while that of C++ and Python uses one. In return, it needs more memory.

These times do not include matching, adding the images one after another and rendering.

**Try it yourself.** The unit tests of all versions adjust a grid of 40 x 26 = 1,040 images for every camera motion. The environment variable `AUTOPANOSTITCH_GRID`, which only these tests read, sets another number of columns and rows. `100x100` takes minutes, `400x250` up to an hour and `500x500` several hours; expect about as much memory as in the table above.

Time of these unit tests, including making the grid and checking the result:

| Images, motion                 | MATLAB, functional | MATLAB, object-oriented | C++     | Python  |
| ------------------------------ | ------------------ | ----------------------- | ------- | ------- |
| 10,000, `rotating`             |                    | 92 s                    | 13 s    | 18 s    |
| 10,000, `translation`          |                    | 27 s                    | 2 s     | 13 s    |
| 10,000, `planar`               |                    | 44 s                    | 7 s     | 18 s    |
| 10,000, `planarSkew`           |                    | 57 s                    | 11 s    | 26 s    |
| 10,000, `planarPerspective`    |                    | 64 s                    | 30 s    | 50 s    |
| **10,000, all five motions**   | 4.9 min            | 4.7 min                 | 64 s    | 2.1 min |
| 100,000, `rotating`            |                    | 19 min                  | 8.2 min | 14 min  |
| 100,000, `translation`         |                    | 2.6 min                 | 1.8 min | 2.3 min |
| 100,000, `planar`              |                    | 4.1 min                 | 3.1 min | 4.8 min |
| 100,000, `planarSkew`          |                    | 4.6 min                 | 9.3 min | 9.6 min |
| 100,000, `planarPerspective`   |                    | 5.9 min                 | 19 min  | 19 min  |
| **100,000, all five motions**  | 41 min             | 36 min                  | 41 min  | 50 min  |
| 250,000, `rotating`            |                    | 50 min                  | 38 min  | 56 min  |
| 250,000, `translation`         |                    | 6.6 min                 | 2.7 min | 6.7 min |
| 250,000, `planar`              |                    | 10 min                  | 13 min  | 21 min  |
| 250,000, `planarSkew`          |                    | 16 min                  | 40 min  | 58 min  |
| 250,000, `planarPerspective`   |                    | 17 min                  | 91 min  | 2.2 h   |
| **250,000, all five motions**  | 1.7 h              | 1.7 h                   | 3.1 h   | 4.5 h   |

The functional version checks all motions in one test, so only the total is known. The totals are sums; motions that ran at the same time finished sooner. Several tests shared the computer, so the times are approximate. They differ from the table above because the grids of these tests have less noise (`rotating`: none), which changes the number of steps, and because making and checking the grid is included.

```matlab
% MATLAB, in the folder matlab/functional
addpath(genpath(pwd))
setenv('AUTOPANOSTITCH_GRID', '100x100')
runtests('testBundleAdjustment', 'ProcedureName', 'testManyImages')
setenv('AUTOPANOSTITCH_GRID', '')    % back to 1,040 images

% MATLAB, in the folder matlab/oop
addpath('toolbox', 'toolbox/derived', 'tests')
setenv('AUTOPANOSTITCH_GRID', '100x100')
runtests('BundleAdjusterTest', 'ProcedureName', 'testMany*')
setenv('AUTOPANOSTITCH_GRID', '')
```

```powershell
# C++ and Python, in PowerShell (Linux and macOS: export AUTOPANOSTITCH_GRID=100x100)
$env:AUTOPANOSTITCH_GRID = "100x100"
./autopanostitch_tests --gtest_filter=*FindsMany*      # C++, in the folder of the compiled programs
pytest tests/test_adjustment.py -k finds_many          # Python, in the folder python
Remove-Item Env:AUTOPANOSTITCH_GRID                    # back to 1,040 images
```

## Time on real image sets

**Aerial234,** 235 images, the whole adjustment with both solvers. The solver that the program chooses by itself is in bold:

| Version                 | Full        | Sparse    | Sparse is        |
| ----------------------- | ----------- | --------- | ---------------- |
| MATLAB, functional      | **40-42 s** | 37-40 s   | About as fast    |
| MATLAB, object-oriented | **40-42 s** | 39-40 s   | About as fast    |
| C++                     | 6.3 s       | **1.7 s** | 3.8 times faster |
| Python                  | 22.6 s      | **2.0 s** | 11 times faster  |

C++ and Python adjusted the same 844 links; both MATLAB versions found 846 with their own matching (range of three runs). MATLAB gains almost nothing, because solving the equations is only a small part of its time.

**Ordinary image sets,** with the full matrix. Time of the whole stage, from finding the panoramas to the final cameras, range of three runs with default settings:

| Image set                          | Images | Motion found        | MATLAB     | C++         | Python      |
| ---------------------------------- | ------ | ------------------- | ---------- | ----------- | ----------- |
| Grand Canyon 1                     | 35     | `rotating`          | 2.3-3.4 s  | 0.07 s      | 0.16-0.18 s |
| Rio                                | 56     | `rotating`          | 6.4-7.1 s  | 0.15-0.16 s | 0.29-0.32 s |
| Cracks - Experiment 1              | 63     | `planarPerspective` | 3.6-5.5 s  | 0.17-0.20 s | 0.35-0.40 s |
| Faculty of Engineering parking lot | 80     | `rotating`          | 8.8-10.3 s | 0.24-0.27 s | 0.46-0.55 s |
| DendriticCrystal                   | 90     | `planar`            | 2.4-2.7 s  | 0.27-0.39 s | 0.41-0.43 s |

The MATLAB times are those of the object-oriented version. All times are from the PC described in [Speed and GPU memory](performance.md).

## Is the result the same?

* **Full and sparse agree.** The cameras of 19 real image sets differ by less than 1e-14, those of Aerial234 by at most about 1e-13.
* **Ordinary panoramas did not change.** With and without the sparse solver, the C++ program made 372 byte-identical pictures from 170 image sets.
* **Every camera motion is tested** in all versions: with both solvers on small [synthetic grids](#synthetic-grids-with-up-to-250000-images), and with the sparse solver on up to 250,000 images.

One limit remains: all cameras are adjusted again after each added image, which takes too long for thousands of images, see [Roadmap](roadmap.md).
