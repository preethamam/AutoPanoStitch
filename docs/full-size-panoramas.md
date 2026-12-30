# Full-size panoramas

[Back to the README](../README.md)

The images are always aligned at a reduced size, at most 800 x 800 pixels by default (`input.images.maxHeight`, `input.images.maxWidth`). Feature detection, matching and bundle adjustment all use these reduced images. The panorama can be made from either size:

* `input.panorama.fullSize = false` (default): from the reduced images.
* `input.panorama.fullSize = true`: from the original images. The estimated cameras are scaled to the original sizes, and the originals are warped and blended. Nothing is matched or adjusted again at full size.

In `inputs.yaml`, for the C++ and Python versions, the settings have the same names without `input.`.

Matching at full size is slower and can be less reliable: in a test, only 2 of the 5 images of the set Cafe were linked.

## How the cameras are scaled

Every image `k` has its own scaling matrix, made from the ratios of original to reduced width (`sx`) and height (`sy`). Sets with images of different sizes therefore work, too.

```
S_k = [ sx  0   0.5 (1 - sx)
        0   sy  0.5 (1 - sy)
        0   0   1            ]
```

The terms with 0.5 are needed because the center of the first pixel is at 1 in MATLAB: `x_new = s (x_old - 0.5) + 0.5`. In C++ and Python it is at 0, so the terms have the opposite sign.

* **Rotating camera:** the camera matrix is scaled, `K_full = S_k * K`. This changes the focal length and the image center. The rotation `R` does not depend on the image size and stays the same. No homographies are scaled, because the panorama is rendered directly from `K` and `R`.
* **Flat scene:** the homography from image `k` to the reference image is scaled on both sides, `H_full = S_ref * H * inv(S_k)`. The panorama grows by the scale of the reference image.

The MATLAB code is in [scaleCamerasToImages.m](../matlab/functional/rendering/scaleCamerasToImages.m).

## Accuracy

**The scaling adds no error, however many images there are.** Each camera is scaled on its own, so nothing is passed on from one image to the next.

**Errors of the alignment are magnified with the images.** An error of 0.5 pixels in the reduced images becomes about 2 pixels at 4 times the size, and 3.75 pixels for originals 6000 pixels wide that were aligned at 800 pixels.

* **Many images:** small errors can add up along a long chain of images. Bundle adjustment adjusts all cameras together and spreads the errors out. Closed loops and grids with many overlaps hold the images in place best, long open strips least. Flat scans with a projective motion can drift the most. Such drift mostly bends or stretches the panorama as a whole; ghosting depends on the error between overlapping images.
* **Lens distortion and parallax** are not modeled. The misalignment they cause is magnified, too, and more images do not average it out.

The full-size alignment was checked by eye on small sets only. It has not been measured for sets with hundreds or thousands of images.

## If you see ghosting at full size

1. Raise `input.images.maxHeight` and `input.images.maxWidth` to align on larger images, for example from 800 to 1600. This halves the magnification and usually reduces the error as well. Matching takes longer and the links between the images can change, so check that no image is missing.
2. Keep `input.blending.seamFinder = 'graphcut'` (default), which hides small misalignments by cutting around them.
3. For large sets, check the overlaps at 100% zoom, above all far from the reference image and where a loop closes.

More accurate alignment is planned, see [Future work](changelog.md#future-work).
