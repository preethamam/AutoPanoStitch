# Settings

[Back to the README](../README.md)

The names are those of `inputs.m`, the settings of the functional MATLAB version. In `inputs.yaml`, for the C++ and Python versions, they are the same without `input.`. In the object-oriented MATLAB version, every name starts with a capital letter: `input.matching.maxRatio` is `settings.Matching.MaxRatio`.

## Camera motion

`input.panorama.cameraMotion` tells how the camera moved between the images. Turning cameras are adjusted with rotation and focal length. This does not fit flat scenes such as flatbed scans or whiteboards, so these have their own models. Image pairs are always matched with a projective transform, whatever the camera motion.

The choices match those of Microsoft Image Composite Editor (ICE) and Adobe Photoshop:

| `input.panorama.cameraMotion` | Image Composite Editor        | Model                                             | Use it for                                  | Changes to each image                                                 |
| ------------------------------- | ------------------------------ | ------------------------------------------------- | ------------------------------------------- | --------------------------------------------------------------------- |
| `'auto'` (default)            | Auto-detect                    | Rotation, or one of the planar models below       | Mixed image sets                            | Rotating camera, or the best planar motion if a flat scan is detected |
| `'rotating'`                  | Rotating motion                | Rotation and focal length                         | Camera turned on the spot                   | Rotation and focal length                                             |
| `'planar'`                    | Planar motion                  | Similarity / Collage (Photoshop)                 | Flatbed scans, microscope images, collages  | Shift, rotation, scale                                                |
| `'planarSkew'`                | Planar motion with skew        | Affine                                            | Scans with unequal scale or shear           | As above, with skew                                                   |
| `'planarPerspective'`         | Planar motion with perspective | Projective (homography)                           | Walls, floors and whiteboards taken by hand | As above, with perspective                                            |
| `'translation'`               | -                              | Translation (shift only) / Reposition (Photoshop) | Images that must not be rotated or scaled   | Shift only                                                            |

With `'auto'`, a flat scan is aligned with all four planar motions, and the Bayesian information criterion (BIC) keeps the simplest one that fits well. The scores are printed.

If a planar solution is degenerate, `'auto'` keeps the rotation model, while `'planarPerspective'` and `'planarSkew'` fall back to the next simpler planar model with a message.

Flat panoramas ignore the projection and are not straightened. Their file name still starts with the chosen projection, e.g. `spherical_planarSkew_1_1_<set name>.jpg`.

## Projections

`input.panorama.projection` sets the projection of a rotating camera. For a flat perspective view, use `input.panorama.cameraMotion = 'rotating'` with `input.panorama.projection = "planar"`. `"auto"` (default) chooses from the angles that the images cover: planar if everything lies within 45 degrees of the center in each direction, cylindrical if the panorama is wider, and spherical if it also reaches more than 45 degrees above or below the horizon. Flat scenes are saved as planar.

These projections are available. `"all"` renders every one of them. Other programs use the names in the second column:

| `input.panorama.projection` | Other names                          | Shows                                                                           |
| ----------------------------- | ------------------------------------ | ------------------------------------------------------------------------------- |
| `"planar"`                  | Perspective, Rectilinear             | Straight lines stay straight; below 180 degrees                                 |
| `"cylindrical"`             |                                      | Vertical lines stay straight; up to 360 degrees wide                            |
| `"spherical"`               | Equirectangular                      | Any panorama, up to 360 x 180 degrees                                           |
| `"equirectangular"`         |                                      | The same as `"spherical"`                                                     |
| `"stereographic"`           |                                      | Round, seen from an input image; below 360 degrees                              |
| `"mercator"`                |                                      | Between cylindrical and spherical; up to 85 degrees above and below the horizon |
| `"vedutismo"`               | Panini                               | Wide views with little stretch; up to 120 degrees to each side                  |
| `"fisheye"`                 | Full frame fisheye                   | Everything, round; up to 180 degrees from the center                            |
| `"circularFisheye"`         | Circular fisheye                     | The same as `"fisheye"`                                                       |
| `"orthographic"`            |                                      | As a globe seen from afar; up to 90 degrees from the center                     |
| `"transverseCylindrical"`   |                                      | `"cylindrical"` for tall panoramas; up to 80 degrees left and right           |
| `"transverseSpherical"`     | Transverse equirectangular           | `"spherical"` for tall panoramas                                              |
| `"transverseMercator"`      |                                      | `"mercator"` for tall panoramas; up to 85 degrees left and right              |
| `"transverseVedutismo"`     | Transverse Panini                    | `"vedutismo"` for tall panoramas                                              |
| `"stereographicDown"`       | Stereographic down                   | Looking straight down                                                           |
| `"littlePlanet"`            | Little Planet, 300 deg Stereographic | The same as `"stereographicDown"`                                             |
| `"cubeFace"`                | Cube face, 90 deg Rectilinear        | The same as `"planar"`                                                        |
| `"fullSphere"`              | 360 x 180 deg Equirectangular        | The same as `"spherical"`                                                     |

A warning is printed when a projection leaves out parts of the images. Every panorama ends at the outermost image pixels, so the names that stand for a fixed frame in other programs give the same picture as the projection itself.

A `planar` projection cannot show a panorama that spans 180 degrees or more. By default, such panoramas are rendered as `cylindrical` with a warning (see `input.panorama.planarWideAction`). Use `input.panorama.planarView` and `input.panorama.planarFullHeight` to control the view direction and the height of the planar canvas.

## All settings

These files list and describe every setting with its default value. Apart from the folders, you can keep the defaults and change them only if needed.

| Version | File |
| --- | --- |
| MATLAB, functional | [`matlab/functional/inputs.m`](../matlab/functional/inputs.m) |
| MATLAB, object-oriented | [`matlab/oop/inputs.m`](../matlab/oop/inputs.m) |
| C++ and Python | [`inputs.yaml`](../inputs.yaml) |

## Known issues

These concern all versions. The guides for [MATLAB](matlab.md#known-issues), [C++](cpp.md#known-issues) and [Python](python.md#known-issues) list the issues of single versions.

1. **Parallax.** If the camera moves between the shots, near and far objects shift by different amounts, and no single camera model can align both. Objects can then look broken at the seams or, with `input.blending.seamFinder = 'none'`, appear twice.
2. **Lens distortion** is not modeled, so small misalignments can remain.
3. **Few or wrong matches** can split a set, lose an image or bend the panorama. Flat scans with a repeated pattern are the most likely to be linked wrongly, for example the set Cracks - Experiment 4 (dark). Increase `input.verification.maxTrials`, align at a higher resolution (`input.images.maxHeight`, `input.images.maxWidth`), or try another `verification.seed` (not in the functional MATLAB version; run the set again there).
4. **Long lenses and flat scans can be confused** with `input.panorama.cameraMotion = 'auto'`, because they look nearly the same. If a panorama comes out wrong, set the motion yourself: `'rotating'` for a turned camera, or one of the planar motions for a scan.
5. **Pairwise matching is strict.** With `input.matching.threshold = 1.5`, low-contrast scans can lose images; try 5 or more. Binary features (HARRIS, FAST, BRISK and ORB) need at least 10. Global matching, the default, does not use this setting.
6. **White image borders can leave dark bands** along the seams with `input.blending.seamFinder = 'graphcut'`. Crop the borders from the images, or use `'none'`.
