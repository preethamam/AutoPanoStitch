# Roadmap

[Back to the README](../README.md)

Planned for version 4.1.0:

**Image sets with thousands of images,** for example from one large HDF5 or Arrow file. The size of the file is not a problem today, but time and memory grow with the number of images in one set. The largest Arrow set tested has 235 images. If a file holds many separate scenes, save each scene in its own folder.

* **Image pairs:** keep only the pairs with matches instead of all possible ones.
* **Bundle adjustment:** avoid adjusting all images again after each added image. One adjustment of all images together already works for [synthetic grids of 250,000 images](bundle-adjustment.md#synthetic-grids-with-up-to-250000-images).
* **Matching:** search the features in parts if they do not fit into the memory.
* **Images:** do not keep all of them in memory, and warn before the memory runs out.

**Large panoramas:** save them in the Large Document Format of Photoshop (`.psb`), with up to 300,000 pixels per side.

**More accurate alignment**

* **Full-size refinement:** with `input.panorama.fullSize = true`, locate the matched points again in the original images and adjust once more.
* **Lens distortion:** estimate it in the bundle adjustment and correct it in the panorama.
* **Parallax:** align the overlaps locally, so that fewer objects look broken or appear twice.
