# Image sets

[Back to the README](../README.md)

## Image sets in HDF5 and Arrow files

All versions read these files. The folder of an image set can hold one of the following; the program finds out by itself which one it is, in this order:

| Folder contains                                               | Content                                                                                                                                                                                                                            |
| ------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Image files                                                   | JPEG, PNG and TIFF; the MATLAB versions also read the other formats of `imread`                                                                                                                                                  |
| One HDF5 file (`.h5`, `.hdf5`)                            | Whole image files, not pixels: `data` (all files one after another, `uint8`), `offsets` (start of each file, and the end of the last one) and `names`. The Python version needs `h5py`, which is in `requirements.txt` |
| Arrow files (`.arrow`), also in a subfolder named `train` | Data sets saved with the library `datasets` of Hugging Face, with a column of the type `Image` (fields `bytes` and `path`), not compressed. All files of the folder are one image set. No other library is needed          |

The panoramas are the same as from the single image files. Upper and lower case of the extensions do not matter (`.H5` works, too). Other container files, such as `.he5`, `.feather` and `.parquet`, are not read.

`files.setList` (`input.files.setList` in the functional and `settings.Files.SetList` in the object-oriented MATLAB version) names a text file that selects the image sets, for example from several folders. It has one folder per line, as a full path or starting at `files.imageFolder`; empty lines and lines with `#` at the start are left out. The number of a set is then its position in this list. For example, in C++ or Python:

```bash
autopanostitch --files.imageFolder "D:/Data sets" --files.setList sets.txt --files.saveFolder results
```

### Images with 16 bits

16-bit images are reduced to 8 bits with one brightness range for all 16-bit images of a set, which leaves out the darkest and the brightest 0.1% of the pixels. Microscopes and other scientific cameras often use only a small part of the 65,536 values. Images with 8 bits do not change. All versions use the same formula.

## Image stitching/panorama datasets

During my Ph.D., I compiled image sets for `planar`, `cylindrical`, `spherical` and full `360 x 180-degree` panoramas, to challenge automatic stitching methods.

All of them are public. Some are from my Ph.D. studies (especially those on cracks), and most were downloaded from the internet. I do not remember the names of all providers, but I acknowledge their work and am thankful to all of them!

### Samples

The [AutoPanoStitch Stitching Datasets Compilation](https://1drv.ms/f/s!AlFYM4jwmzqrtaBpxVMpJegvN9QVZw?e=UIaYug) has more than 150 image sets to download, and I will add other interesting and challenging ones. It is meant for qualitative analysis; for quantitative analysis, I recommend the [Quantitative Image Stitching Datasets](https://github.com/visionxiang/Image-Stitching-Dataset).

| Type         | Images                                                                                 |
| ------------ | -------------------------------------------------------------------------------------- |
| CMU          | ![dataset_samples_CMU0](../assets/dataset_samples/dataset_samples_CMU0.png)               |
| Grand Canyon | ![dataset_samples_grandcanyon](../assets/dataset_samples/dataset_samples_grandcanyon.png) |
| Shanghai     | ![dataset_samples_shanghai](../assets/dataset_samples/dataset_samples_shanghai.png)       |
| UCSB         | ![dataset_samples_ucsb4](../assets/dataset_samples/dataset_samples_ucsb4.png)             |
| Yellowstone  | ![dataset_samples_yellowstone](../assets/dataset_samples/dataset_samples_yellowstone.png) |
| Rio          | ![dataset_samples_rio](../assets/dataset_samples/dataset_samples_rio.png)                 |
