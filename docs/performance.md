# Speed and GPU memory

[Back to the README](../README.md)

Measured with the default `inputs.m`, without saving the panoramas, on one PC: AMD Ryzen Threadripper 2950X (16 cores), 128 GB RAM, four NVIDIA GeForce RTX 2080 Ti (11 GB each), Windows 11, MATLAB R2025b and 32 workers. Most values come from one or two runs, so expect some variation.

## Large image sets

Total time in MATLAB, from loading the images to the blended panorama, with pairwise matching on the GPUs (`input.matching.pairwise = true`). For global matching, the default, see [Speed of the MATLAB version](#speed-of-the-matlab-version).

| Image set      | Images | First set of a session | Later sets | Matching, one GPU | Matching, four GPUs | Bundle adjustment |
| -------------- | ------ | ---------------------- | ---------- | ----------------- | ------------------- | ----------------- |
| Grand Canyon 1 | 35     | 21 s                   | 13 s       | 9.5 s             | 4.1 s               | 2.1 s             |
| Rio            | 56     | 33 s                   | 23 s       | 15.1 s            | 6.9 s               | 5.3 s             |

Matching starts on one GPU. The others take about 11 s to start, once per MATLAB session, so they join only when there is enough work.

The image numbers and outlines of 35 images on a panorama of 308 megapixels take about 14 s with a GPU and 32 s without.

## Many small image sets

`input.parallel.imageSets` sets how many small sets (up to `input.parallel.largeSet` images) are stitched at the same time. Total time for 32 small sets:

| `imageSets` | 1    | 4    | 8 (`'auto'` with four GPUs) | 16   |
| ------------- | ---- | ---- | ----------------------------- | ---- |
| Time          | 40 s | 21 s | 18 s                          | 23 s |

* **Many small sets:** use `'auto'`, which means two sets per GPU, or two without a GPU. On Windows it chooses fewer if less than 5 GB of RAM are free per set.
* **A number of your own:** at most the number of workers, but higher values than `'auto'` were slower here. Each worker needs 2-5 GB of RAM, which is not checked: a test with 32 sets used up nearly all of the 128 GB and was stopped.
* **A single small set:** use `1`. With any other value it runs on one worker, and its panorama is not shown, even with `input.output.show = true`.

## GPU memory

Highest memory use of each GPU, including the memory that MATLAB keeps reserved:

| Case                              | First GPU  | Each other GPU |
| --------------------------------- | ---------- | -------------- |
| Church (3 images)                 | 0.6 GB     | not used       |
| Rio (56 images), first set        | 4 GB       | not used       |
| Rio (56 images), all GPUs working | 4 GB       | 3-6 GB         |
| 8 small sets at the same time     | about 1 GB | about 1 GB     |

The GPUs are managed automatically:

* **Which GPUs:** an image set uses one GPU, and more only for large matching jobs and panoramas. Sets stitched at the same time use one GPU each. `input.parallel.maxGPUs` limits the number of GPUs that work on one set.
* **How much memory:** matching and blending adapt to the free GPU memory, so very large panoramas can use more than the table shows.
* **Not enough memory:** blending tries smaller tiles and then the CPU, and matching switches to the CPU with a warning.
* **Limitation:** sets stitched at the same time do not coordinate their memory. If the GPUs fill up, use a smaller `input.parallel.imageSets`.

## All image sets

All 170 image sets (2-90 images each, 2370 images) with each version, on the same PC, with saving, global matching and several sets at the same time (`imageSets = 'auto'`). The times are ranges of at least two runs:

| Version                 | Panoramas | Time                              | Large sets (more than 10 images) |
| ----------------------- | --------- | --------------------------------- | -------------------------------- |
| MATLAB, functional      | 192       | 1130-1331 s (about 19-22 minutes) | one after another                |
| MATLAB, object-oriented | 193       | 1082-1118 s (about 18-19 minutes) | one after another                |
| C++                     | 192       | 96-98 s (less than 2 minutes)     | at the same time                 |
| Python                  | 193       | 105-112 s (about 2 minutes)       | at the same time                 |

The number of panoramas varies slightly because matching and RANSAC use random numbers.

### Why the times differ

* **C++ is the fastest.** It is compiled, starts at once, and its threads share the images without copying them. It stitches up to 8 sets at the same time (with four GPUs), the largest first, and needs up to 13 GB of RAM for this. The number of sets matters because OpenCV builds the search trees for matching on one thread.
* **Python is almost as fast.** It also stitches up to 8 sets at the same time, in separate processes. The slow parts run in functions compiled with Numba, in OpenCV and on the GPUs.
* **MATLAB is the slowest.** It stitches the large sets one after another, and each of them takes longer:
  * Matching takes about 15 s of the 31-34 s for Rio, against about 3 s in C++ and Python, although all versions use the search trees of OpenCV.
  * Images and features are copied between its workers, which are separate processes.
  * Fewer steps run in parallel; the bundle adjustment, for example, runs in one process.
  * Steps with many small calculations have more overhead than compiled code.
* **Both MATLAB versions are about equally fast.** The same version varied by up to 18% between two runs.

The shares of the MATLAB causes other than matching were not measured separately.

## Speed of the MATLAB version

Same PC, default settings (global matching), MATLAB R2025b with 32 workers, range of three runs per version in one MATLAB session. The workers were already started:

| Image sets                            | Images | Functional | Object-oriented |
| ------------------------------------- | ------ | ---------- | --------------- |
| Rio, without saving                   | 56     | 31-36 s    | 33-39 s         |
| Rio, without saving and without a GPU | 56     | 37-44 s    | 40-49 s         |
| Grand Canyon 1, without saving        | 35     | 22-23 s    | 22-23 s         |

The first set of a session takes the longest: Rio needs 4-9 s more than in the following runs. The GPU speeds up only the rendering here, because global matching runs on the CPU. For the time of all 170 sets, see [All image sets](#all-image-sets).

## Speed of the C++ version

Same PC, default settings, without saving the panoramas, one run or the range of several:

| Image sets     | Images | Panorama           | Time      |
| -------------- | ------ | ------------------ | --------- |
| Rio            | 56     | 7530 x 1804 pixels | 6.0-7.6 s |
| Grand Canyon 1 | 35     | 4001 x 881 pixels  | 5.3-5.8 s |

About 0.6 s of each run is the start of the four GPUs. For the time of all 170 sets, see [All image sets](#all-image-sets).

## Speed of the Python version

Same PC, default settings, Python 3.13, one run or the range of several. The functions were already compiled:

| Image sets                            | Images | Time      |
| ------------------------------------- | ------ | --------- |
| Rio, without saving                   | 56     | 6.4-6.7 s |
| Rio, without saving and without a GPU | 56     | 7.6-7.7 s |
| Grand Canyon 1, without saving        | 35     | 6.3-6.5 s |

Python itself needs 1-2 s more to start. For the time of all 170 sets, see [All image sets](#all-image-sets).

On Windows, the program lets OpenCV take its memory from oneTBB, because the threads otherwise wait for each other. To switch this off, set the environment variable `AUTOPANOSTITCH_SYSTEM_ALLOCATOR=1`; Rio then takes about twice as long.
