# AutoPanoStitch: Automatic panorama stitching in MATLAB, C++ and Python

[![View Automatic panoramic image stitcher (AutoPanoStitch) on File Exchange](https://www.mathworks.com/matlabcentral/images/matlab-file-exchange.svg)](https://www.mathworks.com/matlabcentral/fileexchange/105850-automatic-panoramic-image-stitcher-autopanostitch) [![Open in MATLAB Online](https://www.mathworks.com/images/responsive/global/open-in-matlab-online.svg)](https://matlab.mathworks.com/open/github/v1?repo=preethamam/AutoPanoStitch)

[Image stitching](https://en.wikipedia.org/wiki/Image_stitching) is the process of combining multiple images with overlapping fields of view into a single composite of wider coverage or higher resolution. Although best known for panoramic photography, it is an established technique in many scientific and engineering disciplines. In autonomous vision-based inspection, unmanned aerial vehicles and robotic platforms acquire close-range images of civil infrastructure such as bridges, tunnels, dams, buildings and pavements. Stitching these images places local defects, such as cracks, in the context of the entire surface and thereby supports their localization, measurement and long-term monitoring. The same approach applies to pipelines, wind turbines, aircraft, ship hulls and manufactured components. In mapping and remote sensing, aerial and satellite images are assembled into mosaics for cartography, land monitoring and precision agriculture. In medical imaging and microscopy, adjacent fields of view are merged so that large tissue sections or mineral specimens can be examined at high magnification. In document digitization and archiving, partial scans of oversized blueprints, maps, newspapers and manuscripts are combined into a single planar image, for which a rigid transformation is often sufficient. In autonomous systems and defense, stitching extends the field of view for situational awareness, the detection of unmanned aerial vehicles and target tracking. The underlying image registration is also a fundamental step in super-resolution and video stabilization. AutoPanoStitch addresses the stitching of still images; video processing, target tracking, super-resolution and stabilization are beyond its scope.

AutoPanoStitch is a feature-based automatic panorama stitching framework implemented in MATLAB, C++ and Python. It is available in four versions: a functional and an object-oriented MATLAB implementation, a C++ implementation and a Python implementation (see [Versions](#versions)). All versions share the same processing pipeline and a largely identical set of parameters. The pipeline detects and matches local features (SIFT, HARRIS, FAST, SURF, BRISK, ORB and KAZE; vl_SIFT is available only in MATLAB, and SURF is not available in Python), estimates pairwise transformations via RANSAC or MLESAC, and refines the camera parameters through bundle adjustment. Supported projections include planar, cylindrical, spherical, equirectangular (360x180), stereographic, Mercator, fisheye, Vedutismo (Panini), orthographic and little planet. The framework recognizes multiple panoramas within a single image set and employs gain compensation, graph-cut seam selection and multiband blending to minimize visible transitions between images. Computations are parallelized across the available processor cores and, where present, NVIDIA GPUs. The methodology principally follows [Automatic Panoramic Image Stitching using Invariant Features](https://link.springer.com/article/10.1007/s11263-006-0002-3) by Brown and Lowe, which also forms the basis of [AutoStitch](https://mattabrown.github.io/autostitch.html) and many other commercial image stitching programs. With the exception of the feature detectors and the approximate nearest neighbor search (FLANN), the principal algorithms are implemented from scratch.

# Scientific and engineering disciplines

Examples of image sets from scientific and engineering disciplines, stitched with AutoPanoStitch and compared with other stitching programs. Click an image to enlarge it.

<table>
  <tr>
    <th>Discipline</th>
    <th>Caption</th>
    <th>AutoPanoStitch</th>
    <th>AutoStitch</th>
    <th>OpenCV Stitcher</th>
    <th>OpenPano</th>
    <th>Remarks</th>
  </tr>
  <tr>
    <td><b>Civil infrastructure</b></td>
    <td><b>Cracks - Pavement</b><br>19 close-range images of a cracked pavement (flat surface)</td>
    <td align="center">
      <a href="assets/comparison/cracks_pavement_autopanostitch.jpeg"><img src="assets/comparison/cracks_pavement_autopanostitch.jpeg" width="160" alt="Cracks - Pavement, AutoPanoStitch"></a>
    </td>
    <td align="center"><a href="assets/comparison/cracks_pavement_autostitch.jpeg"><img src="assets/comparison/cracks_pavement_autostitch.jpeg" width="160" alt="Cracks - Pavement, AutoStitch"></a></td>
    <td align="center">No result</td>
    <td align="center">No result</td>
    <td>AutoStitch: part of the lower edge is missing.</td>
  </tr>
  <tr>
    <td><b>Archeology</b></td>
    <td><b>Archeological artifacts 1</b><br>28 images of amphorae on the seabed (flat scan). The images form two panoramas; one is shown</td>
    <td align="center">
      <a href="assets/comparison/archeological_artifacts_1_autopanostitch.jpeg"><img src="assets/comparison/archeological_artifacts_1_autopanostitch.jpeg" width="98" alt="Archeological artifacts 1, AutoPanoStitch"></a>
    </td>
    <td align="center"><a href="assets/comparison/archeological_artifacts_1_autostitch.jpeg"><img src="assets/comparison/archeological_artifacts_1_autostitch.jpeg" width="133" alt="Archeological artifacts 1, AutoStitch"></a></td>
    <td align="center">No result</td>
    <td align="center">No result</td>
    <td>AutoStitch: the scan is distorted and widens toward the bottom.</td>
  </tr>
  <tr>
    <td><b>Materials</b></td>
    <td><b>ZirconBSE</b><br>4 backscattered electron (BSE) images of zircon grains, 250x magnification</td>
    <td align="center">
      <a href="assets/disciplines/zircon_bse_panorama.jpeg"><img src="assets/disciplines/zircon_bse_panorama.jpeg" width="160" alt="ZirconBSE, AutoPanoStitch"></a>
    </td>
    <td align="center"><a href="assets/comparison/zircon_bse_autostitch.jpeg"><img src="assets/comparison/zircon_bse_autostitch.jpeg" width="160" alt="ZirconBSE, AutoStitch"></a></td>
    <td align="center"><a href="assets/comparison/zircon_bse_opencv.jpeg"><img src="assets/comparison/zircon_bse_opencv.jpeg" width="160" alt="ZirconBSE, OpenCV Stitcher"></a></td>
    <td align="center">No result</td>
    <td>AutoStitch: only part of the scan is stitched. OpenCV Stitcher: the scan is badly distorted, with overlapping grains.</td>
  </tr>
  <tr>
    <td rowspan="2"><b>Document digitization and archiving</b></td>
    <td><b>Newspaper</b><br>4 partial images of a newspaper page (flat scan)</td>
    <td align="center">
      <a href="assets/comparison/newspaper_autopanostitch.jpeg"><img src="assets/comparison/newspaper_autopanostitch.jpeg" width="160" alt="Newspaper, AutoPanoStitch"></a>
    </td>
    <td align="center"><a href="assets/comparison/newspaper_autostitch.jpeg"><img src="assets/comparison/newspaper_autostitch.jpeg" width="160" alt="Newspaper, AutoStitch"></a></td>
    <td align="center"><a href="assets/comparison/newspaper_opencv.jpeg"><img src="assets/comparison/newspaper_opencv.jpeg" width="125" alt="Newspaper, OpenCV Stitcher"></a></td>
    <td align="center"><a href="assets/comparison/newspaper_openpano.jpeg"><img src="assets/comparison/newspaper_openpano.jpeg" width="160" alt="Newspaper, OpenPano"></a></td>
    <td>OpenCV Stitcher: parts are repeated and the right side is missing. OpenPano: the page is curved and the text is doubled.</td>
  </tr>
  <tr>
    <td><b>Prague</b><br>2 partial images of a map (flat map)</td>
    <td align="center">
      <a href="assets/comparison/prague_autopanostitch.jpeg"><img src="assets/comparison/prague_autopanostitch.jpeg" width="84" alt="Prague, AutoPanoStitch"></a>
    </td>
    <td align="center"><a href="assets/comparison/prague_autostitch.jpeg"><img src="assets/comparison/prague_autostitch.jpeg" width="88" alt="Prague, AutoStitch"></a></td>
    <td align="center">No result</td>
    <td align="center"><a href="assets/comparison/prague_openpano.jpeg"><img src="assets/comparison/prague_openpano.jpeg" width="160" alt="Prague, OpenPano"></a></td>
    <td>OpenPano: the map is bent and distorted.</td>
  </tr>
  <tr>
    <td><b>Drone imaging</b></td>
    <td><b>UAV</b><br>19 aerial images of a sports field and its surroundings (360°)</td>
    <td align="center">
      <a href="assets/comparison/uav_autopanostitch.jpeg"><img src="assets/comparison/uav_autopanostitch.jpeg" width="160" alt="UAV, AutoPanoStitch"></a>
    </td>
    <td align="center"><a href="assets/comparison/uav_autostitch.jpeg"><img src="assets/comparison/uav_autostitch.jpeg" width="160" alt="UAV, AutoStitch"></a></td>
    <td align="center"><a href="assets/comparison/uav_opencv.jpeg"><img src="assets/comparison/uav_opencv.jpeg" width="160" alt="UAV, OpenCV Stitcher"></a></td>
    <td align="center"><a href="assets/comparison/uav_openpano.jpeg"><img src="assets/comparison/uav_openpano.jpeg" width="160" alt="UAV, OpenPano"></a></td>
    <td>All four programs stitch the set. AutoStitch: the markings of the field are blurred at the bottom. OpenCV Stitcher: a large empty area is left above the sky.</td>
  </tr>
</table>

# Photographic panoramas

The same image sets stitched with AutoPanoStitch, [AutoStitch](https://mattabrown.github.io/autostitch.html), the [OpenCV Stitcher](https://docs.opencv.org/4.x/d2/d8d/classcv_1_1Stitcher.html) and [OpenPano](https://github.com/ppwwyyxx/OpenPano). These are selected examples, not a benchmark: the first three sets work in every program, and the others show where the results differ. The images are reduced in size but not cropped or retouched. Click one to enlarge it.

<table>
  <tr>
    <th width="25%">AutoPanoStitch</th>
    <th width="25%">AutoStitch</th>
    <th width="25%">OpenCV Stitcher</th>
    <th width="25%">OpenPano</th>
  </tr>
  <tr>
    <td colspan="4"><b>Grand Canyon</b>, 35 images. All four programs stitch the set.</td>
  </tr>
  <tr>
    <td align="center"><a href="assets/comparison/grand_canyon_autopanostitch.jpeg"><img src="assets/comparison/grand_canyon_autopanostitch.jpeg" width="200" alt="Grand Canyon, AutoPanoStitch"></a></td>
    <td align="center"><a href="assets/comparison/grand_canyon_autostitch.jpeg"><img src="assets/comparison/grand_canyon_autostitch.jpeg" width="200" alt="Grand Canyon, AutoStitch"></a></td>
    <td align="center"><a href="assets/comparison/grand_canyon_opencv.jpeg"><img src="assets/comparison/grand_canyon_opencv.jpeg" width="200" alt="Grand Canyon, OpenCV Stitcher"></a></td>
    <td align="center"><a href="assets/comparison/grand_canyon_openpano.jpeg"><img src="assets/comparison/grand_canyon_openpano.jpeg" width="200" alt="Grand Canyon, OpenPano"></a></td>
  </tr>
  <tr>
    <td colspan="4"><b>Rainier</b>, 12 images. All four programs stitch the set.</td>
  </tr>
  <tr>
    <td align="center"><a href="assets/comparison/rainier_autopanostitch.jpeg"><img src="assets/comparison/rainier_autopanostitch.jpeg" width="200" alt="Rainier, AutoPanoStitch"></a></td>
    <td align="center"><a href="assets/comparison/rainier_autostitch.jpeg"><img src="assets/comparison/rainier_autostitch.jpeg" width="200" alt="Rainier, AutoStitch"></a></td>
    <td align="center"><a href="assets/comparison/rainier_opencv.jpeg"><img src="assets/comparison/rainier_opencv.jpeg" width="200" alt="Rainier, OpenCV Stitcher"></a></td>
    <td align="center"><a href="assets/comparison/rainier_openpano.jpeg"><img src="assets/comparison/rainier_openpano.jpeg" width="200" alt="Rainier, OpenPano"></a></td>
  </tr>
  <tr>
    <td colspan="4"><b>Castle building</b>, 5 images. All four programs stitch the set. The OpenCV Stitcher leaves a darker patch in the sky.</td>
  </tr>
  <tr>
    <td align="center"><a href="assets/comparison/castle_building_autopanostitch.jpeg"><img src="assets/comparison/castle_building_autopanostitch.jpeg" width="200" alt="Castle building, AutoPanoStitch"></a></td>
    <td align="center"><a href="assets/comparison/castle_building_autostitch.jpeg"><img src="assets/comparison/castle_building_autostitch.jpeg" width="200" alt="Castle building, AutoStitch"></a></td>
    <td align="center"><a href="assets/comparison/castle_building_opencv.jpeg"><img src="assets/comparison/castle_building_opencv.jpeg" width="200" alt="Castle building, OpenCV Stitcher"></a></td>
    <td align="center"><a href="assets/comparison/castle_building_openpano.jpeg"><img src="assets/comparison/castle_building_openpano.jpeg" width="200" alt="Castle building, OpenPano"></a></td>
  </tr>
  <tr>
    <td colspan="4"><b>Half Dome</b>, 14 images. OpenCV Stitcher: Half Dome appears twice, and the right side is misplaced.</td>
  </tr>
  <tr>
    <td align="center"><a href="assets/comparison/half_dome_autopanostitch.jpeg"><img src="assets/comparison/half_dome_autopanostitch.jpeg" width="200" alt="Half Dome, AutoPanoStitch"></a></td>
    <td align="center"><a href="assets/comparison/half_dome_autostitch.jpeg"><img src="assets/comparison/half_dome_autostitch.jpeg" width="200" alt="Half Dome, AutoStitch"></a></td>
    <td align="center"><a href="assets/comparison/half_dome_opencv.jpeg"><img src="assets/comparison/half_dome_opencv.jpeg" width="200" alt="Half Dome, OpenCV Stitcher"></a></td>
    <td align="center"><a href="assets/comparison/half_dome_openpano.jpeg"><img src="assets/comparison/half_dome_openpano.jpeg" width="200" alt="Half Dome, OpenPano"></a></td>
  </tr>
  <tr>
    <td colspan="4"><b>Yosemite</b>, 4 images. OpenCV Stitcher: the right side is incomplete, with a visible seam.</td>
  </tr>
  <tr>
    <td align="center"><a href="assets/comparison/yosemite_autopanostitch.jpeg"><img src="assets/comparison/yosemite_autopanostitch.jpeg" width="200" alt="Yosemite, AutoPanoStitch"></a></td>
    <td align="center"><a href="assets/comparison/yosemite_autostitch.jpeg"><img src="assets/comparison/yosemite_autostitch.jpeg" width="200" alt="Yosemite, AutoStitch"></a></td>
    <td align="center"><a href="assets/comparison/yosemite_opencv.jpeg"><img src="assets/comparison/yosemite_opencv.jpeg" width="200" alt="Yosemite, OpenCV Stitcher"></a></td>
    <td align="center"><a href="assets/comparison/yosemite_openpano.jpeg"><img src="assets/comparison/yosemite_openpano.jpeg" width="200" alt="Yosemite, OpenPano"></a></td>
  </tr>
  <tr>
    <td colspan="4"><b>Timestep 1 (parallax)</b>, 6 images. AutoStitch and OpenPano: objects are blurred or appear several times.</td>
  </tr>
  <tr>
    <td align="center"><a href="assets/comparison/timestep_1_autopanostitch.jpeg"><img src="assets/comparison/timestep_1_autopanostitch.jpeg" width="200" alt="Timestep 1 (parallax), AutoPanoStitch"></a></td>
    <td align="center"><a href="assets/comparison/timestep_1_autostitch.jpeg"><img src="assets/comparison/timestep_1_autostitch.jpeg" width="200" alt="Timestep 1 (parallax), AutoStitch"></a></td>
    <td align="center"><a href="assets/comparison/timestep_1_opencv.jpeg"><img src="assets/comparison/timestep_1_opencv.jpeg" width="200" alt="Timestep 1 (parallax), OpenCV Stitcher"></a></td>
    <td align="center"><a href="assets/comparison/timestep_1_openpano.jpeg"><img src="assets/comparison/timestep_1_openpano.jpeg" width="200" alt="Timestep 1 (parallax), OpenPano"></a></td>
  </tr>
  <tr>
    <td colspan="4"><b>Stanford 1</b>, 3 images. AutoStitch: the panorama is tilted. OpenPano: the panorama is badly distorted.</td>
  </tr>
  <tr>
    <td align="center"><a href="assets/comparison/stanford_1_autopanostitch.jpeg"><img src="assets/comparison/stanford_1_autopanostitch.jpeg" width="200" alt="Stanford 1, AutoPanoStitch"></a></td>
    <td align="center"><a href="assets/comparison/stanford_1_autostitch.jpeg"><img src="assets/comparison/stanford_1_autostitch.jpeg" width="200" alt="Stanford 1, AutoStitch"></a></td>
    <td align="center"><a href="assets/comparison/stanford_1_opencv.jpeg"><img src="assets/comparison/stanford_1_opencv.jpeg" width="200" alt="Stanford 1, OpenCV Stitcher"></a></td>
    <td align="center"><a href="assets/comparison/stanford_1_openpano.jpeg"><img src="assets/comparison/stanford_1_openpano.jpeg" width="200" alt="Stanford 1, OpenPano"></a></td>
  </tr>
  <tr>
    <td colspan="4"><b>NSH (360°)</b>, 36 images. AutoStitch: some images are misaligned and blurred.</td>
  </tr>
  <tr>
    <td align="center"><a href="assets/comparison/nsh_autopanostitch.jpeg"><img src="assets/comparison/nsh_autopanostitch.jpeg" width="200" alt="NSH (360°), AutoPanoStitch"></a></td>
    <td align="center"><a href="assets/comparison/nsh_autostitch.jpeg"><img src="assets/comparison/nsh_autostitch.jpeg" width="200" alt="NSH (360°), AutoStitch"></a></td>
    <td align="center"><a href="assets/comparison/nsh_opencv.jpeg"><img src="assets/comparison/nsh_opencv.jpeg" width="200" alt="NSH (360°), OpenCV Stitcher"></a></td>
    <td align="center"><a href="assets/comparison/nsh_openpano.jpeg"><img src="assets/comparison/nsh_openpano.jpeg" width="200" alt="NSH (360°), OpenPano"></a></td>
  </tr>
  <tr>
    <td colspan="4"><b>University of Washington (360°)</b>, 18 images. AutoStitch and OpenPano: the panorama is badly distorted. OpenCV Stitcher: visible brightness bands.</td>
  </tr>
  <tr>
    <td align="center"><a href="assets/comparison/uwashington_autopanostitch.jpeg"><img src="assets/comparison/uwashington_autopanostitch.jpeg" width="200" alt="University of Washington (360°), AutoPanoStitch"></a></td>
    <td align="center"><a href="assets/comparison/uwashington_autostitch.jpeg"><img src="assets/comparison/uwashington_autostitch.jpeg" width="200" alt="University of Washington (360°), AutoStitch"></a></td>
    <td align="center"><a href="assets/comparison/uwashington_opencv.jpeg"><img src="assets/comparison/uwashington_opencv.jpeg" width="200" alt="University of Washington (360°), OpenCV Stitcher"></a></td>
    <td align="center"><a href="assets/comparison/uwashington_openpano.jpeg"><img src="assets/comparison/uwashington_openpano.jpeg" width="44" alt="University of Washington (360°), OpenPano"></a></td>
  </tr>
  <tr>
    <td colspan="4"><b>CMU2 (360°)</b>, 13 images. AutoStitch: the result is almost entirely white. OpenCV Stitcher: the panorama is broken into tilted parts. OpenPano: no result.</td>
  </tr>
  <tr>
    <td align="center"><a href="assets/comparison/cmu2_autopanostitch.jpeg"><img src="assets/comparison/cmu2_autopanostitch.jpeg" width="200" alt="CMU2 (360°), AutoPanoStitch"></a></td>
    <td align="center"><a href="assets/comparison/cmu2_autostitch.jpeg"><img src="assets/comparison/cmu2_autostitch.jpeg" width="200" alt="CMU2 (360°), AutoStitch"></a></td>
    <td align="center"><a href="assets/comparison/cmu2_opencv.jpeg"><img src="assets/comparison/cmu2_opencv.jpeg" width="200" alt="CMU2 (360°), OpenCV Stitcher"></a></td>
    <td align="center">No result</td>
  </tr>
  <tr>
    <td colspan="4"><b>CMU0 (360°)</b>, 38 images. AutoStitch: the result is almost entirely white. OpenPano: the images are badly distorted and mixed together.</td>
  </tr>
  <tr>
    <td align="center"><a href="assets/comparison/cmu0_autopanostitch.jpeg"><img src="assets/comparison/cmu0_autopanostitch.jpeg" width="200" alt="CMU0 (360°), AutoPanoStitch"></a></td>
    <td align="center"><a href="assets/comparison/cmu0_autostitch.jpeg"><img src="assets/comparison/cmu0_autostitch.jpeg" width="200" alt="CMU0 (360°), AutoStitch"></a></td>
    <td align="center"><a href="assets/comparison/cmu0_opencv.jpeg"><img src="assets/comparison/cmu0_opencv.jpeg" width="200" alt="CMU0 (360°), OpenCV Stitcher"></a></td>
    <td align="center"><a href="assets/comparison/cmu0_openpano.jpeg"><img src="assets/comparison/cmu0_openpano.jpeg" width="200" alt="CMU0 (360°), OpenPano"></a></td>
  </tr>
  <tr>
    <td colspan="4"><b>Tall buildings</b>, 5 images. AutoStitch: the panorama lies on its side. OpenPano: the panorama is badly distorted.</td>
  </tr>
  <tr>
    <td align="center"><a href="assets/comparison/tall_buildings_autopanostitch.jpeg"><img src="assets/comparison/tall_buildings_autopanostitch.jpeg" width="190" alt="Tall buildings, AutoPanoStitch"></a></td>
    <td align="center"><a href="assets/comparison/tall_buildings_autostitch.jpeg"><img src="assets/comparison/tall_buildings_autostitch.jpeg" width="132" alt="Tall buildings, AutoStitch"></a></td>
    <td align="center"><a href="assets/comparison/tall_buildings_opencv.jpeg"><img src="assets/comparison/tall_buildings_opencv.jpeg" width="200" alt="Tall buildings, OpenCV Stitcher"></a></td>
    <td align="center"><a href="assets/comparison/tall_buildings_openpano.jpeg"><img src="assets/comparison/tall_buildings_openpano.jpeg" width="170" alt="Tall buildings, OpenPano"></a></td>
  </tr>
  <tr>
    <td colspan="4"><b>UCSB4 (about 350°)</b>, 14 images. OpenPano: the panorama is broken into distorted parts. OpenCV Stitcher: the uncovered gap cuts off a piece at the right end.</td>
  </tr>
  <tr>
    <td align="center"><a href="assets/comparison/ucsb4_autopanostitch.jpeg"><img src="assets/comparison/ucsb4_autopanostitch.jpeg" width="200" alt="UCSB4 (about 350°), AutoPanoStitch"></a></td>
    <td align="center"><a href="assets/comparison/ucsb4_autostitch.jpeg"><img src="assets/comparison/ucsb4_autostitch.jpeg" width="200" alt="UCSB4 (about 350°), AutoStitch"></a></td>
    <td align="center"><a href="assets/comparison/ucsb4_opencv.jpeg"><img src="assets/comparison/ucsb4_opencv.jpeg" width="200" alt="UCSB4 (about 350°), OpenCV Stitcher"></a></td>
    <td align="center"><a href="assets/comparison/ucsb4_openpano.jpeg"><img src="assets/comparison/ucsb4_openpano.jpeg" width="94" alt="UCSB4 (about 350°), OpenPano"></a></td>
  </tr>
  <tr>
    <td colspan="4"><b>Tiburon beach pier (360°)</b>, 23 images. OpenCV Stitcher: a ragged black gap and blurred seams.</td>
  </tr>
  <tr>
    <td align="center"><a href="assets/comparison/tiburon_beach_pier_1_autopanostitch.jpeg"><img src="assets/comparison/tiburon_beach_pier_1_autopanostitch.jpeg" width="200" alt="Tiburon beach pier (360°), AutoPanoStitch"></a></td>
    <td align="center"><a href="assets/comparison/tiburon_beach_pier_1_autostitch.jpeg"><img src="assets/comparison/tiburon_beach_pier_1_autostitch.jpeg" width="200" alt="Tiburon beach pier (360°), AutoStitch"></a></td>
    <td align="center"><a href="assets/comparison/tiburon_beach_pier_1_opencv.jpeg"><img src="assets/comparison/tiburon_beach_pier_1_opencv.jpeg" width="200" alt="Tiburon beach pier (360°), OpenCV Stitcher"></a></td>
    <td align="center"><a href="assets/comparison/tiburon_beach_pier_1_openpano.jpeg"><img src="assets/comparison/tiburon_beach_pier_1_openpano.jpeg" width="200" alt="Tiburon beach pier (360°), OpenPano"></a></td>
  </tr>
  <tr>
    <td colspan="4"><b>Mountain 3</b>, 4 images. OpenCV Stitcher: the panorama is strongly stretched sideways.</td>
  </tr>
  <tr>
    <td align="center"><a href="assets/comparison/mountain_3_autopanostitch.jpeg"><img src="assets/comparison/mountain_3_autopanostitch.jpeg" width="200" alt="Mountain 3, AutoPanoStitch"></a></td>
    <td align="center"><a href="assets/comparison/mountain_3_autostitch.jpeg"><img src="assets/comparison/mountain_3_autostitch.jpeg" width="200" alt="Mountain 3, AutoStitch"></a></td>
    <td align="center"><a href="assets/comparison/mountain_3_opencv.jpeg"><img src="assets/comparison/mountain_3_opencv.jpeg" width="200" alt="Mountain 3, OpenCV Stitcher"></a></td>
    <td align="center"><a href="assets/comparison/mountain_3_openpano.jpeg"><img src="assets/comparison/mountain_3_openpano.jpeg" width="200" alt="Mountain 3, OpenPano"></a></td>
  </tr>
  <tr>
    <td colspan="4"><b>Hanging Temple</b>, 2 images. AutoStitch: the panorama is steeply tilted. OpenCV Stitcher: the panorama is distorted beyond recognition. OpenPano: no result.</td>
  </tr>
  <tr>
    <td align="center"><a href="assets/comparison/hanging_autopanostitch.jpeg"><img src="assets/comparison/hanging_autopanostitch.jpeg" width="200" alt="Hanging Temple, AutoPanoStitch"></a></td>
    <td align="center"><a href="assets/comparison/hanging_autostitch.jpeg"><img src="assets/comparison/hanging_autostitch.jpeg" width="143" alt="Hanging Temple, AutoStitch"></a></td>
    <td align="center"><a href="assets/comparison/hanging_opencv.jpeg"><img src="assets/comparison/hanging_opencv.jpeg" width="200" alt="Hanging Temple, OpenCV Stitcher"></a></td>
    <td align="center">No result</td>
  </tr>
  <tr>
    <td colspan="4"><b>Faculty of Arts and Design I (360°)</b>, 56 images. OpenCV Stitcher: the left side is misplaced, with ground above the sky. OpenPano: no result.</td>
  </tr>
  <tr>
    <td align="center"><a href="assets/comparison/faculty_of_arts_and_design_1_autopanostitch.jpeg"><img src="assets/comparison/faculty_of_arts_and_design_1_autopanostitch.jpeg" width="200" alt="Faculty of Arts and Design I (360°), AutoPanoStitch"></a></td>
    <td align="center"><a href="assets/comparison/faculty_of_arts_and_design_1_autostitch.jpeg"><img src="assets/comparison/faculty_of_arts_and_design_1_autostitch.jpeg" width="200" alt="Faculty of Arts and Design I (360°), AutoStitch"></a></td>
    <td align="center"><a href="assets/comparison/faculty_of_arts_and_design_1_opencv.jpeg"><img src="assets/comparison/faculty_of_arts_and_design_1_opencv.jpeg" width="200" alt="Faculty of Arts and Design I (360°), OpenCV Stitcher"></a></td>
    <td align="center">No result</td>
  </tr>
  <tr>
    <td colspan="4"><b>Baker Beach (360°)</b>, 20 images. OpenCV Stitcher: parts of the horizon are misplaced, with visible seams. OpenPano: no result.</td>
  </tr>
  <tr>
    <td align="center"><a href="assets/comparison/baker_beach_autopanostitch.jpeg"><img src="assets/comparison/baker_beach_autopanostitch.jpeg" width="200" alt="Baker Beach (360°), AutoPanoStitch"></a></td>
    <td align="center"><a href="assets/comparison/baker_beach_autostitch.jpeg"><img src="assets/comparison/baker_beach_autostitch.jpeg" width="200" alt="Baker Beach (360°), AutoStitch"></a></td>
    <td align="center"><a href="assets/comparison/baker_beach_opencv.jpeg"><img src="assets/comparison/baker_beach_opencv.jpeg" width="200" alt="Baker Beach (360°), OpenCV Stitcher"></a></td>
    <td align="center">No result</td>
  </tr>
  <tr>
    <td colspan="4"><b>Bridge</b>, 2 images. OpenCV Stitcher: no result. OpenPano: the panorama is badly distorted.</td>
  </tr>
  <tr>
    <td align="center"><a href="assets/comparison/bridge_autopanostitch.jpeg"><img src="assets/comparison/bridge_autopanostitch.jpeg" width="200" alt="Bridge, AutoPanoStitch"></a></td>
    <td align="center"><a href="assets/comparison/bridge_autostitch.jpeg"><img src="assets/comparison/bridge_autostitch.jpeg" width="200" alt="Bridge, AutoStitch"></a></td>
    <td align="center">No result</td>
    <td align="center"><a href="assets/comparison/bridge_openpano.jpeg"><img src="assets/comparison/bridge_openpano.jpeg" width="200" alt="Bridge, OpenPano"></a></td>
  </tr>
</table>

## Conclusion

All four programs handle ordinary sets with good overlap, such as Grand Canyon and Rainier. They differ on the harder sets: 360° panoramas, flat scans, parallax and sets of only a few images.

* **AutoPanoStitch** gives a usable result for every set in both tables, including the flat scans and 360° panoramas. It is not perfect: Archeological artifacts 1 is split into two panoramas, large sets are slow to align, and difficult sets can still show artifacts. For example, its panorama of the Yellowstone 2 set (not shown) slopes down to the right. See [Known issues](#known-issues).
* **AutoStitch** is the closest to AutoPanoStitch in these examples and also handles most of the flat scans. Its main problems are tilted panoramas (Stanford 1, Hanging Temple, Tall buildings), incomplete or distorted flat scans (ZirconBSE, Archeological artifacts 1), blurred objects where there is parallax (Timestep 1) and failures on some 360° sets (CMU0, CMU2, University of Washington).
* **OpenCV Stitcher** keeps close objects sharp (Timestep 1) and the horizon level (Stanford 1). Its main problems are misplaced or repeated parts (Half Dome, Newspaper, Baker Beach), distorted panoramas (Mountain 3, Hanging Temple), visible changes in brightness (University of Washington) and sets without a result (Bridge and three of the flat scans).
* **OpenPano** works well on ordinary sets and on some 360° sets (NSH, Tiburon beach pier, UAV). On the harder sets, it often gives a badly distorted panorama (Stanford 1, Tall buildings, Bridge) or no result (CMU2, Baker Beach and three of the flat scans), and close objects can appear several times (Timestep 1).

In these examples, AutoPanoStitch is the most reliable of the four. They were chosen to show differences, so they do not measure how often each program fails, and other settings or versions may give different results.

# Versions

| Version                 | Folder                | State                                          |
| ----------------------- | --------------------- | ---------------------------------------------- |
| MATLAB, functional      | `matlab/functional` | finished                                       |
| MATLAB, object-oriented | `matlab/oop`        | finished                                       |
| Python                  | `python`            | finished; a command line program and a library |
| C++                     | `cpp`               | finished; a command line program and a library |

# Requirements

For both MATLAB versions (see also [C++ version](#c-version) and [Python version](#python-version)):

* MATLAB (developed and tested with R2025b)
* Computer Vision Toolbox
* Image Processing Toolbox
* Parallel Computing Toolbox
* Statistics and Machine Learning Toolbox

# Image sets in HDF5 and Arrow files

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

## Images with 16 bits

16-bit images are reduced to 8 bits with one brightness range for all 16-bit images of a set, which leaves out the darkest and the brightest 0.1% of the pixels. Microscopes and other scientific cameras often use only a small part of the 65,536 values. Images with 8 bits do not change. All versions use the same formula.

# Run the MATLAB version

Run `main.m` in the `matlab/functional` folder. Before the first run, set these in `inputs.m`:

* `input.files.imageFolder`: the folder that contains your image sets, with one subfolder per set.
* `input.files.subfolder`: leave it empty (`''`) if the sets are directly in that folder.
* `input.files.saveFolder`: the folder for the finished panoramas. It is created if it does not exist.

In `main.m`, `selected` lists the numbers of the image sets to stitch: `1:numel(folders)` for all sets, or for example `28` or `[3 7 12]`. The numbers are the positions in the alphabetical list of folders. To stitch a set from your own code, run `inputs` and `addpath(genpath(pwd))` first, then call `stitchImageSet(input, folder, number)`; with an output argument, it returns the cameras and pictures as well.

The settings are fields of the struct `input`, grouped by stage, for example `input.matching.maxRatio` or `input.panorama.projection`. If you have an `inputs.m` from an older release, see the table of new names in the [Version history](#version-history).

Several small image sets are stitched at the same time (`input.parallel.imageSets = 'auto'`, default); set it to `1` to stitch one after another. Sets with more than `input.parallel.largeSet` images are still stitched one by one, because they already use all workers. See [Speed and GPU memory](#speed-and-gpu-memory) for measured times and advice on this setting.

By default, panoramas are saved to `input.files.saveFolder` and not shown on the screen. Set `input.output.show = true` to show them, and `input.output.save = false` to stop saving them. A second copy with the image numbers and outlines is saved as well; set `input.output.imageNumbers` and `input.output.imageOutlines` to `false` to skip it.

You can download the whole Generic folder datasets in [AutoPanoStitch Stitching Datasets Compilation](https://1drv.ms/f/s!AlFYM4jwmzqrtaBpxVMpJegvN9QVZw?e=UIaYug).

Features can be matched in two ways:

* Global (`input.matching.pairwise = false`, default): matches the features of all images together, as in AutoStitch. `input.matching.k` applies only to this mode. It uses compiled MEX files. Those for 64-bit Windows are included; on macOS and Linux, [compile them](#compile-the-mex-functions-on-macos-and-linux) first. On Windows, it also needs `opencv_world4120.dll`. The DLL (about 61 MB, from [OpenCV 4.12.0](https://github.com/opencv/opencv/releases/tag/4.12.0)) is in the root folder of the project, once for all versions, and is stored with [Git LFS](https://git-lfs.com):
  * Cloning: install Git LFS before you clone. In an existing clone, run `git lfs install` and then `git lfs pull`.
  * Downloading a ZIP file: check the size of `opencv_world4120.dll` in the root folder of the project. It should be about 61 MB. If it is only about 130 bytes, it is a placeholder: download the DLL from the assets of [release 3.2.3](https://github.com/preethamam/AutoPanoStitch/releases/tag/3.2.3) and replace the placeholder with it.
* Pairwise (`input.matching.pairwise = true`): matches the images pair by pair and needs no extra files. Use it on macOS and Linux if you do not want to compile the MEX files, and on Windows if you do not want to download the DLL.

Below is the full `inputs.m` with its default values. Apart from the folders, you can keep the defaults and change them only if needed.

```matlab
%% Inputs
%--------------------------------------------------------------------------
% All settings are fields of the struct input, grouped by stage:
%   files, parallel, images, features, matching, verification, adjustment,
%   straightening, panorama, gains, blending, output

%% Files
%--------------------------------------------------------------------------
% Folder that holds one subfolder of images per panorama set
if ismac
    % Code to run on Mac platform
    input.files.imageFolder = '../../../../../../../../Team Work/Team CrackSTITCH/Datasets/Generic';
elseif isunix
    % Code to run on Linux platform
    input.files.imageFolder = '../../../../../../../../Team Work/Team CrackSTITCH/Datasets/Generic';
elseif ispc
    % Code to run on Windows platform
    input.files.imageFolder = '..\..\..\..\..\..\..\Team Work\Team CrackSTITCH\Datasets\Generic';
else
    disp('Platform not supported')
end

input.files.subfolder = '';                             % Folder inside imageFolder that holds the image sets | '' - imageFolder itself
input.files.setList = '';                               % Text file with one folder per line, inside imageFolder or complete | '' - all folders
input.files.saveFolder = '..\..\..\..\..\..\..\Team Work\Team CrackSTITCH\Results\AutoPanoStitch\MATLAB Functional Program\Spherical 1 - MyTforms Maxmatches 500 MaxIter 100 Fglobal';
input.files.writeLog = true;                            % Write command window output to log.txt: true | false

%% Parallel computing
%--------------------------------------------------------------------------
input.parallel.numWorkers = str2double(getenv('NUMBER_OF_PROCESSORS')); % Number of parallel workers; limited to the size of the 'Processes' profile
input.parallel.poolType = 'processes';                  % 'processes' | 'threads' (MATLAB's SIFT does not run on threads)
input.parallel.imageSets = 'auto';                           % Image sets stitched at the same time: 1 - one after another
                                                        % 'auto' - two per GPU if the RAM allows | N - up to N sets
input.parallel.largeSet = 10;                           % Sets with more images are always stitched alone, with all workers
input.parallel.maxGPUs = Inf;                           % Largest number of GPUs that work together | Inf - all | 1 - one GPU
                                                        % Only large jobs (matching, panoramas) use several GPUs; the result is the same

%% Images
%--------------------------------------------------------------------------
input.images.autoOrientation = true;                    % Detect and fix image orientation based on EXIF data: true | false
input.images.maxHeight = 800;                           % Largest image height for the alignment in pixels | Inf - no limit (full size images)
input.images.maxWidth = 800;                            % Largest image width for the alignment in pixels | Inf - no limit (full size images)
                                                        % Larger images are reduced to fit both; both Inf - original size

%% Feature extraction
%--------------------------------------------------------------------------
% SIFT recommended as you get large number of consistent features
input.features.detector = 'SIFT';                       % 'SIFT' | 'vl_SIFT' | 'HARRIS' | 'FAST' | 'SURF' | 'BRISK' | 'ORB' | 'KAZE'
                                                        % Non-binary: 'SIFT' | 'vl_SIFT' | 'SURF' | 'KAZE'
                                                        % Binary: 'HARRIS' | 'FAST' | 'BRISK' | 'ORB'
input.features.sigma = 1.6;                             % Sigma of the Gaussian (1.4142135623) -- SIFT only
input.features.layersInOctave = 4;                      % Number of layers in each octave -- SIFT only
input.features.contrastThreshold = 0.00133;             % Contrast threshold for selecting the strongest features,
                                                        % specified as a non-negative scalar in the range [0,1].
                                                        % The threshold is used to filter out weak features in
                                                        % low-contrast regions of the image. -- SIFT only
input.features.edgeThreshold = 6;                       % Edge threshold, specified as a non-negative scalar greater than or equal to 1.
                                                        % The threshold is used to filter out unstable edge-like features  -- SIFT only

%% Feature matching
%--------------------------------------------------------------------------
input.matching.pairwise = false;                         % true - match features by pairwise images | false - globally (needs opencv_world4120.dll)
input.matching.maxRatio = 0.6;                          % Ratio test, in the range (0,1]
% Pairwise matching only
input.matching.useMATLAB = true;                        % true - MATLAB's matchFeatures (very fast) | false - matchFeaturesScratch
input.matching.useGPU = true;                           % true - compare all features on the GPUs (exact, repeatable)
                                                        % false, no GPU or binary features - method below on the CPU
input.matching.method = 'Approximate';                  % 'Exhaustive' | 'Approximate'
input.matching.nearestNeighbor = 'subsetpdist2';        % Nearest neighbor search of matchFeaturesScratch: 'pca2nn' | 'subsetpdist2' | 'kdtree'
                                                        % Speed: fast | slow | fast (super slow without its MEX function, which is compiled for 64-bit Windows)
                                                        % Accuracy: ordinary | very accurate | accurate (best-bin-first search of Lowe, misses 1-3% of the matches)
input.matching.threshold = 1.5;                         % Largest distance of a match in percent, in the range (0, 100]
                                                        % Depends on binary and non-binary features.
                                                        % Increase this to >= 10 for binary features
% Global matching only
input.matching.k = 10;                                  % Neighbors per feature. Brown-Lowe uses k=4 (use many for some similar looking grayscale images)
input.matching.bruteForce = false;                      % Brute-force matcher for the binary features: true | false

%% Image matching (verification of the image pairs)
%--------------------------------------------------------------------------
input.verification.useMATLAB = false;                   % true - MATLAB's estgeotform2d | false - method below
input.verification.method = 'ransac';                   % 'ransac' | 'mlesac'. Both give consistent matches.
input.verification.maxCandidates = 6;                   % Potential image matches per image (Brown-Lowe use m = 6)
input.verification.maxTrials = 1000;                    % RANSAC/MLESAC maximum iterations
input.verification.maxDistance = 3.5;                   % Maximum distance (pixels) increase this to get more matches.
                                                        % For large image RANSAC/MLESAC requires maxDistance 1-3+ pixels
                                                        % more than the default value of 3.5 pixels.
input.verification.confidence = 99.9;                   % Inlier confidence [0, 100]
input.verification.showGraph = false;                   % Display image matching graph
input.verification.showMatches = false;                 % Display the matches of all linked image pairs, one after another

%% Bundle adjustment
%--------------------------------------------------------------------------
input.adjustment.maxIterations = 100;                   % Maximum Levenberg-Marquardt iterations
input.adjustment.lambda = 1e-3;                         % Initial damping factor for LM
input.adjustment.huberSigma = 2.0;                      % Huber loss function standard deviation
input.adjustment.maxMatches = 500;                      % Maximum matches to consider per image pair
                                                        % 300 to 500 (500 sweet spot) | Inf for all
input.adjustment.oneDirection = false;                  % false - two-directional residuals | true - one-directional residuals
input.adjustment.focalMethod = 'shumSzeliskiOneHPaper'; % 'wConstraint' (higher sometimes)
                                                        % 'shumSzeliskiOneHPaper' (stable)
input.adjustment.verbose = false;                       % true - display LM iterations | false - silent
input.adjustment.verboseInit = false;                   % true - display initialize R, K and f module outputs | false - silent

%% Panorama straightening
%--------------------------------------------------------------------------
input.straightening.enabled = true;                     % true = auto mode | false = off
input.straightening.upAngles = [60, 60, 105];           % Up angle thresholds
input.straightening.maxRotation = 90;                   % Rotation angle threshold

%% Panorama: camera motion, projection and size
%--------------------------------------------------------------------------
input.panorama.cameraMotion = 'auto';                   % How the camera moved between the images:
                                                        % 'auto'              - rotating, or the best of the four flat motions if a flat scan is detected
                                                        % 'rotating'          - camera turns on the spot (3 angles and focal length)
                                                        %                       (perspective: use with projection = "planar")
                                                        % 'planar'            - also Similarity. Flat scene: shift, rotation and scale (collage)
                                                        % 'planarSkew'        - also Affine. As 'planar', with skew and unequal scale
                                                        % 'planarPerspective' - also Projective, Homography. As 'planarSkew', with perspective (camera tilts)
                                                        % 'translation'       - also Shift only. Flat scene: images are moved, not changed (reposition)
                                                        % The four flat motions ignore the projection and straightening
input.panorama.projection = "auto";                     % How the panorama of a rotating camera is drawn:
                                                        % "auto"                  - chosen from the angles that the images cover: planar up to
                                                        %                           45 deg from the center in each direction, cylindrical if wider,
                                                        %                           spherical if also over 45 deg above or below the horizon
                                                        % "all"                   - every projection below, one file each; a flat scan is saved once
                                                        % "planar"                - also Perspective, Rectilinear. Straight lines stay straight; below 180 deg
                                                        % "cylindrical"           - wide panoramas, up to 360 deg
                                                        % "spherical"             - also Equirectangular. Wide and tall panoramas, up to 360 x 180 deg
                                                        % "equirectangular"       - same picture as "spherical"
                                                        % "stereographic"         - round, seen from an input image; below 360 deg
                                                        % "mercator"              - wide and tall panoramas, up to 85 deg above and below the horizon
                                                        % "vedutismo"             - also Panini. Streets and interiors, up to 240 deg; vertical lines stay straight
                                                        % "fisheye"               - also Full frame fisheye. Round, up to 360 deg
                                                        % "orthographic"          - globe, up to 180 deg
                                                        % "transverseCylindrical" - tall panoramas, up to 160 deg wide
                                                        % "transverseSpherical"   - also Transverse equirectangular. Tall panoramas, up to 180 deg wide
                                                        % "transverseMercator"    - tall panoramas, up to 170 deg wide
                                                        % "transverseVedutismo"   - also Transverse Panini. Towers; horizontal lines stay straight
                                                        % "circularFisheye"       - also Circular fisheye. Same picture as "fisheye"
                                                        % "stereographicDown"     - also Stereographic down. Looking straight down
                                                        % "littlePlanet"          - also Little Planet, 300 deg Stereographic. Same picture as "stereographicDown"
                                                        % "cubeFace"              - also Cube face, 90 deg Rectilinear. Same picture as "planar"
                                                        % "fullSphere"            - also 360 x 180 deg Equirectangular. Same picture as "spherical"
                                                        % Several at once: ["planar", "cylindrical", "spherical"]
input.panorama.fullSize = false;                        % Images used for the panorama: true - original images, full size
                                                        % false - reduced images, small and fast
input.panorama.scale = 100;                             % Panorama size in percent of the full size (1 - 100)
input.panorama.maxWidth = Inf;                          % Largest panorama width in pixels | Inf - no limit
input.panorama.maxHeight = Inf;                         % Largest panorama height in pixels | Inf - no limit
                                                        % The smallest of the three sizes is used; the aspect ratio is kept.
                                                        % Planar, stereographic and vedutismo panoramas of a rotating camera never exceed 50 MP
input.panorama.canvasColor = 'black';                   % Panorama canvas color 'black' | 'white'
input.panorama.planarView = 'center';                   % Planar projection view direction:
                                                        % 'center'    - middle of the panorama (least stretch at the edges)
                                                        % 'minCanvas' - input image that gives the smallest canvas
                                                        % 'reference' - reference image from the bundle adjustment
input.panorama.planarFullHeight = true;                 % Planar projection height: true - full panorama (keeps the flared corners)
                                                        % false - crop to about 1.2x the scene height (PTGui-like framing)
input.panorama.planarWideAction = 'cylindrical';        % Planar projection of a panorama of 180 deg or more (does not fit on a plane)
                                                        % 'cylindrical' - warn and render cylindrical | 'warn' - warn and render planar anyway

%% Gain compensation
%--------------------------------------------------------------------------
input.gains.enabled = true;                             % One gain per image and color channel: true | false
input.gains.sigmaN = 10;                                % Standard deviations of the normalized intensity error
input.gains.sigmaG = 0.1;                               % Standard deviations of the gain
input.gains.perBlock = true;                            % seamFinder = 'graphcut' only: gain per image block, reduces vignetting. true | false

%% Blending
%--------------------------------------------------------------------------
input.blending.method = 'multiband';                    % 'multiband' | 'linear' | 'none'
input.blending.seamFinder = 'graphcut';                 % Multiband only: how overlapping images are combined
                                                        % 'graphcut' - one image per pixel, seams where images agree (no ghosting)
                                                        % 'none'     - weighted average of all images (uses bands and sigma)
input.blending.seamBands = 7;                           % 'graphcut' only: bands (5 - 7); more bands hide brightness steps better
input.blending.seamBase = 'seam';                       % 'graphcut' only: overall brightness (coarsest band) across the seams
                                                        % 'seam'    - blend near the seams only
                                                        % 'feather' - blend over the whole overlap (strong vignetting, little parallax)
input.blending.bands = 3;                               % bands (2 - 6 is enough); seamFinder = 'none' only
input.blending.sigma = 1;                               % Multi-band Gaussian sigma; seamFinder = 'none' only

%% Output
%--------------------------------------------------------------------------
input.output.save = true;                               % Write panorama image to disk: true | false
input.output.show = false;                              % Display panoramas in figure: true | false
input.output.format = 'jpg';                            % Format of the saved panoramas: 'jpg' (fast, small) | 'png' (lossless, slow)
                                                        % | 'tif' (lossless, fast, large)
input.output.jpegQuality = 95;                          % 'jpg' only: quality 0 - 100
input.output.imageNumbers = true;                       % Draw the image numbers on the annotated panorama: true | false (slow on very large panoramas)
input.output.imageOutlines = true;                      % Draw the image outlines on the annotated panorama, and the crop box in the figure: true | false
input.output.crop = false;                              % Crop panorama image: true | false
input.output.blackRange = 0;                            % Largest dark pixel value of the canvas when cropping (black canvas)
input.output.whiteRange = 250;                          % Smallest bright pixel value of the canvas when cropping (white canvas)
```

## Tests

To check the program after a change, run `runAllTests` in the folder `matlab/functional/tests`. The tests take one to two minutes, need no image sets and write only to a temporary folder.

# Object-oriented MATLAB version

`matlab/oop` contains the same program as a MATLAB toolbox made of classes. With the same feature matches and random numbers, its panoramas are identical to those of the functional version, and it takes the same time.

## Installation

It needs the MATLAB release and toolboxes listed under [Requirements](#requirements). A GPU is optional: matching, warping and blending use every GPU that the Parallel Computing Toolbox supports, and the CPU if there is none. It was tested on 64-bit Windows.

To run `main.m`, clone the repository; nothing else is needed. To use the classes in your own code, either

* open the project `matlab/oop/AutoPanoStitch.prj` in MATLAB, which sets the path, or
* download `AutoPanoStitch.mltbx` from the assets of [release 4.0.0](https://github.com/preethamam/AutoPanoStitch/releases/tag/4.0.0) and open it in MATLAB to install it. You can also create this file yourself with `buildtool package` (see below); it is then in the folder `release`. Then enter `openDemo` and click **Run** in `main.m` to stitch the three example images; the panorama is shown and saved in the folder `AutoPanoStitch Panoramas` inside your MATLAB folder. The first `openDemo` copies the demo to the folder `AutoPanoStitch Demo` inside your MATLAB folder. Change `inputs.m` there as you like: later calls open your copy and never replace it.

Global matching is the default. On macOS and Linux, [compile its MEX function](#compile-the-mex-functions-on-macos-and-linux) or set `settings.Matching.Pairwise = true`. On Windows, it needs `opencv_world4120.dll`; without the DLL, use pairwise matching as well. In the repository, the DLL is in the root folder and stored with Git LFS, as described [above](#run-the-matlab-version). The toolbox file contains its own copy, so that an installed toolbox needs no download.

## Usage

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

## Build and compile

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

### Compile the MEX functions on Windows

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

### Compile the MEX functions on macOS and Linux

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

## Tests

`buildtool test` runs all tests in two to three minutes. They need no image sets and write only to temporary folders. Tests of the GPU are skipped on computers without one.

# C++ version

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

# Python version

The Python version runs the same steps as the MATLAB version, from the images to the finished panoramas, with the same settings and file names as the C++ version. OpenCV is used for the feature detectors, for the FLANN search and, where the MATLAB version can use functions of a MATLAB toolbox, for matching by pairs and image matching (`useOpenCV`). Everything else is code of this project. [Numba](https://numba.pydata.org) compiles it to machine code, and it runs on all processors and GPUs.

## Requirements

* 64-bit Python 3.12 or later, as far as Numba supports it (tested with 3.12, 3.13 and 3.14)
* `pip` installs all libraries, which are listed in `python/requirements.txt`: NumPy, SciPy, OpenCV with its extra modules, Numba, oneTBB, PyYAML, threadpoolctl and, for the GPU, CuPy
* Disk space: about 0.5 GB, or 2 GB with the libraries for the GPU
* Optional: an NVIDIA GPU with a current driver. `pip` installs [CuPy](https://cupy.dev) and the needed parts of the CUDA Toolkit; the toolkit itself and a compiler are not needed. Without a GPU, the program uses the CPU for everything. macOS always uses the CPU.

## Installation

Tested so far: the two `pip` commands and the example below on Windows 11 with Python 3.13 and on Ubuntu 24.04 (in WSL 2) with Python 3.12, both with NVIDIA GPUs. Not tested yet: the `apt` line, macOS, conda and CUDA 12.

**Windows** (PowerShell):

```powershell
cd python
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install --no-cache-dir -r requirements.txt
pip install -e .
```

**Ubuntu:**

```bash
sudo apt install python3-venv
cd python
python3 -m venv .venv
source .venv/bin/activate
pip install --no-cache-dir -r requirements.txt
pip install -e .
```

**macOS** (with [Miniforge](https://conda-forge.org/download/) or another conda):

```bash
cd python
conda create -n autopanostitch -c conda-forge python=3.13 llvm-openmp
conda activate autopanostitch
pip install --no-cache-dir -r requirements.txt
pip install -e .
```

Numba needs the OpenMP library for its threads on Macs with Apple silicon (M1 and later), and `pip` does not install it. This is why the commands use conda and the package `llvm-openmp`. Without it, the program stops with "No threading layer could be loaded".

The first `pip` command installs the libraries, the second one AutoPanoStitch itself. `-e` uses the program in this folder instead of copying it, and `--no-cache-dir` keeps no second copy of the downloads.

* **Without a GPU:** delete the line with `cupy` in `requirements.txt` first. This saves about 1.6 GB. On macOS, `pip` skips this line.
* **For a driver that supports only CUDA 12:** replace this line by the one in the comment above it.
* **conda on Windows or Ubuntu:** create and activate an environment with `conda create -n autopanostitch python=3.13` and `conda activate autopanostitch` instead of the two lines with `venv`.

Then stitch the three photos of a church that come with the project, to check the installation. The panorama is saved in the folder `results`:

```bash
python examples/stitch_folder.py
```

### Install it as a package

AutoPanoStitch can also be installed like any other Python package, for example to use it in your own program. `pip` then installs all needed libraries by itself, without `requirements.txt`:

| Install from                                                            | Command                                                                                                          |
| ----------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| The folder `python`, CPU only                                         | `pip install .`                                                                                                |
| The folder `python`, with GPU                                         | `pip install ".[gpu]"`                                                                                         |
| The folder `python`, with GPU and a driver that supports only CUDA 12 | `pip install ".[gpu-cuda12]"`                                                                                  |
| GitHub, CPU only                                                        | `pip install "autopanostitch @ git+https://github.com/preethamam/AutoPanoStitch.git#subdirectory=python"`      |
| GitHub, with GPU                                                        | `pip install "autopanostitch[gpu] @ git+https://github.com/preethamam/AutoPanoStitch.git#subdirectory=python"` |

The package is not on PyPI, so `pip install autopanostitch` without a folder or address does not install this program.

* **The GPU libraries are optional.** CuPy is installed only with `[gpu]` or `[gpu-cuda12]`. Without CuPy, the program uses the CPU for everything.
* **Use a new environment** if yours already contains another OpenCV package, such as `opencv-python` or `opencv-contrib-python`. AutoPanoStitch installs `opencv-contrib-python-headless` (version 4.10 or later, below 5). All these packages use the same folder `cv2`, so two of them in one environment can break OpenCV.
* **To uninstall the package,** run `pip uninstall autopanostitch`. The libraries stay installed.

### Remove everything

Delete the folder `.venv` (with conda: `conda env remove -n autopanostitch`) and the folder of compiled functions named in the next section.

## Build and compile

Nothing has to be compiled by hand. The first run compiles the functions and keeps them in a folder of the user (`%LOCALAPPDATA%\autopanostitch` on Windows, `~/.cache/autopanostitch` on Ubuntu, `~/Library/Caches/autopanostitch` on macOS). This took 73 s on the test PC and happens again only after a change of the program, of Python or of Numba. Other settings can take a few more seconds the first time.

To build a package file for other computers:

```bash
pip install build
python -m build
```

## Usage

`inputs.yaml` lists and describes all settings, for the C++ and the Python version. Set `files.imageFolder`, the folder with one subfolder per image set, and `files.saveFolder`, the folder for the panoramas. **Both versions use the same file names, so give each its own `files.saveFolder` and `files.logFolder`**; otherwise, one replaces the files of the other. In the folder `python`:

```bash
autopanostitch ../inputs.yaml --list                           # numbers of the image sets
autopanostitch ../inputs.yaml                                  # stitch all of them
autopanostitch ../inputs.yaml --sets 1,5,8-10                  # only these sets
autopanostitch ../inputs.yaml --features.detector ORB --images.maxHeight 1000
autopanostitch --files.imageFolder images --files.saveFolder results --panorama.projection all
```

Every setting can be given on the command line, where it replaces the one of the file. The exit code is 0 if all sets were stitched, 1 if some failed, and 2 for wrong settings. `python -m autopanostitch` does the same as `autopanostitch`.

### In your own program

```python
from autopanostitch import Settings, Stitcher

if __name__ == "__main__":
    settings = Settings()
    settings.files.save_folder = "results"
    settings.panorama.projection = ["cylindrical"]
    for result in Stitcher(settings).stitch("images/Church"):
        print(len(result.panorama.images), "images", result.pictures[0].panorama.shape)
```

The scripts in `examples` and `benchmarks` also run without `pip install -e .`, for example with the Run button of VS Code; only the libraries in `requirements.txt` must be installed. `examples/stitch_all_sets.py` stitches all image sets; change its folders first. `examples/stitch_folder.py` is a complete example, and `benchmarks/time_steps.py` measures the time of every step. The [differences of the C++ version from the MATLAB version](#differences-from-the-matlab-version) apply to the Python version, too.

## Tests

```bash
pip install -e ".[gpu,dev]"
pytest
```

The tests take about one to two minutes, more in the first run. They use synthetic data and the three photos in `matlab/oop/images`, and write only to temporary folders. Tests of the GPU are skipped on computers without one, and the comparison with saved data of the MATLAB version (`test_reference.py`) without these data.

# Speed and GPU memory

These times and sizes were measured with the default `inputs.m`, without saving the panoramas, on one PC: AMD Ryzen Threadripper 2950X (16 cores), 128 GB RAM, four NVIDIA GeForce RTX 2080 Ti (11 GB each), Windows 11, MATLAB R2025b and 32 workers. Most values come from one or two runs, so expect some variation, and other results on other computers.

## Large image sets

Total time per image set, from loading the images to the blended panorama. These sets were matched pair by pair (`input.matching.pairwise = true`); for the times with global matching, the default, see [Speed of the MATLAB version](#speed-of-the-matlab-version).

| Image set      | Images | Matching on the CPU | GPU matching, first set | GPU matching, later sets |
| -------------- | ------ | ------------------- | ----------------------- | ------------------------ |
| Grand Canyon 1 | 35     | 28 s                | 21 s                    | 13 s                     |
| Rio            | 56     | 52 s                | 33 s                    | 23 s                     |

The CPU column is the code before GPU matching and the faster bundle adjustment were added, so the gain comes from both:

| Stage               | Grand Canyon 1, before | Grand Canyon 1, now | Rio, before  | Rio, now |
| ------------------- | ---------------------- | ------------------- | ------------ | -------- |
| Matching, one GPU   | 13.1 s (CPU)           | 9.5 s               | 24.6 s (CPU) | 15.1 s   |
| Matching, four GPUs | 13.1 s (CPU)           | 4.1 s               | 24.6 s (CPU) | 6.9 s    |
| Bundle adjustment   | 6.0 s                  | 2.1 s               | 16.1 s       | 5.3 s    |

Matching starts on one GPU. Starting the others takes about 11 s once per MATLAB session, so they join only when a session has enough matching work. Small sets take about as long as before.

The image numbers and outlines of 35 images on a panorama of 308 megapixels take about 14 s with a GPU and 32 s without.

## Many small image sets

`input.parallel.imageSets` sets how many small sets (up to `input.parallel.largeSet` images) are stitched at the same time. Total time for 32 small sets:

| `imageSets` | 1    | 4    | 8 (`'auto'` with four GPUs) | 16   |
| ------------- | ---- | ---- | ----------------------------- | ---- |
| Time          | 40 s | 21 s | 18 s                          | 23 s |

* **Many small sets:** use `'auto'`, which means two sets per GPU, or two without a GPU. On Windows it chooses fewer if less than 5 GB of RAM are free per set.
* **A number of your own:** the number of workers is the upper limit, but higher values than `'auto'` were slower here. Each worker needs 2-5 GB of RAM, which is not checked for your own number: a test with 32 sets used up nearly all of the 128 GB and was stopped after almost 3 minutes.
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
* **Sets at the same time:** their workers give unused GPU memory back at once, because several of them share a GPU.
* **How much memory:** matching and blending adapt the size of their parts to the free GPU memory, so very large panoramas can use more than the table shows.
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

Two things decide the total time: how fast a single set is, and how many sets run at the same time.

* **C++ is the fastest, for a single set and for all sets.** It is compiled, starts at once, and its threads share the images without copying them. It stitches up to 8 sets at the same time (with four GPUs), the largest first. This matters because OpenCV builds the search trees for matching on one thread: with one large set at a time, most processor cores wait. When the 66 large sets were still stitched one after another, all sets took 206-251 s; the pictures are the same. More sets at the same time need more memory: up to 13 GB of RAM instead of 5 GB.
* **Python is almost as fast.** It also stitches up to 8 sets at the same time, the largest first; this cut its total from 261 s to 131-139 s, and faster outlines and seams brought most of the rest. The slow parts are not run by Python itself, but by functions compiled with Numba, by OpenCV and by the GPUs. The sets run in separate processes, each with its own share of the threads, while all sets of the C++ version share the same threads.
* **MATLAB is the slowest, for a single set and for all sets.** It stitches the large sets one after another, and each of them takes longer:
  * Its workers are separate processes, so images and features are copied between them.
  * Fewer steps run in parallel. Reading the images and checking the pairs use all workers, but the bundle adjustment runs in one process. Inside a worker, parallel loops run one after another, which slows down the small sets stitched at the same time.
  * Matching takes the most time: about 15 s of the 31-34 s for Rio, although all versions use the search trees of OpenCV. The C++ and Python versions need about 3 s for this step.
  * MATLAB code has more overhead than compiled code, mainly in steps with many small calculations. Without matching, Rio still takes 16-19 s in MATLAB; the C++ version needs 6-8 s with matching.
* **Both MATLAB versions are about equally fast.** They use the same algorithms, and the same version varied by up to 18% between two runs.

The shares of the other MATLAB causes were not measured separately.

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

# Note

This program produces the projections listed below. The inputs for feature extraction, matching and image matching should be selected. Image pairs are always matched with a projective transform, which fits every camera motion. The camera model is chosen later, in the bundle adjustment: rotating cameras use the SO(3) formulation (rotation and focal length), which works well for `planar`, `cylindrical` and `spherical` panoramas. It does not fit flat scenes such as flatbed scans or whiteboards, so these have their own bundle adjustment. Choose the model with `input.panorama.cameraMotion`.

`input.panorama.cameraMotion` tells how the camera moved between the images. The choices match the camera motions of Microsoft Image Composite Editor (ICE) and Adobe Photoshop:

| `input.panorama.cameraMotion` | Image Composite Editor        | Model                                             | Use it for                                  | Changes to each image                                                 |
| ------------------------------- | ------------------------------ | ------------------------------------------------- | ------------------------------------------- | --------------------------------------------------------------------- |
| `'auto'` (default)            | Auto-detect                    | Rotation, or one of the planar models below       | Mixed image sets                            | Rotating camera, or the best planar motion if a flat scan is detected |
| `'rotating'`                  | Rotating motion                | Rotation and focal length                         | Camera turned on the spot                   | Rotation and focal length                                             |
| `'planar'`                    | Planar motion                  | Similarity / Collage (Photoshop)                 | Flatbed scans, microscope images, collages  | Shift, rotation, scale                                                |
| `'planarSkew'`                | Planar motion with skew        | Affine                                            | Scans with unequal scale or shear           | As above, with skew                                                   |
| `'planarPerspective'`         | Planar motion with perspective | Projective (homography)                           | Walls, floors and whiteboards taken by hand | As above, with perspective                                            |
| `'translation'`               | -                              | Translation (shift only) / Reposition (Photoshop) | Images that must not be rotated or scaled   | Shift only                                                            |

With `'auto'`, a flat scan is aligned with all four planar motions. The Bayesian information criterion (BIC) chooses between them: more parameters must improve the fit clearly, otherwise the simpler motion is used. The scores are printed. The rotation model is kept if the planar solution is degenerate. If you choose `'planarPerspective'` or `'planarSkew'` and the result is degenerate, the next simpler planar model is used and a message is printed. Flat panoramas ignore the projection and are not straightened. Their file name still starts with the chosen projection, followed by the camera motion, e.g. `spherical_planarSkew_1_1_<set name>.jpg`.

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

The program can recognize multiple panoramas in one image set. This work is in progress; further improvements, such as better runtime speed optimization will be made in the future.

Based on the extensive tests on the [AutoPanoStitch Stitching Datasets Compilation](https://1drv.ms/f/s!AlFYM4jwmzqrtaBpxVMpJegvN9QVZw?e=UIaYug) datasets, AutoPanoStitch's robustness and stability to stitch images are comparable to AutoStitch or Microsoft Image Composite Editor, which automatically stitches challenging panoramas. The bundle adjustment has been rewritten for better runtime and robustness (see [Version history](#version-history)). Lastly, on many occasions, PTGui, OpenPano, and OpenCV's stitching module fail to stitch autonomously.

# Full-size panoramas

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

The MATLAB code is in [scaleCamerasToImages.m](matlab/functional/rendering/scaleCamerasToImages.m).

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

More accurate alignment is planned, see [Future work](#future-work).

# Bundle adjustment

Matching tells the program how two neighboring images fit together. If the images were simply attached to each other, one after another, every small error would be passed on to the next image. After a full turn, the last image would no longer meet the first one. Bundle adjustment prevents this: it moves all cameras together until all matches of all image pairs fit as well as possible. All four versions use the same method.

## How a panorama is adjusted

1. **Start with the best connected image.** It becomes the reference image. Its rotation is the identity matrix (`R = I`) and stays fixed, so the rotations of all other images are relative to it; only its focal length is adjusted. In a flat scene, its whole homography is the identity matrix. After the adjustment, straightening turns all cameras of a rotating panorama together, so the final rotation of the reference image can differ from the identity.
2. **Add the best matching image.** Its first rotation is fitted to the matches with all images already added, so an image that closes a loop is held from both sides.
3. **Adjust all cameras added so far.** Up to 10 Levenberg-Marquardt steps reduce the distances between the matched points, measured in pixels in both images. The Huber error function limits the influence of wrong matches.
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

With `'auto'`, the program starts with a turning camera. If the camera in fact moved along a flat scene, the estimated focal length grows without limit. When it exceeds 4 times the image size and the panorama spans less than 60 degrees, all four flat motions are fitted. The Bayesian information criterion (BIC) then selects the simplest one that explains the matches well.

## Lessons from difficult image sets

The method of the paper works well for most panoramas. These image sets needed more; the numbers are from the development of the MATLAB version:

| Problem                                                                               | Solution                                                            | Before                        | After     |
| ------------------------------------------------------------------------------------- | ------------------------------------------------------------------- | ----------------------------- | --------- |
| The focal length collapsed, and the panorama was only a few pixels wide (Cracks sets) | Reject steps that change a focal length by more than a factor of 2  | 6 of 35 runs                  | 0 of 35   |
| The 360-degree panorama Grail was crooked                                             | Fit a new image to all its neighbors, not only to the best one      | 5 of 12 runs                  | 0 of 12   |
| Matches fell behind a camera while the loop was still open (Grail)                    | Reject steps that put more points behind a camera                   | Error of 155 pixels           | 1.1 pixels |

The three solutions work together. They also reduced the error of the set Campus 2 from 40-46 to 1.5 pixels.

## Full and sparse equations

Every step solves a system of linear equations with one block for each pair of images. Only the blocks of linked images are not zero. Aerial234, an aerial survey with 235 images and 844 links, fills only 3.5% of its blocks.

A full matrix stores the zeros, too, and the time to solve it grows with the third power of the number of images. For 5,000 images it would need 3.2 GB for turning cameras and 12.8 GB for `planarPerspective`. The sparse solver stores and solves only the blocks that matter. It works for all camera motions, and the program switches to it by itself:

| Version            | Full matrix            | Sparse from  | Sparse solver                                            |
| ------------------ | ---------------------- | ------------ | -------------------------------------------------------- |
| MATLAB (both)      | Below 1,000 images     | 1,000 images | Sparse Cholesky factorization of MATLAB                  |
| C++                | Below 100 images       | 100 images   | Own block Cholesky factorization, without another library |
| Python             | Below 100 images       | 100 images   | The same as in C++, compiled by Numba                    |

The limit of MATLAB is higher because its full solver uses all processor cores, while those of C++ and Python use one. For small panoramas, organizing the blocks would cost more than it saves.

**One solution of the equations, full / sparse.** Synthetic grids, each image linked to its neighbors to the right, below and diagonally:

| Images and motion                        | MATLAB         | C++             | Python          |
| ---------------------------------------- | -------------- | --------------- | --------------- |
| 100, `rotating`                          | 1.5 / 2.8 ms   | 1.8 / 0.5 ms    | 3.8 / 0.5 ms    |
| 240 (MATLAB: 235), `rotating`            | 6.2 / 8.6 ms   | 22 / 1.2 ms     | 60 / 2.1 ms     |
| 1,000, `rotating`                        | 157 / 55 ms    | 1,450 / 16 ms   | 7,470 / 27 ms   |
| 5,000, `rotating`                        | 14.7 / 0.76 s  | not run / 0.19 s | not run / 0.28 s |
| 1,000, `planarPerspective`               | 1.17 / 0.27 s  | 11.2 / 0.10 s   | 55.6 / 0.15 s   |

## Time on real image sets

**Aerial234,** 235 images, the whole adjustment with both solvers. The solver that the program chooses by itself is in bold:

| Version                 | Full        | Sparse    | Sparse is        |
| ----------------------- | ----------- | --------- | ---------------- |
| MATLAB, functional      | **40-42 s** | 37-40 s   | About as fast    |
| MATLAB, object-oriented | **40-42 s** | 39-40 s   | About as fast    |
| C++                     | 6.3 s       | **1.7 s** | 3.8 times faster |
| Python                  | 22.6 s      | **2.0 s** | 11 times faster  |

C++ and Python adjusted the same 844 links; both MATLAB versions found 846 links with their own matching (range of three runs). MATLAB gains almost nothing here, because solving the equations is only a small part of its time.

**Ordinary image sets,** below 100 images and therefore with the full matrix. This is the time of the whole stage, from finding the panoramas to the final cameras, range of three runs with default settings:

| Image set                          | Images | Motion found        | MATLAB     | C++         | Python      |
| ---------------------------------- | ------ | ------------------- | ---------- | ----------- | ----------- |
| Grand Canyon 1                     | 35     | `rotating`          | 2.3-3.4 s  | 0.07 s      | 0.16-0.18 s |
| Rio                                | 56     | `rotating`          | 6.4-7.1 s  | 0.15-0.16 s | 0.29-0.32 s |
| Cracks - Experiment 1              | 63     | `planarPerspective` | 3.6-5.5 s  | 0.17-0.20 s | 0.35-0.40 s |
| Faculty of Engineering parking lot | 80     | `rotating`          | 8.8-10.3 s | 0.24-0.27 s | 0.46-0.55 s |
| DendriticCrystal                   | 90     | `planar`            | 2.4-2.7 s  | 0.27-0.39 s | 0.41-0.43 s |

The MATLAB times in this table are those of the object-oriented version. C++ and Python gain most here because the adjustment consists of very many small steps, which suit compiled code. All times are from the PC described in [Speed and GPU memory](#speed-and-gpu-memory).

## Is the result the same?

* **Full and sparse agree.** The cameras of 19 real image sets differ by less than 0.00000000000001 (1e-14), those of Aerial234 by at most about 1e-13. These are rounding errors.
* **Ordinary panoramas did not change.** The C++ program before and after adding the sparse solver made 372 byte-identical pictures from 170 image sets.
* **Every camera motion is tested** in all versions with both solvers, on synthetic grids of images whose true positions are known, with up to 1,040 images.

One limit remains: all cameras are adjusted again after each added image. With thousands of images this takes too long even with the sparse solver, see [Future work](#future-work).

## Bundle adjustment compared with Brown and Lowe

The bundle adjustment (`bundleAdjustmentRKfFast`) is based on Section 4 of [Brown and Lowe (2007)](https://link.springer.com/article/10.1007/s11263-006-0002-3). The camera model, error function and solver are the same. The initialization, rotation update and step control are modified to make it more robust, mainly for wide and 360-degree panoramas.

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

The `'PaperExact'` option of `bundleAdjustmentRKfFast` (`false` by default) uses the paper's choices for the first four differences. It is meant for comparison only, because it can fail on wide and 360-degree panoramas. The object-oriented MATLAB version has it as the `PaperExact` property of `autopanostitch.adjustment.RotatingAdjuster`; the Python and C++ versions do not have it.

# Image stitching/panorama datasets

Creating image stitching datasets takes a lot of time and effort. During my Ph.D. days, I tried to compile datasets that were comprehensive to have `planar`, `cylindrical`, `spherical`, and full view `360 x 180-degree` panoramas. These datasets posed a real challenge to the automatic stitching method. If all these datasets are stitched well, it definitely shows the robustness of your stitching method.

All these datasets are public! Some of them were from my Ph.D. studies (especially on cracks) and most of them were downloaded from the internet. I do not remember the individual names of the dataset providers. But I acknowledge their work and I am thankful to all of them! I hope you appreciate their efforts in making these datasets public to advance the research!

Below are some samples from the datasets. There are 150+ `panorama` or `image stitching/registration` datasets in total. You can download them in [AutoPanoStitch Stitching Datasets Compilation](https://1drv.ms/f/s!AlFYM4jwmzqrtaBpxVMpJegvN9QVZw?e=UIaYug). Please note that this dataset compilation is more aligned towards the qualitative analysis of the image stitching problem. For quantitative analaysis, I recommend using [Quantitative Image Stitching Datasets](https://github.com/visionxiang/Image-Stitching-Dataset). If I come across any interesting and challenging datasets, I will expand this compilation.

| Type         | Images                                                                                 |
| ------------ | -------------------------------------------------------------------------------------- |
| CMU          | ![dataset_samples_CMU0](assets/dataset_samples/dataset_samples_CMU0.png)               |
| Grand Canyon | ![dataset_samples_grandcanyon](assets/dataset_samples/dataset_samples_grandcanyon.png) |
| Shanghai     | ![dataset_samples_shanghai](assets/dataset_samples/dataset_samples_shanghai.png)       |
| UCSB         | ![dataset_samples_ucsb4](assets/dataset_samples/dataset_samples_ucsb4.png)             |
| Yellowstone  | ![dataset_samples_yellowstone](assets/dataset_samples/dataset_samples_yellowstone.png) |
| Rio          | ![dataset_samples_rio](assets/dataset_samples/dataset_samples_rio.png)                 |

## Known issues

The names of the settings are those of `inputs.m`. In `inputs.yaml`, for the C++ and Python versions, they are the same without `input.`.

In all versions:

1. **Parallax.** If the camera moves between the shots, near and far objects shift by different amounts, and no single camera model can align both. Objects can then look broken at the seams or, with `input.blending.seamFinder = 'none'`, appear twice.
2. **Lens distortion** is not modeled, so small misalignments can remain.
3. **Few or wrong matches** can split a set, lose an image or bend the panorama. Flat scans with a repeated pattern are the most likely to be linked wrongly, for example the set Cracks - Experiment 4 (dark). Increase `input.verification.maxTrials`, align at a higher resolution (`input.images.maxHeight`, `input.images.maxWidth`), or try another `verification.seed` (not in the functional MATLAB version; run the set again there).
4. **Long lenses and flat scans can be confused** with `input.panorama.cameraMotion = 'auto'`, because they look nearly the same. If a panorama comes out wrong, set the motion yourself: `'rotating'` for a turned camera, or one of the planar motions for a scan.
5. **Pairwise matching is strict.** With `input.matching.threshold = 1.5`, low-contrast scans can lose images; try 5 or more. Binary features (HARRIS, FAST, BRISK and ORB) need at least 10. Global matching, the default, does not use this setting.
6. **White image borders can leave dark bands** along the seams with `input.blending.seamFinder = 'graphcut'`. Crop the borders from the images, or use `'none'`.

Only in the MATLAB versions:

1. **They are much slower than the C++ and Python versions**, mostly for large image sets, see [Why the times differ](#why-the-times-differ).
2. **Results can differ between runs.** The functional version picks the matches for RANSAC and MLESAC at random. The object-oriented version starts from `Verification.Seed`, but the approximate searches can still find slightly different matches.
3. **MATLAB's own functions keep fewer matches.** `matchFeatures` and `estgeotform2d` are stricter than the functions written from scratch, so image pairs can stay unconnected. If a panorama is distorted or incomplete, try the other setting of `input.matching.useMATLAB` (pairwise matching only) and `input.verification.useMATLAB`. Pairwise matching without MATLAB's functions is slower.

Only in the C++ version:

1. **It can stop at the start if all GPUs are hidden.** The NVIDIA driver 621.24 crashes in its own start function when it finds no GPU, for example with `CUDA_VISIBLE_DEVICES=-1`. Add `--parallel.maxGPUs 0`, which does not use the driver.
2. **Many large sets at the same time need a lot of memory**, up to 13 GB of RAM for all 170 image sets. Set `parallel.imageSets` to a smaller number if that is too much.

Only in the Python version:

1. **There is no SURF detector** with the OpenCV packages of `pip`, because it is patented. Setting `features.detector: SURF` stops with a message. The other detectors work.
2. **The first run is slow**, because Numba compiles the functions, see [Build and compile](#build-and-compile-2).

## Future work

Planned for version 4.1.0: image sets with thousands of images, for example from one large HDF5 or Arrow file. The size of the file is not a problem today, because only the image that is being loaded is read from it. The later steps, however, need more and more time and memory as the number of images in one set grows. The largest Arrow set tested has 235 images. If a file holds many separate scenes, save each scene in its own folder, so that it is an image set of its own.

* **Image pairs:** keep only the pairs with matches instead of all possible ones.
* **Bundle adjustment:** all images are adjusted again after each added image, which takes too long for thousands of images.
* **Matching:** search the features in parts if they do not fit into the memory.
* **Images:** do not keep all of them in memory, and warn before the memory runs out.

Also planned for version 4.1.0: saving panoramas in the Large Document Format of Photoshop (`.psb`), which allows up to 300,000 pixels per side, in all versions.

Also planned for version 4.1.0, for more accurate alignment:

* **Full-size refinement:** with `input.panorama.fullSize = true`, the images are aligned at the reduced size, and small errors are magnified with the images. The matched points are to be located again in the original images, followed by one more bundle adjustment.
* **Lens distortion:** estimate it in the bundle adjustment and correct it in the panorama.
* **Parallax:** align the overlaps locally, so that fewer objects look broken or appear twice when the camera moved between the shots.

## Version history

* [AutoPanoStitch release 4.0.0](https://github.com/preethamam/AutoPanoStitch/releases/tag/4.0.0):

  * The README has new examples from civil infrastructure, archeology and drone imaging, compared with the other programs.
  * Global matching is now the default (`input.matching.pairwise = false`). Set it to `true` to do without the MEX functions and the OpenCV DLL.
  * The MEX functions can be compiled for macOS and Linux, which makes global matching available there, see [Compile the MEX functions on macOS and Linux](#compile-the-mex-functions-on-macos-and-linux). One toolbox file can hold those of several systems.
  * The exhaustive search for binary features with several threads (`matchFeaturesScratch`, `'Approximate'`) is about six times as fast, with the same result.
  * The top-level folders have lower-case names: `matlab`, `python` and `cpp`. `MATLAB/Procedural Program` is now `matlab/functional`, and `MATLAB/Object-Oriented Program` is `matlab/oop`.
  * New object-oriented MATLAB version in `matlab/oop`, see [Object-oriented MATLAB version](#object-oriented-matlab-version).
  * `opencv_world4120.dll` is now in the root folder of the project, once for all versions, instead of the `mex` folder of the functional version.
  * New C++ version in `cpp`, see [C++ version](#c-version). `inputs.yaml` holds its settings.
  * New Python version in `python`, see [Python version](#python-version). It uses `inputs.yaml`, too.
  * All versions read image sets in HDF5 and Arrow files, can stitch the sets of a list (`files.setList`) and use the full brightness range of 16-bit images, see [Image sets in HDF5 and Arrow files](#image-sets-in-hdf5-and-arrow-files).
  * Fixed: with more than about 46,000 matches between two images, RANSAC could stop after its first sample and lose the pair.
  * Fixed: `estimateTransformationRANSAC` with `'rigid'` no longer changes the scale. The stitching uses only `'projective'`, so panoramas do not change.
  * The settings in `inputs.m` are grouped by stage and have clearer names, see the table below. An `inputs.m` from an older release does not work any more. The defaults are the same. On/off settings are `true` or `false` instead of 1 or 0.
  * Faster: RANSAC computes its trials in batches (image matching takes 3-6 times less time on larger sets), images are loaded and searched for features in one step, and the block gains of the seams and the filter of global matching are vectorized. With the same feature matches and random numbers, the panoramas are the same as before.
  * Pairwise matching runs on the GPUs (`input.matching.useGPU = true`). It compares all features, so the matches are the same as those of `matchFeatures` with `'Exhaustive'` and do not change between runs; the approximate search missed about 0.5% of them. The matching of 56 images takes 7 s with four GPUs and 16 s with one, instead of 25 s with 32 CPU workers. Without a GPU and for binary features, nothing changes.
  * Bundle adjustment is about three times as fast on large sets with the same result, and several panoramas of one image set are adjusted at the same time.
  * Sparse bundle adjustment for large panoramas, for every camera motion: only the entries of linked images are stored and solved. The program switches by itself, from 100 images on in Python and C++ and from 1,000 images on in MATLAB, whose full solver is faster. Smaller panoramas use the full matrix as before, with the same result. See [Bundle adjustment](#bundle-adjustment).
  * `input.parallel.imageSets` stitches several small image sets at the same time (`'auto'` by default; `1`: one after another).
  * Less memory: the workers read the features from a shared temporary file instead of receiving a copy each, original images are kept only for full-size rendering, and every picture is saved and released before the next one is rendered.
  * The image outlines on the annotated panorama follow the border of the warped images pixel by pixel, in all versions. Before, they were smooth lines a little inside of the images. A thicker line grows inwards only, so it never leaves the images. The line width now grows with the panorama in every projection. Panoramas above 715 megapixels are annotated too.
  * Global matching no longer stops with an error when hashing finds too few neighbors for a binary feature (BRISK, ORB), or when an image set has fewer features than `input.matching.k`.
  * The orthographic, vedutismo and fisheye projections no longer count hidden points for the size of the canvas. The panoramas can move by a fraction of a pixel.
  * Image sets that are stitched at the same time use much less GPU memory, and on Windows `input.parallel.imageSets = 'auto'` takes the free RAM into account.
  * New folder `tests`: `runAllTests` checks the matching, transforms, bundle adjustment, rendering and whole image sets with synthetic data.
  * The code is simpler: `main.m` calls the new functions `stitchImageSets` and `stitchImageSet`, and the image data, image pairs and panoramas are passed on as struct arrays. `cropNsavePanorama` is now `savePanorama`.
  * `matchFeaturesScratch` no longer stops with an error when an image has no features, or only one with the `'kdtree'` search.
  * The `'kdtree'` search is much faster in all versions: it visits the most promising candidates first and stops after 200, as in Lowe's SIFT paper, instead of searching until the result is certain. It misses 1-3% of the matches of the exact search. In the C++ version, matching 23 images with 255,000 features takes 8 s instead of 515 s. In MATLAB, it uses a new MEX function for 64-bit Windows; without it, the old, slow search runs.
  * `input.verification.showMatches` shows the matches of the linked image pairs. Before, it had no effect.
  * New names of the settings (all are fields of `input`):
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

  * The README compares AutoPanoStitch with AutoStitch, the OpenCV Stitcher and OpenPano on 22 image sets, with a conclusion for each program. The code is unchanged since release 3.4.0.
* [AutoPanoStitch release 3.4.0](https://github.com/preethamam/AutoPanoStitch/releases/tag/3.4.0):

  * `input.cameraMotion = 'auto'` chooses the planar motion of a flat scan with the Bayesian information criterion (BIC): `'translation'`, `'planar'`, `'planarSkew'` or `'planarPerspective'`. Before, it always used `'planarPerspective'`, which made images drift in size on scans without perspective, such as microscope strips. File names contain the chosen motion.
  * `input.cameraMotion = 'auto'` detects flat scans more reliably: the limit for focal length / image size is 4 instead of 5. A narrow panorama of a rotating camera with a long lens (about 145 mm or more, full-frame equivalent) can be taken for a flat scan. Use `'rotating'` for it.
  * `estimateTransformationRANSAC` restores the previous warning state instead of turning all MATLAB warnings on.
* [AutoPanoStitch release 3.3.0](https://github.com/preethamam/AutoPanoStitch/releases/tag/3.3.0):

  * `input.cameraMotion` replaces `input.AutoPlanar` and adds planar models with fewer parameters: `'planar'`, `'planarSkew'` and `'translation'`. Use `'auto'` for `input.AutoPlanar = true` (the results are the same) and `'rotating'` for `false`.
  * `input.transformationType` is removed. Image pairs are always matched with a projective transform, as with the previous default. Choose the model of a flat scene with `input.cameraMotion`.
  * The file names of saved panoramas contain the camera motion instead of the transformation type, e.g. `spherical_rotating_1_1_<set name>.jpg`. With `'auto'`, it is the detected motion. Existing files are not replaced.
  * `input.panorama2DisplaynSave` is renamed to `input.panoramaProjection`. The values are the same. If you use your own `inputs.m`, rename it there too.
  * `input.panoramaProjection = "auto"`, the new default, chooses a planar, cylindrical or spherical projection from the angles that the images cover. Set `"spherical"` for the previous default.
  * 13 new projections: `"mercator"`, `"vedutismo"` (Panini), `"fisheye"`, `"circularFisheye"`, `"orthographic"`, `"transverseCylindrical"`, `"transverseSpherical"`, `"transverseMercator"`, `"transverseVedutismo"`, `"stereographicDown"`, `"littlePlanet"`, `"cubeFace"` and `"fullSphere"`. `"all"` renders every projection.
  * Full-size panoramas are much faster. Images are aligned at a reduced size (`input.heightLimit`, `input.widthLimit`) and can be rendered from the original files with `input.renderFullSize = true`. The default, `false`, gives smaller panoramas made from the reduced images, as before.
  * `input.resizeImage` is removed. Set `input.heightLimit` and `input.widthLimit` to `Inf` to align at the original size, as `input.resizeImage = 0` did.
  * New defaults: panoramas are saved (`input.imageWrite = true`) but not shown (`input.displayPanoramas = false`). A second copy with the image numbers and outlines is saved too (`input.showPanoramaImgsNums = true`, `input.showCropBoundingBox = true`).
  * Panoramas are saved as JPEG by default (`input.imageFormat = 'jpg'`, `input.jpegQuality = 95`). `'png'` and `'tif'` are lossless. Existing PNG files are not replaced.
  * Rendering is rewritten and several times faster for every projection, blending method and flat scan. It uses all supported GPUs (`input.maxGPUs` limits the number). Panoramas that do not fit into the free GPU memory are blended in tiles, so smaller GPUs work too. Without a GPU, or when almost no GPU memory is free, the CPU is used.
  * `input.panoramaScale` sets the size of the panorama in percent. `input.maxPanoramaWidth` and `input.maxPanoramaHeight` limit it in pixels. The aspect ratio is kept, and the defaults (`100` and `Inf`) do not reduce it.
  * Flat scans use the same gain compensation as rotating cameras, which evens out the brightness better.
  * The canvas ends exactly at the outermost image pixels in every projection and for flat scans. Before, a black margin of at least 6 pixels was kept around rotating-camera panoramas. Black corners between curved image edges remain; `input.cropPanorama = true` removes them.
  * Automatic cropping no longer runs up to 2 pixels past the found rectangle.
  * Large JPEG files are saved faster, and automatic cropping is faster with the same result.
  * `input.showPanoramaImgsNums` and `input.showCropBoundingBox` work independently: the first draws the image numbers, the second the image outlines. An annotated panorama is saved if either is on. Before, both had to be on. Panoramas above 715 megapixels are not annotated, and a warning is printed.
  * `input.ApproxNumTables`, `input.ApproxBitsPerKey` and `input.ApproxProbes` are removed. They had no effect, so results do not change.
  * `input.resizeStitchedImage` and `input.useMATLABImwarp` are removed. Use `input.panoramaScale` or the pixel limits to get a smaller panorama.
  * Multiband blending can now cut seams between the images (`input.seamFinder = 'graphcut'`, the new default). Every pixel takes its detail from one image, so parallax and moving objects no longer appear twice. `input.blockGains` evens out vignetting, `input.seamBands` sets the number of bands, and `input.seamBase` sets how overall brightness is blended. `input.seamFinder = 'none'` blends as before. Objects can still be cut or repeated where the images do not line up, and rendering takes somewhat longer than with `'none'`.
  * Photos with the rare mirrored EXIF orientations 5 and 7 are loaded upright.
  * `estimateTransformationRANSAC` fits rotated images with `'similarity'` and `'rigid'`, and `estimateTransformationMLESAC` no longer stops with an error when no valid model is found. The default settings use neither, so results do not change.
  * Captions, scale bars, logos and time stamps printed at the same place on every image no longer align the images. Before, such images could be stacked on top of each other, which gave a small, distorted panorama.
  * Wrong matches between images with a narrow overlap are found and dropped. They used to pass the match test at random and could distort the alignment.
* [AutoPanoStitch release 3.2.3](https://github.com/preethamam/AutoPanoStitch/releases/tag/3.2.3): Added `opencv_world4120.dll`, which global feature matching needs on 64-bit Windows, to the repository (with Git LFS) and to the release assets. No code changes.
* [AutoPanoStitch release 3.2.2](https://github.com/preethamam/AutoPanoStitch/releases/tag/3.2.2): Changed the thumbnail image on the MATLAB File Exchange page. No code changes.
* [AutoPanoStitch release 3.2.1](https://github.com/preethamam/AutoPanoStitch/releases/tag/3.2.1): Documentation only, no code changes. Updated the MATLAB File Exchange title and link, corrected the list of feature detectors, and noted the MATLAB release used for testing.
* [AutoPanoStitch release 3.2.0](https://github.com/preethamam/AutoPanoStitch/releases/tag/3.2.0):

  * Bundle adjustment: rewritten as `bundleAdjustmentRKfFast` (rotation and focal length) and `bundleAdjustmentHFast` (planar homography). Both compute the residuals and Jacobians in vectorized form. New safeguards prevent the focal length from collapsing, which used to produce tiny or distorted panoramas.
  * Planar scenes: `input.AutoPlanar` detects a camera moving over a flat scene and switches to the planar model.
  * Image matching: `imageMatching` now also finds the individual panoramas. It keeps a weak image pair when that pair closes a loop, e.g. in a 360-degree panorama.
  * Rendering: added `input.planarView`, `input.fullPlanarPanorama` and `input.planarWideAction` for planar projections. The cut of a wrap-around panorama is placed in a gap between the images when there is one, and the canvas is never wider than 360 degrees. Planar and stereographic panoramas above 50 megapixels are scaled down instead of cropped.
  * Annotations: image outlines continue correctly across the cut of a 360-degree panorama. Line width and font size scale with the image size.
  * Straightening: vertical panoramas (camera tilting up and down) are now straightened as well.
  * Image loading: added `input.imageAutoOrientation` to turn the EXIF-based rotation on or off. Resizing now keeps the aspect ratio of every image.
  * Defaults: `input.maxIter` is now 1000 and `input.MaxMatches` is 500.
  * Fixed `matchFeaturesScratch` failing with the `'Exhaustive'` method on non-binary features such as SIFT.
  * The Optimization Toolbox is no longer required.
  * Code quality: functions validate their inputs with `arguments` blocks and have MATLAB-style help, e.g. `help matchFeaturesScratch`.
  * Upgrading: `input.forcePlanarScan` and `input.resizeImagePanoramaCluster` were removed. If you use your own `inputs.m`, add the new options listed above.
* [AutoPanoStitch release 3.0.0](https://github.com/preethamam/AutoPanoStitch/releases) and later releases: Bundle adjustment optimization was performed to solve for all of the camera parameters, [θ1,θ2,θ3,f], jointly.
* [AutoPanoStitch release 2.9.2](https://github.com/preethamam/AutoPanoStitch/releases/tag/2.9.2) and earlier releases: Bundle adjustment optimization was performed on the homography matrix.

## Citation

### Original work

1. Brown, Matthew, and David G. Lowe. "Automatic panoramic image stitching using invariant features." International journal of computer vision 74 (2007): 59-73.
2. Brown, Matthew, and David G. Lowe. "Recognising panoramas." In ICCV, vol. 3, p. 1218. 2003.

```bibtex
@article{brown2007automatic,
  title={Automatic panoramic image stitching using invariant features},
  author={Brown, Matthew and Lowe, David G},
  journal={International journal of computer vision},
  volume={74},
  pages={59--73},
  year={2007},
  publisher={Springer}
}

@inproceedings{brown2003recognising,
  title={Recognising panoramas.},
  author={Brown, Matthew and Lowe, David G and others},
  booktitle={ICCV},
  volume={3},
  pages={1218},
  year={2003}
}
```

### Cracks change detection datasets

Image stitching datasets for cracks are made available to the public. If you use the dataset related to the cracks in this compilation in your research, please use the following BibTeX entry to cite:

```bibtex
@PhdThesis{preetham2021vision,
author = {{Aghalaya Manjunatha}, Preetham},
title = {Vision-Based and Data-Driven Analytical and Experimental Studies into Condition Assessment and Change Detection of Evolving Civil, Mechanical and Aerospace Infrastructures},
school =  {University of Southern California},
year = 2021,
type = {Dissertations & Theses},
address = {3550 Trousdale Parkway Los Angeles, CA 90089},
month = {December},
note = {Condition assessment, Crack localization, Crack change detection, Synthetic crack generation, Sewer pipe condition assessment, Mechanical systems defect detection and quantification}
}
```

# Licensing

The original implementation of the automatic panaroma stitching by Dr. Matthew Brown was written in C++ and licensed under the University of British Columbia. This is being programmed and made available to public for academic and research purposes only. Please cite the relevant citations as provided in the main file.

Global matching uses [OpenCV](https://opencv.org) 4.12 (Apache License 2.0). The licenses of OpenCV and its components are in the file [`OPENCV_LICENSES`](OPENCV_LICENSES) in the root folder of the project; the MATLAB toolbox has a copy next to its MEX functions.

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

The Python version uses these packages, which `pip` downloads with their licenses:

| Package                                                                                                       | License                                            |
| ------------------------------------------------------------------------------------------------------------- | -------------------------------------------------- |
| [NumPy](https://numpy.org), [SciPy](https://scipy.org), [threadpoolctl](https://github.com/joblib/threadpoolctl) | BSD 3-Clause                                       |
| [OpenCV](https://opencv.org) and its extra modules                                                             | Apache License 2.0                                 |
| [Numba](https://numba.pydata.org)                                                                              | BSD 2-Clause                                       |
| [oneTBB](https://github.com/uxlfoundation/oneTBB)                                                              | Apache License 2.0                                 |
| [PyYAML](https://pyyaml.org)                                                                                   | MIT                                                |
| [h5py](https://www.h5py.org), optional                                                                         | BSD 3-Clause; the HDF5 library has the same        |
| [CuPy](https://cupy.dev), optional                                                                             | MIT; the CUDA libraries have the license of NVIDIA |

# Acknowledgements

I express my sincere gratitude to Dr. Matthew Brown for his invaluable time in discussion and who provided clarifications on many questions. In addition, I am thankful to all the authors who made their image stitching datasets public.

# Feedback

Please rate and provide feedback for the further improvements.
