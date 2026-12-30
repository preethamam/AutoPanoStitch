# Gallery

[Back to the README](../README.md)

[Image stitching](https://en.wikipedia.org/wiki/Image_stitching) combines overlapping images into one picture with a wider view or a higher resolution. It is best known from panoramic photography, but many other fields use it:

* **Inspection:** close-range images of bridges, tunnels, dams, buildings, pavements, pipelines, wind turbines, aircraft and ship hulls show defects such as cracks in the context of the whole surface.
* **Mapping and remote sensing:** aerial and satellite images become mosaics for cartography, land monitoring and agriculture.
* **Medical imaging and microscopy:** neighboring fields of view show large tissue sections or mineral specimens at high magnification.
* **Digitization and archiving:** partial scans of blueprints, maps, newspapers and manuscripts become one flat image.
* **Autonomous systems and defense:** a wider field of view helps to observe the surroundings and to detect and track targets.

AutoPanoStitch stitches still images. Video, tracking, super-resolution and stabilization are beyond its scope.

## Scientific and engineering disciplines

Image sets stitched with AutoPanoStitch and other programs. Click an image to enlarge it.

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
      <a href="../assets/comparison/cracks_pavement_autopanostitch.jpeg"><img src="../assets/comparison/cracks_pavement_autopanostitch.jpeg" width="160" alt="Cracks - Pavement, AutoPanoStitch"></a>
    </td>
    <td align="center"><a href="../assets/comparison/cracks_pavement_autostitch.jpeg"><img src="../assets/comparison/cracks_pavement_autostitch.jpeg" width="160" alt="Cracks - Pavement, AutoStitch"></a></td>
    <td align="center">No result</td>
    <td align="center">No result</td>
    <td>AutoStitch: part of the lower edge is missing.</td>
  </tr>
  <tr>
    <td><b>Archeology</b></td>
    <td><b>Archeological artifacts 1</b><br>28 images of amphorae on the seabed (flat scan). The images form two panoramas; one is shown</td>
    <td align="center">
      <a href="../assets/comparison/archeological_artifacts_1_autopanostitch.jpeg"><img src="../assets/comparison/archeological_artifacts_1_autopanostitch.jpeg" width="98" alt="Archeological artifacts 1, AutoPanoStitch"></a>
    </td>
    <td align="center"><a href="../assets/comparison/archeological_artifacts_1_autostitch.jpeg"><img src="../assets/comparison/archeological_artifacts_1_autostitch.jpeg" width="133" alt="Archeological artifacts 1, AutoStitch"></a></td>
    <td align="center">No result</td>
    <td align="center">No result</td>
    <td>AutoStitch: the scan is distorted and widens toward the bottom.</td>
  </tr>
  <tr>
    <td><b>Materials</b></td>
    <td><b>ZirconBSE</b><br>4 backscattered electron (BSE) images of zircon grains, 250x magnification</td>
    <td align="center">
      <a href="../assets/disciplines/zircon_bse_panorama.jpeg"><img src="../assets/disciplines/zircon_bse_panorama.jpeg" width="160" alt="ZirconBSE, AutoPanoStitch"></a>
    </td>
    <td align="center"><a href="../assets/comparison/zircon_bse_autostitch.jpeg"><img src="../assets/comparison/zircon_bse_autostitch.jpeg" width="160" alt="ZirconBSE, AutoStitch"></a></td>
    <td align="center"><a href="../assets/comparison/zircon_bse_opencv.jpeg"><img src="../assets/comparison/zircon_bse_opencv.jpeg" width="160" alt="ZirconBSE, OpenCV Stitcher"></a></td>
    <td align="center">No result</td>
    <td>AutoStitch: only part of the scan is stitched. OpenCV Stitcher: the scan is badly distorted, with overlapping grains.</td>
  </tr>
  <tr>
    <td rowspan="2"><b>Document digitization and archiving</b></td>
    <td><b>Newspaper</b><br>4 partial images of a newspaper page (flat scan)</td>
    <td align="center">
      <a href="../assets/comparison/newspaper_autopanostitch.jpeg"><img src="../assets/comparison/newspaper_autopanostitch.jpeg" width="160" alt="Newspaper, AutoPanoStitch"></a>
    </td>
    <td align="center"><a href="../assets/comparison/newspaper_autostitch.jpeg"><img src="../assets/comparison/newspaper_autostitch.jpeg" width="160" alt="Newspaper, AutoStitch"></a></td>
    <td align="center"><a href="../assets/comparison/newspaper_opencv.jpeg"><img src="../assets/comparison/newspaper_opencv.jpeg" width="125" alt="Newspaper, OpenCV Stitcher"></a></td>
    <td align="center"><a href="../assets/comparison/newspaper_openpano.jpeg"><img src="../assets/comparison/newspaper_openpano.jpeg" width="160" alt="Newspaper, OpenPano"></a></td>
    <td>OpenCV Stitcher: parts are repeated and the right side is missing. OpenPano: the page is curved and the text is doubled.</td>
  </tr>
  <tr>
    <td><b>Prague</b><br>2 partial images of a map (flat map)</td>
    <td align="center">
      <a href="../assets/comparison/prague_autopanostitch.jpeg"><img src="../assets/comparison/prague_autopanostitch.jpeg" width="84" alt="Prague, AutoPanoStitch"></a>
    </td>
    <td align="center"><a href="../assets/comparison/prague_autostitch.jpeg"><img src="../assets/comparison/prague_autostitch.jpeg" width="88" alt="Prague, AutoStitch"></a></td>
    <td align="center">No result</td>
    <td align="center"><a href="../assets/comparison/prague_openpano.jpeg"><img src="../assets/comparison/prague_openpano.jpeg" width="160" alt="Prague, OpenPano"></a></td>
    <td>OpenPano: the map is bent and distorted.</td>
  </tr>
  <tr>
    <td><b>Drone imaging</b></td>
    <td><b>UAV</b><br>19 aerial images of a sports field and its surroundings (360°)</td>
    <td align="center">
      <a href="../assets/comparison/uav_autopanostitch.jpeg"><img src="../assets/comparison/uav_autopanostitch.jpeg" width="160" alt="UAV, AutoPanoStitch"></a>
    </td>
    <td align="center"><a href="../assets/comparison/uav_autostitch.jpeg"><img src="../assets/comparison/uav_autostitch.jpeg" width="160" alt="UAV, AutoStitch"></a></td>
    <td align="center"><a href="../assets/comparison/uav_opencv.jpeg"><img src="../assets/comparison/uav_opencv.jpeg" width="160" alt="UAV, OpenCV Stitcher"></a></td>
    <td align="center"><a href="../assets/comparison/uav_openpano.jpeg"><img src="../assets/comparison/uav_openpano.jpeg" width="160" alt="UAV, OpenPano"></a></td>
    <td>All four programs stitch the set. AutoStitch: the markings of the field are blurred at the bottom. OpenCV Stitcher: a large empty area is left above the sky.</td>
  </tr>
</table>

## Photographic panoramas

The same image sets stitched with AutoPanoStitch, [AutoStitch](https://mattabrown.github.io/autostitch.html), the [OpenCV Stitcher](https://docs.opencv.org/4.x/d2/d8d/classcv_1_1Stitcher.html) and [OpenPano](https://github.com/ppwwyyxx/OpenPano). These are selected examples, not a benchmark: the first three sets work in every program, the others show where the results differ. The images are reduced in size, but not cropped or retouched.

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
    <td align="center"><a href="../assets/comparison/grand_canyon_autopanostitch.jpeg"><img src="../assets/comparison/grand_canyon_autopanostitch.jpeg" width="200" alt="Grand Canyon, AutoPanoStitch"></a></td>
    <td align="center"><a href="../assets/comparison/grand_canyon_autostitch.jpeg"><img src="../assets/comparison/grand_canyon_autostitch.jpeg" width="200" alt="Grand Canyon, AutoStitch"></a></td>
    <td align="center"><a href="../assets/comparison/grand_canyon_opencv.jpeg"><img src="../assets/comparison/grand_canyon_opencv.jpeg" width="200" alt="Grand Canyon, OpenCV Stitcher"></a></td>
    <td align="center"><a href="../assets/comparison/grand_canyon_openpano.jpeg"><img src="../assets/comparison/grand_canyon_openpano.jpeg" width="200" alt="Grand Canyon, OpenPano"></a></td>
  </tr>
  <tr>
    <td colspan="4"><b>Rainier</b>, 12 images. All four programs stitch the set.</td>
  </tr>
  <tr>
    <td align="center"><a href="../assets/comparison/rainier_autopanostitch.jpeg"><img src="../assets/comparison/rainier_autopanostitch.jpeg" width="200" alt="Rainier, AutoPanoStitch"></a></td>
    <td align="center"><a href="../assets/comparison/rainier_autostitch.jpeg"><img src="../assets/comparison/rainier_autostitch.jpeg" width="200" alt="Rainier, AutoStitch"></a></td>
    <td align="center"><a href="../assets/comparison/rainier_opencv.jpeg"><img src="../assets/comparison/rainier_opencv.jpeg" width="200" alt="Rainier, OpenCV Stitcher"></a></td>
    <td align="center"><a href="../assets/comparison/rainier_openpano.jpeg"><img src="../assets/comparison/rainier_openpano.jpeg" width="200" alt="Rainier, OpenPano"></a></td>
  </tr>
  <tr>
    <td colspan="4"><b>Castle building</b>, 5 images. All four programs stitch the set. The OpenCV Stitcher leaves a darker patch in the sky.</td>
  </tr>
  <tr>
    <td align="center"><a href="../assets/comparison/castle_building_autopanostitch.jpeg"><img src="../assets/comparison/castle_building_autopanostitch.jpeg" width="200" alt="Castle building, AutoPanoStitch"></a></td>
    <td align="center"><a href="../assets/comparison/castle_building_autostitch.jpeg"><img src="../assets/comparison/castle_building_autostitch.jpeg" width="200" alt="Castle building, AutoStitch"></a></td>
    <td align="center"><a href="../assets/comparison/castle_building_opencv.jpeg"><img src="../assets/comparison/castle_building_opencv.jpeg" width="200" alt="Castle building, OpenCV Stitcher"></a></td>
    <td align="center"><a href="../assets/comparison/castle_building_openpano.jpeg"><img src="../assets/comparison/castle_building_openpano.jpeg" width="200" alt="Castle building, OpenPano"></a></td>
  </tr>
  <tr>
    <td colspan="4"><b>Half Dome</b>, 14 images. OpenCV Stitcher: Half Dome appears twice, and the right side is misplaced.</td>
  </tr>
  <tr>
    <td align="center"><a href="../assets/comparison/half_dome_autopanostitch.jpeg"><img src="../assets/comparison/half_dome_autopanostitch.jpeg" width="200" alt="Half Dome, AutoPanoStitch"></a></td>
    <td align="center"><a href="../assets/comparison/half_dome_autostitch.jpeg"><img src="../assets/comparison/half_dome_autostitch.jpeg" width="200" alt="Half Dome, AutoStitch"></a></td>
    <td align="center"><a href="../assets/comparison/half_dome_opencv.jpeg"><img src="../assets/comparison/half_dome_opencv.jpeg" width="200" alt="Half Dome, OpenCV Stitcher"></a></td>
    <td align="center"><a href="../assets/comparison/half_dome_openpano.jpeg"><img src="../assets/comparison/half_dome_openpano.jpeg" width="200" alt="Half Dome, OpenPano"></a></td>
  </tr>
  <tr>
    <td colspan="4"><b>Yosemite</b>, 4 images. OpenCV Stitcher: the right side is incomplete, with a visible seam.</td>
  </tr>
  <tr>
    <td align="center"><a href="../assets/comparison/yosemite_autopanostitch.jpeg"><img src="../assets/comparison/yosemite_autopanostitch.jpeg" width="200" alt="Yosemite, AutoPanoStitch"></a></td>
    <td align="center"><a href="../assets/comparison/yosemite_autostitch.jpeg"><img src="../assets/comparison/yosemite_autostitch.jpeg" width="200" alt="Yosemite, AutoStitch"></a></td>
    <td align="center"><a href="../assets/comparison/yosemite_opencv.jpeg"><img src="../assets/comparison/yosemite_opencv.jpeg" width="200" alt="Yosemite, OpenCV Stitcher"></a></td>
    <td align="center"><a href="../assets/comparison/yosemite_openpano.jpeg"><img src="../assets/comparison/yosemite_openpano.jpeg" width="200" alt="Yosemite, OpenPano"></a></td>
  </tr>
  <tr>
    <td colspan="4"><b>Timestep 1 (parallax)</b>, 6 images. AutoStitch and OpenPano: objects are blurred or appear several times.</td>
  </tr>
  <tr>
    <td align="center"><a href="../assets/comparison/timestep_1_autopanostitch.jpeg"><img src="../assets/comparison/timestep_1_autopanostitch.jpeg" width="200" alt="Timestep 1 (parallax), AutoPanoStitch"></a></td>
    <td align="center"><a href="../assets/comparison/timestep_1_autostitch.jpeg"><img src="../assets/comparison/timestep_1_autostitch.jpeg" width="200" alt="Timestep 1 (parallax), AutoStitch"></a></td>
    <td align="center"><a href="../assets/comparison/timestep_1_opencv.jpeg"><img src="../assets/comparison/timestep_1_opencv.jpeg" width="200" alt="Timestep 1 (parallax), OpenCV Stitcher"></a></td>
    <td align="center"><a href="../assets/comparison/timestep_1_openpano.jpeg"><img src="../assets/comparison/timestep_1_openpano.jpeg" width="200" alt="Timestep 1 (parallax), OpenPano"></a></td>
  </tr>
  <tr>
    <td colspan="4"><b>Stanford 1</b>, 3 images. AutoStitch: the panorama is tilted. OpenPano: the panorama is badly distorted.</td>
  </tr>
  <tr>
    <td align="center"><a href="../assets/comparison/stanford_1_autopanostitch.jpeg"><img src="../assets/comparison/stanford_1_autopanostitch.jpeg" width="200" alt="Stanford 1, AutoPanoStitch"></a></td>
    <td align="center"><a href="../assets/comparison/stanford_1_autostitch.jpeg"><img src="../assets/comparison/stanford_1_autostitch.jpeg" width="200" alt="Stanford 1, AutoStitch"></a></td>
    <td align="center"><a href="../assets/comparison/stanford_1_opencv.jpeg"><img src="../assets/comparison/stanford_1_opencv.jpeg" width="200" alt="Stanford 1, OpenCV Stitcher"></a></td>
    <td align="center"><a href="../assets/comparison/stanford_1_openpano.jpeg"><img src="../assets/comparison/stanford_1_openpano.jpeg" width="200" alt="Stanford 1, OpenPano"></a></td>
  </tr>
  <tr>
    <td colspan="4"><b>NSH (360°)</b>, 36 images. AutoStitch: some images are misaligned and blurred.</td>
  </tr>
  <tr>
    <td align="center"><a href="../assets/comparison/nsh_autopanostitch.jpeg"><img src="../assets/comparison/nsh_autopanostitch.jpeg" width="200" alt="NSH (360°), AutoPanoStitch"></a></td>
    <td align="center"><a href="../assets/comparison/nsh_autostitch.jpeg"><img src="../assets/comparison/nsh_autostitch.jpeg" width="200" alt="NSH (360°), AutoStitch"></a></td>
    <td align="center"><a href="../assets/comparison/nsh_opencv.jpeg"><img src="../assets/comparison/nsh_opencv.jpeg" width="200" alt="NSH (360°), OpenCV Stitcher"></a></td>
    <td align="center"><a href="../assets/comparison/nsh_openpano.jpeg"><img src="../assets/comparison/nsh_openpano.jpeg" width="200" alt="NSH (360°), OpenPano"></a></td>
  </tr>
  <tr>
    <td colspan="4"><b>University of Washington (360°)</b>, 18 images. AutoStitch and OpenPano: the panorama is badly distorted. OpenCV Stitcher: visible brightness bands.</td>
  </tr>
  <tr>
    <td align="center"><a href="../assets/comparison/uwashington_autopanostitch.jpeg"><img src="../assets/comparison/uwashington_autopanostitch.jpeg" width="200" alt="University of Washington (360°), AutoPanoStitch"></a></td>
    <td align="center"><a href="../assets/comparison/uwashington_autostitch.jpeg"><img src="../assets/comparison/uwashington_autostitch.jpeg" width="200" alt="University of Washington (360°), AutoStitch"></a></td>
    <td align="center"><a href="../assets/comparison/uwashington_opencv.jpeg"><img src="../assets/comparison/uwashington_opencv.jpeg" width="200" alt="University of Washington (360°), OpenCV Stitcher"></a></td>
    <td align="center"><a href="../assets/comparison/uwashington_openpano.jpeg"><img src="../assets/comparison/uwashington_openpano.jpeg" width="44" alt="University of Washington (360°), OpenPano"></a></td>
  </tr>
  <tr>
    <td colspan="4"><b>CMU2 (360°)</b>, 13 images. AutoStitch: the result is almost entirely white. OpenCV Stitcher: the panorama is broken into tilted parts. OpenPano: no result.</td>
  </tr>
  <tr>
    <td align="center"><a href="../assets/comparison/cmu2_autopanostitch.jpeg"><img src="../assets/comparison/cmu2_autopanostitch.jpeg" width="200" alt="CMU2 (360°), AutoPanoStitch"></a></td>
    <td align="center"><a href="../assets/comparison/cmu2_autostitch.jpeg"><img src="../assets/comparison/cmu2_autostitch.jpeg" width="200" alt="CMU2 (360°), AutoStitch"></a></td>
    <td align="center"><a href="../assets/comparison/cmu2_opencv.jpeg"><img src="../assets/comparison/cmu2_opencv.jpeg" width="200" alt="CMU2 (360°), OpenCV Stitcher"></a></td>
    <td align="center">No result</td>
  </tr>
  <tr>
    <td colspan="4"><b>CMU0 (360°)</b>, 38 images. AutoStitch: the result is almost entirely white. OpenPano: the images are badly distorted and mixed together.</td>
  </tr>
  <tr>
    <td align="center"><a href="../assets/comparison/cmu0_autopanostitch.jpeg"><img src="../assets/comparison/cmu0_autopanostitch.jpeg" width="200" alt="CMU0 (360°), AutoPanoStitch"></a></td>
    <td align="center"><a href="../assets/comparison/cmu0_autostitch.jpeg"><img src="../assets/comparison/cmu0_autostitch.jpeg" width="200" alt="CMU0 (360°), AutoStitch"></a></td>
    <td align="center"><a href="../assets/comparison/cmu0_opencv.jpeg"><img src="../assets/comparison/cmu0_opencv.jpeg" width="200" alt="CMU0 (360°), OpenCV Stitcher"></a></td>
    <td align="center"><a href="../assets/comparison/cmu0_openpano.jpeg"><img src="../assets/comparison/cmu0_openpano.jpeg" width="200" alt="CMU0 (360°), OpenPano"></a></td>
  </tr>
  <tr>
    <td colspan="4"><b>Tall buildings</b>, 5 images. AutoStitch: the panorama lies on its side. OpenPano: the panorama is badly distorted.</td>
  </tr>
  <tr>
    <td align="center"><a href="../assets/comparison/tall_buildings_autopanostitch.jpeg"><img src="../assets/comparison/tall_buildings_autopanostitch.jpeg" width="190" alt="Tall buildings, AutoPanoStitch"></a></td>
    <td align="center"><a href="../assets/comparison/tall_buildings_autostitch.jpeg"><img src="../assets/comparison/tall_buildings_autostitch.jpeg" width="132" alt="Tall buildings, AutoStitch"></a></td>
    <td align="center"><a href="../assets/comparison/tall_buildings_opencv.jpeg"><img src="../assets/comparison/tall_buildings_opencv.jpeg" width="200" alt="Tall buildings, OpenCV Stitcher"></a></td>
    <td align="center"><a href="../assets/comparison/tall_buildings_openpano.jpeg"><img src="../assets/comparison/tall_buildings_openpano.jpeg" width="170" alt="Tall buildings, OpenPano"></a></td>
  </tr>
  <tr>
    <td colspan="4"><b>UCSB4 (about 350°)</b>, 14 images. OpenPano: the panorama is broken into distorted parts. OpenCV Stitcher: the uncovered gap cuts off a piece at the right end.</td>
  </tr>
  <tr>
    <td align="center"><a href="../assets/comparison/ucsb4_autopanostitch.jpeg"><img src="../assets/comparison/ucsb4_autopanostitch.jpeg" width="200" alt="UCSB4 (about 350°), AutoPanoStitch"></a></td>
    <td align="center"><a href="../assets/comparison/ucsb4_autostitch.jpeg"><img src="../assets/comparison/ucsb4_autostitch.jpeg" width="200" alt="UCSB4 (about 350°), AutoStitch"></a></td>
    <td align="center"><a href="../assets/comparison/ucsb4_opencv.jpeg"><img src="../assets/comparison/ucsb4_opencv.jpeg" width="200" alt="UCSB4 (about 350°), OpenCV Stitcher"></a></td>
    <td align="center"><a href="../assets/comparison/ucsb4_openpano.jpeg"><img src="../assets/comparison/ucsb4_openpano.jpeg" width="94" alt="UCSB4 (about 350°), OpenPano"></a></td>
  </tr>
  <tr>
    <td colspan="4"><b>Tiburon beach pier (360°)</b>, 23 images. OpenCV Stitcher: a ragged black gap and blurred seams.</td>
  </tr>
  <tr>
    <td align="center"><a href="../assets/comparison/tiburon_beach_pier_1_autopanostitch.jpeg"><img src="../assets/comparison/tiburon_beach_pier_1_autopanostitch.jpeg" width="200" alt="Tiburon beach pier (360°), AutoPanoStitch"></a></td>
    <td align="center"><a href="../assets/comparison/tiburon_beach_pier_1_autostitch.jpeg"><img src="../assets/comparison/tiburon_beach_pier_1_autostitch.jpeg" width="200" alt="Tiburon beach pier (360°), AutoStitch"></a></td>
    <td align="center"><a href="../assets/comparison/tiburon_beach_pier_1_opencv.jpeg"><img src="../assets/comparison/tiburon_beach_pier_1_opencv.jpeg" width="200" alt="Tiburon beach pier (360°), OpenCV Stitcher"></a></td>
    <td align="center"><a href="../assets/comparison/tiburon_beach_pier_1_openpano.jpeg"><img src="../assets/comparison/tiburon_beach_pier_1_openpano.jpeg" width="200" alt="Tiburon beach pier (360°), OpenPano"></a></td>
  </tr>
  <tr>
    <td colspan="4"><b>Mountain 3</b>, 4 images. OpenCV Stitcher: the panorama is strongly stretched sideways.</td>
  </tr>
  <tr>
    <td align="center"><a href="../assets/comparison/mountain_3_autopanostitch.jpeg"><img src="../assets/comparison/mountain_3_autopanostitch.jpeg" width="200" alt="Mountain 3, AutoPanoStitch"></a></td>
    <td align="center"><a href="../assets/comparison/mountain_3_autostitch.jpeg"><img src="../assets/comparison/mountain_3_autostitch.jpeg" width="200" alt="Mountain 3, AutoStitch"></a></td>
    <td align="center"><a href="../assets/comparison/mountain_3_opencv.jpeg"><img src="../assets/comparison/mountain_3_opencv.jpeg" width="200" alt="Mountain 3, OpenCV Stitcher"></a></td>
    <td align="center"><a href="../assets/comparison/mountain_3_openpano.jpeg"><img src="../assets/comparison/mountain_3_openpano.jpeg" width="200" alt="Mountain 3, OpenPano"></a></td>
  </tr>
  <tr>
    <td colspan="4"><b>Hanging Temple</b>, 2 images. AutoStitch: the panorama is steeply tilted. OpenCV Stitcher: the panorama is distorted beyond recognition. OpenPano: no result.</td>
  </tr>
  <tr>
    <td align="center"><a href="../assets/comparison/hanging_autopanostitch.jpeg"><img src="../assets/comparison/hanging_autopanostitch.jpeg" width="200" alt="Hanging Temple, AutoPanoStitch"></a></td>
    <td align="center"><a href="../assets/comparison/hanging_autostitch.jpeg"><img src="../assets/comparison/hanging_autostitch.jpeg" width="143" alt="Hanging Temple, AutoStitch"></a></td>
    <td align="center"><a href="../assets/comparison/hanging_opencv.jpeg"><img src="../assets/comparison/hanging_opencv.jpeg" width="200" alt="Hanging Temple, OpenCV Stitcher"></a></td>
    <td align="center">No result</td>
  </tr>
  <tr>
    <td colspan="4"><b>Faculty of Arts and Design I (360°)</b>, 56 images. OpenCV Stitcher: the left side is misplaced, with ground above the sky. OpenPano: no result.</td>
  </tr>
  <tr>
    <td align="center"><a href="../assets/comparison/faculty_of_arts_and_design_1_autopanostitch.jpeg"><img src="../assets/comparison/faculty_of_arts_and_design_1_autopanostitch.jpeg" width="200" alt="Faculty of Arts and Design I (360°), AutoPanoStitch"></a></td>
    <td align="center"><a href="../assets/comparison/faculty_of_arts_and_design_1_autostitch.jpeg"><img src="../assets/comparison/faculty_of_arts_and_design_1_autostitch.jpeg" width="200" alt="Faculty of Arts and Design I (360°), AutoStitch"></a></td>
    <td align="center"><a href="../assets/comparison/faculty_of_arts_and_design_1_opencv.jpeg"><img src="../assets/comparison/faculty_of_arts_and_design_1_opencv.jpeg" width="200" alt="Faculty of Arts and Design I (360°), OpenCV Stitcher"></a></td>
    <td align="center">No result</td>
  </tr>
  <tr>
    <td colspan="4"><b>Baker Beach (360°)</b>, 20 images. OpenCV Stitcher: parts of the horizon are misplaced, with visible seams. OpenPano: no result.</td>
  </tr>
  <tr>
    <td align="center"><a href="../assets/comparison/baker_beach_autopanostitch.jpeg"><img src="../assets/comparison/baker_beach_autopanostitch.jpeg" width="200" alt="Baker Beach (360°), AutoPanoStitch"></a></td>
    <td align="center"><a href="../assets/comparison/baker_beach_autostitch.jpeg"><img src="../assets/comparison/baker_beach_autostitch.jpeg" width="200" alt="Baker Beach (360°), AutoStitch"></a></td>
    <td align="center"><a href="../assets/comparison/baker_beach_opencv.jpeg"><img src="../assets/comparison/baker_beach_opencv.jpeg" width="200" alt="Baker Beach (360°), OpenCV Stitcher"></a></td>
    <td align="center">No result</td>
  </tr>
  <tr>
    <td colspan="4"><b>Bridge</b>, 2 images. OpenCV Stitcher: no result. OpenPano: the panorama is badly distorted.</td>
  </tr>
  <tr>
    <td align="center"><a href="../assets/comparison/bridge_autopanostitch.jpeg"><img src="../assets/comparison/bridge_autopanostitch.jpeg" width="200" alt="Bridge, AutoPanoStitch"></a></td>
    <td align="center"><a href="../assets/comparison/bridge_autostitch.jpeg"><img src="../assets/comparison/bridge_autostitch.jpeg" width="200" alt="Bridge, AutoStitch"></a></td>
    <td align="center">No result</td>
    <td align="center"><a href="../assets/comparison/bridge_openpano.jpeg"><img src="../assets/comparison/bridge_openpano.jpeg" width="200" alt="Bridge, OpenPano"></a></td>
  </tr>
</table>

## Conclusion for both comparisons

For flat scans, which are common in science and engineering, AutoPanoStitch is the best choice here: it gives a usable result for all five. AutoStitch is second, with missing or distorted parts in three of them. OpenCV Stitcher and OpenPano each give no result for three and a distorted or incomplete one for the other two.

All four programs handle ordinary sets with good overlap, such as Grand Canyon and Rainier. They differ on 360° panoramas, flat scans, parallax and sets of only a few images.

* **AutoPanoStitch** gives a usable result for every set in both tables. It is not perfect: Archeological artifacts 1 is split into two panoramas, large sets are slow to align, and the panorama of Yellowstone 2 (not shown) slopes down to the right. See [Known issues](known-issues.md).
* **AutoStitch** comes closest and also handles most of the flat scans. Problems: tilted panoramas (Stanford 1, Hanging Temple, Tall buildings), incomplete or distorted flat scans (ZirconBSE, Archeological artifacts 1), blur from parallax (Timestep 1) and failures on some 360° sets (CMU0, CMU2, University of Washington).
* **OpenCV Stitcher** keeps close objects sharp (Timestep 1) and the horizon level (Stanford 1). Problems: misplaced or repeated parts (Half Dome, Newspaper, Baker Beach), distortion (Mountain 3, Hanging Temple), changes in brightness (University of Washington) and no result for Bridge and three of the flat scans.
* **OpenPano** works well on ordinary sets and some 360° sets (NSH, Tiburon beach pier, UAV). Problems: strong distortion (Stanford 1, Tall buildings, Bridge), repeated objects (Timestep 1) and no result for CMU2, Baker Beach and three of the flat scans.

In these examples, AutoPanoStitch is the most reliable of the four. They do not measure how often each program fails, and other settings or versions may give different results. In tests on the whole [datasets compilation](https://1drv.ms/f/s!AlFYM4jwmzqrtaBpxVMpJegvN9QVZw?e=UIaYug), its robustness was comparable to AutoStitch and Microsoft Image Composite Editor, while PTGui, OpenPano and OpenCV often failed without manual help.
