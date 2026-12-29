"""Stitching of whole image sets."""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from autopanostitch.adjustment.bundle_adjuster import BundleAdjuster
from autopanostitch.gpu.device_pool import DevicePool
from autopanostitch.images.image import Image
from autopanostitch.images.image_set import ImageSet
from autopanostitch.images.image_source import ImageSource
from autopanostitch.matching.feature_matcher import FeatureMatcher
from autopanostitch.output.match_viewer import MatchViewer
from autopanostitch.output.panorama_writer import PanoramaWriter, Pictures
from autopanostitch.output.picture_viewer import PictureViewer
from autopanostitch.rendering.camera import Camera, Panorama
from autopanostitch.rendering.panorama_renderer import PanoramaRenderer
from autopanostitch.rendering.projection import Projection, RenderOptions
from autopanostitch.settings.settings import Settings
from autopanostitch.straightening.straightener import Straightener
from autopanostitch.utils.allocator import OpenCvAllocator
from autopanostitch.utils.kernel_loader import KernelLoader
from autopanostitch.utils.kernels import Runtime
from autopanostitch.utils.message_log import MessageLog, Stopwatch
from autopanostitch.verification.image_matcher import ImageMatcher


@dataclass
class StitchedPanorama:
    """One panorama of an image set."""

    panorama: Panorama
    #: One entry per projection, if the pictures are kept.
    pictures: list[Pictures] = field(default_factory=list)


@dataclass
class _Drawn:
    """A picture that exists already."""

    name: str
    files: list[Path]


class Stitcher:
    """Stitches the images of a folder to panoramas."""

    def __init__(
        self,
        settings: Settings,
        sink: Callable[[str], None] | None = None,
        devices: DevicePool | None = None,
    ) -> None:
        """Prepare all steps with a copy of the settings.

        Args:
            settings: Settings of the program.
            sink: Receives the messages; None: they are dropped.
            devices: GPUs that can be used; None: those that the settings allow.

        Raises:
            SettingsError: The panoramas should be saved, but no folder is set.
        """
        OpenCvAllocator.install()
        self.settings = settings = copy.deepcopy(settings)
        self.sink = sink if sink is not None else lambda _: None
        self.devices = DevicePool(settings.parallel.max_gpus) if devices is None else devices
        self._feature_matcher = FeatureMatcher.create(settings, self.devices)
        self._image_matcher = ImageMatcher(settings.verification)
        self._adjuster = BundleAdjuster.create(settings)
        self._straightener = Straightener(settings.straightening)
        self._writer = PanoramaWriter(settings)

    def stitch(
        self, folder: str | Path, number: int = 1, *, keeps_pictures: bool = True
    ) -> list[StitchedPanorama]:
        """Stitch the images of a folder.

        Args:
            folder: Folder of the images.
            number: Number of the image set, which becomes a part of the file names.
            keeps_pictures: Whether the result contains the pictures.

        Returns:
            Panoramas that were found.
        """
        with Runtime.limited(self.settings.parallel.num_workers):
            return self.run(
                Path(folder), number, MessageLog(self.sink), keeps_pictures=keeps_pictures
            )

    def try_run(
        self,
        folder: Path,
        number: int,
        log: MessageLog,
    ) -> bool:
        """Stitch and save an image set; an error becomes a message.

        Args:
            folder: Folder of the images.
            number: Number of the image set.
            log: Receives the messages.

        Returns:
            False if an error occurred.
        """
        try:
            self.run(folder, number, log)
        except Exception as error:  # the other sets must go on
            log.warn(f"image set {number} ({folder.name}) failed: {error}\n")
            return False
        return True

    def run(
        self,
        folder: Path,
        number: int,
        log: MessageLog,
        *,
        keeps_pictures: bool = False,
    ) -> list[StitchedPanorama]:
        """Do all steps with the current number of threads.

        Args:
            folder: Folder of the images.
            number: Number of the image set, which becomes a part of the file names.
            log: Receives the messages.
            keeps_pictures: Whether the result contains the pictures.

        Returns:
            Panoramas that were found.
        """
        settings = self.settings
        total = Stopwatch()
        log.add(f"Image set {number}: {folder.name}")
        log.add(
            f"Camera motion: {settings.panorama.camera_motion} | "
            f"Projection: {', '.join(settings.panorama.projection)}"
        )

        time = Stopwatch()
        # Loading the compiled functions and starting the GPUs takes a second in the background,
        # but it slows the detection of features down if that needs all processors
        has_idle_threads = ImageSource.count(folder) < Runtime.threads()
        if has_idle_threads:
            self._start_background()
        images = ImageSet.load(folder, settings)
        self._start_background()
        features = sum(len(image.features) for image in images)
        log.add(f"Loaded {len(images)} images with {features} features: {time.seconds:.3f} seconds")

        time = Stopwatch()
        pairs = self._feature_matcher.match(images)
        log.add(f"Matched the features: {time.seconds:.3f} seconds")

        time = Stopwatch()
        matched = self._image_matcher.match(images, pairs, log)
        log.add(f"Matched the images, {len(matched.links)} links: {time.seconds:.3f} seconds")
        if settings.verification.show_matches:
            MatchViewer.show_matches(folder.name, images, matched.candidates, matched.links, log)
        if settings.verification.show_graph:
            MatchViewer.show_graph(folder.name, matched.links, len(images), log)

        time = Stopwatch()
        panoramas = self._adjuster.adjust_all(images, matched.links, matched.components, log)
        log.add(
            f"Recognized {len(panoramas)} panorama(s) and adjusted them: {time.seconds:.3f} seconds"
        )
        time = Stopwatch()
        self._straightener.straighten(panoramas, log)
        log.add(f"Straightening: {time.seconds:.3f} seconds")

        time = Stopwatch()
        results = [
            self._draw(folder.name, images, panorama, number, log, keeps_pictures=keeps_pictures)
            for panorama in panoramas
        ]
        log.add(f"Rendering and saving: {time.seconds:.3f} seconds")
        line = 88 * "-"
        log.add(f"{line}\nTotal runtime (stitching): {total.seconds:.3f} seconds\n{line}\n")
        return results

    def _start_background(self) -> None:
        """Load the compiled functions and start the GPUs in the background."""
        KernelLoader.start()
        self.devices.start()

    def _projections(self, *, is_planar: bool) -> Sequence[str]:
        """List the projections that the settings ask for.

        Args:
            is_planar: Whether the scene is flat.

        Returns:
            Names as in the setting ``panorama.projection``.
        """
        wanted = self.settings.panorama.projection
        if "all" not in wanted:
            return wanted
        return ["planar"] if is_planar else Projection.names()

    def _draw(
        self,
        name: str,
        images: Sequence[Image],
        panorama: Panorama,
        number: int,
        log: MessageLog,
        *,
        keeps_pictures: bool,
    ) -> StitchedPanorama:
        """Render, save and show a panorama in all projections.

        Args:
            name: Name of the image set.
            images: All images of the set.
            panorama: Panorama with its cameras.
            number: Number of the image set.
            log: Receives the messages.
            keeps_pictures: Whether the result contains the pictures.

        Returns:
            Panorama, with its pictures if they are kept.
        """
        settings = self.settings
        # Aligned on the reduced images; rendered from the original ones if wanted
        used = [images[i] for i in panorama.images]
        pixels = [image.pixels if image.original is None else image.original for image in used]
        reduced = [image.size for image in used]
        sizes = [(image.shape[0], image.shape[1]) for image in pixels]
        cameras = Camera.scaled(panorama.cameras, panorama.reference, reduced, sizes)
        options = RenderOptions.of(settings, cameras[panorama.reference].focal)
        renderer = PanoramaRenderer(options, self.devices)

        motion = panorama.motion(settings.panorama.camera_motion)
        ending = f"_{motion}_{number}_{panorama.number + 1}_{name}"
        wanted = self._projections(is_planar=panorama.is_planar)
        result = StitchedPanorama(panorama)
        drawn: dict[str, _Drawn] = {}  # by the first name of the projection
        for k, projection in enumerate(wanted, 1):
            log.add(
                f"\nPanorama {panorama.number + 1} with {len(used)} images | Camera motion: "
                f"{motion} | Projection {k} of {len(wanted)}: {projection}"
            )
            first = self._first_name(projection, is_planar=panorama.is_planar)
            if first in drawn:
                # Second names, such as "equirectangular" for "spherical", give the same picture
                same = drawn[first]
                log.add(f"Same picture as {same.name}")
                is_alias = first == self._first_name(same.name, is_planar=panorama.is_planar)
                if projection != same.name and is_alias:
                    PanoramaWriter.copy(same.files, same.name, projection)
                continue
            rendered = renderer.render(pixels, cameras, panorama.reference, projection, log)
            height, width = rendered.picture.shape[:2]
            log.add(f"Panorama: {width} x {height} pixels")
            # A wide planar panorama becomes cylindrical; "auto" gets the name of its projection
            actual = rendered.projection
            if projection != "auto" and actual == first:
                rendered.projection = projection
            if not (settings.output.save or settings.output.show or keeps_pictures):
                continue
            pictures = self._writer.finish(rendered, log)
            entry = _Drawn(pictures.projection, [])
            if settings.output.save:
                entry.files = self._writer.save(pictures, ending, log)
            if settings.output.show:
                title = f"{pictures.projection} panorama {panorama.number + 1} of {name}"
                self._show(pictures, title, log)
            drawn.setdefault(first, entry)
            drawn.setdefault(actual, entry)
            if keeps_pictures:
                result.pictures.append(pictures)
        log.add("")
        return result

    @staticmethod
    def _first_name(projection: str, *, is_planar: bool) -> str:
        """Find the main name of a projection that can have several names.

        Args:
            projection: Name as in the setting ``panorama.projection``.
            is_planar: Whether the scene is flat.

        Returns:
            Name that is the same for equal projections.
        """
        if is_planar:
            return "planar"
        return projection if projection == "auto" else Projection.create(projection).name

    @staticmethod
    def _show(pictures: Pictures, title: str, log: MessageLog) -> None:
        """Show a panorama and its copies in the web browser.

        Args:
            pictures: Panorama and its copies.
            title: Title of the page.
            log: Receives the messages.
        """
        shown: list[tuple[str, np.ndarray]] = [("Panorama", pictures.panorama)]
        if pictures.cropped is not None:
            shown.append(("Cropped", pictures.cropped))
        if pictures.annotated is not None:
            shown.append(("Annotated", pictures.annotated))
        PictureViewer.show(title, shown, log)
