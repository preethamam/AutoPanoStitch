"""Drawing of a panorama."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from autopanostitch.blending.blender import Blender
from autopanostitch.blending.gain_compensator import GainCompensator
from autopanostitch.gpu.device_pool import DevicePool
from autopanostitch.images.image_resizer import ImageResizer
from autopanostitch.utils.kernels import Runtime
from autopanostitch.utils.message_log import MessageLog, Stopwatch

from .camera import Camera, Size
from .camera_rig import CameraRig
from .canvas import Canvas, Coverage
from .projection import Projection, RenderOptions


@dataclass
class RenderedPanorama:
    """A panorama and everything that is needed to draw on it."""

    #: RGB image.
    picture: np.ndarray
    #: Name of the projection.
    projection: str
    canvas: Canvas
    #: Position of the picture on the canvas.
    top: int
    left: int
    #: One row per image and one column per color.
    gains: np.ndarray


class PanoramaRenderer:
    """Draws the images of one panorama."""

    def __init__(self, options: RenderOptions, devices: DevicePool) -> None:
        """Initialize the renderer.

        Args:
            options: Settings of the rendering.
            devices: GPUs that can be used.
        """
        self._options = options
        self._devices = devices

    def render(
        self,
        images: Sequence[np.ndarray],
        cameras: Sequence[Camera],
        reference: int,
        projection: str,
        log: MessageLog,
    ) -> RenderedPanorama:
        """Draw a panorama.

        Args:
            images: Colors of each image (height x width x 3, uint8).
            cameras: Camera of each image.
            reference: Index of the reference image.
            projection: Value of the setting ``panorama.projection``.
            log: Receives the messages.

        Returns:
            Panorama without its empty border.
        """
        options = self._options
        time = Stopwatch()
        rig = CameraRig(cameras, self._sizes(images))
        surface = self._choose_projection(rig, projection, log)
        canvas = surface.create_canvas(rig, reference, options, log)
        coverage = Coverage(canvas)
        scale = self._output_scale(canvas, coverage)
        if scale < 1:
            # Reducing the images first avoids aliasing and saves time and memory
            def reduce(image: np.ndarray) -> np.ndarray:
                size = (max(2, math.floor(side * scale + 0.5)) for side in image.shape[:2])
                return ImageResizer.resize_to(image, *size)

            images = Runtime.map(reduce, images)
            sizes = self._sizes(images)
            rig = CameraRig(Camera.scaled(cameras, reference, rig.sizes, sizes), sizes)
            options = replace(options, resolution=options.resolution * scale)
            canvas = surface.create_canvas(rig, reference, options, MessageLog())
            coverage = Coverage(canvas)
        log.add(
            f"Panorama canvas of {canvas.size[1]} x {canvas.size[0]} pixels: "
            f"{time.seconds:.3f} seconds"
        )

        gains = np.ones((len(images), 3), np.float32)
        if options.gains.enabled:
            time = Stopwatch()
            gains = GainCompensator(options.gains).compute(images, canvas, coverage)
            log.add(f"Gain compensation: {time.seconds:.3f} seconds")
        time = Stopwatch()
        blended = Blender(options, self._devices).blend(images, canvas, coverage, gains, log)

        # Remove the empty border: the outermost image pixels touch the edges
        box = canvas.box if blended.covered.is_empty else blended.covered
        picture = blended.pixels
        if box != canvas.box:
            part = picture[box.top : box.bottom + 1, box.left : box.right + 1]
            picture = np.ascontiguousarray(part)
        log.add(f"Rendering with {options.blending.method} blending: {time.seconds:.3f} seconds")
        return RenderedPanorama(picture, surface.name, canvas, box.top, box.left, gains)

    @staticmethod
    def _sizes(images: Sequence[np.ndarray]) -> list[Size]:
        """Collect the sizes of the images.

        Args:
            images: Colors of each image.

        Returns:
            Height and width of each image in pixels.
        """
        return [(image.shape[0], image.shape[1]) for image in images]

    def _choose_projection(self, rig: CameraRig, name: str, log: MessageLog) -> Projection:
        """Create the projection, or another one if it cannot show the images.

        Args:
            rig: Cameras of the panorama.
            name: Value of the setting ``panorama.projection``.
            log: Receives the messages.

        Returns:
            Projection.
        """
        if rig.is_planar:
            return Projection.create_flat()
        projection = Projection.choose(rig, log) if name == "auto" else Projection.create(name)
        if projection.name != "planar" or not rig.exceeds_plane():
            return projection
        changes = self._options.panorama.planar_wide_action == "cylindrical"
        log.warn(
            f"Panorama spans {math.degrees(rig.span()):.0f} deg horizontally; a planar projection "
            "must stay below 180 deg. "
            + (
                "Rendering cylindrical instead."
                if changes
                else "Parts of the scene will be missing."
            )
        )
        return Projection.create("cylindrical") if changes else projection

    def _output_scale(self, canvas: Canvas, coverage: Coverage) -> float:
        """Compute the factor that brings the panorama below all size limits.

        Args:
            canvas: Canvas at the full size.
            coverage: Parts of the canvas that the images cover.

        Returns:
            Factor, at most 1.
        """
        settings = self._options.panorama
        scale = min(1.0, settings.scale / 100)
        if canvas.projection.is_stretched:
            limit = self._options.max_megapixels * 1e6
            scale = min(scale, math.sqrt(limit / math.prod(canvas.size)))
        limits = settings.max_height, settings.max_width
        if all(map(math.isinf, limits)):
            return scale
        # The limits apply to the panorama without its empty border
        boxes = [box for box in coverage.boxes(canvas.box) if not box.is_empty]
        if not boxes:
            return scale
        height = max(box.bottom for box in boxes) - min(box.top for box in boxes) + 1
        width = max(box.right for box in boxes) - min(box.left for box in boxes) + 1
        for length, whole, limit in zip((height, width), canvas.size, limits, strict=True):
            # Pixels that do not shrink with the panorama: 2 for rounding, and the border where
            # the images reach the edge of the canvas
            padding = 2 * canvas.edge_pad + 2 if length >= whole - 1 else 2
            if length * scale + padding - 2 > limit:
                scale = min(scale, max(limit - padding, 1) / length)
        return scale
