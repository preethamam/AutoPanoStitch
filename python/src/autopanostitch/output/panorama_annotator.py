"""Outlines and numbers of the images on a panorama."""

from __future__ import annotations

import math

import numpy as np

from autopanostitch.rendering.canvas import Box, Canvas, Coverage
from autopanostitch.rendering.panorama_renderer import RenderedPanorama
from autopanostitch.rendering.pixel_kernels import PixelKernels
from autopanostitch.utils.kernels import Jit, Kernels, Runtime

from .painter import Ink, Painter


class OutlineKernels(Kernels):
    """Pixels near the border of a warped image."""

    @Jit.serial
    def find_border(rays, frame, top, left, height, width, reach, border):
        """Mark the pixels of a box that belong to the outline of an image.

        The pixels around the box tell where the image really ends.

        Args:
            rays: Rays of the box and of the pixels around it (Rays).
            frame: Position of the image in the projection (Frame).
            top: First row around the box in the rays (int).
            left: First column around the box in the rays (int).
            height: Number of rows of the box (int).
            width: Number of columns of the box (int).
            reach: Width of the line, and of the ring of pixels around the box (int).
            border: Receives the marks (bool array, height x width).
        """
        far = reach + 1
        around = width + 2 * reach
        line, inside = np.empty(around, np.int32), np.empty(around, np.bool_)
        distance = np.empty((height + 2 * reach, width), np.uint16)
        has_end = np.empty(height + 2 * reach, np.bool_)  # rows with a pixel outside
        # Distance to the next pixel outside of the image in the same row, up to reach + 1
        for y in range(height + 2 * reach):
            PixelKernels.mark_inside(rays, frame, top + y, left, inside)
            has_end[y] = not inside.all()
            if not has_end[y]:
                distance[y] = far
                continue
            since = far
            for x in range(around):
                since = min(since + 1, far) if inside[x] else 0
                line[x] = since
            since = far
            for x in range(around - 1, -1, -1):
                since = 0 if line[x] == 0 else min(since + 1, far)
                line[x] = min(line[x], since)
            for x in range(width):
                distance[y, x] = line[x + reach]
        border[:] = False
        # A circle around the pixel, row by row
        for y in range(height):
            to = border[y]
            for dy in range(2 * reach + 1):
                if not has_end[y + dy]:
                    continue
                limit = np.uint16(np.sqrt(np.float64(reach * reach - (dy - reach) ** 2)))
                near = distance[y + dy]
                for x in range(width):
                    to[x] |= near[x] <= limit
            own = distance[y + reach]
            for x in range(width):
                to[x] &= own[x] > 0

    @Jit.serial
    def color_pixels(part, mask, ink):
        """Color the marked pixels.

        Args:
            part: Pixels, changed in place (uint8 array, height x width x 3).
            mask: Marked pixels (bool array, height x width).
            ink: Red, green and blue from 0 to 255.
        """
        for y in range(mask.shape[0]):
            for x in range(mask.shape[1]):
                if mask[y, x]:
                    for c in range(3):
                        part[y, x, c] = ink[c]


class PanoramaAnnotator:
    """Draws the outlines and numbers of the images.

    The outlines follow the border of the warped images pixel by pixel.
    """

    TILE = 512

    def __init__(self, *, shows_outlines: bool, shows_numbers: bool) -> None:
        """Initialize the annotator.

        Args:
            shows_outlines: Whether to draw the outlines.
            shows_numbers: Whether to draw the numbers.
        """
        self._shows_outlines = shows_outlines
        self._shows_numbers = shows_numbers

    def annotate(self, panorama: RenderedPanorama) -> np.ndarray:
        """Draw the outlines and numbers on a copy of the picture.

        Args:
            panorama: Panorama, which is not changed.

        Returns:
            Annotated copy.
        """
        canvas = panorama.canvas
        picture = panorama.picture.copy()
        height, width = picture.shape[:2]
        coverage = Coverage(canvas)

        # The sizes follow the images: the median, so that one odd image does not set the
        # scale. The lines also grow with the panorama, to stay visible when a large one is
        # shown as a whole. Flat projections stretch the canvas far beyond the image size, so
        # their numbers grow as well
        scale = max(1.0, float(np.median([max(size) for size in canvas.image_sizes])) / 800)
        line_scale = max(scale, math.sqrt(height * width) / 1100)
        if canvas.projection.is_stretched:
            scale = line_scale
        font_size = min(200, math.floor(24 * scale + 0.5))
        if self._shows_outlines:
            self._draw_outlines(panorama, coverage, math.floor(2 * line_scale + 0.5), picture)
        if self._shows_numbers:
            self._draw_numbers(panorama, coverage, font_size, picture)
        return picture

    @staticmethod
    def bright_colors(count: int) -> list[Ink]:
        """Choose different bright colors, the same in every run.

        Args:
            count: Number of colors.

        Returns:
            Colors.
        """
        # The random numbers of MATLAB for the seed 0, so that all versions use the same colors
        values = np.random.RandomState(5489).random_sample(3 * count).reshape(3, count)
        shares = 255 * values / np.maximum(values.max(axis=0, initial=0), 1e-9)
        red, green, blue = np.floor(shares + 0.5).astype(int).tolist()
        return list(zip(red, green, blue, strict=True))

    def _draw_outlines(
        self, panorama: RenderedPanorama, coverage: Coverage, reach: int, picture: np.ndarray
    ) -> None:
        """Color the pixels of an image that are near a pixel outside of it.

        The line starts at the outermost pixels and grows inwards only. Where the canvas cuts an
        image, it has no border.

        Args:
            panorama: Panorama with its canvas.
            coverage: Parts of the canvas that the images cover.
            reach: Width of the line in pixels.
            picture: Pixels of the panorama, changed in place.
        """
        canvas = panorama.canvas
        colors = self.bright_colors(len(canvas.to_image))
        height, width = picture.shape[:2]

        def draw(corner: tuple[int, int]) -> None:
            area = Box(
                panorama.top + corner[0],
                panorama.top + min(corner[0] + self.TILE, height) - 1,
                panorama.left + corner[1],
                panorama.left + min(corner[1] + self.TILE, width) - 1,
            )
            x = np.arange(area.left - reach, area.right + reach + 1)
            y = np.arange(area.top - reach, area.bottom + reach + 1)
            rays = canvas.rays(0, x, y)
            for image, box in enumerate(coverage.boxes(area)):  # later images are on top
                if box.is_empty:
                    continue
                if not canvas.shares_rays:
                    rays = canvas.rays(image, x, y)
                border = np.empty((box.height, box.width), np.bool_)
                OutlineKernels.find_border(
                    rays,
                    canvas.frame(image, feathers=False),
                    box.top - area.top,
                    box.left - area.left,
                    *border.shape,
                    reach,
                    border,
                )
                first_y, first_x = box.top - panorama.top, box.left - panorama.left
                part = picture[first_y : first_y + box.height, first_x : first_x + box.width]
                OutlineKernels.color_pixels(part, border, colors[image])

        rows, columns = range(0, height, self.TILE), range(0, width, self.TILE)
        Runtime.map(draw, [(row, column) for row in rows for column in columns])

    def _draw_numbers(
        self, panorama: RenderedPanorama, coverage: Coverage, font_size: int, picture: np.ndarray
    ) -> None:
        """Draw numbers at the projected image centers, kept on the picture.

        Args:
            panorama: Panorama with its canvas.
            coverage: Parts of the canvas that the images cover.
            font_size: Font size in pixels.
            picture: Pixels of the panorama, changed in place.
        """
        canvas = panorama.canvas
        height, width = picture.shape[:2]
        painter = Painter(picture)
        shown = Box(
            panorama.top,
            panorama.top + height - 1,
            panorama.left,
            panorama.left + width - 1,
        )
        limit = np.array([width, height]) - 2 * font_size
        boxes = coverage.boxes(shown)
        for image, (size, box) in enumerate(zip(canvas.image_sizes, boxes, strict=True)):
            center = np.array([(size[1] - 1) / 2, (size[0] - 1) / 2, 1])
            at = canvas.position(np.linalg.solve(canvas.to_image[image], center))
            at = self._first_turn(at - (panorama.left, panorama.top), canvas)
            if box.is_empty or not np.isfinite(at).all():
                continue
            x, y = np.maximum(np.minimum(at, limit), 0).tolist()
            painter.draw_number(str(image + 1), (x, y), font_size, Painter.WHITE, Painter.RED)

    @staticmethod
    def _first_turn(point: np.ndarray, canvas: Canvas) -> np.ndarray:
        """Move a position by full turns into the first one.

        Args:
            point: Position x, y in pixels, changed in place.
            canvas: Canvas of the panorama.

        Returns:
            The same position in the first turn.
        """
        if math.isfinite(canvas.period):
            point[1 if canvas.projection.is_transposed else 0] %= canvas.period
        return point
