"""Blending on the CPU."""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
from numba import prange

from autopanostitch.rendering.canvas import Box
from autopanostitch.rendering.pixel_kernels import PixelKernels
from autopanostitch.utils.kernels import Jit, Kernels

from .tile_blender import Backend, BlendMode, DoubleKernel, HalfKernel, TileJob


class Placed(NamedTuple):
    """The pixels and the place of an image of a tile."""

    pixels: np.ndarray
    gains: np.ndarray
    block_gains: np.ndarray
    #: Canvas pixels per block along x and y.
    step_x: np.float32
    step_y: np.float32
    #: Position of the tile on the canvas.
    canvas_top: int
    canvas_left: int
    #: Position and size of the image in the tile.
    top: int
    left: int
    height: int
    width: int


class TileKernels(Kernels):
    """The same calculations as in blending.cu; change both together.

    An image consists of its rays, its frame and its place. A parallel loop cannot use tuples
    inside of tuples, so they are separate arguments.
    """

    @Jit.inlined
    def color(frame, image, u, v, x, y):
        """Sample the color of an image and apply all gains.

        Args:
            frame: Position of the image in the projection (Frame).
            image: Pixels and place of the image (Placed).
            u: Column in the image (float32).
            v: Row in the image (float32).
            x: Column in the tile (int).
            y: Row in the tile (int).

        Returns:
            Red, green and blue from 0 to 1, or a little more after the gains (float32).
        """
        to_unit = np.float32(1) / np.float32(255)
        r, g, b = PixelKernels.sample(image.pixels, frame, u, v, to_unit)
        gain = np.float32(1)
        if image.block_gains.size > 0:
            gain = PixelKernels.grid_value(
                image.block_gains,
                image.step_x,
                image.step_y,
                image.canvas_left + x,
                image.canvas_top + y,
            )
        gains = image.gains
        return r * gains[0] * gain, g * gains[1] * gain, b * gains[2] * gain

    @Jit.parallel
    def add_weight(rays, frame, image, total):
        """Add the smooth weights of an image.

        Args:
            rays: Rays of the tile (Rays).
            frame: Position of the image in the projection (Frame).
            image: Pixels and place of the image (Placed).
            total: Sum of the weights, changed in place (float32 array, height x width).
        """
        for y in prange(image.top, image.top + image.height):
            for x in range(image.left, image.left + image.width):
                total[y, x] += PixelKernels.project(rays, frame, x, y)[2]

    @Jit.parallel
    def choose_label(rays, frame, image, wanted, step_x, step_y, number, label, best, labels):
        """Set the label where the image has the largest share so far.

        Args:
            rays: Rays of the tile (Rays).
            frame: Position of the image in the projection (Frame).
            image: Pixels and place of the image (Placed).
            wanted: Image number + 1 on the reduced canvas (uint16 array).
            step_x: Canvas columns per reduced pixel (float32).
            step_y: Canvas rows per reduced pixel (float32).
            number: Number of the image in `wanted` (int).
            label: Label of the image in the tile (int).
            best: Largest share so far, changed in place (float32 array, height x width).
            labels: Labels, changed in place (uint16 array, height x width).
        """
        for y in prange(image.top, image.top + image.height):
            for x in range(image.left, image.left + image.width):
                weight = PixelKernels.project(rays, frame, x, y)[2]
                if weight <= 0:
                    continue
                share = PixelKernels.grid_share(
                    wanted, number, step_x, step_y, image.canvas_left + x, image.canvas_top + y
                )
                score = share + np.float32(1e-3) * weight
                if score > best[y, x]:
                    best[y, x] = score
                    labels[y, x] = label

    @Jit.serial
    def mark_labels(labels, rows, columns):
        """Mark the rows and columns that each label uses.

        Args:
            labels: Labels of the tile, 0 for none (uint16 array, height x width).
            rows: Set to 1 for the used rows (uint8 array, labels x height).
            columns: Set to 1 for the used columns (uint8 array, labels x width).
        """
        for y in range(labels.shape[0]):
            for x in range(labels.shape[1]):
                label = labels[y, x]
                if label > 0:
                    rows[label - 1, y] = 1
                    columns[label - 1, x] = 1

    @Jit.parallel
    def warp(rays, frame, image, top, left, labels, label, total, target):
        """Draw a part of an image, with its share at each pixel in the last channel.

        With labels the share is 1 where the image is shown, otherwise it is the weight divided by
        the sum of all weights.

        Args:
            rays: Rays of the tile (Rays).
            frame: Position of the image in the projection (Frame).
            image: Pixels and place of the image (Placed).
            top: First row of the part in the tile (int).
            left: First column of the part in the tile (int).
            labels: Labels of the tile, or an empty array (uint16 array, height x width).
            label: Label of the image (int).
            total: Sum of the weights of all images (float32 array, height x width).
            target: Receives the colors and shares (float32 array, rows x columns x 4).
        """
        by_seams = labels.size > 0
        for j in prange(target.shape[0]):
            y = top + np.int64(j)  # the counter of a parallel loop has no sign
            for i in range(target.shape[1]):
                x = left + i
                u, v, weight = PixelKernels.project(rays, frame, x, y)
                if by_seams:
                    share = np.float32(1) if labels[y, x] == label else np.float32(0)
                elif weight <= 0:
                    # Black outside of the image: without seams the weight is small there
                    target[j, i, :] = 0
                    continue
                else:
                    share = weight / max(total[y, x], np.float32(1e-8))
                r, g, b = TileKernels.color(frame, image, u, v, x, y)
                target[j, i, 0], target[j, i, 1] = r, g
                target[j, i, 2], target[j, i, 3] = b, share

    @Jit.parallel
    def warp_weight(rays, frame, image, top, left, target):
        """Write the smooth weights of an image to the last channel.

        Args:
            rays: Rays of the tile (Rays).
            frame: Position of the image in the projection (Frame).
            image: Pixels and place of the image (Placed).
            top: First row of the part in the tile (int).
            left: First column of the part in the tile (int).
            target: Receives the weights (float32 array, rows x columns x 4).
        """
        for j in prange(target.shape[0]):
            for i in range(target.shape[1]):
                target[j, i, 3] = PixelKernels.project(rays, frame, left + i, top + np.int64(j))[2]

    @Jit.parallel
    def overlay(rays, frame, image, is_sum, is_heaviest, target):
        """Put an image on top of the others, or add it.

        Args:
            rays: Rays of the tile (Rays).
            frame: Position of the image in the projection (Frame).
            image: Pixels and place of the image (Placed).
            is_sum: Whether to add the colors, multiplied by the weight (bool).
            is_heaviest: Whether to write only where the weight is the largest so far (bool).
            target: Colors and weights of the tile, changed in place (float32 array, height x width
                x 4).
        """
        for y in prange(image.top, image.top + image.height):
            for x in range(image.left, image.left + image.width):
                u, v, weight = PixelKernels.project(rays, frame, x, y)
                at = target[y, x]
                if weight <= 0 or (is_heaviest and weight <= at[3]):
                    continue
                r, g, b = TileKernels.color(frame, image, u, v, x, y)
                if is_sum:
                    at[0] += weight * r
                    at[1] += weight * g
                    at[2] += weight * b
                    at[3] += weight
                else:
                    at[0], at[1], at[2], at[3] = r, g, b, weight

    @Jit.serial
    def add_line(line, factor, weight_factor, target):
        """Add a multiple of one row to another.

        Args:
            line: Row with four numbers per pixel (float32 array).
            factor: Factor of the colors (float32).
            weight_factor: Factor of the weight, the last of the four numbers (float32).
            target: Row that is changed in place (float32 array).
        """
        for x in range(0, line.size, 4):
            target[x] += factor * line[x]
            target[x + 1] += factor * line[x + 1]
            target[x + 2] += factor * line[x + 2]
            target[x + 3] += weight_factor * line[x + 3]

    @Jit.parallel
    def halve(image, taps, first, extends_weight):
        """Smooth an image and keep every second row and column.

        Args:
            image: Image, with the four channels of a row next to each other (float32 array, height
                x 4 width).
            taps: Weights of the kernel (float32 array).
            first: Position of the first tap relative to twice the output position (int).
            extends_weight: Whether the weights continue outside of the image; otherwise they are 0
                there (bool).

        Returns:
            Smaller image in the same layout (float32 array).
        """
        height, length = image.shape
        width = length // 4
        zero = np.float32(0)
        result = np.empty((height // 2, 4 * (width // 2)), np.float32)
        for y in prange(height // 2):
            line = np.zeros(length, np.float32)
            for t in range(taps.size):
                at = 2 * np.int64(y) + first + t
                inside = min(max(at, 0), height - 1)
                weight = taps[t] if at == inside or extends_weight else zero
                TileKernels.add_line(image[inside], taps[t], weight, line)
            for x in range(width // 2):
                r, g, b, w = zero, zero, zero, zero
                for t in range(taps.size):
                    at = 2 * x + first + t
                    inside = min(max(at, 0), width - 1)
                    r += taps[t] * line[4 * inside]
                    g += taps[t] * line[4 * inside + 1]
                    b += taps[t] * line[4 * inside + 2]
                    if at == inside or extends_weight:
                        w += taps[t] * line[4 * inside + 3]
                result[y, 4 * x], result[y, 4 * x + 1] = r, g
                result[y, 4 * x + 2], result[y, 4 * x + 3] = b, w
        return result

    @Jit.serial
    def double_line(image, y, even, odd, between, line):
        """Compute one row of an image that is enlarged by 2.

        Args:
            image: Image, with the four channels of a row next to each other (float32 array).
            y: Row of the enlarged image (int).
            even: Kernel for even positions (float32 array, 3).
            odd: Kernel for odd positions (float32 array, 3).
            between: Memory for one row of `image`, overwritten (float32 array).
            line: Receives the row (float32 array).
        """
        height, width = image.shape[0], image.shape[1] // 4
        factors = even if y % 2 == 0 else odd
        i = y // 2
        between[:] = 0
        for k in range(3):
            if factors[k] != 0:
                row = image[min(max(i + k - 1, 0), height - 1)]
                TileKernels.add_line(row, factors[k], factors[k], between)
        for j in range(width):
            before, after = 4 * max(j - 1, 0), 4 * min(j + 1, width - 1)
            for c in range(4):
                a, b, d = between[before + c], between[4 * j + c], between[after + c]
                line[8 * j + c] = even[0] * a + even[1] * b + even[2] * d
                line[8 * j + 4 + c] = odd[0] * a + odd[1] * b + odd[2] * d

    @Jit.parallel
    def add_band(image, smaller, base, even, odd, target):
        """Add a band of an image to that of the tile.

        The band is the difference to the next smaller image, or the image itself without one.

        Args:
            image: Image, with the four channels of a row next to each other (float32 array, height
                x 4 width).
            smaller: Next smaller image in the same layout, or an empty array (float32 array).
            base: Image whose weights are used instead, or an empty array (float32 array).
            even: Kernel for even positions (float32 array, 3).
            odd: Kernel for odd positions (float32 array, 3).
            target: Weighted sums of the tile, changed in place (float32 array, height x width x 4).
        """
        height, length = image.shape
        one = np.float32(1)
        for y in prange(height):
            line, between = np.zeros(length, np.float32), np.empty(length // 2, np.float32)
            if smaller.size > 0:
                TileKernels.double_line(smaller, np.int64(y), even, odd, between, line)
            for x in range(length // 4):
                weight = base[y, 4 * x + 3] if base.size > 0 else image[y, 4 * x + 3]
                if weight == 0:
                    continue
                for c in range(3):
                    target[y, x, c] += weight * (image[y, 4 * x + c] - line[4 * x + c])
                target[y, x, 3] += weight * one

    @Jit.parallel
    def collapse(band, smaller, even, odd, divides):
        """Add the enlarged sum of the smaller bands to a band.

        Args:
            band: Band that is changed in place, with the four channels of a row next to each other
                (float32 array, height x 4 width).
            smaller: Sum of the smaller bands in the same layout, or an empty array (float32 array).
            even: Kernel for even positions (float32 array, 3).
            odd: Kernel for odd positions (float32 array, 3).
            divides: Whether to divide the band by the sum of its weights first (bool).
        """
        height, length = band.shape
        for y in prange(height):
            line, between = np.zeros(length, np.float32), np.empty(length // 2, np.float32)
            if smaller.size > 0:
                TileKernels.double_line(smaller, np.int64(y), even, odd, between, line)
            for x in range(0, length, 4):
                factor = np.float32(1)
                if divides:
                    weight = band[y, x + 3]
                    factor = factor / weight if weight > 0 else np.float32(0)
                for c in range(4):
                    band[y, x + c] = factor * band[y, x + c] + line[x + c]

    @Jit.inlined
    def to_byte(value):
        """Convert a color to a byte.

        Args:
            value: Color; numbers outside of 0 to 1 are clipped (float32).

        Returns:
            Rounded number from 0 to 255 (uint8).
        """
        value = min(max(np.float32(255) * value, np.float32(0)), np.float32(255))
        return np.uint8(value + np.float32(0.5))

    @Jit.parallel
    def finish(image, total, divides, background):
        """Convert the colors to bytes and find the image pixels.

        Args:
            image: Colors and weights (float32 array, height x width x 4).
            total: Positive where an image is, or an empty array to use the weights of `image`
                (float32 array, height x width).
            divides: Whether to divide the colors by that number (bool).
            background: Value of the pixels without an image (int).

        Returns:
            Colors (uint8 array, height x width x 3), and flags for the rows and the columns with
            image pixels (bool arrays).
        """
        height, width = image.shape[0], image.shape[1]
        result = np.empty((height, width, 3), np.uint8)
        rows, any_column = np.zeros(height, np.bool_), np.zeros((height, width), np.bool_)
        for y in prange(height):
            for x in range(width):
                weight = total[y, x] if total.size > 0 else image[y, x, 3]
                if weight <= 0:
                    result[y, x, :] = background
                    continue
                factor = np.float32(1) / weight if divides else np.float32(1)
                for c in range(3):
                    result[y, x, c] = TileKernels.to_byte(factor * image[y, x, c])
                rows[y] = True
                any_column[y, x] = True
        columns = np.zeros(width, np.bool_)
        for y in range(height):
            columns |= any_column[y]
        return result, rows, columns


class CpuBackend(Backend):
    """Uses NumPy arrays and all threads."""

    _NO_IMAGE = np.zeros((0, 0), np.float32)
    _NO_LABELS = np.zeros((0, 0), np.uint16)

    def start_tile(self, job: TileJob) -> list[Any]:
        """See the base class."""
        self._job = job
        return [
            (
                job.rays[0 if len(job.rays) == 1 else k],
                image.frame,
                Placed(
                    image.pixels,
                    image.gains,
                    image.block_gains,
                    np.float32(job.block_step[0]),
                    np.float32(job.block_step[1]),
                    job.top,
                    job.left,
                    image.top,
                    image.left,
                    image.height,
                    image.width,
                ),
            )
            for k, image in enumerate(job.images)
        ]

    def zeros(self, shape: tuple[int, ...], kind: type) -> Any:
        """See the base class."""
        return np.zeros(shape, kind)

    def to_host(self, values: Any) -> np.ndarray:
        """See the base class."""
        return np.asarray(values)

    def add_weight(self, image: Any, total: Any) -> None:
        """See the base class."""
        TileKernels.add_weight(*image, total)

    def choose_label(self, image: Any, number: int, label: int, best: Any, labels: Any) -> None:
        """See the base class."""
        step_x, step_y = map(np.float32, self._job.label_step)
        TileKernels.choose_label(
            *image, self._job.labels, step_x, step_y, number, label, best, labels
        )

    def mark_labels(self, labels: Any, count: int) -> tuple[Any, Any]:
        """See the base class."""
        rows, columns = (np.zeros((count, side), np.uint8) for side in labels.shape)
        TileKernels.mark_labels(labels, rows, columns)
        return rows, columns

    def warp(self, image: Any, box: Box, labels: Any, label: int, total: Any) -> Any:
        """See the base class."""
        target = np.empty((box.height, box.width, 4), np.float32)
        labels = self._NO_LABELS if labels is None else labels
        TileKernels.warp(*image, box.top, box.left, labels, label, total, target)
        return target

    def warp_weight(self, image: Any, box: Box) -> Any:
        """See the base class."""
        target = np.zeros((box.height, box.width, 4), np.float32)
        TileKernels.warp_weight(*image, box.top, box.left, target)
        return target

    def overlay(self, image: Any, mode: BlendMode, target: Any) -> None:
        """See the base class."""
        TileKernels.overlay(*image, mode == BlendMode.LINEAR, mode == BlendMode.HEAVIEST, target)

    def halve(self, image: Any, kernel: HalfKernel) -> Any:
        """See the base class."""
        result = TileKernels.halve(self._lines(image), *kernel)
        return result.reshape(len(result), -1, 4)

    def add_band(
        self, image: Any, smaller: Any, base: Any, kernel: DoubleKernel, target: Any
    ) -> None:
        """See the base class."""
        images = map(self._lines, (image, smaller, base))
        TileKernels.add_band(*images, *kernel, target)

    def collapse(self, band: Any, smaller: Any, kernel: DoubleKernel, divides: bool) -> None:
        """See the base class."""
        TileKernels.collapse(self._lines(band), self._lines(smaller), *kernel, divides)

    def finish_tile(
        self, image: Any, total: Any, divides: bool, background: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """See the base class."""
        total = self._NO_IMAGE if total is None else total
        pixels, rows, columns = TileKernels.finish(image, total, divides, background)
        return pixels, rows, columns

    @classmethod
    def _lines(cls, image: Any) -> np.ndarray:
        """Arrange an image for the compiled functions without copying it.

        Args:
            image: Image with four channels, or None.

        Returns:
            The same memory with the channels of a row next to each other, or an empty array.
        """
        if image is None:
            return cls._NO_IMAGE
        result: np.ndarray = image.reshape(len(image), -1)
        return result
