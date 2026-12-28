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
        """Color with all gains at the tile pixel (x, y)."""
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
        for y in prange(image.top, image.top + image.height):
            for x in range(image.left, image.left + image.width):
                total[y, x] += PixelKernels.project(rays, frame, x, y)[2]

    @Jit.parallel
    def choose_label(rays, frame, image, wanted, step_x, step_y, number, label, best, labels):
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
        for y in range(labels.shape[0]):
            for x in range(labels.shape[1]):
                label = labels[y, x]
                if label > 0:
                    rows[label - 1, y] = 1
                    columns[label - 1, x] = 1

    @Jit.parallel
    def warp(rays, frame, image, top, left, labels, label, total, target):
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
        for j in prange(target.shape[0]):
            for i in range(target.shape[1]):
                target[j, i, 3] = PixelKernels.project(rays, frame, left + i, top + np.int64(j))[2]

    @Jit.parallel
    def overlay(rays, frame, image, is_sum, is_heaviest, target):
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
        for x in range(0, line.size, 4):
            target[x] += factor * line[x]
            target[x + 1] += factor * line[x + 1]
            target[x + 2] += factor * line[x + 2]
            target[x + 3] += weight_factor * line[x + 3]

    @Jit.parallel
    def halve(image, taps, first, extends_weight):
        """`image` has the four channels of a row next to each other."""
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
        """One row of an image that is enlarged by 2."""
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
        value = min(max(np.float32(255) * value, np.float32(0)), np.float32(255))
        return np.uint8(value + np.float32(0.5))

    @Jit.parallel
    def finish(image, total, divides, background):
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
        return np.zeros(shape, kind)

    def to_host(self, values: Any) -> np.ndarray:
        return np.asarray(values)

    def add_weight(self, image: Any, total: Any) -> None:
        TileKernels.add_weight(*image, total)

    def choose_label(self, image: Any, number: int, label: int, best: Any, labels: Any) -> None:
        step_x, step_y = map(np.float32, self._job.label_step)
        TileKernels.choose_label(
            *image, self._job.labels, step_x, step_y, number, label, best, labels
        )

    def mark_labels(self, labels: Any, count: int) -> tuple[Any, Any]:
        rows, columns = (np.zeros((count, side), np.uint8) for side in labels.shape)
        TileKernels.mark_labels(labels, rows, columns)
        return rows, columns

    def warp(self, image: Any, box: Box, labels: Any, label: int, total: Any) -> Any:
        target = np.empty((box.height, box.width, 4), np.float32)
        labels = self._NO_LABELS if labels is None else labels
        TileKernels.warp(*image, box.top, box.left, labels, label, total, target)
        return target

    def warp_weight(self, image: Any, box: Box) -> Any:
        target = np.zeros((box.height, box.width, 4), np.float32)
        TileKernels.warp_weight(*image, box.top, box.left, target)
        return target

    def overlay(self, image: Any, mode: BlendMode, target: Any) -> None:
        TileKernels.overlay(*image, mode == BlendMode.LINEAR, mode == BlendMode.HEAVIEST, target)

    def halve(self, image: Any, kernel: HalfKernel) -> Any:
        result = TileKernels.halve(self._lines(image), *kernel)
        return result.reshape(len(result), -1, 4)

    def add_band(
        self, image: Any, smaller: Any, base: Any, kernel: DoubleKernel, target: Any
    ) -> None:
        images = map(self._lines, (image, smaller, base))
        TileKernels.add_band(*images, *kernel, target)

    def collapse(self, band: Any, smaller: Any, kernel: DoubleKernel, divides: bool) -> None:
        TileKernels.collapse(self._lines(band), self._lines(smaller), *kernel, divides)

    def finish_tile(
        self, image: Any, total: Any, divides: bool, background: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        total = self._NO_IMAGE if total is None else total
        pixels, rows, columns = TileKernels.finish(image, total, divides, background)
        return pixels, rows, columns

    @classmethod
    def _lines(cls, image: Any) -> np.ndarray:
        """The same memory with one row per image row; no image: an empty array."""
        if image is None:
            return cls._NO_IMAGE
        result: np.ndarray = image.reshape(len(image), -1)
        return result
