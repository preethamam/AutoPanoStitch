"""Equal brightness of overlapping images."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from autopanostitch.rendering.canvas import Box, Canvas, CanvasLayer, Coverage
from autopanostitch.settings.settings import GainsSettings
from autopanostitch.utils.kernels import Jit, Kernels, Runtime


class GainKernels(Kernels):
    """Sums over the common pixels of two images."""

    @Jit.serial
    def compare(colors_a, mask_a, box_a, colors_b, mask_b, box_b, common):
        """Number of common pixels, and the sums of their colors in both images.

        The boxes are the positions of the images and of their common part on the canvas.
        """
        sums = np.zeros(7)
        for y in range(common.top, common.bottom + 1):
            ya, yb = y - box_a.top, y - box_b.top
            for x in range(common.left, common.right + 1):
                xa, xb = x - box_a.left, x - box_b.left
                if mask_a[ya, xa] and mask_b[yb, xb]:
                    sums[0] += 1
                    for c in range(3):
                        sums[1 + c] += colors_a[ya, xa, c]
                        sums[4 + c] += colors_b[yb, xb, c]
        return sums


class GainCompensator:
    """Finds one factor per image and color channel that makes the images equally bright."""

    MIN_SAMPLES = 50  # smallest overlap that is used
    MOST_PIXELS = 4e6

    def __init__(self, settings: GainsSettings) -> None:
        self._sigma_n = settings.sigma_n
        self._sigma_g = settings.sigma_g

    def compute(
        self, images: Sequence[np.ndarray], canvas: Canvas, coverage: Coverage
    ) -> np.ndarray:
        """One row per image; images without an overlap keep the gain 1."""
        layers = self._layers(images, canvas, coverage)
        count = len(images)

        def compare(first: int) -> list[tuple[int, int, np.ndarray]]:
            result = []
            for second, other, common in CanvasLayer.pairs(layers, first):
                layer = layers[first]
                assert layer is not None
                sums = GainKernels.compare(
                    layer.colors, layer.mask, layer.box, other.colors, other.mask, other.box,
                    common,
                )  # fmt: skip
                if sums[0] >= self.MIN_SAMPLES:
                    result.append((first, second, sums))
            return result

        # One linear system per color channel
        system = np.zeros((3, count, count)) + 1e-8 * np.eye(count)
        right = np.zeros(count)
        for part in Runtime.map(compare, range(count)):
            for i, j, sums in part:
                data, prior = sums[0] / self._sigma_n**2, sums[0] / self._sigma_g**2
                first, second = sums[1:4] / sums[0], sums[4:] / sums[0]
                system[:, i, i] += data * first * first + prior
                system[:, j, j] += data * second * second + prior
                system[:, i, j] -= data * first * second
                system[:, j, i] -= data * first * second
                right[[i, j]] += prior
        alone = np.flatnonzero(right == 0)
        system[:, alone, alone] = 1
        right[alone] = 1
        gains = np.linalg.solve(system, np.broadcast_to(right[:, None], (3, count, 1)))
        return np.ascontiguousarray(np.clip(gains[..., 0].T, 0.25, 4), np.float32)

    def _layers(
        self, images: Sequence[np.ndarray], canvas: Canvas, coverage: Coverage
    ) -> list[CanvasLayer | None]:
        """The images at every 4th canvas pixel, or fewer on very large canvases."""
        stride = max(4, math.ceil(math.sqrt(math.prod(canvas.size) / self.MOST_PIXELS)))
        boxes = coverage.boxes(canvas.box)

        def draw(number: int) -> CanvasLayer | None:
            area = boxes[number]
            box = Box(
                -(-area.top // stride),
                area.bottom // stride,
                -(-area.left // stride),
                area.right // stride,
            )
            if area.is_empty or box.is_empty:
                return None
            x = stride * np.arange(box.left, box.right + 1)
            y = stride * np.arange(box.top, box.bottom + 1)
            return CanvasLayer.draw(images[number], canvas, number, box, x, y)

        return Runtime.map(draw, range(len(images)))
