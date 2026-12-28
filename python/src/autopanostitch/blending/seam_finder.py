"""Seams between the images."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from autopanostitch.images.image_resizer import ImageResizer
from autopanostitch.rendering.canvas import Box, Canvas, CanvasLayer, Coverage
from autopanostitch.rendering.pixel_kernels import PixelKernels
from autopanostitch.settings.settings import GainsSettings
from autopanostitch.utils.kernels import Jit, Kernels, Runtime

from .grid_cut import GridCut


@dataclass
class Seams:
    """Which image is shown where, on a reduced copy of the canvas."""

    #: Image number + 1 for each reduced pixel, 0: none.
    labels: np.ndarray
    #: Canvas pixels per reduced pixel along x and y.
    step: tuple[float, float]
    #: One map per image with a gain for each block; None: no such gains.
    block_gains: np.ndarray | None = None
    #: Canvas pixels per block along x and y.
    block_step: tuple[float, float] = field(default=(1, 1))


class SeamFinder(ABC):
    """Decides which image is shown at each pixel."""

    @staticmethod
    def create(name: str, settings: GainsSettings) -> SeamFinder:
        """Create the finder chosen by the setting ``blending.seamFinder``.

        Args:
            name: Value of the setting.
            settings: Settings of the gains.

        Returns:
            Finder of the seams.
        """
        return GraphCutSeamFinder(settings) if name == "graphcut" else NoSeamFinder()

    @abstractmethod
    def find(
        self,
        images: Sequence[np.ndarray],
        canvas: Canvas,
        coverage: Coverage,
        gains: np.ndarray,
    ) -> Seams | None:
        """Find the seams between all images.

        Args:
            images: Colors of each image (height x width x 3, uint8).
            canvas: Canvas of the panorama.
            coverage: Parts of the canvas that the images cover.
            gains: One row per image and one column per color.

        Returns:
            Seams, or None if the images are averaged instead.
        """


class NoSeamFinder(SeamFinder):
    """Averages the images instead."""

    def find(
        self,
        images: Sequence[np.ndarray],
        canvas: Canvas,
        coverage: Coverage,
        gains: np.ndarray,
    ) -> Seams | None:
        """See the base class."""
        return None


class SeamKernels(Kernels):
    """Calculations on the reduced canvas."""

    BLOCK = 32  # reduced pixels
    REDUCTION = 3  # of the coarse cut
    REACH = 9  # half width of the band around the coarse seam
    LARGE = 5000  # pixels; smaller overlaps are cut at once
    UNITS = np.float32(16)  # the costs are whole numbers

    @Jit.serial
    def compare_blocks(colors_a, mask_a, box_a, colors_b, mask_b, box_b, common, blocks_x):
        """Compare the brightness of two images in each block.

        The boxes are the positions of the images and of their common part on the reduced canvas.

        Args:
            colors_a: Colors of the first image (float32 array, height x width x 3).
            mask_a: Pixels that the first image covers (bool array, height x width).
            box_a: Position of the first image (Box).
            colors_b: Colors of the second image (float32 array, height x width x 3).
            mask_b: Pixels that the second image covers (bool array, height x width).
            box_b: Position of the second image (Box).
            common: Common part of both boxes (Box).
            blocks_x: Number of blocks along x on the canvas (int).

        Returns:
            One row per block with common pixels: the block, the number of pixels, and the mean
            brightness in both images (float array, blocks x 4).
        """
        side = SeamKernels.BLOCK
        top, left = common.top, common.left
        height, width = common.bottom - top + 1, common.right - left + 1
        ya, xa, yb, xb = top - box_a.top, left - box_a.left, top - box_b.top, left - box_b.left
        first_y, first_x = top // side, left // side
        rows = (top + height - 1) // side - first_y + 1
        columns = (left + width - 1) // side - first_x + 1
        sums = np.zeros((rows * columns, 4))
        scale = np.float32(85)  # 255 / 3
        for y in range(height):
            for x in range(width):
                if mask_a[ya + y, xa + x] and mask_b[yb + y, xb + x]:
                    entry = sums[
                        ((top + y) // side - first_y) * columns + (left + x) // side - first_x
                    ]
                    a, b = colors_a[ya + y, xa + x], colors_b[yb + y, xb + x]
                    entry[1] += 1
                    entry[2] += (a[0] + a[1] + a[2]) * scale
                    entry[3] += (b[0] + b[1] + b[2]) * scale
        used = 0
        for k in range(rows * columns):
            if sums[k, 1] > 0:
                pixels = sums[k, 1]
                sums[used, 0] = (first_y + k // columns) * blocks_x + first_x + k % columns
                sums[used, 1] = pixels
                sums[used, 2] = sums[k, 2] / pixels
                sums[used, 3] = sums[k, 3] / pixels
                used += 1
        return sums[:used].copy()

    @Jit.serial
    def smooth(values):
        """Smooth an array in place with [1 2 1] / 4 in both directions.

        Args:
            values: Array; the numbers outside of it count as 0 (float array, height x width).
        """
        height, width = values.shape
        between = np.empty_like(values)
        for y in range(height):
            for x in range(width):
                before = values[y, x - 1] if x > 0 else 0.0
                after = values[y, x + 1] if x + 1 < width else 0.0
                between[y, x] = (2 * values[y, x] + before + after) / 4
        for y in range(height):
            for x in range(width):
                before = between[y - 1, x] if y > 0 else 0.0
                after = between[y + 1, x] if y + 1 < height else 0.0
                values[y, x] = (2 * between[y, x] + before + after) / 4

    @Jit.serial
    def smooth_gains(mask, top, left, solution):
        """Smooth the gains of one image over the blocks that it covers.

        Args:
            mask: Pixels that the image covers (bool array, height x width).
            top: First row of the image on the reduced canvas (int).
            left: First column of the image on the reduced canvas (int).
            solution: Gain of each block (float array).

        Returns:
            Smooth gains, and 1 far from the image (float32 array).
        """
        side = SeamKernels.BLOCK
        known = np.zeros(solution.shape)
        for y in range(mask.shape[0]):
            for x in range(mask.shape[1]):
                if mask[y, x]:
                    known[(top + y) // side, (left + x) // side] = 1
        gains = solution * known
        for _ in range(2):
            SeamKernels.smooth(gains)
            SeamKernels.smooth(known)
        result = np.ones(solution.shape, np.float32)
        for y in range(result.shape[0]):
            for x in range(result.shape[1]):
                if known[y, x] > 1e-6:
                    result[y, x] = gains[y, x] / known[y, x]
        return result

    @Jit.serial
    def apply_gains(colors, top, left, gains):
        """Multiply the colors of an image by its block gains.

        Args:
            colors: Colors, changed in place (float32 array, height x width x 3).
            top: First row of the image on the reduced canvas (int).
            left: First column of the image on the reduced canvas (int).
            gains: Gain of each block (float32 array).
        """
        side = np.float32(SeamKernels.BLOCK)
        for y in range(colors.shape[0]):
            for x in range(colors.shape[1]):
                gain = PixelKernels.grid_value(gains, side, side, left + x, top + y)
                for c in range(3):
                    colors[y, x, c] *= gain

    @Jit.serial
    def middle_column(mask):
        """Find the median column of the set pixels.

        Args:
            mask: Pixels (bool array, height x width).

        Returns:
            Column (int).
        """
        columns = np.zeros(mask.shape[1], np.int64)
        for y in range(mask.shape[0]):
            for x in range(mask.shape[1]):
                columns[x] += mask[y, x]
        pixels, before, column = np.sum(columns), 0, 0
        while column + 1 < columns.size and 2 * (before + columns[column]) < pixels:
            before += columns[column]
            column += 1
        return column

    @Jit.serial
    def dilate(mask, reach):
        """Mark the pixels with a set pixel near them.

        Args:
            mask: Pixels (bool array, height x width).
            reach: Largest distance in rows and in columns (int).

        Returns:
            Enlarged mask (bool array, height x width).
        """
        height, width = mask.shape
        rows, result = np.zeros_like(mask), np.zeros_like(mask)
        for y in range(height):
            if not np.any(mask[y]):
                continue
            # `left` counts the pixels that are still in reach
            left = 0
            for x in range(width):
                left = reach + 1 if mask[y, x] else left - 1
                rows[y, x] = left > 0
            left = 0
            for x in range(width - 1, -1, -1):
                left = reach + 1 if mask[y, x] else left - 1
                rows[y, x] |= left > 0
        for y in range(height):
            for near in range(max(0, y - reach), min(height - 1, y + reach) + 1):
                for x in range(width):
                    result[y, x] |= rows[near, x]
        return result

    @Jit.serial
    def common(first, second):
        """Mark the pixels that are set in both masks.

        Args:
            first: First mask (bool array, height x width).
            second: Second mask (bool array, height x width).

        Returns:
            Common pixels (bool array, height x width).
        """
        result = np.empty_like(first)
        for y in range(first.shape[0]):
            for x in range(first.shape[1]):
                result[y, x] = first[y, x] & second[y, x]
        return result

    @Jit.serial
    def cost_between(a, b):
        """Compute the capacity between two neighbors.

        The added 1 favors short seams in flat areas.

        Args:
            a: Difference of the images at the first pixel (float32).
            b: Difference of the images at the second pixel (float32).

        Returns:
            Capacity (int32).
        """
        return np.int32(np.floor(SeamKernels.UNITS * (a + b + np.float32(1)) + np.float32(0.5)))

    @Jit.serial
    def limits(mask):
        """Find the first and last row and column with a set pixel.

        Args:
            mask: Pixels (bool array, height x width).

        Returns:
            First row, last row, first column and last column; the last row is -1 if no pixel is
            set.
        """
        height, width = mask.shape
        top, bottom, left, right = height, -1, width, -1
        for y in range(height):
            if not np.any(mask[y]):
                continue
            top, bottom = min(top, y), y
            x = 0
            while x < left and not mask[y, x]:
                x += 1
            left = min(left, x)
            x = width - 1
            while x > right and not mask[y, x]:
                x -= 1
            right = max(right, x)
        return top, bottom, left, right

    @Jit.serial
    def minimum_cut(cost, area, from_new, from_old):
        """Find the cheapest seam through an area.

        Args:
            cost: Difference of the images at each pixel (float32 array, height x width).
            area: Pixels that are divided (bool array, height x width).
            from_new: Pixels that get the new image in any case (bool array, height x width).
            from_old: Pixels that keep the old images in any case (bool array, height x width).

        Returns:
            Pixels of the area that get the new image (bool array, height x width).
        """
        side = np.zeros_like(area)
        top, bottom, left, right = SeamKernels.limits(area)
        if bottom < top:
            return side
        height, width = bottom - top + 1, right - left + 1
        across = width + 2  # with an empty border
        capacity = np.zeros(((height + 2) * across, 4), np.int32)
        tree = np.zeros((height + 2) * across, np.uint8)
        for y in range(top, bottom + 1):
            for x in range(left, right + 1):
                if not area[y, x]:
                    continue
                k = (y - top + 1) * across + x - left + 1
                if x < right and area[y, x + 1]:
                    value = SeamKernels.cost_between(cost[y, x], cost[y, x + 1])
                    capacity[k, 0] = capacity[k + 1, 2] = value
                if y < bottom and area[y + 1, x]:
                    value = SeamKernels.cost_between(cost[y, x], cost[y + 1, x])
                    capacity[k, 1] = capacity[k + across, 3] = value
                if from_new[y, x]:
                    tree[k] = GridCut.FIRST
                if from_old[y, x]:
                    tree[k] = GridCut.SECOND
        GridCut.solve(capacity, tree, across)
        for y in range(top, bottom + 1):
            for x in range(left, right + 1):
                k = (y - top + 1) * across + x - left + 1
                side[y, x] = area[y, x] and tree[k] != GridCut.SECOND
        return side

    @Jit.serial
    def cut(cost, area, from_new, from_old):
        """Find a cheap seam: first on a coarse grid, then only near this cut.

        Small areas are cut at once.

        Args:
            cost: Difference of the images at each pixel, 0 outside of the area (float32 array,
                height x width).
            area: Pixels that are divided (bool array, height x width).
            from_new: Pixels that get the new image in any case (bool array, height x width).
            from_old: Pixels that keep the old images in any case (bool array, height x width).

        Returns:
            Pixels of the area that get the new image (bool array, height x width).
        """
        if np.count_nonzero(area) <= SeamKernels.LARGE:
            return SeamKernels.minimum_cut(cost, area, from_new, from_old)
        height, width = area.shape
        step = SeamKernels.REDUCTION
        shape = ((height + step - 1) // step, (width + step - 1) // step)
        count, coarse_cost = np.zeros(shape, np.int32), np.zeros(shape, np.float32)
        coarse_new, coarse_old = np.zeros(shape, np.bool_), np.zeros(shape, np.bool_)
        # Pixels outside of the area have no cost and belong to neither side
        for row in range(shape[0]):
            for column in range(shape[1]):
                pixels, total, has_new, has_old = 0, np.float32(0), False, False
                for y in range(step * row, min(step * row + step, height)):
                    for x in range(step * column, min(step * column + step, width)):
                        pixels += area[y, x]
                        total += cost[y, x]
                        has_new |= from_new[y, x]
                        has_old |= from_old[y, x]
                count[row, column], coarse_cost[row, column] = pixels, total
                coarse_new[row, column], coarse_old[row, column] = has_new, has_old
        for y in range(shape[0]):
            for x in range(shape[1]):
                if count[y, x] > 0:
                    coarse_cost[y, x] /= np.float32(count[y, x])
                if coarse_new[y, x] and coarse_old[y, x]:
                    coarse_new[y, x] = coarse_old[y, x] = False
        if not (np.any(coarse_new) and np.any(coarse_old)):
            return SeamKernels.minimum_cut(cost, area, from_new, from_old)
        coarse_side = SeamKernels.minimum_cut(coarse_cost, count > 0, coarse_new, coarse_old)

        side, other = np.empty_like(area), np.empty_like(area)
        sides = np.empty(width + step, np.bool_)  # of one row
        for y in range(height):
            if y % step == 0:
                for column in range(shape[1]):
                    for x in range(step * column, step * column + step):
                        sides[x] = coarse_side[y // step, column]
            for x in range(width):
                side[y, x] = area[y, x] & sides[x]
                other[y, x] = area[y, x] & ~sides[x]
        # Pixels near the coarse seam stay open, the others keep their side
        reach = SeamKernels.REACH
        is_open = SeamKernels.common(
            SeamKernels.dilate(side, reach), SeamKernels.dilate(other, reach)
        )
        is_open = SeamKernels.common(is_open, area)
        fine = SeamKernels.common(SeamKernels.dilate(is_open, 1), area)
        fine_new, fine_old = np.empty_like(area), np.empty_like(area)
        # Explicit loops: Numba does not vectorize long expressions of whole arrays
        for y in range(height):
            for x in range(width):
                edge = fine[y, x] & ~is_open[y, x]
                fine_new[y, x] = (from_new[y, x] & fine[y, x]) | (edge & side[y, x])
                fine_old[y, x] = (from_old[y, x] & fine[y, x]) | (edge & other[y, x])
                fine_old[y, x] &= ~fine_new[y, x]
        if not (np.any(fine_new) and np.any(fine_old)):
            return side
        near = SeamKernels.minimum_cut(cost, fine, fine_new, fine_old)
        for y in range(height):
            for x in range(width):
                side[y, x] = (side[y, x] & ~fine[y, x]) | near[y, x]
        return side

    @Jit.serial
    def place(colors, mask, all_labels, all_placed, top, left, label):
        """Add an image to those that are placed already.

        Args:
            colors: Colors of the image (float32 array, height x width x 3).
            mask: Pixels that the image covers (bool array, height x width).
            all_labels: Label of the image shown at each pixel of the reduced canvas, 0 for none;
                changed in place (uint16 array).
            all_placed: Colors shown on the reduced canvas, changed in place (float32 array).
            top: First row of the image on the reduced canvas (int).
            left: First column of the image on the reduced canvas (int).
            label: Label of the image (int).
        """
        height, width = mask.shape
        labels = all_labels[top : top + height, left : left + width]
        placed = all_placed[top : top + height, left : left + width]
        adds = False
        for y in range(height):
            for x in range(width):
                adds |= mask[y, x] and labels[y, x] == 0
        if not adds:
            return  # everything here is covered already
        area, take = np.empty((height, width), np.bool_), np.empty((height, width), np.bool_)
        only_old = np.empty((height, width), np.bool_)
        cost = np.zeros((height, width), np.float32)
        for y in range(height):
            for x in range(width):
                has_old, has_new = labels[y, x] > 0, mask[y, x]
                take[y, x] = has_new and not has_old
                only_old[y, x] = has_old and not has_new
                area[y, x] = has_old and has_new
                if area[y, x]:
                    a, b = colors[y, x], placed[y, x]
                    square = (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2
                    cost[y, x] = np.float32(255) * np.sqrt(square)
        # Overlap pixels next to an area that only one side covers stay with it
        from_new = SeamKernels.common(SeamKernels.dilate(take, 1), area)
        from_old = SeamKernels.common(SeamKernels.dilate(only_old, 1), area)
        for y in range(height):
            for x in range(width):
                from_old[y, x] &= ~from_new[y, x]
        if np.any(from_new):
            if np.any(from_old):
                side = SeamKernels.cut(cost, area, from_new, from_old)
                for y in range(height):
                    for x in range(width):
                        take[y, x] |= side[y, x]
            else:
                take[:] = mask  # the new image covers everything placed here
        for y in range(height):
            for x in range(width):
                if take[y, x]:
                    labels[y, x] = label
                    for c in range(3):
                        placed[y, x, c] = colors[y, x, c]


class GraphCutSeamFinder(SeamFinder):
    """Cuts the images where their difference is smallest, on a reduced canvas.

    Before that it makes blocks of the images equally bright, which also removes vignetting.
    """

    IMAGE_PIXELS = 1e5
    MOST_CANVAS_PIXELS = 2e6

    def __init__(self, settings: GainsSettings) -> None:
        """Initialize the finder.

        Args:
            settings: Settings of the gains.
        """
        self._uses_blocks = settings.per_block
        self._sigma_n = settings.sigma_n
        self._sigma_g = settings.sigma_g

    def find(
        self,
        images: Sequence[np.ndarray],
        canvas: Canvas,
        coverage: Coverage,
        gains: np.ndarray,
    ) -> Seams | None:
        """See the base class."""
        height, width = canvas.size
        boxes = coverage.boxes(canvas.box)
        # Reduced canvas
        scale = min(1.0, math.sqrt(self.MOST_CANVAS_PIXELS / (height * width)))
        used = [not box.is_empty for box in boxes]
        if any(used):
            footprint = max(float(np.median(coverage.footprints()[used])), 1.0)
            scale = min(scale, math.sqrt(self.IMAGE_PIXELS / footprint))
        shape = tuple(max(1, math.floor(side * scale + 0.5)) for side in (height, width))
        step = width / shape[1], height / shape[0]
        seams = Seams(np.zeros(shape, np.uint16), step)

        def draw(number: int) -> CanvasLayer | None:
            area = boxes[number]
            if area.is_empty:
                return None
            box = Box(
                max(0, int((area.top + 1) / step[1]) - 1),
                min(shape[0] - 1, math.ceil((area.bottom + 1) / step[1])),
                max(0, int((area.left + 1) / step[0]) - 1),
                min(shape[1] - 1, math.ceil((area.right + 1) / step[0])),
            )
            x = (np.arange(box.left, box.right + 1) + 0.5) * step[0] - 0.5
            y = (np.arange(box.top, box.bottom + 1) + 0.5) * step[1] - 0.5
            image, to_unit = images[number], 1 / 255
            if scale < 0.75:  # reduce the image first to avoid aliasing
                size = (max(2, math.floor(side * scale + 0.5)) for side in image.shape[:2])
                image, to_unit = ImageResizer.reduce_smoothly(image, *size), 1
            return CanvasLayer.draw(
                image, canvas, number, box, x, y, gains[number], to_unit, extends=True
            )

        layers = Runtime.map(draw, range(len(images)))
        if self._uses_blocks:
            self._find_block_gains(layers, seams)
        self._cut(layers, seams)
        return seams

    def _find_block_gains(self, layers: Sequence[CanvasLayer | None], seams: Seams) -> None:
        """Make the blocks of the images equally bright.

        Args:
            layers: Images on the reduced canvas, None for those that are not on it; their colors
                are changed in place.
            seams: Receives the block gains.
        """
        side = SeamKernels.BLOCK
        shape = -(-seams.labels.shape[0] // side), -(-seams.labels.shape[1] // side)
        blocks = math.prod(shape)
        seams.block_step = side * seams.step[0], side * seams.step[1]

        def compare(first: int) -> list[np.ndarray]:
            """Rows: both unknowns, number of pixels and both mean values."""
            result = []
            for second, other, common in CanvasLayer.pairs(layers, first):
                layer = layers[first]
                assert layer is not None
                found = SeamKernels.compare_blocks(
                    layer.colors, layer.mask, layer.box, other.colors, other.mask, other.box,
                    common, shape[1],
                )  # fmt: skip
                ends = np.column_stack(
                    [first * blocks + found[:, 0], second * blocks + found[:, 0]]
                )
                result.append(np.column_stack([ends, found[:, 1:]]))
            return result

        parts = [part for list_ in Runtime.map(compare, range(len(layers))) for part in list_]
        solution = np.ones(len(layers) * blocks)
        terms = np.concatenate(parts) if parts else np.zeros((0, 5))
        if len(terms) > 0:
            self._solve(terms, solution)
        maps = solution.reshape(len(layers), *shape)
        gains = np.ones(maps.shape, np.float32)

        def smooth(number: int) -> None:
            layer = layers[number]
            if layer is None:
                return
            gains[number] = SeamKernels.smooth_gains(
                layer.mask, layer.box.top, layer.box.left, maps[number]
            )
            SeamKernels.apply_gains(layer.colors, layer.box.top, layer.box.left, gains[number])

        Runtime.map(smooth, range(len(layers)))
        seams.block_gains = gains

    def _solve(self, terms: np.ndarray, solution: np.ndarray) -> None:
        """Compute the gains of the blocks with an overlap.

        Args:
            terms: One row per pair of blocks: both unknowns, number of pixels and both mean values.
            solution: Receives the gains; the blocks without an overlap are not changed.
        """
        # Importing SciPy takes a third of a second
        from scipy.sparse import coo_array
        from scipy.sparse.linalg import splu

        used, ends = np.unique(terms[:, :2].astype(np.int64), return_inverse=True)
        p, q = ends.reshape(-1, 2).T
        pixels, first, second = terms[:, 2:].T
        data, prior = pixels / self._sigma_n**2, pixels / self._sigma_g**2
        values = [
            data * first * first + prior,
            data * second * second + prior,
            -data * first * second,
            -data * first * second,
        ]
        rows, columns = np.concatenate([p, q, p, q]), np.concatenate([p, q, q, p])
        count = len(used)
        system = coo_array((np.concatenate(values), (rows, columns)), shape=(count, count))
        right = np.bincount(p, prior, count) + np.bincount(q, prior, count)
        # The matrix is symmetric and positive definite
        solver = splu(
            system.tocsc(),
            permc_spec="MMD_AT_PLUS_A",
            diag_pivot_thresh=0,
            options={"SymmetricMode": True},
        )
        solution[used] = solver.solve(right)

    @staticmethod
    def _cut(layers: Sequence[CanvasLayer | None], seams: Seams) -> None:
        """Place the images from left to right.

        Each one waits only for the earlier images under it, so that the others can be placed at the
        same time; the result is the same.

        Args:
            layers: Images on the reduced canvas, None for those that are not on it.
            seams: Receives the labels.
        """
        order = []
        for number, layer in enumerate(layers):
            if layer is not None:
                middle = layer.box.left + SeamKernels.middle_column(layer.mask)
                order.append((middle, number, layer))
        placed = np.zeros((*seams.labels.shape, 3), np.float32)  # colors of the images so far
        order.sort(key=lambda entry: entry[:2])

        def place(number: int, layer: CanvasLayer, earlier: list[Future[None]]) -> None:
            for other in earlier:
                other.result()
            SeamKernels.place(
                layer.colors, layer.mask, seams.labels, placed,
                layer.box.top, layer.box.left, number + 1,
            )  # fmt: skip

        # An image starts after all earlier ones have started, so they never wait in a circle
        jobs: list[tuple[Box, Future[None]]] = []
        with ThreadPoolExecutor(Runtime.threads()) as threads:
            for _, number, layer in order:
                earlier = [job for box, job in jobs if not box.common(layer.box).is_empty]
                jobs.append((layer.box, threads.submit(place, number, layer, earlier)))
        for _, job in jobs:
            job.result()
