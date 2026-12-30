"""Cholesky decomposition of large matrices that consist almost only of zeros."""

from __future__ import annotations

import heapq
from typing import NamedTuple

import numpy as np

from .kernels import Jit, Kernels


class SparseKernels(Kernels):
    """Normal equations of an adjustment, of which only the blocks of linked images are stored.

    The images are eliminated in an order that keeps the number of blocks small. The number of an
    image in this order is its rank. The matrix and its factor have the same blocks, those of the
    lower triangle. The blocks of one image form a panel, a matrix with one column per parameter
    of the image, stored row by row; the block on the diagonal comes first.
    """

    SPARSE_FROM = 100  # number of images from which on the matrix is sparse

    @Jit.serial
    def eliminate(near_starts, near):
        """Choose the order of the images: next is always the one with the fewest neighbors.

        Eliminating an image links all of its neighbors with each other. The first one of several
        images with the same number of neighbors is next.

        Args:
            near_starts: First neighbor of each image in `near`, and the number of neighbors at
                the end (int array, images + 1).
            near: Neighbors of each image, ascending; each link is listed for both images (int
                array).

        Returns:
            Images in the order of elimination (int array), first block of each image and the
            number of blocks at the end (int array, images + 1), and the image of the row of each
            block, starting with the block on the diagonal (int array).
        """
        images = near_starts.size - 1
        linked = [near[near_starts[a] : near_starts[a + 1]].copy() for a in range(images)]
        # An image is in the queue once for each number of neighbors that it had
        queue = [(linked[a].size, a) for a in range(images)]
        heapq.heapify(queue)
        is_done = np.zeros(images, np.bool_)
        order, starts = np.empty(images, np.int64), np.zeros(images + 1, np.int64)
        rows, merged = np.empty(16 * images + 16, np.int64), np.empty(images, near.dtype)
        none = np.empty(0, near.dtype)
        k = 0
        while k < images:
            count, best = heapq.heappop(queue)
            if is_done[best] or linked[best].size != count:
                continue
            is_done[best] = True
            own = linked[best]
            linked[best] = none
            at = starts[k]
            if at + count + 1 > rows.size:
                larger = np.empty(2 * rows.size + images, np.int64)
                larger[:at] = rows[:at]
                rows = larger
            order[k], rows[at] = best, best
            starts[k + 1] = at + count + 1
            for p in range(count):
                a = own[p]
                rows[at + 1 + p] = a
                # Merge both sorted lists, without the two images themselves
                other = linked[a]
                x = y = n = 0
                while x < own.size or y < other.size:
                    if y == other.size or (x < own.size and own[x] <= other[y]):
                        b = own[x]
                        y += y < other.size and other[y] == b
                        x += 1
                    else:
                        b = other[y]
                        y += 1
                    if b not in (a, best):
                        merged[n] = b
                        n += 1
                linked[a] = merged[:n].copy()
                if n != other.size:
                    heapq.heappush(queue, (n, np.int64(a)))
            k += 1
        return order, starts, rows[: starts[images]].copy()

    @Jit.serial
    def add(values, layout, a, b, system, at_a, at_b):
        """Add the block of two images; a block above the diagonal is ignored.

        Args:
            values: Entries of the matrix, changed in place (float array).
            layout: Places of the blocks (BlockLayout).
            a: Index of the image of the rows (int).
            b: Index of the image of the columns (int).
            system: Matrix that contains the block (float array, 2D).
            at_a: First row of the block (int).
            at_b: First column of the block (int).
        """
        row, column = layout.rank[a], layout.rank[b]
        if row < column:
            return
        low, high = layout.starts[column], layout.starts[column + 1] - 1
        while low < high:
            middle = (low + high) // 2
            if layout.rows[middle] < row:
                low = middle + 1
            else:
                high = middle
        width = layout.width[column]
        start = layout.panels[column] + layout.row_at[low] * width
        for r in range(layout.width[row]):
            for c in range(width):
                values[start + r * width + c] += system[at_a + r, at_b + c]

    @Jit.serial
    def solve(values, layout, damping, right):
        """Solve the damped system by Cholesky decomposition.

        Args:
            values: Entries of the matrix; the factor replaces them (float array).
            layout: Places of the blocks (BlockLayout).
            damping: Values that are added to the diagonal (float array, parameters).
            right: Right side; the solution replaces it (float array, parameters).

        Returns:
            False if the damped matrix is not positive definite.
        """
        images = layout.width.size
        for k in range(images):
            start, first = layout.panels[k], layout.first[k]
            for c in range(layout.width[k]):
                values[start + c * layout.width[k] + c] += damping[first + c]
        most = 0
        for k in range(images):
            most = max(most, layout.panels[k + 1] - layout.panels[k])
        turned = np.empty(most)
        for k in range(images):
            if not SparseKernels.factor_panel(values, layout.panels[k], layout.panels[k + 1],
                                              layout.width[k]):  # fmt: skip
                return False
            SparseKernels.update(values, layout, k, turned)
        SparseKernels.substitute(values, layout, right)
        return True

    @Jit.serial
    def factor_panel(values, start, end, width):
        """Decompose the panel of one image.

        Args:
            values: Entries of the matrix, changed in place (float array).
            start: First entry of the panel (int).
            end: Entry after the last one of the panel (int).
            width: Number of columns of the panel (int).

        Returns:
            False if the matrix is not positive definite.
        """
        for r in range((end - start) // width):
            row = start + r * width
            for c in range(min(r + 1, width)):
                pivot_row = start + c * width
                total = values[row + c]
                for p in range(c):
                    total -= values[row + p] * values[pivot_row + p]
                if r == c:
                    if not total > 0:
                        return False
                    values[row + c] = np.sqrt(total)
                else:
                    values[row + c] = total / values[pivot_row + c]
        return True

    @Jit.serial
    def update(values, layout, k, turned):
        """Subtract the products of the blocks of one panel from the panels of its neighbors.

        Args:
            values: Entries of the matrix, changed in place (float array).
            layout: Places of the blocks (BlockLayout).
            k: Rank of the image (int).
            turned: Memory for the transposed panel (float array).
        """
        start, width = layout.panels[k], layout.width[k]
        height = (layout.panels[k + 1] - start) // width
        for r in range(height):
            for c in range(width):
                turned[c * height + r] = values[start + r * width + c]
        for b in range(layout.starts[k] + 1, layout.starts[k + 1]):
            column = layout.rows[b]
            wide = layout.width[column]
            target = layout.starts[column]
            for a in range(b, layout.starts[k + 1]):
                while layout.rows[target] != layout.rows[a]:
                    target += 1
                to = layout.panels[column] + layout.row_at[target] * wide
                for r in range(layout.width[layout.rows[a]]):
                    row = start + (layout.row_at[a] + r) * width
                    for p in range(width):
                        factor = values[row + p]
                        source = p * height + layout.row_at[b]
                        for c in range(wide):
                            values[to + r * wide + c] -= factor * turned[source + c]

    @Jit.serial
    def substitute(values, layout, right):
        """Solve the two triangular systems of the factor.

        Args:
            values: Entries of the factor (float array).
            layout: Places of the blocks (BlockLayout).
            right: Right side; the solution replaces it (float array, parameters).
        """
        images = layout.width.size
        for k in range(images):
            start, width, first = layout.panels[k], layout.width[k], layout.first[k]
            for e in range(layout.starts[k], layout.starts[k + 1]):
                is_diagonal = e == layout.starts[k]
                to = layout.first[layout.rows[e]]
                for r in range(layout.width[layout.rows[e]]):
                    row = start + (layout.row_at[e] + r) * width
                    for c in range(r if is_diagonal else width):
                        right[to + r] -= values[row + c] * right[first + c]
                    if is_diagonal:
                        right[to + r] /= values[row + r]
        for k in range(images - 1, -1, -1):
            start, width, first = layout.panels[k], layout.width[k], layout.first[k]
            for e in range(layout.starts[k] + 1, layout.starts[k + 1]):
                other = layout.first[layout.rows[e]]
                for r in range(layout.width[layout.rows[e]]):
                    row = start + (layout.row_at[e] + r) * width
                    for c in range(width):
                        right[first + c] -= values[row + c] * right[other + r]
            for r in range(width - 1, -1, -1):
                right[first + r] /= values[start + r * width + r]
                for c in range(r):
                    right[first + c] -= values[start + r * width + c] * right[first + r]


class BlockLayout(NamedTuple):
    """Places of the blocks of a sparse matrix; without blocks, a full matrix is used.

    A full matrix is faster for few images. For a thousand images, it has about a hundred times
    more entries than the blocks of the linked images.
    """

    #: Rank of each image in the order of elimination, -1 if it has no parameters.
    rank: np.ndarray
    #: Number of parameters of each rank.
    width: np.ndarray
    #: First parameter of each rank.
    first: np.ndarray
    #: First block of each rank, and the number of blocks at the end.
    starts: np.ndarray
    #: Rank of the image of the rows of each block, ascending within a panel.
    rows: np.ndarray
    #: First row of each block within its panel.
    row_at: np.ndarray
    #: First entry of each panel, and the number of entries at the end.
    panels: np.ndarray

    @staticmethod
    def full() -> BlockLayout:
        """Return the layout that stands for a full matrix."""
        return BlockLayout(*(np.zeros(0, np.int64) for _ in range(7)))

    @staticmethod
    def create(pairs: np.ndarray, first: np.ndarray, width: np.ndarray) -> BlockLayout:
        """Find the blocks of the linked images and those that the decomposition adds.

        Args:
            pairs: Linked images (links x 2).
            first: First parameter of each image, -1 if it has none.
            width: Number of parameters of each image.

        Returns:
            Places of the blocks.
        """
        used = np.flatnonzero(first >= 0)
        place = np.full(len(first), -1, np.int64)
        place[used] = np.arange(len(used))
        a, b = place[pairs[(first[pairs] >= 0).all(axis=1)]].T
        # Each link once for both of its images, sorted
        a, b = a[a != b], b[a != b]
        both = np.unique(np.concatenate([a * len(used) + b, b * len(used) + a]))
        near_starts = np.searchsorted(both, np.arange(len(used) + 1) * len(used))
        near = both % max(1, len(used))
        order, starts, images = SparseKernels.eliminate(near_starts.astype(np.int64), near)
        rank = np.empty(len(used), np.int64)
        rank[order] = np.arange(len(used))
        # The blocks of each panel, sorted by their ranks
        columns = np.repeat(np.arange(len(used)), np.diff(starts))
        rows = rank[images]
        rows = rows[np.lexsort((rows, columns))]
        widths = width[used][order].astype(np.int64)
        heights = np.concatenate([[0], np.cumsum(widths[rows])])
        panel_heights = heights[starts[1:]] - heights[starts[:-1]]
        ranks = np.full(len(first), -1, np.int64)
        ranks[used] = rank
        return BlockLayout(
            ranks,
            widths,
            first[used][order].astype(np.int64),
            starts,
            rows,
            heights[:-1] - heights[starts[:-1]][columns],
            np.concatenate([[0], np.cumsum(panel_heights * widths)]),
        )
