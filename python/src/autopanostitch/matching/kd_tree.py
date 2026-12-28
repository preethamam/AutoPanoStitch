"""Approximate search with a tree."""

from __future__ import annotations

import numpy as np
from numba import prange

from autopanostitch.utils.kernels import Jit, Kernels

from .neighbors import NearestPair


class KdTreeKernels(Kernels):
    """Construction and search. Column 0 of the nodes is the split dimension, -1 in a bucket.

    Columns 1 and 2 are the two children, or the first row of the bucket in the order of the
    tree and the number of its rows.
    """

    BUCKET = 8
    CHECKS = 200  # as in Lowe's paper

    @Jit.serial
    def widest_dimension(points, rows):
        """Find the dimension with the largest variance of up to 100 rows.

        Args:
            points: All rows (float32 array, points x dimensions).
            rows: Indices of the rows of a node (int array).

        Returns:
            Dimension (int).
        """
        samples = min(rows.size, 100)
        step = rows.size // samples
        length = points.shape[1]
        total, squares = np.zeros(length, np.float32), np.zeros(length, np.float32)
        for k in range(samples):
            for d in range(length):
                value = points[rows[k * step], d]
                total[d] += value
                squares[d] += value * value
        return np.argmax(squares - total * total / np.float32(samples))

    @Jit.serial
    def build(points):
        """Build the tree by splitting at medians.

        Args:
            points: Rows (float32 array, points x dimensions).

        Returns:
            Order of the rows in the tree (int array), nodes (int array, nodes x 3), and value at
            which each node splits (float32 array, nodes).
        """
        count = points.shape[0]
        order = np.arange(count)
        most = 4 * (count // KdTreeKernels.BUCKET + 1)
        nodes = np.empty((most, 3), np.int64)
        split = np.zeros(most, np.float32)
        waiting = [(0, 0, count)]
        used = 1
        while len(waiting) > 0:
            node, first, last = waiting.pop()
            if last - first <= KdTreeKernels.BUCKET:
                nodes[node, 0], nodes[node, 1], nodes[node, 2] = -1, first, last - first
                continue
            rows = order[first:last]
            dimension = KdTreeKernels.widest_dimension(points, rows)
            values = np.empty(rows.size, np.float32)
            for k in range(rows.size):
                values[k] = points[rows[k], dimension]
            half = rows.size // 2  # split at the median
            position = np.argpartition(values, half)
            split[node] = values[position[half]]
            order[first:last] = rows[position].copy()
            nodes[node, 0], nodes[node, 1], nodes[node, 2] = dimension, used, used + 1
            waiting.append((used, first, first + half))
            waiting.append((used + 1, first + half, last))
            used += 2
        return order, nodes[:used].copy(), split[:used].copy()

    @Jit.serial
    def push(bounds, branches, size, bound, node):
        """Insert into a heap with the smallest bound first.

        Args:
            bounds: Bounds of the entries, changed in place (float32 array).
            branches: Nodes of the entries, changed in place (int array).
            size: Number of entries before the call (int).
            bound: Bound of the new entry (float32).
            node: Node of the new entry (int).
        """
        at = size
        while at > 0 and bounds[(at - 1) // 2] > bound:
            bounds[at], branches[at] = bounds[(at - 1) // 2], branches[(at - 1) // 2]
            at = (at - 1) // 2
        bounds[at], branches[at] = bound, node

    @Jit.serial
    def drop_first(bounds, branches, size):
        """Remove the first entry of a heap.

        Args:
            bounds: Bounds of the entries, changed in place (float32 array).
            branches: Nodes of the entries, changed in place (int array).
            size: Number of entries that remain (int).
        """
        bound, node = bounds[size], branches[size]
        at = 0
        while 2 * at + 1 < size:
            child = 2 * at + 1
            if child + 1 < size and bounds[child + 1] < bounds[child]:
                child += 1
            if bounds[child] >= bound:
                break
            bounds[at], branches[at] = bounds[child], branches[child]
            at = child
        bounds[at], branches[at] = bound, node

    @Jit.vectorized
    def distance(a, b):
        """Compute the squared Euclidean distance.

        Args:
            a: First vector (float32 array).
            b: Second vector (float32 array).

        Returns:
            Squared distance (float32).
        """
        total = np.float32(0)
        for d in range(a.size):
            difference = a[d] - b[d]
            total += difference * difference
        return total

    @Jit.parallel
    def two_nearest(queries, points, order, nodes, split):
        """Search the tree for the two nearest rows of each query.

        Args:
            queries: Queries (float32 array, queries x dimensions).
            points: Rows in the order of the tree (float32 array, points x dimensions).
            order: Original index of each row (int array, points).
            nodes: Nodes of `build` (int array, nodes x 3).
            split: Value at which each node splits (float32 array, nodes).

        Returns:
            Nearest row, its squared distance, and the squared distance of the second nearest row.
        """
        count = queries.shape[0]
        partner = np.zeros(count, np.int32)
        nearest = np.full(count, np.inf, np.float32)
        second = np.full(count, np.inf, np.float32)
        block = 64
        for part in prange((count + block - 1) // block):
            bounds = np.empty(nodes.shape[0] + 1, np.float32)
            branches = np.empty(nodes.shape[0] + 1, np.int64)
            for q in range(part * block, min(part * block + block, count)):
                query = queries[q]
                bounds[0], branches[0] = np.float32(0), 0
                size, checks = 1, 0
                while checks < KdTreeKernels.CHECKS and size > 0:
                    bound, node = bounds[0], branches[0]
                    size -= 1
                    KdTreeKernels.drop_first(bounds, branches, size)
                    if bound >= second[q]:
                        break  # the others are even farther away
                    while nodes[node, 0] >= 0:
                        offset = query[nodes[node, 0]] - split[node]
                        near, far = nodes[node, 1], nodes[node, 2]
                        if offset >= 0:
                            near, far = far, near
                        farther = bound + offset * offset
                        if farther < second[q]:
                            KdTreeKernels.push(bounds, branches, size, farther, far)
                            size += 1
                        node = near
                    first, rows = nodes[node, 1], nodes[node, 2]
                    for k in range(first, first + rows):
                        value = KdTreeKernels.distance(query, points[k])
                        if value < nearest[q]:
                            second[q] = nearest[q]
                            nearest[q], partner[q] = value, order[k]
                        elif value < second[q]:
                            second[q] = value
                    checks += rows
        return partner, nearest, second


class KdTree:
    """Tree that finds the two nearest rows quickly, but not always.

    As in Lowe, "Distinctive Image Features from Scale-Invariant Keypoints" (IJCV 2004), it
    visits the most promising buckets first and stops after 200 rows. An exact search has to
    visit nearly all rows of long descriptors.
    """

    def __init__(self, points: np.ndarray) -> None:
        """Build the tree.

        Args:
            points: Rows (float32), one descriptor each.
        """
        self._order, self._nodes, self._split = KdTreeKernels.build(points)
        self._points = points[self._order]

    def two_nearest(self, queries: np.ndarray) -> NearestPair:
        """Search for the two nearest rows of each query.

        Args:
            queries: Descriptors (float32), one per row.

        Returns:
            Nearest rows with squared distances.
        """
        if len(self._order) == 0:
            infinite = np.full(len(queries), np.inf, np.float32)
            return NearestPair(np.zeros(len(queries), np.int32), infinite, infinite.copy())
        found = KdTreeKernels.two_nearest(
            queries, self._points, self._order, self._nodes, self._split
        )
        return NearestPair(*found)
