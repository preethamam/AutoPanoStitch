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
        """The largest variance of up to 100 rows."""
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
        """Insert into a heap with the smallest bound first."""
        at = size
        while at > 0 and bounds[(at - 1) // 2] > bound:
            bounds[at], branches[at] = bounds[(at - 1) // 2], branches[(at - 1) // 2]
            at = (at - 1) // 2
        bounds[at], branches[at] = bound, node

    @Jit.serial
    def drop_first(bounds, branches, size):
        """Remove the first entry of a heap; `size` is the number of entries that remain."""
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
        total = np.float32(0)
        for d in range(a.size):
            difference = a[d] - b[d]
            total += difference * difference
        return total

    @Jit.parallel
    def two_nearest(queries, points, order, nodes, split):
        """`points` are the rows in the order of the tree."""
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
        self._order, self._nodes, self._split = KdTreeKernels.build(points)
        self._points = points[self._order]

    def two_nearest(self, queries: np.ndarray) -> NearestPair:
        """The two nearest rows found for each query, squared distances."""
        if len(self._order) == 0:
            infinite = np.full(len(queries), np.inf, np.float32)
            return NearestPair(np.zeros(len(queries), np.int32), infinite, infinite.copy())
        found = KdTreeKernels.two_nearest(
            queries, self._points, self._order, self._nodes, self._split
        )
        return NearestPair(*found)
