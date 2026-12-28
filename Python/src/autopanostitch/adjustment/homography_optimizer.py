"""Adjustment of the homographies of a flat scene."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from numba import prange

from autopanostitch.rendering.camera import Size
from autopanostitch.settings.settings import AdjustmentSettings
from autopanostitch.utils.algebra import Algebra, LinearKernels
from autopanostitch.utils.kernels import Jit, Kernels
from autopanostitch.utils.random_stream import RandomStream

from .linked_points import LinkedPoints
from .motion_model import MotionModel


class HomographyKernels(Kernels):
    """Levenberg-Marquardt method for homographies.

    The points of all links are x, y in image i and x, y in image j; each of the four is one
    row. The basis of the motion model has one matrix per parameter.
    """

    FIRST_LAMBDA = 1e-3
    TOLERANCE = 1e-6  # smallest relative decrease of the cost
    LARGEST_LAMBDA = 1e10

    @Jit.serial
    def normalized(matrix):
        return matrix / matrix[2, 2] if abs(matrix[2, 2]) > 2.0**-52 else matrix.copy()

    @Jit.vectorized
    def cost_of_link(points, h, huber):
        cost, squares = 0.0, 0.0
        h00, h01, h02 = h[0, 0], h[0, 1], h[0, 2]
        h10, h11, h12 = h[1, 0], h[1, 1], h[1, 2]
        h20, h21, h22 = h[2, 0], h[2, 1], h[2, 2]
        for k in range(points.shape[1]):
            u, v = points[2, k], points[3, k]
            inverse = 1 / (h20 * u + h21 * v + h22)
            x = points[0, k] - (h00 * u + h01 * v + h02) * inverse
            y = points[1, k] - (h10 * u + h11 * v + h12) * inverse
            square = x * x + y * y
            error = np.sqrt(square)
            squares += square
            cost += 2 * huber * error - huber * huber if error >= huber else square
        return cost, squares

    @Jit.parallel
    def cost(points, limits, pairs, to_seed, huber):
        """Huber cost and sum of squares."""
        costs = np.empty((pairs.shape[0], 2))
        for p in prange(pairs.shape[0]):
            h = Algebra.product(Algebra.inverse(to_seed[pairs[p, 0]]), to_seed[pairs[p, 1]])
            costs[p, 0], costs[p, 1] = HomographyKernels.cost_of_link(
                points[:, limits[p] : limits[p + 1]], h, huber
            )
        return np.sum(costs[:, 0]), np.sum(costs[:, 1])

    @Jit.serial
    def linearize_link(points, h, basis, huber, block):
        """Normal equations of one link, with the gradient in the last column."""
        count = basis.shape[0]
        # Change of the mapped point for a change of image i (after h) and image j (before h)
        change = np.empty((2 * count, 3, 3))
        for n in range(count):
            change[n] = -Algebra.product(basis[n], h)
            change[count + n] = Algebra.product(h, basis[n])
        dx, dy = np.empty(2 * count + 1), np.empty(2 * count + 1)
        block[:] = 0
        for k in range(points.shape[1]):
            u, v = points[2, k], points[3, k]
            inverse = 1 / (h[2, 0] * u + h[2, 1] * v + h[2, 2])
            x = (h[0, 0] * u + h[0, 1] * v + h[0, 2]) * inverse
            y = (h[1, 0] * u + h[1, 1] * v + h[1, 2]) * inverse
            error_x, error_y = points[0, k] - x, points[1, k] - y
            error = np.sqrt(error_x * error_x + error_y * error_y)
            weight = huber / error if error >= huber else 1.0
            for n in range(2 * count):
                c = change[n]
                depth = c[2, 0] * u + c[2, 1] * v + c[2, 2]
                dx[n] = (x * depth - (c[0, 0] * u + c[0, 1] * v + c[0, 2])) * inverse
                dy[n] = (y * depth - (c[1, 0] * u + c[1, 1] * v + c[1, 2])) * inverse
            dx[2 * count], dy[2 * count] = error_x, error_y
            for r in range(2 * count):
                wx, wy = weight * dx[r], weight * dy[r]
                for c in range(2 * count + 1):
                    block[r, c] += wx * dx[c] + wy * dy[c]

    @Jit.parallel
    def linearize(points, limits, pairs, to_seed, column, basis, huber, normal, gradient):
        """Normal equations; `column` is the first parameter of each image, -1: fixed."""
        count = basis.shape[0]
        blocks = np.empty((pairs.shape[0], 2 * count, 2 * count + 1))
        for p in prange(pairs.shape[0]):
            h = Algebra.product(Algebra.inverse(to_seed[pairs[p, 0]]), to_seed[pairs[p, 1]])
            HomographyKernels.linearize_link(
                points[:, limits[p] : limits[p + 1]], h, basis, huber, blocks[p]
            )
        HomographyKernels.assemble(blocks, pairs, column, count, normal, gradient)

    @Jit.serial
    def assemble(blocks, pairs, column, count, normal, gradient):
        normal[:] = 0
        gradient[:] = 0
        for p in range(pairs.shape[0]):
            for a in range(2):
                at_a = column[pairs[p, a]]
                if at_a < 0:
                    continue
                for r in range(count):
                    gradient[at_a + r] += blocks[p, a * count + r, 2 * count]
                for b in range(2):
                    at_b = column[pairs[p, b]]
                    if at_b < 0:
                        continue
                    for r in range(count):
                        for c in range(count):
                            normal[at_a + r, at_b + c] += blocks[p, a * count + r, b * count + c]

    @Jit.serial
    def optimize(points, limits, pairs, to_seed, column, basis, huber, max_iterations):
        """Change `to_seed`; returns the number of iterations."""
        count, images = basis.shape[0], column.size
        parameters = count * np.count_nonzero(column >= 0)
        if parameters == 0 or pairs.shape[0] == 0:
            return 0
        normal, gradient = np.empty((parameters, parameters)), np.empty(parameters)
        damping = HomographyKernels.FIRST_LAMBDA
        cost = HomographyKernels.cost(points, limits, pairs, to_seed, huber)[0]
        for iteration in range(1, max_iterations + 1):
            HomographyKernels.linearize(
                points, limits, pairs, to_seed, column, basis, huber, normal, gradient
            )
            while True:
                system, step = normal.copy(), -gradient
                for k in range(parameters):
                    system[k, k] += damping
                following = np.inf
                trial = to_seed.copy()
                if LinearKernels.solve(system, step):
                    for image in range(images):
                        if column[image] < 0:
                            continue
                        change = np.eye(3)
                        for n in range(count):
                            change += step[column[image] + n] * basis[n]
                        trial[image] = HomographyKernels.normalized(
                            Algebra.product(to_seed[image], change)
                        )
                    following = HomographyKernels.cost(points, limits, pairs, trial, huber)[0]
                if following < cost:
                    break
                damping *= 10
                if damping > HomographyKernels.LARGEST_LAMBDA:
                    return iteration
            decrease = (cost - following) / max(cost, 2.0**-52)
            to_seed[:] = trial
            cost = following
            damping = max(damping / 10, 1e-12)
            if decrease < HomographyKernels.TOLERANCE:
                return iteration
        return max_iterations


@dataclass
class FlatFit:
    """Homographies of one motion model."""

    #: Homography from each image to the seed image.
    to_seed: list[np.ndarray]
    cost: float = 0
    #: Root mean square error in pixels.
    rmse_start: float = 0
    rmse: float = 0
    iterations: int = 0
    #: Matched points.
    observations: int = 0
    #: Images that are linked to the seed.
    images: int = 1


class HomographyOptimizer:
    """Adjusts the homographies of a flat scene together."""

    def __init__(self, model: MotionModel, settings: AdjustmentSettings) -> None:
        self._model = model
        self._huber = float(settings.huber_sigma)
        self._max_matches = settings.max_matches
        self._max_iterations = settings.max_iterations

    def refine(
        self,
        links: Sequence[LinkedPoints],
        sizes: Sequence[Size],
        seed: int,
        start: Sequence[np.ndarray],
    ) -> FlatFit:
        """Adjust the homographies to the image `seed`."""
        # Expressed so that the homography of the seed is the identity
        back = np.linalg.inv(start[seed])
        to_seed = np.stack([HomographyKernels.normalized(back @ matrix) for matrix in start])
        to_seed[seed] = np.eye(3)
        links = [self._limited(link) for link in links if len(link) > 0]
        if not links:
            return FlatFit(list(to_seed))
        side = float(np.median([max(size) for size in sizes]))
        basis = self._model.basis(math.pi / 16, side)
        order = self._adding_order(links, len(sizes), seed)
        self._chain(links, order, to_seed)

        # All linked images together; the seed stays
        column = np.full(len(sizes), -1, np.int64)
        moving = sorted(set(order) - {seed})
        column[moving] = len(basis) * np.arange(len(moving))
        # A link connects two placed images or none, because matches connect both ways
        data = self._data([link for link in links if link.i in order])
        everything = self._data(links)
        observations = sum(map(len, links))
        squares = HomographyKernels.cost(*everything, to_seed, self._huber)[1]
        iterations = HomographyKernels.optimize(
            *data, to_seed, column, basis, self._huber, self._max_iterations
        )
        cost, squares_after = HomographyKernels.cost(*everything, to_seed, self._huber)
        return FlatFit(
            [HomographyKernels.normalized(matrix) for matrix in to_seed],
            float(cost),
            math.sqrt(squares / observations),
            math.sqrt(squares_after / observations),
            int(iterations),
            observations,
            len(order),
        )

    def _limited(self, link: LinkedPoints) -> LinkedPoints:
        """At most `max_matches` random matches, the same in every run."""
        if len(link) <= self._max_matches:
            return link
        kept = max(1, int(self._max_matches))
        chosen = RandomStream.for_pair(1, link.i, link.j).permutation(len(link), kept)
        return replace(link, points_i=link.points_i[chosen], points_j=link.points_j[chosen])

    @staticmethod
    def _data(links: Sequence[LinkedPoints]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Points, their limits and the image pairs for the compiled code."""
        parts = [np.concatenate([link.points_i, link.points_j], axis=1) for link in links]
        limits = np.concatenate([[0], np.cumsum([len(link) for link in links])])
        pairs = np.array([(link.i, link.j) for link in links], np.int64)
        return np.ascontiguousarray(np.concatenate(parts).T), limits, pairs

    @staticmethod
    def _adding_order(links: Sequence[LinkedPoints], images: int, seed: int) -> list[int]:
        """Seed first, then always the image with the most matches to those before it."""
        counts = LinkedPoints.match_counts(links, images)
        order = [seed]
        while True:
            score = counts[order].sum(axis=0)
            score[order] = 0
            best = int(score.argmax())
            if score[best] == 0:
                return order
            order.append(best)

    def _chain(
        self, links: Sequence[LinkedPoints], order: Sequence[int], to_seed: np.ndarray
    ) -> None:
        """Start values of the simple motions.

        They are a chain of their own fits instead of the measured homographies.
        """
        placed = {order[0]}
        for image in order[1:]:
            near = [
                link
                for link in links
                if (link.i == image and link.j in placed) or (link.j == image and link.i in placed)
            ]
            strongest = max(near, key=len)
            placed.add(image)
            is_first = strongest.i == image
            points = strongest.points_i, strongest.points_j
            fit = self._model.fit(*(points if is_first else points[::-1]))
            if fit is not None:
                to_seed[image] = to_seed[strongest.j if is_first else strongest.i] @ fit
