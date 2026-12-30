"""Adjustment of rotating cameras."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numba import prange

from autopanostitch.rendering.camera import Camera
from autopanostitch.settings.settings import AdjustmentSettings
from autopanostitch.utils.algebra import Algebra, LinearKernels
from autopanostitch.utils.kernels import Jit, Kernels, Runtime
from autopanostitch.utils.sparse_cholesky import BlockLayout, SparseKernels

from .linked_points import LinkedPoints


class CameraKernels(Kernels):
    """Levenberg-Marquardt method for rotations and focal lengths.

    A direction is the list of matches of one link as seen from one of the two images: its
    observer, in which the error is measured, its source, and the range of its points. A point
    is x, y in the observer and x, y in the source; each of the four is one row.
    """

    TOLERANCE = 1e-3  # smallest relative decrease of the cost

    @Jit.vectorized
    def add_errors(points, m, turn, fo, cx, cy, huber, products):
        """Sum up the errors and their derivatives over the points of one direction.

        Args:
            points: Points of the direction, one row per coordinate (float array, 4 x points).
            m: Matrix from pixels of the source to rays of the observer (float array, 3 x 3).
            turn: Rotation from the source to the observer (float array, 3 x 3).
            fo: Focal length of the observer in pixels (float).
            cx: Column of the principal point of the observer (float).
            cy: Row of the principal point of the observer (float).
            huber: Error in pixels at which the Huber cost becomes linear (float).
            products: Receives the weighted products of the five derivatives, with the products with
                the errors in the last column (float array, 5 x 6).

        Returns:
            Huber cost, sum of the squared errors, and number of points behind the observer.
        """
        m00, m01, m02 = m[0, 0], m[0, 1], m[0, 2]
        m10, m11, m12 = m[1, 0], m[1, 1], m[1, 2]
        m20, m21, m22 = m[2, 0], m[2, 1], m[2, 2]
        t0, t1, t2 = turn[0, 2], turn[1, 2], turn[2, 2]
        observed_x, observed_y, source_x, source_y = points[0], points[1], points[2], points[3]
        s00 = s01 = s11 = s02 = s12 = s22 = s03 = s13 = s23 = s33 = 0.0
        s04 = s14 = s24 = s34 = s44 = g0 = g1 = g2 = g3 = g4 = 0.0
        cost = squares = behind = 0.0
        for k in range(points.shape[1]):
            u, v = source_x[k], source_y[k]
            # Ray in the observing camera, divided by its depth: [x y 1]
            depth = m20 * u + m21 * v + m22
            inverse = 1 / depth
            x = (m00 * u + m01 * v + m02) * inverse
            y = (m10 * u + m11 * v + m12) * inverse
            ex = observed_x[k] - (fo * x + cx)
            ey = observed_y[k] - (fo * y + cy)
            square = ex * ex + ey * ey
            error = np.sqrt(square)
            is_far = error >= huber
            cost += 2 * huber * error - huber * huber if is_far else square
            weight = huber / error if is_far else 1.0
            squares += square
            behind += 1.0 if depth <= 0 else 0.0
            # Five derivatives per match give all eight parameters of a direction:
            #   0-2: rotation of the observer, divided by -fo
            #   3:   focal length of the observer, divided by -1
            #   4:   focal length of the source, divided by -fo / fs
            # A turn e of the source moves the ray q by -(turn * e) x q, so its derivatives
            # are the columns 0-2 times fo * turn
            a0, a1, a2, a3, a4 = -x * y, 1 + x * x, -y, x, (t0 - x * t2) * inverse
            b0, b1, b2, b3, b4 = -1 - y * y, x * y, x, y, (t1 - y * t2) * inverse
            wa, wb = weight * a0, weight * b0
            s00 += wa * a0 + wb * b0
            s01 += wa * a1 + wb * b1
            s02 += wa * a2 + wb * b2
            s03 += wa * a3 + wb * b3
            s04 += wa * a4 + wb * b4
            g0 += wa * ex + wb * ey
            wa, wb = weight * a1, weight * b1
            s11 += wa * a1 + wb * b1
            s12 += wa * a2 + wb * b2
            s13 += wa * a3 + wb * b3
            s14 += wa * a4 + wb * b4
            g1 += wa * ex + wb * ey
            wa, wb = weight * a2, weight * b2
            s22 += wa * a2 + wb * b2
            s23 += wa * a3 + wb * b3
            s24 += wa * a4 + wb * b4
            g2 += wa * ex + wb * ey
            wa, wb = weight * a3, weight * b3
            s33 += wa * a3 + wb * b3
            s34 += wa * a4 + wb * b4
            g3 += wa * ex + wb * ey
            wa, wb = weight * a4, weight * b4
            s44 += wa * a4 + wb * b4
            g4 += wa * ex + wb * ey
        n = products
        n[0, 0], n[0, 1], n[0, 2], n[0, 3], n[0, 4], n[0, 5] = s00, s01, s02, s03, s04, g0
        n[1, 0], n[1, 1], n[1, 2], n[1, 3], n[1, 4], n[1, 5] = s01, s11, s12, s13, s14, g1
        n[2, 0], n[2, 1], n[2, 2], n[2, 3], n[2, 4], n[2, 5] = s02, s12, s22, s23, s24, g2
        n[3, 0], n[3, 1], n[3, 2], n[3, 3], n[3, 4], n[3, 5] = s03, s13, s23, s33, s34, g3
        n[4, 0], n[4, 1], n[4, 2], n[4, 3], n[4, 4], n[4, 5] = s04, s14, s24, s34, s44, g4
        return cost, squares, behind

    @Jit.serial
    def sum_up(points, observer, source, rotation, focal, centers, huber, system, sums):
        """Compute the normal equations of one direction.

        The parameters are the rotation and f of the observer, then the rotation and f of the
        source.

        Args:
            points: Points of the direction, one row per coordinate (float array, 4 x points).
            observer: Index of the camera in which the error is measured (int).
            source: Index of the other camera (int).
            rotation: Rotations of all cameras (float array, cameras x 3 x 3).
            focal: Focal lengths of all cameras in pixels (float array).
            centers: Principal points of all cameras as x, y (float array, cameras x 2).
            huber: Error in pixels at which the Huber cost becomes linear (float).
            system: Receives the matrix, with the gradient in the last column (float array, 8 x 9).
            sums: Receives the Huber cost, the sum of the squared errors and the number of points
                behind the observer (float array, 3).
        """
        fo, fs = focal[observer], focal[source]
        turn = Algebra.product(rotation[observer], rotation[source].T)
        m = turn.copy()
        for r in range(3):
            m[r, 0] /= fs
            m[r, 1] /= fs
            m[r, 2] -= m[r, 0] * centers[source, 0] + m[r, 1] * centers[source, 1]
        products = np.empty((5, 6))
        sums[0], sums[1], sums[2] = CameraKernels.add_errors(
            points, m, turn, fo, centers[observer, 0], centers[observer, 1], huber, products
        )
        chain = np.zeros((8, 5))
        for r in range(3):
            chain[r, r] = -fo
            for c in range(3):
                chain[4 + c, r] = fo * turn[r, c]
        chain[3, 3] = -1
        chain[7, 4] = -fo / fs
        half = np.zeros((8, 6))
        for r in range(8):
            for k in range(5):
                if chain[r, k] != 0:
                    for c in range(6):
                        half[r, c] += chain[r, k] * products[k, c]
            system[r, 8] = half[r, 5]
        for r in range(8):
            for c in range(8):
                total = 0.0
                for k in range(5):
                    total += half[r, k] * chain[c, k]
                system[r, c] = total

    @Jit.parallel
    def sum_up_parallel(points, limits, pairs, rotation, focal, centers, huber, systems, sums):
        """Compute the normal equations of all directions on all threads.

        Args:
            points: Points of all directions, one row per coordinate (float array, 4 x points).
            limits: First point of each direction and the one after its last (int array, directions
                x 2).
            pairs: Observer and source of each direction (int array, directions x 2).
            rotation: Rotations of all cameras (float array, cameras x 3 x 3).
            focal: Focal lengths of all cameras in pixels (float array).
            centers: Principal points of all cameras as x, y (float array, cameras x 2).
            huber: Error in pixels at which the Huber cost becomes linear (float).
            systems: Receives the systems of `sum_up` (float array, directions x 8 x 9).
            sums: Receives the sums of `sum_up` (float array, directions x 3).
        """
        for d in prange(pairs.shape[0]):
            CameraKernels.sum_up(
                points[:, limits[d, 0] : limits[d, 1]],
                pairs[d, 0], pairs[d, 1], rotation, focal, centers, huber, systems[d], sums[d],
            )  # fmt: skip

    @Jit.serial
    def sum_up_serial(points, limits, pairs, rotation, focal, centers, huber, systems, sums):
        """Compute the normal equations of all directions in one thread.

        Args:
            points: Points of all directions, one row per coordinate (float array, 4 x points).
            limits: First point of each direction and the one after its last (int array, directions
                x 2).
            pairs: Observer and source of each direction (int array, directions x 2).
            rotation: Rotations of all cameras (float array, cameras x 3 x 3).
            focal: Focal lengths of all cameras in pixels (float array).
            centers: Principal points of all cameras as x, y (float array, cameras x 2).
            huber: Error in pixels at which the Huber cost becomes linear (float).
            systems: Receives the systems of `sum_up` (float array, directions x 8 x 9).
            sums: Receives the sums of `sum_up` (float array, directions x 3).
        """
        for d in range(pairs.shape[0]):
            CameraKernels.sum_up(
                points[:, limits[d, 0] : limits[d, 1]],
                pairs[d, 0], pairs[d, 1], rotation, focal, centers, huber, systems[d], sums[d],
            )  # fmt: skip

    @Jit.serial
    def assemble(pairs, systems, first, seed, layout, normal, values, gradient):
        """Add the systems of all directions in a fixed order.

        The result is the same with any number of threads.

        Args:
            pairs: Observer and source of each direction (int array, directions x 2).
            systems: Systems of `sum_up` (float array, directions x 8 x 9).
            first: First parameter of each camera, -1 if it is not used (int array).
            seed: Index of the camera whose rotation is fixed (int).
            layout: Places of the blocks of a sparse matrix (BlockLayout).
            normal: Receives a full matrix (float array, parameters x parameters).
            values: Receives the entries of a sparse matrix (float array).
            gradient: Receives the gradient (float array, parameters).
        """
        normal[:] = 0
        values[:] = 0
        gradient[:] = 0
        for d in range(pairs.shape[0]):
            for a in range(2):
                fixed_a = 3 if pairs[d, a] == seed else 0  # the seed has only f
                at_a = first[pairs[d, a]] - fixed_a
                for r in range(fixed_a, 4):
                    gradient[at_a + r] += systems[d, 4 * a + r, 8]
                for b in range(2):
                    fixed_b = 3 if pairs[d, b] == seed else 0
                    if layout.rows.size > 0:
                        SparseKernels.add(
                            values, layout, pairs[d, a], pairs[d, b],
                            systems[d], 4 * a + fixed_a, 4 * b + fixed_b,
                        )  # fmt: skip
                        continue
                    at_b = first[pairs[d, b]] - fixed_b
                    for r in range(fixed_a, 4):
                        for c in range(fixed_b, 4):
                            normal[at_a + r, at_b + c] += systems[d, 4 * a + r, 4 * b + c]

    @Jit.serial
    def turn(vector, rotation):
        """Rotate by the length of a vector in radians about its direction.

        Args:
            vector: Rotation vector (float array, 3).
            rotation: Rotation that is turned (float array, 3 x 3).

        Returns:
            Turned rotation (float array, 3 x 3).
        """
        angle = np.sqrt(vector[0] ** 2 + vector[1] ** 2 + vector[2] ** 2)
        if angle == 0:
            return rotation.copy()
        x, y, z = vector[0] / angle, vector[1] / angle, vector[2] / angle
        s, c = np.sin(angle), np.cos(angle)
        d = 2 * np.sin(angle / 2) ** 2
        change = np.array(
            [
                [c + d * x * x, d * x * y - s * z, d * x * z + s * y],
                [d * x * y + s * z, c + d * y * y, d * y * z - s * x],
                [d * x * z - s * y, d * y * z + s * x, c + d * z * z],
            ]
        )
        return Algebra.product(change, rotation)

    @Jit.serial
    def refine(points, limits, pairs, rotation, focal, centers, first, seed, layout, huber,
               damping, max_iterations, in_parallel):  # fmt: skip
        """Adjust the cameras with the Levenberg-Marquardt method.

        Args:
            points: Points of all directions, one row per coordinate (float array, 4 x points).
            limits: First point of each used direction and the one after its last (int array,
                directions x 2).
            pairs: Observer and source of each used direction (int array, directions x 2).
            rotation: Rotations of all cameras, changed in place (float array, cameras x 3 x 3).
            focal: Focal lengths of all cameras in pixels, changed in place (float array).
            centers: Principal points of all cameras as x, y (float array, cameras x 2).
            first: First parameter of each camera, -1 if it is not used (int array).
            seed: Index of the camera whose rotation is fixed (int).
            layout: Places of the blocks of a sparse matrix, empty for a full one (BlockLayout).
            huber: Error in pixels at which the Huber cost becomes linear (float).
            damping: Damping factor at the start (float).
            max_iterations: Largest number of iterations (int).
            in_parallel: Whether the directions are shared between the threads (bool).

        Returns:
            Root mean square error in pixels, and the number of iterations.
        """
        directions, cameras = pairs.shape[0], focal.size
        # The scale of the cameras is not known well: as in the paper, their expected change is
        # pi / 16, and a tenth of the mean f
        parameters, active, focal_sum = 0, 0, 0.0
        for c in range(cameras):
            if first[c] >= 0:
                parameters += 1 if c == seed else 4
                active += 1
                focal_sum += focal[c]
        weight = np.full(parameters, 256 / np.pi**2)
        for c in range(cameras):
            if first[c] >= 0:
                weight[first[c] + (0 if c == seed else 3)] = (10 * active / focal_sum) ** 2
        systems, next_systems = np.empty((directions, 8, 9)), np.empty((directions, 8, 9))
        sums, next_sums = np.empty((directions, 3)), np.empty((directions, 3))
        is_sparse = layout.rows.size > 0
        side = 0 if is_sparse else parameters
        normal, gradient = np.empty((side, side)), np.empty(parameters)
        values = np.empty(layout.panels[-1] if is_sparse else 0)
        trial_rotation, trial_focal = rotation.copy(), focal.copy()

        if in_parallel:
            CameraKernels.sum_up_parallel(
                points, limits, pairs, rotation, focal, centers, huber, systems, sums
            )
        else:
            CameraKernels.sum_up_serial(
                points, limits, pairs, rotation, focal, centers, huber, systems, sums
            )
        CameraKernels.assemble(pairs, systems, first, seed, layout, normal, values, gradient)
        cost, squares, behind = np.sum(sums[:, 0]), np.sum(sums[:, 1]), np.sum(sums[:, 2])
        iterations = 1
        while True:
            step = -gradient
            if is_sparse:
                is_accepted = SparseKernels.solve(values.copy(), layout, damping * weight, step)
            else:
                system = normal.copy()
                for k in range(parameters):
                    system[k, k] += damping * weight[k]
                is_accepted = LinearKernels.solve(system, step)
            if is_accepted:
                for c in range(cameras):
                    at = first[c]
                    if at < 0:
                        continue
                    if c != seed:
                        trial_rotation[c] = CameraKernels.turn(step[at : at + 3], rotation[c])
                        at += 3
                    trial_focal[c] = max(focal[c] + step[at], 1.0)
                    # A step that changes any f by more than 2x counts as failed. Otherwise such
                    # a step can be accepted (the Huber cost drops), and the result is a
                    # degenerate f of 1 pixel
                    ratio = trial_focal[c] / focal[c]
                    is_accepted = is_accepted and 0.5 <= ratio <= 2
            if is_accepted:
                if in_parallel:
                    CameraKernels.sum_up_parallel(
                        points, limits, pairs, trial_rotation, trial_focal, centers, huber,
                        next_systems, next_sums,
                    )  # fmt: skip
                else:
                    CameraKernels.sum_up_serial(
                        points, limits, pairs, trial_rotation, trial_focal, centers, huber,
                        next_systems, next_sums,
                    )  # fmt: skip
                next_cost, next_behind = np.sum(next_sums[:, 0]), np.sum(next_sums[:, 2])
                # The projections of points behind a camera are meaningless, so a step that
                # adds some is rejected even if the cost drops
                is_accepted = next_cost < cost and next_behind <= behind
            if not is_accepted:
                damping *= 10
                if damping > 1e12 or iterations >= max_iterations:
                    break
                iterations += 1
                continue
            decrease = (cost - next_cost) / max(cost, 2.0**-52)
            rotation[:], focal[:] = trial_rotation, trial_focal
            damping = max(damping / 10, 1e-12)
            cost, squares, behind = next_cost, np.sum(next_sums[:, 1]), next_behind
            if decrease < CameraKernels.TOLERANCE or iterations >= max_iterations:
                break
            CameraKernels.assemble(
                pairs, next_systems, first, seed, layout, normal, values, gradient
            )
            iterations += 1
        count = np.sum(limits[:, 1] - limits[:, 0])
        return np.sqrt(squares / (2 * count)), iterations


@dataclass
class AdjustmentReport:
    """How well the cameras fit."""

    #: Root mean square error in pixels.
    rmse: float = 0
    iterations: int = 0


class CameraOptimizer:
    """Adjusts the rotation and the focal length of rotating cameras.

    The errors are measured in pixels with a Huber cost, and the damping uses the expected size
    of the parameters, as in the paper.
    """

    #: Fewer directions are faster in one thread; one with 500 matches takes some microseconds.
    PARALLEL_DIRECTIONS = 48

    def __init__(
        self,
        links: Sequence[LinkedPoints],
        settings: AdjustmentSettings,
        sparse_from: int | None = None,
    ) -> None:
        """Collect the points of all links.

        Args:
            links: Matched points of the linked image pairs.
            settings: Settings of the adjustment.
            sparse_from: Number of cameras from which on the normal equations are sparse;
                None: `SparseKernels.SPARSE_FROM`.
        """
        self._sparse_from = SparseKernels.SPARSE_FROM if sparse_from is None else sparse_from
        self._lambda = float(settings.lambda_)
        self._huber = float(settings.huber_sigma)
        chosen = [link.spread(settings.max_matches) for link in links]
        pairs = [(link.i, link.j) for link in links]
        parts = [
            np.concatenate([link.points_i[at], link.points_j[at]], axis=1)
            for link, at in zip(links, chosen, strict=True)
        ]
        if not settings.one_direction:
            pairs += [(j, i) for i, j in pairs]
            parts += [part[:, [2, 3, 0, 1]] for part in parts]
        self._pairs = np.array(pairs, np.int64).reshape(-1, 2)
        ends = np.cumsum([len(part) for part in parts], dtype=np.int64)
        starts = np.concatenate([np.zeros(1, np.int64), ends[:-1]])
        self._limits = np.column_stack([starts, ends[: len(starts)]])
        # One row per coordinate, with the points of all directions
        self._points = np.ascontiguousarray(np.concatenate(parts).T)

    def refine(
        self, cameras: list[Camera], is_active: np.ndarray, seed: int, max_iterations: int
    ) -> AdjustmentReport:
        """Adjust the marked cameras in place.

        Args:
            cameras: Cameras of all images; the marked ones are replaced.
            is_active: Whether each camera is adjusted.
            seed: Index of the camera whose rotation stays.
            max_iterations: Largest number of iterations.

        Returns:
            Error and number of iterations; both are 0 if no link connects two marked cameras.
        """
        used = np.flatnonzero(is_active[self._pairs].all(axis=1))
        if len(used) == 0:
            return AdjustmentReport()
        parameters = np.where(is_active, 4, 0)
        parameters[seed] = 1
        first = np.where(is_active, np.cumsum(parameters) - parameters, -1)
        is_sparse = np.count_nonzero(is_active) >= self._sparse_from
        rotation = np.stack([camera.rotation for camera in cameras])
        focal = np.array([camera.focal for camera in cameras])
        centers = np.stack([camera.intrinsics[:2, 2] for camera in cameras])
        rmse, iterations = CameraKernels.refine(
            self._points,
            self._limits[used],
            self._pairs[used],
            rotation,
            focal,
            centers,
            first,
            seed,
            BlockLayout.create(self._pairs[used], first, parameters)
            if is_sparse
            else BlockLayout.full(),
            self._huber,
            self._lambda,
            max_iterations,
            len(used) >= self.PARALLEL_DIRECTIONS and Runtime.threads() > 1,
        )
        for c in np.flatnonzero(is_active):
            cameras[c] = cameras[c].with_focal(float(focal[c]), rotation[c])
        return AdjustmentReport(float(rmse), int(iterations))
