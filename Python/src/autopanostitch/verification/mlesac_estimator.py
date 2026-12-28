"""MLESAC with own code."""

from __future__ import annotations

import numpy as np

from autopanostitch.utils.algebra import Algebra
from autopanostitch.utils.kernels import Jit, Kernels
from autopanostitch.utils.random_stream import RandomKernels, RandomStream

from .homography_estimator import Homography, HomographyEstimator, TrialKernels
from .ransac_estimator import RansacKernels


class MlesacKernels(Kernels):
    """The types of transforms are numbered as in `HomographyEstimator.SAMPLE_SIZES`."""

    MAX_SKIPPED = 10000

    @Jit.serial
    def normalization(points):
        """Compute the matrix that moves points to center 0 and mean distance sqrt(2).

        Args:
            points: Rows x, y (float array, points x 2).

        Returns:
            Matrix (float array, 3 x 3).
        """
        x, y = np.mean(points[:, 0]), np.mean(points[:, 1])
        distance = 0.0
        for k in range(points.shape[0]):
            distance += np.hypot(points[k, 0] - x, points[k, 1] - y)
        distance /= points.shape[0]
        scale = np.sqrt(2.0) / distance if distance > 0 else 1.0
        return np.array([[scale, 0.0, -scale * x], [0.0, scale, -scale * y], [0.0, 0.0, 1.0]])

    @Jit.serial
    def fit_linear(kind, source, target):
        """Fit a projective, affine or similarity transform.

        The solution is the last singular vector of a linear system.

        Args:
            kind: Type of the transform (int).
            source: Points in the first image, rows x, y (float array).
            target: The same points in the second image (float array).

        Returns:
            Transform, NaN if there is none (float array, 3 x 3).
        """
        first, second = MlesacKernels.normalization(source), MlesacKernels.normalization(target)
        a, b = RansacKernels.move(first, source), RansacKernels.move(second, target)
        unknowns = 9 - 2 * kind
        # At least as many rows as unknowns, so that the decomposition has the last vector
        system = np.zeros((max(2 * a.shape[0], unknowns), unknowns))
        for k in range(a.shape[0]):
            x, y, u, v = a[k, 0], a[k, 1], b[k, 0], b[k, 1]
            top, bottom = system[2 * k], system[2 * k + 1]
            if kind == RansacKernels.SIMILARITY:
                top[0], top[1], top[3], top[4] = -y, x, -1, v
                bottom[0], bottom[1], bottom[2], bottom[4] = x, y, 1, -u
                continue
            top[3], top[4], top[5] = -x, -y, -1
            bottom[0], bottom[1], bottom[2] = x, y, 1
            if kind == RansacKernels.AFFINE:
                top[6], bottom[6] = v, -u
            else:
                top[6], top[7], top[8] = v * x, v * y, v
                bottom[6], bottom[7], bottom[8] = -u * x, -u * y, -u
        for value in system.flat:
            if not np.isfinite(value):
                return np.full((3, 3), np.nan)
        h = np.linalg.svd(system, False)[2][unknowns - 1]
        unit = np.zeros((3, 3))
        if kind == RansacKernels.SIMILARITY:
            unit[0, 0], unit[0, 1], unit[0, 2] = h[0], h[1], h[2]
            unit[1, 0], unit[1, 1], unit[1, 2] = -h[1], h[0], h[3]
            unit[2, 2] = h[4]
        else:
            for k in range(6):
                unit[k // 3, k % 3] = h[k]
            if kind == RansacKernels.AFFINE:
                unit[2, 2] = h[6]
            else:
                unit[2, 0], unit[2, 1], unit[2, 2] = h[6], h[7], h[8]
        matrix = Algebra.product(Algebra.product(Algebra.inverse(second), unit), first)
        return matrix / matrix[2, 2]

    @Jit.serial
    def fit(kind, source, target):
        """Fit a transform to all pairs by least squares.

        Args:
            kind: Type of the transform (int).
            source: Points in the first image, rows x, y (float array).
            target: The same points in the second image (float array).

        Returns:
            Transform (float array, 3 x 3).
        """
        if kind <= RansacKernels.SIMILARITY:
            return MlesacKernels.fit_linear(kind, source, target)
        if kind == RansacKernels.RIGID:
            return RansacKernels.fit_rigid(source, target)
        matrix = np.eye(3)  # mean shift
        matrix[0, 2] = np.mean(target[:, 0] - source[:, 0])
        matrix[1, 2] = np.mean(target[:, 1] - source[:, 1])
        return matrix

    @Jit.serial
    def measure(matrix, source, target, distance):
        """Compute the distances between the mapped and the matched points.

        Args:
            matrix: Transform (float array, 3 x 3).
            source: Points in the first image, rows x, y (float array).
            target: The same points in the second image (float array).
            distance: Receives the distances (float array, points).

        Returns:
            False if a distance is NaN.
        """
        distance[:] = 0
        RansacKernels.add_errors(matrix, source, target, distance)
        are_numbers = True
        for k in range(distance.size):
            w = matrix[2, 0] * source[k, 0] + matrix[2, 1] * source[k, 1] + matrix[2, 2]
            distance[k] = np.inf if abs(w) < RansacKernels.EPS else np.sqrt(distance[k])
            are_numbers = are_numbers and not np.isnan(distance[k])
        return are_numbers

    @Jit.serial
    def estimate(kind, size, source, target, state, max_trials, limit, confidence):
        """Estimate a transform robustly.

        Args:
            kind: Type of the transform (int).
            size: Point pairs of a sample (int).
            source: Points in the first image, rows x, y (float array).
            target: The same points in the second image (float array).
            state: State of the random numbers, changed in place (uint64 array, 1).
            max_trials: Largest number of trials (int).
            limit: Largest distance of an inlier in pixels (float).
            confidence: Wanted probability of a sample without outliers, from 0 to 1 (float).

        Returns:
            Transform (float array, 3 x 3), inliers (bool array, points), and whether a transform
            was found.
        """
        count = source.shape[0]
        trial, skipped = 0, 0
        best_loss = limit * count
        is_inlier = np.zeros(count, np.bool_)
        distance = np.empty(count)
        sample = np.empty(size, np.int64)
        while trial < max_trials and skipped < MlesacKernels.MAX_SKIPPED:
            RandomKernels.sample(state, count, sample)
            matrix = MlesacKernels.fit(kind, source[sample], target[sample])
            if not Algebra.is_finite(matrix):
                skipped += 1
                continue
            trial += 1
            if not MlesacKernels.measure(matrix, source, target, distance):
                continue
            loss = 0.0
            for value in distance:
                loss += min(value, limit)
            if not loss < best_loss:
                continue
            best_loss = loss
            is_inlier = distance < limit
            inliers = np.count_nonzero(is_inlier)
            max_trials = TrialKernels.needed(inliers, count, size, confidence, max_trials)
        used = np.flatnonzero(is_inlier)
        if used.size < size:
            return np.eye(3), is_inlier, False
        matrix = MlesacKernels.fit(kind, source[used], target[used])
        if not Algebra.is_finite(matrix):
            return matrix, is_inlier, False
        MlesacKernels.measure(matrix, source, target, distance)
        is_inlier = distance < limit
        return matrix, is_inlier, bool(np.any(is_inlier))


class MlesacEstimator(HomographyEstimator):
    """MLESAC with the error in one image.

    The transform with the smallest sum of errors wins, where an outlier counts as much as the
    largest allowed error.
    """

    def _estimate(
        self, source: np.ndarray, target: np.ndarray, random: RandomStream
    ) -> Homography | None:
        """See the base class."""
        matrix, is_inlier, is_found = MlesacKernels.estimate(
            self._number,
            self.sample_size,
            source,
            target,
            random.state,
            self._max_trials,
            self._max_distance,
            self._confidence,
        )
        return Homography(matrix, is_inlier) if is_found else None
