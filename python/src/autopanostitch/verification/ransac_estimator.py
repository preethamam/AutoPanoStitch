"""RANSAC with own code."""

from __future__ import annotations

import numpy as np

from autopanostitch.utils.algebra import Algebra
from autopanostitch.utils.kernels import Jit, Kernels
from autopanostitch.utils.random_stream import RandomKernels, RandomStream

from .homography_estimator import Homography, HomographyEstimator, TrialKernels


class RansacKernels(Kernels):
    """The types of transforms are numbered as in `HomographyEstimator.SAMPLE_SIZES`."""

    PROJECTIVE = 0
    AFFINE = 1
    SIMILARITY = 2
    RIGID = 3
    EPS = 2.0**-52

    @Jit.serial
    def from_basis(points, sample):
        """Compute the matrix that maps the unit points to four points.

        The unit points are (1,0,0), (0,1,0), (0,0,1) and (1,1,1).

        Args:
            points: Rows x, y (float array, points x 2).
            sample: Indices of the four points (int array, 4).

        Returns:
            Matrix (float array, 3 x 3).
        """
        corners = np.ones((3, 3))
        for k in range(3):
            corners[0, k], corners[1, k] = points[sample[k], 0], points[sample[k], 1]
        inverse = Algebra.inverse(corners)
        x, y = points[sample[3], 0], points[sample[3], 1]
        for k in range(3):
            weight = inverse[k, 0] * x + inverse[k, 1] * y + inverse[k, 2]
            for r in range(3):
                corners[r, k] *= weight
        return corners

    @Jit.serial
    def through_four(source, target, sample):
        """Compute the exact homography of four pairs.

        Args:
            source: Points in the first image, rows x, y (float array).
            target: The same points in the second image (float array).
            sample: Indices of the four pairs (int array, 4).

        Returns:
            Homography, not valid if three points are on a line (float array, 3 x 3).
        """
        matrix = Algebra.product(
            RansacKernels.from_basis(target, sample),
            Algebra.inverse(RansacKernels.from_basis(source, sample)),
        )
        return matrix / matrix[2, 2]

    @Jit.serial
    def norm(m):
        """Compute the largest column sum of the absolute values.

        Args:
            m: Matrix (float array, 3 x 3).

        Returns:
            Norm (float).
        """
        largest = 0.0
        for c in range(3):
            largest = max(largest, abs(m[0, c]) + abs(m[1, c]) + abs(m[2, c]))
        return largest

    @Jit.serial
    def is_valid(matrix):
        """Check whether a transform is finite and can be inverted.

        Args:
            matrix: Transform (float array, 3 x 3).

        Returns:
            True if it is valid.
        """
        if not Algebra.is_finite(matrix):
            return False
        if not abs(Algebra.determinant(matrix)) > RansacKernels.EPS:
            return False
        condition = RansacKernels.norm(matrix) * RansacKernels.norm(Algebra.inverse(matrix))
        return condition * RansacKernels.EPS < 1

    @Jit.vectorized
    def add_errors(h, source, target, errors):
        """Add the squared distances between the mapped and the matched points.

        Args:
            h: Transform from `source` to `target` (float array, 3 x 3).
            source: Points in the first image, rows x, y (float array).
            target: The same points in the second image (float array).
            errors: Sums, changed in place (float array, points).
        """
        for k in range(errors.size):
            u, v = source[k, 0], source[k, 1]
            w = 1 / (h[2, 0] * u + h[2, 1] * v + h[2, 2])
            x = (h[0, 0] * u + h[0, 1] * v + h[0, 2]) * w - target[k, 0]
            y = (h[1, 0] * u + h[1, 1] * v + h[1, 2]) * w - target[k, 1]
            errors[k] += x * x + y * y

    @Jit.serial
    def judge(kind, matrix, source, target, errors, limit):
        """Compute the squared errors and count the inliers.

        Args:
            kind: Type of the transform (int).
            matrix: Transform from `source` to `target` (float array, 3 x 3).
            source: Points in the first image, rows x, y (float array).
            target: The same points in the second image (float array).
            errors: Receives the squared errors (float array, points).
            limit: Squared error at which a pair is an outlier (float).

        Returns:
            Number of inliers (int).
        """
        errors[:] = 0
        RansacKernels.add_errors(matrix, source, target, errors)
        if kind == RansacKernels.PROJECTIVE:
            RansacKernels.add_errors(Algebra.inverse(matrix), target, source, errors)
        inliers = 0
        for error in errors:
            inliers += error < limit
        return inliers

    @Jit.serial
    def is_degenerate(kind, points, errors, limit):
        """Check whether the inliers are on a line.

        Such points do not define a homography or an affine transform.

        Args:
            kind: Type of the transform (int).
            points: Points in the first image, rows x, y (float array).
            errors: Squared errors (float array, points).
            limit: Squared error at which a pair is an outlier (float).

        Returns:
            True if the inliers do not define the transform.
        """
        if kind > RansacKernels.AFFINE:
            return False
        count, x, y = 0, 0.0, 0.0
        for k in range(errors.size):
            if errors[k] < limit:
                x += points[k, 0]
                y += points[k, 1]
                count += 1
        x /= count
        y /= count
        xx, xy, yy = 0.0, 0.0, 0.0
        for k in range(errors.size):
            if errors[k] < limit:
                dx, dy = points[k, 0] - x, points[k, 1] - y
                xx += dx * dx
                xy += dx * dy
                yy += dy * dy
        middle = (xx + yy) / 2
        half = np.sqrt(((xx - yy) / 2) ** 2 + xy * xy)
        largest = middle + half
        if not largest > 0:
            return True
        return not np.sqrt(max((xx * yy - xy * xy) / largest, 0.0) / largest) >= 1e-3

    @Jit.serial
    def normalization(points):
        """Compute the matrix that moves points to center 0 and mean distance 1.

        Args:
            points: Rows x, y (float array, points x 2).

        Returns:
            Matrix, not finite if all points are the same (float array, 3 x 3).
        """
        x, y = np.mean(points[:, 0]), np.mean(points[:, 1])
        distance = 0.0
        for k in range(points.shape[0]):
            distance += np.hypot(points[k, 0] - x, points[k, 1] - y)
        scale = points.shape[0] / distance
        return np.array([[scale, 0.0, -scale * x], [0.0, scale, -scale * y], [0.0, 0.0, 1.0]])

    @Jit.serial
    def move(matrix, points):
        """Apply a normalization.

        Args:
            matrix: Matrix of `normalization` (float array, 3 x 3).
            points: Rows x, y (float array, points x 2).

        Returns:
            Moved points (float array, points x 2).
        """
        result = np.empty_like(points)
        for k in range(points.shape[0]):
            result[k, 0] = matrix[0, 0] * points[k, 0] + matrix[0, 2]
            result[k, 1] = matrix[1, 1] * points[k, 1] + matrix[1, 2]
        return result

    @Jit.serial
    def fit_projective(source, target):
        """Fit a homography with the direct linear transform and normalized points.

        Args:
            source: Points in the first image, rows x, y (float array).
            target: The same points in the second image (float array).

        Returns:
            Homography, NaN if there is none (float array, 3 x 3).
        """
        first, second = RansacKernels.normalization(source), RansacKernels.normalization(target)
        a, b = RansacKernels.move(first, source), RansacKernels.move(second, target)
        normal = np.zeros((9, 9))
        row = np.empty(3)
        for k in range(a.shape[0]):
            row[0], row[1], row[2] = a[k, 0], a[k, 1], 1.0
            square = b[k, 0] ** 2 + b[k, 1] ** 2
            for r in range(3):
                for c in range(3):
                    value = row[r] * row[c]
                    normal[r, c] += value
                    normal[3 + r, 3 + c] += value
                    normal[6 + r, c] -= b[k, 0] * value
                    normal[6 + r, 3 + c] -= b[k, 1] * value
                    normal[6 + r, 6 + c] += square * value
        for value in normal.flat:
            if not np.isfinite(value):
                return np.full((3, 3), np.nan)
        for r in range(9):
            for c in range(r):
                normal[c, r] = normal[r, c]
        vectors = np.linalg.eigh(normal)[1]
        unit = np.empty((3, 3))
        for k in range(9):
            unit[k // 3, k % 3] = vectors[k, 0]
        matrix = Algebra.product(Algebra.product(Algebra.inverse(second), unit), first)
        return matrix / matrix[2, 2]

    @Jit.serial
    def rotation(source, target):
        """Compute the rotation between centered points.

        Args:
            source: Points in the first image, rows x, y (float array).
            target: The same points in the second image (float array).

        Returns:
            Cosine and sine of the angle.
        """
        cosine, sine = 0.0, 0.0
        for k in range(source.shape[0]):
            cosine += source[k, 0] * target[k, 0] + source[k, 1] * target[k, 1]
            sine += source[k, 0] * target[k, 1] - source[k, 1] * target[k, 0]
        length = np.hypot(cosine, sine)
        if length < RansacKernels.EPS:
            return 1.0, 0.0
        return cosine / length, sine / length

    @Jit.serial
    def fit_affine(source, target):
        """Fit an affine transform by least squares.

        If the points are on a line, it is the solution of smallest length.

        Args:
            source: Points in the first image, rows x, y (float array).
            target: The same points in the second image (float array).

        Returns:
            Transform, NaN if there is none (float array, 3 x 3).
        """
        first, second = RansacKernels.normalization(source), RansacKernels.normalization(target)
        if not (Algebra.is_finite(first) and Algebra.is_finite(second)):
            return np.full((3, 3), np.nan)
        a, b = RansacKernels.move(first, source), RansacKernels.move(second, target)
        system = np.ones((a.shape[0], 3))
        system[:, :2] = a
        unit = np.eye(3)
        unit[:2] = np.linalg.lstsq(system, b, 1e-10)[0].T
        return Algebra.product(Algebra.product(Algebra.inverse(second), unit), first)

    @Jit.serial
    def fit_similarity(source, target):
        """Fit a rotation, a shift, and a scale from the spread of the points.

        Args:
            source: Points in the first image, rows x, y (float array).
            target: The same points in the second image (float array).

        Returns:
            Transform, NaN if there is none (float array, 3 x 3).
        """
        first, second = RansacKernels.normalization(source), RansacKernels.normalization(target)
        if not (Algebra.is_finite(first) and Algebra.is_finite(second)):
            return np.full((3, 3), np.nan)
        a, b = RansacKernels.move(first, source), RansacKernels.move(second, target)
        # Mean of two scales: ratio of the spreads, and median ratio of the single points
        scale = np.sqrt(np.sum(b * b) / np.sum(a * a))
        ratios = np.empty(a.shape[0])
        used = 0
        for k in range(a.shape[0]):
            length = np.hypot(a[k, 0], a[k, 1])
            if length > 1e-10:
                ratios[used] = np.hypot(b[k, 0], b[k, 1]) / length
                used += 1
        if used > 0:
            scale = (scale + np.median(ratios[:used])) / 2
        cosine, sine = RansacKernels.rotation(a, b)
        c, s = scale * cosine, scale * sine
        unit = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        return Algebra.product(Algebra.product(Algebra.inverse(second), unit), first)

    @Jit.serial
    def fit_rigid(source, target):
        """Fit a rotation and a shift.

        The points are not normalized: a separate scale for each image would hide a change.

        Args:
            source: Points in the first image, rows x, y (float array).
            target: The same points in the second image (float array).

        Returns:
            Transform, NaN if there is none (float array, 3 x 3).
        """
        x, y = np.mean(source[:, 0]), np.mean(source[:, 1])
        u, v = np.mean(target[:, 0]), np.mean(target[:, 1])
        a, b = source.copy(), target.copy()
        for k in range(a.shape[0]):
            a[k, 0] -= x
            a[k, 1] -= y
            b[k, 0] -= u
            b[k, 1] -= v
        if not (np.sum(a * a) > 0 and np.sum(b * b) > 0):
            return np.full((3, 3), np.nan)  # coincident points do not define a rotation
        c, s = RansacKernels.rotation(a, b)
        return np.array([[c, -s, u - c * x + s * y], [s, c, v - s * x - c * y], [0.0, 0.0, 1.0]])

    @Jit.serial
    def fit(kind, source, target):
        """Fit a transform to all pairs.

        Args:
            kind: Type of the transform (int).
            source: Points in the first image, rows x, y (float array).
            target: The same points in the second image (float array).

        Returns:
            Transform (float array, 3 x 3).
        """
        if kind == RansacKernels.PROJECTIVE:
            return RansacKernels.fit_projective(source, target)
        if kind == RansacKernels.AFFINE:
            return RansacKernels.fit_affine(source, target)
        if kind == RansacKernels.SIMILARITY:
            return RansacKernels.fit_similarity(source, target)
        if kind == RansacKernels.RIGID:
            return RansacKernels.fit_rigid(source, target)
        matrix = np.eye(3)  # median shift
        matrix[0, 2] = np.median(target[:, 0] - source[:, 0])
        matrix[1, 2] = np.median(target[:, 1] - source[:, 1])
        return matrix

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
            limit: Squared error at which a pair is an outlier (float).
            confidence: Wanted probability of a sample without outliers, from 0 to 1 (float).

        Returns:
            Transform (float array, 3 x 3), inliers (bool array, points), and whether a transform
            was found.
        """
        count = source.shape[0]
        most_skipped = 10 * max_trials
        trial, skipped = 0, 0
        best = np.eye(3)
        best_inliers, best_error = 0, np.inf
        errors, best_errors = np.empty(count), np.full(count, np.inf)
        sample = np.empty(size, np.int64)
        while trial < max_trials and skipped < most_skipped:
            RandomKernels.sample(state, count, sample)
            if kind == RansacKernels.PROJECTIVE:
                matrix = RansacKernels.through_four(source, target, sample)
            else:
                matrix = RansacKernels.fit(kind, source[sample], target[sample])
            if not RansacKernels.is_valid(matrix):
                skipped += 1
                continue
            trial += 1
            inliers = RansacKernels.judge(kind, matrix, source, target, errors, limit)
            if inliers < max(size, best_inliers):
                continue
            error = 0.0
            for value in errors:
                if value < limit:
                    error += np.sqrt(value)
            error /= inliers
            if inliers == best_inliers and error >= best_error:
                continue
            if RansacKernels.is_degenerate(kind, source, errors, limit):
                continue
            best, best_inliers, best_error = matrix, inliers, error
            best_errors[:] = errors
            max_trials = TrialKernels.needed(inliers, count, size, confidence, max_trials)
        if best_inliers < size:
            return best, best_errors < limit, False

        # Fit to all inliers, and keep the result if it is valid
        used = np.flatnonzero(best_errors < limit)
        refined = RansacKernels.fit(kind, source[used], target[used])
        if RansacKernels.is_valid(refined):
            inliers = RansacKernels.judge(kind, refined, source, target, errors, limit)
            if inliers >= size and not RansacKernels.is_degenerate(kind, source, errors, limit):
                best = refined
                best_errors[:] = errors
        return best, best_errors < limit, True


class RansacEstimator(HomographyEstimator):
    """RANSAC: the transform with the most inliers wins.

    The error of a homography is measured in both images, that of the simpler transforms in the
    second one.
    """

    def _estimate(
        self, source: np.ndarray, target: np.ndarray, random: RandomStream
    ) -> Homography | None:
        """See the base class."""
        matrix, is_inlier, is_found = RansacKernels.estimate(
            self._number,
            self.sample_size,
            source,
            target,
            random.state,
            self._max_trials,
            self._max_distance**2,
            self._confidence,
        )
        return Homography(matrix, is_inlier) if is_found else None
