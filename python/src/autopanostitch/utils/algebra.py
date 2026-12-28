"""Small matrices and rotations."""

from __future__ import annotations

import math

import numpy as np

from .kernels import Jit, Kernels


class Algebra(Kernels):
    """Compiled functions for matrices with 3 rows and 3 columns."""

    @Jit.serial
    def determinant(m):
        """Compute the determinant.

        Args:
            m: Matrix (float array, 3 x 3).

        Returns:
            Determinant (float).
        """
        return (
            m[0, 0] * (m[1, 1] * m[2, 2] - m[1, 2] * m[2, 1])
            - m[0, 1] * (m[1, 0] * m[2, 2] - m[1, 2] * m[2, 0])
            + m[0, 2] * (m[1, 0] * m[2, 1] - m[1, 1] * m[2, 0])
        )

    @Jit.serial
    def inverse(m):
        """Compute the inverse from the cofactors.

        Args:
            m: Matrix (float array, 3 x 3).

        Returns:
            Inverse, not finite if there is none (float array, 3 x 3).
        """
        result = np.empty((3, 3))
        for r in range(3):
            for c in range(3):
                a, b = (c + 1) % 3, (c + 2) % 3
                p, q = (r + 1) % 3, (r + 2) % 3
                result[r, c] = m[a, p] * m[b, q] - m[a, q] * m[b, p]
        determinant = m[0, 0] * result[0, 0] + m[0, 1] * result[1, 0] + m[0, 2] * result[2, 0]
        return result * (1 / determinant)

    @Jit.serial
    def product(a, b):
        """Multiply two matrices.

        Args:
            a: Left matrix (float array, 3 x 3).
            b: Right matrix (float array, 3 x 3).

        Returns:
            Product (float array, 3 x 3).
        """
        result = np.empty((3, 3))
        for r in range(3):
            for c in range(3):
                result[r, c] = a[r, 0] * b[0, c] + a[r, 1] * b[1, c] + a[r, 2] * b[2, c]
        return result

    @Jit.serial
    def is_finite(m):
        """Check whether all entries are finite.

        Args:
            m: Matrix of any size (float array).

        Returns:
            True if no entry is infinite or NaN.
        """
        for value in m.flat:  # noqa: SIM110 - compiled
            if not np.isfinite(value):
                return False
        return True


class Rotation:
    """Rotation matrices."""

    @staticmethod
    def nearest(matrix: np.ndarray) -> np.ndarray:
        """Find the rotation that is closest to a matrix.

        Args:
            matrix: Any matrix (3 x 3).

        Returns:
            Rotation matrix (3 x 3).
        """
        u, _, v = np.linalg.svd(matrix)
        sign = -1.0 if np.linalg.det(u @ v) < 0 else 1.0
        result: np.ndarray = (u * np.array([1.0, 1.0, sign])) @ v
        return result

    @staticmethod
    def angle(rotation: np.ndarray) -> float:
        """Compute the angle of a rotation.

        Args:
            rotation: Rotation matrix (3 x 3).

        Returns:
            Angle in degrees, from 0 to 180.
        """
        cosine = (float(np.trace(rotation)) - 1) / 2
        return math.degrees(math.acos(min(max(cosine, -1.0), 1.0)))

    @staticmethod
    def from_vector(vector: np.ndarray) -> np.ndarray:
        """Create the rotation about an axis.

        Args:
            vector: Direction of the axis; its length is the angle in radians.

        Returns:
            Rotation matrix (3 x 3).
        """
        x, y, z = map(float, vector)
        angle = math.sqrt(x * x + y * y + z * z)
        cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        if angle < 1e-12:
            return Rotation.nearest(np.eye(3) + cross)
        cross /= angle
        result: np.ndarray = (
            np.eye(3) + math.sin(angle) * cross + (1 - math.cos(angle)) * cross @ cross
        )
        return result


class Plane:
    """Points of a plane, mapped with homographies."""

    @staticmethod
    def map(homography: np.ndarray, points: np.ndarray) -> np.ndarray:
        """Map points with a homography.

        Args:
            homography: Homography (3 x 3).
            points: Points, rows x, y.

        Returns:
            Mapped points, rows x, y; not finite where they are at infinity.
        """
        mapped = points @ homography[:, :2].T + homography[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            result: np.ndarray = mapped[:, :2] / mapped[:, 2:]
        return result

    @staticmethod
    def corners(size: tuple[int, int]) -> np.ndarray:
        """Find the centers of the corner pixels of an image.

        Args:
            size: Height and width of the image in pixels.

        Returns:
            Four rows x, y, clockwise from the upper left corner.
        """
        bottom, right = size[0] - 1, size[1] - 1
        return np.array([[0, 0], [right, 0], [right, bottom], [0, bottom]], np.float64)


class LinearKernels(Kernels):
    """Solution of the linear systems of the adjustments."""

    @Jit.vectorized
    def dot(a, b, count):
        """Compute the scalar product of the first entries of two vectors.

        Args:
            a: First vector (float array).
            b: Second vector (float array).
            count: Number of entries (int).

        Returns:
            Scalar product (float).
        """
        total = 0.0
        for k in range(count):
            total += a[k] * b[k]
        return total

    @Jit.serial
    def solve(matrix, right):
        """Solve a symmetric system in place by Cholesky decomposition.

        Args:
            matrix: Matrix; its lower triangle is replaced (float array, n x n).
            right: Right side; the solution replaces it (float array, n).

        Returns:
            False if the matrix is not positive definite.
        """
        count = right.size
        for r in range(count):
            for c in range(r):
                matrix[r, c] -= LinearKernels.dot(matrix[r], matrix[c], c)
                matrix[r, c] /= matrix[c, c]
            pivot = matrix[r, r] - LinearKernels.dot(matrix[r], matrix[r], r)
            if not pivot > 0:
                return False
            matrix[r, r] = np.sqrt(pivot)
            right[r] = (right[r] - LinearKernels.dot(matrix[r], right, r)) / matrix[r, r]
        for r in range(count - 1, -1, -1):
            right[r] /= matrix[r, r]
            for c in range(r):
                right[c] -= matrix[r, c] * right[r]
        return True
