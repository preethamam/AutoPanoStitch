"""Start value of the focal length."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import ClassVar

import numpy as np

from autopanostitch.rendering.camera import Camera, Size

from .linked_points import LinkedPoints


class FocalEstimator(ABC):
    """Estimates one focal length for all images from the homographies between them."""

    #: Text for the messages.
    label: ClassVar[str]

    @staticmethod
    def create(name: str) -> FocalEstimator:
        """Create the estimator chosen by the setting ``adjustment.focalMethod``.

        Args:
            name: Value of the setting.

        Returns:
            Estimator of the focal length.
        """
        return ConstraintFocal() if name == "wConstraint" else ShumSzeliskiFocal()

    def estimate(self, links: Sequence[LinkedPoints], sizes: Sequence[Size]) -> float | None:
        """Estimate the focal length from all homographies that are finite.

        Args:
            links: Matched points and homographies of the linked image pairs.
            sizes: Height and width of each image in pixels.

        Returns:
            Focal length in pixels, or None if the homographies do not tell it.
        """
        homographies = []
        with np.errstate(all="ignore"):
            for link in links:
                h = self.centered(link.homography, sizes[link.i], sizes[link.j])
                h = h / np.cbrt(np.linalg.det(h))
                if np.isfinite(h).all():
                    homographies.append(h)
            return self._estimate(homographies, sizes)

    @staticmethod
    def centered(homography: np.ndarray, to: Size, start: Size) -> np.ndarray:
        """Move the origins of both images to their centers.

        Args:
            homography: Homography in pixels from the start image to the target image (3 x 3).
            to: Height and width of the target image in pixels.
            start: Height and width of the start image in pixels.

        Returns:
            Homography between coordinates that start in the image centers (3 x 3).
        """
        before, after = np.eye(3), np.eye(3)
        before[:2, 2] = Camera.principal_point(start)
        after[:2, 2] = Camera.principal_point(to)
        after[:2, 2] *= -1
        result: np.ndarray = after @ homography @ before
        return result

    @abstractmethod
    def _estimate(self, homographies: Sequence[np.ndarray], sizes: Sequence[Size]) -> float | None:
        """Estimate the focal length from normalized homographies.

        Args:
            homographies: Centered homographies with the determinant 1.
            sizes: Height and width of each image in pixels.

        Returns:
            Focal length in pixels, or None if the homographies do not tell it.
        """


class ShumSzeliskiFocal(FocalEstimator):
    """A focal length from each homography, and their median.

    As in Shum and Szeliski, "Construction of Panoramic Image Mosaics with Global and Local
    Alignment" (2001).
    """

    label = "Estimated focal length Shum–Szeliski (single homography H)"  # noqa: RUF001
    LARGEST = 5e4

    def _estimate(self, homographies: Sequence[np.ndarray], sizes: Sequence[Size]) -> float | None:
        """See the base class."""
        found = [self._focal(m) for h in homographies for m in (h, np.linalg.inv(h))]
        found = [focal for focal in found if 0 < focal < self.LARGEST]
        return float(np.median(found)) if found else None

    @classmethod
    def _focal(cls, h: np.ndarray) -> float:
        """Compute the focal length from one homography.

        Args:
            h: Centered homography (3 x 3).

        Returns:
            Geometric mean of the focal lengths of both images in pixels, NaN if there is none.
        """
        d1 = h[2, 0] * h[2, 1]
        d2 = (h[2, 1] - h[2, 0]) * (h[2, 1] + h[2, 0])
        top = h[0, 0] ** 2 + h[1, 0] ** 2 - h[0, 1] ** 2 - h[1, 1] ** 2
        f1 = cls._combine(-(h[0, 0] * h[0, 1] + h[1, 0] * h[1, 1]) / d1, d1, top / d2, d2)
        d1 = h[0, 0] * h[1, 0] + h[0, 1] * h[1, 1]
        d2 = h[0, 0] ** 2 + h[0, 1] ** 2 - h[1, 0] ** 2 - h[1, 1] ** 2
        top = h[1, 2] ** 2 - h[0, 2] ** 2
        f0 = cls._combine(-h[0, 2] * h[1, 2] / d1, d1, top / d2, d2)
        return math.sqrt(f1 * f0)

    @staticmethod
    def _combine(value1: float, weight1: float, value2: float, weight2: float) -> float:
        """Choose between two equations for the square of a focal length.

        Args:
            value1: Square of the focal length from the first equation.
            weight1: Denominator of the first equation.
            value2: Square of the focal length from the second equation.
            weight2: Denominator of the second equation.

        Returns:
            Focal length, NaN if both equations fail.
        """
        if value1 < value2:
            value1, value2 = value2, value1  # the weights stay, as in the reference
        if value1 > 0 and value2 > 0:
            return math.sqrt(value1 if abs(weight1) > abs(weight2) else value2)
        return math.sqrt(value1) if value1 > 0 else math.nan


class ConstraintFocal(FocalEstimator):
    """Two constraints per homography on the image of the absolute conic, without outliers."""

    label = "Estimated focal length (robust)"

    def _estimate(self, homographies: Sequence[np.ndarray], sizes: Sequence[Size]) -> float | None:
        """See the base class."""
        # Both constraints are linear in w = 1 / f^2
        values = []
        for h in homographies:
            a, b = h[:, 0], h[:, 1]
            for top, bottom in (
                (-a[2] * b[2], a[0] * b[0] + a[1] * b[1]),
                (b[2] ** 2 - a[2] ** 2, a[0] ** 2 + a[1] ** 2 - b[0] ** 2 - b[1] ** 2),
            ):
                w = top / bottom
                if abs(bottom) > np.finfo(float).eps and np.isfinite(w) and w > 0:
                    values.append(w)
        if not values:
            return None
        # Remove outliers (median absolute deviation) and implausible values
        found = np.array(values)
        middle = np.median(found)
        tolerance = 3 * np.median(np.abs(found - middle)) or 1e-6 * max(1.0, middle)
        side = np.median([max(size) for size in sizes])
        focal = 1 / np.sqrt(found)
        is_good = np.abs(found - middle) <= tolerance
        is_good &= (focal >= 0.3 * side) & (focal <= 6 * side)
        return float(np.median(focal[is_good])) if is_good.any() else None
