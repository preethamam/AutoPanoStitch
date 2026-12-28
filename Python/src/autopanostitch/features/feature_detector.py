"""Detection and description of features."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

import cv2
import numpy as np

from autopanostitch.images.image import Features
from autopanostitch.images.image_resizer import ImageResizer
from autopanostitch.settings.settings import FeaturesSettings
from autopanostitch.utils.kernels import Jit, Kernels


class FeatureDetector(ABC):
    """Finds features and their descriptors with OpenCV, set up like the detectors of MATLAB.

    A new OpenCV object is made for every image, because these objects must not be shared
    between threads.
    """

    #: Diameter of the FREAK pattern for corners, which have no scale.
    CORNER_SIZE = 18.0
    #: 0.2 of the largest gray value.
    MIN_CONTRAST = 51

    def __init__(self, settings: FeaturesSettings) -> None:
        """Initialize the detector.

        Args:
            settings: Settings of the features.
        """
        self._settings = settings

    @staticmethod
    def create(settings: FeaturesSettings) -> FeatureDetector:
        """Create the detector chosen by the setting ``features.detector``.

        Args:
            settings: Settings of the features.

        Returns:
            Detector.
        """
        detectors: dict[str, type[FeatureDetector]] = {
            "SIFT": SiftDetector,
            "HARRIS": HarrisDetector,
            "FAST": FastDetector,
            "SURF": SurfDetector,
            "BRISK": BriskDetector,
            "ORB": OrbDetector,
            "KAZE": KazeDetector,
        }
        return detectors[settings.detector](settings)

    def extract(self, image: np.ndarray) -> Features:
        """Find the features of an image.

        Args:
            image: RGB image (height x width x 3, uint8).

        Returns:
            Features, without any entries if nothing was found.
        """
        keypoints, descriptors = self._find(ImageResizer.gray(image))
        if descriptors is None or len(keypoints) == 0:
            return Features()
        positions = cv2.KeyPoint.convert(keypoints)
        return Features(np.asarray(positions, np.float32).reshape(-1, 2), descriptors)

    @abstractmethod
    def _find(self, gray: np.ndarray) -> tuple[Sequence[cv2.KeyPoint], Any]:
        """Find the keypoints of an image and describe them.

        Args:
            gray: Gray image (height x width, uint8).

        Returns:
            Keypoints, and their descriptors with one row per keypoint or None.

        Raises:
            RuntimeError: This OpenCV does not contain the detector.
        """

    @staticmethod
    def _describe_with_freak(
        gray: np.ndarray, keypoints: list[cv2.KeyPoint]
    ) -> tuple[Sequence[cv2.KeyPoint], Any]:
        """Compute FREAK descriptors, which MATLAB uses for corners and BRISK points.

        Args:
            gray: Gray image (height x width, uint8).
            keypoints: Keypoints with their sizes.

        Returns:
            Keypoints that could be described, and their descriptors or None.
        """
        if not keypoints:
            return [], None
        freak = cv2.xfeatures2d.FREAK.create(True, True, 7.0, 4)
        found, descriptors = freak.compute(gray, keypoints)
        return list(found), descriptors

    @staticmethod
    def _module(name: str) -> Any:
        """Find the module with a detector: OpenCV 5 moved some of them to the extra modules.

        Args:
            name: Name of the detector.

        Returns:
            ``cv2`` or ``cv2.xfeatures2d``.
        """
        return cv2 if hasattr(cv2, name) else cv2.xfeatures2d

    @staticmethod
    def _drop_weak(keypoints: Sequence[cv2.KeyPoint]) -> list[cv2.KeyPoint]:
        """Drop keypoints with less than 10% of the strongest response.

        Args:
            keypoints: Keypoints of an image.

        Returns:
            Remaining keypoints.
        """
        limit = 0.1 * max((point.response for point in keypoints), default=0.0)
        return [point for point in keypoints if point.response >= limit]

    @staticmethod
    def _octaves(gray: np.ndarray, wanted: int) -> int:
        """Compute the number of octaves that fit into the image.

        Args:
            gray: Gray image (height x width).
            wanted: Largest number of octaves.

        Returns:
            Number of octaves.
        """
        return min(wanted, math.floor(math.log2(min(gray.shape))))


class SiftDetector(FeatureDetector):
    """Scale-invariant features, the default."""

    def _find(self, gray: np.ndarray) -> tuple[Sequence[cv2.KeyPoint], Any]:
        """See the base class."""
        settings = self._settings
        layers = settings.layers_in_octave
        # OpenCV divides the contrast threshold by the layers. The precise upscaling is that of
        # MATLAB: without it all positions are 0.25 pixels off
        sift = cv2.SIFT.create(
            0,
            layers,
            settings.contrast_threshold * layers,
            settings.edge_threshold,
            settings.sigma,
            cv2.CV_32F,
            True,
        )
        return sift.detectAndCompute(gray, None)


class HarrisKernels(Kernels):
    """Corners as MATLAB finds them."""

    @Jit.serial
    def products(gray):
        """Compute the products of the gradient.

        Args:
            gray: Gray image with at least 3 rows and columns (uint8 array, height x width).

        Returns:
            Products xx, yy and xy (float32 array, height x width x 3).
        """
        height, width = gray.shape
        result = np.empty((height, width, 3), np.float32)
        for y in range(height):
            # The gradient of the border is that of the next inner pixel
            row = min(max(y, 1), height - 2)
            for x in range(width):
                col = min(max(x, 1), width - 2)
                right, left = np.int32(gray[row, col + 1]), np.int32(gray[row, col - 1])
                below, above = np.int32(gray[row + 1, col]), np.int32(gray[row - 1, col])
                dx = np.float32(right - left) / np.float32(255)
                dy = np.float32(below - above) / np.float32(255)
                result[y, x, 0] = dx * dx
                result[y, x, 1] = dy * dy
                result[y, x, 2] = dx * dy
        return result

    @Jit.serial
    def peaks(metric, limit):
        """Find the local maxima, column by column.

        Args:
            metric: Strength of a corner at each pixel (float32 array, height x width).
            limit: Smallest strength (float32).

        Returns:
            List with x, y and strength of each maximum, with fractions of pixels.
        """
        height, width = metric.shape
        found = []
        for x in range(1, width - 1):
            for y in range(1, height - 1):
                m = metric[y - 1 : y + 2, x - 1 : x + 2]
                center = m[1, 1]
                if center < limit or m.max() > center:
                    continue
                # Peak of a parabolic surface fitted to the nine values
                left = m[0, 0] + m[1, 0] + m[2, 0]
                right = m[0, 2] + m[1, 2] + m[2, 2]
                top = m[0, 0] + m[0, 1] + m[0, 2]
                bottom = m[2, 0] + m[2, 1] + m[2, 2]
                xx = (left + right - 2 * (m[0, 1] + center + m[2, 1])) / 3
                yy = (top + bottom - 2 * (m[1, 0] + center + m[1, 2])) / 3
                xy = (m[0, 0] + m[2, 2] - m[0, 2] - m[2, 0]) / 4
                gx, gy = (right - left) / 6, (bottom - top) / 6
                determinant = xx * yy - xy * xy
                dx = dy = 0.0
                if determinant != 0:
                    dx = (xy * gy - yy * gx) / determinant
                    dy = (xy * gx - xx * gy) / determinant
                    if not (abs(dx) < 1 and abs(dy) < 1):
                        dx = dy = 0.0
                found.append((x + dx, y + dy, np.float64(center)))
        return found


class HarrisDetector(FeatureDetector):
    """Harris corners found by own code that follows MATLAB, with FREAK descriptors."""

    def _find(self, gray: np.ndarray) -> tuple[Sequence[cv2.KeyPoint], Any]:
        """See the base class."""
        if min(gray.shape) < 3:
            return [], None
        products = cv2.GaussianBlur(
            HarrisKernels.products(gray), (5, 5), 5 / 3, None, 5 / 3, cv2.BORDER_REPLICATE
        )
        xx, yy, xy = products[..., 0], products[..., 1], products[..., 2]
        trace = xx + yy
        metric = xx * yy - xy * xy - np.float32(0.04) * trace * trace
        strongest = float(metric.max())
        if strongest <= 0:
            return [], None
        corners = [
            cv2.KeyPoint(x, y, self.CORNER_SIZE, -1, strength)
            for x, y, strength in HarrisKernels.peaks(metric, np.float32(0.01 * strongest))
        ]
        return self._describe_with_freak(gray, corners)


class FastDetector(FeatureDetector):
    """FAST corners with FREAK descriptors."""

    def _find(self, gray: np.ndarray) -> tuple[Sequence[cv2.KeyPoint], Any]:
        """See the base class."""
        fast = cv2.FastFeatureDetector.create(self.MIN_CONTRAST, True)
        corners = self._drop_weak(fast.detect(gray, None))
        for corner in corners:
            corner.size = self.CORNER_SIZE
        return self._describe_with_freak(gray, corners)


class SurfDetector(FeatureDetector):
    """SURF features. The packages of OpenCV on PyPI do not contain them."""

    def _find(self, gray: np.ndarray) -> tuple[Sequence[cv2.KeyPoint], Any]:
        """See the base class."""
        try:
            surf = cv2.xfeatures2d.SURF.create(1000, 8, 2, False, False)
        except (AttributeError, cv2.error) as error:
            raise RuntimeError(
                "This OpenCV was built without SURF. Build OpenCV with OPENCV_ENABLE_NONFREE, "
                "or choose another setting features.detector."
            ) from error
        return surf.detectAndCompute(gray, None)


class BriskDetector(FeatureDetector):
    """BRISK points with FREAK descriptors."""

    def _find(self, gray: np.ndarray) -> tuple[Sequence[cv2.KeyPoint], Any]:
        """See the base class."""
        brisk = self._module("BRISK").BRISK.create(self.MIN_CONTRAST, self._octaves(gray, 4))
        points = self._drop_weak(brisk.detect(gray, None))
        for point in points:
            point.size *= 1.5  # from the BRISK to the FREAK pattern
        return self._describe_with_freak(gray, points)


class OrbDetector(FeatureDetector):
    """Oriented FAST points with rotated BRIEF descriptors."""

    def _find(self, gray: np.ndarray) -> tuple[Sequence[cv2.KeyPoint], Any]:
        """See the base class."""
        patch = 31
        fitting = math.floor(math.log(min(gray.shape) / (2 * patch + 1)) / math.log(1.2)) + 1
        if fitting < 1:
            return [], None
        orb = cv2.ORB.create(
            gray.size, 1.2, min(8, fitting), patch, 0, 2, cv2.ORB_HARRIS_SCORE, patch, 20
        )
        return orb.detectAndCompute(gray, None)


class KazeDetector(FeatureDetector):
    """KAZE features."""

    def _find(self, gray: np.ndarray) -> tuple[Sequence[cv2.KeyPoint], Any]:
        """See the base class."""
        octaves = self._octaves(gray, 3)
        if octaves < 1:
            return [], None
        # Two steps, as in MATLAB: OpenCV gives other descriptors when it does both at once
        diffusivity = 1  # DIFF_PM_G2, which has another name in every version of OpenCV
        kaze = self._module("KAZE").KAZE.create(False, False, 0.0001, octaves, 4, diffusivity)
        keypoints = kaze.detect(gray, None)
        found, descriptors = kaze.compute(gray, keypoints)
        return list(found), descriptors
