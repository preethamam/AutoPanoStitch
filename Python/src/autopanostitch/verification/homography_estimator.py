"""Robust estimation of the transform between two images."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from autopanostitch.settings.settings import VerificationSettings
from autopanostitch.utils.kernels import Jit, Kernels
from autopanostitch.utils.random_stream import RandomStream


@dataclass
class Homography:
    """Transform that maps points of one image to another image, and the points that fit."""

    matrix: np.ndarray
    #: One flag per point pair.
    is_inlier: np.ndarray

    @property
    def inliers(self) -> int:
        """Number of points that fit."""
        return int(np.count_nonzero(self.is_inlier))


class TrialKernels(Kernels):
    """Number of trials of a robust estimator."""

    @Jit.serial
    def needed(inliers, count, sample_size, confidence, most):
        """Trials after which a better transform is unlikely."""
        all_good = (inliers / count) ** sample_size
        # 1 - all_good would be 1, and its logarithm 0
        if all_good < 2.0**-52:
            return most
        needed = np.ceil(np.log(1 - confidence) / np.log(1 - all_good))
        return int(needed) if needed < most else most


class HomographyEstimator(ABC):
    """Fits a transform to point pairs that contain errors.

    The types of transforms are ``projective``, ``affine``, ``similarity``, ``rigid`` and
    ``translation``.
    """

    #: Point pairs that define a transform.
    SAMPLE_SIZES: ClassVar[dict[str, int]] = {
        "projective": 4,
        "affine": 3,
        "similarity": 2,
        "rigid": 2,
        "translation": 1,
    }

    def __init__(self, settings: VerificationSettings, kind: str = "projective") -> None:
        self._kind = kind
        self._max_trials = min(settings.max_trials, 1 << 31)
        self._max_distance = settings.max_distance
        self._confidence = settings.confidence / 100

    @staticmethod
    def create(settings: VerificationSettings, kind: str = "projective") -> HomographyEstimator:
        """Estimator chosen by the settings."""
        from .mlesac_estimator import MlesacEstimator
        from .opencv_estimator import OpenCvEstimator
        from .ransac_estimator import RansacEstimator

        if settings.use_opencv:
            return OpenCvEstimator(settings, kind)
        if settings.method == "mlesac":
            return MlesacEstimator(settings, kind)
        return RansacEstimator(settings, kind)

    @property
    def sample_size(self) -> int:
        """Point pairs that define a transform."""
        return self.SAMPLE_SIZES[self._kind]

    @property
    def _number(self) -> int:
        """Number of the type of transform for compiled code."""
        return list(self.SAMPLE_SIZES).index(self._kind)

    def estimate(
        self, source: np.ndarray, target: np.ndarray, random: RandomStream
    ) -> Homography | None:
        """Transform from `source` to `target` (rows x, y), or None if there is none."""
        if len(source) < self.sample_size:
            return None
        source = np.ascontiguousarray(source, np.float64)
        target = np.ascontiguousarray(target, np.float64)
        return self._estimate(source, target, random)

    @abstractmethod
    def _estimate(
        self, source: np.ndarray, target: np.ndarray, random: RandomStream
    ) -> Homography | None:
        """The same for enough points."""
