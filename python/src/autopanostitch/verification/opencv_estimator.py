"""Robust estimation with OpenCV."""

from __future__ import annotations

import cv2
import numpy as np

from autopanostitch.utils.random_stream import RandomStream

from .homography_estimator import Homography, HomographyEstimator
from .ransac_estimator import RansacKernels


class OpenCvEstimator(HomographyEstimator):
    """Robust fit with the functions of OpenCV, set up like estgeotform2d of MATLAB."""

    def _estimate(
        self, source: np.ndarray, target: np.ndarray, random: RandomStream
    ) -> Homography | None:
        """See the base class."""
        trials = min(self._max_trials, 2**31 - 1)
        limit = self._max_distance
        # OpenCV fails for several points at the same place instead of finding nothing
        try:
            if self._kind == "projective":
                model, mask = cv2.findHomography(source, target, self._options(trials, random))
            elif self._kind == "affine":
                model, mask = cv2.estimateAffine2D(
                    source, target, params=self._options(trials, random)
                )
            elif self._kind == "translation":
                shift, mask = cv2.estimateTranslation2D(
                    source, target, None, cv2.RANSAC, limit, trials, self._confidence
                )
                model = np.column_stack([np.eye(2), np.ravel(shift)[:2]])
            else:
                model, mask = cv2.estimateAffinePartial2D(
                    source, target, None, cv2.RANSAC, limit, trials, self._confidence
                )
        except cv2.error:
            return None
        if model is None or mask is None or mask.size != len(source):
            return None

        matrix = np.eye(3)
        matrix[: len(model)] = model
        result = Homography(matrix, mask.ravel() != 0)
        if self._kind == "rigid" and result.inliers >= self.sample_size:
            self._make_rigid(source, target, result)
        if result.inliers < self.sample_size or not np.isfinite(result.matrix).all():
            return None
        return result

    def _options(self, trials: int, random: RandomStream) -> cv2.UsacParams:
        """Set up USAC_DEFAULT with our random numbers.

        It scores with MSAC, as estgeotform2d does.

        Args:
            trials: Largest number of trials.
            random: Random numbers of this pair.

        Returns:
            Options for the functions of OpenCV.
        """
        options = cv2.UsacParams()
        options.confidence = self._confidence
        options.maxIterations = trials
        options.threshold = self._max_distance
        options.score = cv2.SCORE_METHOD_MSAC
        options.sampler = cv2.SAMPLING_UNIFORM
        options.loMethod = cv2.LOCAL_OPTIM_INNER_AND_ITER_LO
        options.randomGeneratorState = random.below(2**31 - 1)
        return options

    def _make_rigid(self, source: np.ndarray, target: np.ndarray, result: Homography) -> None:
        """Fit a transform without scale to the inliers of a similarity.

        OpenCV has no robust fit without scale.

        Args:
            source: Points in the first image, rows x, y.
            target: The same points in the second image, rows x, y.
            result: Similarity, which is replaced by the rigid transform and its inliers.
        """
        used = result.is_inlier
        result.matrix = RansacKernels.fit_rigid(source[used], target[used])
        mapped = source @ result.matrix[:2, :2].T + result.matrix[:2, 2]
        result.is_inlier = np.linalg.norm(mapped - target, axis=1) < self._max_distance
