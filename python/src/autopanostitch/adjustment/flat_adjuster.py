"""Adjustment of flat scenes."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from autopanostitch.rendering.camera import Camera, Size
from autopanostitch.settings.settings import AdjustmentSettings
from autopanostitch.utils.algebra import Plane
from autopanostitch.utils.message_log import MessageLog

from .bundle_adjuster import BundleAdjuster
from .camera_initializer import CameraInitializer
from .homography_optimizer import FlatFit, HomographyOptimizer
from .linked_points import LinkedPoints
from .motion_model import MotionModel


class MotionChoice:
    """Chooses the simplest flat motion that explains the matches well.

    It uses the Bayesian information criterion.
    """

    MIN_SIGMA = 0.5  # noise of the keypoints in pixels
    MIN_DIFFERENCE = 10  # smaller differences are ties

    @classmethod
    def choose(cls, models: Sequence[MotionModel], fits: Sequence[FlatFit], log: MessageLog) -> int:
        """Choose the simplest motion whose score is close to the best one.

        Args:
            models: Motion models, sorted from general to simple.
            fits: Fit of each model.
            log: Receives the messages.

        Returns:
            Index of the chosen model.
        """
        numbers = 2 * fits[0].observations
        sigma = max(cls.MIN_SIGMA, math.sqrt(fits[0].cost / numbers))
        score = np.array(
            [
                fit.cost / sigma**2 + len(model.directions) * (fit.images - 1) * math.log(numbers)
                for model, fit in zip(models, fits, strict=True)
            ]
        )
        above = score - np.nanmin(np.where(np.isfinite(score), score, np.nan))
        good = np.flatnonzero(above < cls.MIN_DIFFERENCE)
        best = int(good[-1]) if len(good) > 0 else 0  # the homography if no score is usable
        entries = [f"{model.name} {value:.0f}" for model, value in zip(models, above, strict=True)]
        log.add(
            f"Flat motion chosen by BIC: {models[best].setting} (above the lowest BIC: "
            f"{', '.join(reversed(entries))})."
        )
        return best


class FlatAdjuster(BundleAdjuster):
    """Images of a flat scene: one homography per image instead of a rotating camera."""

    def __init__(self, settings: AdjustmentSettings, motion: str) -> None:
        """Initialize the adjuster for one motion.

        Args:
            settings: Settings of the adjustment.
            motion: Flat motion, or ``auto`` for the simplest one that explains the matches.
        """
        self._settings = settings
        self._motion = motion

    def adjust(
        self, links: Sequence[LinkedPoints], sizes: Sequence[Size], log: MessageLog
    ) -> tuple[list[Camera], int]:
        """See the base class."""
        seed = self.best_connected(LinkedPoints.match_counts(links, len(sizes)))
        return self.adjust_from(links, sizes, seed, log)[0], seed

    def adjust_from(
        self, links: Sequence[LinkedPoints], sizes: Sequence[Size], seed: int, log: MessageLog
    ) -> tuple[list[Camera], bool]:
        """Find the cameras for a given reference image.

        Args:
            links: Matched points of the linked image pairs.
            sizes: Height and width of each image in pixels.
            seed: Index of the reference image.
            log: Receives the messages.

        Returns:
            One camera per image, and whether all images have a plausible shape.
        """
        start = CameraInitializer(self._settings).initialize(links, sizes, seed, log)

        def fit(model: MotionModel) -> FlatFit:
            result = HomographyOptimizer(model, self._settings).refine(
                links, sizes, seed, start.to_seed
            )
            if self._settings.verbose:
                log.add(
                    f"Flat scene ({model.name}): RMSE {result.rmse_start:.4f} px at the start, "
                    f"{result.rmse:.4f} px after {result.iterations} iterations"
                )
            return result

        def cameras_of(model: MotionModel, result: FlatFit) -> list[Camera]:
            return [
                replace(camera, plane_homography=matrix, flat_motion=model.setting)
                for camera, matrix in zip(start.cameras, result.to_seed, strict=True)
            ]

        if self._motion == "auto":
            models = MotionModel.simpler_than("planarPerspective", True)
            fits = [fit(model) for model in models]
            best = MotionChoice.choose(models, fits, log)
            cameras = cameras_of(models[best], fits[best])
            return cameras, self._is_sane(cameras, sizes, log)

        models = MotionModel.simpler_than(self._motion, False)
        for number, model in enumerate(models):
            found = fit(model)
            log.add(
                f"Flat scene bundle adjustment ({model.name}): RMSE {found.rmse:.3f} pixels "
                f"({found.iterations} LM iters)"
            )
            cameras = cameras_of(model, found)
            if self._is_sane(cameras, sizes, log):
                return cameras, True
            if number + 1 < len(models):
                log.add(f"Trying the simpler {models[number + 1].name} model.")
        log.warn(
            f'The images do not fit the camera motion "{self._motion}" well. The panorama may be '
            "distorted."
        )
        return cameras, False

    @classmethod
    def _is_sane(cls, cameras: Sequence[Camera], sizes: Sequence[Size], log: MessageLog) -> bool:
        """Check whether all images keep their orientation and roughly their size.

        Args:
            cameras: Cameras with their homographies.
            sizes: Height and width of each image in pixels.
            log: Receives a message about the implausible images.

        Returns:
            True if all images are plausible.
        """
        bad = [
            str(number)
            for number, (camera, size) in enumerate(zip(cameras, sizes, strict=True), 1)
            if not cls._is_plausible(camera.plane_homography, size)
        ]
        if bad:
            log.add(
                "Planar solution rejected: degenerate homographies for image(s) "
                f"[{' '.join(bad)}] (weak link between image groups, or not a flat scene)."
            )
        return not bad

    @staticmethod
    def _is_plausible(homography: np.ndarray, size: Size) -> bool:
        """Check whether a homography keeps an image convex and its area within a factor of 5.

        Args:
            homography: Homography of the image (3 x 3).
            size: Height and width of the image in pixels.

        Returns:
            True if the mapped image is plausible.
        """
        corners = Plane.corners(size)
        depth = corners @ homography[2, :2] + homography[2, 2]
        if not np.isfinite(homography).all() or not (depth * depth[0] > 0).all():
            return False
        points = Plane.map(homography, corners)
        sides = np.roll(points, -1, axis=0) - points
        after = np.roll(sides, -1, axis=0)
        # All turns at the corners must have the same direction
        turns = sides[:, 0] * after[:, 1] - sides[:, 1] * after[:, 0]
        x, y = points.T
        area = abs((x * np.roll(y, -1) - np.roll(x, -1) * y).sum()) / 2
        ratio = area / (size[0] * size[1])
        return bool(((turns > 0).all() or (turns < 0).all()) and 0.2 <= ratio <= 5)
