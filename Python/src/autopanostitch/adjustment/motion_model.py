"""How the images of a flat scene can change from one picture to the next."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import ClassVar

import numpy as np


class MotionModel(ABC):
    """A group of homographies."""

    #: Name for the messages.
    name: ClassVar[str]
    #: Name in the setting ``panorama.cameraMotion``.
    setting: ClassVar[str]
    #: Directions in which the homographies change, one per parameter: lists of the entries
    #: (row, column, value) that are not 0.
    directions: ClassVar[Sequence[Sequence[tuple[int, int, int]]]]

    def basis(self, sigma: float, size: float) -> np.ndarray:
        """Scale the directions to their expected size.

        Args:
            sigma: Expected change of the numbers without unit.
            size: Typical image size in pixels.

        Returns:
            One matrix per parameter (parameters x 3 x 3).
        """
        result = np.zeros((len(self.directions), 3, 3))
        for matrix, entries in zip(result, self.directions, strict=True):
            for row, column, value in entries:
                scale = size if column == 2 else 1 / size if row == 2 else 1.0
                matrix[row, column] = value * sigma * scale
        return result

    @abstractmethod
    def fit(self, source: np.ndarray, target: np.ndarray) -> np.ndarray | None:
        """Fit the motion between matched points by least squares.

        Args:
            source: Points in the first image, rows x, y.
            target: The same points in the second image, rows x, y.

        Returns:
            Homography from `source` to `target` (3 x 3), or None if the measured homographies
            already belong to the model.
        """

    @staticmethod
    def simpler_than(motion: str, with_translation: bool) -> list[MotionModel]:
        """List the model of a setting and all simpler ones.

        Args:
            motion: Flat motion as in the setting ``panorama.cameraMotion``.
            with_translation: Whether to include the pure translation if it is not the motion
                itself.

        Returns:
            Models from general to simple.
        """
        models = [ProjectiveMotion(), AffineMotion(), SimilarityMotion()]
        if with_translation or motion == TranslationMotion.setting:
            models.append(TranslationMotion())
        names = [model.setting for model in models]
        return models[names.index(motion) :]


class TranslationMotion(MotionModel):
    """Shift."""

    name = "translation"
    setting = "translation"
    directions = (((0, 2, 1),), ((1, 2, 1),))

    def fit(self, source: np.ndarray, target: np.ndarray) -> np.ndarray | None:
        """See the base class."""
        matrix = np.eye(3)
        matrix[:2, 2] = (target - source).mean(axis=0)
        return matrix


class SimilarityMotion(MotionModel):
    """Shift, rotation and scale."""

    name = "similarity"
    setting = "planar"
    directions = (((0, 0, 1), (1, 1, 1)), ((1, 0, 1), (0, 1, -1)), ((0, 2, 1),), ((1, 2, 1),))

    def fit(self, source: np.ndarray, target: np.ndarray) -> np.ndarray | None:
        """See the base class."""
        # Closed solution around the centers of the points
        center, target_center = source.mean(axis=0), target.mean(axis=0)
        a, b = source - center, target - target_center
        cosine = (a * b).sum() / (a * a).sum()
        sine = (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum() / (a * a).sum()
        matrix = np.eye(3)
        matrix[:2, :2] = [[cosine, -sine], [sine, cosine]]
        matrix[:2, 2] = target_center - matrix[:2, :2] @ center
        return matrix


class AffineMotion(MotionModel):
    """Similarity and skew."""

    name = "affine"
    setting = "planarSkew"
    directions = tuple(((r, c, 1),) for r in range(2) for c in range(3))

    def fit(self, source: np.ndarray, target: np.ndarray) -> np.ndarray | None:
        """See the base class."""
        system = np.column_stack([source, np.ones(len(source))])
        matrix = np.eye(3)
        matrix[:2] = np.linalg.lstsq(system, target, rcond=None)[0].T
        return matrix


class ProjectiveMotion(MotionModel):
    """Any homography."""

    name = "projective"
    setting = "planarPerspective"
    directions = tuple(((r, c, 1),) for r in range(3) for c in range(3))[:8]

    def fit(self, source: np.ndarray, target: np.ndarray) -> np.ndarray | None:
        """See the base class."""
        return None
