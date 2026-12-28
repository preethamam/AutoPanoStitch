"""Matched points for the adjustment."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass
class LinkedPoints:
    """Matched points of two images of one panorama."""

    i: int
    j: int
    #: From image j to image i.
    homography: np.ndarray
    #: Rows x, y.
    points_i: np.ndarray
    points_j: np.ndarray

    def __len__(self) -> int:
        """Return the number of matches."""
        return len(self.points_i)

    def spread(self, most: float) -> np.ndarray:
        """Choose matches that are spread out over the list, the same in every run.

        Args:
            most: Largest number of matches.

        Returns:
            Sorted indices of the matches.
        """
        count = len(self)
        if count <= most:
            return np.arange(count)
        kept = max(1, int(most))
        if kept == 1:
            return np.array([count - 1])
        return np.unique(np.floor(np.arange(kept) * ((count - 1) / (kept - 1)) + 0.5).astype(int))

    @staticmethod
    def match_counts(links: Sequence[LinkedPoints], images: int) -> np.ndarray:
        """Count the matches between every two images.

        Args:
            links: Matched points of the linked image pairs.
            images: Number of images.

        Returns:
            Symmetric matrix with the number of matches (images x images).
        """
        counts = np.zeros((images, images), np.int64)
        for link in links:
            counts[link.i, link.j] += len(link)
            counts[link.j, link.i] += len(link)
        return counts

    @staticmethod
    def homography_between(links: Sequence[LinkedPoints], to: int, start: int) -> np.ndarray:
        """Find the homography between two images.

        Args:
            links: Matched points of the linked image pairs.
            to: Index of the target image.
            start: Index of the start image.

        Returns:
            Homography from image `start` to image `to` (3 x 3), NaN if they are not linked.
        """
        for link in links:
            if (link.i, link.j) == (to, start):
                return link.homography
            if (link.i, link.j) == (start, to):
                return np.linalg.inv(link.homography)
        return np.full((3, 3), np.nan)
