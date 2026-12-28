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
        return len(self.points_i)

    def spread(self, most: float) -> np.ndarray:
        """Indices of at most `most` matches, spread out over the list, the same in every run."""
        count = len(self)
        if count <= most:
            return np.arange(count)
        kept = max(1, int(most))
        if kept == 1:
            return np.array([count - 1])
        return np.unique(np.floor(np.arange(kept) * ((count - 1) / (kept - 1)) + 0.5).astype(int))

    @staticmethod
    def match_counts(links: Sequence[LinkedPoints], images: int) -> np.ndarray:
        """Number of matches between every two images."""
        counts = np.zeros((images, images), np.int64)
        for link in links:
            counts[link.i, link.j] += len(link)
            counts[link.j, link.i] += len(link)
        return counts

    @staticmethod
    def homography_between(links: Sequence[LinkedPoints], to: int, start: int) -> np.ndarray:
        """Homography from image `start` to image `to`; not finite if they are not linked."""
        for link in links:
            if (link.i, link.j) == (to, start):
                return link.homography
            if (link.i, link.j) == (start, to):
                return np.linalg.inv(link.homography)
        return np.full((3, 3), np.nan)
