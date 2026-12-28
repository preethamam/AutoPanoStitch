"""Images, their features and pairs of images."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Features:
    """Features of one image: row k of both arrays belongs together."""

    #: Positions x, y in pixels; the center of the first pixel is (0, 0).
    keypoints: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), np.float32))
    #: One row per feature: numbers (float32), or bits (uint8) for the Hamming distance.
    descriptors: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), np.float32))

    def __len__(self) -> int:
        """Return the number of features."""
        return len(self.keypoints)


@dataclass
class Image:
    """One input image."""

    #: File name with extension.
    name: str
    #: RGB image (height, width, 3) of bytes, reduced to the size limits.
    pixels: np.ndarray
    features: Features = field(default_factory=Features)
    #: Image at its original size, if it is needed for the panorama.
    original: np.ndarray | None = None

    @property
    def size(self) -> tuple[int, int]:
        """Height and width of the reduced image."""
        return self.pixels.shape[0], self.pixels.shape[1]


@dataclass
class ImagePair:
    """Two images i < j with their matches."""

    i: int
    j: int
    #: One match per row: index into the features of image i, and of image j.
    matches: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), np.int32))
    #: Homography from image j to image i; only of verified pairs.
    homography: np.ndarray = field(default_factory=lambda: np.eye(3))

    @staticmethod
    def number(i: int, j: int) -> int:
        """Compute the position of a pair in the list of all pairs, which is sorted by j, then i.

        Args:
            i: Index of the first image.
            j: Index of the second image, larger than `i`.

        Returns:
            Position from 0.
        """
        return i + j * (j - 1) // 2

    @staticmethod
    def all(count: int) -> list[ImagePair]:
        """List all pairs of images.

        Args:
            count: Number of images.

        Returns:
            Pairs without matches, sorted by j, then i.
        """
        return [ImagePair(i, j) for j in range(1, count) for i in range(j)]
