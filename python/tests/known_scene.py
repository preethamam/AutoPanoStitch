"""Images of a known scene with the true matches."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from autopanostitch.images.image import Features, Image, ImagePair
from autopanostitch.rendering.camera import Camera


class KnownScene:
    """A camera that turns about a vertical axis."""

    def __init__(
        self,
        angles: Sequence[float],
        focal: float = 500,
        size: tuple[int, int] = (300, 400),
        noise: float = 0,
    ) -> None:
        random = np.random.default_rng(4)
        count = len(angles)
        azimuth = np.radians(random.uniform(min(angles) - 40, max(angles) + 40, 400 * count))
        height = random.uniform(-0.4, 0.4, len(azimuth))
        rays = np.column_stack([np.sin(azimuth), height, np.cos(azimuth)])
        self.sizes = [size] * count
        self.cameras: list[Camera] = []
        self.images: list[Image] = []
        self.links: list[ImagePair] = []
        seen = np.full((count, len(rays)), -1)
        for i, angle in enumerate(angles):
            camera = Camera.from_focal(focal, size, self.turn(angle))
            points = rays @ (camera.intrinsics @ camera.rotation).T
            with np.errstate(divide="ignore"):
                x, y = points[:, 0] / points[:, 2], points[:, 1] / points[:, 2]
            shown = np.flatnonzero(
                (points[:, 2] > 0) & (x >= 0) & (y >= 0) & (x <= size[1] - 1) & (y <= size[0] - 1)
            )
            seen[i, shown] = np.arange(len(shown))
            keypoints = np.column_stack([x, y])[shown] + noise * random.normal(size=(len(shown), 2))
            image = Image(f"{i}.png", self.spots(size, i), Features(keypoints.astype(np.float32)))
            self.cameras.append(camera)
            self.images.append(image)
        for pair in ImagePair.all(count):
            common = (seen[pair.i] >= 0) & (seen[pair.j] >= 0)
            if np.count_nonzero(common) >= 20:
                matches = np.column_stack([seen[pair.i, common], seen[pair.j, common]])
                pair.matches = matches.astype(np.int32)
                pair.homography = self.homography(pair.i, pair.j)
                self.links.append(pair)

    @staticmethod
    def turn(angle: float) -> np.ndarray:
        """Rotation of a camera that looks to the right by an angle in degrees."""
        c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        return np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])

    def homography(self, i: int, j: int) -> np.ndarray:
        """True homography from image j to image i."""
        a, b = self.cameras[i], self.cameras[j]
        return a.intrinsics @ a.rotation @ b.rotation.T @ np.linalg.inv(b.intrinsics)

    @staticmethod
    def spots(size: tuple[int, int], seed: int) -> np.ndarray:
        """Image with smooth spots of random colors."""
        step = 15
        random = np.random.default_rng(100 + seed)
        spots = random.uniform(60, 190, (size[0] // step + 2, size[1] // step + 2, 3))
        y, x = np.arange(size[0]), np.arange(size[1])
        i, j = np.ix_(y // step, x // step)
        v, u = (y % step / step)[:, None, None], (x % step / step)[None, :, None]
        above = (1 - u) * spots[i, j] + u * spots[i, j + 1]
        below = (1 - u) * spots[i + 1, j] + u * spots[i + 1, j + 1]
        return ((1 - v) * above + v * below).astype(np.uint8)
