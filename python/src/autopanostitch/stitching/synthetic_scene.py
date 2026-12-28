"""Photos of an artificial scene, to prepare and test the program."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from autopanostitch.output.image_writer import ImageWriter
from autopanostitch.rendering.camera import Camera, Size


class SyntheticScene:
    """A sphere around the camera, or a wall, with random spots of many sizes."""

    def __init__(self, seed: int = 0, height: int = 1400) -> None:
        """Paint the scene; it is twice as wide as it is high.

        Args:
            seed: Seed of the random spots.
            height: Height of the texture in pixels.
        """
        self.texture = self._paint(np.random.default_rng(seed), height, 2 * height)

    @staticmethod
    def _paint(random: np.random.Generator, height: int, width: int) -> np.ndarray:
        """Paint random circles and boxes.

        Args:
            random: Random numbers.
            height: Height of the texture in pixels.
            width: Width of the texture in pixels.

        Returns:
            Texture (height x width x 3, uint8).
        """
        texture = np.full((height, width, 3), 128, np.uint8)
        for radius, count in ((80, 200), (30, 1500), (12, 7000), (5, 24000)):
            for _ in range(count * height // 1400):
                x, y = int(random.integers(width)), int(random.integers(height))
                size = max(2, int(radius * random.uniform(0.5, 1.5)))
                color = tuple(random.integers(0, 256, 3).tolist())
                if random.random() < 0.5:
                    cv2.circle(texture, (x, y), size, color, -1, cv2.LINE_AA)
                else:
                    corner = x + size, y + int(size * random.uniform(0.5, 1.5))
                    cv2.rectangle(texture, (x, y), corner, color, -1)
        return cv2.GaussianBlur(texture, (0, 0), 0.8)

    def photo(self, camera: Camera) -> np.ndarray:
        """Take a photo from the middle of the sphere.

        Args:
            camera: Camera, whose principal point decides the size of the photo.

        Returns:
            Photo (height x width x 3, uint8).
        """
        height, width = (
            round(2 * camera.intrinsics[1, 2] + 2),
            round(2 * camera.intrinsics[0, 2] + 2),
        )
        x, y = np.meshgrid(np.arange(width), np.arange(height))
        pixels = np.stack([x, y, np.ones_like(x)], axis=-1)
        rays = pixels @ np.linalg.inv(camera.intrinsics).T @ camera.rotation
        rows, columns = self.texture.shape[:2]
        azimuth = np.arctan2(rays[..., 0], rays[..., 2])
        elevation = np.arctan2(rays[..., 1], np.hypot(rays[..., 0], rays[..., 2]))
        return self._sample(
            (azimuth / (2 * math.pi) + 0.5) * columns, (elevation / math.pi + 0.5) * rows
        )

    def flat_photo(self, to_wall: np.ndarray, size: Size) -> np.ndarray:
        """Take a photo of the wall.

        Args:
            to_wall: Homography from the photo to the texture (3 x 3).
            size: Height and width of the photo in pixels.

        Returns:
            Photo (height x width x 3, uint8).
        """
        x, y = np.meshgrid(np.arange(size[1]), np.arange(size[0]))
        at = np.stack([x, y, np.ones_like(x)], axis=-1) @ to_wall.T
        return self._sample(at[..., 0] / at[..., 2], at[..., 1] / at[..., 2])

    def _sample(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Interpolate the texture, which repeats at its borders.

        Args:
            x: Column in the texture for each pixel.
            y: Row in the texture for each pixel.

        Returns:
            Colors with the shape of `x` and three channels.
        """
        maps = x.astype(np.float32), y.astype(np.float32)
        return cv2.remap(self.texture, *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)

    @staticmethod
    def cameras(
        yaws: Sequence[float], focal: float = 500, size: Size = (360, 480), pitch: float = 0
    ) -> list[Camera]:
        """Create cameras that look in different directions.

        Args:
            yaws: Horizontal angle of each camera in degrees.
            focal: Focal length in pixels.
            size: Height and width of the photos in pixels.
            pitch: Vertical angle of all cameras in degrees.

        Returns:
            One camera per angle.
        """
        result = []
        p = math.radians(pitch)
        tilt = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
        for yaw in np.radians(yaws):
            c, s = math.cos(yaw), math.sin(yaw)
            turn = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
            result.append(Camera.from_focal(focal, size, tilt @ turn))
        return result

    @staticmethod
    def save(photos: Sequence[np.ndarray], folder: Path) -> Path:
        """Write photos as PNG files.

        Args:
            photos: Photos (height x width x 3, uint8).
            folder: Folder for the files, which is created if it does not exist.

        Returns:
            The folder.
        """
        folder.mkdir(parents=True, exist_ok=True)
        for number, photo in enumerate(photos, 1):
            ImageWriter(95).write(photo, folder / f"photo_{number:03d}.png")
        return folder
