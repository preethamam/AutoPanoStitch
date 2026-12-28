"""Cameras and panoramas."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

#: Height and width of an image in pixels.
Size = tuple[int, int]


@dataclass
class Camera:
    """Position of one image: a rotating camera, or an image of a flat scene."""

    #: Maps directions in the camera to pixels.
    intrinsics: np.ndarray = field(default_factory=lambda: np.eye(3))
    #: From the world to the camera; x points right, y down and z forward.
    rotation: np.ndarray = field(default_factory=lambda: np.eye(3))
    #: Flat scenes: homography from the image to the plane of the reference image.
    plane_homography: np.ndarray = field(default_factory=lambda: np.eye(3))
    #: Flat scenes: translation, planar, planarSkew or planarPerspective; otherwise empty.
    flat_motion: str = ""

    @classmethod
    def from_focal(cls, focal: float, size: Size, rotation: np.ndarray | None = None) -> Camera:
        """Camera with a focal length in pixels and the principal point in the image center."""
        x, y = cls.principal_point(size)
        intrinsics = np.array([[focal, 0, x], [0, focal, y], [0, 0, 1]], np.float64)
        return cls(intrinsics, np.eye(3) if rotation is None else rotation)

    @staticmethod
    def principal_point(size: Size) -> tuple[float, float]:
        """Principal point x, y of an image, the same as in the MATLAB version."""
        return size[1] / 2 - 1, size[0] / 2 - 1

    @property
    def focal(self) -> float:
        """Focal length in pixels."""
        return float(self.intrinsics[0, 0])

    @property
    def is_planar(self) -> bool:
        """Whether the image belongs to a flat scene."""
        return bool(self.flat_motion)

    def with_focal(self, focal: float, rotation: np.ndarray) -> Camera:
        """The same camera with another focal length and rotation."""
        intrinsics = self.intrinsics.copy()
        intrinsics[0, 0] = intrinsics[1, 1] = focal
        return Camera(intrinsics, rotation, self.plane_homography, self.flat_motion)

    @staticmethod
    def scaled(
        cameras: Sequence[Camera], reference: int, before: Sequence[Size], after: Sequence[Size]
    ) -> list[Camera]:
        """The same cameras for images of another size.

        `reference` is the image that defines the plane of a flat scene.
        """

        def scaling(k: int) -> np.ndarray:
            x, y = after[k][1] / before[k][1], after[k][0] / before[k][0]
            # The first pixel reaches from -0.5 to 0.5
            return np.array([[x, 0, 0.5 * (x - 1)], [0, y, 0.5 * (y - 1)], [0, 0, 1]])

        plane = scaling(reference)
        return [
            Camera(
                scaling(k) @ camera.intrinsics,
                camera.rotation,
                plane @ camera.plane_homography @ np.linalg.inv(scaling(k))
                if camera.is_planar
                else camera.plane_homography,
                camera.flat_motion,
            )
            for k, camera in enumerate(cameras)
        ]


@dataclass
class Panorama:
    """The images that form one panorama, with their cameras."""

    #: Number of the connected group of images, from 0.
    number: int
    #: Indices into the image set.
    images: list[int]
    #: One camera per entry of `images`.
    cameras: list[Camera] = field(default_factory=list)
    #: Reference image, as an index into `images`.
    reference: int = 0

    @property
    def is_planar(self) -> bool:
        """Whether the panorama shows a flat scene."""
        return bool(self.cameras) and self.cameras[0].is_planar

    def motion(self, requested: str) -> str:
        """The setting ``panorama.cameraMotion``, or the detected motion for ``auto``."""
        if requested != "auto":
            return requested
        return self.cameras[0].flat_motion if self.is_planar else "rotating"
