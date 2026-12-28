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
        """Create a camera with the principal point in the image center.

        Args:
            focal: Focal length in pixels.
            size: Height and width of the image in pixels.
            rotation: Rotation from the world to the camera (3 x 3); None: not rotated.

        Returns:
            Camera.
        """
        x, y = cls.principal_point(size)
        intrinsics = np.array([[focal, 0, x], [0, focal, y], [0, 0, 1]], np.float64)
        return cls(intrinsics, np.eye(3) if rotation is None else rotation)

    @staticmethod
    def principal_point(size: Size) -> tuple[float, float]:
        """Compute the principal point of an image, the same as in the MATLAB version.

        Args:
            size: Height and width of the image in pixels.

        Returns:
            Position x, y in pixels.
        """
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
        """Copy the camera with another focal length and rotation.

        Args:
            focal: Focal length in pixels.
            rotation: Rotation from the world to the camera (3 x 3).

        Returns:
            New camera.
        """
        intrinsics = self.intrinsics.copy()
        intrinsics[0, 0] = intrinsics[1, 1] = focal
        return Camera(intrinsics, rotation, self.plane_homography, self.flat_motion)

    @staticmethod
    def scaled(
        cameras: Sequence[Camera], reference: int, before: Sequence[Size], after: Sequence[Size]
    ) -> list[Camera]:
        """Adapt cameras to images of another size.

        Args:
            cameras: Cameras of the images.
            reference: Index of the image that defines the plane of a flat scene.
            before: Height and width of each image for which the cameras were found.
            after: Height and width of each image that will be used.

        Returns:
            New cameras.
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
        """Find the name of the camera motion.

        Args:
            requested: Value of the setting ``panorama.cameraMotion``.

        Returns:
            The setting, or the detected motion for ``auto``.
        """
        if requested != "auto":
            return requested
        return self.cameras[0].flat_motion if self.is_planar else "rotating"
