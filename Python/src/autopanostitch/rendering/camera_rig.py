"""The cameras of a panorama and the directions that they see."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from typing import NamedTuple

import numpy as np

from autopanostitch.utils.algebra import Plane

from .camera import Camera, Size


class Bounds(NamedTuple):
    """Range of the azimuth in radians, and of the elevation or the height."""

    azimuth_low: float
    azimuth_high: float
    low: float
    high: float


class CameraRig:
    """Several cameras at the same place."""

    COLUMNS, ROWS = 48, 32  # grid of rays through each image
    BINS = 3600  # of 0.1 degrees, for the search of a gap

    def __init__(self, cameras: Sequence[Camera], sizes: Sequence[Size]) -> None:
        """Initialize the rig.

        Args:
            cameras: Camera of each image.
            sizes: Height and width of each image in pixels.
        """
        self.cameras = list(cameras)
        self.sizes = list(sizes)

    @property
    def is_planar(self) -> bool:
        """Whether the images show a flat scene."""
        return self.cameras[0].is_planar

    def rays(self, edge_points: int = 0) -> np.ndarray:
        """Compute world rays through a grid of each image.

        Args:
            edge_points: Number of further rays through each edge of an image.

        Returns:
            Rays that are not normalized (images x rays x 3).
        """
        x, y = np.meshgrid(np.linspace(0, 1, self.COLUMNS), np.linspace(0, 1, self.ROWS))
        parts = [np.column_stack([x.ravel(), y.ravel()])]
        if edge_points > 0:
            along = np.linspace(0, 1, edge_points)
            start, end = np.zeros(edge_points), np.ones(edge_points)
            edges = (along, start), (along, end), (start, along), (end, along)
            parts += map(np.column_stack, edges)
        pixels = np.column_stack([np.concatenate(parts), np.ones(sum(map(len, parts)))])
        result = np.empty((len(self.cameras), *pixels.shape))
        for k, (camera, size) in enumerate(zip(self.cameras, self.sizes, strict=True)):
            scale = np.array([size[1] - 1, size[0] - 1, 1])
            to_world = camera.rotation.T @ np.linalg.inv(camera.intrinsics)
            result[k] = (pixels * scale) @ to_world.T
        return result

    def bounds(self, *, as_height: bool = False) -> Bounds:
        """Compute the bounds of all rays.

        Args:
            as_height: Whether to give the height on a cylinder of radius 1 instead of the elevation
                in radians.

        Returns:
            Bounds.
        """
        x, y, z = np.moveaxis(self.rays(), -1, 0)
        azimuth, radius = np.arctan2(x, z), np.hypot(x, z)
        elevation = y / radius if as_height else np.arctan2(y, radius)
        return Bounds(*(float(f(v)) for v in (azimuth, elevation) for f in (np.min, np.max)))

    def turned(self, view: np.ndarray) -> CameraRig:
        """Turn the world.

        Args:
            view: Rotation from the old to the new world (3 x 3).

        Returns:
            New rig.
        """
        cameras = [replace(camera, rotation=camera.rotation @ view.T) for camera in self.cameras]
        return CameraRig(cameras, self.sizes)

    def with_seam_in_gap(self) -> CameraRig:
        """Turn the world about the vertical axis so that no image is cut at 180 degrees.

        The cut then lies in the widest gap between the images.

        Returns:
            Turned rig, or the rig itself if there is no gap or no image at the cut.
        """
        width = 2 * math.pi / self.BINS
        is_covered = np.zeros(self.BINS, np.bool_)
        for camera, rays in zip(self.cameras, self.rays(), strict=True):
            # Azimuths of the image, measured from its optical axis
            axis = math.atan2(camera.rotation[2, 0], camera.rotation[2, 2])
            relative = np.arctan2(rays[:, 0], rays[:, 2]) - axis + math.pi
            relative = relative % (2 * math.pi) - math.pi
            first = math.floor((axis + relative.min() + math.pi) / width)
            last = math.floor((axis + relative.max() + math.pi) / width)
            is_covered[np.arange(first, last + 1) % self.BINS] = True
        if is_covered.all() or not is_covered[0] or not is_covered[-1]:
            return self
        # Widest run of empty bins; the first and the last bin are covered
        changes = np.flatnonzero(np.diff(is_covered))
        firsts, lasts = changes[::2] + 1, changes[1::2]
        widest = int((lasts - firsts).argmax())
        gap = (firsts[widest] + lasts[widest] + 1) / 2 * width - math.pi
        angle = math.pi - gap  # moves the gap to 180 degrees
        s, c = math.sin(angle), math.cos(angle)
        return self.turned(np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]))

    def view_toward(self, pitch: float | None = None) -> np.ndarray:
        """Compute a view toward the middle of all images.

        Args:
            pitch: Elevation of the view in radians; None: the middle of the images.

        Returns:
            Rotation from the world to the view (3 x 3).
        """
        # The bounds must not wrap around at 180 degrees
        shifted = self.with_seam_in_gap()
        bounds = shifted.bounds()
        t = (bounds.azimuth_low + bounds.azimuth_high) / 2
        p = (bounds.low + bounds.high) / 2 if pitch is None else pitch
        st, ct, sp, cp = math.sin(t), math.cos(t), math.sin(p), math.cos(p)
        view = np.array([[ct, 0, -st], [-sp * st, cp, -sp * ct], [cp * st, sp, cp * ct]])
        # Undo the turn through the first camera
        result: np.ndarray = view @ shifted.cameras[0].rotation.T @ self.cameras[0].rotation
        return result

    def span(self) -> float:
        """Compute the horizontal angle that all images cover.

        Returns:
            Angle in radians.
        """
        bounds = self.with_seam_in_gap().bounds()
        return bounds.azimuth_high - bounds.azimuth_low

    def exceeds_plane(self) -> bool:
        """Check whether some images cannot be shown on a plane.

        Returns:
            True if the images cover at least 180 degrees and one is not in front of the plane.
        """
        if self.span() < math.pi:
            return False
        axis = np.sum([camera.rotation[2] for camera in self.cameras], axis=0)
        # An image is in front of the plane when all four corners are
        for camera, size in zip(self.cameras, self.sizes, strict=True):
            corners = np.column_stack([Plane.corners(size), np.ones(4)])
            to_world = camera.rotation.T @ np.linalg.inv(camera.intrinsics)
            if (corners @ to_world.T @ axis <= 0).any():
                return True
        return False
