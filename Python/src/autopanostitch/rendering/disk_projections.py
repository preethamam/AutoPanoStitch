"""Round projections."""

from __future__ import annotations

import math
from abc import abstractmethod

import numpy as np

from autopanostitch.utils.message_log import MessageLog

from .camera_rig import CameraRig
from .pixel_kernels import Rays
from .projection import Layout, Projection, RenderOptions


class DiskProjection(Projection):
    """The distance from the center depends only on the angle to the view."""

    def __init__(self, name: str, radius: float) -> None:
        """Initialize the projection.

        Args:
            name: Name as in the setting ``panorama.projection``.
            radius: Distance from the center that shows everything the projection can show.
        """
        super().__init__(name, is_transposed=False, is_stretched=False)
        self._radius = radius

    @abstractmethod
    def _distance(self, across: np.ndarray, along: np.ndarray) -> np.ndarray:
        """Compute the distance from the center.

        Args:
            across: Part of each ray across the view direction.
            along: Part of each ray along the view direction.

        Returns:
            Distances, NaN if a ray is hidden.
        """

    @abstractmethod
    def _depth(self, distance: np.ndarray) -> np.ndarray:
        """Compute the depth of the ray at a distance from the center.

        Args:
            distance: Distances from the center.

        Returns:
            Third coordinate of the rays whose first two are the surface position.
        """

    def to_surface(self, rays: np.ndarray) -> np.ndarray:
        """See the base class."""
        across = np.hypot(rays[..., 0], rays[..., 1])
        scale = self._distance(across, rays[..., 2]) / np.maximum(across, np.finfo(float).tiny)
        result: np.ndarray = rays[..., :2] * scale[..., None]
        return result

    def rays(self, a: np.ndarray, b: np.ndarray) -> Rays:
        """See the base class."""
        # Outside of the circle the ray stays at its edge, so that the colors continue smoothly
        # for the blending
        distance = np.hypot(a, b[:, None])
        return Rays.of(a, 0, 1, b, 0, self._depth(distance), distance <= self._radius)

    def _arrange(
        self, rig: CameraRig, reference: int, options: RenderOptions, log: MessageLog
    ) -> Layout:
        """See the base class."""
        view = rig.view_toward()
        low, high = self._surface_limits(
            rig, view, np.full(2, self._radius), "more than 90 deg from the center", log
        )
        border = options.margin * (high - low)
        low = np.maximum(low - border, -self._radius)
        high = np.minimum(high + border, self._radius)
        return Layout(rig.cameras, low, high, view)


class Fisheye(DiskProjection):
    """The distance is the angle to the view direction (equidistant)."""

    def __init__(self) -> None:
        """Initialize the projection."""
        super().__init__("fisheye", math.pi - 1e-3)

    def _distance(self, across: np.ndarray, along: np.ndarray) -> np.ndarray:
        """See the base class."""
        angle = np.arctan2(across, along)
        return np.where(angle > self._radius, np.nan, angle)

    def _depth(self, distance: np.ndarray) -> np.ndarray:
        """See the base class."""
        angle = np.clip(distance, 1e-9, self._radius)
        result: np.ndarray = np.maximum(distance, 1e-9) / np.tan(angle)
        return result


class Orthographic(DiskProjection):
    """A globe seen from far away."""

    def __init__(self) -> None:
        """Initialize the projection."""
        super().__init__("orthographic", 1)

    def _distance(self, across: np.ndarray, along: np.ndarray) -> np.ndarray:
        """See the base class."""
        # The far side of the globe is hidden
        return np.where(along < 0, np.nan, across / np.hypot(across, along))

    def _depth(self, distance: np.ndarray) -> np.ndarray:
        """See the base class."""
        result: np.ndarray = np.sqrt(np.maximum(1 - distance * distance, 0))
        return result
