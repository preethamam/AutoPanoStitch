"""Projections onto a surface around an axis, which can show a full turn."""

from __future__ import annotations

import math
from abc import abstractmethod

import numpy as np

from autopanostitch.utils.message_log import MessageLog

from .camera_rig import Bounds, CameraRig
from .pixel_kernels import Rays
from .projection import Layout, Projection, RenderOptions


class TurnProjection(Projection):
    """Base class: the first surface coordinate is the azimuth in radians."""

    #: Swaps right and down for surfaces with a horizontal axis.
    SWAPPED_AXES = np.array([[0.0, 1, 0], [1, 0, 0], [0, 0, 1]])

    def __init__(self, name: str, is_transverse: bool) -> None:
        """Initialize the projection.

        Args:
            name: Name of the surface with a capital letter.
            is_transverse: Whether the axis of the surface is horizontal.
        """
        full_name = f"transverse{name}" if is_transverse else name.lower()
        super().__init__(full_name, is_transposed=is_transverse, is_stretched=False)

    @abstractmethod
    def _turn_bounds(self, rig: CameraRig, log: MessageLog) -> Bounds:
        """Compute the range of both surface coordinates.

        Args:
            rig: Cameras of the panorama.
            log: Receives the messages.

        Returns:
            Range of the azimuth and of the second coordinate.
        """

    def _arrange(
        self, rig: CameraRig, reference: int, options: RenderOptions, log: MessageLog
    ) -> Layout:
        """See the base class."""
        if self.is_transposed:
            rig = rig.turned(self.SWAPPED_AXES @ rig.view_toward(0))
        # Cut a full turn inside an empty gap, not through an image
        rig = rig.with_seam_in_gap()
        bounds = self._turn_bounds(rig, log)
        # Margins; the azimuth never covers more than a full turn
        middle = (bounds.azimuth_low + bounds.azimuth_high) / 2
        span = (bounds.azimuth_high - bounds.azimuth_low) * (1 + 2 * options.margin)
        span = min(span, 2 * math.pi)
        border = options.margin * (bounds.high - bounds.low)
        return Layout(
            rig.cameras,
            np.array([middle - span / 2, bounds.low - border]),
            np.array([middle + span / 2, bounds.high + border]),
            period=2 * math.pi * options.resolution,
        )

    def _limited(self, bounds: Bounds, largest: float, degrees: int, log: MessageLog) -> Bounds:
        """Cut a range at the largest useful coordinate, with a warning.

        Args:
            bounds: Range of the azimuth and of the second coordinate.
            largest: Largest absolute second coordinate.
            degrees: The same as an angle, for the warning.
            log: Receives the messages.

        Returns:
            Limited range.
        """
        if max(abs(bounds.low), abs(bounds.high)) <= largest:
            return bounds
        side = "left or right" if self.is_transposed else "above or below the horizon"
        self._warn_hidden(f"more than {degrees} deg {side}", log)
        low, high = (min(max(limit, -largest), largest) for limit in (bounds.low, bounds.high))
        if low >= high:
            low, high = -largest, largest  # nothing visible
        return bounds._replace(low=low, high=high)


class Cylindrical(TurnProjection):
    """A cylinder: the second coordinate is the height."""

    def __init__(self, is_transverse: bool = False) -> None:
        """Initialize the projection.

        Args:
            is_transverse: Whether the axis of the cylinder is horizontal.
        """
        super().__init__("Cylindrical", is_transverse)

    def to_surface(self, rays: np.ndarray) -> np.ndarray:
        """See the base class."""
        x, y, z = np.moveaxis(rays, -1, 0)
        return np.stack([np.arctan2(x, z), y / np.hypot(x, z)], axis=-1)

    def rays(self, a: np.ndarray, b: np.ndarray) -> Rays:
        """See the base class."""
        return Rays.of(np.sin(a), np.cos(a), 1, b)

    def _turn_bounds(self, rig: CameraRig, log: MessageLog) -> Bounds:
        """See the base class."""
        bounds = rig.bounds(as_height=True)
        if self.is_transposed:
            return self._limited(bounds, math.tan(math.radians(80)), 80, log)
        return bounds


class Spherical(TurnProjection):
    """A sphere: the second coordinate is the elevation."""

    def __init__(self, is_transverse: bool = False) -> None:
        """Initialize the projection.

        Args:
            is_transverse: Whether the axis of the sphere is horizontal.
        """
        super().__init__("Spherical", is_transverse)

    def to_surface(self, rays: np.ndarray) -> np.ndarray:
        """See the base class."""
        x, y, z = np.moveaxis(rays, -1, 0)
        return np.stack([np.arctan2(x, z), np.arctan2(y, np.hypot(x, z))], axis=-1)

    def rays(self, a: np.ndarray, b: np.ndarray) -> Rays:
        """See the base class."""
        return Rays.of(np.sin(a), np.cos(a), np.cos(b), np.sin(b))

    def _turn_bounds(self, rig: CameraRig, log: MessageLog) -> Bounds:
        """See the base class."""
        return rig.bounds()


class Mercator(TurnProjection):
    """A cylinder on which angles stay the same."""

    def __init__(self, is_transverse: bool = False) -> None:
        """Initialize the projection.

        Args:
            is_transverse: Whether the axis of the cylinder is horizontal.
        """
        super().__init__("Mercator", is_transverse)

    def to_surface(self, rays: np.ndarray) -> np.ndarray:
        """See the base class."""
        x, y, z = np.moveaxis(rays, -1, 0)
        return np.stack([np.arctan2(x, z), np.arcsinh(y / np.hypot(x, z))], axis=-1)

    def rays(self, a: np.ndarray, b: np.ndarray) -> Rays:
        """See the base class."""
        return Rays.of(np.sin(a), np.cos(a), 1 / np.cosh(b), np.tanh(b))

    def _turn_bounds(self, rig: CameraRig, log: MessageLog) -> Bounds:
        """See the base class."""
        bounds = rig.bounds()
        low, high = (math.asinh(math.tan(limit)) for limit in (bounds.low, bounds.high))
        largest = math.asinh(math.tan(math.radians(85)))
        return self._limited(bounds._replace(low=low, high=high), largest, 85, log)


class Vedutismo(Projection):
    """A cylinder seen from its back ("Panini"): wide views with straight vertical lines."""

    def __init__(self, is_transverse: bool = False) -> None:
        """Initialize the projection.

        Args:
            is_transverse: Whether the axis of the cylinder is horizontal.
        """
        name = "transverseVedutismo" if is_transverse else "vedutismo"
        super().__init__(name, is_transposed=is_transverse, is_stretched=True)

    def to_surface(self, rays: np.ndarray) -> np.ndarray:
        """See the base class."""
        x, y, z = np.moveaxis(rays, -1, 0)
        level = np.hypot(x, z)  # length in the horizontal plane
        depth = (level + z) / 2
        depth = np.where(depth <= 1e-3 * level, np.nan, depth)  # straight behind the viewer
        return np.stack([x / depth, y / depth], axis=-1)

    def rays(self, a: np.ndarray, b: np.ndarray) -> Rays:
        """See the base class."""
        return Rays.of(a, 1 - a * a / 4, 1, b)

    def _arrange(
        self, rig: CameraRig, reference: int, options: RenderOptions, log: MessageLog
    ) -> Layout:
        """See the base class."""
        view = rig.view_toward(0)  # level, so that vertical lines stay vertical
        if self.is_transposed:
            view = TurnProjection.SWAPPED_AXES @ rig.view_toward()
        low, high = self._surface_limits(
            rig,
            view,
            np.array([2 * math.tan(math.radians(60)), 4]),
            "more than 120 deg from the center, or too close to the axis",
            log,
        )
        border = options.margin * (high - low)
        return Layout(rig.cameras, low - border, high + border, view)
