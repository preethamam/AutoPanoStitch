"""Projections onto a plane."""

from __future__ import annotations

import math
from abc import abstractmethod

import numpy as np

from autopanostitch.utils.algebra import Plane
from autopanostitch.utils.message_log import MessageLog

from .camera import Camera, Size
from .camera_rig import CameraRig
from .canvas import Canvas
from .pixel_kernels import Rays
from .projection import Layout, Projection, RenderOptions

#: Smallest and largest coordinates x, y.
Limits = tuple[np.ndarray, np.ndarray]


class PlaneProjection(Projection):
    """Base class.

    Images far from the center are stretched without limit, so the bounds ignore the outermost
    points.
    """

    @abstractmethod
    def _usable_depth(self, rays: np.ndarray) -> np.ndarray:
        """Compute the depth by which rays are divided.

        Args:
            rays: Rays in the view (rays x 3).

        Returns:
            Depths, NaN if the bounds must ignore a ray.
        """

    @abstractmethod
    def _choose_view(
        self, rig: CameraRig, rays: np.ndarray, reference: int, options: RenderOptions
    ) -> np.ndarray:
        """Choose the direction of the view.

        Args:
            rig: Cameras of the panorama.
            rays: World rays through each image (images x rays x 3).
            reference: Index of the reference image.
            options: Settings of the rendering.

        Returns:
            Rotation from the world to the view (3 x 3).
        """

    def _arrange(
        self, rig: CameraRig, reference: int, options: RenderOptions, log: MessageLog
    ) -> Layout:
        """See the base class."""
        rays = rig.rays(self.EDGE_POINTS)
        view = self._choose_view(rig, rays, reference, options)
        limits = self._adjust_limits(self._view_limits(rays, view, options), rig, view, options)
        return Layout(rig.cameras, *self._pad(limits, options), view, edge_pad=options.edge_pad)

    def _adjust_limits(
        self, limits: Limits, rig: CameraRig, view: np.ndarray, options: RenderOptions
    ) -> Limits:
        """Change the limits before the border is added; the base class keeps them.

        Args:
            limits: Smallest and largest coordinates x, y.
            rig: Cameras of the panorama.
            view: Rotation from the world to the view (3 x 3).
            options: Settings of the rendering.

        Returns:
            New limits.
        """
        return limits

    def _smallest_view(
        self, rig: CameraRig, rays: np.ndarray, options: RenderOptions
    ) -> np.ndarray:
        """Find the view along a camera that gives the smallest canvas.

        Args:
            rig: Cameras of the panorama.
            rays: World rays through each image (images x rays x 3).
            options: Settings of the rendering.

        Returns:
            Rotation from the world to the view (3 x 3).
        """

        def area(camera: Camera) -> float:
            low, high = self._pad(self._view_limits(rays, camera.rotation, options), options)
            return float(np.prod(high - low))

        return min(rig.cameras, key=area).rotation

    def _view_limits(self, rays: np.ndarray, view: np.ndarray, options: RenderOptions) -> Limits:
        """Compute the limits of all images without their outermost points.

        Args:
            rays: World rays through each image (images x rays x 3).
            view: Rotation from the world to the view (3 x 3).
            options: Settings of the rendering.

        Returns:
            Smallest and largest coordinates x, y.
        """
        lows, highs = [], []
        for image in rays:
            seen = image @ view.T
            depth = self._usable_depth(seen)
            is_usable = np.isfinite(depth)
            if not is_usable.any():
                continue
            values = seen[is_usable, :2] / depth[is_usable, None]
            values = np.clip(values, -options.largest_coordinate, options.largest_coordinate)
            # The method "hazen" is that of prctile of MATLAB
            limits = np.percentile(
                values, [options.low_percentile, options.high_percentile], axis=0, method="hazen"
            )
            lows.append(limits[0])
            highs.append(limits[1])
        if not lows:
            return -np.ones(2), np.ones(2)
        low, high = np.min(lows, axis=0), np.max(highs, axis=0)
        is_open = low < high
        return np.where(is_open, low, -1.0), np.where(is_open, high, 1.0)

    @staticmethod
    def _pad(limits: Limits, options: RenderOptions) -> Limits:
        """Add the border.

        Args:
            limits: Smallest and largest coordinates x, y.
            options: Settings of the rendering.

        Returns:
            Wider limits.
        """
        low, high = limits
        border = options.margin * (high - low) + options.edge_pad / options.resolution
        return low - border, high + border


class Planar(PlaneProjection):
    """Perspective view: straight lines stay straight."""

    def __init__(self, *, is_stretched: bool = True) -> None:
        """Initialize the projection.

        Args:
            is_stretched: Whether the canvas needs a size limit.
        """
        super().__init__("planar", is_transposed=False, is_stretched=is_stretched)

    def to_surface(self, rays: np.ndarray) -> np.ndarray:
        """See the base class."""
        depth = np.where(rays[..., 2] > 0, rays[..., 2], np.nan)  # not behind the plane
        result: np.ndarray = rays[..., :2] / depth[..., None]
        return result

    def rays(self, a: np.ndarray, b: np.ndarray) -> Rays:
        """See the base class."""
        return Rays.of(a, 1, 1, b)

    def _usable_depth(self, rays: np.ndarray) -> np.ndarray:
        """See the base class."""
        return np.where(rays[..., 2] > 1e-4, rays[..., 2], np.nan)

    def _choose_view(
        self, rig: CameraRig, rays: np.ndarray, reference: int, options: RenderOptions
    ) -> np.ndarray:
        """See the base class."""
        kind = options.panorama.planar_view
        if kind == "center" and rig.span() < math.pi:
            return rig.view_toward()
        if kind == "reference":
            return rig.cameras[reference].rotation
        return self._smallest_view(rig, rays, options)

    def _adjust_limits(
        self, limits: Limits, rig: CameraRig, view: np.ndarray, options: RenderOptions
    ) -> Limits:
        """Limit the height to a multiple of the height of the scene, if the settings ask for it.

        Args:
            limits: Smallest and largest coordinates x, y.
            rig: Cameras of the panorama.
            view: Rotation from the world to the view (3 x 3).
            options: Settings of the rendering.

        Returns:
            New limits.
        """
        if options.panorama.planar_full_height:
            return limits
        # The corners of a wide panorama flare out far beyond the height of the scene, so the
        # canvas is limited to a multiple of that height
        scene = rig.turned(view).bounds(as_height=True)
        middle = (scene.low + scene.high) / 2
        half = options.planar_stretch * (scene.high - scene.low) / 2
        low, high = limits
        return (
            np.array([low[0], max(low[1], middle - half)]),
            np.array([high[0], min(high[1], middle + half)]),
        )


class FlatScan(Planar):
    """The common plane of a flat scan."""

    centers_frames = True

    def __init__(self) -> None:
        """Initialize the projection."""
        super().__init__(is_stretched=False)

    def create_canvas(
        self, rig: CameraRig, reference: int, options: RenderOptions, log: MessageLog
    ) -> Canvas:
        """See the base class."""
        corners, to_image = [], []
        for camera, size in zip(rig.cameras, rig.sizes, strict=True):
            plane = camera.plane_homography
            corners.append(Plane.map(plane, Plane.corners(size)))
            depth = plane[2] @ [*Camera.principal_point(size), 1]
            to_image.append(np.linalg.inv(plane) * (-1 if depth < 0 else 1))
        points = np.concatenate(corners)
        points = points[np.isfinite(points).all(axis=1)]
        low, high = points.min(axis=0), points.max(axis=0)
        width, height = (max(1, math.floor(side + 0.5)) for side in high - low)
        scale = np.array([width, height]) / (high - low)
        return Canvas(self, (height, width), low, scale, to_image, rig.sizes, weighs_angle=False)

    def frame_center(self, to_image: np.ndarray, size: Size) -> np.ndarray:
        """See the base class."""
        center = np.linalg.solve(to_image, [*Camera.principal_point(size), 1])
        result: np.ndarray = center[:2] / center[2]
        return result


class Stereographic(PlaneProjection):
    """Seen from the opposite pole of a sphere: angles stay the same."""

    def __init__(self, name: str = "stereographic") -> None:
        """Initialize the projection.

        Args:
            name: Name as in the setting ``panorama.projection``.
        """
        super().__init__(name, is_transposed=False, is_stretched=True)

    def to_surface(self, rays: np.ndarray) -> np.ndarray:
        """See the base class."""
        depth = rays[..., 2] + np.linalg.norm(rays, axis=-1)
        depth = np.where(depth > 0, depth, np.nan)  # not the opposite pole
        result: np.ndarray = rays[..., :2] / depth[..., None]
        return result

    def rays(self, a: np.ndarray, b: np.ndarray) -> Rays:
        """See the base class."""
        return Rays.of(2 * a, 1 - a * a, 1, 2 * b, -b * b)

    def _usable_depth(self, rays: np.ndarray) -> np.ndarray:
        """See the base class."""
        length = np.linalg.norm(rays, axis=-1)
        depth = rays[..., 2] + length
        return np.where(depth > 1e-6 * length, depth, np.nan)

    def _choose_view(
        self, rig: CameraRig, rays: np.ndarray, reference: int, options: RenderOptions
    ) -> np.ndarray:
        """See the base class."""
        return self._smallest_view(rig, rays, options)

    def _view_limits(self, rays: np.ndarray, view: np.ndarray, options: RenderOptions) -> Limits:
        """Compute limits that form a square around the center.

        Args:
            rays: World rays through each image (images x rays x 3).
            view: Rotation from the world to the view (3 x 3).
            options: Settings of the rendering.

        Returns:
            Smallest and largest coordinates x, y.
        """
        largest = np.abs(super()._view_limits(rays, view, options)).max()
        return np.full(2, -largest), np.full(2, largest)


class StereographicDown(Stereographic):
    """Stereographic view straight down ("little planet")."""

    def __init__(self) -> None:
        """Initialize the projection."""
        super().__init__("stereographicDown")

    def _choose_view(
        self, rig: CameraRig, rays: np.ndarray, reference: int, options: RenderOptions
    ) -> np.ndarray:
        """See the base class."""
        return rig.view_toward(math.pi / 2)
