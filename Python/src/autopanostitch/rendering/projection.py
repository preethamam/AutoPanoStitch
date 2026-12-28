"""Surfaces that show the scene."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np

from autopanostitch.settings.settings import (
    BlendingSettings,
    GainsSettings,
    PanoramaSettings,
    Settings,
)
from autopanostitch.utils.message_log import MessageLog

from .camera import Camera, Size
from .camera_rig import CameraRig
from .canvas import Canvas
from .pixel_kernels import Rays


@dataclass
class RenderOptions:
    """Everything that decides how a panorama is drawn."""

    #: Pixels per radian or per unit of a plane.
    resolution: float = 1000
    panorama: PanoramaSettings = field(default_factory=PanoramaSettings)
    gains: GainsSettings = field(default_factory=GainsSettings)
    blending: BlendingSettings = field(default_factory=BlendingSettings)
    #: Largest canvas of the strongly stretched projections in megapixels.
    max_megapixels: float = 50
    #: Margin around the images, as a fraction of the size.
    margin: float = 0.01
    #: Extra border of the planar and stereographic projections in pixels.
    edge_pad: float = 24
    #: Height limit of the planar projection relative to the scene, unless it is shown in full.
    planar_stretch: float = 1.2
    #: Percentiles of the image points that bound the planar and stereographic projections.
    low_percentile: float = 1
    high_percentile: float = 99
    #: Largest coordinate of these bounds.
    largest_coordinate: float = 8
    #: Side of the tiles in pixels; 0: chosen from the free memory. The result is the same.
    tile_size: int = 0

    @classmethod
    def of(cls, settings: Settings, focal: float) -> RenderOptions:
        """The settings of the user; `focal` is the focal length of the reference image."""
        return cls(focal, settings.panorama, settings.gains, settings.blending)


@dataclass
class Layout:
    """View and limits of a canvas."""

    cameras: list[Camera]
    #: Smallest and largest surface coordinates x, y.
    low: np.ndarray
    high: np.ndarray
    view: np.ndarray = field(default_factory=lambda: np.eye(3))
    period: float = math.inf
    edge_pad: float = 0


class Projection(ABC):
    """A surface.

    The forward formula `to_surface` and the inverse one `rays` belong together.
    """

    EDGE_POINTS = 512

    #: Whether the axes of the rays start in the middle of each image; only for flat scans.
    centers_frames: ClassVar[bool] = False

    def __init__(self, name: str, *, is_transposed: bool, is_stretched: bool) -> None:
        #: Name as in the setting ``panorama.projection``.
        self.name = name
        #: The axis of the surface is horizontal; right and down are swapped.
        self.is_transposed = is_transposed
        #: Strongly stretched, so that the canvas needs a size limit.
        self.is_stretched = is_stretched

    @classmethod
    def names(cls) -> list[str]:
        """All names, for the setting ``all``."""
        names = PanoramaSettings.projection.names
        return [name for name in names if name not in ("auto", "all")]

    @classmethod
    def create(cls, name: str) -> Projection:
        """Projection with one of `names`."""
        from .disk_projections import Fisheye, Orthographic
        from .plane_projections import Planar, Stereographic, StereographicDown
        from .turn_projections import Cylindrical, Mercator, Spherical, Vedutismo

        for prefix, is_transverse in (("transverse", True), ("", False)):
            base = name.removeprefix(prefix)
            turns: dict[str, Callable[[bool], Projection]] = {
                "cylindrical": Cylindrical,
                "spherical": Spherical,
                "mercator": Mercator,
                "vedutismo": Vedutismo,
            }
            if name.startswith(prefix) and base.lower() in turns:
                return turns[base.lower()](is_transverse)
        others: dict[str, Callable[[], Projection]] = {
            "planar": Planar,
            "cubeFace": Planar,
            "equirectangular": lambda: Spherical(False),
            "fullSphere": lambda: Spherical(False),
            "stereographic": Stereographic,
            "stereographicDown": StereographicDown,
            "littlePlanet": StereographicDown,
            "fisheye": Fisheye,
            "circularFisheye": Fisheye,
            "orthographic": Orthographic,
        }
        if name not in others:
            raise ValueError(f"Unknown projection: {name}")
        return others[name]()

    @classmethod
    def create_flat(cls) -> Projection:
        """The plane of a flat scan."""
        from .plane_projections import FlatScan

        return FlatScan()

    @classmethod
    def choose(cls, rig: CameraRig, log: MessageLog) -> Projection:
        """Planar if no image is stretched more than 2 times, else cylindrical or spherical."""
        limit = math.pi / 4  # a plane or a cylinder stretches 2 times there
        bounds = rig.with_seam_in_gap().bounds()
        width, height = bounds.azimuth_high - bounds.azimuth_low, bounds.high - bounds.low
        name = "cylindrical" if max(abs(bounds.low), abs(bounds.high)) <= limit else "spherical"
        if width < math.pi:
            seen = rig.rays() @ rig.view_toward().T
            if (np.abs(seen[..., :2]).max(axis=-1) <= seen[..., 2]).all():
                name = "planar"  # within 45 degrees of the view direction
        log.add(
            f"Automatic projection: {name} (the images cover {math.degrees(width):.0f} x "
            f"{math.degrees(height):.0f} deg)"
        )
        return cls.create(name)

    @abstractmethod
    def to_surface(self, rays: np.ndarray) -> np.ndarray:
        """Surface positions x, y of rays in the view, NaN if the surface does not show them."""

    @abstractmethod
    def rays(self, a: np.ndarray, b: np.ndarray) -> Rays:
        """Rays for all combinations of the surface positions a and b."""

    @abstractmethod
    def _arrange(
        self, rig: CameraRig, reference: int, options: RenderOptions, log: MessageLog
    ) -> Layout:
        """View and limits for some cameras."""

    def frame_center(self, to_image: np.ndarray, size: Size) -> np.ndarray:
        """Surface position at which the rays of one image start."""
        return np.zeros(2)

    def create_canvas(
        self, rig: CameraRig, reference: int, options: RenderOptions, log: MessageLog
    ) -> Canvas:
        """Tight canvas for some cameras."""
        layout = self._arrange(rig, reference, options, log)
        low, high = layout.low, layout.high
        if self.is_transposed:
            low, high = low[::-1], high[::-1]
        width, height = (max(1, math.ceil(side)) for side in options.resolution * (high - low))
        return Canvas(
            self,
            (height, width),
            low,
            np.full(2, options.resolution),
            [camera.intrinsics @ camera.rotation @ layout.view.T for camera in layout.cameras],
            rig.sizes,
            period=layout.period,
            edge_pad=layout.edge_pad,
        )

    def _surface_limits(
        self,
        rig: CameraRig,
        view: np.ndarray,
        largest: np.ndarray,
        hidden_part: str,
        log: MessageLog,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Limits of all images, cut at the largest coordinates that make sense."""
        at = self.to_surface(rig.rays(self.EDGE_POINTS).reshape(-1, 3) @ view.T)
        with np.errstate(invalid="ignore"):
            shown = (np.abs(at) <= largest).all(axis=1).mean()
        if shown < 0.99:
            self._warn_hidden(hidden_part, log)
        at = at[np.isfinite(at).all(axis=1)]
        if len(at) > 0:
            # An image that crosses a limit reaches the edge of the canvas
            cut = np.clip(at, -largest, largest)
            low, high = cut.min(axis=0), cut.max(axis=0)
            if (low < high).all():
                return low, high
        return -largest, largest  # nothing visible

    def _warn_hidden(self, hidden_part: str, log: MessageLog) -> None:
        log.warn(f"The {self.name} projection does not show parts of the images ({hidden_part}).")
