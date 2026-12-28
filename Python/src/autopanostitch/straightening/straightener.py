"""Level horizon."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from autopanostitch.rendering.camera import Camera, Panorama
from autopanostitch.settings.settings import StraighteningSettings
from autopanostitch.utils.algebra import Rotation
from autopanostitch.utils.message_log import MessageLog


@dataclass
class Upright:
    """Rotation of the world that levels the horizon."""

    rotation: np.ndarray
    up: np.ndarray
    sweep: str


class Straightener:
    """Turns the cameras of a panorama so that its horizon is level."""

    def __init__(self, settings: StraighteningSettings) -> None:
        """Initialize the straightener.

        Args:
            settings: Settings of the straightening.
        """
        self._is_enabled = settings.enabled
        self._up_angles = settings.up_angles
        self._max_rotation = settings.max_rotation

    def straighten(self, panoramas: Sequence[Panorama], log: MessageLog) -> None:
        """Level the horizon of all panoramas.

        Flat scenes and views that are tilted on purpose stay as they are.

        Args:
            panoramas: Panoramas; their cameras are replaced.
            log: Receives the messages.
        """
        if not self._is_enabled:
            return
        for panorama in panoramas:
            if panorama.is_planar:
                continue  # no rotation to straighten
            upright = self._find_upright(panorama.cameras)
            rotation = Rotation.angle(upright.rotation)
            up_angle = math.degrees(math.acos(min(1.0, abs(float(upright.up[1])))))
            action, reason = "Applying", ""
            if self._up_angles[0] < up_angle < self._up_angles[2]:
                action = "Skipping"  # "up" is nearly horizontal: tall or rotated on purpose
            elif up_angle > self._up_angles[1] and rotation > self._max_rotation:
                action, reason = "Skipping", ", extreme distortion"
            log.add(
                f"Connected Component {panorama.number + 1}: {action} {upright.sweep} panorama "
                f"straightening{reason} (rotation={rotation:.1f}°, up-angle={up_angle:.1f}°)"
            )
            if action == "Applying":
                panorama.cameras = [
                    replace(camera, rotation=camera.rotation @ upright.rotation)
                    for camera in panorama.cameras
                ]

    @staticmethod
    def _find_upright(cameras: Sequence[Camera]) -> Upright:
        """Find the direction "up" and the rotation that makes it vertical.

        Args:
            cameras: Cameras of a panorama.

        Returns:
            Rotation, direction and kind of the camera motion.
        """
        # The rows of a rotation are the axes of the camera in world coordinates
        axes = np.stack([camera.rotation for camera in cameras])
        x_axes, y_axes = axes[:, 0], axes[:, 1]
        mean_x, mean_y = x_axes.mean(axis=0), y_axes.mean(axis=0)
        forward = axes[:, 2].sum(axis=0)
        spread_x, directions = np.linalg.eigh(x_axes.T @ x_axes)  # smallest value first
        spread_y = np.linalg.eigvalsh(y_axes.T @ y_axes)
        up = directions[:, 0]  # the X-axes vary least in this direction
        # "Up" becomes the world Y-axis, so it must point the same way as the average camera
        # Y-axis (down in the images); the calculation above leaves its sign open
        average_y = mean_y / max(float(np.linalg.norm(mean_y)), np.finfo(float).tiny)
        if up @ average_y < 0:
            up = -up
        sweep = "horizontal"

        # Vertical sweep: the cameras pitch about their shared X-axis, so the X-axes barely vary
        # while the Y-axes fan out. "Up" is then set by noise; use the mean axes instead. Turning
        # sideways always spreads X at least as much as Y, so such panoramas never get here
        if (
            spread_x[1] < 0.1 * spread_y[1]
            and np.linalg.norm(mean_y) > 0.1
            and np.linalg.norm(mean_x) > 0.1
        ):
            mean_x /= np.linalg.norm(mean_x)
            steady = average_y - (average_y @ mean_x) * mean_x
            if np.linalg.norm(steady) > 0.1:
                up = steady / np.linalg.norm(steady)
                forward = np.cross(mean_x, up)  # gives x = mean_x below
                sweep = "vertical"

        eps = np.finfo(float).eps
        x = np.cross(up, forward)
        if np.linalg.norm(x) < eps:  # parallel: use another axis
            x = np.cross(up, np.eye(3)[np.abs(up).argmin()])
        x /= np.linalg.norm(x)
        z = np.cross(x, up)
        rotation = np.eye(3)
        if np.isfinite(z).all() and np.linalg.norm(z) >= eps:
            rotation = np.column_stack([x, up, z / np.linalg.norm(z)])
        return Upright(rotation, up, sweep)
