"""Matched points of a grid of images, each linked to its neighbors."""

from __future__ import annotations

import copy
import os

import numpy as np

from autopanostitch.adjustment.linked_points import LinkedPoints
from autopanostitch.rendering.camera import Camera
from autopanostitch.utils.algebra import Plane, Rotation


class GridScene:
    """The points are made for each link on its own, so thousands of images take only seconds.

    The motion is that of the setting ``panorama.cameraMotion``. A rotating camera turns to all
    sides, with 9 degrees between the columns; 40 columns close the full turn. The others move along
    a plane, and every image differs a little: ``translation`` only in its place, ``planar`` in
    rotation and scale, ``planarSkew`` in skew and ``planarPerspective`` in tilt.
    """

    SIZE = (600, 800)
    FLAT_MOTIONS = ("translation", "planar", "planarSkew", "planarPerspective")

    def __init__(self, motion: str, columns: int, rows: int, noise: float = 0) -> None:
        is_flat = motion != "rotating"
        self._random = np.random.default_rng(7)
        self.sizes = [self.SIZE] * (columns * rows)
        self.cameras: list[Camera] = []
        self.to_first: list[np.ndarray] = []
        for k in range(columns * rows):
            row, column = divmod(k, columns)
            tilt = np.array([np.radians(3) * (row - (rows - 1) / 2), 0, 0])
            pan = np.array([0, -np.radians(9) * column, 0])
            rotation = Rotation.from_vector(tilt) @ Rotation.from_vector(pan)
            self.cameras.append(Camera.from_focal(2000, self.SIZE, rotation))
            change = self._random.uniform(-1, 1, (3, 3)) * (k > 0)
            change *= [[0.02, 0.02, 5], [0.02, 0.02, 5], [1e-5, 1e-5, 0]]
            if motion != "planarPerspective":
                change[2] = 0
            if motion == "planar":
                change[:2, 1] = -change[1, 0], change[0, 0]
            if motion == "translation":
                change[:2, :2] = 0
            shift = np.array([[1, 0, 300 * column], [0, 1, 220 * row], [0, 0, 1]])
            self.to_first.append(shift @ (np.eye(3) + change))
        self.links: list[LinkedPoints] = []
        is_closed = not is_flat and columns == 40
        for right, down in ((1, 0), (0, 1), (1, 1)):
            for i in range(columns * rows):
                row, column = i // columns + down, i % columns + right
                if is_closed:
                    column %= columns
                if row < rows and column < columns:
                    self._link(i, columns * row + column, is_flat, noise)

    @staticmethod
    def large(motion: str, noise: float = 0) -> GridScene:
        """Make a grid with many images.

        It has 1040 images, or the size in the environment variable AUTOPANOSTITCH_GRID, for example
        100x100. More than 10,000 images take minutes to hours.
        """
        columns, rows = map(int, os.environ.get("AUTOPANOSTITCH_GRID", "40x26").split("x"))
        return GridScene(motion, columns, rows, noise)

    def _link(self, i: int, j: int, is_flat: bool, noise: float) -> None:
        a, b = self.cameras[i], self.cameras[j]
        homography = (
            np.linalg.solve(self.to_first[i], self.to_first[j])
            if is_flat
            else a.intrinsics @ a.rotation @ b.rotation.T @ np.linalg.inv(b.intrinsics)
        )
        last = np.array([self.SIZE[1] - 1, self.SIZE[0] - 1])
        points_j = self._random.uniform((0, 0), last, (150, 2))
        points_i = Plane.map(homography, points_j)
        shown = ((points_i >= 0) & (points_i <= last)).all(axis=1)
        if np.count_nonzero(shown) >= 8:
            points = [
                at[shown] + noise * self._random.normal(size=(np.count_nonzero(shown), 2))
                for at in (points_i, points_j)
            ]
            self.links.append(LinkedPoints(i, j, homography, *points))

    def neighbor_error(self, found: list[np.ndarray], expected: list[np.ndarray]) -> float:
        """Largest error at the corners of an image, mapped to a linked one.

        Errors of the points add up over many images, so the outer images of a large scene can be
        far off, although the fit is correct.
        """
        corners = Plane.corners(self.SIZE)
        return max(
            np.abs(
                Plane.map(np.linalg.solve(found[link.i], found[link.j]), corners)
                - Plane.map(np.linalg.solve(expected[link.i], expected[link.j]), corners)
            ).max()
            for link in self.links
        )

    def wrong_cameras(self) -> list[Camera]:
        """Start values: up to 2% error in f and some tenths of a degree in the rotation."""
        random = np.random.default_rng(8)
        return [
            camera.with_focal(
                camera.focal * random.uniform(0.98, 1.02),
                Rotation.from_vector(random.uniform(-0.005, 0.005, 3)) @ camera.rotation,
            )
            for camera in self.cameras
        ]

    def wrong_homographies(self) -> list[np.ndarray]:
        """Start values: up to 2 pixels of error in the position."""
        random = np.random.default_rng(9)
        start = copy.deepcopy(self.to_first)
        for matrix in start[1:]:
            matrix[:2, 2] += random.uniform(-2, 2, 2)
        return start
