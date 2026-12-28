"""Start values of the cameras."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from autopanostitch.images.image import ImagePair
from autopanostitch.rendering.camera import Camera, Size
from autopanostitch.settings.settings import AdjustmentSettings
from autopanostitch.utils.algebra import Rotation
from autopanostitch.utils.message_log import MessageLog

from .focal_estimator import FocalEstimator
from .linked_points import LinkedPoints


@dataclass
class StartValues:
    """Start values for both kinds of adjustment."""

    cameras: list[Camera]
    #: Homography from each image to the seed image.
    to_seed: list[np.ndarray]


class CameraInitializer:
    """One focal length for all cameras, and rotations chained along the strongest links."""

    def __init__(self, settings: AdjustmentSettings) -> None:
        self._estimator = FocalEstimator.create(settings.focal_method)
        self._is_verbose = settings.verbose_init

    def initialize(
        self, links: Sequence[LinkedPoints], sizes: Sequence[Size], seed: int, log: MessageLog
    ) -> StartValues:
        """Start values; the camera of the image `seed` is not rotated."""
        focal = self._estimator.estimate(links, sizes)
        if focal is not None:
            log.add(f"{self._estimator.label}: {focal:.4f} pixels")
        else:
            focal = float(np.median([0.8 * max(size) for size in sizes]))
            log.add(
                "Cannot estimate the focal length from the image pairs. Using max(h,w) x 0.8 | "
                f"f used: {focal:.4f} pixels"
            )
        cameras = [Camera.from_focal(focal, size) for size in sizes]
        to_seed = [np.eye(3) for _ in sizes]
        tree = self._strongest_tree(links, len(sizes))
        visited = {seed}
        waiting = deque([seed])
        while waiting:
            i = waiting.popleft()
            for j in tree[i]:
                if j in visited:
                    continue
                visited.add(j)
                waiting.append(j)
                h = LinkedPoints.homography_between(links, i, j)
                turn = self._relative_rotation(h, sizes[i], sizes[j], focal)
                cameras[j].rotation = Rotation.nearest(turn.T @ cameras[i].rotation)
                chained = to_seed[i] @ h
                to_seed[j] = chained / chained[2, 2]
        if self._is_verbose:
            self._report(cameras, links, sizes, log)
        return StartValues(cameras, to_seed)

    @staticmethod
    def _strongest_tree(links: Sequence[LinkedPoints], images: int) -> list[list[int]]:
        """Linked images of each image in the tree with the most matches."""
        # Strongest links first; equal ones in the order of the pairs
        order = sorted(links, key=lambda link: (-len(link), ImagePair.number(link.i, link.j)))
        group = list(range(images))
        tree: list[list[int]] = [[] for _ in range(images)]
        for link in order:
            a, b = group[link.i], group[link.j]
            if a == b or len(link) == 0:
                continue
            group = [a if entry == b else entry for entry in group]
            tree[link.i].append(link.j)
            tree[link.j].append(link.i)
        return [sorted(neighbors) for neighbors in tree]

    @staticmethod
    def _relative_rotation(
        homography: np.ndarray, size_i: Size, size_j: Size, focal: float
    ) -> np.ndarray:
        """Rotation from camera j to camera i that explains a homography best."""
        centered = FocalEstimator.centered(homography, size_i, size_j)
        scale = np.array([focal, focal, 1])
        turn = centered * scale / scale[:, None]
        return Rotation.nearest(turn / np.cbrt(np.linalg.det(centered)))

    @classmethod
    def _report(
        cls,
        cameras: Sequence[Camera],
        links: Sequence[LinkedPoints],
        sizes: Sequence[Size],
        log: MessageLog,
    ) -> None:
        errors = []
        for link in links:
            chained = cameras[link.i].rotation @ cameras[link.j].rotation.T
            measured = cls._relative_rotation(
                link.homography, sizes[link.i], sizes[link.j], cameras[link.i].focal
            )
            errors.append(Rotation.angle(chained.T @ measured))
        log.add(
            f"Init rotation consistency: mean={np.mean(errors):.2f}°, "
            f"median={np.median(errors):.2f}°, max={max(errors):.2f}°"
        )
        for number, camera in enumerate(cameras, 1):
            log.add(
                f"Cam {number:2}  |  det(R)={np.linalg.det(camera.rotation):.3f}  |  "
                f"angle={Rotation.angle(camera.rotation):7.2f}°"
            )
