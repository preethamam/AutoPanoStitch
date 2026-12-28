"""Saved data of the MATLAB version."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import loadmat

from autopanostitch.images.image import Features, Image, ImagePair
from autopanostitch.rendering.camera import Camera, Panorama


@dataclass
class Rendered:
    """A saved panorama."""

    projection: str
    size: tuple[int, int]
    gains: np.ndarray
    picture: np.ndarray


class ReferenceSet:
    """Input and output of all steps for one image set, with indices and pixels from 0."""

    SHIFT = np.array([[1.0, 0, 1], [0, 1, 1], [0, 0, 1]])

    def __init__(self, file: Path) -> None:
        names = "images", "pairs", "links", "components", "adjusted", "straight", "rendered"
        data = loadmat(file, simplify_cells=True, variable_names=names)
        self.images = [
            Image(
                entry["name"],
                np.ascontiguousarray(entry["image"]),
                Features(
                    np.ascontiguousarray(np.atleast_2d(entry["keypoints"]) - 1, np.float32),
                    np.ascontiguousarray(np.atleast_2d(entry["descriptors"])),
                ),
            )
            for entry in self._list(data["images"])
        ]
        self.pairs = self._pairs(data["pairs"])
        self.links = self._pairs(data["links"])
        self.components = (np.atleast_1d(data["components"]).astype(int) - 1).tolist()
        self.adjusted = self._panoramas(data["adjusted"])
        self.straight = self._panoramas(data["straight"])
        self.rendered = [
            Rendered(
                entry["projection"],
                (int(entry["canvas"]["size"][0]), int(entry["canvas"]["size"][1])),
                entry["gains"],
                np.ascontiguousarray(entry["panorama"]),
            )
            for entry in self._list(data["rendered"])
        ]

    @staticmethod
    def _list(value: Any) -> Sequence[Any]:
        return [value] if isinstance(value, dict) else list(value)

    @classmethod
    def _from_zero(cls, homography: np.ndarray) -> np.ndarray:
        return np.linalg.inv(cls.SHIFT) @ homography @ cls.SHIFT

    @classmethod
    def _pairs(cls, entries: Any) -> list[ImagePair]:
        pairs = []
        for entry in cls._list(entries):
            matches = np.asarray(entry["matches"], np.int32).reshape(-1, 2) - 1
            pair = ImagePair(int(entry["i"]) - 1, int(entry["j"]) - 1, matches)
            if "H" in entry:
                pair.homography = cls._from_zero(entry["H"])
            pairs.append(pair)
        return pairs

    @classmethod
    def _camera(cls, entry: dict[str, Any]) -> Camera:
        intrinsics = entry["K"].astype(np.float64)
        intrinsics[:2, 2] -= 1
        camera = Camera(intrinsics, entry["R"].astype(np.float64))
        if entry["isPlanar"]:
            camera.plane_homography = cls._from_zero(entry["H2refined"])
            camera.flat_motion = entry["flatMotion"]
        return camera

    @classmethod
    def _panoramas(cls, entries: Any) -> list[Panorama]:
        return [
            Panorama(
                int(entry["number"]) - 1,
                (np.atleast_1d(entry["images"]).astype(int) - 1).tolist(),
                [cls._camera(camera) for camera in cls._list(entry["cameras"])],
                int(entry["reference"]) - 1,
            )
            for entry in cls._list(entries)
        ]
