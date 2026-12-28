"""Cameras of all images of a panorama."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np

from autopanostitch.images.image import Image, ImagePair
from autopanostitch.rendering.camera import Camera, Panorama, Size
from autopanostitch.settings.settings import Settings
from autopanostitch.utils.message_log import MessageLog
from autopanostitch.verification.image_matcher import ImageMatcher

from .linked_points import LinkedPoints


class BundleAdjuster(ABC):
    """Finds the cameras of all images of a panorama together."""

    @staticmethod
    def create(settings: Settings) -> BundleAdjuster:
        """Adjuster chosen by the setting ``panorama.cameraMotion``."""
        from .flat_adjuster import FlatAdjuster
        from .rotating_adjuster import RotatingAdjuster

        motion = settings.panorama.camera_motion
        if motion in ("auto", "rotating"):
            return RotatingAdjuster(settings.adjustment, motion == "auto")
        return FlatAdjuster(settings.adjustment, motion)

    @abstractmethod
    def adjust(
        self, links: Sequence[LinkedPoints], sizes: Sequence[Size], log: MessageLog
    ) -> tuple[list[Camera], int]:
        """Cameras and reference image of one panorama."""

    def adjust_all(
        self,
        images: Sequence[Image],
        links: Sequence[ImagePair],
        components: Sequence[int],
        log: MessageLog,
    ) -> list[Panorama]:
        """All panoramas of an image set; images without links are left out."""
        if not links:
            log.warn("No images matched.")
        count = max(components, default=-1) + 1
        log.add(f"Found {count} panorama images set(s).")
        members: list[list[int]] = [[] for _ in range(count)]
        for image, number in enumerate(components):
            members[number].append(image)
        panoramas = []
        for number, own in enumerate(members):
            if len(own) == 1:
                log.add(f"Skipping bundle adjustment of image {own[0] + 1}, which has no links.")
                continue
            position = {image: k for k, image in enumerate(own)}
            points = [
                LinkedPoints(
                    position[link.i],
                    position[link.j],
                    link.homography,
                    *ImageMatcher.points(images, link),
                )
                for link in links
                if link.i in position
            ]
            cameras, reference = self.adjust(points, [images[image].size for image in own], log)
            panoramas.append(Panorama(number, own, cameras, reference))
        return panoramas

    @staticmethod
    def best_connected(counts: np.ndarray) -> int:
        """Image with the most matches."""
        return int(counts.sum(axis=0).argmax())
