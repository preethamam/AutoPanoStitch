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
        """Create the adjuster chosen by the setting ``panorama.cameraMotion``.

        Args:
            settings: Settings of the program.

        Returns:
            Adjuster for rotating cameras or for flat scenes.
        """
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
        """Find the cameras of one panorama.

        Args:
            links: Matched points of the linked image pairs, numbered within the panorama.
            sizes: Height and width of each image in pixels.
            log: Receives the messages.

        Returns:
            One camera per image, and the index of the reference image.
        """

    def adjust_all(
        self,
        images: Sequence[Image],
        links: Sequence[ImagePair],
        components: Sequence[int],
        log: MessageLog,
    ) -> list[Panorama]:
        """Find the cameras of all panoramas of an image set.

        Images without links are left out.

        Args:
            images: All images of the set.
            links: Accepted image pairs.
            components: Number of the panorama of each image, from 0.
            log: Receives the messages.

        Returns:
            One panorama for each component with at least two images.
        """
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
        """Find the image with the most matches.

        Args:
            counts: Number of matches between every two images (images x images).

        Returns:
            Index of the image.
        """
        return int(counts.sum(axis=0).argmax())
