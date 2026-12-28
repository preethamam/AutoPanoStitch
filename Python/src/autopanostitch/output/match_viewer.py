"""Pictures of the links between images."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from autopanostitch.images.image import Image, ImagePair
from autopanostitch.utils.message_log import MessageLog

from .painter import Ink, Painter
from .panorama_annotator import PanoramaAnnotator
from .picture_viewer import PictureViewer


class MatchViewer:
    """Shows the links between the images of a set."""

    @classmethod
    def show_matches(
        cls,
        name: str,
        images: Sequence[Image],
        candidates: Sequence[ImagePair],
        links: Sequence[ImagePair],
        log: MessageLog,
    ) -> None:
        """Show all matches and the inliers of each linked pair.

        Args:
            name: Name of the image set.
            images: Images of the set.
            candidates: Image pairs with all their matches.
            links: Accepted image pairs with their inliers.
            log: Receives the messages.
        """
        pairs = {(pair.i, pair.j): pair for pair in candidates}
        pictures = []
        for link in links:
            title = f"Images {link.i + 1} and {link.j + 1}"
            sides = images[link.i], images[link.j]
            if (link.i, link.j) in pairs:
                matches = pairs[link.i, link.j].matches
                pictures.append(
                    (f"{title}: {len(matches)} matches", cls.draw_matches(*sides, matches))
                )
            pictures.append(
                (f"{title}: {len(link.matches)} inliers", cls.draw_matches(*sides, link.matches))
            )
        PictureViewer.show(f"Matches of {name}", pictures, log)

    @classmethod
    def show_graph(
        cls, name: str, links: Sequence[ImagePair], image_count: int, log: MessageLog
    ) -> None:
        """Show the number of matches of all pairs, and the linked images as a graph.

        Args:
            name: Name of the image set.
            links: Accepted image pairs with their inliers.
            image_count: Number of images.
            log: Receives the messages.
        """
        table = "Matches of images i (rows) and j (columns): blue few, red many"
        pictures = [
            (table, cls.draw_table(links, image_count)),
            ("Linked images", cls.draw_graph(links, image_count)),
        ]
        PictureViewer.show(f"Links of {name}", pictures, log)

    @staticmethod
    def draw_matches(first: Image, second: Image, matches: np.ndarray) -> np.ndarray:
        """Draw both images side by side, with a line for each match.

        Args:
            first: First image with its features.
            second: Second image with its features.
            matches: One match per row: feature of the first and of the second image.

        Returns:
            RGB picture.
        """
        (height, width), (other_height, other_width) = first.size, second.size
        picture = np.zeros((max(height, other_height), width + other_width, 3), np.uint8)
        picture[:height, :width] = first.pixels
        picture[:other_height, width:] = second.pixels
        painter = Painter(picture)
        starts = first.features.keypoints[matches[:, 0]]
        ends = second.features.keypoints[matches[:, 1]] + np.array([width, 0], np.float32)
        colors = PanoramaAnnotator.bright_colors(len(matches))
        for start, end, ink in zip(starts, ends, colors, strict=True):
            painter.draw_line(np.stack([start, end]), 1, ink)
        return picture

    @classmethod
    def draw_table(cls, links: Sequence[ImagePair], image_count: int) -> np.ndarray:
        """Draw a table of the numbers of matches.

        Args:
            links: Accepted image pairs with their inliers.
            image_count: Number of images.

        Returns:
            RGB picture.
        """
        cell = min(max(900 // max(image_count, 1), 12), 40)
        border = 2 * cell
        side = image_count * cell + border
        picture = np.full((side, side, 3), 255, np.uint8)
        painter = Painter(picture)
        painter.fill(border, border, side - border, side - border, cls._heat(0))
        most = max([1, *(len(link.matches) for link in links)])
        for link in links:
            ink = cls._heat(len(link.matches) / most)
            for row, column in ((link.i, link.j), (link.j, link.i)):
                painter.fill(border + column * cell, border + row * cell, cell, cell, ink)
        for i in range(image_count):
            at, digits = border + i * cell, str(i + 1)
            painter.draw_number(digits, (0, at), 0.8 * cell, Painter.BLACK, Painter.WHITE)
            painter.draw_number(digits, (at, 0.5 * cell), 0.6 * cell, Painter.BLACK, Painter.WHITE)
        return picture

    @staticmethod
    def draw_graph(links: Sequence[ImagePair], image_count: int) -> np.ndarray:
        """Draw the images on a circle, with a line for each link.

        Args:
            links: Accepted image pairs with their inliers.
            image_count: Number of images.

        Returns:
            RGB picture.
        """
        side, font_size = 1000, 18
        picture = np.full((side, side, 3), 255, np.uint8)
        painter = Painter(picture)
        angle = 2 * math.pi * np.arange(image_count) / max(image_count, 1) - math.pi / 2
        places = side * (0.5 + 0.44 * np.column_stack([np.cos(angle), np.sin(angle)]))
        for link in links:
            painter.draw_line(places[[link.i, link.j]], 1.5, (60, 110, 180))
        for i, (x, y) in enumerate((places - 0.6 * font_size).tolist()):
            painter.draw_number(str(i + 1), (x, y), font_size, Painter.WHITE, Painter.RED)
        return picture

    @staticmethod
    def _heat(value: float) -> Ink:
        """Mix a color between blue and red.

        Args:
            value: Number from 0 (blue) to 1 (red).

        Returns:
            Color.
        """
        red, green, blue = (
            int(255 * min(max(1.5 - abs(4 * value - center), 0), 1)) for center in (3, 2, 1)
        )
        return red, green, blue
