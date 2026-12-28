"""Lines, boxes and numbers on images."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import ClassVar

import numpy as np

from autopanostitch.utils.kernels import Jit, Kernels

#: Red, green and blue from 0 to 255.
Ink = tuple[int, int, int]


class PaintKernels(Kernels):
    """Coverage of the pixels near a line."""

    @Jit.serial
    def cover_line(points, width, cover, left, top):
        """Compute the largest share of each pixel that one of the pieces of a line covers.

        Args:
            points: Points of the line, rows x, y in pixels (float array, points x 2).
            width: Width of the line in pixels (float).
            cover: Shares for a part of the image, changed in place (float32 array, height x width).
            left: First column of this part (int).
            top: First row of this part (int).
        """
        height, columns = cover.shape
        reach = width / 2 + 0.5  # center of the line to the last pixel
        longest = max(16.0, 4 * width)  # short pieces have few pixels around them
        for k in range(1, len(points)):
            x0, y0 = points[k - 1, 0] - left, points[k - 1, 1] - top
            dx, dy = points[k, 0] - points[k - 1, 0], points[k, 1] - points[k - 1, 1]
            length = np.sqrt(dx * dx + dy * dy)
            count = max(1, int(np.ceil(length / longest)))
            for n in range(count):
                ax, ay = x0 + dx * n / count, y0 + dy * n / count
                sx, sy = dx / count, dy / count
                square = max(sx * sx + sy * sy, 1e-12)
                first_x = max(0, int(np.ceil(min(ax, ax + sx) - reach)))
                last_x = min(columns - 1, int(np.floor(max(ax, ax + sx) + reach)))
                first_y = max(0, int(np.ceil(min(ay, ay + sy) - reach)))
                last_y = min(height - 1, int(np.floor(max(ay, ay + sy) + reach)))
                for y in range(first_y, last_y + 1):
                    for x in range(first_x, last_x + 1):
                        u, v = x - ax, y - ay
                        along = min(max((u * sx + v * sy) / square, 0.0), 1.0)
                        distance = np.sqrt((u - along * sx) ** 2 + (v - along * sy) ** 2)
                        cover[y, x] = max(cover[y, x], min(reach - distance, 1.0))

    @Jit.serial
    def blend(part, cover, ink):
        """Mix a color into a part of an image.

        Args:
            part: Pixels, changed in place (uint8 array, height x width x 3).
            cover: Share of the color at each pixel (float32 array, height x width).
            ink: Red, green and blue from 0 to 255.
        """
        for y in range(cover.shape[0]):
            for x in range(cover.shape[1]):
                if cover[y, x] > 0:
                    for c in range(3):
                        old = np.float32(part[y, x, c])
                        part[y, x, c] = np.uint8(
                            old + cover[y, x] * (np.float32(ink[c]) - old) + np.float32(0.5)
                        )


class Painter:
    """Draws smooth lines, boxes and numbers on an image."""

    RED: ClassVar[Ink] = (255, 0, 0)
    WHITE: ClassVar[Ink] = (255, 255, 255)
    BLACK: ClassVar[Ink] = (0, 0, 0)

    def __init__(self, image: np.ndarray) -> None:
        """Initialize the painter.

        Args:
            image: RGB image that is changed itself, not a copy.
        """
        self._image = image

    def draw_line(self, points: np.ndarray, width: float, ink: Ink) -> None:
        """Draw a line through some points.

        Args:
            points: Rows x, y in pixels.
            width: Width of the line in pixels.
            ink: Color of the line.
        """
        reach = width / 2 + 1
        height, columns = self._image.shape[:2]
        left, top = (max(0, math.floor(low - reach)) for low in points.min(axis=0))
        right = min(columns, math.ceil(points[:, 0].max() + reach) + 1)
        bottom = min(height, math.ceil(points[:, 1].max() + reach) + 1)
        if left >= right or top >= bottom:
            return
        cover = np.zeros((bottom - top, right - left), np.float32)
        PaintKernels.cover_line(np.ascontiguousarray(points, np.float64), width, cover, left, top)
        PaintKernels.blend(self._image[top:bottom, left:right], cover, ink)

    def fill(self, left: float, top: float, width: float, height: float, ink: Ink) -> None:
        """Fill a box.

        Args:
            left: Left side in pixels.
            top: Upper side in pixels.
            width: Width in pixels.
            height: Height in pixels.
            ink: Color of the box.
        """
        x0, x1, y0, y1 = (
            max(0, math.floor(value + 0.5)) for value in (left, left + width, top, top + height)
        )
        self._image[y0:y1, x0:x1] = ink

    def draw_number(
        self, digits: str, corner: tuple[float, float], font_size: float, ink: Ink, box: Ink
    ) -> None:
        """Draw digits in a box.

        Args:
            digits: Digits from 0 to 9; other characters stay empty.
            corner: Upper left corner x, y of the box in pixels.
            font_size: Font size in pixels; a digit has three quarters of this height.
            ink: Color of the digits.
            box: Color of the box.
        """
        height = 0.75 * font_size  # of a digit
        advance = 0.62 * font_size
        border = 0.25 * font_size
        width = len(digits) * advance + 2 * border - (advance - 0.6 * height)
        self.fill(*corner, width, height + 2 * border, box)
        for k, digit in enumerate(digits):
            origin = np.array([corner[0] + border + k * advance, corner[1] + border])
            for line in self._strokes(digit):
                self.draw_line(origin + height * line, max(1.0, 0.1 * font_size), ink)

    @staticmethod
    def _arc(
        x: float, y: float, radius_x: float, radius_y: float, start: float, end: float
    ) -> np.ndarray:
        """Compute points on a part of an ellipse.

        Args:
            x: Horizontal position of the center.
            y: Vertical position of the center.
            radius_x: Horizontal radius.
            radius_y: Vertical radius.
            start: Start angle in degrees, clockwise from the right.
            end: End angle in degrees.

        Returns:
            Rows x, y.
        """
        angle = np.radians(np.linspace(start, end, 25))
        return np.column_stack([x + radius_x * np.cos(angle), y + radius_y * np.sin(angle)])

    @classmethod
    def _strokes(cls, digit: str) -> list[np.ndarray]:
        """Describe a digit by lines in a box of width 0.6 and height 1.

        Args:
            digit: One character.

        Returns:
            Points x, y of each line; empty for other characters.
        """

        def line(*parts: Sequence[tuple[float, float]] | np.ndarray) -> np.ndarray:
            return np.concatenate([np.array(part, np.float64) for part in parts])

        match digit:
            case "0":
                return [cls._arc(0.3, 0.5, 0.28, 0.5, 0, 360)]
            case "1":
                return [line([(0.1, 0.2), (0.35, 0), (0.35, 1)])]
            case "2":
                bow = cls._arc(0.3, 0.28, 0.27, 0.28, 190, 390)
                return [line(bow, [(0.02, 1), (0.58, 1)])]
            case "3":
                return [
                    cls._arc(0.28, 0.25, 0.26, 0.25, 200, 450),
                    cls._arc(0.28, 0.75, 0.3, 0.25, 270, 520),
                ]
            case "4":
                return [line([(0.45, 1), (0.45, 0), (0, 0.68), (0.6, 0.68)])]
            case "5":
                bow = cls._arc(0.28, 0.68, 0.3, 0.32, 225, 515)
                return [line([(0.53, 0), (0.1, 0), (0.06, 0.45)], bow)]
            case "6":
                tail = line([(0.02, 0.68), (0.08, 0.35), (0.25, 0.08), (0.48, 0)])
                return [cls._arc(0.3, 0.68, 0.28, 0.32, 0, 360), tail]
            case "7":
                return [line([(0.02, 0), (0.58, 0), (0.22, 1)])]
            case "8":
                return [
                    cls._arc(0.3, 0.25, 0.24, 0.25, 0, 360),
                    cls._arc(0.3, 0.75, 0.28, 0.25, 0, 360),
                ]
            case "9":
                tail = line([(0.58, 0.32), (0.52, 0.65), (0.35, 0.92), (0.12, 1)])
                return [cls._arc(0.3, 0.32, 0.28, 0.32, 0, 360), tail]
            case _:
                return []
