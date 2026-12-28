"""Cropping of panoramas."""

from __future__ import annotations

import numpy as np

from autopanostitch.images.image_resizer import ImageResizer
from autopanostitch.rendering.canvas import Box
from autopanostitch.settings.settings import OutputSettings
from autopanostitch.utils.kernels import Jit, Kernels


class CropKernels(Kernels):
    """Background and largest rectangle."""

    @Jit.serial
    def background(is_dark):
        """Find the part of a mask that is connected with the border.

        Args:
            is_dark: Pixels that could be background (bool array, height x width).

        Returns:
            Background (bool array, height x width).
        """
        height, width = is_dark.shape
        result = np.zeros((height, width), np.bool_)
        waiting = np.empty((height * width, 2), np.int32)
        count = 0
        for y in range(height):
            step = 1 if y == 0 or y == height - 1 else max(width - 1, 1)
            for x in range(0, width, step):
                if is_dark[y, x] and not result[y, x]:
                    result[y, x] = True
                    waiting[count] = (y, x)
                    count += 1
        while count > 0:
            count -= 1
            y, x = waiting[count]
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                i, j = y + dy, x + dx
                is_inside = 0 <= i < height and 0 <= j < width
                if is_inside and is_dark[i, j] and not result[i, j]:
                    result[i, j] = True
                    waiting[count] = (i, j)
                    count += 1
        return result

    @Jit.serial
    def largest_rectangle(background):
        """Find the largest rectangle without background.

        Args:
            background: Pixels of the background (bool array, height x width).

        Returns:
            First and last row, first and last column; (0, -1, 0, -1) if there is none.
        """
        height, width = background.shape
        rows = np.zeros(width + 1, np.int64)  # without background above; the last one ends a row
        lefts, heights = np.empty(width + 1, np.int64), np.empty(width + 1, np.int64)
        largest, best = 0, (0, -1, 0, -1)
        for y in range(height):
            for x in range(width):
                rows[x] = 0 if background[y, x] else rows[x] + 1
            count = 0  # of rising steps
            for x in range(width + 1):
                left = x
                while count > 0 and heights[count - 1] >= rows[x]:
                    count -= 1
                    left = lefts[count]
                    area = heights[count] * (x - left)
                    if area > largest:
                        largest = area
                        best = (y - heights[count] + 1, y, left, x - 1)
                lefts[count], heights[count] = left, rows[x]
                count += 1
        return best


class PanoramaCropper:
    """Finds the largest rectangle of a panorama without background.

    Dark or bright spots inside of the images are not background.
    """

    def __init__(self, output: OutputSettings, *, is_white: bool) -> None:
        """Initialize the cropper.

        Args:
            output: Settings of the output.
            is_white: Whether the background is white; otherwise it is black.
        """
        self._is_white = is_white
        self._limit = output.white_range if is_white else output.black_range

    def crop(self, picture: np.ndarray) -> np.ndarray | None:
        """Crop a picture to the rectangle.

        Args:
            picture: RGB picture.

        Returns:
            Cropped copy, or None if the picture has only background.
        """
        box = self.find(picture)
        if box.is_empty:
            return None
        part = picture[box.top : box.bottom + 1, box.left : box.right + 1]
        return np.ascontiguousarray(part)

    def find(self, picture: np.ndarray) -> Box:
        """Find the rectangle.

        Args:
            picture: RGB picture.

        Returns:
            Rectangle, which is empty if the picture has only background.
        """
        gray = ImageResizer.gray(picture)
        is_dark = gray > self._limit if self._is_white else gray <= self._limit
        return Box(*CropKernels.largest_rectangle(CropKernels.background(is_dark)))
