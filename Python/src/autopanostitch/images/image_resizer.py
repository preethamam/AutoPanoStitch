"""Change of the size of images."""

from __future__ import annotations

import math

import numpy as np
from numba import prange

from autopanostitch.utils.kernels import Jit, Kernels


class ResizeKernels(Kernels):
    """Separable filters: first the columns, then the rows."""

    @Jit.inlined
    def to_byte(value):
        """Round a number to a byte.

        Args:
            value: Number; it is limited to 0 to 255 (float32).

        Returns:
            Rounded number (uint8).
        """
        return np.uint8(min(max(value, np.float32(0)), np.float32(255)) + np.float32(0.5))

    @Jit.serial
    def add_rows(image, index, weight, line):
        """Compute the weighted sum of whole rows.

        Args:
            image: Image, with the channels of a row next to each other (uint8 array).
            index: Rows of the image (int array, taps).
            weight: Weights of the rows (float32 array, taps).
            line: Receives the sum (float32 array).
        """
        line[:] = 0
        for t in range(index.size):
            factor = weight[t]
            if factor == 0:
                continue
            row = image[index[t]]
            for x in range(line.size):
                line[x] += factor * np.float32(row[x])

    @Jit.vectorized
    def add_columns(line, index, weight, channels, channel):
        """Compute the weighted sum of some pixels of a row.

        Args:
            line: Row, with the channels next to each other (float32 array).
            index: Columns of the pixels (int array, taps).
            weight: Weights of the pixels (float32 array, taps).
            channels: Number of channels (int).
            channel: Channel that is summed up (int).

        Returns:
            Sum (float32).
        """
        total = np.float32(0)
        for t in range(index.size):
            total += weight[t] * line[index[t] * channels + channel]
        return total

    @Jit.parallel
    def resize(image, index_y, weight_y, index_x, weight_x, channels):
        """Resize an image and round the result after both passes, as MATLAB does.

        Args:
            image: Image, with the channels of a row next to each other (uint8 array).
            index_y: Input rows of each output row (int array, height x taps).
            weight_y: Weights of these rows (float32 array, height x taps).
            index_x: Input columns of each output column (int array, width x taps).
            weight_x: Weights of these columns (float32 array, width x taps).
            channels: Number of channels (int).

        Returns:
            Resized image in the same layout (uint8 array).
        """
        height, width = index_y.shape[0], index_x.shape[0]
        result = np.empty((height, width * channels), np.uint8)
        blocks = (height + 31) // 32
        for block in prange(blocks):
            line = np.empty(image.shape[1], np.float32)
            for y in range(32 * block, min(32 * block + 32, height)):
                ResizeKernels.add_rows(image, index_y[y], weight_y[y], line)
                # MATLAB stores the first pass as bytes, too
                for x in range(line.size):
                    line[x] = np.float32(ResizeKernels.to_byte(line[x]))
                for x in range(width):
                    for c in range(channels):
                        result[y, x * channels + c] = ResizeKernels.to_byte(
                            ResizeKernels.add_columns(line, index_x[x], weight_x[x], channels, c)
                        )
        return result

    @Jit.parallel
    def reduce(image, index_y, weight_y, index_x, weight_x, channels):
        """Resize an image without rounding.

        Args:
            image: Image, with the channels of a row next to each other (uint8 array).
            index_y: Input rows of each output row (int array, height x taps).
            weight_y: Weights of these rows (float32 array, height x taps).
            index_x: Input columns of each output column (int array, width x taps).
            weight_x: Weights of these columns (float32 array, width x taps).
            channels: Number of channels (int).

        Returns:
            Resized image in the same layout, from 0 to 1 (float32 array).
        """
        height, width = index_y.shape[0], index_x.shape[0]
        result = np.empty((height, width * channels), np.float32)
        for y in prange(height):
            line = np.empty(image.shape[1], np.float32)
            ResizeKernels.add_rows(image, index_y[y], weight_y[y] / np.float32(255), line)
            for x in range(width):
                for c in range(channels):
                    result[y, x * channels + c] = ResizeKernels.add_columns(
                        line, index_x[x], weight_x[x], channels, c
                    )
        return result

    @Jit.parallel
    def gray(image):
        """Compute the brightness with the weights of MATLAB.

        Args:
            image: RGB image (uint8 array, height x width x 3).

        Returns:
            Gray image (uint8 array, height x width).
        """
        height, width = image.shape[0], image.shape[1]
        result = np.empty((height, width), np.uint8)
        for y in prange(height):
            for x in range(width):
                result[y, x] = np.uint8(
                    0.298936021293775 * image[y, x, 0]
                    + 0.587043074451121 * image[y, x, 1]
                    + 0.114020904255103 * image[y, x, 2]
                    + 0.5
                )
        return result


class ImageResizer:
    """Resizes like imresize of MATLAB: cubic, with a wider kernel when it reduces."""

    @classmethod
    def reduce_to_limits(cls, image: np.ndarray, max_height: float, max_width: float) -> np.ndarray:
        """Reduce an image that is too large with one factor for both sides.

        Args:
            image: Image (height x width x channels, uint8).
            max_height: Largest height in pixels.
            max_width: Largest width in pixels.

        Returns:
            Reduced image, or the image itself if it is small enough.
        """
        height, width = image.shape[:2]
        scale = min(max_height / height, max_width / width)
        if scale >= 1:
            return image
        size = max(1, math.ceil(scale * height)), max(1, math.ceil(scale * width))
        return cls._resize(image, size, (scale, scale))

    @classmethod
    def resize_to(cls, image: np.ndarray, height: int, width: int) -> np.ndarray:
        """Resize an image to a given size.

        Args:
            image: Image (height x width x channels, uint8).
            height: New height in pixels.
            width: New width in pixels.

        Returns:
            Resized image.
        """
        scales = height / image.shape[0], width / image.shape[1]
        return cls._resize(image, (height, width), scales)

    @classmethod
    def reduce_smoothly(cls, image: np.ndarray, height: int, width: int) -> np.ndarray:
        """Make a small copy with a triangular kernel.

        Args:
            image: Image (height x width x channels, uint8).
            height: New height in pixels.
            width: New width in pixels.

        Returns:
            Small image with values from 0 to 1 (float32).
        """
        rows, columns, channels = image.shape
        vertical = cls._weights(rows, height, height / rows, cubic=False)
        horizontal = cls._weights(columns, width, width / columns, cubic=False)
        flat = image.reshape(rows, columns * channels)
        result: np.ndarray = ResizeKernels.reduce(flat, *vertical, *horizontal, channels)
        return result.reshape(height, width, channels)

    @staticmethod
    def gray(image: np.ndarray) -> np.ndarray:
        """Compute the brightness with the weights of rgb2gray of MATLAB.

        Args:
            image: RGB image (height x width x 3, uint8).

        Returns:
            Gray image (height x width, uint8).
        """
        result: np.ndarray = ResizeKernels.gray(image)
        return result

    @classmethod
    def _resize(
        cls, image: np.ndarray, size: tuple[int, int], scales: tuple[float, float]
    ) -> np.ndarray:
        """Resize an image with a cubic kernel.

        Args:
            image: Image (height x width x channels, uint8).
            size: New height and width in pixels.
            scales: Factors along y and x, which decide the positions of the pixels.

        Returns:
            Resized image.
        """
        rows, columns, channels = image.shape
        vertical = cls._weights(rows, size[0], scales[0], cubic=True)
        horizontal = cls._weights(columns, size[1], scales[1], cubic=True)
        flat = image.reshape(rows, columns * channels)
        result: np.ndarray = ResizeKernels.resize(flat, *vertical, *horizontal, channels)
        return result.reshape(*size, channels)

    @staticmethod
    def _weights(
        length: int, count: int, scale: float, *, cubic: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute the input pixels of each output pixel, and their weights.

        Args:
            length: Number of input pixels along this axis.
            count: Number of output pixels along this axis.
            scale: Factor between both.
            cubic: Whether the kernel is cubic; otherwise it is triangular.

        Returns:
            Indices and weights, both output pixels x taps.
        """
        shrink = min(scale, 1.0)  # a wider kernel avoids aliasing
        width = (4 if cubic else 2) / shrink
        taps = math.ceil(width) + 2
        # Positions in the input; the formula counts from 1, as MATLAB does
        center = np.arange(1, count + 1) / scale + 0.5 * (1 - 1 / scale)
        left = np.floor(center - width / 2).astype(np.int64)
        index = left[:, None] + np.arange(taps)
        x = np.abs(shrink * (center[:, None] - index))
        if cubic:
            near = (1.5 * x - 2.5) * x * x + 1
            far = ((-0.5 * x + 2.5) * x - 4) * x + 2
            weight = np.where(x <= 1, near, np.where(x <= 2, far, 0.0))
        else:
            weight = np.maximum(1 - x, 0.0)
        weight /= weight.sum(axis=1, keepdims=True)
        index = (index - 1) % (2 * length)  # mirrored at the borders
        index = np.where(index >= length, 2 * length - 1 - index, index)
        return index.astype(np.int64), weight.astype(np.float32)
