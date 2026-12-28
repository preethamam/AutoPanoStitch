"""The surface of a panorama, unrolled into pixels."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from .camera import Size
from .pixel_kernels import Frame, PixelKernels, Rays

if TYPE_CHECKING:
    from .projection import Projection


class Box(NamedTuple):
    """Rectangle of pixels with its first and last rows and columns."""

    top: int = 0
    bottom: int = -1
    left: int = 0
    right: int = -1

    @property
    def is_empty(self) -> bool:
        """Whether there are no pixels."""
        return self.bottom < self.top or self.right < self.left

    @property
    def height(self) -> int:
        """Number of rows."""
        return self.bottom - self.top + 1

    @property
    def width(self) -> int:
        """Number of columns."""
        return self.right - self.left + 1

    def common(self, other: Box) -> Box:
        """Find the part that two boxes share.

        Args:
            other: Other box.

        Returns:
            Common part, which can be empty.
        """
        return Box(
            max(self.top, other.top),
            min(self.bottom, other.bottom),
            max(self.left, other.left),
            min(self.right, other.right),
        )


@dataclass
class Canvas:
    """Maps canvas pixels to the images and directions to canvas pixels.

    The center of the first pixel is (0, 0).
    """

    projection: Projection
    size: Size
    #: Surface position x, y of the first pixel.
    origin: np.ndarray
    #: Pixels per surface unit along x and y.
    scale: np.ndarray
    #: Maps rays to pixels, for each image.
    to_image: list[np.ndarray]
    image_sizes: list[Size]
    #: Pixels far from the optical axis of an image weigh less.
    weighs_angle: bool = True
    #: Pixels of a full turn, infinite without wrap-around.
    period: float = math.inf
    #: Border pixels that do not shrink with the panorama.
    edge_pad: float = 0

    @property
    def box(self) -> Box:
        """The whole canvas."""
        return Box(0, self.size[0] - 1, 0, self.size[1] - 1)

    def position(self, rays: np.ndarray) -> np.ndarray:
        """Compute the canvas positions of rays.

        Args:
            rays: Rays in the view (... x 3).

        Returns:
            Positions x, y in pixels (... x 2), not finite if the projection does not show them.
        """
        at = self.projection.to_surface(rays)
        if self.projection.is_transposed:
            at = at[..., ::-1]
        result: np.ndarray = (at - self.origin) * self.scale
        return result

    def rays(self, image: int, x: np.ndarray, y: np.ndarray) -> Rays:
        """Compute the rays through some canvas pixels for one image.

        Args:
            image: Index of the image.
            x: Columns of the canvas.
            y: Rows of the canvas.

        Returns:
            Rays for all combinations of the columns and rows.
        """
        first = self.origin
        if self.projection.centers_frames:
            first = first - self.projection.frame_center(
                self.to_image[image], self.image_sizes[image]
            )
        a, b = first[0] + x / self.scale[0], first[1] + y / self.scale[1]
        if self.projection.is_transposed:
            return self.projection.rays(b, a)._replace(is_transposed=True)
        return self.projection.rays(a, b)

    @property
    def shares_rays(self) -> bool:
        """Whether `rays` gives the same for all images."""
        return not self.projection.centers_frames

    def frame(self, image: int, *, feathers: bool = True) -> Frame:
        """Create the mapping from the rays to one image.

        Args:
            image: Index of the image.
            feathers: Whether the weight falls to the borders of the image.

        Returns:
            Mapping for the compiled functions.
        """
        matrix, size = self.to_image[image], self.image_sizes[image]
        if self.projection.centers_frames:
            # Rays from the center of the image keep the digits that single precision would
            # lose on large canvases. The center must not depend on the tile: tiles have to
            # agree at their borders
            shift = np.eye(3)
            shift[:2, 2] = self.projection.frame_center(matrix, size)
            matrix = matrix @ shift
            matrix = matrix / abs(matrix[2, 2])
        return Frame(
            np.ascontiguousarray(matrix, np.float32).ravel(),
            np.float32(size[0]),
            np.float32(size[1]),
            self.weighs_angle,
            feathers,
        )


class Coverage:
    """Which image covers which part of the canvas, on a coarse grid."""

    MOST = 512  # grid lines

    def __init__(self, canvas: Canvas) -> None:
        """Test which images cover the points of the grid.

        Args:
            canvas: Canvas of the panorama.
        """
        self._size = canvas.size
        self._y, self._x = (self._grid(length) for length in canvas.size)
        self._step_x = float(np.diff(self._x).max(initial=0))
        self._step_y = float(np.diff(self._y).max(initial=0))
        images = len(canvas.to_image)
        shape = len(self._y), len(self._x)
        #: Image, row and column.
        self._mask = np.empty((images, *shape), np.bool_)
        rays = canvas.rays(0, self._x, self._y)
        for image in range(images):
            if image > 0 and not canvas.shares_rays:
                rays = canvas.rays(image, self._x, self._y)
            frame = canvas.frame(image, feathers=False)
            self._mask[image] = PixelKernels.cover(rays, frame, *shape)

    @classmethod
    def _grid(cls, length: int) -> np.ndarray:
        """Spread grid lines over one side of the canvas.

        Args:
            length: Length of the side in pixels.

        Returns:
            Positions of the lines in pixels, at most `MOST`.
        """
        count = min(length, cls.MOST)
        step = (length - 1) / max(count - 1, 1)
        result: np.ndarray = np.floor(np.arange(count) * step + 0.5)
        return result

    def boxes(self, area: Box) -> list[Box]:
        """Find the part of an area that each image covers.

        The boxes are up to one grid cell too large. The grid may miss nothing that is larger than a
        cell.

        Args:
            area: Part of the canvas.

        Returns:
            One box per image, empty if the image does not cover the area.
        """
        columns = self._range(self._x, area.left - self._step_x, area.right + self._step_x)
        rows = self._range(self._y, area.top - self._step_y, area.bottom + self._step_y)
        part = self._mask[:, rows, columns]
        x, y = self._x[columns], self._y[rows]
        in_column, in_row = part.any(axis=1), part.any(axis=2)
        result = []
        for image in range(len(part)):
            box = Box()
            if in_row[image].any():
                used_x, used_y = x[in_column[image]], y[in_row[image]]
                box = Box(
                    int(max(used_y[0] - self._step_y, area.top)),
                    int(min(used_y[-1] + self._step_y, area.bottom)),
                    int(max(used_x[0] - self._step_x, area.left)),
                    int(min(used_x[-1] + self._step_x, area.right)),
                )
            result.append(Box() if box.is_empty else box)
        return result

    def footprints(self) -> np.ndarray:
        """Estimate the canvas pixels that each image covers.

        Returns:
            Number of pixels of each image.
        """
        result: np.ndarray = self._mask.mean(axis=(1, 2)) * self._size[0] * self._size[1]
        return result

    def work(self) -> float:
        """Estimate the pixels of all images on the canvas.

        Returns:
            Number of pixels; common parts count several times.
        """
        return float(self.footprints().sum())

    @staticmethod
    def _range(positions: np.ndarray, low: float, high: float) -> slice:
        """Find the grid lines in a range.

        Args:
            positions: Positions of the lines in increasing order.
            low: Smallest position.
            high: Largest position.

        Returns:
            Index of these lines.
        """
        first = np.searchsorted(positions, low, side="left")
        return slice(int(first), int(np.searchsorted(positions, high, side="right")))


class CanvasLayer:
    """One image drawn on a reduced copy of the canvas."""

    def __init__(self, box: Box, colors: np.ndarray, mask: np.ndarray) -> None:
        """Initialize the layer.

        Args:
            box: Rows and columns of the reduced canvas.
            colors: Colors (height x width x 3, float32).
            mask: Pixels that the image covers (height x width).
        """
        #: Rows and columns of the reduced canvas.
        self.box = box
        #: Row, column and channel; single precision.
        self.colors = colors
        self.mask = mask

    @classmethod
    def draw(
        cls,
        pixels: np.ndarray,
        canvas: Canvas,
        image: int,
        box: Box,
        x: np.ndarray,
        y: np.ndarray,
        gains: np.ndarray | None = None,
        to_unit: float = 1,
        extends: bool = False,
    ) -> CanvasLayer:
        """Draw an image at some canvas pixels.

        Args:
            pixels: Colors of the image, or of a reduced copy.
            canvas: Canvas of the panorama.
            image: Index of the image.
            box: Rows and columns of the reduced canvas.
            x: Canvas column for each column of the box.
            y: Canvas row for each row of the box.
            gains: Factor for each color; None: 1.
            to_unit: Factor for the values of the pixels.
            extends: Whether the colors continue outside of the image.

        Returns:
            Layer.
        """
        colors, mask = PixelKernels.draw(
            pixels,
            canvas.rays(image, x, y),
            canvas.frame(image),
            len(y),
            len(x),
            np.ones(3, np.float32) if gains is None else gains,
            np.float32(to_unit),
            extends,
        )
        return cls(box, colors, mask)

    def part(self, box: Box) -> tuple[slice, slice]:
        """Find a part of the reduced canvas in the arrays of this layer.

        Args:
            box: Rows and columns of the reduced canvas.

        Returns:
            Index of the rows and columns.
        """
        rows = slice(box.top - self.box.top, box.bottom - self.box.top + 1)
        return rows, slice(box.left - self.box.left, box.right - self.box.left + 1)

    @staticmethod
    def pairs(
        layers: Sequence[CanvasLayer | None], first: int
    ) -> list[tuple[int, CanvasLayer, Box]]:
        """Find all later layers that share pixels with a layer.

        Args:
            layers: Layers; None for images without pixels.
            first: Index of the layer.

        Returns:
            Index, layer and common box of each one.
        """
        layer = layers[first]
        result = []
        for number in range(first + 1, len(layers)):
            other = layers[number]
            if layer is None or other is None:
                continue
            common = layer.box.common(other.box)
            if not common.is_empty:
                result.append((number, other, common))
        return result
