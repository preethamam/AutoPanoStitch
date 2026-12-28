"""Blending of one tile of the canvas."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, NamedTuple

import numpy as np

from autopanostitch.rendering.canvas import Box
from autopanostitch.rendering.pixel_kernels import Frame, Rays


class BlendMode(IntEnum):
    """How the images are combined."""

    SEAMS = 0  # one image per pixel, mixed at the seams in several bands
    AVERAGE = 1  # weighted average in several bands
    LINEAR = 2  # weighted average
    LAST = 3  # the last image is on top
    HEAVIEST = 4  # the image with the largest weight is on top


@dataclass
class TileImage:
    """One image of a tile."""

    number: int
    pixels: np.ndarray
    frame: Frame
    gains: np.ndarray
    #: Gains of the blocks of the canvas; an empty array: none.
    block_gains: np.ndarray
    #: The part of the tile that the image covers.
    top: int
    left: int
    height: int
    width: int


@dataclass
class TileJob:
    """Everything that a CPU or a GPU needs to blend a tile."""

    #: Tile with its margins in canvas pixels.
    top: int
    left: int
    height: int
    width: int
    #: Part that is written, relative to the tile.
    inner: Box
    mode: BlendMode
    bands: int
    sigma: float
    feathers_base: bool
    background: int
    images: list[TileImage] = field(default_factory=list)
    #: One for all images, or one per image.
    rays: list[Rays] = field(default_factory=list)
    labels: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), np.uint16))
    #: Canvas pixels per label along x and y.
    label_step: tuple[float, float] = (1, 1)
    #: Canvas pixels per block along x and y.
    block_step: tuple[float, float] = (1, 1)


class HalfKernel(NamedTuple):
    """Kernel that halves an image along one direction."""

    taps: np.ndarray
    #: Position of the first tap relative to twice the output position.
    first: int
    #: The weights continue outside of the image; otherwise they are 0 there.
    extends_weight: bool

    @classmethod
    def of(cls, sigma: float) -> HalfKernel:
        """Create a binomial kernel, or a Gaussian followed by [1 3 3 1] / 8.

        Args:
            sigma: Standard deviation of the Gaussian in pixels, 0 for the binomial kernel.

        Returns:
            Kernel to reduce an image.
        """
        if sigma <= 0:
            return cls(np.array([1, 4, 6, 4, 1], np.float32) / np.float32(16), -2, False)
        radius = min(math.ceil(2 * sigma), 30)
        gaussian = np.exp(-0.5 * np.arange(-radius, radius + 1) ** 2 / sigma**2)
        taps = np.convolve(gaussian / gaussian.sum(), [0.125, 0.375, 0.375, 0.125])
        return cls(taps.astype(np.float32), -radius - 1, True)


class DoubleKernel(NamedTuple):
    """Weights of the samples before, at and after a position when an image is enlarged."""

    even: np.ndarray
    odd: np.ndarray

    @classmethod
    def of(cls, sigma: float) -> DoubleKernel:
        """Create the kernel that belongs to `HalfKernel.of`.

        Args:
            sigma: The same number as for `HalfKernel.of`.

        Returns:
            Kernel to enlarge an image.
        """
        if sigma > 0:
            even, odd = [0.25, 0.75, 0], [0, 0.75, 0.25]
        else:
            even, odd = [0.125, 0.75, 0.125], [0, 0.5, 0.5]
        return cls(np.array(even, np.float32), np.array(odd, np.float32))


class Backend(ABC):
    """Runs the calculations for all pixels of an area.

    Arrays are those of NumPy or CuPy. Images have the four channels red, green, blue and
    weight.
    """

    @abstractmethod
    def start_tile(self, job: TileJob) -> list[Any]:
        """Prepare the images of a tile.

        Args:
            job: Work for the tile.

        Returns:
            One entry per image, which is given to the other functions.
        """

    @abstractmethod
    def zeros(self, shape: tuple[int, ...], kind: type) -> Any:
        """Create an array.

        Args:
            shape: Number of entries along each axis.
            kind: Type of the entries.

        Returns:
            Array filled with 0.
        """

    @abstractmethod
    def to_host(self, values: Any) -> np.ndarray:
        """Copy an array to the memory of the computer if it is not there.

        Args:
            values: Array of the backend.

        Returns:
            Array of NumPy with the same values.
        """

    @abstractmethod
    def add_weight(self, image: Any, total: Any) -> None:
        """Add the smooth weights of an image.

        Args:
            image: Entry of `start_tile`.
            total: Sum of the weights, changed in place (height x width).
        """

    @abstractmethod
    def choose_label(self, image: Any, number: int, label: int, best: Any, labels: Any) -> None:
        """Set the label where the image has the largest share of its number in the seams.

        Args:
            image: Entry of `start_tile`.
            number: Number of the image in the seams.
            label: Label of the image in the tile.
            best: Largest share so far, changed in place (height x width).
            labels: Labels, changed in place (height x width).
        """

    @abstractmethod
    def mark_labels(self, labels: Any, count: int) -> tuple[Any, Any]:
        """Find the rows and columns that each label uses.

        Args:
            labels: Labels of the tile, 0 for none (height x width).
            count: Number of labels.

        Returns:
            Flags for the rows (count x height) and for the columns (count x width).
        """

    @abstractmethod
    def warp(self, image: Any, box: Box, labels: Any, label: int, total: Any) -> Any:
        """Draw the colors and weights of an image for the bands.

        With labels the weight is 1 where the image is shown, otherwise it is divided by the sum of
        all weights.

        Args:
            image: Entry of `start_tile`.
            box: Part of the tile that is drawn.
            labels: Labels of the tile (height x width), or None.
            label: Label of the image.
            total: Sum of the weights of all images (height x width).

        Returns:
            Image of the size of `box`.
        """

    @abstractmethod
    def warp_weight(self, image: Any, box: Box) -> Any:
        """Draw the smooth weights of an image.

        Args:
            image: Entry of `start_tile`.
            box: Part of the tile that is drawn.

        Returns:
            Image of the size of `box` with the weights in the last of four channels.
        """

    @abstractmethod
    def overlay(self, image: Any, mode: BlendMode, target: Any) -> None:
        """Put an image on top of the others, or add it.

        Args:
            image: Entry of `start_tile`.
            mode: `LINEAR`, `LAST` or `HEAVIEST`.
            target: Image of the tile, changed in place.
        """

    @abstractmethod
    def halve(self, image: Any, kernel: HalfKernel) -> Any:
        """Reduce an image to half as many rows and columns.

        Args:
            image: Image with four channels.
            kernel: Kernel that smooths the image.

        Returns:
            Smaller image.
        """

    @abstractmethod
    def add_band(
        self, image: Any, smaller: Any, base: Any, kernel: DoubleKernel, target: Any
    ) -> None:
        """Add a band of an image to that of the tile.

        It is the difference to the next smaller image, or the image itself without one.

        Args:
            image: Image at the size of this band.
            smaller: Next smaller image, or None.
            base: Image with other weights for this band, or None.
            kernel: Kernel that enlarges the smaller image.
            target: Band of the tile, changed in place.
        """

    @abstractmethod
    def collapse(self, band: Any, smaller: Any, kernel: DoubleKernel, divides: bool) -> None:
        """Add the smaller bands to a band.

        Args:
            band: Band of the tile, changed in place.
            smaller: Sum of the smaller bands, or None.
            kernel: Kernel that enlarges the smaller bands.
            divides: Whether to divide the band by the sum of its weights first.
        """

    @abstractmethod
    def finish_tile(
        self, image: Any, total: Any, divides: bool, background: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Convert the colors to bytes and find the image pixels.

        Args:
            image: Colors and weights of the tile.
            total: Positive where an image is (height x width), or None to use the weights of
                `image`.
            divides: Whether to divide the colors by that number.
            background: Value of the pixels without an image.

        Returns:
            Colors as bytes, and flags for the rows and the columns with image pixels.
        """


class TileBlender:
    """Blends tiles. There is one backend for the CPU and one for the GPUs."""

    def __init__(self, backend: Backend) -> None:
        """Initialize the blender.

        Args:
            backend: Backend of the CPU or of one GPU.
        """
        self._backend = backend

    def blend(self, job: TileJob) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Blend one tile.

        Args:
            job: Work for the tile.

        Returns:
            Colors of the inner part, and flags for its rows and columns with image pixels.
        """
        images = self._backend.start_tile(job)
        shape = job.height, job.width
        inner = (
            slice(job.inner.top, job.inner.bottom + 1),
            slice(job.inner.left, job.inner.right + 1),
        )
        total = None
        if job.mode in (BlendMode.SEAMS, BlendMode.AVERAGE):
            total = self._backend.zeros(shape, np.float32)
            result = self._blend_bands(job, images, total)
            total = total[inner]
        else:
            result = self._backend.zeros((*shape, 4), np.float32)
            for image in images:
                self._backend.overlay(image, job.mode, result)
        divides = job.mode == BlendMode.LINEAR
        return self._backend.finish_tile(result[inner], total, divides, job.background)

    def _blend_bands(self, job: TileJob, images: list[Any], total: Any) -> Any:
        """Blend in several bands, one image at a time.

        Args:
            job: Work for the tile.
            images: Entries of `start_tile`.
            total: Array of zeros; afterwards it is positive where an image is (height x width).

        Returns:
            Colors of the tile with its margin.
        """
        labels = None
        used = [
            Box(image.top, image.top + image.height - 1, image.left, image.left + image.width - 1)
            for image in job.images
        ]
        if job.mode == BlendMode.SEAMS:
            labels = self._backend.zeros((job.height, job.width), np.uint16)
            for k, image in enumerate(images):
                self._backend.choose_label(image, job.images[k].number + 1, k + 1, total, labels)
            if not job.feathers_base:
                used = self._label_boxes(labels, len(images))
        else:
            for image in images:
                self._backend.add_weight(image, total)

        bands = [
            self._backend.zeros((job.height >> band, job.width >> band, 4), np.float32)
            for band in range(job.bands)
        ]
        for k, image in enumerate(images):
            if not used[k].is_empty:
                self._add_image(
                    job, image, self._extended(job, used[k]), labels, k + 1, total, bands
                )
        kernel = DoubleKernel.of(job.sigma)
        for band in range(job.bands - 1, -1, -1):
            smaller = bands[band + 1] if band + 1 < job.bands else None
            self._backend.collapse(bands[band], smaller, kernel, labels is not None)
        return bands[0]

    @staticmethod
    def _extended(job: TileJob, box: Box) -> Box:
        """Enlarge a box by the reach of a weight through the pyramid.

        Args:
            job: Work for the tile.
            box: Part of the tile where an image has a weight.

        Returns:
            Larger box, in steps of the last band.
        """
        unit = 1 << (job.bands - 1)
        gap = 3 * unit
        return Box(
            max(0, box.top - gap) // unit * unit,
            min(job.height, (box.bottom + gap + unit) // unit * unit) - 1,
            max(0, box.left - gap) // unit * unit,
            min(job.width, (box.right + gap + unit) // unit * unit) - 1,
        )

    def _label_boxes(self, labels: Any, count: int) -> list[Box]:
        """Find the part of the tile where each image is shown.

        Args:
            labels: Labels of the tile, 0 for none (height x width).
            count: Number of images.

        Returns:
            One box per image, empty if the image is not shown.
        """
        rows, columns = map(self._backend.to_host, self._backend.mark_labels(labels, count))
        result = []
        for k in range(count):
            y, x = np.flatnonzero(rows[k]), np.flatnonzero(columns[k])
            is_shown = len(y) > 0
            result.append(Box(int(y[0]), int(y[-1]), int(x[0]), int(x[-1])) if is_shown else Box())
        return result

    def _add_image(
        self,
        job: TileJob,
        image: Any,
        box: Box,
        labels: Any,
        label: int,
        total: Any,
        bands: list[Any],
    ) -> None:
        """Add all bands of an image to those of the tile.

        Args:
            job: Work for the tile.
            image: Entry of `start_tile`.
            box: Part of the tile that the image can change.
            labels: Labels of the tile (height x width), or None.
            label: Label of the image.
            total: Sum of the weights of all images (height x width).
            bands: Bands of the tile, changed in place, the largest first.
        """
        half, double = HalfKernel.of(job.sigma), DoubleKernel.of(job.sigma)
        colors = self._backend.warp(image, box, labels, label, total)
        base = None
        if labels is not None and job.feathers_base:
            base = self._backend.warp_weight(image, box)
        for band, target in enumerate(bands):
            rows = slice(box.top >> band, (box.bottom + 1) >> band)
            part = target[rows, box.left >> band : (box.right + 1) >> band]
            if band + 1 == len(bands):
                self._backend.add_band(colors, None, base, double, part)
                break
            smaller = self._backend.halve(colors, half)
            self._backend.add_band(colors, smaller, None, double, part)
            if base is not None:
                base = self._backend.halve(base, half)
            colors = smaller
