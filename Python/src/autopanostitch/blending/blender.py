"""Blending of the images on the canvas."""

from __future__ import annotations

import math
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from autopanostitch.gpu.device_pool import DevicePool
from autopanostitch.rendering.canvas import Box, Canvas, Coverage
from autopanostitch.rendering.projection import RenderOptions
from autopanostitch.utils.message_log import MessageLog, Stopwatch

from .cpu_backend import CpuBackend
from .seam_finder import SeamFinder, Seams
from .tile_blender import BlendMode, TileBlender, TileImage, TileJob


@dataclass
class BlendedCanvas:
    """The colors of a canvas."""

    pixels: np.ndarray
    #: The outermost image pixels; empty if there are none.
    covered: Box


class TilePlan:
    """Tiles of similar size, aligned with the coarsest band.

    The margin around a tile has all pixels that its pyramid needs, so the result does not
    depend on the size of the tiles.
    """

    def __init__(self, canvas: Canvas, coverage: Coverage, bands: int, sigma: float) -> None:
        """Compute the margin from the number of bands.

        Args:
            canvas: Canvas that is divided.
            coverage: Parts of the canvas that the images cover.
            bands: Number of bands.
            sigma: Standard deviation of the smoothing between two bands, 0 for the binomial kernel.
        """
        self._size = canvas.size
        self._coverage = coverage
        self._unit = 1 << (bands - 1)
        self.margin = (2 * math.ceil(2 * sigma) + 4 if sigma > 0 else 4) * self._unit

    def split(self, side: int) -> list[Box]:
        """Divide the canvas into tiles and leave out those without an image.

        Args:
            side: Largest height and width of a tile in pixels.

        Returns:
            Tiles without their margins.
        """
        rows, columns = (self._parts(length, side) for length in self._size)
        tiles = [Box(*row, *column) for row in rows for column in columns]
        return [tile for tile in tiles if any(not b.is_empty for b in self._coverage.boxes(tile))]

    def with_margin(self, tile: Box) -> Box:
        """Add the margin to a tile.

        Args:
            tile: Tile without its margin.

        Returns:
            Tile with its margin; it can be a little larger than the canvas.
        """
        unit = self._unit
        height, width = self._size
        return Box(
            max(0, tile.top - self.margin) // unit * unit,
            -(-min(tile.bottom + 1 + self.margin, height) // unit) * unit - 1,
            max(0, tile.left - self.margin) // unit * unit,
            -(-min(tile.right + 1 + self.margin, width) // unit) * unit - 1,
        )

    def _parts(self, length: int, side: int) -> list[tuple[int, int]]:
        """Divide one side of the canvas.

        Args:
            length: Length of the side in pixels.
            side: Largest length of a part in pixels.

        Returns:
            First and last pixel of each part.
        """
        unit = self._unit
        most = max(max(side, 64) // unit * unit, unit)
        count = math.ceil(length / most)
        step = math.ceil(math.ceil(length / count) / unit) * unit
        return [(first, min(first + step, length) - 1) for first in range(0, length, step)]


class Blender:
    """Blends the images tile by tile, on the GPUs if there are some, or on the CPU."""

    WORK_PER_GPU = 1.5e8  # image pixels that outweigh the start of another GPU
    SMALLEST, LARGEST = 512, 8192  # sides of the tiles on a GPU

    def __init__(self, options: RenderOptions, devices: DevicePool) -> None:
        """Initialize the blender.

        Args:
            options: Settings of the rendering.
            devices: GPUs that can be used.
        """
        self._options = options
        self._devices = devices

    def blend(
        self,
        images: Sequence[np.ndarray],
        canvas: Canvas,
        coverage: Coverage,
        gains: np.ndarray,
        log: MessageLog,
    ) -> BlendedCanvas:
        """Blend the images of a panorama.

        Args:
            images: Colors of each image (height x width x 3, uint8).
            canvas: Canvas of the panorama.
            coverage: Parts of the canvas that the images cover.
            gains: One row per image and one column per color.
            log: Receives the messages.

        Returns:
            Colors of the canvas.
        """
        job = BlendingJob(self._options, images, canvas, coverage, gains, log)
        if not self._blend_on_gpus(job):
            backend = CpuBackend()
            side = self._options.tile_size or max(1024, 8 * job.plan.margin)
            for tile in job.plan.split(side):
                job.store(tile, TileBlender(backend).blend(job.tile(tile)))
        return job.result()

    def _blend_on_gpus(self, job: BlendingJob) -> bool:
        """Blend all tiles on the GPUs.

        Args:
            job: Data of the panorama.

        Returns:
            False if there is no GPU or one of them fails.
        """
        most = min(len(self._devices), 1 + int(job.coverage.work() / self.WORK_PER_GPU))
        if most == 0:
            return False
        import cupy

        from autopanostitch.gpu.device_pool import Device
        from autopanostitch.gpu.gpu_backend import GpuBackend

        tiles: list[Box] = []
        lock = threading.Lock()
        is_planned = False

        def next_tile(most_pixels: float) -> Box | None:
            nonlocal is_planned
            with lock:
                if not is_planned:
                    tiles.extend(job.plan.split(self._gpu_side(job, most_pixels, most)))
                    is_planned = True
                return tiles.pop() if tiles else None

        def blend_or_split(backend: GpuBackend, tile: Box) -> None:
            """Halve a tile until it fits into the memory; the smallest go to the CPU."""
            blended = backend.blend(job.tile(tile))
            if blended is None and max(tile.height, tile.width) <= self.SMALLEST:
                job.log.warn("Not enough free GPU memory; blending a tile on the CPU instead.")
                blended = TileBlender(CpuBackend()).blend(job.tile(tile))
            if blended is not None:
                job.store(tile, blended)
                return
            if tile.height >= tile.width:
                middle = tile.top + (tile.height + 1) // 2
                parts = tile._replace(bottom=middle - 1), tile._replace(top=middle)
            else:
                middle = tile.left + (tile.width + 1) // 2
                parts = tile._replace(right=middle - 1), tile._replace(left=middle)
            for part in parts:
                blend_or_split(backend, part)

        def run(device: Device) -> None:
            with cupy.cuda.Device(device.index):
                backend = GpuBackend(device, self._devices)
                while (tile := next_tile(backend.most_pixels)) is not None:
                    blend_or_split(backend, tile)
                backend.finish()

        try:
            if most == 1:
                run(self._devices.devices[0])
            else:
                with ThreadPoolExecutor(most) as threads:
                    list(threads.map(run, self._devices.devices[:most]))
        except Exception as error:
            job.log.warn(f"A GPU failed ({error}); the CPU blends the panorama.")
            return False
        return True

    def _gpu_side(self, job: BlendingJob, most_pixels: float, gpus: int) -> int:
        """Choose the size of the tiles for the GPUs.

        Args:
            job: Data of the panorama.
            most_pixels: Largest number of pixels, with margins, that fits into the memory of a GPU.
            gpus: Number of GPUs that share the tiles.

        Returns:
            Largest height and width of a tile in pixels.
        """
        if self._options.tile_size > 0:
            return self._options.tile_size
        side = int(math.sqrt(most_pixels)) - 2 * job.plan.margin
        side = min(max(side, self.SMALLEST), self.LARGEST)
        if gpus > 1:  # enough tiles to share
            share = math.ceil(math.sqrt(math.prod(job.canvas.size) / (4 * gpus)))
            side = min(side, max(2048, share))
        return side


class BlendingJob:
    """The data of one panorama, and its colors as far as they are done."""

    _NO_GAINS = np.zeros((0, 0), np.float32)

    def __init__(
        self,
        options: RenderOptions,
        images: Sequence[np.ndarray],
        canvas: Canvas,
        coverage: Coverage,
        gains: np.ndarray,
        log: MessageLog,
    ) -> None:
        """Choose the method, and find the seams if it needs them.

        Args:
            options: Settings of the rendering.
            images: Colors of each image (height x width x 3, uint8).
            canvas: Canvas of the panorama.
            coverage: Parts of the canvas that the images cover.
            gains: One row per image and one column per color.
            log: Receives the messages.
        """
        self.canvas = canvas
        self.coverage = coverage
        self.log = log
        self._images = images
        self._gains = gains
        self._bands, self._sigma = 1, 0.0
        self._seams: Seams | None = None
        settings = options.blending
        self._feathers_base = settings.seam_base == "feather"
        self._background = 255 if options.panorama.canvas_color == "white" else 0
        if settings.method == "linear":
            self._mode = BlendMode.LINEAR
        elif settings.method == "none":
            self._mode = BlendMode.LAST if canvas.shares_rays else BlendMode.HEAVIEST
        else:
            most_bands = max(1, int(math.log2(min(canvas.size))))
            time = Stopwatch()
            finder = SeamFinder.create(settings.seam_finder, options.gains)
            self._seams = finder.find(images, canvas, coverage, gains)
            if self._seams is not None:
                log.add(f"Seams: {time.seconds:.3f} seconds")
                self._mode = BlendMode.SEAMS
                self._bands = min(settings.seam_bands, most_bands)
            else:
                self._mode = BlendMode.AVERAGE
                self._bands = min(settings.bands, most_bands)
                self._sigma = settings.sigma
        self.plan = TilePlan(canvas, coverage, self._bands, self._sigma)
        self._pixels = np.full((*canvas.size, 3), self._background, np.uint8)
        self._covered: list[Box] = []

    def tile(self, tile: Box) -> TileJob:
        """Collect the data for one tile.

        Args:
            tile: Tile without its margin.

        Returns:
            Work for a `TileBlender`.
        """
        area = self.plan.with_margin(tile)
        job = TileJob(
            area.top,
            area.left,
            area.height,
            area.width,
            Box(
                tile.top - area.top,
                tile.bottom - area.top,
                tile.left - area.left,
                tile.right - area.left,
            ),
            self._mode,
            self._bands,
            self._sigma,
            self._feathers_base,
            self._background,
        )
        seams = self._seams
        if seams is not None:
            job.labels, job.label_step = seams.labels, seams.step
            job.block_step = seams.block_step
        x, y = np.arange(area.left, area.right + 1), np.arange(area.top, area.bottom + 1)
        for number, box in enumerate(self.coverage.boxes(area)):
            if box.is_empty:
                continue
            has_blocks = seams is not None and seams.block_gains is not None
            job.images.append(
                TileImage(
                    number,
                    self._images[number],
                    self.canvas.frame(number),
                    self._gains[number],
                    seams.block_gains[number] if has_blocks else self._NO_GAINS,  # type: ignore
                    box.top - area.top,
                    box.left - area.left,
                    box.height,
                    box.width,
                )
            )
            if not job.rays or not self.canvas.shares_rays:
                job.rays.append(self.canvas.rays(number, x, y))
        return job

    def store(self, tile: Box, blended: tuple[np.ndarray, np.ndarray, np.ndarray]) -> None:
        """Keep the colors of a tile and the limits of its image pixels.

        Args:
            tile: Tile without its margin.
            blended: Colors of the tile, and flags for its rows and columns with image pixels.
        """
        pixels, *covered = blended
        self._pixels[tile.top : tile.bottom + 1, tile.left : tile.right + 1] = pixels
        rows, columns = map(np.flatnonzero, covered)
        if len(rows) > 0:
            self._covered.append(
                Box(
                    tile.top + int(rows[0]),
                    tile.top + int(rows[-1]),
                    tile.left + int(columns[0]),
                    tile.left + int(columns[-1]),
                )
            )

    def result(self) -> BlendedCanvas:
        """Return the canvas when all tiles are done."""
        if not self._covered:
            return BlendedCanvas(self._pixels, Box())
        tops, bottoms, lefts, rights = zip(*self._covered, strict=True)
        return BlendedCanvas(self._pixels, Box(min(tops), max(bottoms), min(lefts), max(rights)))
