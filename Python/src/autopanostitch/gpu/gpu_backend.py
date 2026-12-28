"""Blending on a GPU. Only used if CuPy is installed."""

from __future__ import annotations

from typing import Any, ClassVar

import cupy
import numpy as np

from autopanostitch.blending.tile_blender import (
    Backend,
    BlendMode,
    DoubleKernel,
    HalfKernel,
    TileBlender,
    TileJob,
)
from autopanostitch.rendering.canvas import Box
from autopanostitch.rendering.pixel_kernels import Rays

from .device_pool import Device, DevicePool, GpuProgram


class GpuBackend(Backend):
    """Runs blending.cu on the current GPU. The images stay in its memory for the next tiles."""

    BYTES_PER_PIXEL = 90  # labels, bands and one image
    BLOCK = (32, 8)

    #: The structure `Image` of blending.cu.
    IMAGE: ClassVar[np.dtype[Any]] = np.dtype(
        [
            *((name, np.uint64) for name in ("sx", "cx", "cy", "sy", "cz", "depth", "visible")),
            ("pixels", np.uint64),
            ("block_gains", np.uint64),
            ("block_size", np.int32, 2),
            ("block_step", np.float32, 2),
            ("m", np.float32, 9),
            ("frame_size", np.float32, 2),
            ("gains", np.float32, 3),
            *((name, np.int32) for name in ("ray_width", "is_transposed", "weighs_angle")),
            ("feathers", np.int32),
            ("size", np.int32, 2),
            ("canvas", np.int32, 2),
        ],
        align=True,
    )
    #: The structure `Doubler` of blending.cu.
    DOUBLER: ClassVar[np.dtype[Any]] = np.dtype(
        [
            ("source", np.uint64),
            ("size", np.int32, 2),
            ("even", np.float32, 3),
            ("odd", np.float32, 3),
        ],
        align=True,
    )

    def __init__(self, device: Device, devices: DevicePool) -> None:
        """Measure the free memory of a GPU.

        Args:
            device: GPU, which must be the current one.
            devices: Pool of the GPU.
        """
        self._program = GpuProgram.on(device.index, "blending")
        self._free = devices.free_memory(device)
        self._kept = device.total_memory // (4 * devices.users)
        self._images: dict[int, Any] = {}
        self._used: list[Any] = []

    @property
    def most_pixels(self) -> float:
        """Largest number of tile pixels that fit into the free memory."""
        return 0.7 * self._free / self.BYTES_PER_PIXEL

    def blend(self, job: TileJob) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Blend a tile if the memory is large enough.

        Args:
            job: Work for the tile.

        Returns:
            Colors of the inner part, and flags for its rows and columns with image pixels; None if
            the memory is too small.
        """
        try:
            return TileBlender(self).blend(job)
        except cupy.cuda.memory.OutOfMemoryError:
            pass  # the arrays of the tile are free after this block
        self.finish(everything=True)
        return None

    def finish(self, *, everything: bool = False) -> None:
        """Forget the images, and return the memory if it is too much to keep it.

        Args:
            everything: Whether to return the memory in any case.
        """
        self._images.clear()
        self._used.clear()
        memory = cupy.get_default_memory_pool()
        if everything or memory.total_bytes() > self._kept:
            memory.free_all_blocks()

    def start_tile(self, job: TileJob) -> list[Any]:
        """See the base class."""
        if sum(image.nbytes for image in self._images.values()) > self._free / 5:
            self._images.clear()
        self._job = job
        self._used = []  # arrays that the structures point to
        self._labels = self._upload(job.labels) if job.mode == BlendMode.SEAMS else None
        half = HalfKernel.of(job.sigma)
        self._taps = self._upload(half.taps)
        rays = [self._place(entry) for entry in job.rays]
        images = []
        for k, image in enumerate(job.images):
            key = image.pixels.ctypes.data
            if key not in self._images:
                self._images[key] = cupy.asarray(image.pixels)
            entry = np.zeros((), self.IMAGE)
            for name, value in rays[0 if len(rays) == 1 else k].items():
                entry[name] = value
            entry["pixels"] = self._images[key].data.ptr
            if image.block_gains.size > 0:
                entry["block_gains"] = self._upload(image.block_gains).data.ptr
                entry["block_size"] = image.block_gains.shape
            entry["block_step"] = job.block_step
            entry["m"] = image.frame.m
            entry["frame_size"] = image.frame.height, image.frame.width
            entry["gains"] = image.gains
            entry["weighs_angle"] = image.frame.weighs_angle
            entry["feathers"] = image.frame.feathers
            entry["size"] = image.pixels.shape[:2]
            entry["canvas"] = job.top, job.left
            images.append((entry[()], (image.top, image.left, image.height, image.width)))
        return images

    def zeros(self, shape: tuple[int, ...], kind: type) -> Any:
        """See the base class."""
        return cupy.zeros(shape, kind)

    def to_host(self, values: Any) -> np.ndarray:
        """See the base class."""
        result: np.ndarray = cupy.asnumpy(values)
        return result

    def add_weight(self, image: Any, total: Any) -> None:
        """See the base class."""
        entry, area = image
        self._run("add_weight", area[2:], entry, *area, total, self._pitch(total))

    def choose_label(self, image: Any, number: int, label: int, best: Any, labels: Any) -> None:
        """See the base class."""
        entry, area = image
        step = map(np.float32, self._job.label_step)
        wanted = self._labels
        assert wanted is not None
        self._run(
            "choose_label", area[2:], entry, *area, wanted, *wanted.shape, *step, number, label,
            best, labels, self._pitch(best),
        )  # fmt: skip

    def mark_labels(self, labels: Any, count: int) -> tuple[Any, Any]:
        """See the base class."""
        rows, columns = (cupy.zeros((count, side), cupy.uint8) for side in labels.shape)
        self._run("mark_labels", labels.shape, labels, *labels.shape, rows, columns)
        return rows, columns

    def warp(self, image: Any, box: Box, labels: Any, label: int, total: Any) -> Any:
        """See the base class."""
        target = cupy.empty((box.height, box.width, 4), cupy.float32)
        self._run(
            "warp", target.shape, image[0], box.top, box.left, *target.shape[:2], labels, label,
            total, self._pitch(total), target,
        )  # fmt: skip
        return target

    def warp_weight(self, image: Any, box: Box) -> Any:
        """See the base class."""
        target = cupy.empty((box.height, box.width, 4), cupy.float32)
        area = box.top, box.left, *target.shape[:2]
        self._run("warp_weight", target.shape, image[0], *area, target)
        return target

    def overlay(self, image: Any, mode: BlendMode, target: Any) -> None:
        """See the base class."""
        entry, area = image
        self._run(
            "overlay", area[2:], entry, *area, int(mode == BlendMode.LINEAR),
            int(mode == BlendMode.HEAVIEST), target, self._pitch(target),
        )  # fmt: skip

    def halve(self, image: Any, kernel: HalfKernel) -> Any:
        """See the base class."""
        height, width = image.shape[:2]
        options = self._taps, len(kernel.taps), kernel.first, int(kernel.extends_weight)
        between = cupy.empty((height // 2, width, 4), cupy.float32)
        self._run("halve_rows", between.shape, image, height, width, *options, between)
        result = cupy.empty((height // 2, width // 2, 4), cupy.float32)
        self._run("halve_columns", result.shape, between, height // 2, width, *options, result)
        return result

    def add_band(
        self, image: Any, smaller: Any, base: Any, kernel: DoubleKernel, target: Any
    ) -> None:
        """See the base class."""
        size = image.shape[:2]
        doubler = self._doubler(smaller, kernel)
        self._run("add_band", size, image, *size, doubler, base, target, self._pitch(target))

    def collapse(self, band: Any, smaller: Any, kernel: DoubleKernel, divides: bool) -> None:
        """See the base class."""
        size = band.shape[:2]
        self._run("collapse", size, band, *size, self._doubler(smaller, kernel), int(divides))

    def finish_tile(
        self, image: Any, total: Any, divides: bool, background: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """See the base class."""
        height, width = image.shape[:2]
        pixels = cupy.empty((height, width, 3), cupy.uint8)
        rows, columns = cupy.zeros(height, cupy.uint8), cupy.zeros(width, cupy.uint8)
        self._run(
            "finish", (height, width), image, total, self._pitch(image), height, width,
            int(divides), background, pixels, rows, columns,
        )  # fmt: skip
        return cupy.asnumpy(pixels), cupy.asnumpy(rows), cupy.asnumpy(columns)

    def _run(self, name: str, size: tuple[int, ...], *values: Any) -> None:
        """Run a kernel with one thread per pixel of an area.

        Args:
            name: Name of the kernel in blending.cu.
            size: Number of rows and columns; further entries are ignored.
            *values: Arguments of the kernel; None becomes a null pointer.
        """
        if size[0] <= 0 or size[1] <= 0:
            return
        across, down = self.BLOCK
        grid = -(-size[1] // across), -(-size[0] // down)
        # A null pointer needs 64 bits, the other whole numbers have 32
        passed = [
            np.uint64(0) if v is None else np.int32(v) if type(v) is int else v for v in values
        ]
        self._program.run(name, grid, self.BLOCK, *passed)

    @staticmethod
    def _pitch(values: Any) -> np.int64:
        """Compute the pixels from one row to the next, also for a part of an array.

        Args:
            values: Array with at least two axes.

        Returns:
            Number of pixels.
        """
        return np.int64(values.strides[0] // values.strides[1])

    def _upload(self, values: np.ndarray) -> Any:
        """Copy an array to the GPU and keep it as long as the tile needs it.

        Args:
            values: Array of NumPy.

        Returns:
            Array on the GPU.
        """
        result = cupy.asarray(values)
        self._used.append(result)
        return result

    def _place(self, rays: Rays) -> dict[str, Any]:
        """Copy the rays of a tile to the GPU.

        Args:
            rays: Rays of the tile.

        Returns:
            Values for the fields of the structure `IMAGE`.
        """
        entry: dict[str, Any] = {
            name: self._upload(getattr(rays, name)).data.ptr
            for name in ("sx", "cx", "cy", "sy", "cz", "depth", "visible")
            if getattr(rays, name).size > 0
        }
        entry["ray_width"] = max(rays.depth.shape[1], rays.visible.shape[1])
        entry["is_transposed"] = rays.is_transposed
        return entry

    def _doubler(self, image: Any, kernel: DoubleKernel) -> Any:
        """Fill the structure for an image that is enlarged.

        Args:
            image: Image on the GPU, or None.
            kernel: Kernel that enlarges it.

        Returns:
            Structure `DOUBLER`.
        """
        entry = np.zeros((), self.DOUBLER)
        if image is not None:
            entry["source"] = image.data.ptr
            entry["size"] = image.shape[:2]
        entry["even"], entry["odd"] = kernel
        return entry[()]
