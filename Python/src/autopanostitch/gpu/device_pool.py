"""The GPUs of this computer."""

from __future__ import annotations

import importlib.util
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np


@dataclass(frozen=True)
class Device:
    """A GPU."""

    #: Number of the GPU for CUDA.
    index: int
    name: str
    #: Bytes.
    total_memory: int


class DevicePool:
    """Finds the GPUs when the program runs.

    Without CuPy, a driver or a GPU that works the pool is empty, and the CPU does all the
    work. Several processes can use the same GPUs; `first` is the GPU that this process
    prefers, and `users` the number of processes that share each one.

    Starting the GPUs takes about a second. `start` does this in the background, and `devices`
    waits for the end.
    """

    def __init__(self, max_devices: int, first: int = 0, users: int = 1) -> None:
        """Initialize the pool without starting the GPUs.

        Args:
            max_devices: Largest number of GPUs, 0 to use none.
            first: Number of the GPU that this process prefers.
            users: Number of processes that share each GPU.
        """
        self.users = max(users, 1)
        #: Called once with the pool when the GPUs are found.
        self.when_found: Callable[[DevicePool], None] | None = None
        self._most = max_devices
        self._first = first
        self._devices: list[Device] = []
        self._lock = threading.Lock()
        self._search: threading.Thread | None = None

    def start(self) -> None:
        """Start the GPUs in the background if this has not happened yet."""
        with self._lock:
            if self._search is None:
                self._search = threading.Thread(target=self._start)
                self._search.start()

    @property
    def devices(self) -> list[Device]:
        """The GPUs that work, the preferred one first."""
        self.start()
        if self._search is not None and self._search is not threading.current_thread():
            self._search.join()
        return self._devices

    def _start(self) -> None:
        """Find the GPUs and report them; this runs in the background."""
        if self._most > 0 and self.is_available():
            found = self._find(self._most)
            first = self._first % max(len(found), 1)
            self._devices = found[first:] + found[:first]
        if self.when_found is not None:
            self.when_found(self)

    def __len__(self) -> int:
        """Return the number of GPUs that work."""
        return len(self.devices)

    @staticmethod
    def is_available() -> bool:
        """Check whether CuPy is installed.

        Returns:
            True if it can be imported.
        """
        return importlib.util.find_spec("cupy") is not None

    def free_memory(self, device: Device) -> int:
        """Measure the memory that this process can use on a GPU.

        Args:
            device: GPU.

        Returns:
            Bytes, including those that CuPy keeps for later.
        """
        import cupy

        with cupy.cuda.Device(device.index) as gpu:
            free = gpu.mem_info[0]
            kept = cupy.get_default_memory_pool().free_bytes()
        return int((free + kept) // self.users)

    @classmethod
    def _find(cls, most: int) -> list[Device]:
        """Find the GPUs that work and warn about the others.

        Args:
            most: Largest number of GPUs.

        Returns:
            GPUs in the order of CUDA.
        """
        try:
            import cupy

            count = cupy.cuda.runtime.getDeviceCount()
        except Exception:  # no driver, no GPU or a damaged installation: use the CPU
            return []
        found: list[Device] = []
        for index in range(count):
            if len(found) == most:
                break
            try:
                with cupy.cuda.Device(index) as gpu:
                    if not GpuProgram.is_working(index):
                        continue
                    name = cupy.cuda.runtime.getDeviceProperties(index)["name"].decode()
                    found.append(Device(index, name, int(gpu.mem_info[1])))
            except Exception as error:  # this GPU does not work: leave it out
                print(f"Warning: GPU {index} cannot be used ({error}).", file=sys.stderr)
        return found


class GpuProgram:
    """The compiled GPU kernels of one ``.cu`` file for one device."""

    _programs: ClassVar[dict[tuple[int, str], GpuProgram]] = {}
    _lock: ClassVar[threading.Lock] = threading.Lock()

    def __init__(self, name: str) -> None:
        """Compile a program for the current GPU.

        Args:
            name: Name of the ``.cu`` file without its extension.
        """
        import cupy

        source = (Path(__file__).parent / f"{name}.cu").read_text(encoding="utf-8")
        # Without contraction the CPU and the GPU round in the same way
        self._module = cupy.RawModule(code=source, options=("-std=c++17", "-fmad=false"))
        self._functions: dict[str, Any] = {}

    @classmethod
    def on(cls, index: int, name: str) -> GpuProgram:
        """Get a program for a GPU. It is compiled once.

        Args:
            index: Number of the GPU, which must be the current one.
            name: Name of the ``.cu`` file without its extension.

        Returns:
            Program.
        """
        with cls._lock:
            if (index, name) not in cls._programs:
                cls._programs[index, name] = cls(name)
            return cls._programs[index, name]

    def run(self, name: str, grid: tuple[int, ...], block: tuple[int, ...], *values: Any) -> None:
        """Start a kernel.

        Args:
            name: Name of the kernel.
            grid: Number of blocks along each axis.
            block: Number of threads of a block along each axis.
            *values: Arguments of the kernel.
        """
        function = self._functions.get(name)
        if function is None:
            function = self._functions[name] = self._module.get_function(name)
        function(grid, block, values)

    @classmethod
    def is_working(cls, index: int) -> bool:
        """Run a small kernel on the current GPU and check its result.

        Args:
            index: Number of the current GPU.

        Returns:
            True if the result is correct.
        """
        import cupy

        values = cupy.zeros(1000, cupy.int32)
        cls.on(index, "check").run("write_squares", (4,), (256,), values, np.int32(1000))
        return bool((cupy.asnumpy(values) == np.arange(1000) ** 2).all())
