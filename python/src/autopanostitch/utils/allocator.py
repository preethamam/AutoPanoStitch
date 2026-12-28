"""Fast memory for OpenCV on Windows."""

from __future__ import annotations

import ctypes
import os
import struct
import sys
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any, ClassVar

import cv2
import llvmlite.binding as llvm
import numba
from numba.core import types


class OpenCvAllocator:
    """Lets OpenCV take its memory from oneTBB instead of the heap of Windows.

    All threads share the lock of that heap for large blocks, so they wait for each other: SIFT
    on 32 threads takes three times as long, and FLANN requests such a block for every feature.
    The Python module of OpenCV finds the functions of the heap in a table (the import table),
    and this class changes the four entries. Other libraries keep the heap.

    Set the environment variable AUTOPANOSTITCH_SYSTEM_ALLOCATOR=1 to leave everything as it is.
    """

    NAMES = "HeapSize", "HeapReAlloc", "HeapFree", "HeapAlloc"  # new blocks last
    _lock = threading.Lock()
    _is_done: ClassVar[bool] = False
    #: The compiled functions must exist as long as OpenCV does.
    _functions: ClassVar[dict[str, Any]] = {}

    @classmethod
    def install(cls) -> bool:
        """Change the allocator; only the first call does anything.

        Returns:
            Whether OpenCV uses the allocator of oneTBB.
        """
        with cls._lock:
            if not cls._is_done:
                cls._is_done = True
                switched_off = os.environ.get("AUTOPANOSTITCH_SYSTEM_ALLOCATOR", "0") != "0"
                if sys.platform == "win32" and struct.calcsize("P") == 8 and not switched_off:
                    cls._replace()
        return bool(cls._functions)

    @classmethod
    def _replace(cls) -> None:
        """Point the import table of OpenCV to the functions of `_compile`.

        Nothing changes if the library of oneTBB is missing or OpenCV was built differently.
        """
        library = Path(sys.prefix) / "Library" / "bin" / "tbbmalloc.dll"
        module = next(Path(cv2.__file__).parent.glob("cv2*.pyd"), None)
        if module is None or not library.is_file():
            return
        kernel = ctypes.WinDLL("kernel32")
        kernel.GetModuleHandleW.restype = ctypes.c_void_p
        kernel.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
        base = kernel.GetModuleHandleW(str(module))
        if not base:
            return
        entries = {name: at for name, at in cls._imports(base) if name in cls.NAMES}
        if len(entries) != len(cls.NAMES):
            return  # another build of OpenCV, which does not use the heap directly
        try:
            memory = ctypes.CDLL(str(library))
            for name in ("malloc", "calloc", "realloc", "free"):
                cls._add_symbol(f"autopanostitch_{name}", getattr(memory, f"scalable_{name}"))
            cls._add_symbol("autopanostitch_msize", memory.__getattr__("__TBB_malloc_safer_msize"))
        except (OSError, AttributeError):
            return
        for name in cls.NAMES:
            llvm.add_symbol(f"autopanostitch_{name}", cls._pointer_at(entries[name]).value or 0)
        functions = cls._compile()
        for name in cls.NAMES:
            if not cls._write(kernel, entries[name], functions[name].address):
                return
            cls._functions[name] = functions[name]

    @staticmethod
    def _add_symbol(name: str, function: Any) -> None:
        """Make a function available to compiled code.

        Args:
            name: Name for the compiled code.
            function: Function of a library loaded with ctypes.
        """
        llvm.add_symbol(name, ctypes.cast(function, ctypes.c_void_p).value or 0)

    @staticmethod
    def _pointer_at(address: int) -> ctypes.c_void_p:
        """Access a pointer in memory.

        Args:
            address: Address where the pointer is stored.

        Returns:
            Pointer; changing its value changes the memory.
        """
        return ctypes.c_void_p.from_address(address)

    @classmethod
    def _write(cls, kernel: Any, address: int, value: int) -> bool:
        """Change an entry of the import table, which is read-only.

        Args:
            kernel: Library kernel32 of Windows.
            address: Address of the entry.
            value: New value of the entry.

        Returns:
            False if Windows does not allow the change.
        """
        read_write, before = 4, ctypes.c_uint32()
        place, size = ctypes.c_void_p(address), ctypes.c_size_t(8)
        if not kernel.VirtualProtect(place, size, read_write, ctypes.byref(before)):
            return False
        cls._pointer_at(address).value = value
        kernel.VirtualProtect(place, size, before, ctypes.byref(before))
        return True

    @staticmethod
    def _imports(base: int) -> Iterator[tuple[str, int]]:
        """Find the functions that a loaded library imports.

        Args:
            base: Address of the library.

        Yields:
            Name of a function, and the address of its entry in the import table.
        """

        def read(address: int, form: str) -> tuple[int, ...]:
            return struct.unpack(form, ctypes.string_at(address, struct.calcsize(form)))

        header = base + read(base + 0x3C, "<I")[0]
        library = base + read(header + 24 + 120, "<I")[0]
        while True:
            names, _, _, title, addresses = read(library, "<5I")
            if title == 0:
                return
            number = 0
            while entry := read(base + (names or addresses) + 8 * number, "<Q")[0]:
                if not entry >> 63:  # otherwise it has a number instead of a name
                    name = ctypes.string_at(base + entry + 2).decode("ascii", "replace")
                    yield name, base + addresses + 8 * number
                number += 1
            library += 20

    @staticmethod
    def _compile() -> dict[str, Any]:
        """Compile functions with the parameters of the heap functions of Windows.

        OpenCV can still return blocks of the heap that it took before; oneTBB does not know their
        size and answers 0.

        Returns:
            Compiled function for each of `NAMES`.
        """
        pointer, size, flags = types.voidptr, types.uintp, types.uint32

        def external(name: str, result: Any, *parameters: Any) -> Any:
            return types.ExternalFunction(f"autopanostitch_{name}", result(*parameters))

        allocate = external("malloc", pointer, size)
        allocate_zeros = external("calloc", pointer, size, size)
        change = external("realloc", pointer, pointer, size)
        release = external("free", types.void, pointer)
        size_of = external("msize", size, pointer, size)
        heap_size = external("HeapSize", size, pointer, flags, pointer)
        heap_change = external("HeapReAlloc", pointer, pointer, flags, pointer, size)
        heap_free = external("HeapFree", types.int32, pointer, flags, pointer)
        zeros = 8  # HEAP_ZERO_MEMORY

        @numba.cfunc(size(pointer, flags, pointer), cache=True)
        def new_size(heap, options, block):
            known = size_of(block, 0)
            return known if known else heap_size(heap, options, block)

        @numba.cfunc(pointer(pointer, flags, pointer, size), cache=True)
        def new_change(heap, options, block, count):
            if size_of(block, 0) == 0:
                return heap_change(heap, options, block, count)
            return change(block, max(count, 1))

        @numba.cfunc(types.int32(pointer, flags, pointer), cache=True)
        def new_free(heap, options, block):
            if size_of(block, 0) == 0:
                return heap_free(heap, options, block)
            release(block)
            return 1

        @numba.cfunc(pointer(pointer, flags, size), cache=True)
        def new_allocate(_heap, options, count):
            if options & zeros:
                return allocate_zeros(1, max(count, 1))
            return allocate(max(count, 1))

        return dict(
            zip(
                OpenCvAllocator.NAMES,
                (new_size, new_change, new_free, new_allocate),
                strict=True,
            )
        )
