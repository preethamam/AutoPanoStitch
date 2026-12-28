"""Compilation of the inner loops with Numba, and the threads that run them."""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import os
import platform
import sys
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, ClassVar, TypeVar

import cv2
import numba
from numba.core import types
from numba.extending import typeof_impl
from threadpoolctl import threadpool_limits

Item = TypeVar("Item")
Result = TypeVar("Result")


class KernelMeta(type):
    """Type of the classes whose static methods are compiled."""


class Kernels(metaclass=KernelMeta):
    """Base class of a group of compiled functions.

    A compiled static method can call the static methods of any class derived from this one
    by ``ClassName.method`` and read its constants.
    """


@typeof_impl.register(KernelMeta)  # type: ignore[untyped-decorator]
def _type_of_kernels(cls: KernelMeta, _context: Any) -> Any:
    """Tell Numba how to treat a class derived from `Kernels`.

    Args:
        cls: The class.
        _context: Not used.

    Returns:
        Type of a module.
    """
    # Numba looks names up in a module; a class of static methods works in the same way
    return types.Module(cls)  # type: ignore[attr-defined]


class Jit:
    """Decorators for the static methods of a class derived from `Kernels`.

    Dividing by zero gives an infinite number, as in NumPy, and not an exception.
    """

    #: Reordering of sums, which lets the compiler use vector instructions. NaN stays NaN.
    REORDER: ClassVar[set[str]] = {"reassoc", "nsz", "contract", "arcp"}

    @staticmethod
    def serial(function: Callable[..., Any]) -> Any:
        """Compile a function that runs in the thread of the caller.

        Args:
            function: Function without `self`.

        Returns:
            Compiled static method.
        """
        return Jit._compile(function)

    @staticmethod
    def inlined(function: Callable[..., Any]) -> Any:
        """Compile a small function that becomes a part of its callers.

        Args:
            function: Function without `self`.

        Returns:
            Compiled static method.
        """
        return Jit._compile(function, forceinline=True)

    @staticmethod
    def vectorized(function: Callable[..., Any]) -> Any:
        """Compile a function whose sums may be reordered.

        Args:
            function: Function without `self`.

        Returns:
            Compiled static method.
        """
        return Jit._compile(function, fastmath=Jit.REORDER)

    @staticmethod
    def parallel(function: Callable[..., Any]) -> Any:
        """Compile a function whose `prange` loops run on all threads.

        Args:
            function: Function without `self`.

        Returns:
            Compiled static method.
        """
        return Jit._compile(function, parallel=True)

    @staticmethod
    def _compile(function: Callable[..., Any], **options: Any) -> Any:
        """Compile a function without the interpreter lock and store it in the cache.

        Args:
            function: Function without `self`.
            **options: More options of `numba.njit`.

        Returns:
            Compiled static method.
        """
        compiled = numba.njit(nogil=True, cache=True, error_model="numpy", **options)(function)
        return staticmethod(compiled)


class Runtime:
    """Settings of the libraries that this process uses.

    `prepare` runs once when the package is imported. `limited` sets the number of threads for
    all libraries together, so that they never compete for the processors.
    """

    _threads: ClassVar[int] = 0
    _cache: ClassVar[Path | None] = None

    @classmethod
    def prepare(cls) -> None:
        """Choose the folder of the compiled functions and the thread-safe layer of Numba."""
        numba.config.CACHE_DIR = str(cls.cache_folder())
        if "NUMBA_THREADING_LAYER" not in os.environ:
            numba.config.THREADING_LAYER = "threadsafe"
        # Unusual tags in TIFF files are no reason for a message
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
        # Python does not search the folder in which pip installs TBB
        if sys.platform == "win32":
            library = Path(sys.prefix) / "Library" / "bin" / "tbb12.dll"
        elif sys.platform == "darwin":
            library = Path(sys.prefix) / "lib" / "libtbb.12.dylib"
        else:
            library = Path(sys.prefix) / "lib" / "libtbb.so.12"
        if library.is_file():
            with contextlib.suppress(OSError):
                ctypes.CDLL(str(library), mode=ctypes.RTLD_GLOBAL)

    @classmethod
    def cache_folder(cls) -> Path:
        """Find the folder for the compiled functions of this version of the program.

        Numba compiles a function again only if its own file changes, but not if the file of a
        function that it calls does. So every version of the source files gets its own folder.

        Returns:
            Path of the folder, which may not exist.
        """
        if cls._cache is None:
            key = hashlib.sha256(f"{platform.python_version()} {numba.__version__}".encode())
            for source in sorted(Path(__file__).parents[1].rglob("*.py")):
                text = source.read_bytes()
                if b"@Jit." in text:
                    key.update(text)
            cls._cache = cls._cache_base() / f"{cls.cache_prefix()}{key.hexdigest()[:12]}"
        return cls._cache

    @staticmethod
    def cache_prefix() -> str:
        """Build the start of the folder names for this version of Python.

        It is short because paths on Windows are limited to 260 characters.

        Returns:
            Prefix such as ``py313-``.
        """
        return f"py{sys.version_info.major}{sys.version_info.minor}-"

    @staticmethod
    def _cache_base() -> Path:
        """Find the folder that holds the caches of all versions of the program.

        The environment variable NUMBA_CACHE_DIR replaces the usual place of the system.

        Returns:
            Path of the folder, which may not exist.
        """
        if folder := os.environ.get("NUMBA_CACHE_DIR"):
            return Path(folder)
        if sys.platform == "win32":
            base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        elif sys.platform == "darwin":
            base = Path.home() / "Library" / "Caches"
        else:
            base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        return base / "autopanostitch" / "numba"

    @classmethod
    def threads(cls) -> int:
        """Return the number of threads for one parallel step."""
        return cls._threads or cls.processors()

    @staticmethod
    def processors() -> int:
        """Return the largest number of threads that Numba can use."""
        return int(numba.config.NUMBA_NUM_THREADS)

    @classmethod
    @contextlib.contextmanager
    def limited(cls, threads: int = 0) -> Iterator[None]:
        """Limit the number of threads inside of the ``with`` block.

        Args:
            threads: Largest number of threads, 0 for all processors.

        Yields:
            Nothing.
        """
        before = cls._threads
        count = min(threads, cls.processors()) if threads > 0 else cls.processors()
        opencv = cv2.getNumThreads()
        numba_threads = numba.get_num_threads()
        cls._threads = count
        numba.set_num_threads(count)
        cv2.setNumThreads(count)
        try:
            # The small systems of this program gain nothing from threads in the linear algebra,
            # and the last digits of the results would depend on their number
            with threadpool_limits(1, user_api="blas"):
                yield
        finally:
            cls._threads = before
            numba.set_num_threads(numba_threads)
            cv2.setNumThreads(opencv)

    @classmethod
    def map(cls, function: Callable[[Item], Result], items: Iterable[Item]) -> list[Result]:
        """Apply a function that releases the interpreter lock to all items, in threads.

        Args:
            function: Function of one item.
            items: Items to work on.

        Returns:
            Results in the order of the items.
        """
        work = list(items)
        count = min(cls.threads(), len(work))
        if count <= 1:
            return [function(item) for item in work]
        opencv = cv2.getNumThreads()
        cv2.setNumThreads(1)  # only one level runs in parallel
        try:
            with ThreadPoolExecutor(
                count, initializer=numba.set_num_threads, initargs=(1,)
            ) as pool:
                return list(pool.map(function, work))
        finally:
            cv2.setNumThreads(opencv)
