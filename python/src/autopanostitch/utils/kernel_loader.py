"""Loading of the compiled functions in the background."""

from __future__ import annotations

import contextlib
import importlib
import pickle
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any, ClassVar

from numba.core.dispatcher import Dispatcher

from .kernels import Kernels, Runtime


class KernelLoader:
    """Loads the compiled functions from the cache before they are needed.

    Numba loads a function when it is called for the first time, and the threads that want to
    call it wait. Together this takes about a second. Reading and matching the images leave
    processors idle, so a thread can do it during that time.
    """

    _thread: ClassVar[threading.Thread | None] = None

    @classmethod
    def start(cls) -> None:
        """Load the functions that `save` has listed; this happens once per process."""
        if cls._thread is None and cls._file().is_file():
            cls._thread = threading.Thread(target=cls._load, name="kernels", daemon=True)
            cls._thread.start()

    @classmethod
    def save(cls) -> None:
        """List all functions of this process, together with those that are listed already."""
        found = cls._read()
        is_new = False
        for name, function in cls._functions():
            known = found.setdefault(name, [])
            added = [types for types in function.overloads if types not in known]
            known.extend(added)
            is_new = is_new or bool(added)
        if not is_new:
            return
        file = cls._file()
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(pickle.dumps(found))

    @staticmethod
    def _file() -> Path:
        """Locate the list of the functions.

        Returns:
            Path of the file, which may not exist.
        """
        return Runtime.cache_folder() / "functions.pickle"

    @classmethod
    def _read(cls) -> dict[str, list[Any]]:
        """Read the list of the functions.

        Returns:
            Types of the arguments for each function; empty if the file is missing or damaged.
        """
        try:
            found: dict[str, list[Any]] = pickle.loads(cls._file().read_bytes())
        except Exception:  # missing or damaged: Numba loads the functions when they are called
            return {}
        return found

    @staticmethod
    def _functions() -> Iterator[tuple[str, Dispatcher]]:
        """Find the compiled functions of all classes derived from `Kernels`.

        Yields:
            Full name of a function, and the function.
        """
        classes = Kernels.__subclasses__()
        for group in classes:
            classes.extend(group.__subclasses__())
            for name, member in vars(group).items():
                if isinstance(member, staticmethod) and isinstance(member.__func__, Dispatcher):
                    yield f"{group.__module__}.{group.__name__}.{name}", member.__func__

    @classmethod
    def _load(cls) -> None:
        """Load SciPy and all listed functions; this runs in the background."""
        listed = cls._read()
        # The seams need this library, which takes a third of a second as well
        importlib.import_module("scipy.sparse.linalg")
        for name, function in cls._functions():
            for types in listed.get(name, []):
                # An error comes again, and with its message, when the function is called
                with contextlib.suppress(Exception):
                    function.compile(types)
