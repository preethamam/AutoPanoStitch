"""End of the program."""

from __future__ import annotations

import contextlib
import ctypes
import os
import sys
from typing import NoReturn


class ProcessExit:
    """Ends a process that used the GPUs.

    On Windows a library of the NVIDIA driver sometimes never returns when a process ends in
    the normal way. Ending the process directly does not call this library.
    """

    @staticmethod
    def leave(code: int = 0) -> NoReturn:
        """End this process at once; all files must be closed.

        Args:
            code: Exit code of the process.
        """
        for stream in (sys.stdout, sys.stderr):
            with contextlib.suppress(OSError, ValueError, AttributeError):
                stream.flush()
        if sys.platform == "win32":
            kernel = ctypes.WinDLL("kernel32")
            kernel.GetCurrentProcess.restype = ctypes.c_void_p
            kernel.TerminateProcess.argtypes = ctypes.c_void_p, ctypes.c_uint
            kernel.TerminateProcess(kernel.GetCurrentProcess(), code)
        os._exit(code)
