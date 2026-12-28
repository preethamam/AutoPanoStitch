"""Memory of the computer."""

from __future__ import annotations

import ctypes
import os
import sys
from typing import ClassVar


class MemoryStatus(ctypes.Structure):
    """The structure MEMORYSTATUSEX of Windows."""

    _fields_: ClassVar = [
        ("length", ctypes.c_uint32),
        ("load", ctypes.c_uint32),
        *((f"value{k}", ctypes.c_uint64) for k in range(7)),
    ]


class SystemMemory:
    """Free memory of the computer."""

    GIGABYTE = 1024**3

    @classmethod
    def free_gigabytes(cls) -> float:
        """Find out how much memory programs can still use.

        Returns:
            Memory in gigabytes, 0 if it is unknown.
        """
        if sys.platform == "win32":
            status = MemoryStatus()
            status.length = ctypes.sizeof(status)
            is_known = ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
            return float(status.value1) / cls.GIGABYTE if is_known else 0.0
        page = os.sysconf("SC_PAGE_SIZE") / cls.GIGABYTE
        if "SC_AVPHYS_PAGES" in os.sysconf_names:
            return os.sysconf("SC_AVPHYS_PAGES") * page
        return os.sysconf("SC_PHYS_PAGES") * page / 2  # macOS: a guess
