"""Messages of the calculations."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable


class MessageLog:
    """Collects messages, or passes them on at once.

    Classes that calculate never print themselves. Several threads can use one object.
    """

    def __init__(self, sink: Callable[[str], None] | None = None) -> None:
        """Keep the messages for `text`, or pass every message to `sink` instead."""
        self._sink = sink
        self._parts: list[str] = []
        self._lock = threading.Lock()

    def add(self, text: str) -> None:
        """Add one line."""
        self.write(text + "\n")

    def warn(self, text: str) -> None:
        """Add a line that starts with "Warning: "."""
        self.write(f"Warning: {text}\n")

    def append(self, other: MessageLog) -> None:
        """Add the messages of another log."""
        self.write(other.text)

    def write(self, text: str) -> None:
        """Add text as it is."""
        with self._lock:
            if self._sink is not None:
                self._sink(text)
            else:
                self._parts.append(text)

    @property
    def text(self) -> str:
        """All messages that were kept."""
        with self._lock:
            return "".join(self._parts)


class Stopwatch:
    """Seconds since it was made."""

    def __init__(self) -> None:
        self._start = time.perf_counter()

    @property
    def seconds(self) -> float:
        """Time in seconds."""
        return time.perf_counter() - self._start
