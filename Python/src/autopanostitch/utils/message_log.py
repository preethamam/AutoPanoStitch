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
        """Initialize an empty log.

        Args:
            sink: Receives every message at once; if None, the messages are kept for `text`.
        """
        self._sink = sink
        self._parts: list[str] = []
        self._lock = threading.Lock()

    def add(self, text: str) -> None:
        """Add one line.

        Args:
            text: Line without the line break.
        """
        self.write(text + "\n")

    def warn(self, text: str) -> None:
        """Add a line that starts with "Warning: ".

        Args:
            text: Line without the line break.
        """
        self.write(f"Warning: {text}\n")

    def append(self, other: MessageLog) -> None:
        """Add the messages of another log.

        Args:
            other: Log that keeps its messages.
        """
        self.write(other.text)

    def write(self, text: str) -> None:
        """Add text as it is.

        Args:
            text: Text with its line breaks.
        """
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
        """Start the watch."""
        self._start = time.perf_counter()

    @property
    def seconds(self) -> float:
        """Time in seconds."""
        return time.perf_counter() - self._start
