"""Reduction of 16-bit images to 8 bits."""

from __future__ import annotations

from typing import Self

import numpy as np

from autopanostitch.utils.kernels import Runtime

from .image_file import BitDepth
from .image_source import ImageSource


class ToneRange:
    """The brightness range of all 16-bit images of a set, which becomes 0 to 255.

    Scientific cameras often use a small part of the 65536 values. Dividing by 256 would leave a
    few gray levels. One range for the whole set keeps the images equally bright.
    """

    def __init__(self, low: int = 0, high: int = 65535) -> None:
        """Initialize the range.

        Args:
            low: Value that becomes 0, like all smaller ones.
            high: Value that becomes 255, like all larger ones; larger than `low`.
        """
        self.low, self.high = low, high
        span = high - low
        above = np.clip(np.arange(65536, dtype=np.int64) - low, 0, span)
        # Rounded with whole numbers, so that all versions of the program give the same
        self._table = ((510 * above + span) // (2 * span)).astype(np.uint8)

    @classmethod
    def of_counts(cls, counts: np.ndarray) -> Self:
        """Find the range that leaves out the darkest and the brightest 0.1 % of the pixels.

        Args:
            counts: How often each of the 65536 values occurs.

        Returns:
            Range.
        """
        below = np.cumsum(counts, dtype=np.int64)
        low = int(np.argmax(1000 * below > below[-1]))
        high = int(np.argmax(1000 * below >= 999 * below[-1]))
        if high <= low:  # a single value
            low = min(low, 65534)
            high = low + 1
        return cls(low, high)

    @classmethod
    def of(cls, source: ImageSource) -> Self | None:
        """Find the range of an image set.

        Args:
            source: Images of the set.

        Returns:
            Range of all 16-bit images together; None if there are none.
        """

        def counts(index: int) -> np.ndarray | None:
            head = source.image(index, BitDepth.HEAD).data or b""
            if not BitDepth.is_tiff(head) and BitDepth.of(head) != 16:
                return None
            return source.image(index).tone_counts()

        total = np.zeros(65536, np.int64)
        found = False
        # In parts, because a table per image of a large set would fill the memory
        step = 4 * Runtime.threads()
        for start in range(0, len(source), step):
            for part in Runtime.map(counts, range(start, min(start + step, len(source)))):
                if part is not None:
                    total += part
                    found = True
        return cls.of_counts(total) if found else None

    def reduce(self, image: np.ndarray) -> np.ndarray:
        """Reduce an image to 8 bits.

        Args:
            image: Image of the type uint16.

        Returns:
            Image of the type uint8.
        """
        reduced: np.ndarray = self._table[image]
        return reduced
