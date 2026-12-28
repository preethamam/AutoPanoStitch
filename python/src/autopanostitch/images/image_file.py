"""Reading of image files."""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar, NoReturn

import cv2
import numpy as np


class ImageFileError(RuntimeError):
    """An image file cannot be read."""


class ExifReader:
    """Finds the orientation in the EXIF block of a JPEG file, however damaged it is."""

    @classmethod
    def jpeg_orientation(cls, data: bytes) -> int:
        """Find the orientation of a JPEG file.

        Args:
            data: Content of the file.

        Returns:
            Orientation from 1 to 8, 1 (upright) if the file has none.
        """
        at = 2
        while at + 4 <= len(data) and data[at] == 0xFF:
            marker = data[at + 1]
            if marker == 0xFF:  # fill byte
                at += 1
                continue
            if marker in (0xDA, 0xD9):  # the image data begin
                break
            size = int.from_bytes(data[at + 2 : at + 4], "big")
            if size < 2 or at + 2 + size > len(data):
                break
            content = data[at + 4 : at + 2 + size]
            if marker == 0xE1 and len(content) > 6 and content[:6] == b"Exif\0\0":
                return cls._orientation(content[6:])
            at += 2 + size
        return 1

    @staticmethod
    def _orientation(block: bytes) -> int:
        """Find the orientation in an EXIF block.

        Args:
            block: Block from its byte order on.

        Returns:
            Orientation from 1 to 8, 1 (upright) if the block has none.
        """
        order: str = "little" if block[:2] == b"II" else "big"

        def number(at: int, size: int) -> int:
            part = block[at : at + size]
            if len(part) < size:
                return 0
            return int.from_bytes(part, "little" if order == "little" else "big")

        directory = number(4, 4)
        for entry in range(directory + 2, directory + 2 + 12 * number(directory, 2), 12):
            if entry + 12 > len(block):
                break
            if number(entry, 2) == 0x0112:
                value = number(entry + 8, 2)
                return value if 1 <= value <= 8 else 1
        return 1


class ImageFile:
    """A JPEG, PNG or TIFF file."""

    EXTENSIONS: ClassVar[set[str]] = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}

    def __init__(self, path: Path) -> None:
        """Initialize the file without opening it.

        Args:
            path: Path of the file.
        """
        self.path = path

    @classmethod
    def is_supported(cls, path: Path) -> bool:
        """Check whether the extension is that of a supported format.

        Args:
            path: Path of the file.

        Returns:
            True for JPEG, PNG and TIFF files.
        """
        return path.suffix.lower() in cls.EXTENSIONS

    def read(self, auto_orientation: bool = True) -> np.ndarray:
        """Read the image.

        Args:
            auto_orientation: Whether to turn the image upright with its EXIF data.

        Returns:
            RGB image (height x width x 3, uint8).

        Raises:
            ImageFileError: The file is missing, damaged or has another format.
        """
        try:
            data = self.path.read_bytes()
        except OSError:
            self._fail("the file cannot be opened")
        if len(data) < 8:
            self._fail("the file is damaged")
        is_tiff = data[:2] in (b"II", b"MM")
        if not (is_tiff or data[:2] == b"\xff\xd8" or data[:8] == b"\x89PNG\r\n\x1a\n"):
            self._fail("it is not a JPEG, PNG or TIFF file")
        # OpenCV applies the orientation of TIFF files itself
        flags = cv2.IMREAD_COLOR if is_tiff and auto_orientation else self._flags()
        try:
            image = cv2.imdecode(np.frombuffer(data, np.uint8), flags)
        except cv2.error:
            image = None
        if image is None:
            self._fail("the image data are damaged")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB, dst=image)
        if auto_orientation and not is_tiff:
            image = self.upright(image, ExifReader.jpeg_orientation(data))
        return image

    @staticmethod
    def upright(image: np.ndarray, orientation: int) -> np.ndarray:
        """Undo one of the eight orientations of EXIF.

        Args:
            image: Image as it is stored.
            orientation: Orientation from 1 to 8; other numbers change nothing.

        Returns:
            Upright image.
        """
        if not 2 <= orientation <= 8:
            return image
        if orientation in (2, 3, 7, 8):
            image = image[:, ::-1]
        if orientation in (3, 4, 6, 7):
            image = image[::-1]
        if orientation >= 5:
            image = image.swapaxes(0, 1)
        return np.ascontiguousarray(image)

    @staticmethod
    def _flags() -> int:
        """Return the flags of OpenCV that ignore the orientation."""
        return cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION

    def _fail(self, reason: str) -> NoReturn:
        """Report that the image cannot be read.

        Args:
            reason: End of the message.

        Raises:
            ImageFileError: In any case.
        """
        raise ImageFileError(f"Cannot read the image {self.path}: {reason}")
