"""Reading of image files."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Literal, NoReturn

import cv2
import numpy as np

if TYPE_CHECKING:
    from .tone_range import ToneRange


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


class BitDepth:
    """Finds the bits per channel of an image file without decoding it."""

    #: So many bytes from the start are enough, except for TIFF files.
    HEAD = 26

    @staticmethod
    def is_tiff(data: bytes) -> bool:
        """Check whether a file begins like a TIFF file.

        Args:
            data: Content of the file, or its first bytes.

        Returns:
            True for TIFF files.
        """
        return data[:4] in (b"II*\0", b"MM\0*", b"II+\0", b"MM\0+")

    @classmethod
    def of(cls, data: bytes) -> int:
        """Find the bits per channel.

        Args:
            data: Content of the file; for PNG files, the first `HEAD` bytes are enough.

        Returns:
            Bits per channel; 8 for JPEG files and if the number cannot be found.
        """
        if data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) >= cls.HEAD:
            return data[24]
        return cls._of_tiff(data) if cls.is_tiff(data) else 8

    @staticmethod
    def _of_tiff(data: bytes) -> int:
        """Find the bits per channel of the first image in a TIFF file.

        Args:
            data: Content of the file.

        Returns:
            Bits of the first channel; 8 if the file does not tell them.
        """
        order: Literal["little", "big"] = "little" if data[:2] == b"II" else "big"

        def number(at: int, size: int) -> int:
            return int.from_bytes(data[at : at + size], order)

        # Files of more than 4 GB (BigTIFF) have longer numbers
        is_big = number(2, 2) == 43
        size, count_size, entry_size = (8, 8, 20) if is_big else (4, 2, 12)
        directory = number(size, size)
        first = directory + count_size
        for entry in range(first, first + entry_size * number(directory, count_size), entry_size):
            if entry + entry_size > len(data):
                break
            if number(entry, 2) == 0x0102:
                value = entry + 4 + size
                fits = 2 * number(entry + 4, size) <= size
                return number(value if fits else number(value, size), 2)
        return 8


class ImageFile:
    """A JPEG, PNG or TIFF file."""

    EXTENSIONS: ClassVar[set[str]] = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}

    def __init__(self, path: Path, data: bytes | None = None) -> None:
        """Initialize the file without opening it.

        Args:
            path: Path of the file; for an image in a container, only a name for the messages.
            data: Content of the file; None: `read` reads it from the disk.
        """
        self.path = path
        self.data = data

    @classmethod
    def content(cls, path: Path, most: int | None = None) -> bytes:
        """Read a file without decoding it.

        Args:
            path: Path of the file.
            most: Read only so many bytes from the start; None: the whole file.

        Returns:
            Content of the file.

        Raises:
            ImageFileError: The file cannot be opened.
        """
        try:
            with path.open("rb") as file:
                return file.read() if most is None else file.read(most)
        except OSError:
            cls(path)._fail("the file cannot be opened")

    @classmethod
    def is_supported(cls, path: Path) -> bool:
        """Check whether the extension is that of a supported format.

        Args:
            path: Path of the file.

        Returns:
            True for JPEG, PNG and TIFF files.
        """
        return path.suffix.lower() in cls.EXTENSIONS

    def read(self, auto_orientation: bool = True, tones: ToneRange | None = None) -> np.ndarray:
        """Read the image.

        Args:
            auto_orientation: Whether to turn the image upright with its EXIF data.
            tones: Brightness range that 16-bit images are reduced to; None: all 65536 values.
                Images with 8 bits never change.

        Returns:
            RGB image (height x width x 3, uint8).

        Raises:
            ImageFileError: The file is missing, damaged or has another format.
        """
        data = self.content(self.path) if self.data is None else self.data
        if len(data) < 8:
            self._fail("the file is damaged")
        is_tiff = data[:2] in (b"II", b"MM")
        if not (is_tiff or data[:2] == b"\xff\xd8" or data[:8] == b"\x89PNG\r\n\x1a\n"):
            self._fail("it is not a JPEG, PNG or TIFF file")
        # OpenCV applies the orientation of TIFF files itself
        flags = cv2.IMREAD_COLOR if is_tiff and auto_orientation else self._flags()
        is_deep = tones is not None and BitDepth.of(data) == 16
        image = self._decode(data, flags | cv2.IMREAD_ANYDEPTH if is_deep else flags)
        if tones is not None and image.dtype == np.uint16:
            image = tones.reduce(image)
        elif image.dtype != np.uint8:  # numbers with a sign
            image = self._decode(data, flags)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB, dst=image)
        if auto_orientation and not is_tiff:
            image = self.upright(image, ExifReader.jpeg_orientation(data))
        return image

    def tone_counts(self) -> np.ndarray | None:
        """Count how often every brightness occurs in a 16-bit image.

        Returns:
            65536 numbers for all color channels together; None if the image has other values.

        Raises:
            ImageFileError: The file is missing or damaged.
        """
        data = self.content(self.path) if self.data is None else self.data
        if BitDepth.of(data) != 16:
            return None
        image = self._decode(data, cv2.IMREAD_UNCHANGED)
        if image.dtype != np.uint16:
            return None
        if image.ndim == 3:
            image = image[..., :3]  # without the transparency
        return np.bincount(image.ravel(), minlength=65536)

    def _decode(self, data: bytes, flags: int) -> np.ndarray:
        """Decode the content of a file with OpenCV.

        Args:
            data: Content of the file.
            flags: Flags of `cv2.imdecode`.

        Returns:
            Image with the channels in the order of OpenCV.

        Raises:
            ImageFileError: The image data are damaged.
        """
        try:
            image = cv2.imdecode(np.frombuffer(data, np.uint8), flags)
        except cv2.error:
            image = None
        if image is None:
            self._fail("the image data are damaged")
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
