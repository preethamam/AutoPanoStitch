"""Reading of images in Arrow files without other libraries."""

from __future__ import annotations

import struct
from itertools import pairwise
from pathlib import Path
from threading import Lock
from typing import ClassVar

import numpy as np

from .image_file import ImageFileError


class FlatTable:
    """A table in the metadata of an Arrow file, which has the format FlatBuffers."""

    def __init__(self, data: bytes, at: int) -> None:
        """Initialize the table.

        Args:
            data: Metadata of a message.
            at: Position of the table.
        """
        self._data = data
        self._at = at
        self._fields = at - self._number("<i", at)

    @classmethod
    def root(cls, data: bytes) -> FlatTable:
        """Return the outermost table.

        Args:
            data: Metadata of a message.

        Returns:
            Table.
        """
        return cls(data, struct.unpack_from("<I", data)[0])

    def _number(self, form: str, at: int) -> int:
        """Read a number.

        Args:
            form: Type of the number for `struct`.
            at: Position.

        Returns:
            The number.

        Raises:
            struct.error: The position is outside of the data.
        """
        if at < 0:
            raise struct.error("negative position")
        value: int = struct.unpack_from(form, self._data, at)[0]
        return value

    def _place(self, field: int) -> int:
        """Find a field.

        Args:
            field: Number of the field in the definition of the table.

        Returns:
            Position of the field, 0 if it has its default value.
        """
        entry = 4 + 2 * field
        if entry >= self._number("<H", self._fields):
            return 0
        offset = self._number("<H", self._fields + entry)
        return self._at + offset if offset else 0

    def number(self, field: int, form: str) -> int:
        """Read a field with a number.

        Args:
            field: Number of the field.
            form: Type of the number for `struct`.

        Returns:
            The number, 0 if it is not stored.
        """
        place = self._place(field)
        return self._number(form, place) if place else 0

    def has(self, field: int) -> bool:
        """Check whether a field is stored.

        Args:
            field: Number of the field.

        Returns:
            True if it is.
        """
        return self._place(field) > 0

    def table(self, field: int) -> FlatTable:
        """Read a field with another table.

        Args:
            field: Number of the field.

        Returns:
            Table.
        """
        place = self._place(field)
        return FlatTable(self._data, place + self._number("<I", place))

    def _vector(self, field: int) -> tuple[int, int]:
        """Find a field with a list.

        Args:
            field: Number of the field.

        Returns:
            Position of the first element, and number of elements.
        """
        place = self._place(field)
        if not place:
            return 0, 0
        start = place + self._number("<I", place)
        return start + 4, self._number("<I", start)

    def text(self, field: int) -> str:
        """Read a field with a text.

        Args:
            field: Number of the field.

        Returns:
            Text, empty if it is not stored.
        """
        start, count = self._vector(field)
        return self._data[start : start + count].decode("utf-8", "replace")

    def tables(self, field: int) -> list[FlatTable]:
        """Read a field with a list of tables.

        Args:
            field: Number of the field.

        Returns:
            Tables.
        """
        start, count = self._vector(field)
        places = range(start, start + 4 * count, 4)
        return [FlatTable(self._data, at + self._number("<I", at)) for at in places]

    def ranges(self, field: int) -> list[tuple[int, int]]:
        """Read a field with a list of parts of the message body.

        Args:
            field: Number of the field.

        Returns:
            Start and size of every part in bytes.
        """
        start, count = self._vector(field)
        places = range(start, start + 16 * count, 16)
        return [(self._number("<q", at), self._number("<q", at + 8)) for at in places]


class ArrowFile:
    """An Arrow file (stream or file format) with a column of encoded images.

    The column has the fields ``bytes`` and ``path``, as the library ``datasets`` of Hugging Face
    saves images. Opening reads only the names: the images can be many gigabytes on a network
    drive, and the library pyarrow would read all of them for that.
    """

    # Numbers of the types in the definition of the format
    _BINARY: ClassVar[dict[int, str]] = {4: "<i4", 5: "<i4", 19: "<i8", 20: "<i8"}
    _STRUCT = 13
    #: Buffers of a column without those of its fields.
    _BUFFERS: ClassVar[dict[int, int]] = {
        1: 0, 2: 2, 3: 2, 4: 3, 5: 3, 6: 2, 7: 2, 8: 2, 9: 2, 10: 2, 11: 2, 12: 2, 13: 1,
        15: 2, 16: 1, 17: 2, 18: 2, 19: 3, 20: 3, 21: 2,
    }  # fmt: skip
    _SCHEMA, _BATCH = 1, 3

    def __init__(self, path: Path) -> None:
        """Open the file and read the names of the images.

        Args:
            path: Path of the file.

        Raises:
            ImageFileError: The file is damaged, compressed, or has no image column.
        """
        self.path = path
        #: Name of every image as it is stored; empty if it has none.
        self.names: list[str] = []
        self._places: list[tuple[int, int]] = []
        self._lock = Lock()
        try:
            self._file = path.open("rb")
        except OSError as error:
            raise ImageFileError(f"Cannot open the Arrow file {path}: {error}") from error
        try:
            self._size = path.stat().st_size
            self._read_messages()
        except (struct.error, OSError, ValueError, RecursionError) as error:
            self.close()
            raise ImageFileError(f"Cannot read the Arrow file {path}: {error}") from error
        except ImageFileError:
            self.close()
            raise

    def close(self) -> None:
        """Close the file."""
        self._file.close()

    def read(self, row: int, most: int | None = None) -> bytes:
        """Read the content of an image file. Several threads can do this at the same time.

        Args:
            row: Number of the image, from 0.
            most: Read only so many bytes from the start; None: the whole file.

        Returns:
            Content of the image file.

        Raises:
            ImageFileError: There are no data, or they cannot be read.
        """
        at, size = self._places[row]
        if not size:
            raise ImageFileError(f"Row {row + 1} of {self.path} has no image data.")
        try:
            return self._bytes(at, size if most is None else min(size, most))
        except (OSError, ValueError) as error:
            raise ImageFileError(f"Cannot read image data in {self.path}: {error}") from error

    def _bytes(self, at: int, size: int) -> bytes:
        """Read a part of the file.

        Args:
            at: Position of the first byte.
            size: Number of bytes.

        Returns:
            Content.

        Raises:
            ValueError: The part is not completely inside of the file.
        """
        if at < 0 or size < 0 or at + size > self._size:
            raise ValueError("the file is damaged or incomplete")
        with self._lock:
            self._file.seek(at)
            data = self._file.read(size)
        if len(data) != size:
            raise ValueError("the file is incomplete")
        return data

    def _read_messages(self) -> None:
        """Go through the messages of the file.

        Raises:
            ImageFileError: There is no image column.
        """
        at = 8 if self._size >= 8 and self._bytes(0, 6) == b"ARROW1" else 0
        first, types = -1, ("", "")
        while at + 8 <= self._size:
            mark, size = struct.unpack("<Ii", self._bytes(at, 8))
            if mark != 0xFFFFFFFF:
                raise ValueError("it is not in the Arrow format")
            if size == 0:
                break
            message = FlatTable.root(self._bytes(at + 8, size))
            body = at + 8 + size
            kind = message.number(1, "<B")
            if kind == self._SCHEMA:
                first, types = self._find_images(message.table(2))
            elif kind == self._BATCH:
                self._read_batch(message.table(2), body, first, types)
            at = body + message.number(3, "<q")
            if at < body:
                raise ValueError("a message has a negative size")
        if first < 0:
            raise ValueError("it has no description of its columns")

    def _find_images(self, schema: FlatTable) -> tuple[int, tuple[str, str]]:
        """Find the image column.

        Args:
            schema: Description of the columns.

        Returns:
            Number of the first of its six buffers, and the types of the positions in the fields
            ``bytes`` and ``path``.

        Raises:
            ImageFileError: There is none.
        """
        first = 0
        for column in schema.tables(1):
            fields = column.tables(5)
            names = [field.text(0) for field in fields]
            types = [self._BINARY.get(field.number(2, "<B"), "") for field in fields]
            is_struct = column.number(2, "<B") == self._STRUCT and not column.has(4)
            if is_struct and names == ["bytes", "path"] and all(types):
                return first + 1, (types[0], types[1])
            first += self._count_buffers(column)
        raise ImageFileError(f"{self.path} has no column with the fields bytes and path.")

    def _count_buffers(self, column: FlatTable) -> int:
        """Count the buffers of a column in front of the images.

        Args:
            column: Description of the column.

        Returns:
            Number of buffers.

        Raises:
            ValueError: The type is not supported.
        """
        if column.has(4):  # numbers of the values in a dictionary
            return 2
        kind = column.number(2, "<B")
        if kind not in self._BUFFERS:
            raise ValueError(f"the column {column.text(0)} has an unknown type")
        return self._BUFFERS[kind] + sum(self._count_buffers(field) for field in column.tables(5))

    def _read_batch(self, batch: FlatTable, body: int, first: int, types: tuple[str, str]) -> None:
        """Read the names and positions of some rows.

        Args:
            batch: Description of the rows.
            body: Position of their data in the file.
            first: Number of the first buffer of the image column.
            types: Types of the positions in both fields.

        Raises:
            ValueError: The data are compressed or damaged.
        """
        if first < 0:
            raise ValueError("it has no description of its columns")
        if batch.has(3):
            raise ValueError("compressed Arrow files are not supported")
        rows = batch.number(0, "<q")
        if rows == 0:
            return
        buffers = batch.ranges(2)[first : first + 6]
        if len(buffers) < 6:
            raise ValueError("a buffer is missing")
        found = []
        for (start, _), (_, size), kind in zip(buffers[1::3], buffers[2::3], types, strict=True):
            places = self._bytes(body + start, (rows + 1) * int(kind[-1]))
            ends = np.frombuffer(places, kind).astype(np.int64)
            if ends[0] < 0 or ends[-1] > size or (np.diff(ends) < 0).any():
                raise ValueError("the positions of the images are damaged")
            found.append(ends)
        contents, texts = found
        start = body + buffers[2][0]
        sizes = np.diff(contents)
        self._places += zip((start + contents[:-1]).tolist(), sizes.tolist(), strict=True)
        text = self._bytes(body + buffers[5][0], int(texts[-1]))
        self.names += [text[a:b].decode("utf-8", "replace") for a, b in pairwise(texts)]
