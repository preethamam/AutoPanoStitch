"""Where the images of a set come from: loose files, an HDF5 file or Arrow files."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from types import TracebackType
from typing import Any, ClassVar, Self

import numpy as np

from .arrow_file import ArrowFile
from .image_file import ImageFile, ImageFileError


class ImageSource(ABC):
    """The encoded images of one set, in the order of their names.

    Containers hold the original image files byte for byte, so an image gives the same pixels
    wherever it is stored.
    """

    def __init__(self, names: list[str]) -> None:
        """Initialize the source.

        Args:
            names: File names in the order of the storage.
        """
        order = sorted(range(len(names)), key=lambda i: self.name_order(names[i]))
        self._stored = order
        self.names = [names[i] for i in order]

    @staticmethod
    def open(folder: str | Path) -> ImageSource:
        """Find the images of a folder.

        Loose images come first, then an HDF5 file (.h5, .hdf5), then Arrow files (.arrow), also
        those in a subfolder named train.

        Args:
            folder: Folder of the image set.

        Returns:
            Source; it has no images if the folder has none.

        Raises:
            ImageFileError: A container cannot be read, or there are several HDF5 files.
        """
        folder = Path(folder)
        loose = FolderSource(folder)
        if len(loose):
            return loose
        containers = Hdf5Source.files(folder)
        if len(containers) > 1:
            raise ImageFileError(f"There are several HDF5 files in {folder}: only one is allowed.")
        if containers:
            return Hdf5Source(containers[0])
        shards = ArrowSource.files(folder)
        return ArrowSource(shards) if shards else loose

    @classmethod
    def count(cls, folder: str | Path) -> int:
        """Count the images of a folder.

        Args:
            folder: Folder of the image set.

        Returns:
            Number of images; 0 for a damaged container, whose error is reported when the set is
            stitched.
        """
        try:
            with cls.open(folder) as source:
                return len(source)
        except ImageFileError:
            return 0

    @staticmethod
    def name_order(name: str) -> tuple[str, str]:
        """Return the sorting key of a file name: without regard to case, as Windows does.

        Args:
            name: File name.

        Returns:
            Key for `sorted`.
        """
        return name.upper(), name

    def __len__(self) -> int:
        """Return the number of images."""
        return len(self.names)

    def __enter__(self) -> Self:
        """Return the source itself."""
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        """Close the files."""
        self.close()

    def close(self) -> None:  # noqa: B027 - loose files need nothing
        """Close the files; nothing can be read afterwards."""

    def image(self, index: int, most: int | None = None) -> ImageFile:
        """Read the content of an image file without decoding it.

        Args:
            index: Position in `names`.
            most: Read only so many bytes from the start; None: the whole file.

        Returns:
            Image file in the memory.

        Raises:
            ImageFileError: The file cannot be read.
        """
        return ImageFile(self._path(index), self._read(self._stored[index], most))

    @abstractmethod
    def _path(self, index: int) -> Path:
        """Return the path of an image for the messages.

        Args:
            index: Position in `names`.

        Returns:
            Path; that of an image in a container does not exist on the disk.
        """

    @abstractmethod
    def _read(self, stored: int, most: int | None) -> bytes:
        """Read the content of an image file. Several threads can do this at the same time.

        Args:
            stored: Position in the storage.
            most: Largest number of bytes; None: the whole file.

        Returns:
            Content of the file.

        Raises:
            ImageFileError: The file cannot be read.
        """


class FolderSource(ImageSource):
    """Loose image files in a folder."""

    def __init__(self, folder: Path) -> None:
        """List the files.

        Args:
            folder: Folder of the image set.
        """
        self._folder = folder
        files = (path for path in folder.iterdir() if ImageFile.is_supported(path))
        self._files = [path for path in files if path.is_file()]
        super().__init__([path.name for path in self._files])

    def _path(self, index: int) -> Path:
        """See the base class."""
        return self._folder / self.names[index]

    def _read(self, stored: int, most: int | None) -> bytes:
        """See the base class."""
        return ImageFile.content(self._files[stored], most)


class Hdf5Source(ImageSource):
    """An HDF5 file with whole image files.

    ``data`` holds the content of all files one after another, ``offsets`` the start of each file
    and the end of the last one, and ``names`` the file names.
    """

    EXTENSIONS: ClassVar[set[str]] = {".h5", ".hdf5"}

    def __init__(self, path: Path) -> None:
        """Open the file and read the names.

        Args:
            path: Path of the file.

        Raises:
            ImageFileError: h5py is missing, or the file is damaged or has another layout.
        """
        try:
            import h5py
        except ImportError:
            raise ImageFileError(f"Reading {path} needs h5py: pip install h5py") from None
        self._container = path
        try:
            # Locking fails on some network drives, and nothing is written here
            self._file: Any = h5py.File(path, "r", locking=False)
        except OSError as error:
            raise ImageFileError(f"Cannot open the HDF5 file {path}: {error}") from error
        try:
            self._data = self._file["data"]
            self._offsets = self._file["offsets"][:].astype(np.int64)
            names = [str(name) for name in self._file["names"].asstr()[:]]
        except (KeyError, OSError, TypeError, AttributeError) as error:
            self.close()
            raise ImageFileError(
                f"{path} needs the datasets data, offsets and names: {error}"
            ) from error
        ends = np.concatenate([[0], self._offsets, [len(self._data)]])
        if len(self._offsets) != len(names) + 1 or (np.diff(ends) < 0).any():
            self.close()
            raise ImageFileError(f"The offsets in {path} do not fit to its data and names.")
        super().__init__(names)

    @classmethod
    def files(cls, folder: Path) -> list[Path]:
        """List the HDF5 files of a folder.

        Args:
            folder: Folder of the image set.

        Returns:
            Files, sorted by name.
        """
        found = (path for path in folder.iterdir() if path.suffix.lower() in cls.EXTENSIONS)
        return sorted(path for path in found if path.is_file())

    def close(self) -> None:
        """See the base class."""
        self._file.close()

    def _path(self, index: int) -> Path:
        """See the base class."""
        return self._container / self.names[index]

    def _read(self, stored: int, most: int | None) -> bytes:
        """See the base class."""
        start, end = self._offsets[stored : stored + 2].tolist()
        if most is not None:
            end = min(end, start + most)
        try:
            part = self._data[start:end]
        except OSError as error:  # wrong checksum, or the network drive is gone
            raise ImageFileError(f"Cannot read image data in {self._container}: {error}") from error
        content: bytes = part.tobytes()
        return content


class ArrowSource(ImageSource):
    """Arrow files with an image column; the files of a folder are the parts of one image set."""

    def __init__(self, paths: list[Path]) -> None:
        """Open the files and read the names.

        Args:
            paths: Files in the order of their rows.

        Raises:
            ImageFileError: A file is damaged or has no image column.
        """
        self._files: list[ArrowFile] = []
        try:
            for path in paths:
                self._files.append(ArrowFile(path))
        except ImageFileError:
            self.close()
            raise
        self._rows = [(file, row) for file in self._files for row in range(len(file.names))]
        names = [name for file in self._files for name in file.names]
        # Only the file name counts; a row without one gets its number
        super().__init__(
            [
                name.replace("\\", "/").rpartition("/")[2] or f"{row:06d}"
                for row, name in enumerate(names, 1)
            ]
        )

    @staticmethod
    def files(folder: Path) -> list[Path]:
        """List the Arrow files of an image set.

        Args:
            folder: Folder of the image set, or the one above a folder named train.

        Returns:
            Files, sorted by name, without the intermediate results of Hugging Face.
        """
        for place in (folder, folder / "train"):
            if not place.is_dir():
                continue
            found = (path for path in place.iterdir() if path.suffix.lower() == ".arrow")
            files = [p for p in found if p.is_file() and not p.name.startswith("cache-")]
            if files:
                return sorted(files)
        return []

    def close(self) -> None:
        """See the base class."""
        for file in self._files:
            file.close()

    def _path(self, index: int) -> Path:
        """See the base class."""
        return self._rows[self._stored[index]][0].path / self.names[index]

    def _read(self, stored: int, most: int | None) -> bytes:
        """See the base class."""
        file, row = self._rows[stored]
        return file.read(row, most)
