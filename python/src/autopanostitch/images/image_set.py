"""The images of one folder."""

from __future__ import annotations

from pathlib import Path

from autopanostitch.features.feature_detector import FeatureDetector
from autopanostitch.settings.settings import Settings, SettingsError
from autopanostitch.utils.kernels import Runtime

from .image import Image
from .image_resizer import ImageResizer
from .image_source import ImageSource
from .tone_range import ToneRange


class ImageLoader:
    """Reads one image, reduces it and extracts its features."""

    def __init__(self, settings: Settings, source: ImageSource) -> None:
        """Initialize the loader.

        Args:
            settings: Settings of the program.
            source: Images of the set.
        """
        self._source = source
        self._tones = ToneRange.of(source)
        self._images = settings.images
        self._keeps_original = settings.panorama.full_size
        self._detector = FeatureDetector.create(settings.features)

    def __call__(self, index: int) -> Image:
        """Load one image.

        Args:
            index: Position of the image in the source.

        Returns:
            Image with its features.

        Raises:
            ImageFileError: The file cannot be read.
        """
        original = self._source.image(index).read(self._images.auto_orientation, self._tones)
        limits = self._images.max_height, self._images.max_width
        image = Image(self._source.names[index], ImageResizer.reduce_to_limits(original, *limits))
        if self._keeps_original:
            image.original = original
        image.features = self._detector.extract(image.pixels)
        return image


class ImageSet:
    """Finds and loads the images of a folder."""

    @staticmethod
    def folders(folder: str | Path) -> list[Path]:
        """List the folders of all image sets inside of a folder.

        Capital letters come first, as MATLAB lists folders: the numbers are part of the names of
        the results.

        Args:
            folder: Path of the folder.

        Returns:
            Folders, sorted by name.
        """
        found = [path for path in Path(folder).iterdir() if path.is_dir()]
        return sorted(found, key=lambda path: path.name.encode("utf-8"))

    @staticmethod
    def listed_folders(file: str | Path, root: str | Path) -> list[Path]:
        """Read the folders of the image sets from a text file.

        The file has one folder per line. Empty lines and lines that start with # are left out.

        Args:
            file: Path of the text file.
            root: Folder at which relative folders start.

        Returns:
            Folders in the order of the file.

        Raises:
            SettingsError: The file cannot be read, or a folder does not exist.
        """
        try:
            lines = Path(file).read_text(encoding="utf-8-sig").splitlines()
        except (OSError, UnicodeDecodeError) as error:
            raise SettingsError(f"Cannot read the list of image sets {file}: {error}") from error
        found = []
        for number, line in enumerate(lines, 1):
            name = line.strip()
            if not name or name.startswith("#"):
                continue
            folder = Path(root) / name.replace("\\", "/")
            if not folder.is_dir():
                raise SettingsError(f"{file}, line {number}: there is no folder {folder}.")
            found.append(folder)
        return found

    @classmethod
    def load(cls, folder: str | Path, settings: Settings) -> list[Image]:
        """Load all images of a folder, or of the container in it, in threads.

        Args:
            folder: Path of the folder.
            settings: Settings of the program.

        Returns:
            Images, sorted by name without regard to case.

        Raises:
            ImageFileError: An image or its container cannot be read.
        """
        with ImageSource.open(folder) as source:
            return Runtime.map(ImageLoader(settings, source), range(len(source)))
