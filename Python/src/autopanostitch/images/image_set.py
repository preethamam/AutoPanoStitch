"""The images of one folder."""

from __future__ import annotations

from pathlib import Path

from autopanostitch.features.feature_detector import FeatureDetector
from autopanostitch.settings.settings import Settings
from autopanostitch.utils.kernels import Runtime

from .image import Image
from .image_file import ImageFile
from .image_resizer import ImageResizer


class ImageLoader:
    """Reads one image, reduces it and extracts its features."""

    def __init__(self, settings: Settings) -> None:
        self._images = settings.images
        self._keeps_original = settings.panorama.full_size
        self._detector = FeatureDetector.create(settings.features)

    def __call__(self, path: Path) -> Image:
        original = ImageFile(path).read(self._images.auto_orientation)
        limits = self._images.max_height, self._images.max_width
        image = Image(path.name, ImageResizer.reduce_to_limits(original, *limits))
        if self._keeps_original:
            image.original = original
        image.features = self._detector.extract(image.pixels)
        return image


class ImageSet:
    """Finds and loads the images of a folder."""

    @staticmethod
    def image_files(folder: str | Path) -> list[Path]:
        """Image files of a folder, sorted by name without regard to case, as Windows does."""
        files = [path for path in Path(folder).iterdir() if ImageFile.is_supported(path)]
        files = [path for path in files if path.is_file()]
        return sorted(files, key=lambda path: (path.name.upper(), path.name))

    @staticmethod
    def folders(folder: str | Path) -> list[Path]:
        """Folders of all image sets inside of a folder, sorted by name.

        Capital letters come first, as MATLAB lists folders: the numbers are part of the names
        of the results.
        """
        found = [path for path in Path(folder).iterdir() if path.is_dir()]
        return sorted(found, key=lambda path: path.name.encode("utf-8"))

    @classmethod
    def load(cls, folder: str | Path, settings: Settings) -> list[Image]:
        """Load all images of a folder in threads."""
        return Runtime.map(ImageLoader(settings), cls.image_files(folder))
