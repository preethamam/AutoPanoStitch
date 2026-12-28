"""Files of the panoramas."""

from __future__ import annotations

import math
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from autopanostitch.rendering.panorama_renderer import RenderedPanorama
from autopanostitch.settings.settings import Settings, SettingsError
from autopanostitch.utils.kernels import Runtime
from autopanostitch.utils.message_log import MessageLog, Stopwatch

from .image_writer import ImageWriter
from .panorama_annotator import PanoramaAnnotator
from .panorama_cropper import PanoramaCropper


@dataclass
class Pictures:
    """A panorama and its copies; copies that nobody asked for are None."""

    projection: str
    panorama: np.ndarray
    annotated: np.ndarray | None = None
    cropped: np.ndarray | None = None


class PanoramaWriter:
    """Crops, annotates and saves panoramas."""

    def __init__(self, settings: Settings) -> None:
        """Initialize the writer.

        Args:
            settings: Settings of the program.

        Raises:
            SettingsError: The panoramas should be saved, but no folder is set.
        """
        self._output = settings.output
        self._folder = Path(settings.files.save_folder)
        self._is_white = settings.panorama.canvas_color == "white"
        if self._output.save and not settings.files.save_folder:
            raise SettingsError("Set the setting files.saveFolder, or output.save to false.")

    def finish(self, panorama: RenderedPanorama, log: MessageLog) -> Pictures:
        """Add the annotated and the cropped copy to a panorama.

        Args:
            panorama: Rendered panorama.
            log: Receives the messages.

        Returns:
            Panorama with the copies that the settings ask for.
        """
        output = self._output
        result = Pictures(panorama.projection, panorama.picture)
        if output.image_outlines or output.image_numbers:
            time = Stopwatch()
            annotator = PanoramaAnnotator(
                shows_outlines=output.image_outlines, shows_numbers=output.image_numbers
            )
            result.annotated = annotator.annotate(panorama)
            log.add(f"Annotated in {time.seconds:.3f} seconds")
        if output.crop:
            time = Stopwatch()
            result.cropped = PanoramaCropper(output, is_white=self._is_white).crop(result.panorama)
            if result.cropped is None:
                log.warn("Cannot crop the image. It has only background.")
                result.cropped = result.panorama
            log.add(f"Cropped in {time.seconds:.3f} seconds")
        return result

    def save(self, pictures: Pictures, ending: str, log: MessageLog) -> list[Path]:
        """Save the pictures as ``<projection>[_cropped|_annotated]<ending>.<format>``.

        Args:
            pictures: Panorama and its copies.
            ending: End of the file names without the extension.
            log: Receives the messages.

        Returns:
            Files that were written.
        """
        time = Stopwatch()
        self._folder.mkdir(parents=True, exist_ok=True)
        items: list[tuple[np.ndarray, Path]] = []
        for picture, kind in (
            (pictures.panorama, ""),
            (pictures.cropped, "_cropped"),
            (pictures.annotated, "_annotated"),
        ):
            if picture is None:
                continue
            name = pictures.projection + kind + ending
            extension = self._output.format
            if extension == "jpg" and not ImageWriter.fits_jpeg(picture):
                log.warn(
                    f"JPEG files are limited to {ImageWriter.MOST_JPEG} pixels per side; "
                    f"saving {name} as PNG."
                )
                extension = "png"
            items.append((picture, self._folder / f"{name}.{extension}"))
        writer = ImageWriter(math.floor(self._output.jpeg_quality + 0.5))
        Runtime.map(lambda item: writer.write(*item), items)
        log.add(f"Saved {len(items)} file(s) in {time.seconds:.3f} seconds")
        return [file for _, file in items]

    @staticmethod
    def copy(files: Sequence[Path], projection: str, name: str) -> None:
        """Copy files of a projection under its second name.

        Args:
            files: Files whose names start with `projection`.
            projection: Name of the projection.
            name: Second name, which replaces the first one.
        """
        for file in files:
            shutil.copyfile(file, file.with_name(name + file.name.removeprefix(projection)))
