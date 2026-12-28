"""Image files."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


class ImageWriter:
    """Writes RGB images as JPEG, PNG or TIFF files."""

    MOST_JPEG = 65500  # pixels per side
    PNG_LEVEL = 3
    LZW, HORIZONTAL = 5, 2  # values of the TIFF tags Compression and Predictor

    def __init__(self, quality: int) -> None:
        """Set the quality of JPEG files, 1 to 100."""
        self._quality = min(max(quality, 1), 100)

    @classmethod
    def fits_jpeg(cls, image: np.ndarray) -> bool:
        """Whether an image is small enough for a JPEG file."""
        return bool(max(image.shape[:2]) <= cls.MOST_JPEG)

    def write(self, image: np.ndarray, file: Path) -> None:
        """Write an image; the extension decides the format: .jpg, .png or .tif."""
        options = {
            ".jpg": [
                cv2.IMWRITE_JPEG_QUALITY,
                self._quality,
                cv2.IMWRITE_JPEG_SAMPLING_FACTOR,
                cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420,
            ],
            ".png": [cv2.IMWRITE_PNG_COMPRESSION, self.PNG_LEVEL],
            ".tif": [
                cv2.IMWRITE_TIFF_COMPRESSION,
                self.LZW,
                cv2.IMWRITE_TIFF_PREDICTOR,
                self.HORIZONTAL,
            ],
        }[file.suffix]
        is_done, data = cv2.imencode(file.suffix, cv2.cvtColor(image, cv2.COLOR_RGB2BGR), options)
        if not is_done:
            raise RuntimeError(f"Cannot write {file}.")
        file.write_bytes(data.data)
