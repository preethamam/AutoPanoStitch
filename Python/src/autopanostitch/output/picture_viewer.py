"""Pictures in the web browser."""

from __future__ import annotations

import html
import re
import tempfile
import webbrowser
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from autopanostitch.utils.message_log import MessageLog

from .image_writer import ImageWriter


class PictureViewer:
    """Shows pictures on a page in the folder AutoPanoStitch of the temporary folder.

    A page with the same title is replaced.
    """

    @classmethod
    def show(cls, title: str, pictures: Sequence[tuple[str, np.ndarray]], log: MessageLog) -> None:
        """Write a page with pictures, open it and log its place.

        Args:
            title: Title of the page.
            pictures: Caption and RGB picture of each entry.
            log: Receives the messages.
        """
        name = re.sub(r"[<>:\"/\\|?*' ]", "_", title)
        folder = Path(tempfile.gettempdir()) / "AutoPanoStitch" / name
        folder.mkdir(parents=True, exist_ok=True)
        heading = html.escape(title)
        lines = [
            f'<!DOCTYPE html><html><head><meta charset="utf-8"><title>{heading}</title>'
            "<style>body{font-family:sans-serif;margin:1em}img{max-width:100%}</style></head>"
            f"<body><h1>{heading}</h1>"
        ]
        for number, (caption, image) in enumerate(pictures, 1):
            file = f"{number}.{'jpg' if ImageWriter.fits_jpeg(image) else 'png'}"
            ImageWriter(90).write(image, folder / file)
            lines.append(f'<h2>{html.escape(caption)}</h2><a href="{file}"><img src="{file}"></a>')
        page = folder / "index.html"
        page.write_text("\n".join([*lines, "</body></html>\n"]), encoding="utf-8")
        log.add(f"{title} (web browser): {page}")
        webbrowser.open(page.as_uri())
