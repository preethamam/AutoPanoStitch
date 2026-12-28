"""Automatic panorama stitching after Brown and Lowe (IJCV 2007).

>>> from autopanostitch import Settings, Stitcher
>>> settings = Settings()
>>> settings.files.save_folder = "results"
>>> Stitcher(settings).stitch("images/church")  # doctest: +SKIP
"""

from autopanostitch.utils.kernels import Runtime

Runtime.prepare()

from autopanostitch.output.panorama_writer import Pictures  # noqa: E402
from autopanostitch.rendering.camera import Camera, Panorama  # noqa: E402
from autopanostitch.settings.settings import Settings, SettingsError  # noqa: E402
from autopanostitch.stitching.set_runner import SetRunner  # noqa: E402
from autopanostitch.stitching.stitcher import StitchedPanorama, Stitcher  # noqa: E402

__all__ = [
    "Camera",
    "Panorama",
    "Pictures",
    "SetRunner",
    "Settings",
    "SettingsError",
    "StitchedPanorama",
    "Stitcher",
]
__version__ = "4.0.0.dev0"
