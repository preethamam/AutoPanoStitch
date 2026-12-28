"""Compilation of all functions before the real work starts."""

from __future__ import annotations

import copy
import hashlib
import shutil
import tempfile
from pathlib import Path

import numpy as np

from autopanostitch.gpu.device_pool import DevicePool
from autopanostitch.settings.settings import Settings
from autopanostitch.utils.kernel_loader import KernelLoader
from autopanostitch.utils.kernels import Runtime
from autopanostitch.utils.message_log import MessageLog, Stopwatch

from .stitcher import Stitcher
from .synthetic_scene import SyntheticScene


class WarmUp:
    """Stitches small artificial scenes, so that Numba compiles its functions and keeps them.

    Otherwise all processes would compile the same functions at the same time.
    """

    def __init__(self, settings: Settings) -> None:
        """Copy the settings, but switch off saving and showing.

        Args:
            settings: Settings of the program.
        """
        self._settings = copy.deepcopy(settings)
        self._settings.output.save = self._settings.output.show = False
        self._settings.verification.show_graph = False
        self._settings.verification.show_matches = False

    @property
    def _marker(self) -> Path:
        """File that exists if the functions for these settings are compiled."""
        key = hashlib.sha256()
        for group in self._settings.groups():
            if group.name not in ("files", "parallel"):
                key.update(repr(sorted(vars(group).items())).encode())
        return Runtime.cache_folder() / f"{key.hexdigest()[:24]}.ready"

    def run_once(self, devices: DevicePool, log: MessageLog) -> None:
        """Compile the functions if this did not happen before.

        Args:
            devices: GPUs that can be used.
            log: Receives the messages.
        """
        marker = self._marker
        if marker.exists():
            return
        log.add("Compiling the program; this happens only once ...")
        time = Stopwatch()
        self._stitch(devices)
        KernelLoader.save()
        marker.touch()
        self._remove_old()
        log.add(f"Compiled the program: {time.seconds:.1f} seconds")

    @staticmethod
    def _remove_old() -> None:
        """Delete the functions of earlier versions of the program."""
        current = Runtime.cache_folder()
        for folder in current.parent.glob(f"{Runtime.cache_prefix()}*"):
            if folder != current:
                shutil.rmtree(folder, ignore_errors=True)

    def _stitch(self, devices: DevicePool) -> None:
        """Stitch a scene around the camera and a flat one, with and without the GPUs.

        Args:
            devices: GPUs that can be used.
        """
        scene = SyntheticScene(height=1000)
        rotating = [scene.photo(camera) for camera in SyntheticScene.cameras([-24, 0, 24])]
        flat = [
            scene.flat_photo(
                np.array([[1, 0, 300 + 200 * k], [0, 1, 300 + 10 * k], [0, 0, 1]]), (360, 480)
            )
            for k in range(3)
        ]
        with tempfile.TemporaryDirectory() as folder:
            for name, photos in (("rotating", rotating), ("flat", flat)):
                path = SyntheticScene.save(photos, Path(folder) / name)
                for pool in (devices, DevicePool(0)):
                    Stitcher(self._settings, devices=pool).run(
                        path, 1, MessageLog(), keeps_pictures=True
                    )
