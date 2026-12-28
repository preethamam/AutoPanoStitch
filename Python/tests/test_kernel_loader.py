"""Tests of the compiled functions that are kept and loaded early."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from autopanostitch.blending.grid_cut import GridCut
from autopanostitch.blending.seam_finder import SeamKernels
from autopanostitch.gpu.device_pool import DevicePool
from autopanostitch.utils.kernel_loader import KernelLoader
from autopanostitch.utils.kernels import Runtime


class TestKernelLoader:
    @staticmethod
    def run(code: str) -> str:
        done = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True
        )
        return done.stdout.strip()

    def test_loads_the_listed_functions(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("NUMBA_CACHE_DIR", str(tmp_path))
        start = (
            "import numpy as np\n"
            "from autopanostitch.blending.seam_finder import SeamKernels\n"
            "from autopanostitch.utils.kernel_loader import KernelLoader\n"
        )
        use = "SeamKernels.limits(np.ones((3, 4), np.bool_))\nKernelLoader.save()"
        count = "print(len(SeamKernels.limits.overloads))"
        load = "KernelLoader.start()\nif KernelLoader._thread: KernelLoader._thread.join()\n"
        assert self.run(start + load + count) == "0"
        self.run(start + use)
        assert self.run(start + load + count) == "1"

    def test_ignores_a_damaged_list(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(Runtime, "_cache", tmp_path)
        (tmp_path / "functions.pickle").write_bytes(b"damaged")
        KernelLoader._load()
        KernelLoader.save()

    def test_every_version_has_its_own_cache(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        before = Runtime.cache_folder()
        read = Path.read_bytes

        def changed(path: Path) -> bytes:
            return read(path) + (b" " if path.name == "grid_cut.py" else b"")

        monkeypatch.setattr(Path, "read_bytes", changed)
        monkeypatch.setattr(Runtime, "_cache", None)
        assert Runtime.cache_folder().parent == before.parent
        assert Runtime.cache_folder() != before


class TestDevicePool:
    def test_reports_once_and_only_after_the_start(self) -> None:
        found: list[int] = []
        pool = DevicePool(0)
        pool.when_found = lambda pool: found.append(len(pool))
        assert found == []
        pool.start()
        assert len(pool) == 0
        pool.start()
        assert found == [0]


class TestSeamKernels:
    def test_limits_of_a_mask(self) -> None:
        mask = np.zeros((7, 9), np.bool_)
        assert SeamKernels.limits(mask)[1] == -1
        mask[2, 5] = mask[4, 3] = True
        assert SeamKernels.limits(mask) == (2, 4, 3, 5)

    def test_cuts_where_the_cost_is_low(self) -> None:
        cost = np.full((40, 60), 9, np.float32)
        cost[:, 31:33] = 0
        area = np.ones(cost.shape, np.bool_)
        new, old = np.zeros_like(area), np.zeros_like(area)
        new[:, 0], old[:, -1] = True, True
        side = SeamKernels.minimum_cut(cost, area, new, old)
        assert (side == (np.arange(60) < 32)).all()

    def test_pixels_without_a_path_to_the_second_side_belong_to_the_first(self) -> None:
        # Two rows that are not connected, each with an empty border
        sides = np.zeros((5, 5), np.uint8)
        sides[1, 1], sides[3, 3] = GridCut.FIRST, GridCut.SECOND
        capacity = np.zeros((25, 4), np.int32)
        for row in (1, 3):
            for x in (1, 2):
                capacity[5 * row + x, 0] = capacity[5 * row + x + 1, 2] = 4
        flat = sides.ravel()
        GridCut.solve(capacity, flat, 5)
        assert (flat.reshape(5, 5)[1, 1:4] != GridCut.SECOND).all()
        assert (flat.reshape(5, 5)[3, 1:4] == GridCut.SECOND).all()
