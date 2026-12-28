from __future__ import annotations

import os
import subprocess
import sys

import cv2
import numpy as np
import pytest

from autopanostitch.utils.allocator import OpenCvAllocator
from autopanostitch.utils.kernels import Runtime


class TestOpenCvAllocator:
    def test_keeps_the_results(self) -> None:
        """Objects from before the change must stay usable, and so must the results."""
        image = np.random.default_rng(1).integers(0, 256, (300, 400), np.uint8)
        rows = np.random.default_rng(2).random((5000, 64), np.float32)
        cv2.setRNGSeed(3)
        old_trees = cv2.flann.Index(rows, {"algorithm": 1, "trees": 4}, 1)
        old_detector = cv2.SIFT.create()
        before = old_trees.knnSearch(rows, 3, params={"checks": 32})
        points, descriptors = old_detector.detectAndCompute(image, None)

        is_new = OpenCvAllocator.install()
        assert OpenCvAllocator.install() == is_new
        after = old_trees.knnSearch(rows, 3, params={"checks": 32})
        assert all(np.array_equal(a, b) for a, b in zip(before, after, strict=True))
        again = Runtime.map(lambda _: old_detector.detectAndCompute(image, None)[1], range(4))
        assert all(np.array_equal(descriptors, other) for other in again)
        del old_trees, points
        assert cv2.imdecode(cv2.imencode(".png", image)[1], cv2.IMREAD_GRAYSCALE).shape == (
            300,
            400,
        )

    @pytest.mark.skipif(sys.platform != "win32", reason="Only for the heap of Windows")
    @pytest.mark.parametrize("switched_off", [False, True])
    def test_can_be_switched_off(self, switched_off: bool) -> None:
        code = (
            "import autopanostitch\n"
            "from autopanostitch.utils.allocator import OpenCvAllocator\n"
            "print(OpenCvAllocator.install())"
        )
        environment = {**os.environ, "AUTOPANOSTITCH_SYSTEM_ALLOCATOR": str(int(switched_off))}
        done = subprocess.run(
            [sys.executable, "-c", code],
            env=environment,
            capture_output=True,
            text=True,
            check=True,
        )
        assert done.stdout.strip() == str(not switched_off)
