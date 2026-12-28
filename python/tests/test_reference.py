"""Comparison of every step with the saved data of the MATLAB version.

The tests run only if the environment variable AUTOPANOSTITCH_REFERENCE_DATA names the folder of
these data. Every step gets the saved input, and its output is compared with the saved output.
"""

from __future__ import annotations

import copy
import os
from collections import Counter
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest

from autopanostitch.adjustment.bundle_adjuster import BundleAdjuster
from autopanostitch.gpu.device_pool import DevicePool
from autopanostitch.matching.feature_matcher import FeatureMatcher
from autopanostitch.rendering.camera import Panorama
from autopanostitch.rendering.panorama_renderer import PanoramaRenderer, RenderedPanorama
from autopanostitch.rendering.projection import RenderOptions
from autopanostitch.settings.settings import Settings
from autopanostitch.straightening.straightener import Straightener
from autopanostitch.utils.algebra import Rotation
from autopanostitch.utils.message_log import MessageLog
from autopanostitch.verification.image_matcher import ImageMatcher
from reference_set import ReferenceSet

DATA = os.environ.get("AUTOPANOSTITCH_REFERENCE_DATA", "")
SETS = (
    "Church",
    "Castle building",
    "CMU0",
    "CMU1",
    "Grail",
    "Books",
    "Rainier",
    "ZirconCL",
    "Newspaper",
    "Cracks - Set 1 thin",
    "Faculty of Engineering parking lot",
)
Link = tuple[int, int]


@pytest.fixture(scope="module", params=SETS)
def name(request: pytest.FixtureRequest) -> str:
    if not DATA:
        pytest.skip("AUTOPANOSTITCH_REFERENCE_DATA is not set")
    return str(request.param)


@pytest.fixture(scope="module")
def saved(name: str) -> ReferenceSet:
    return ReferenceSet(Path(DATA) / f"{name}.mat")


class TestReference:
    #: Pairs near the limit of the acceptance differ from run to run in the MATLAB version, too.
    #: The number is the most runs of 20 in which such a pair may differ from the saved data.
    BORDERLINE: ClassVar[dict[str, dict[Link, int]]] = {
        "CMU0": {(9, 33): 12, (21, 33): 7},
        "ZirconCL": {(7, 8): 20, (12, 13): 5},
        "Faculty of Engineering parking lot": {
            (56, 57): 18,
            (57, 71): 9,
            (22, 23): 4,
            (69, 74): 4,
        },
    }

    @pytest.mark.parametrize("gpus", [1, 0])
    def test_exhaustive_matching(self, saved: ReferenceSet, settings: Settings, gpus: int) -> None:
        devices = DevicePool(gpus)
        if gpus and not devices.devices:
            pytest.skip("No GPU")
        if not gpus and len(saved.images) > 50:
            pytest.skip("Takes minutes on the CPU")
        settings.matching.pairwise = True
        settings.matching.method = "Exhaustive"
        pairs = FeatureMatcher.create(settings, devices).match(saved.images)
        total = different = 0
        for pair, expected in zip(pairs, saved.pairs, strict=True):
            assert (pair.i, pair.j) == (expected.i, expected.j)
            found, wanted = (set(map(tuple, p.matches.tolist())) for p in (pair, expected))
            total += len(wanted)
            different += len(found ^ wanted)
        print(f"{total} matches, {different} different")
        assert different <= 1e-3 * total  # ties and rounding

    def test_links_in_19_of_20_runs(
        self, name: str, saved: ReferenceSet, settings: Settings
    ) -> None:
        known = self.BORDERLINE.get(name, {})
        expected = {(link.i, link.j) for link in saved.links}
        same = same_groups = 0
        wrong: Counter[Link] = Counter()
        for seed in range(20):
            settings.verification.seed = seed
            matcher = ImageMatcher(settings.verification)
            result = matcher.match(saved.images, saved.pairs, MessageLog())
            only = {(link.i, link.j) for link in result.links} ^ expected
            wrong.update(only)
            same += only <= known.keys()
            # Without a borderline link a panorama can fall apart
            same_groups += bool(only & known.keys()) or result.components == saved.components
        print(f"{len(expected)} links: {same} of 20, panoramas {same_groups}, {dict(wrong)}")
        assert all(wrong[pair] <= most for pair, most in known.items())
        assert same >= 19
        assert same_groups >= 19

    @staticmethod
    def expect_same_cameras(found: Panorama, expected: Panorama, most_corner: float = 0.5) -> None:
        assert found.images == expected.images
        assert found.reference == expected.reference
        assert found.motion("auto") == expected.motion("auto")
        focal = angle = corner = 0.0
        for a, b in zip(found.cameras, expected.cameras, strict=True):
            if a.is_planar:
                x, y = 2 * a.intrinsics[:2, 2]
                corners = np.array([[0, x, 0, x], [0, 0, y, y], [1, 1, 1, 1]])
                p, q = a.plane_homography @ corners, b.plane_homography @ corners
                distance = np.linalg.norm(p[:2] / p[2] - q[:2] / q[2], axis=0)
                corner = max(corner, float(distance.max()))
            else:
                focal = max(focal, abs(a.focal / b.focal - 1))
                angle = max(angle, Rotation.angle(a.rotation @ b.rotation.T))
        print(
            f"panorama {found.number + 1}, {len(found.images)} images, {found.motion('auto')}: "
            f"f {100 * focal:.4f}%, rotation {angle:.4f} deg, corners {corner:.3f} px"
        )
        assert focal <= 1e-3
        assert angle <= 0.01
        assert corner <= most_corner

    def test_bundle_adjustment(self, name: str, saved: ReferenceSet, settings: Settings) -> None:
        found = BundleAdjuster.create(settings).adjust_all(
            saved.images, saved.links, saved.components, MessageLog()
        )
        # Flat scenes use a random part of the matches if there are more than 500. In the MATLAB
        # version other parts of the same matches move the corners of this set by up to 13 pixels
        most = 8 if name == "Cracks - Set 1 thin" else 0.5
        for panorama, expected in zip(found, saved.adjusted, strict=True):
            self.expect_same_cameras(panorama, expected, most)

    def test_straightening(self, saved: ReferenceSet, settings: Settings) -> None:
        found = copy.deepcopy(saved.adjusted)
        Straightener(settings.straightening).straighten(found, MessageLog())
        for panorama, expected in zip(found, saved.straight, strict=True):
            self.expect_same_cameras(panorama, expected)

    @staticmethod
    def difference(a: np.ndarray, b: np.ndarray) -> tuple[float, int]:
        """Mean and largest difference; `a` may be one pixel larger on either side."""
        results = []
        for y in range(max(0, a.shape[0] - b.shape[0]) + 1):
            for x in range(max(0, a.shape[1] - b.shape[1]) + 1):
                part = a[y:, x:]
                height, width = np.minimum(part.shape[:2], b.shape[:2])
                part, other = part[:height, :width], b[:height, :width]
                distance = np.maximum(part, other) - np.minimum(part, other)
                results.append((float(distance.mean()), int(distance.max())))
        return min(results)

    def test_rendering(self, saved: ReferenceSet, settings: Settings) -> None:
        def render(panorama: Panorama, gpus: int, tile_size: int) -> RenderedPanorama:
            images = [saved.images[k].pixels for k in panorama.images]
            focal = panorama.cameras[panorama.reference].focal
            options = RenderOptions.of(settings, focal)
            options.tile_size = tile_size
            renderer = PanoramaRenderer(options, DevicePool(gpus))
            return renderer.render(
                images, panorama.cameras, panorama.reference, "auto", MessageLog()
            )

        has_gpu = bool(DevicePool(1).devices)
        for panorama, expected in zip(saved.straight, saved.rendered, strict=True):
            found = render(panorama, 0, 0)
            assert found.projection == expected.projection
            gain = float(np.abs(found.gains - expected.gains).max())
            mean, most = self.difference(found.picture, expected.picture)
            print(
                f"panorama {panorama.number + 1}, {found.projection}: canvas {found.canvas.size} "
                f"{expected.size}, picture {found.picture.shape} {expected.picture.shape}, "
                f"gains {gain:.5f}, mean {mean:.3f}, largest {most}"
            )
            assert np.abs(np.subtract(found.canvas.size, expected.size)).max() <= 1
            # The outermost image pixel can lie on either side of a pixel limit
            assert np.abs(np.subtract(found.picture.shape, expected.picture.shape)).max() <= 1
            assert gain <= 0.01
            assert mean < 1
            assert self.difference(found.picture, render(panorama, 0, 512).picture)[1] <= 1
            if has_gpu:
                on_gpu = render(panorama, 1, 0).picture
                assert self.difference(found.picture, on_gpu)[0] < 0.05
                assert self.difference(on_gpu, render(panorama, 4, 700).picture)[1] <= 1
