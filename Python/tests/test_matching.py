import copy

import numpy as np
import pytest

from autopanostitch.gpu.device_pool import DevicePool
from autopanostitch.images.image import Features, Image
from autopanostitch.matching.feature_matcher import FeatureMatcher
from autopanostitch.matching.kd_tree import KdTree
from autopanostitch.matching.neighbors import ExactSearch
from autopanostitch.settings.settings import Settings
from autopanostitch.utils.kernels import Runtime

Matches = set[tuple[int, int]]


@pytest.mark.parametrize("is_binary", [False, True], ids=["numbers", "bits"])
class TestFeatureMatcher:
    """Two images whose features k < 200 belong together, in reversed order."""

    PAIRS, COUNT = 200, 300

    @classmethod
    def images(cls, is_binary: bool, count: int = COUNT) -> list[Image]:
        random = np.random.default_rng(1)
        if is_binary:
            a, b = random.integers(0, 256, (2, cls.COUNT, 32), np.uint8)
            b[::-1][: cls.PAIRS] = a[: cls.PAIRS]
            b[::-1][: cls.PAIRS, 0] ^= 1
        else:
            a, b = random.random((2, cls.COUNT, 128), np.float32)
            noise = 0.02 * random.random((cls.PAIRS, 128), np.float32)
            b[::-1][: cls.PAIRS] = a[: cls.PAIRS] + noise
        pixels, keypoints = np.zeros((1, 1, 3), np.uint8), np.zeros((count, 2), np.float32)
        return [Image("", pixels, Features(keypoints, rows[:count].copy())) for rows in (a, b)]

    @classmethod
    def truth(cls) -> Matches:
        return {(k, cls.COUNT - 1 - k) for k in range(cls.PAIRS)}

    @staticmethod
    def match(settings: Settings, images: list[Image], gpus: int) -> Matches:
        pairs = FeatureMatcher.create(settings, DevicePool(gpus)).match(images)
        assert len(pairs) == 1
        return set(map(tuple, pairs[0].matches.tolist()))

    @staticmethod
    def variants(is_binary: bool) -> list[Settings]:
        """Settings for all ways to match."""
        first = Settings()
        first.matching.threshold = 10 if is_binary else 1.5
        first.matching.brute_force = is_binary
        result = [first]

        def add(**values: object) -> None:
            settings = copy.deepcopy(first)
            for name, value in values.items():
                setattr(settings.matching, name, value)
            result.append(settings)

        if not is_binary:
            add(brute_force=True)
        for search in ("pca2nn", "subsetpdist2", "kdtree"):
            add(pairwise=True, use_opencv=False, nearest_neighbor=search)
        add(pairwise=True, use_opencv=False, method="Exhaustive")
        for method in ("Approximate", "Exhaustive"):
            add(pairwise=True, method=method)
        return result

    @pytest.mark.parametrize("gpus", [0, 1, 8])
    def test_finds_the_true_pairs(self, is_binary: bool, gpus: int) -> None:
        images = self.images(is_binary)
        for settings in self.variants(is_binary):
            found = self.match(settings, images, gpus)
            assert len(found - self.truth()) <= 2
            assert len(found) >= 190, vars(settings.matching)

    def test_exact_search_is_the_same_on_the_gpu(self, is_binary: bool) -> None:
        if len(DevicePool(8)) == 0:
            pytest.skip("no GPU")
        images = self.images(is_binary)
        settings = self.variants(is_binary)[-1]
        assert self.match(settings, images, 0) == self.match(settings, images, 8)
        settings.matching.pairwise = False
        settings.matching.brute_force = True
        found = self.match(settings, images, 0)
        assert found
        assert found == self.match(settings, images, 8)
        settings.matching.use_gpu = False
        assert found == self.match(settings, images, 8)

    def test_threads_do_not_change_the_matches(self, is_binary: bool) -> None:
        images = self.images(is_binary)
        for settings in self.variants(is_binary):
            found = self.match(settings, images, 0)
            with Runtime.limited(1):
                assert self.match(settings, images, 0) == found

    @pytest.mark.parametrize("count", [0, 1, 2, 5])
    def test_few_features(self, is_binary: bool, count: int) -> None:
        for settings in self.variants(is_binary):
            for gpus in (0, 1):
                found = self.match(settings, self.images(is_binary, count), gpus)
                assert all(i < count and j < count for i, j in found)

    def test_flann_is_repeatable_and_the_default(self, settings: Settings, is_binary: bool) -> None:
        images = self.images(is_binary)
        assert not settings.matching.brute_force
        found = self.match(settings, images, 0)
        assert found <= self.truth()
        assert found == self.match(settings, images, 8)  # never on the GPU


class TestKdTree:
    def test_finds_nearly_all_neighbors(self) -> None:
        """Many more rows than the search looks at."""
        random = np.random.default_rng(1)
        points = random.standard_normal((4000, 128), np.float32)
        queries = points + 0.2 * random.standard_normal(points.shape, np.float32)
        points, queries = (
            rows / np.linalg.norm(rows, axis=1, keepdims=True) for rows in (points, queries)
        )
        found = KdTree(points).two_nearest(queries)
        exact = ExactSearch.two_nearest(queries, points)
        assert (found.nearest >= exact.nearest - 1e-4).all()
        assert (found.nearest <= found.second).all()
        assert (found.partner == exact.partner).mean() >= 0.9

    def test_handles_few_rows(self) -> None:
        points = np.array([[0, 0], [3, 4]], np.float32)
        two = KdTree(points).two_nearest(points)
        assert two.partner.tolist() == [0, 1]
        assert two.second.tolist() == [25, 25]
        assert np.isinf(KdTree(points[:1]).two_nearest(points).second[0])
        assert np.isinf(KdTree(points[:0]).two_nearest(points).nearest[0])
