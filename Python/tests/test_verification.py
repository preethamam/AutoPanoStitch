import math

import numpy as np
import pytest

from autopanostitch.images.image import ImagePair
from autopanostitch.settings.settings import Settings
from autopanostitch.utils.algebra import Plane
from autopanostitch.utils.kernels import Runtime
from autopanostitch.utils.message_log import MessageLog
from autopanostitch.utils.random_stream import RandomStream
from autopanostitch.verification.homography_estimator import HomographyEstimator
from autopanostitch.verification.image_matcher import ImageMatcher
from known_scene import KnownScene

C, S = math.cos(math.radians(10)), math.sin(math.radians(10))
TRANSFORMS = {
    "translation": np.array([[1, 0, 40], [0, 1, -25], [0, 0, 1]]),
    "rigid": np.array([[C, -S, 40], [S, C, -25], [0, 0, 1]]),
    "similarity": np.array([[1.2 * C, -1.2 * S, 40], [1.2 * S, 1.2 * C, -25], [0, 0, 1]]),
    "affine": np.array([[1.1, 0.1, 40], [-0.05, 0.9, -25], [0, 0, 1]]),
    "projective": np.array([[1.1, 0.1, 40], [-0.05, 0.9, -25], [1e-4, -5e-5, 1]]),
}


def corner_error(a: np.ndarray, b: np.ndarray) -> float:
    """Largest distance of the mapped image corners in pixels."""
    corners = Plane.corners((300, 400))
    return float(np.linalg.norm(Plane.map(a, corners) - Plane.map(b, corners), axis=1).max())


@pytest.mark.parametrize("method", ["ransac", "mlesac", "opencv"])
class TestHomographyEstimator:
    @pytest.fixture(autouse=True)
    def choose(self, settings: Settings, method: str) -> None:
        settings.verification.use_opencv = method == "opencv"
        if method != "opencv":
            settings.verification.method = method

    @staticmethod
    def points(
        truth: np.ndarray, count: int, wrong: int, seed: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Points whose partners have a noise of 0.2 pixels; the first ones are wrong."""
        random = np.random.default_rng(seed)
        source = random.uniform(0, 600, (count, 2))
        target = Plane.map(truth, source) + random.normal(0, 0.2, (count, 2))
        target[:wrong] = random.uniform(0, 600, (wrong, 2))
        return source, target

    def test_finds_the_model_despite_wrong_matches(self, settings: Settings) -> None:
        scene = KnownScene([0, 15], noise=0.3)
        link = scene.links[0]
        target, source = ImageMatcher.points(scene.images, link)
        wrong = len(source) * 2 // 5
        random = np.random.default_rng(9)
        target = np.array(target, np.float64)
        target[:wrong] = random.uniform(0, 1, (wrong, 2)) * (400, 300)
        failures = 0
        for seed in range(50):
            stream = RandomStream.for_pair(seed, 0, 1)
            found = HomographyEstimator.create(settings.verification).estimate(
                np.asarray(source, np.float64), target, stream
            )
            failures += (
                found is None
                or corner_error(found.matrix, link.homography) >= 3
                or found.inliers < (len(source) - wrong) * 0.9
            )
        assert failures == 0

    @pytest.mark.parametrize("kind", TRANSFORMS)
    def test_finds_all_types_of_transforms(self, settings: Settings, kind: str) -> None:
        settings.verification.max_distance = 2
        settings.verification.max_trials = 2000
        estimator = HomographyEstimator.create(settings.verification, kind)
        for seed in range(20):
            points = self.points(TRANSFORMS[kind], 200, 60, seed)
            found = estimator.estimate(*points, RandomStream(seed))
            assert found is not None
            assert corner_error(found.matrix, TRANSFORMS[kind]) < 1
            assert np.count_nonzero(found.is_inlier[60:]) > 130

    def test_rigid_keeps_the_scale(self, settings: Settings) -> None:
        """The points of the second image are 1% larger; the transform must not follow them."""
        settings.verification.max_distance = 2
        settings.verification.max_trials = 2000
        truth = TRANSFORMS["rigid"] * [[1.01, 1.01, 1]]
        estimator = HomographyEstimator.create(settings.verification, "rigid")
        for seed in range(20):
            found = estimator.estimate(*self.points(truth, 200, 0, seed), RandomStream(seed))
            assert found is not None
            turn = found.matrix[:2, :2]
            assert np.linalg.norm(turn.T @ turn - np.eye(2)) < 1e-12
            assert np.linalg.det(turn) > 0
            assert found.inliers < 150

    def test_many_points_do_not_stop_the_search(self, settings: Settings) -> None:
        """The chance of a good sample must not be rounded to 0 after a bad one."""
        points = self.points(TRANSFORMS["projective"], 50000, 15000, 3)
        estimator = HomographyEstimator.create(settings.verification)
        for seed in range(10):
            found = estimator.estimate(*points, RandomStream(seed))
            assert found is not None
            assert found.inliers > 34000

    def test_too_few_points(self, settings: Settings) -> None:
        for count in (0, 3):
            points = np.random.default_rng(1).random((2, count, 2))
            estimator = HomographyEstimator.create(settings.verification)
            assert estimator.estimate(*points, RandomStream(1)) is None
        # The same point many times must not stop the program
        for kind in TRANSFORMS:
            estimator = HomographyEstimator.create(settings.verification, kind)
            estimator.estimate(np.ones((10, 2)), np.ones((10, 2)), RandomStream(1))


class TestImageMatcher:
    def test_separates_two_panoramas(self, settings: Settings) -> None:
        scene = KnownScene([0, 15, 30, 150, 165], noise=0.3)
        pairs = ImagePair.all(5)
        for link in scene.links:
            pairs[ImagePair.number(link.i, link.j)].matches = link.matches
        # Random matches between the groups
        random = np.random.default_rng(2)
        counts = [len(scene.images[k].features) for k in (1, 3)]
        wrong = random.integers(0, counts, (40, 2)).astype(np.int32)
        pairs[ImagePair.number(1, 3)].matches = wrong

        matcher = ImageMatcher(settings.verification)
        result = matcher.match(scene.images, pairs, MessageLog())
        assert list(result.components) == [0, 0, 0, 1, 1]
        assert result.links
        for link in result.links:
            a, b = (
                scene.images[k].features.keypoints[link.matches[:, side]]
                for side, k in enumerate((link.i, link.j))
            )
            found = np.column_stack([b, np.ones(len(b))]) @ link.homography.T
            error = np.linalg.norm(found[:, :2] / found[:, 2:] - a, axis=1)
            assert np.sqrt(np.mean(error**2)) < 1
            # The narrow overlap of the other pairs does not determine the far corners
            if link.j == link.i + 1:
                assert corner_error(link.homography, scene.homography(link.i, link.j)) < 3
        with Runtime.limited(1):
            again = matcher.match(scene.images, pairs, MessageLog())
        assert len(again.links) == len(result.links)
        for a, b in zip(result.links, again.links, strict=True):
            assert np.array_equal(a.matches, b.matches)
            assert np.array_equal(a.homography, b.homography)

    def test_connected_components(self) -> None:
        links = [ImagePair(0, 3), ImagePair(2, 4), ImagePair(3, 5)]
        assert list(ImageMatcher.connected_components(links, 6)) == [0, 1, 2, 0, 2, 0]
