import copy

import numpy as np
import pytest

from autopanostitch.adjustment.bundle_adjuster import BundleAdjuster
from autopanostitch.images.image import ImagePair
from autopanostitch.rendering.camera import Panorama
from autopanostitch.settings.settings import Settings
from autopanostitch.straightening.straightener import Straightener
from autopanostitch.utils.algebra import Plane, Rotation
from autopanostitch.utils.kernels import Runtime
from autopanostitch.utils.message_log import MessageLog
from known_scene import KnownScene


class TestBundleAdjuster:
    ANGLES = (-30, -15, 0, 15, 30)

    @staticmethod
    def adjust(settings: Settings, scene: KnownScene) -> Panorama:
        components = [0] * len(scene.images)
        adjuster = BundleAdjuster.create(settings)
        panoramas = adjuster.adjust_all(scene.images, scene.links, components, MessageLog())
        assert len(panoramas) == 1
        return panoramas[0]

    @staticmethod
    def expect_true_cameras(
        panorama: Panorama, scene: KnownScene, focal_error: float, degrees: float
    ) -> None:
        assert not panorama.is_planar
        assert panorama.images == list(range(len(scene.cameras)))
        first, true_first = panorama.cameras[0].rotation, scene.cameras[0].rotation
        for found, truth in zip(panorama.cameras, scene.cameras, strict=True):
            assert found.focal == pytest.approx(truth.focal, rel=focal_error)
            # Rotations are known up to a common one
            turn = found.rotation @ first.T @ (truth.rotation @ true_first.T).T
            assert Rotation.angle(turn) < degrees

    def test_exact_points(self, settings: Settings) -> None:
        scene = KnownScene(self.ANGLES)
        self.expect_true_cameras(self.adjust(settings, scene), scene, 1e-4, 0.01)

    @pytest.mark.parametrize("one_direction", [False, True])
    @pytest.mark.parametrize("method", ["shumSzeliskiOneHPaper", "wConstraint"])
    def test_noisy_points(self, settings: Settings, one_direction: bool, method: str) -> None:
        settings.adjustment.one_direction = one_direction
        settings.adjustment.focal_method = method
        scene = KnownScene(self.ANGLES, noise=0.5)
        self.expect_true_cameras(self.adjust(settings, scene), scene, 0.01, 0.2)

    def test_full_turn(self, settings: Settings) -> None:
        scene = KnownScene(range(0, 360, 20), noise=0.3)
        self.expect_true_cameras(self.adjust(settings, scene), scene, 0.01, 0.3)

    def test_threads_do_not_change_the_cameras(self, settings: Settings) -> None:
        scene = KnownScene(self.ANGLES, noise=0.5)
        many = self.adjust(settings, scene)
        with Runtime.limited(1):
            one = self.adjust(settings, scene)
        for a, b in zip(many.cameras, one.cameras, strict=True):
            assert np.array_equal(a.intrinsics, b.intrinsics)
            assert np.array_equal(a.rotation, b.rotation)


class TestFlatScenes:
    """Every motion has to be recovered."""

    @staticmethod
    def motion(name: str, t: int) -> np.ndarray:
        """From image t to the first one."""
        result = np.eye(3)
        result[:2, 2] = 120 * t, 8 * t
        if name == "translation":
            return result
        c, s = np.cos(0.04 * t) * (1 + 0.02 * t), np.sin(0.04 * t) * (1 + 0.02 * t)
        result[:2, :2] = [[c, -s], [s, c]]
        if name == "planar":
            return result
        result[0, 1] += 0.05 * t
        result[1, 1] *= 1 + 0.03 * t
        if name == "planarPerspective":
            result[2, :2] = 5e-5 * t, -4e-5 * t
        return result

    @pytest.mark.parametrize("name", ["translation", "planar", "planarSkew", "planarPerspective"])
    def test_finds_the_motion(self, settings: Settings, name: str) -> None:
        count = 4
        random = np.random.default_rng(3)
        scene = KnownScene(range(count))  # only for the images
        points = random.uniform((-50, -50), (850, 400), (2500, 2))
        seen = np.full((count, len(points)), -1)
        for k, image in enumerate(scene.images):
            at = Plane.map(np.linalg.inv(self.motion(name, k)), points)
            shown = np.flatnonzero(((at >= 0) & (at <= (399, 299))).all(axis=1))
            seen[k, shown] = np.arange(len(shown))
            noise = random.normal(0, 0.3, (len(shown), 2))
            image.features.keypoints = (at[shown] + noise).astype(np.float32)
        scene.links = []
        for pair in ImagePair.all(count):
            common = (seen[pair.i] >= 0) & (seen[pair.j] >= 0)
            if np.count_nonzero(common) >= 20:
                matches = np.column_stack([seen[pair.i, common], seen[pair.j, common]])
                pair.matches = matches.astype(np.int32)
                pair.homography = np.linalg.solve(
                    self.motion(name, pair.i), self.motion(name, pair.j)
                )
                scene.links.append(pair)

        settings.panorama.camera_motion = name
        panorama = TestBundleAdjuster.adjust(settings, scene)
        assert panorama.cameras[0].flat_motion == name
        corners = Plane.corners((300, 400))
        for k, camera in enumerate(panorama.cameras):
            truth = np.linalg.solve(self.motion(name, panorama.reference), self.motion(name, k))
            error = Plane.map(camera.plane_homography, corners) - Plane.map(truth, corners)
            assert np.linalg.norm(error, axis=1).max() < 1.5


class TestStraightener:
    def test_levels_a_tilted_panorama(self, settings: Settings) -> None:
        scene = KnownScene(TestBundleAdjuster.ANGLES)
        tilt = Rotation.from_vector(np.array([0.15, 0, 0.2]))
        cameras = [camera.with_focal(500, camera.rotation @ tilt) for camera in scene.cameras]
        panorama = Panorama(0, list(range(5)), cameras, 2)
        settings.straightening.enabled = False
        same = copy.deepcopy(panorama)
        Straightener(settings.straightening).straighten([same], MessageLog())
        assert np.array_equal(same.cameras[0].rotation, cameras[0].rotation)

        settings.straightening.enabled = True
        Straightener(settings.straightening).straighten([panorama], MessageLog())
        for camera in panorama.cameras:
            assert camera.rotation[0, 1] == pytest.approx(0, abs=1e-6)
            assert camera.rotation[1, 1] > 0.9
