import copy

import numpy as np
import pytest

from autopanostitch.adjustment.bundle_adjuster import BundleAdjuster
from autopanostitch.adjustment.camera_optimizer import AdjustmentReport, CameraOptimizer
from autopanostitch.adjustment.homography_optimizer import FlatFit, HomographyOptimizer
from autopanostitch.adjustment.motion_model import MotionModel
from autopanostitch.images.image import ImagePair
from autopanostitch.rendering.camera import Camera, Panorama
from autopanostitch.settings.settings import Settings
from autopanostitch.straightening.straightener import Straightener
from autopanostitch.utils.algebra import Plane, Rotation
from autopanostitch.utils.kernels import Runtime
from autopanostitch.utils.message_log import MessageLog
from autopanostitch.utils.sparse_cholesky import BlockLayout, SparseKernels
from grid_scene import GridScene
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


class TestSparseKernels:
    """The sparse solver has to find the solution of the full matrix."""

    @staticmethod
    def system(images: int) -> tuple[np.ndarray, BlockLayout, np.ndarray, np.ndarray]:
        """Random links; image 2 has one parameter, image 5 none and the others four."""
        random = np.random.default_rng(11)
        pairs = np.array([(i, i + 1) for i in range(images - 1)])
        pairs = np.vstack([pairs, random.integers(0, images, (images, 2))])
        pairs = pairs[pairs[:, 0] != pairs[:, 1]]
        width = np.full(images, 4)
        width[2], width[5] = 1, 0
        first = np.where(width > 0, np.cumsum(width) - width, -1)
        layout = BlockLayout.create(pairs, first, width)
        full = np.zeros((width.sum(), width.sum()))
        values = np.zeros(layout.panels[-1])
        for i, j in pairs:
            if width[i] == 0 or width[j] == 0:
                continue
            half = random.normal(size=(width[i] + width[j], 9))
            block = half @ half.T
            at = np.concatenate([first[k] + np.arange(width[k]) for k in (i, j)])
            full[np.ix_(at, at)] += block
            for a, at_a in ((i, 0), (j, width[i])):
                for b, at_b in ((i, 0), (j, width[i])):
                    SparseKernels.add(values, layout, a, b, block, at_a, at_b)
        return full, layout, values, random.normal(size=len(full))

    @pytest.mark.parametrize("images", [7, 60])
    def test_solves_like_a_full_matrix(self, images: int) -> None:
        full, layout, values, right = self.system(images)
        damping = np.linspace(0.1, 1, len(right))
        expected = np.linalg.solve(full + np.diag(damping), right)
        assert SparseKernels.solve(values, layout, damping, right)
        assert np.allclose(right, expected, rtol=1e-10, atol=1e-12)

    def test_refuses_a_matrix_that_is_not_positive_definite(self) -> None:
        full, layout, values, right = self.system(20)
        assert not SparseKernels.solve(values, layout, np.full(len(full), -1e3), right)

    def test_stores_few_blocks(self) -> None:
        scene = GridScene("planarPerspective", 40, 26)
        pairs = np.array([(link.i, link.j) for link in scene.links])
        layout = BlockLayout.create(pairs, 8 * np.arange(1040), np.full(1040, 8))
        assert layout.panels[-1] < 0.05 * (8 * 1040) ** 2


class TestCameraMotions:
    """Every camera motion has to work with full and with sparse normal equations."""

    MOTIONS = ("rotating", *GridScene.FLAT_MOTIONS)
    #: Limits that make all normal equations full or sparse.
    FULL, SPARSE = 10**9, 1

    @staticmethod
    def adjust_cameras(
        settings: Settings, scene: GridScene, sparse_from: int | None = None
    ) -> tuple[list[Camera], AdjustmentReport]:
        cameras = scene.wrong_cameras()
        optimizer = CameraOptimizer(scene.links, settings.adjustment, sparse_from)
        report = optimizer.refine(cameras, np.ones(len(cameras), np.bool_), 0, 50)
        return cameras, report

    @staticmethod
    def adjust_homographies(
        settings: Settings,
        scene: GridScene,
        motion: str,
        sparse_from: int | None = None,
    ) -> FlatFit:
        model = MotionModel.simpler_than(motion, True)[0]
        optimizer = HomographyOptimizer(model, settings.adjustment, sparse_from)
        return optimizer.refine(scene.links, scene.sizes, 0, scene.wrong_homographies())

    @staticmethod
    def expect_equal(found: list[Camera], expected: list[Camera], tolerance: float) -> None:
        for a, b in zip(found, expected, strict=True):
            assert a.flat_motion == b.flat_motion
            assert a.focal == pytest.approx(b.focal, rel=tolerance)
            assert np.allclose(a.rotation, b.rotation, atol=tolerance)
            corners = Plane.corners(GridScene.SIZE)
            distance = Plane.map(a.plane_homography, corners) - Plane.map(
                b.plane_homography, corners
            )
            assert np.abs(distance).max() < 1e3 * tolerance

    @staticmethod
    def expect_true(cameras: list[Camera], scene: GridScene, focal: float, turn: float) -> None:
        for found, truth in zip(cameras, scene.cameras, strict=True):
            assert found.focal == pytest.approx(truth.focal, rel=focal)
            relative = found.rotation @ cameras[0].rotation.T
            expected = truth.rotation @ scene.cameras[0].rotation.T
            assert np.allclose(relative, expected, atol=turn)

    @pytest.mark.parametrize("one_direction", [False, True])
    def test_sparse_cameras_equal_full_ones(self, settings: Settings, one_direction: bool) -> None:
        settings.adjustment.one_direction = one_direction
        scene = GridScene("rotating", 8, 5, noise=0.3)
        full, full_report = self.adjust_cameras(settings, scene, 41)
        sparse, sparse_report = self.adjust_cameras(settings, scene, 40)
        assert sparse_report.iterations == full_report.iterations
        assert sparse_report.rmse == pytest.approx(full_report.rmse, rel=1e-9)
        self.expect_equal(sparse, full, 1e-8)
        self.expect_true(full, scene, 0.01, 0.01)

    @pytest.mark.parametrize("motion", GridScene.FLAT_MOTIONS)
    def test_sparse_homographies_equal_full_ones(self, settings: Settings, motion: str) -> None:
        scene = GridScene(motion, 8, 5, noise=0.3)
        full = self.adjust_homographies(settings, scene, motion, 41)
        sparse = self.adjust_homographies(settings, scene, motion, 40)
        assert sparse.iterations == full.iterations
        assert sparse.rmse == pytest.approx(full.rmse, rel=1e-9)
        corners = Plane.corners(scene.SIZE)
        for a, b in zip(sparse.to_seed, full.to_seed, strict=True):
            assert np.allclose(Plane.map(a, corners), Plane.map(b, corners), atol=1e-5)
        assert scene.neighbor_error(full.to_seed, scene.to_first) < 2

    @pytest.mark.parametrize("is_detected", [False, True])
    @pytest.mark.parametrize("motion", MOTIONS)
    def test_whole_adjustment(
        self, settings: Settings, motion: str, is_detected: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The image number passes the usual limit, so the images start with full equations."""
        settings.panorama.camera_motion = "auto" if is_detected else motion
        scene = GridScene(motion, 16, 8, noise=0.3)
        adjuster = BundleAdjuster.create(settings)
        found = {}
        for limit in (self.FULL, self.SPARSE, SparseKernels.SPARSE_FROM):
            monkeypatch.setattr(SparseKernels, "SPARSE_FROM", limit)
            found[limit] = adjuster.adjust(scene.links, scene.sizes, MessageLog())[0]
        full = found[self.FULL]
        for cameras in found.values():
            self.expect_equal(cameras, full, 1e-6)
        assert full[0].flat_motion == ("" if motion == "rotating" else motion)
        if motion == "rotating":
            self.expect_true(full, scene, 0.01, 0.01)
        else:
            homographies = [camera.plane_homography for camera in full]
            assert scene.neighbor_error(homographies, scene.to_first) < 2

    def test_finds_many_cameras(self, settings: Settings) -> None:
        scene = GridScene.large("rotating")
        self.expect_true(self.adjust_cameras(settings, scene)[0], scene, 1e-4, 1e-4)

    @pytest.mark.parametrize("motion", GridScene.FLAT_MOTIONS)
    def test_finds_many_homographies(self, settings: Settings, motion: str) -> None:
        scene = GridScene.large(motion, noise=0.01)
        fit = self.adjust_homographies(settings, scene, motion)
        assert fit.images == len(scene.sizes)
        assert scene.neighbor_error(fit.to_seed, scene.to_first) < 0.1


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
