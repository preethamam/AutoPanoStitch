from pathlib import Path

import numpy as np
import pytest

from autopanostitch import SetRunner, Settings, SettingsError, Stitcher
from autopanostitch.stitching.command_line import CommandLine
from autopanostitch.stitching.synthetic_scene import SyntheticScene


class TestStitcher:
    """The whole program on photos of a known picture."""

    SIZE = (480, 640)

    @pytest.fixture(scope="class")
    @classmethod
    def scene(cls) -> SyntheticScene:
        return SyntheticScene(seed=7)

    @pytest.fixture
    def settings(self, tmp_path: Path) -> Settings:
        settings = Settings()
        settings.files.save_folder = str(tmp_path / "results")
        settings.output.format = "png"
        return settings

    def flat_photos(self, scene: SyntheticScene, steps: list[int]) -> list[np.ndarray]:
        return [
            scene.flat_photo(np.array([[1, 0, 300 + step], [0, 1, 500], [0, 0, 1]]), self.SIZE)
            for step in steps
        ]

    def test_rotating_camera(
        self, scene: SyntheticScene, settings: Settings, tmp_path: Path
    ) -> None:
        cameras = SyntheticScene.cameras([-24, -12, 0, 12, 24], 900, self.SIZE)
        folder = SyntheticScene.save([scene.photo(c) for c in cameras], tmp_path / "Rotating")
        (result,) = Stitcher(settings).stitch(folder)
        assert result.panorama.images == [0, 1, 2, 3, 4]
        assert not result.panorama.is_planar
        for camera in result.panorama.cameras:
            assert camera.focal == pytest.approx(900, rel=0.03)
        assert len(list((tmp_path / "results").glob("*.png"))) == 2

    def test_flat_scan(self, scene: SyntheticScene, settings: Settings, tmp_path: Path) -> None:
        photos = self.flat_photos(scene, [0, 250, 500, 750])
        folder = SyntheticScene.save(photos, tmp_path / "Flat")
        settings.panorama.camera_motion = "planar"
        (result,) = Stitcher(settings).stitch(folder)
        assert result.panorama.is_planar
        picture = result.pictures[0].panorama
        assert picture.shape[0] == pytest.approx(480, abs=3)
        assert picture.shape[1] == pytest.approx(640 + 750, abs=3)
        truth = scene.texture[520:960, 320:1670].astype(int)
        assert np.abs(picture[20:460, 20:1370] - truth).mean() < 5

    @pytest.mark.parametrize("at_once", ["1", "2"])
    def test_one_bad_set_does_not_stop_the_others(
        self, scene: SyntheticScene, settings: Settings, tmp_path: Path, at_once: str
    ) -> None:
        good = SyntheticScene.save(self.flat_photos(scene, [0, 200]), tmp_path / "sets" / "Good")
        bad = tmp_path / "sets" / "Bad"
        bad.mkdir()
        (bad / "01.jpg").write_text("not an image")
        settings.parallel.image_sets = at_once
        messages: list[str] = []
        failed = SetRunner(Stitcher(settings, messages.append)).run([bad, good])
        assert failed == [1]
        assert len(list((tmp_path / "results").glob("*.png"))) == 2
        log = (tmp_path / "results" / "log.txt").read_text(encoding="utf-8")
        assert log == "".join(messages)
        assert "image set 1 (Bad) failed" in log

    def test_single_large_set(self, scene: SyntheticScene, settings: Settings) -> None:
        """Its search runs in processes of its own."""
        photos = [scene.photo(camera) for camera in SyntheticScene.cameras([-24, 0, 24])]
        folder = SyntheticScene.save(photos, Path(settings.files.save_folder).parent / "large")
        settings.parallel.large_set = 2
        settings.parallel.image_sets = "2"
        assert SetRunner(Stitcher(settings)).run([folder]) == []
        assert list(Path(settings.files.save_folder).rglob("*.png"))

    def test_saving_needs_a_folder(self) -> None:
        with pytest.raises(SettingsError, match="saveFolder"):
            Stitcher(Settings())


class TestCommandLine:
    def test_numbers(self) -> None:
        assert CommandLine.parse_numbers("1,5,8-10", 10) == [1, 5, 8, 9, 10]
        for text in ("0", "11", "3-2", "a", "1,,2", "1-"):
            with pytest.raises(SettingsError):
                CommandLine.parse_numbers(text, 10)

    def test_lists_the_sets(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        for name in ("b", "a", "C"):
            (tmp_path / name).mkdir()
        assert CommandLine.run(["--files.imageFolder", str(tmp_path), "--list"]) == 0
        assert capsys.readouterr().out.split() == ["1", "C", "2", "a", "3", "b"]

    def test_help_and_missing_folder(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert CommandLine.run(["--help"]) == 0
        assert "Usage" in capsys.readouterr().out
        with pytest.raises(SettingsError, match="imageFolder"):
            CommandLine.run([])
