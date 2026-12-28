import math
from pathlib import Path

import pytest

from autopanostitch.settings.settings import Settings, SettingsError


class TestSettings:
    @staticmethod
    def write(folder: Path, text: str) -> Path:
        file = folder / "settings.yaml"
        file.write_text(text, encoding="utf-8")
        return file

    @pytest.mark.parametrize(
        ("name", "value"),
        [
            ("matching.method", "fast"),
            ("features.detector", "sfit"),
            ("features.detector", "vl_SIFT"),
            ("panorama.projection", "flat"),
            ("panorama.cameraMotion", "walking"),
            ("blending.method", "blur"),
            ("output.format", "gif"),
            ("matching.maxRatio", "2"),
            ("matching.maxRatio", "0"),
            ("matching.maxRatio", "0.5x"),
            ("images.maxHeight", "-1"),
            ("parallel.imageSets", "1.5"),
            ("matching.k", "1"),
            ("matching.pairwise", "yes"),
            ("straightening.upAngles", "1,2"),
            ("verification.confidence", "100"),
        ],
    )
    def test_wrong_value_names_the_setting(self, settings: Settings, name: str, value: str) -> None:
        with pytest.raises(SettingsError, match=name.partition(".")[2]):
            settings.set(name, value)

    @pytest.mark.parametrize("value", [1.5, math.nan, "a", None, True])
    def test_wrong_value_keeps_the_old_one(self, settings: Settings, value: object) -> None:
        settings.matching.max_ratio = 0.7
        with pytest.raises(SettingsError):
            settings.matching.max_ratio = value  # type: ignore[assignment]
        assert settings.matching.max_ratio == 0.7

    def test_error_lists_the_allowed_values(self, settings: Settings) -> None:
        with pytest.raises(SettingsError, match="jpg, png, tif"):
            settings.set("output.format", "gif")
        with pytest.raises(SettingsError, match=r"\(0, 1\]"):
            settings.set("matching.maxRatio", "2")

    def test_case_does_not_matter(self, settings: Settings) -> None:
        settings.set("matching.method", "EXHAUSTIVE")
        settings.set("panorama.projection", "PLANAR, transversevedutismo")
        assert settings.matching.method == "Exhaustive"
        assert settings.panorama.projection == ("planar", "transverseVedutismo")

    def test_unknown_key_is_an_error(self, settings: Settings, tmp_path: Path) -> None:
        for name in ("matching.maxRatoi", "macthing.maxRatio"):
            with pytest.raises(SettingsError):
                settings.set(name, "0.5")
        with pytest.raises(SettingsError):
            settings.load(self.write(tmp_path, "matching:\n  maxRatoi: 0.5\n"))

    def test_file_then_arguments(self, settings: Settings, tmp_path: Path) -> None:
        text = (
            "matching:\n  maxRatio: 0.7\n  k: 4\n"
            "panorama:\n  projection: [planar, spherical]\n  maxWidth: .inf\n"
        )
        settings.load(self.write(tmp_path, text))
        settings.apply_arguments(["--matching.k", "5", "--output.save=false"])
        assert settings.matching.max_ratio == 0.7
        assert settings.matching.k == 5
        assert not settings.output.save
        assert settings.panorama.projection == ("planar", "spherical")
        assert math.isinf(settings.panorama.max_width)

    def test_wrong_file_changes_nothing(self, settings: Settings, tmp_path: Path) -> None:
        with pytest.raises(SettingsError):
            settings.load(self.write(tmp_path, "matching:\n  k: 4\n  maxRatio: 7\n"))
        assert settings.matching.k == 10

    def test_relative_folders_start_at_the_file(self, settings: Settings, tmp_path: Path) -> None:
        text = 'files:\n  imageFolder: sub/../images\n  saveFolder: ""\n'
        settings.load(self.write(tmp_path, text))
        assert Path(settings.files.image_folder) == tmp_path / "images"
        assert settings.files.save_folder == ""

    def test_inputs_file_is_complete(self, settings: Settings, inputs_file: Path) -> None:
        """inputs.yaml lists every setting; the values are those of the user."""
        settings.load(inputs_file)
        text = inputs_file.read_text(encoding="utf-8")
        for group in settings.groups():
            _, start, rest = text.partition(f"\n{group.name}:\n")
            assert start, group.name
            section = "\n" + rest.partition("\n\n")[0]
            for key in group.settings():
                assert f"\n  {key}:" in section, f"{group.name}.{key}"
