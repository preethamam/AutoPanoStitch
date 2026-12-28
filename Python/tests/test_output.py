from pathlib import Path

import numpy as np
import pytest

from autopanostitch.gpu.device_pool import DevicePool
from autopanostitch.images.image_file import ImageFile
from autopanostitch.output.image_writer import ImageWriter
from autopanostitch.output.match_viewer import MatchViewer
from autopanostitch.output.panorama_annotator import PanoramaAnnotator
from autopanostitch.output.panorama_cropper import PanoramaCropper
from autopanostitch.output.panorama_writer import PanoramaWriter
from autopanostitch.rendering.canvas import Box
from autopanostitch.rendering.panorama_renderer import PanoramaRenderer, RenderedPanorama
from autopanostitch.rendering.pixel_kernels import PixelKernels
from autopanostitch.rendering.projection import RenderOptions
from autopanostitch.settings.settings import Settings
from autopanostitch.utils.message_log import MessageLog
from known_scene import KnownScene


class TestImageWriter:
    @pytest.mark.parametrize("name", ["a.png", "a.tif", "a.jpg"])
    @pytest.mark.parametrize("size", [(1310, 903), (1, 1), (9, 40), (17, 16)])
    def test_files_keep_the_pixels(self, tmp_path: Path, name: str, size: tuple[int, int]) -> None:
        image = KnownScene.spots(size, 1)
        file = tmp_path / f"Bild ü {name}"
        ImageWriter(95).write(image, file)
        found = ImageFile(file).read()
        assert found.shape == image.shape
        if file.suffix == ".jpg":
            assert np.abs(found.astype(int) - image).max() <= 40
        else:
            assert np.array_equal(found, image)


class TestPanoramaCropper:
    def test_crops_the_largest_rectangle(self, settings: Settings) -> None:
        picture = np.zeros((100, 200, 3), np.uint8)
        picture[10:80, 20:180] = 100
        picture[80:96, 20:61] = 100
        picture[30:36, 90:96] = 0  # black inside of an image is not background
        cropper = PanoramaCropper(settings.output, is_white=False)
        assert cropper.find(picture) == Box(10, 79, 20, 179)
        cropped = cropper.crop(picture)
        assert cropped is not None
        assert cropped.shape == (70, 160, 3)
        assert cropper.crop(np.zeros((50, 50, 3), np.uint8)) is None
        white = PanoramaCropper(settings.output, is_white=True)
        assert white.find(255 - picture) == Box(10, 79, 20, 179)


class TestPanoramaWriter:
    @staticmethod
    def render(
        scene: KnownScene, resolution: float, projection: str, reference: int = 2
    ) -> RenderedPanorama:
        pixels = [image.pixels for image in scene.images]
        renderer = PanoramaRenderer(RenderOptions(resolution), DevicePool(0))
        return renderer.render(pixels, scene.cameras, reference, projection, MessageLog())

    def test_makes_all_copies(self, settings: Settings, tmp_path: Path) -> None:
        panorama = self.render(KnownScene([-30, -15, 0, 15, 30]), 500, "cylindrical")
        settings.files.save_folder = str(tmp_path / "new")
        settings.output.crop = True
        settings.output.format = "png"
        writer = PanoramaWriter(settings)
        pictures = writer.finish(panorama, MessageLog())
        assert pictures.annotated is not None
        assert pictures.cropped is not None
        changed = (pictures.annotated != pictures.panorama).any(axis=2).mean()
        assert 0.01 < changed < 0.3
        assert pictures.cropped.shape[0] < pictures.panorama.shape[0]
        files = writer.save(pictures, "_rotating_1_1_Set", MessageLog())
        assert {file.name for file in files} == {
            "cylindrical_rotating_1_1_Set.png",
            "cylindrical_annotated_rotating_1_1_Set.png",
            "cylindrical_cropped_rotating_1_1_Set.png",
        }
        assert all(file.is_file() for file in files)
        file = tmp_path / "new" / "cylindrical_cropped_rotating_1_1_Set.png"
        assert np.array_equal(ImageFile(file).read(), pictures.cropped)

    @pytest.mark.parametrize("resolution", [300, 2400])
    def test_outlines_grow_with_the_panorama(self, resolution: float) -> None:
        panorama = self.render(KnownScene([-30, -15, 0, 15, 30]), resolution, "cylindrical")
        annotator = PanoramaAnnotator(shows_outlines=True, shows_numbers=False)
        annotated = annotator.annotate(panorama)
        height, width = annotated.shape[:2]
        # The middle row starts with the left edge of an image
        is_line = (annotated[height // 2] == PanoramaAnnotator.bright_colors(5)[0]).all(axis=1)
        expected = round(2 * max(1.0, (height * width) ** 0.5 / 1100))
        assert int(np.argmin(is_line)) == expected


@pytest.mark.parametrize("angles", [(0, 25), (0, 60, 120, 180, 240, 300)], ids=["gap", "turn"])
@pytest.mark.parametrize(
    "projection",
    [
        "spherical",
        "cylindrical",
        "stereographic",
        "fisheye",
        "orthographic",
        "transverseCylindrical",
    ],
)
class TestOutlines:
    LINE_WIDTH = 2  # of small images

    def test_follow_the_border_pixels(self, angles: tuple[float, ...], projection: str) -> None:
        """Compare with a direct search around every pixel."""
        scene = KnownScene(angles, 110, (90, 120))
        panorama = TestPanoramaWriter.render(scene, 60, projection, 0)
        annotator = PanoramaAnnotator(shows_outlines=True, shows_numbers=False)
        annotated = annotator.annotate(panorama)
        reach = self.LINE_WIDTH
        height, width = annotated.shape[:2]
        x = panorama.left + np.arange(-reach, width + reach)
        y = panorama.top + np.arange(-reach, height + reach)
        expected = panorama.picture.copy()
        for image, color in enumerate(PanoramaAnnotator.bright_colors(len(angles))):
            rays, frame = panorama.canvas.rays(image, x, y), panorama.canvas.frame(image)
            is_inside = PixelKernels.cover(rays, frame, len(y), len(x))
            near_outside = np.zeros((height, width), np.bool_)
            for dy in range(-reach, reach + 1):
                for dx in range(-reach, reach + 1):
                    if dx * dx + dy * dy <= reach * reach:
                        rows = slice(reach + dy, reach + dy + height)
                        columns = slice(reach + dx, reach + dx + width)
                        near_outside |= ~is_inside[rows, columns]
            expected[near_outside & is_inside[reach:-reach, reach:-reach]] = color
        assert not np.array_equal(annotated, panorama.picture)
        assert np.array_equal(annotated, expected)


class TestMatchViewer:
    def test_draws_links(self) -> None:
        scene = KnownScene([0, 15, 30])
        link = scene.links[0]
        picture = MatchViewer.draw_matches(*scene.images[:2], link.matches)
        assert picture.shape == (300, 800, 3)
        assert MatchViewer.draw_table(scene.links, 3).any()
        assert MatchViewer.draw_graph(scene.links, 3).shape == (1000, 1000, 3)
