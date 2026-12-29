from pathlib import Path

import numpy as np
import pytest

from autopanostitch.features.feature_detector import FeatureDetector
from autopanostitch.gpu.device_pool import DevicePool
from autopanostitch.images.image_file import ExifReader, ImageFile, ImageFileError
from autopanostitch.images.image_resizer import ImageResizer
from autopanostitch.images.image_set import ImageSet
from autopanostitch.images.image_source import ImageSource
from autopanostitch.settings.settings import Settings
from autopanostitch.utils.kernels import Runtime


class TestImageResizer:
    def test_keeps_the_shape(self) -> None:
        image = np.zeros((1000, 3000, 3), np.uint8)
        assert ImageResizer.reduce_to_limits(image, 800, 1200).shape == (400, 1200, 3)
        assert ImageResizer.reduce_to_limits(image, 5000, 5000) is image

    def test_keeps_the_positions(self) -> None:
        """The brightness is the position, so that a shifted result shows up."""
        image = np.broadcast_to(np.arange(251, dtype=np.uint8)[None, :, None], (203, 251, 1)).copy()
        reduced = ImageResizer.resize_to(image, 71, 88)
        x = np.arange(4, 84)
        assert reduced.shape == (71, 88, 1)
        assert np.abs(reduced[30, x, 0] - ((x + 0.5) * 251 / 88 - 0.5)).max() <= 1

    def test_keeps_a_flat_color(self) -> None:
        image = np.full((501, 333, 3), 137, np.uint8)
        assert (ImageResizer.resize_to(image, 186, 124) == 137).all()
        assert np.allclose(ImageResizer.reduce_smoothly(image, 40, 50), 137 / 255, atol=1e-6)


class TestImageFile:
    @pytest.mark.parametrize(
        ("orientation", "first_row"),
        [
            (1, [0, 1, 2]), (2, [2, 1, 0]), (3, [12, 11, 10]), (4, [10, 11, 12]),
            (5, [0, 10]), (6, [10, 0]), (7, [12, 2]), (8, [2, 12]),
        ],
    )  # fmt: skip
    def test_orientation_turns_the_image(self, orientation: int, first_row: list[int]) -> None:
        image = np.array([[0, 1, 2], [10, 11, 12]], np.uint8)[..., None]
        assert ImageFile.upright(image, orientation)[0, :, 0].tolist() == first_row

    def test_damaged_exif_is_ignored(self) -> None:
        block = b"Exif\0\0MM\0*\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01\0\x06\0\0"
        data = b"\xff\xd8\xff\xe1" + (len(block) + 2).to_bytes(2, "big") + block
        assert ExifReader.jpeg_orientation(data) == 6
        for size in range(len(data)):
            assert ExifReader.jpeg_orientation(data[:size]) == 1, size

    def test_damaged_file_names_the_file(self, tmp_path: Path) -> None:
        file = tmp_path / "damaged.png"
        file.write_bytes(b"\x89PNG\r\n\x1a\n and nothing else")
        with pytest.raises(ImageFileError, match=r"damaged\.png"):
            ImageFile(file).read()


class TestImageSet:
    def test_keeps_originals_only_if_needed(self, settings: Settings, church: Path) -> None:
        settings.images.max_height = 200
        reduced = ImageSet.load(church, settings)
        assert len(reduced) == 3
        for image in reduced:
            assert image.pixels.shape[0] <= 200
            assert image.original is None
            assert len(image.features) > 0
        settings.panorama.full_size = True
        original = ImageSet.load(church, settings)[0].original
        assert original is not None
        assert original.shape[0] > 200

    def test_threads_do_not_change_the_result(self, settings: Settings, church: Path) -> None:
        many = ImageSet.load(church, settings)
        with Runtime.limited(1):
            one = ImageSet.load(church, settings)
        for a, b in zip(many, one, strict=True):
            assert np.array_equal(a.pixels, b.pixels)
            assert np.array_equal(a.features.descriptors, b.features.descriptors)


class TestFeatureDetector:
    @pytest.mark.parametrize("name", ["SIFT", "HARRIS", "FAST", "BRISK", "ORB", "KAZE"])
    def test_one_descriptor_per_position(self, settings: Settings, church: Path, name: str) -> None:
        settings.features.detector = name
        detector = FeatureDetector.create(settings.features)
        image = ImageSource.open(church).image(0).read()
        features = detector.extract(ImageResizer.reduce_to_limits(image, 800, 800))
        assert len(features.keypoints) > 10
        assert len(features.keypoints) == len(features.descriptors)
        # An image without any structure, or of a single pixel, has no features but no error
        assert len(detector.extract(np.zeros((300, 300, 3), np.uint8))) == 0
        assert len(detector.extract(np.zeros((1, 1, 3), np.uint8))) == 0

    def test_surf_is_not_part_of_the_packages(self, settings: Settings) -> None:
        """The packages of OpenCV leave SURF out; the message has to say so."""
        settings.features.detector = "SURF"
        detector = FeatureDetector.create(settings.features)
        with pytest.raises(RuntimeError, match="SURF"):
            detector.extract(np.zeros((300, 300, 3), np.uint8))


class TestDevicePool:
    def test_limits_the_number_of_gpus(self) -> None:
        assert len(DevicePool(0)) == 0
        assert len(DevicePool(1)) <= 1
        assert all(device.total_memory > 0 for device in DevicePool(100).devices)
