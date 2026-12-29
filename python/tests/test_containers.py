"""Image sets in HDF5 and Arrow files, and 16-bit images."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pytest

from autopanostitch.images.image_file import BitDepth, ImageFile, ImageFileError
from autopanostitch.images.image_set import ImageSet
from autopanostitch.images.image_source import ArrowSource, Hdf5Source, ImageSource
from autopanostitch.images.tone_range import ToneRange
from autopanostitch.settings.settings import Settings, SettingsError
from autopanostitch.stitching.command_line import CommandLine

Files = dict[str, bytes]


class Containers:
    """Writes containers with the layouts that the program reads."""

    @staticmethod
    def hdf5(folder: Path, files: Files) -> None:
        h5py = pytest.importorskip("h5py")
        folder.mkdir(parents=True, exist_ok=True)
        with h5py.File(folder / "images.h5", "w") as file:
            data = np.frombuffer(b"".join(files.values()), np.uint8)
            file.create_dataset("data", data=data, chunks=(4096,), fletcher32=True)
            sizes = [len(content) for content in files.values()]
            file["offsets"] = np.cumsum([0, *sizes], dtype=np.int64)
            file.create_dataset("names", data=list(files), dtype=h5py.string_dtype())

    @staticmethod
    def arrow_stream(folder: Path, files: Files) -> None:
        """Two parts, as the library of Hugging Face saves a data set."""
        pyarrow = pytest.importorskip("pyarrow")
        (folder / "train").mkdir(parents=True)
        rows = [{"bytes": content, "path": name} for name, content in files.items()]
        half = len(rows) // 2
        for part, some in enumerate([rows[:half], rows[half:]]):
            table = pyarrow.table(
                {
                    "label": list(range(len(some))),
                    "tags": [["a", "b"]] * len(some),
                    "class": pyarrow.array(["x"] * len(some)).dictionary_encode(),
                    "image": some,
                    "after": [1.5] * len(some),
                }
            )
            path = folder / "train" / f"data-{part:05d}-of-00002.arrow"
            with pyarrow.ipc.new_stream(str(path), table.schema) as writer:
                writer.write_table(table, max_chunksize=1)
        (folder / "train" / "cache-1.arrow").write_bytes(b"not for us")

    @staticmethod
    def arrow_file(folder: Path, files: Files) -> None:
        pyarrow = pytest.importorskip("pyarrow")
        folder.mkdir(parents=True)
        rows = [{"bytes": content, "path": f"/photos/{name}"} for name, content in files.items()]
        table = pyarrow.table({"image": rows})
        with pyarrow.ipc.new_file(str(folder / "images.arrow"), table.schema) as writer:
            writer.write_table(table)


WRITERS = [Containers.hdf5, Containers.arrow_stream, Containers.arrow_file]


@pytest.fixture
def photos(church: Path) -> Files:
    """The photos in an order that is not that of their names."""
    files = {path.name: path.read_bytes() for path in church.glob("*.jpg")}
    return dict(sorted(files.items(), reverse=True))


class TestImageSource:
    @pytest.mark.parametrize("write", WRITERS)
    def test_gives_the_same_as_loose_images(
        self,
        settings: Settings,
        church: Path,
        photos: Files,
        tmp_path: Path,
        write: Callable[[Path, Files], None],
    ) -> None:
        write(tmp_path / "set", photos)
        assert ImageSource.count(tmp_path / "set") == 3
        loose = ImageSet.load(church, settings)
        contained = ImageSet.load(tmp_path / "set", settings)
        for a, b in zip(loose, contained, strict=True):
            assert a.name == b.name
            assert np.array_equal(a.pixels, b.pixels)
            assert np.array_equal(a.features.keypoints, b.features.keypoints)
            assert np.array_equal(a.features.descriptors, b.features.descriptors)

    @pytest.mark.parametrize("write", WRITERS)
    def test_reads_the_start_only(
        self, photos: Files, tmp_path: Path, write: Callable[[Path, Files], None]
    ) -> None:
        write(tmp_path / "set", photos)
        with ImageSource.open(tmp_path / "set") as source:
            for i, name in enumerate(source.names):
                assert source.image(i, 26).data == photos[name][:26]
                assert source.image(i, 10**9).data == photos[name]

    def test_order_of_the_names(self, tmp_path: Path) -> None:
        for name in ("b.jpg", "a.jpg", "C.png", "notes.txt"):
            (tmp_path / name).write_bytes(name.encode())
        source = ImageSource.open(tmp_path)
        assert source.names == ["a.jpg", "b.jpg", "C.png"]
        assert [source.image(i).data for i in range(3)] == [b"a.jpg", b"b.jpg", b"C.png"]

    def test_loose_images_come_first(self, photos: Files, tmp_path: Path) -> None:
        Containers.hdf5(tmp_path, photos)
        assert isinstance(ImageSource.open(tmp_path), Hdf5Source)
        (tmp_path / "1.jpg").write_bytes(b"")
        assert ImageSource.open(tmp_path).names == ["1.jpg"]

    def test_empty_folder_has_no_images(self, tmp_path: Path) -> None:
        assert len(ImageSource.open(tmp_path)) == 0

    def test_damaged_containers_name_the_file(self, photos: Files, tmp_path: Path) -> None:
        h5py = pytest.importorskip("h5py")
        path = tmp_path / "images.h5"
        path.write_bytes(b"not an HDF5 file")
        with pytest.raises(ImageFileError, match=r"images\.h5"):
            Hdf5Source(path)
        assert ImageSource.count(tmp_path) == 0
        Containers.hdf5(tmp_path, photos)
        with h5py.File(path, "r+") as file:
            del file["names"]
        with pytest.raises(ImageFileError, match="names"):
            Hdf5Source(path)
        Containers.hdf5(tmp_path, photos)
        with h5py.File(path, "r+") as file:
            file["offsets"][-1] = 10**12
        with pytest.raises(ImageFileError, match="offsets"):
            Hdf5Source(path)
        (tmp_path / "second.hdf5").write_bytes(b"")
        with pytest.raises(ImageFileError, match="several"):
            ImageSource.open(tmp_path)
        arrow = tmp_path / "images.arrow"
        arrow.write_bytes(b"not an Arrow file")
        with pytest.raises(ImageFileError, match=r"images\.arrow"):
            ArrowSource([arrow])

    def test_damaged_arrow_file_is_an_error(self, tmp_path: Path) -> None:
        """Wherever the file ends or a byte is wrong: a clear error or a result, no crash."""
        Containers.arrow_file(tmp_path / "set", {"1.jpg": b"first", "2.jpg": b"second"})
        good = (tmp_path / "set" / "images.arrow").read_bytes()
        path = tmp_path / "damaged.arrow"

        def is_readable(content: bytes) -> bool:
            path.write_bytes(content)
            try:
                with ArrowSource([path]) as source:
                    for i in range(len(source)):
                        source.image(i)
            except ImageFileError:
                return False
            return True

        assert is_readable(good)
        for size in range(0, len(good), 7):
            is_readable(good[:size])
        for at in range(8, len(good), 3):
            is_readable(good[:at] + bytes([good[at] ^ 0xFF]) + good[at + 1 :])

    def test_unsuitable_arrow_files(self, tmp_path: Path) -> None:
        pyarrow = pytest.importorskip("pyarrow")
        rows = [{"bytes": b"content", "path": None}, {"bytes": None, "path": "b.jpg"}]
        path = tmp_path / "images.arrow"
        table = pyarrow.table({"image": rows})
        options = pyarrow.ipc.IpcWriteOptions(compression="zstd")
        with pyarrow.ipc.new_stream(str(path), table.schema, options=options) as writer:
            writer.write_table(table)
        with pytest.raises(ImageFileError, match="compressed"):
            ArrowSource([path])
        with pyarrow.ipc.new_stream(str(path), table.schema) as writer:
            writer.write_table(table)
        with ArrowSource([path]) as source:
            assert source.names == ["000001", "b.jpg"]
            assert source.image(0).data == b"content"
            with pytest.raises(ImageFileError, match="Row 2"):
                source.image(1)
        table = pyarrow.table({"number": [1, 2]})
        with pyarrow.ipc.new_stream(str(path), table.schema) as writer:
            writer.write_table(table)
        with pytest.raises(ImageFileError, match="no column"):
            ArrowSource([path])

    def test_wrong_checksum_is_an_error(self, photos: Files, tmp_path: Path) -> None:
        Containers.hdf5(tmp_path, photos)
        path = tmp_path / "images.h5"
        content = bytearray(path.read_bytes())
        content[content.index(next(iter(photos.values()))[1000:1040])] ^= 1
        path.write_bytes(content)
        damaged = list(dict(sorted(photos.items()))).index(next(iter(photos)))
        with Hdf5Source(path) as source, pytest.raises(ImageFileError, match="Cannot read"):
            source.image(damaged)


class TestToneRange:
    @staticmethod
    def encode(image: np.ndarray, extension: str) -> bytes:
        return cv2.imencode(extension, image)[1].tobytes()

    @pytest.mark.parametrize("extension", [".png", ".tif"])
    def test_bit_depth(self, extension: str) -> None:
        for dtype, bits in ((np.uint8, 8), (np.uint16, 16)):
            for shape in ((20, 30), (20, 30, 3)):
                assert BitDepth.of(self.encode(np.zeros(shape, dtype), extension)) == bits
        data = self.encode(np.zeros((20, 30, 3), np.uint16), extension)
        for size in range(len(data)):  # damaged files give a number, no error
            assert isinstance(BitDepth.of(data[:size]), int)

    def test_one_range_for_the_set(self, settings: Settings, tmp_path: Path) -> None:
        """The same brightness stays the same in all images."""
        dark = np.tile(np.arange(1000, 2000, dtype=np.uint16), (100, 1))
        bright = dark + 1000
        for name, image in (("1.png", dark), ("2.tif", bright)):
            (tmp_path / name).write_bytes(self.encode(image, Path(name).suffix))
        settings.images.max_height = settings.images.max_width = 10000
        first, second = (image.pixels for image in ImageSet.load(tmp_path, settings))
        tones = ToneRange.of(ImageSource.open(tmp_path))
        assert tones is not None
        assert (tones.low, tones.high) == (1002, 2997)
        assert first.min() == 0
        assert second.max() == 255
        assert abs(int(first[0, -1, 0]) - int(second[0, 0, 0])) <= 1
        assert len(np.unique(first)) > 120  # dividing by 256 would leave 4

    def test_eight_bits_never_change(self, church: Path) -> None:
        source = ImageSource.open(church)
        assert ToneRange.of(source) is None
        plain = source.image(0).read()
        assert np.array_equal(plain, source.image(0).read(tones=ToneRange(100, 200)))

    def test_formula(self) -> None:
        values = np.array([0, 10, 11, 137, 138, 264, 265, 65535], np.uint16)
        assert ToneRange(10, 265).reduce(values).tolist() == [0, 0, 1, 127, 128, 254, 255, 255]
        assert ToneRange(0, 65535).reduce(np.array([0, 257, 65535], np.uint16)).tolist() == [
            0, 1, 255,
        ]  # fmt: skip
        for value in (0, 7, 65535):  # an image of a single brightness
            counts = np.zeros(65536, np.int64)
            counts[value] = 5
            tones = ToneRange.of_counts(counts)
            assert 0 <= tones.low < tones.high <= 65535

    def test_colors_keep_their_order(self) -> None:
        image = np.zeros((4, 4, 3), np.uint16)
        image[..., 2] = 3000  # red for OpenCV
        file = ImageFile(Path("red.png"), self.encode(image, ".png"))
        assert file.read(tones=ToneRange(0, 3000))[0, 0].tolist() == [255, 0, 0]


class TestSetList:
    def test_order_comments_and_errors(self, tmp_path: Path) -> None:
        for name in ("a", "b, with a comma", "c"):
            (tmp_path / "source" / name).mkdir(parents=True)
        file = tmp_path / "sets.txt"
        text = (
            f"# chosen sets\nsource\\c\n\n  source/b, with a comma  \n{tmp_path / 'source' / 'a'}\n"
        )
        file.write_text(text, encoding="utf-8-sig")
        names = [folder.name for folder in ImageSet.listed_folders(file, tmp_path)]
        assert names == ["c", "b, with a comma", "a"]
        file.write_text("source/c\nsource/missing\n", encoding="utf-8")
        with pytest.raises(SettingsError, match="line 2"):
            ImageSet.listed_folders(file, tmp_path)
        with pytest.raises(SettingsError, match="Cannot read"):
            ImageSet.listed_folders(tmp_path / "nothing.txt", tmp_path)

    def test_command_line(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        for name in ("a", "b", "c"):
            (tmp_path / name).mkdir()
        (tmp_path / "sets.txt").write_text("c\na\n", encoding="utf-8")
        (tmp_path / "s.yaml").write_text("files:\n  imageFolder: .\n  setList: sets.txt\n")
        assert CommandLine.run([str(tmp_path / "s.yaml"), "--list"]) == 0
        assert capsys.readouterr().out.split() == ["1", "c", "2", "a"]
