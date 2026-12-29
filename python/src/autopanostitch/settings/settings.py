"""Settings of the program: checked values, the settings file and command-line arguments."""

from __future__ import annotations

import copy
import math
import os
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, ClassVar, Self, overload

import yaml


class SettingsError(ValueError):
    """A setting does not exist or has a wrong value."""


class Setting[T]:
    """One value of a `SettingsGroup`. It is checked whenever it is assigned.

    The name in the settings file is that of the attribute, written like ``maxRatio``.
    """

    _SPECIAL: ClassVar[dict[str, str]] = {"gpus": "GPUs", "gpu": "GPU", "opencv": "OpenCV"}

    def __init__(self, default: T, allowed: str) -> None:
        """Initialize the setting.

        Args:
            default: Default value.
            allowed: Description of the allowed values, for the error messages.
        """
        self.default = default
        self.allowed = allowed
        self.key = ""
        self._attribute = ""

    def __set_name__(self, owner: type, name: str) -> None:
        """Derive the name in the settings file from that of the attribute.

        Args:
            owner: Group of the setting.
            name: Name of the attribute.
        """
        self._attribute = "_" + name
        first, *others = name.rstrip("_").split("_")
        self.key = first + "".join(self._SPECIAL.get(word, word.capitalize()) for word in others)

    @overload
    def __get__(self, group: None, owner: type) -> Self: ...

    @overload
    def __get__(self, group: SettingsGroup, owner: type) -> T: ...

    def __get__(self, group: SettingsGroup | None, owner: type) -> Self | T:
        """Get the value.

        Args:
            group: Group whose value is wanted, or None if the class is used.
            owner: Class of the group.

        Returns:
            Value, or the setting itself without a group.
        """
        if group is None:
            return self
        value: T = group.__dict__.get(self._attribute, self.default)
        return value

    def __set__(self, group: SettingsGroup, value: T) -> None:
        """Check and store a value.

        Args:
            group: Group whose value changes.
            value: New value.

        Raises:
            SettingsError: The value is not allowed.
        """
        group.__dict__[self._attribute] = self.check(value)

    def check(self, value: Any) -> T:
        """Check a value and convert it to its final form.

        Args:
            value: Value from the settings file, from `parse` or from a program.

        Returns:
            Value that is stored.

        Raises:
            SettingsError: The value is not allowed.
        """
        raise NotImplementedError

    def parse(self, text: str) -> Any:
        """Convert the text of a command-line argument to a value for `check`.

        Args:
            text: Text of the argument.

        Returns:
            Value, or the text itself if it cannot be converted.
        """
        return text

    def fail(self, value: Any) -> SettingsError:
        """Create an error that names the setting and its allowed values.

        Args:
            value: Value that is not allowed.

        Returns:
            Error, which is not raised here.
        """
        if isinstance(value, list | tuple):
            value = ", ".join(map(str, value))
        return SettingsError(
            f'The setting {self.key} cannot be "{value}". Allowed: {self.allowed}.'
        )


class Flag(Setting[bool]):
    """True or false."""

    def __init__(self, default: bool) -> None:
        """Initialize the setting.

        Args:
            default: Default value.
        """
        super().__init__(default, "true, false")

    def check(self, value: Any) -> bool:
        """See the base class."""
        if not isinstance(value, bool):
            raise self.fail(value)
        return value

    def parse(self, text: str) -> Any:
        """See the base class."""
        return {"true": True, "false": False}.get(text.lower(), text)


class Number(Setting[float]):
    """A number in a range; `open_low` and `open_high` exclude the limits themselves."""

    def __init__(
        self,
        default: float,
        low: float = 0,
        high: float = math.inf,
        *,
        open_low: bool = False,
        open_high: bool = False,
    ) -> None:
        """Initialize the setting.

        Args:
            default: Default value.
            low: Lower limit.
            high: Upper limit.
            open_low: Whether the lower limit itself is not allowed.
            open_high: Whether the upper limit itself is not allowed.
        """
        opening, closing = "(" if open_low else "[", ")" if open_high else "]"
        names = [".inf" if math.isinf(limit) else f"{limit:g}" for limit in (low, high)]
        super().__init__(default, f"a number in the range {opening}{names[0]}, {names[1]}{closing}")
        self._low, self._high = low, high
        self._open_low, self._open_high = open_low, open_high

    def check(self, value: Any) -> float:
        """See the base class."""
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise self.fail(value)
        above = value > self._low if self._open_low else value >= self._low
        below = value < self._high if self._open_high else value <= self._high
        if not (above and below):
            raise self.fail(value)
        return float(value)

    def parse(self, text: str) -> Any:
        """See the base class."""
        return self.number(text)

    @staticmethod
    def number(text: str) -> Any:
        """Convert a text to a number.

        Args:
            text: Text such as ``0.5`` or ``.inf``.

        Returns:
            Number, or the text itself if it is none.
        """
        if text.lower() in (".inf", "inf"):
            return math.inf
        try:
            value = float(text)
        except ValueError:
            return text
        return text if math.isinf(value) or "_" in text else value


class Count(Setting[int]):
    """A whole number; ``.inf`` means no limit."""

    UNLIMITED: ClassVar[int] = sys.maxsize

    def __init__(self, default: int, smallest: int) -> None:
        """Initialize the setting.

        Args:
            default: Default value.
            smallest: Smallest allowed value.
        """
        super().__init__(default, f"a whole number of at least {smallest}")
        self._smallest = smallest

    def check(self, value: Any) -> int:
        """See the base class."""
        if value == math.inf:
            return self.UNLIMITED
        if isinstance(value, bool) or not isinstance(value, int) or value < self._smallest:
            raise self.fail(value)
        return value

    def parse(self, text: str) -> Any:
        """See the base class."""
        digits = text.removeprefix("-")
        return int(text) if digits.isascii() and digits.isdigit() else Number.number(text)


class CountOrAuto(Setting[str]):
    """``auto`` or a positive whole number, stored as text."""

    def __init__(self, default: str = "auto") -> None:
        """Initialize the setting.

        Args:
            default: Default value.
        """
        super().__init__(default, "auto or a positive whole number")

    def check(self, value: Any) -> str:
        """See the base class."""
        text = str(value).lower()
        is_number = text.isascii() and text.isdigit() and int(text) > 0
        if isinstance(value, bool) or not (text == "auto" or is_number):
            raise self.fail(value)
        return text


class Text(Setting[str]):
    """Any text."""

    def __init__(self) -> None:
        """Initialize the setting with an empty text."""
        super().__init__("", "any text")

    def check(self, value: Any) -> str:
        """See the base class."""
        if value is None:
            return ""
        if isinstance(value, os.PathLike | str | int | float):
            return str(value)
        raise self.fail(value)


class Choice(Setting[str]):
    """One of several texts, regardless of upper and lower case."""

    def __init__(self, default: str, *others: str) -> None:
        """Initialize the setting.

        Args:
            default: Default value.
            *others: Other allowed texts.
        """
        names = (default, *others)
        super().__init__(default, ", ".join(names))
        self.names = names

    def check(self, value: Any) -> str:
        """See the base class."""
        for name in self.names:
            if isinstance(value, str) and value.lower() == name.lower():
                return name
        raise self.fail(value)


class ChoiceList(Setting[tuple[str, ...]]):
    """One or several of a list of texts."""

    def __init__(self, default: str, *others: str) -> None:
        """Initialize the setting.

        Args:
            default: Default value.
            *others: Other allowed texts.
        """
        self._choice = Choice(default, *others)
        super().__init__((default,), f"one or several of {self._choice.allowed}")

    @property
    def names(self) -> tuple[str, ...]:
        """The allowed texts."""
        return self._choice.names

    def check(self, value: Any) -> tuple[str, ...]:
        """See the base class."""
        values = [value] if isinstance(value, str) else value
        if not isinstance(values, list | tuple) or not values:
            raise self.fail(value)
        try:
            return tuple(self._choice.check(name) for name in values)
        except SettingsError:
            raise self.fail(value) from None

    def parse(self, text: str) -> Any:
        """See the base class."""
        return [part.strip() for part in text.split(",")]


class Angles(Setting[tuple[float, ...]]):
    """Three angles of at least 0 degrees."""

    def __init__(self, *default: float) -> None:
        """Initialize the setting.

        Args:
            *default: Three default values in degrees.
        """
        super().__init__(default, "three numbers of at least 0")

    def check(self, value: Any) -> tuple[float, ...]:
        """See the base class."""
        if (
            not isinstance(value, list | tuple)
            or len(value) != 3
            or not all(isinstance(angle, int | float) and angle >= 0 for angle in value)
        ):
            raise self.fail(value)
        return tuple(float(angle) for angle in value)

    def parse(self, text: str) -> Any:
        """See the base class."""
        return [Number.number(part.strip()) for part in text.split(",")]


class SettingsGroup:
    """Base class of the settings groups. A new object has the default values."""

    #: Name of the group in the settings file.
    name: ClassVar[str] = ""

    @classmethod
    def settings(cls) -> dict[str, Setting[Any]]:
        """Find all settings of the group.

        Returns:
            Settings by their name in the file, in the order of the class.
        """
        found = [entry for entry in vars(cls).values() if isinstance(entry, Setting)]
        return {setting.key: setting for setting in found}

    def __setattr__(self, name: str, value: Any) -> None:
        """Assign a setting, but no other attribute.

        Args:
            name: Name of the attribute.
            value: New value.

        Raises:
            SettingsError: The setting does not exist or the value is not allowed.
        """
        if not isinstance(getattr(type(self), name, None), Setting):
            raise SettingsError(f"Unknown setting: {self.name}.{name}.")
        super().__setattr__(name, value)


class FilesSettings(SettingsGroup):
    """Folders of the images and results, and the log file."""

    name = "files"

    #: Folder that holds one subfolder of images per image set.
    image_folder = Text()
    #: Folder inside `image_folder` that holds the image sets; empty: `image_folder` itself.
    subfolder = Text()
    #: Text file with one image set per line, as a folder inside `image_folder` and `subfolder`, or
    #: with its full path; empty: all folders.
    set_list = Text()
    #: Folder for the panoramas; needed if ``output.save`` is true.
    save_folder = Text()
    #: Write the messages of a run to log.txt.
    write_log = Flag(True)
    #: Folder for log.txt; empty: `save_folder`.
    log_folder = Text()


class ParallelSettings(SettingsGroup):
    """Threads, GPUs and image sets at the same time."""

    name = "parallel"

    #: Number of threads; 0: all processors.
    num_workers = Count(0, 0)
    #: Image sets stitched at the same time: ``auto`` or a number.
    image_sets = CountOrAuto()
    #: Sets with more images are stitched alone.
    large_set = Count(10, 0)
    #: Largest number of GPUs that work together. The result is the same.
    max_gpus = Count(Count.UNLIMITED, 0)


class ImagesSettings(SettingsGroup):
    """Orientation and size of the images for the alignment."""

    name = "images"

    #: Turn the images upright with their EXIF data.
    auto_orientation = Flag(True)
    #: Largest image height for the alignment in pixels.
    max_height = Number(800, open_low=True)
    #: Largest image width for the alignment in pixels.
    max_width = Number(800, open_low=True)


class FeaturesSettings(SettingsGroup):
    """Feature detector and the settings of SIFT."""

    name = "features"

    #: Not binary: SIFT, SURF, KAZE; binary: HARRIS, FAST, BRISK, ORB.
    detector = Choice("SIFT", "HARRIS", "FAST", "SURF", "BRISK", "ORB", "KAZE")
    #: SIFT only: sigma of the Gaussian.
    sigma = Number(1.6, open_low=True, open_high=True)
    #: SIFT only: number of layers in each octave.
    layers_in_octave = Count(4, 1)
    #: SIFT only: removes weak features in regions of low contrast.
    contrast_threshold = Number(0.00133, 0, 1)
    #: SIFT only: removes unstable features on edges.
    edge_threshold = Number(6, 1, open_high=True)


class MatchingSettings(SettingsGroup):
    """Search for matching features."""

    name = "matching"

    #: True: match pairs of images; false: all images together.
    pairwise = Flag(False)
    #: Ratio test.
    max_ratio = Number(0.6, 0, 1, open_low=True)
    #: Compare all features on the GPUs: pairs with `use_opencv`, all images with `brute_force`.
    use_gpu = Flag(True)
    #: Pairwise only. True: OpenCV, set up like matchFeatures of MATLAB; false: own code.
    use_opencv = Flag(True)
    #: Pairwise only: search on the CPU.
    method = Choice("Approximate", "Exhaustive")
    #: Pairwise only: approximate search of the own code.
    nearest_neighbor = Choice("subsetpdist2", "pca2nn", "kdtree")
    #: Pairwise only: largest distance of a match in percent; 10 or more for binary features.
    threshold = Number(1.5, 0, 100, open_low=True)
    #: Global only: neighbors per feature.
    k = Count(10, 2)
    #: Global only: compare all features (exact) instead of searching with FLANN.
    brute_force = Flag(False)


class VerificationSettings(SettingsGroup):
    """Check of the image pairs with a homography."""

    name = "verification"

    #: True: findHomography of OpenCV, set up like estgeotform2d of MATLAB; false: `method`.
    use_opencv = Flag(False)
    #: Robust estimation with own code.
    method = Choice("ransac", "mlesac")
    #: Candidate pairs per image.
    max_candidates = Count(6, 1)
    #: Largest number of trials.
    max_trials = Count(1000, 1)
    #: Largest distance of an inlier in pixels.
    max_distance = Number(3.5, open_low=True, open_high=True)
    #: Confidence to find the best model in percent.
    confidence = Number(99.9, 0, 100, open_low=True, open_high=True)
    #: Seed of the random numbers; every image pair has its own stream.
    seed = Count(0, 0)
    #: Show the graph of the linked images.
    show_graph = Flag(False)
    #: Show the matches of all linked pairs.
    show_matches = Flag(False)


class AdjustmentSettings(SettingsGroup):
    """Bundle adjustment."""

    name = "adjustment"

    #: Largest number of Levenberg-Marquardt iterations.
    max_iterations = Count(100, 1)
    #: First damping factor (``lambda`` in the settings file).
    lambda_ = Number(1e-3, open_low=True, open_high=True)
    #: Limit of the Huber cost in pixels.
    huber_sigma = Number(2, open_low=True)
    #: Largest number of matches per image pair.
    max_matches = Number(500, open_low=True)
    #: False: errors in both images; true: in one image.
    one_direction = Flag(False)
    #: Start value of the focal length.
    focal_method = Choice("shumSzeliskiOneHPaper", "wConstraint")
    #: Report every step of the adjustment.
    verbose = Flag(False)
    #: Report the start values of the cameras.
    verbose_init = Flag(False)


class StraighteningSettings(SettingsGroup):
    """Straightening of the panoramas."""

    name = "straightening"

    #: Straighten the panoramas of rotating cameras.
    enabled = Flag(True)
    #: Three limits of the angle between "up" and the world axis in degrees.
    up_angles = Angles(60, 60, 105)
    #: Largest rotation in degrees.
    max_rotation = Number(90)


class PanoramaSettings(SettingsGroup):
    """Camera motion, projection and size of the panorama."""

    name = "panorama"

    #: How the camera moved; ``auto`` detects flat scans and chooses their motion.
    camera_motion = Choice(
        "auto", "rotating", "planar", "planarSkew", "planarPerspective", "translation"
    )
    #: One or several names of projections.
    projection = ChoiceList(
        "auto",
        "all",
        "planar",
        "cylindrical",
        "spherical",
        "equirectangular",
        "stereographic",
        "mercator",
        "vedutismo",
        "fisheye",
        "orthographic",
        "transverseCylindrical",
        "transverseSpherical",
        "transverseMercator",
        "transverseVedutismo",
        "circularFisheye",
        "stereographicDown",
        "littlePlanet",
        "cubeFace",
        "fullSphere",
    )
    #: True: render the original images; false: the reduced ones.
    full_size = Flag(False)
    #: Panorama size in percent of the full size.
    scale = Number(100, 0, 100, open_low=True)
    #: Largest panorama width in pixels.
    max_width = Number(math.inf, open_low=True)
    #: Largest panorama height in pixels.
    max_height = Number(math.inf, open_low=True)
    #: Color of the empty canvas.
    canvas_color = Choice("black", "white")
    #: View of the planar projection.
    planar_view = Choice("center", "minCanvas", "reference")
    #: Planar projection: false crops it to about 1.2 times the scene height.
    planar_full_height = Flag(True)
    #: Planar projection of 180 degrees or more.
    planar_wide_action = Choice("cylindrical", "warn")


class GainsSettings(SettingsGroup):
    """Gain compensation."""

    name = "gains"

    #: One gain per image and color channel.
    enabled = Flag(True)
    #: Standard deviation of the intensity error.
    sigma_n = Number(10, open_low=True, open_high=True)
    #: Standard deviation of the gain.
    sigma_g = Number(0.1, open_low=True, open_high=True)
    #: With graph-cut seams: one gain per image block as well.
    per_block = Flag(True)


class BlendingSettings(SettingsGroup):
    """Seams and blending."""

    name = "blending"

    #: How the images are blended.
    method = Choice("multiband", "linear", "none")
    #: Multiband only: one image per pixel, or a weighted average.
    seam_finder = Choice("graphcut", "none")
    #: Graph cut only: number of bands.
    seam_bands = Count(7, 1)
    #: Graph cut only: coarsest band near the seams, or over the whole overlap.
    seam_base = Choice("seam", "feather")
    #: Without seams only: number of bands.
    bands = Count(3, 1)
    #: Without seams only: sigma of the Gaussian.
    sigma = Number(1, open_high=True)


class OutputSettings(SettingsGroup):
    """Files of the panorama."""

    name = "output"

    #: Save the panoramas.
    save = Flag(True)
    #: Show the panoramas in the web browser.
    show = Flag(False)
    #: File format.
    format = Choice("jpg", "png", "tif")
    #: Quality of JPEG files.
    jpeg_quality = Number(95, 0, 100)
    #: Draw the image numbers on the annotated copy.
    image_numbers = Flag(True)
    #: Draw the image outlines on the annotated copy.
    image_outlines = Flag(True)
    #: Save a cropped copy as well.
    crop = Flag(False)
    #: Cropping: largest value of a black canvas.
    black_range = Number(0, 0, 255)
    #: Cropping: smallest value of a white canvas.
    white_range = Number(250, 0, 255)


class Settings:
    """All settings, one object per group. A new object has the default values.

    >>> settings = Settings()
    >>> settings.matching.max_ratio = 0.7                # checked, raises SettingsError
    >>> settings.set("panorama.projection", "planar")    # as on the command line
    """

    _FOLDERS: ClassVar[set[str]] = {"imageFolder", "setList", "saveFolder", "logFolder"}

    def __init__(self) -> None:
        """Initialize all groups with their default values."""
        self.files = FilesSettings()
        self.parallel = ParallelSettings()
        self.images = ImagesSettings()
        self.features = FeaturesSettings()
        self.matching = MatchingSettings()
        self.verification = VerificationSettings()
        self.adjustment = AdjustmentSettings()
        self.straightening = StraighteningSettings()
        self.panorama = PanoramaSettings()
        self.gains = GainsSettings()
        self.blending = BlendingSettings()
        self.output = OutputSettings()

    @classmethod
    def from_file(cls, file: str | Path) -> Settings:
        """Create settings with the values of a file.

        Args:
            file: Path of the YAML file.

        Returns:
            Settings.

        Raises:
            SettingsError: The file cannot be read or is wrong.
        """
        settings = cls()
        settings.load(file)
        return settings

    def groups(self) -> Iterator[SettingsGroup]:
        """Get all groups in the order of the settings file.

        Returns:
            Iterator over the groups.
        """
        return (group for group in vars(self).values() if isinstance(group, SettingsGroup))

    def load(self, file: str | Path) -> None:
        """Read a YAML file, which only needs the values that differ from the current ones.

        Relative folders and the list of sets start at the folder of the file. A wrong file
        changes nothing.

        Args:
            file: Path of the YAML file.

        Raises:
            SettingsError: The file cannot be read, has an unknown name or a wrong value.
        """
        path = Path(file).absolute()
        try:
            content = yaml.safe_load(path.read_text(encoding="utf-8"))
        except OSError as error:
            raise SettingsError(f"Cannot read the settings file {path}.") from error
        except (yaml.YAMLError, UnicodeDecodeError) as error:
            raise SettingsError(f"{path}: {error}") from error

        loaded = copy.deepcopy(self)
        try:
            loaded._assign_all({} if content is None else content, path.parent)
        except SettingsError as error:
            raise SettingsError(f"{path}: {error}") from None
        vars(self).update(vars(loaded))

    def set(self, name: str, text: str) -> None:
        """Set one value from text.

        Args:
            name: Group and name, for example ``matching.maxRatio``.
            text: New value; lists are separated by commas.

        Raises:
            SettingsError: The setting does not exist or the value is not allowed.
        """
        group_name, dot, key = name.partition(".")
        if not dot:
            raise SettingsError(f'Write settings as group.name, not "{name}".')
        group, setting = self._find(group_name, key)
        try:
            setting.__set__(group, setting.parse(text))
        except SettingsError:
            raise setting.fail(text) from None

    def apply_arguments(self, arguments: Sequence[str]) -> None:
        """Apply the arguments of a command line.

        Args:
            arguments: Arguments such as ``--matching.maxRatio 0.7`` or ``--matching.maxRatio=0.7``.

        Raises:
            SettingsError: An argument is wrong; those before it are applied.
        """
        waiting = list(arguments)
        while waiting:
            argument = waiting.pop(0)
            if not argument.startswith("--"):
                raise SettingsError(f"Unexpected argument: {argument}.")
            name, equal, value = argument[2:].partition("=")
            if not equal:
                if not waiting:
                    raise SettingsError(f"The value of {argument} is missing.")
                value = waiting.pop(0)
            self.set(name, value)

    def _assign_all(self, content: Any, folder: Path) -> None:
        """Assign the values of a file.

        Args:
            content: Content of the file.
            folder: Folder at which relative folders start.

        Raises:
            SettingsError: A name is unknown or a value is wrong.
        """
        if not isinstance(content, dict):
            raise SettingsError("The file must consist of groups.")
        for group_name, entries in content.items():
            if entries is None:
                continue
            if not isinstance(entries, dict):
                raise SettingsError(f"The group {group_name} has no settings.")
            for key, value in entries.items():
                group, setting = self._find(str(group_name), str(key))
                if key in self._FOLDERS and value:
                    value = os.path.normpath(folder / str(value))
                setting.__set__(group, value)

    def _find(self, group_name: str, key: str) -> tuple[SettingsGroup, Setting[Any]]:
        """Find a setting by its names in the file.

        Args:
            group_name: Name of the group.
            key: Name of the setting.

        Returns:
            Group and setting.

        Raises:
            SettingsError: The setting does not exist.
        """
        groups = {group.name: group for group in self.groups()}
        if group_name not in groups:
            known = ", ".join(groups)
            raise SettingsError(
                f"Unknown group of settings: {group_name}. The groups are: {known}."
            )
        settings = groups[group_name].settings()
        if key not in settings:
            raise SettingsError(
                f"Unknown setting: {group_name}.{key}. "
                f"The group {group_name} has: {', '.join(settings)}."
            )
        return groups[group_name], settings[key]
