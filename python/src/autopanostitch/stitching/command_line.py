"""The program for the command line."""

from __future__ import annotations

import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import NoReturn

from autopanostitch.gpu.device_pool import DevicePool
from autopanostitch.images.image_set import ImageSet
from autopanostitch.settings.settings import Settings, SettingsError
from autopanostitch.utils.message_log import Stopwatch
from autopanostitch.utils.process_exit import ProcessExit

from .set_runner import SetRunner
from .stitcher import Stitcher


class CommandLine:
    """Reads the arguments and stitches image sets."""

    USAGE = """\
Stitches the images of each folder to panoramas.

Usage: autopanostitch [settings file] [options]

  --group.name value   change a setting, for example --panorama.projection planar
  --sets 1,5,8-10      stitch only these image sets (numbers as shown by --list)
  --list               list the image sets and their numbers
  --help               show this text

The settings file is written in YAML; inputs.yaml describes all settings.
"""

    @classmethod
    def start(cls) -> NoReturn:
        """Run the program and end the process."""
        ProcessExit.leave(cls.main())

    @classmethod
    def main(cls) -> int:
        """Run with the arguments of the program and print errors.

        Returns:
            Exit code: 0, 1 (failed sets), 2 (error) or 130 (stopped by the user).
        """
        for stream in (sys.stdout, sys.stderr):
            stream.reconfigure(errors="replace")  # type: ignore[union-attr]
        try:
            return cls.run(sys.argv[1:])
        except KeyboardInterrupt:
            print("Stopped.", file=sys.stderr)
            return 130
        except Exception as error:
            print(error, file=sys.stderr)
            return 2

    @classmethod
    def run(cls, arguments: Sequence[str]) -> int:
        """Run with some arguments.

        Args:
            arguments: Arguments as described in `USAGE`.

        Returns:
            Exit code: 0, or 1 if an image set failed.

        Raises:
            SettingsError: The settings or the arguments are wrong.
        """
        total = Stopwatch()
        settings, sets, lists = Settings(), "", False
        waiting, others = list(arguments), []
        if "--help" in waiting or "-h" in waiting:
            print(cls.USAGE, end="")
            return 0
        if waiting and not waiting[0].startswith("--"):
            settings.load(waiting.pop(0))
        while waiting:
            argument = waiting.pop(0)
            if argument == "--list":
                lists = True
            elif argument == "--sets" and waiting:
                sets = waiting.pop(0)
            else:
                others.append(argument)
        settings.apply_arguments(others)
        set_list = settings.files.set_list
        if not (settings.files.image_folder or set_list):
            raise SettingsError(f"{cls.USAGE}\nThe setting files.imageFolder is missing.")

        root = Path(settings.files.image_folder) / settings.files.subfolder
        folders = ImageSet.listed_folders(set_list, root) if set_list else ImageSet.folders(root)
        if lists:
            for number, folder in enumerate(folders, 1):
                print(f"{number:4d}  {folder.name}")
            return 0
        if not folders:
            raise SettingsError(f"There are no folders with images in {set_list or root}.")
        numbers = cls.parse_numbers(sets or f"1-{len(folders)}", len(folders))

        def write(text: str) -> None:
            print(text, end="", flush=True)

        stitcher = Stitcher(settings, write)
        # The GPUs start in the background, so their names can follow the first messages
        stitcher.devices.when_found = cls._print_devices
        failed = SetRunner(stitcher).run(folders, numbers)
        len(stitcher.devices)  # their names are printed even if no set needed them
        print(f"Failed image sets: {len(failed)}")
        for number in failed:
            print(f"  {number} {folders[number - 1].name}")
        print(f"Total runtime: {total.seconds:.2f} seconds")
        return 1 if failed else 0

    @staticmethod
    def _print_devices(pool: DevicePool) -> None:
        """Print the names and the free memory of the GPUs.

        Args:
            pool: GPUs that were found.
        """
        lines = [
            f"GPU {device.index + 1}: {device.name}, {pool.free_memory(device) / 1e9:.1f} GB free\n"
            for device in pool.devices
        ]
        text = "".join(lines) or "No GPU: the CPU does all the work.\n"
        print(text, end="", flush=True)

    @staticmethod
    def parse_numbers(text: str, most: int) -> list[int]:
        """Read the numbers of image sets from a text.

        Args:
            text: Numbers and ranges such as ``1,5,8-10``.
            most: Largest allowed number.

        Returns:
            Numbers in the order of the text.

        Raises:
            SettingsError: The text has another form, or a number is out of range.
        """
        numbers: list[int] = []
        for part in text.split(","):
            match = re.fullmatch(r"(\d+)(?:-(\d+))?", part.strip())
            if match is not None:
                first = int(match[1])
                last = int(match[2] or first)
                if 1 <= first <= last <= most:
                    numbers += range(first, last + 1)
                    continue
            raise SettingsError(f'--sets: "{part}" is not a number or range from 1 to {most}.')
        return numbers
