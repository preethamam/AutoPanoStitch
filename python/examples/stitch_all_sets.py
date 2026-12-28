"""Stitch all image sets: start this file with the Run button of the editor.

The settings come from inputs.yaml in the root folder of the project. The two folders below replace
those of the file, which belong to the C++ version.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # no installation needed

from autopanostitch.stitching.command_line import CommandLine
from autopanostitch.utils.process_exit import ProcessExit


class AllSets:
    """Change these values as you like."""

    PROJECT = Path(__file__).resolve().parents[2]
    RESULTS = PROJECT.parents[4] / "Team Work" / "Team CrackSTITCH" / "Results" / "AutoPanoStitch"
    SAVE_FOLDER = RESULTS / "Python" / "Spherical 1 - MyTforms Maxmatches 500 MaxIter 100 Fglobal"
    LOG_FOLDER = PROJECT / "Python"
    SETS = ""  # "" - all sets, or numbers such as "1,5,8-10"

    @classmethod
    def main(cls) -> int:
        """Stitch the image sets.

        Returns:
            Exit code: 0, or 1 if an image set failed.
        """
        arguments = [str(cls.PROJECT / "inputs.yaml")]
        arguments += ["--files.saveFolder", str(cls.SAVE_FOLDER)]
        arguments += ["--files.logFolder", str(cls.LOG_FOLDER)]
        if cls.SETS:
            arguments += ["--sets", cls.SETS]
        return CommandLine.run(arguments)


if __name__ == "__main__":  # needed: the worker processes read this file, too
    ProcessExit.leave(AllSets.main())
