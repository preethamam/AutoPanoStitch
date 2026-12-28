"""Time the steps of one image set: python time_steps.py folder [runs]. Nothing is saved."""

import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # no installation needed

from autopanostitch import Settings, Stitcher
from autopanostitch.utils.message_log import MessageLog


class Benchmark:
    """Repeats an image set in one process and prints the median time of every step."""

    LINE = re.compile(r"^(.+?): ([\d.]+) seconds", re.MULTILINE)

    @classmethod
    def main(cls) -> None:
        """Time the steps and print them."""
        if len(sys.argv) < 2:
            sys.exit(__doc__)
        folder, runs = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 3
        settings = Settings()
        settings.output.save = False
        stitcher = Stitcher(settings)
        stitcher.run(folder, 1, MessageLog())  # compiles and starts the GPUs
        times: dict[str, list[float]] = {}
        for _ in range(runs):
            log = MessageLog()
            stitcher.run(folder, 1, log)
            for step, seconds in cls.LINE.findall(log.text):
                times.setdefault(step, []).append(float(seconds))
        for step, values in times.items():
            print(f"{statistics.median(values):8.3f} s  {step}")


if __name__ == "__main__":
    Benchmark.main()
