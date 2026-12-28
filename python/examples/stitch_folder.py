"""Stitch the images of one folder: python stitch_folder.py [folder] [folder for the panoramas]."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # no installation needed

from autopanostitch import Settings, Stitcher


class Example:
    """Stitches three photos of a church unless another folder is given."""

    IMAGES = Path(__file__).resolve().parents[2] / "matlab" / "oop" / "images" / "Church"

    @classmethod
    def main(cls) -> None:
        """Stitch the images and print the size of each panorama."""
        folder = Path(sys.argv[1]) if len(sys.argv) > 1 else cls.IMAGES
        settings = Settings()
        settings.files.save_folder = sys.argv[2] if len(sys.argv) > 2 else "results"
        settings.panorama.projection = ["cylindrical"]

        for result in Stitcher(settings).stitch(folder):
            height, width = result.pictures[0].panorama.shape[:2]
            print(f"{len(result.panorama.images)} images, {width} x {height} pixels")


if __name__ == "__main__":
    Example.main()
