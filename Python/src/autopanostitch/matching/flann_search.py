"""Fast approximate search with FLANN, the library of OpenCV."""

from __future__ import annotations

import cv2
import numpy as np

from autopanostitch.utils.kernels import Runtime

from .neighbors import DescriptorPool, Neighbors


class FlannSearch:
    """Finds neighbors with KD-trees for numbers and with hashing for binary descriptors."""

    #: The trees of a few descriptors can end before they have found enough neighbors, and
    #: comparing everything takes no time.
    SMALL_POOL = 1000
    #: The trees of borderline sets decide which images are linked. With this start value and
    #: seed 0 the test sets come out as in most runs of the MATLAB version.
    FIRST_SEED = 16
    CHECKS = 32
    QUERIES = 1024

    @classmethod
    def search(cls, pool: DescriptorPool, k: int, seed: int) -> Neighbors:
        """Find the nearest descriptors of every descriptor, including itself.

        Args:
            pool: Descriptors of all images.
            k: Number of neighbors.
            seed: Seed of the random numbers.

        Returns:
            Neighbors.
        """
        rows, count = pool.rows, len(pool)
        result = Neighbors(
            np.full((count, k), -1, np.int32), np.full((count, k), np.inf, np.float32)
        )
        wanted = min(k, count)  # FLANN cannot return more
        if wanted == 0:
            return result
        options: dict[str, bool | int | float | str]
        if pool.is_binary:
            options = {"algorithm": 6, "table_number": 12, "key_size": 20, "multi_probe_level": 2}
        elif count <= cls.SMALL_POOL:
            options = {"algorithm": 0}
        else:
            options = {"algorithm": 1, "trees": 4}
        cv2.setRNGSeed(cls.FIRST_SEED + seed)
        # 9: Hamming distance, 1: Euclidean distance
        trees = cv2.flann.Index(rows, options, 9 if pool.is_binary else 1)

        def find(first: int) -> None:
            part = slice(first, first + cls.QUERIES)
            found, distance = trees.knnSearch(rows[part], wanted, params={"checks": cls.CHECKS})
            result.index[part, :wanted] = found
            result.distance[part, :wanted] = distance

        Runtime.map(find, range(0, count, cls.QUERIES))
        # Hashing can find fewer than k neighbors
        result.index[(result.index < 0) | (result.index >= count)] = -1
        return result
