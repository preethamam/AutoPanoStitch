"""Search for the nearest descriptors."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numba import prange

from autopanostitch.images.image import Features
from autopanostitch.utils.kernels import Jit, Kernels


@dataclass
class Neighbors:
    """The k nearest descriptors of every descriptor, sorted by distance."""

    #: One row per descriptor; -1 if fewer were found.
    index: np.ndarray
    #: Squared Euclidean distances, or Hamming distances.
    distance: np.ndarray


@dataclass
class NearestPair:
    """The nearest and the second nearest row of b for each row of a."""

    #: Nearest row; -1 if there is none.
    partner: np.ndarray
    #: Squared Euclidean, or Hamming distance.
    nearest: np.ndarray
    #: Infinite without a second row.
    second: np.ndarray


class NeighborKernels(Kernels):
    """Comparison of descriptors."""

    BLOCK = 64  # queries
    REFERENCES = 256  # rows that fit into the cache

    @Jit.parallel
    def normalize(rows):
        """Scale all rows to unit length."""
        result = np.empty_like(rows)
        for k in prange(rows.shape[0]):
            total = np.float32(0)
            for value in rows[k]:
                total += value * value
            length = np.sqrt(total + np.float32(2.0**-23))
            for d in range(rows.shape[1]):
                result[k, d] = rows[k, d] / length
        return result

    @Jit.serial
    def insert(descriptor, value, index, distance):
        """Put a descriptor into a sorted list if it is closer than the last one."""
        at = index.size - 1
        if value >= distance[at]:
            return
        while at > 0 and distance[at - 1] > value:
            distance[at] = distance[at - 1]
            index[at] = index[at - 1]
            at -= 1
        distance[at] = value
        index[at] = descriptor

    @Jit.vectorized
    def dot(a, b):
        total = np.float32(0)
        for d in range(a.size):
            total += a[d] * b[d]
        return total

    @Jit.parallel
    def euclidean(a, b, k):
        """The k nearest rows of b for every row of a, squared distances."""
        # The linear algebra of NumPy would make the threads wait for each other
        count = a.shape[0]
        index = np.full((count, k), -1, np.int32)
        distance = np.full((count, k), np.inf, np.float32)
        squares_a, squares_b = np.empty(count, np.float32), np.empty(b.shape[0], np.float32)
        for q in prange(count):
            squares_a[q] = NeighborKernels.dot(a[q], a[q])
        for r in prange(b.shape[0]):
            squares_b[r] = NeighborKernels.dot(b[r], b[r])
        block, references = NeighborKernels.BLOCK, NeighborKernels.REFERENCES
        for part in prange((count + block - 1) // block):
            first = part * block
            last = min(first + block, count)
            for start in range(0, b.shape[0], references):
                for q in range(first, last):
                    query = a[q]
                    for r in range(start, min(start + references, b.shape[0])):
                        value = squares_a[q] + squares_b[r] - 2 * NeighborKernels.dot(query, b[r])
                        if value < distance[q, k - 1]:
                            NeighborKernels.insert(
                                r, max(value, np.float32(0)), index[q], distance[q]
                            )
        return index, distance

    @Jit.serial
    def bit_count(x):
        x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
        x = (x & np.uint64(0x3333333333333333)) + (
            (x >> np.uint64(2)) & np.uint64(0x3333333333333333)
        )
        x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
        return np.int64((x * np.uint64(0x0101010101010101)) >> np.uint64(56))

    @Jit.parallel
    def hamming(a, b, k):
        """The same for words of 64 bits and Hamming distances."""
        index = np.full((a.shape[0], k), -1, np.int32)
        distance = np.full((a.shape[0], k), np.inf, np.float32)
        for q in prange(a.shape[0]):
            for r in range(b.shape[0]):
                total = 0
                for w in range(a.shape[1]):
                    total += NeighborKernels.bit_count(a[q, w] ^ b[r, w])
                NeighborKernels.insert(r, np.float32(total), index[q], distance[q])
        return index, distance


class DescriptorPool:
    """Descriptors of all images in one block of memory. Numbers have unit length."""

    def __init__(self, features: Sequence[Features]) -> None:
        counts = [len(entry) for entry in features]
        #: Index of the first descriptor of each image, and the number of all descriptors.
        self.first = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        parts = [entry.descriptors for entry in features if len(entry) > 0]
        #: One row per descriptor.
        self.rows = np.concatenate(parts) if parts else np.zeros((0, 0), np.float32)
        if not self.is_binary and len(self.rows) > 0:
            self.rows = NeighborKernels.normalize(self.rows)

    def __len__(self) -> int:
        return len(self.rows)

    @property
    def is_binary(self) -> bool:
        """Whether the descriptors are compared with the Hamming distance."""
        return bool(self.rows.dtype == np.uint8)

    @property
    def images(self) -> int:
        """Number of images."""
        return len(self.first) - 1

    def of_image(self, image: int) -> np.ndarray:
        """Descriptors of one image."""
        result: np.ndarray = self.rows[self.first[image] : self.first[image + 1]]
        return result

    def image_of_each(self) -> np.ndarray:
        """Image of each descriptor."""
        return np.repeat(np.arange(self.images), np.diff(self.first))


class ExactSearch:
    """Finds neighbors by comparing everything, block by block on all threads."""

    @classmethod
    def search(cls, a: np.ndarray, b: np.ndarray, k: int) -> Neighbors:
        """The k nearest rows of b for every row of a."""
        if a.dtype == np.uint8:
            return Neighbors(*NeighborKernels.hamming(cls.words(a), cls.words(b), k))
        a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
        return Neighbors(*NeighborKernels.euclidean(a, b, k))

    @classmethod
    def two_nearest(cls, a: np.ndarray, b: np.ndarray) -> NearestPair:
        """The two nearest rows of b for every row of a."""
        found = cls.search(a, b, 2)
        return NearestPair(found.index[:, 0], found.distance[:, 0], found.distance[:, 1])

    @staticmethod
    def words(rows: np.ndarray, size: int = 8) -> np.ndarray:
        """Bytes grouped to whole numbers of `size` bytes; missing ones are 0."""
        missing = -rows.shape[1] % size
        padded = np.pad(rows, ((0, 0), (0, missing))) if missing else np.ascontiguousarray(rows)
        return padded.view(np.uint64 if size == 8 else np.uint32)
