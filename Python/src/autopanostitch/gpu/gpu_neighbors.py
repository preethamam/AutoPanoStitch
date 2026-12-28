"""Search for the nearest descriptors on the GPUs. Only used if CuPy is installed."""

from __future__ import annotations

import sys
import threading
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import cupy
import numpy as np

from autopanostitch.matching.neighbors import DescriptorPool, ExactSearch, NearestPair, Neighbors

from .device_pool import DevicePool, GpuProgram


class SharedWork:
    """Hands out the items of a list to several threads."""

    def __init__(self, items: Sequence[Any]) -> None:
        """Initialize the work.

        Args:
            items: Items to hand out.
        """
        self._items = iter(items)
        self._lock = threading.Lock()

    def __iter__(self) -> Iterator[Any]:
        """Hand out the items that no other thread has taken.

        Yields:
            Next item.
        """
        while True:
            with self._lock:
                try:
                    item = next(self._items)
                except StopIteration:
                    return
            yield item


class BestLists:
    """Lists of the k most similar rows on one GPU."""

    NOTHING = np.iinfo(np.int32).max

    def __init__(self, program: GpuProgram, k: int, queries: int) -> None:
        """Reserve the memory of the lists.

        Args:
            program: Program neighbors.cu for the current GPU.
            k: Length of each list.
            queries: Number of lists.
        """
        self._program = program
        self._value = cupy.empty((k, queries), cupy.float32)
        self._index = cupy.empty((k, queries), cupy.int32)

    def clear(self) -> None:
        """Forget all entries."""
        self._value.fill(-np.inf)
        self._index.fill(self.NOTHING)

    def add(
        self,
        similarity: Any,
        steps: tuple[int, int],
        queries: tuple[int, int],
        rows: tuple[int, int],
    ) -> None:
        """Merge similarities into the lists.

        Args:
            similarity: Similarities on the GPU.
            steps: Steps in `similarity` to the next query and to the next row.
            queries: First query and number of queries.
            rows: First row and number of rows.
        """
        k, all_queries = self._value.shape
        self._program.run(
            "select_best",
            ((queries[1] + 63) // 64,),
            (64,),
            similarity,
            np.int64(steps[0]),
            np.int64(steps[1]),
            np.int32(queries[1]),
            np.int32(rows[1]),
            np.int32(rows[0]),
            np.int32(k),
            self._value[:, queries[0] :],
            self._index[:, queries[0] :],
            np.int64(all_queries),
        )

    def download(self) -> tuple[np.ndarray, np.ndarray]:
        """Copy the lists to the memory of the computer.

        Returns:
            Similarities and rows, both k x queries.
        """
        return cupy.asnumpy(self._value), cupy.asnumpy(self._index)


class Comparison:
    """All descriptors on one GPU."""

    TILE = 128

    def __init__(self, program: GpuProgram, rows: np.ndarray) -> None:
        """Copy the descriptors to the GPU.

        Args:
            program: Program neighbors.cu for the current GPU.
            rows: One descriptor per row, as numbers (float32) or as bits in words (uint32).
        """
        self._program = program
        self._rows = cupy.asarray(rows)
        self._kernel = "compare_numbers" if rows.dtype == np.float32 else "compare_bits"
        self._result = cupy.empty(0, cupy.float32)

    @classmethod
    def pitch(cls, count: int) -> int:
        """Compute the length of a row of the result of `compare`.

        Args:
            count: Number of descriptors in the second range.

        Returns:
            Next multiple of `TILE`.
        """
        return -(-count // cls.TILE) * cls.TILE

    def compare(self, a: tuple[int, int], b: tuple[int, int]) -> Any:
        """Compare two ranges of descriptors.

        Args:
            a: First descriptor and number of descriptors of the first range.
            b: First descriptor and number of descriptors of the second range.

        Returns:
            Similarities on the GPU, one line per descriptor of `a`; the next call overwrites them.
        """
        size = self.pitch(a[1]) * self.pitch(b[1])
        if self._result.size < size:
            self._result = cupy.empty(0, cupy.float32)
            self._result = cupy.empty(size, cupy.float32)
        self._program.run(
            self._kernel,
            (self.pitch(b[1]) // self.TILE, self.pitch(a[1]) // self.TILE),
            (512,),
            self._rows[a[0] :],
            np.int32(a[1]),
            self._rows[b[0] :],
            np.int32(b[1]),
            np.int32(self._rows.shape[1]),
            self._result,
            np.int64(self.pitch(b[1])),
        )
        return self._result


class GpuNeighbors:
    """Finds nearest descriptors by comparing all of them on the GPUs.

    The result does not depend on the number of GPUs. It is None if the GPUs cannot do it, for
    example because their memory is too small.
    """

    SIDE = 16384  # rows compared at once
    MOST_NEIGHBORS = 32
    NUMBERS = 32  # the kernel takes so many numbers of a descriptor at once
    BITS = 32  # the same in bytes

    def __init__(self, devices: DevicePool) -> None:
        """Wait for the GPUs.

        Args:
            devices: GPUs that can be used.
        """
        self._devices = devices.devices

    def search(self, pool: DescriptorPool, k: int) -> Neighbors | None:
        """Find the nearest descriptors of every descriptor, including itself.

        Args:
            pool: Descriptors of all images.
            k: Number of neighbors.

        Returns:
            Neighbors, or None if the GPUs cannot do it.
        """
        count = len(pool)
        if count == 0 or k > self.MOST_NEIGHBORS:
            return None
        rows = pool.rows
        if pool.is_binary:
            missing = -rows.shape[1] % self.BITS
            rows = ExactSearch.words(np.pad(rows, ((0, 0), (0, missing))), 4)
        elif rows.shape[1] % self.NUMBERS != 0:
            return None
        blocks = [(first, min(self.SIDE, count - first)) for first in range(0, count, self.SIDE)]
        # Each pair of blocks is compared once and used for both
        parts = [(a, b) for n, a in enumerate(blocks) for b in blocks[n:]]
        gpus = min(len(self._devices), 1 + len(parts) // 8)  # 8 parts take about 0.1 s
        work = SharedWork(parts)

        def compare(program: GpuProgram) -> tuple[np.ndarray, np.ndarray]:
            comparison = Comparison(program, rows)
            lists = BestLists(program, k, count)
            lists.clear()
            for a, b in work:
                similarity, pitch = comparison.compare(a, b), Comparison.pitch(b[1])
                lists.add(similarity, (pitch, 1), a, b)
                if a != b:
                    lists.add(similarity, (1, pitch), b, a)
            return lists.download()

        found = self._run(gpus, compare)
        if found is None:
            return None
        value, index = (np.concatenate(entries) for entries in zip(*found, strict=True))
        if gpus > 1:
            best = np.lexsort((index, -value), axis=0)[:k]
            value, index = (np.take_along_axis(entry, best, axis=0) for entry in (value, index))
        distance = -value if pool.is_binary else np.maximum(2 - 2 * value, 0)
        index[index == BestLists.NOTHING] = -1
        return Neighbors(
            np.ascontiguousarray(index.T), np.ascontiguousarray(distance.T.astype(np.float32))
        )

    def compare(
        self, pool: DescriptorPool, pairs: Sequence[tuple[int, int]]
    ) -> list[tuple[NearestPair, np.ndarray]] | None:
        """Find the nearest features of each pair of images in both directions.

        Args:
            pool: Descriptors of all images.
            pairs: Indices of both images of each pair.

        Returns:
            For each pair, the two nearest features of the second image for each feature of the
            first one, and the nearest feature of the first image for each feature of the second
            one. None if the GPUs cannot do it.
        """
        if pool.is_binary or len(pool) == 0 or pool.rows.shape[1] % self.NUMBERS != 0:
            return None
        counts = np.diff(pool.first)
        most = int(counts.max())
        nothing = np.zeros(0, np.float32)
        empty = NearestPair(np.zeros(0, np.int32), nothing, nothing)
        results = [(empty, np.zeros(0, np.int32)) for _ in pairs]
        work = SharedWork(list(enumerate(pairs)))

        def ranges(count: int) -> list[tuple[int, int]]:
            return [(first, min(self.SIDE, count - first)) for first in range(0, count, self.SIDE)]

        def compare(program: GpuProgram) -> None:
            comparison = Comparison(program, pool.rows)
            rows, columns = BestLists(program, 2, most), BestLists(program, 1, most)
            for number, (i, j) in work:
                size_i, size_j = int(counts[i]), int(counts[j])
                rows.clear()
                columns.clear()
                for a in ranges(size_i):
                    for b in ranges(size_j):
                        similarity = comparison.compare(
                            (int(pool.first[i]) + a[0], a[1]), (int(pool.first[j]) + b[0], b[1])
                        )
                        pitch = Comparison.pitch(b[1])
                        rows.add(similarity, (pitch, 1), a, b)
                        columns.add(similarity, (1, pitch), b, a)
                value, index = rows.download()
                distance = np.maximum(2 - 2 * value[:, :size_i], 0)
                partner = index[0, :size_i]
                partner[partner == BestLists.NOTHING] = -1
                found = NearestPair(partner, distance[0], distance[1])
                best_of_second = columns.download()[1][0, :size_j]
                results[number] = found, best_of_second

        if self._run(min(len(self._devices), 1 + len(pairs) // 200), compare) is None:
            return None
        return results

    def _run(self, gpus: int, job: Callable[[GpuProgram], Any]) -> list[Any] | None:
        """Run a job on several GPUs, one thread each.

        Args:
            gpus: Number of GPUs.
            job: Function that takes the program of its GPU.

        Returns:
            Result of each GPU, or None if one of them fails.
        """

        def run(index: int) -> Any:
            with cupy.cuda.Device(index):
                return job(GpuProgram.on(index, "neighbors"))

        try:
            with ThreadPoolExecutor(gpus) as threads:
                return list(threads.map(run, [device.index for device in self._devices[:gpus]]))
        except Exception as error:
            print(f"Warning: the GPUs failed, the CPU matches instead ({error}).", file=sys.stderr)
            return None
