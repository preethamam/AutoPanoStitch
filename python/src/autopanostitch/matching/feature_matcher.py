"""Matching of features."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import cv2
import numpy as np

from autopanostitch.gpu.device_pool import DevicePool
from autopanostitch.images.image import Image, ImagePair
from autopanostitch.settings.settings import MatchingSettings, Settings
from autopanostitch.utils.kernels import Jit, Kernels, Runtime
from autopanostitch.utils.random_stream import RandomStream

from .flann_search import FlannSearch
from .kd_tree import KdTree
from .neighbors import DescriptorPool, ExactSearch, NearestPair, Neighbors


class FeatureMatcher(ABC):
    """Finds features that look alike in two images. The matches still contain errors."""

    @staticmethod
    def create(settings: Settings, devices: DevicePool) -> FeatureMatcher:
        """Create the matcher chosen by the settings group ``matching``.

        Args:
            settings: Settings of the program.
            devices: GPUs that can be used.

        Returns:
            Matcher.
        """
        seed = settings.verification.seed
        if not settings.matching.pairwise:
            return GlobalMatcher(settings.matching, seed, devices)
        if settings.matching.use_opencv:
            return OpenCvMatcher(settings.matching, seed, devices)
        return OwnMatcher(settings.matching, seed)

    def match(self, images: Sequence[Image]) -> list[ImagePair]:
        """Match the features of all images.

        Args:
            images: Images with their features.

        Returns:
            All image pairs with their matches, in the order of `ImagePair.all`.
        """
        return self._match_pool(DescriptorPool([image.features for image in images]))

    @abstractmethod
    def _match_pool(self, pool: DescriptorPool) -> list[ImagePair]:
        """Match the descriptors of all images.

        Args:
            pool: Descriptors of all images.

        Returns:
            All image pairs with their matches, in the order of `ImagePair.all`.
        """


class FilterKernels(Kernels):
    """Ratio test of the global matching."""

    @Jit.serial
    def ratio_test(index, distance, image_of, first, max_ratio):
        """Keep neighbors that are clearly closer than the next one.

        Neighbors in the image of the feature itself are ignored, and each feature gets at most one
        match per image.

        Args:
            index: Neighbors of each descriptor, -1 for none (int32 array, descriptors x k).
            distance: Distances of the neighbors (float32 array, descriptors x k).
            image_of: Image of each descriptor (int array).
            first: First descriptor of each image, and the number of all (int array, images + 1).
            max_ratio: Largest ratio of the distances of a neighbor and the next one (float).

        Returns:
            Pair number, feature of image i and feature of image j of each match (int array, matches
            x 3).
        """
        count, k = index.shape
        found = np.empty((count * (k - 1), 3), np.int64)
        used = 0
        last_query = np.full(first.size, -1)  # that matched each image
        for query in range(count):
            own = image_of[query]
            previous = -1
            previous_distance = np.float32(0)
            for n in range(k):
                neighbor = index[query, n]
                if neighbor < 0 or image_of[neighbor] == own:
                    continue
                value = distance[query, n]
                if previous >= 0:
                    ratio = previous_distance / max(value, np.float32(2.0**-23))
                    other = image_of[previous]
                    if np.float64(ratio) <= max_ratio and last_query[other] != query:
                        last_query[other] = query
                        here, there = query - first[own], previous - first[other]
                        i, j = own, other
                        if own > other:
                            here, there = there, here
                            i, j = other, own
                        found[used, 0] = i + j * (j - 1) // 2
                        found[used, 1], found[used, 2] = here, there
                        used += 1
                previous = neighbor
                previous_distance = value
        return found[:used].copy()


class GlobalMatcher(FeatureMatcher):
    """Searches the features of all images together, as in the paper.

    A match has to be clearly closer than the next feature of another image.
    """

    def __init__(self, settings: MatchingSettings, seed: int, devices: DevicePool) -> None:
        """Initialize the matcher.

        Args:
            settings: Settings of the matching.
            seed: Seed of the random numbers.
            devices: GPUs that can be used.
        """
        self._k = settings.k
        self._max_ratio = settings.max_ratio
        self._compares_all = settings.brute_force
        self._uses_gpu = settings.use_gpu
        self._seed = seed
        self._devices = devices

    def _match_pool(self, pool: DescriptorPool) -> list[ImagePair]:
        """See the base class."""
        pairs = ImagePair.all(pool.images)
        if not pairs or len(pool) == 0:
            return pairs
        found = self.search(pool)
        # A match is listed twice if both features find each other
        matches = FilterKernels.ratio_test(
            found.index, found.distance, pool.image_of_each(), pool.first, self._max_ratio
        )
        matches = matches[np.argsort(matches[:, 0], kind="stable")]
        limits = np.searchsorted(matches[:, 0], np.arange(len(pairs) + 1))
        for number, pair in enumerate(pairs):
            part = matches[limits[number] : limits[number + 1], 1:]
            pair.matches = part.astype(np.int32)
        return pairs

    def search(self, pool: DescriptorPool) -> Neighbors:
        """Find the neighbors with FLANN, or exact ones on the GPUs or on the CPU.

        Args:
            pool: Descriptors of all images.

        Returns:
            The k nearest descriptors of every descriptor.
        """
        if not self._compares_all:
            return FlannSearch.search(pool, self._k, self._seed)
        if self._uses_gpu and self._devices:
            from autopanostitch.gpu.gpu_neighbors import GpuNeighbors

            found = GpuNeighbors(self._devices).search(pool, self._k)
            if found is not None:
                return found
        return ExactSearch.search(pool.rows, pool.rows, self._k)


class PairwiseMatcher(FeatureMatcher):
    """Base class of the matchers that compare the features of every two images."""

    #: Whether the search of one pair runs in one thread, so that several pairs run at once.
    _pairs_in_threads = False

    def __init__(self, settings: MatchingSettings, seed: int) -> None:
        """Initialize the matcher.

        Args:
            settings: Settings of the matching.
            seed: Seed of the random numbers.
        """
        self._max_ratio = settings.max_ratio
        self._threshold = settings.threshold
        self._is_exhaustive = settings.method == "Exhaustive"
        self._seed = seed

    def _match_pool(self, pool: DescriptorPool) -> list[ImagePair]:
        """See the base class."""
        pairs = ImagePair.all(pool.images)

        def match(pair: ImagePair) -> None:
            first, second = pool.of_image(pair.i), pool.of_image(pair.j)
            if len(first) > 0 and len(second) > 0:
                random = RandomStream.for_pair(self._seed, pair.i, pair.j)
                pair.matches = self._match_pair(first, second, random)

        if self._pairs_in_threads:
            Runtime.map(match, pairs)
        else:
            for pair in pairs:
                match(pair)
        return pairs

    @abstractmethod
    def _match_pair(
        self, first: np.ndarray, second: np.ndarray, random: RandomStream
    ) -> np.ndarray:
        """Match two images that have features.

        Args:
            first: Descriptors of the first image, one per row.
            second: Descriptors of the second image, one per row.
            random: Random numbers of this pair.

        Returns:
            One match per row: feature of the first and of the second image.
        """


class OpenCvMatcher(PairwiseMatcher):
    """Uses the functions of OpenCV that matchFeatures of MATLAB uses, and its rules.

    With a GPU, the features made of numbers are compared there, as in the MATLAB version; the
    result is that of the exhaustive search.
    """

    _pairs_in_threads = True

    def __init__(self, settings: MatchingSettings, seed: int, devices: DevicePool) -> None:
        """Initialize the matcher.

        Args:
            settings: Settings of the matching.
            seed: Seed of the random numbers.
            devices: GPUs that can be used.
        """
        super().__init__(settings, seed)
        self._uses_gpu = settings.use_gpu
        self._devices = devices

    def _match_pool(self, pool: DescriptorPool) -> list[ImagePair]:
        """See the base class."""
        if self._uses_gpu and self._devices and not pool.is_binary and len(pool) > 0:
            from autopanostitch.gpu.gpu_neighbors import GpuNeighbors

            pairs = ImagePair.all(pool.images)
            results = GpuNeighbors(self._devices).compare(pool, [(p.i, p.j) for p in pairs])
            if results is not None:
                for pair, (found, best_of_second) in zip(pairs, results, strict=True):
                    clear = self._clear(found, self._limit(pool.rows))
                    pair.matches = self._mutual(found, clear, best_of_second)
                return pairs
        return super()._match_pool(pool)

    def _match_pair(
        self, first: np.ndarray, second: np.ndarray, random: RandomStream
    ) -> np.ndarray:
        """See the base class."""
        # FLANN takes its random numbers from here; every thread has its own state
        cv2.setRNGSeed(1 + random.below(1 << 30))
        found = self._nearest(first, second, 2)
        clear = self._clear(found, self._limit(first))
        # The other direction, only for the features with a clear match
        wanted = np.unique(found.partner[clear])
        best_of_second = np.full(len(second), -1, np.int32)
        if len(wanted) > 0:
            best_of_second[wanted] = self._nearest(second[wanted], first, 1).partner
        return self._mutual(found, clear, best_of_second)

    def _nearest(self, queries: np.ndarray, rows: np.ndarray, count: int) -> NearestPair:
        """Find one or two nearest rows of each query.

        Args:
            queries: Descriptors, one per row.
            rows: Descriptors that are searched, one per row.
            count: Number of neighbors, 1 or 2.

        Returns:
            Nearest rows; the second distance is infinite if it was not searched.
        """
        is_binary = rows.dtype == np.uint8
        count = min(count, len(rows))
        if self._is_exhaustive:
            kind = cv2.NORM_HAMMING if is_binary else cv2.NORM_L2SQR
            distance, index = cv2.batchDistance(
                queries, rows, cv2.CV_32S if is_binary else cv2.CV_32F, normType=kind, K=count
            )
        else:
            options: dict[str, bool | int | float | str]
            options = {"algorithm": 5 if is_binary else 1}
            tree = cv2.flann.Index(np.ascontiguousarray(rows), options, 9 if is_binary else 1)
            index, distance = tree.knnSearch(queries, count, params={})
        index = np.asarray(index, np.int32).reshape(len(queries), count)
        found = np.full((len(queries), 2), np.inf, np.float32)
        found[:, :count] = np.asarray(distance).reshape(len(queries), count)
        is_missing = (index < 0) | (index >= len(rows))
        found[:, :count][is_missing] = np.inf
        partner = np.where(is_missing[:, 0], -1, index[:, 0])
        return NearestPair(partner, found[:, 0], found[:, 1])

    def _limit(self, rows: np.ndarray) -> float:
        """Compute the largest distance of a match.

        Args:
            rows: Descriptors, one per row.

        Returns:
            The threshold in percent of the largest possible distance.
        """
        if rows.dtype == np.uint8:
            return float(np.floor(8 * rows.shape[1] * self._threshold / 100 + 0.5))
        return float(np.float32(4 * self._threshold / 100))  # squared, for unit vectors

    def _clear(self, found: NearestPair, limit: float) -> np.ndarray:
        """Find features whose partner is near and clearly closer than the second one.

        Args:
            found: Two nearest features of each feature.
            limit: Largest distance of a match.

        Returns:
            Flag for each feature.
        """
        is_near = (found.partner >= 0) & (found.nearest <= limit)
        if self._max_ratio >= 1:
            return is_near
        # MATLAB divides in single precision: a Hamming ratio of 24 / 40 is a little above 0.6
        ratio = found.nearest / np.maximum(found.second, np.float32(1e-6))
        is_unique = (found.second >= np.float32(1e-6)) & (
            ratio.astype(np.float64) <= self._max_ratio
        )
        result: np.ndarray = is_near & (is_unique | np.isinf(found.second))
        return result

    @staticmethod
    def _mutual(found: NearestPair, clear: np.ndarray, best_of_second: np.ndarray) -> np.ndarray:
        """Keep the clear matches whose partner finds them, too.

        Args:
            found: Two nearest features of each feature of the first image.
            clear: Flag for each feature of the first image.
            best_of_second: Nearest feature of the first image for each feature of the second one.

        Returns:
            One match per row: feature of the first and of the second image.
        """
        here = np.flatnonzero(clear)
        there = found.partner[here]
        matches = np.column_stack([here, there]).astype(np.int32)
        result: np.ndarray = matches[best_of_second[there] == here]
        return result


class OwnMatcher(PairwiseMatcher):
    """Compares the features of two images with own code.

    It is matchFeaturesScratch in the MATLAB version.
    """

    #: Dimensions that the search with principal components keeps.
    COMPONENTS = 48
    #: Largest number of features of the second image that ``subsetpdist2`` compares.
    LARGEST_SUBSET = 12000

    def __init__(self, settings: MatchingSettings, seed: int) -> None:
        """Initialize the matcher.

        Args:
            settings: Settings of the matching.
            seed: Seed of the random numbers.
        """
        super().__init__(settings, seed)
        self._search = settings.nearest_neighbor

    def _match_pair(
        self, first: np.ndarray, second: np.ndarray, random: RandomStream
    ) -> np.ndarray:
        """See the base class."""
        if first.dtype == np.uint8:
            return self._keep_unique(self._nearest_bits(first, second), self._max_ratio)
        found = self._nearest_numbers(first, second, random)
        return self._keep_unique(found, self._max_ratio**2)  # squared distances

    def _nearest_numbers(
        self, first: np.ndarray, second: np.ndarray, random: RandomStream
    ) -> NearestPair:
        """Find the two nearest features with the method of the settings.

        Args:
            first: Descriptors of the first image (float32), one per row.
            second: Descriptors of the second image (float32), one per row.
            random: Random numbers of this pair.

        Returns:
            Two nearest features of the second image for each feature of the first one.
        """
        if not self._is_exhaustive:
            if self._search == "kdtree":
                return KdTree(second).two_nearest(first)
            if self._search == "pca2nn" and first.shape[1] > self.COMPONENTS:
                first, second = self._principal_components(first, second)
            if self._search == "subsetpdist2" and len(second) > self.LARGEST_SUBSET:
                # A random part of the second image, if it has very many features
                chosen = random.permutation(len(second), self.LARGEST_SUBSET)
                found = ExactSearch.two_nearest(first, second[chosen])
                found.partner = chosen[found.partner].astype(np.int32)
                return found
        return ExactSearch.two_nearest(first, second)

    @classmethod
    def _principal_components(
        cls, first: np.ndarray, second: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Project both sets on the main directions of the second one.

        Args:
            first: Descriptors of the first image, one per row.
            second: Descriptors of the second image, one per row.

        Returns:
            Both sets with `COMPONENTS` columns and rows of unit length.
        """
        center = second.mean(axis=0)
        centered = second - center
        _, directions = np.linalg.eigh(centered.T @ centered)
        basis = directions[:, -cls.COMPONENTS :]
        projected = [(rows - center) @ basis for rows in (first, second)]
        for rows in projected:
            rows /= np.linalg.norm(rows, axis=1, keepdims=True) + np.float32(2.0**-23)
        return projected[0].astype(np.float32), projected[1].astype(np.float32)

    @staticmethod
    def _nearest_bits(first: np.ndarray, second: np.ndarray) -> NearestPair:
        """Find the two nearest features by their Hamming distances.

        Args:
            first: Descriptors of the first image (uint8), one per row.
            second: Descriptors of the second image (uint8), one per row.

        Returns:
            Two nearest features, with distances in percent of the number of bits.
        """
        found = ExactSearch.two_nearest(first, second)
        bits = np.float32(8 * first.shape[1])
        is_open = ~np.isfinite(found.second) | (found.second == 0)
        found.second = np.where(is_open, bits, found.second) * (np.float32(100) / bits)
        found.nearest = found.nearest * (np.float32(100) / bits)
        return found

    def _keep_unique(self, found: NearestPair, max_ratio: float) -> np.ndarray:
        """Apply the limits and keep only the closest match of each feature of the second image.

        Args:
            found: Two nearest features of each feature of the first image.
            max_ratio: Largest ratio of both distances.

        Returns:
            One match per row: feature of the first and of the second image.
        """
        second = found.second.astype(np.float64)
        is_good = (
            np.isfinite(second)
            & (found.nearest <= max_ratio * second)
            & (found.nearest <= self._threshold)
        )
        kept = np.flatnonzero(is_good)
        kept = kept[np.argsort(found.nearest[kept], kind="stable")]
        _, first_use = np.unique(found.partner[kept], return_index=True)
        kept = kept[np.sort(first_use)]
        return np.column_stack([kept, found.partner[kept]]).astype(np.int32)
