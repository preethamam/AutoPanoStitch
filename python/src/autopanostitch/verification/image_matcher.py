"""Verification of the image pairs."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from autopanostitch.images.image import Image, ImagePair
from autopanostitch.images.image_resizer import ImageResizer
from autopanostitch.settings.settings import VerificationSettings
from autopanostitch.utils.kernels import Runtime
from autopanostitch.utils.message_log import MessageLog
from autopanostitch.utils.random_stream import RandomStream

from .homography_estimator import HomographyEstimator
from .outlier_filter import OutlierFilter


@dataclass
class MatchingResult:
    """Linked images."""

    #: Pairs that were compared, with all of their matches.
    candidates: list[ImagePair]
    #: Verified pairs with their correct matches and homographies.
    links: list[ImagePair]
    #: Number of the connected group of each image, from 0.
    components: list[int]


class Similarity:
    """Recognizes two images that really show the same, from copies of a quarter of the size."""

    BLOCK = 4

    def __init__(self, images: Sequence[Image]) -> None:
        """Initialize the comparison.

        Args:
            images: Images that can be compared.
        """
        self._images = images
        self._small: dict[int, np.ndarray] = {}

    def correlation(self, i: int, j: int) -> float:
        """Compute the correlation of the brightness of two images of the same size.

        Args:
            i: Index of the first image.
            j: Index of the second image.

        Returns:
            Number from -1 to 1, NaN if an image has only one brightness.
        """
        a, b = (small - small.mean() for small in (self._copy(i), self._copy(j)))
        with np.errstate(divide="ignore", invalid="ignore"):
            return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))

    def _copy(self, image: int) -> np.ndarray:
        """Make a small gray copy of an image, once.

        Args:
            image: Index of the image.

        Returns:
            Mean brightness of each block.
        """
        if image not in self._small:
            gray = ImageResizer.gray(self._images[image].pixels).astype(np.float64)
            rows, columns = (np.arange(0, side, self.BLOCK) for side in gray.shape)
            total = np.add.reduceat(np.add.reduceat(gray, rows, axis=0), columns, axis=1)
            heights = np.diff(np.append(rows, gray.shape[0]))
            widths = np.diff(np.append(columns, gray.shape[1]))
            self._small[image] = total / np.outer(heights, widths)
        return self._small[image]


@dataclass
class Verified:
    """A pair that passed the check."""

    link: ImagePair
    #: Kept only to close a loop.
    is_weak: bool


class ImageMatcher:
    """Finds the images that belong together.

    It compares each image with those that share the most matches and accepts a pair if a
    homography explains enough of the matches, as in section 3.2 of the paper.
    """

    MAX_SHIFT = 1.0  # pixels; a static match moves less than this
    MIN_STATIC = 8  # fewer static matches cannot link two images
    MIN_SIMILARITY = 0.9  # correlation of two images that really coincide
    MIN_LINKS = 4  # between two images that a weak pair may connect

    def __init__(self, settings: VerificationSettings) -> None:
        """Initialize the matcher.

        Args:
            settings: Settings of the verification.
        """
        self._max_candidates = settings.max_candidates
        self._seed = settings.seed
        self._estimator = HomographyEstimator.create(settings)

    def match(
        self, images: Sequence[Image], pairs: Sequence[ImagePair], log: MessageLog
    ) -> MatchingResult:
        """Check the pairs that share the most matches.

        Args:
            images: Images with their features.
            pairs: All image pairs with their matches.
            log: Receives the messages.

        Returns:
            Linked images.
        """
        # Captions and logos printed on the images must not align them
        pairs = self._drop_static_matches(images, pairs, log)
        candidates = self._select_candidates(pairs, len(images))
        saved = 100 * (1 - len(candidates) / max(len(pairs), 1))
        log.add(
            f"Image matching | Top-m filtering: {len(candidates)} pairs instead of "
            f"{len(pairs)} pairwise image matches ({saved:.1f}% reduction)"
        )
        candidates = [pair for pair in candidates if len(pair.matches) >= 4]
        found = Runtime.map(lambda pair: self._verify(pair, images), candidates)
        links = self._close_loops([entry for entry in found if entry], len(images), log)
        return MatchingResult(candidates, links, self.connected_components(links, len(images)))

    @staticmethod
    def points(images: Sequence[Image], pair: ImagePair) -> tuple[np.ndarray, np.ndarray]:
        """Get the matched points of a pair.

        Args:
            images: Images with their features.
            pair: Image pair with its matches.

        Returns:
            Points in the images i and j, rows x, y.
        """
        first, second = images[pair.i].features.keypoints, images[pair.j].features.keypoints
        return (
            first[pair.matches[:, 0]].astype(np.float64),
            second[pair.matches[:, 1]].astype(np.float64),
        )

    @classmethod
    def _drop_static_matches(
        cls, images: Sequence[Image], pairs: Sequence[ImagePair], log: MessageLog
    ) -> list[ImagePair]:
        """Remove matches at the same position in both images, such as captions and logos.

        They stay if the two images look alike.

        Args:
            images: Images with their features.
            pairs: Image pairs with their matches.
            log: Receives a message if matches were removed.

        Returns:
            Image pairs in the same order.
        """
        similarity = Similarity(images)
        result, changed, dropped = [], 0, 0
        for pair in pairs:
            result.append(pair)
            same_size = images[pair.i].size == images[pair.j].size
            if len(pair.matches) < cls.MIN_STATIC or not same_size:
                continue
            first, second = cls.points(images, pair)
            is_static = np.linalg.norm(first - second, axis=1) < cls.MAX_SHIFT
            count = int(np.count_nonzero(is_static))
            if count < cls.MIN_STATIC:
                continue
            if not similarity.correlation(pair.i, pair.j) < cls.MIN_SIMILARITY:
                continue
            result[-1] = ImagePair(pair.i, pair.j, pair.matches[~is_static])
            dropped += count
            changed += 1
        if changed > 0:
            log.add(
                f"Image matching | Ignored {dropped} static matches (caption or logo) in "
                f"{changed} image pairs"
            )
        return result

    def _select_candidates(self, pairs: Sequence[ImagePair], count: int) -> list[ImagePair]:
        """Choose the pairs that are among the best of one of their images.

        Args:
            pairs: Image pairs with their matches.
            count: Number of images.

        Returns:
            Chosen pairs in the same order.
        """
        matches = np.zeros((count, count), np.int64)
        for pair in pairs:
            matches[pair.i, pair.j] = matches[pair.j, pair.i] = len(pair.matches)
        best = np.argsort(-matches, axis=1, kind="stable")[
            :, : min(self._max_candidates, count - 1)
        ]
        is_candidate = np.zeros((count, count), np.bool_)
        np.put_along_axis(is_candidate, best, True, axis=1)
        is_candidate |= is_candidate.T
        return [pair for pair in pairs if is_candidate[pair.i, pair.j]]

    def _verify(self, pair: ImagePair, images: Sequence[Image]) -> Verified | None:
        """Check one pair.

        Args:
            pair: Image pair with its matches.
            images: Images with their features.

        Returns:
            Pair with its correct matches and homography, or None if it is not accepted.
        """
        random = RandomStream.for_pair(self._seed, pair.i, pair.j)
        target, source = self.points(images, pair)
        found = self._estimator.estimate(source, target, random)
        if found is None:
            return None
        used = np.flatnonzero(found.is_inlier)
        homography = found.matrix
        is_weak = False
        if len(used) <= 8 + 0.3 * len(pair.matches):
            # Count each match once, in case the matcher lists it twice
            inliers = len(np.unique(pair.matches[used], axis=0))
            is_weak = inliers >= 30 and inliers > 8 + 0.1 * len(np.unique(pair.matches, axis=0))
            if not is_weak:
                return None

        # Drop wrong matches that the homography bent itself to fit
        long_side = max(*images[pair.i].size, *images[pair.j].size)
        is_extreme = OutlierFilter.find_extreme(source[used], target[used], long_side)
        if is_extreme.any() and np.count_nonzero(~is_extreme) >= 4:
            used = used[~is_extreme]
            refined = self._estimator.estimate(source[used], target[used], random)
            if refined is not None:
                used = used[refined.is_inlier]
                homography = refined.matrix
            if len(used) == 0:
                return None
        return Verified(ImagePair(pair.i, pair.j, pair.matches[used], homography), is_weak)

    @classmethod
    def _close_loops(
        cls, verified: Sequence[Verified], count: int, log: MessageLog
    ) -> list[ImagePair]:
        """Keep all strong pairs, and the weak ones that connect two distant ends of a chain.

        Args:
            verified: Pairs that passed the check.
            count: Number of images.
            log: Receives a message for each weak pair that is kept.

        Returns:
            Links between the images.
        """
        neighbors: list[list[int]] = [[] for _ in range(count)]
        for entry in verified:
            if not entry.is_weak:
                neighbors[entry.link.i].append(entry.link.j)
                neighbors[entry.link.j].append(entry.link.i)
        links = []
        for entry in verified:
            link = entry.link
            if entry.is_weak:
                if cls._count_links(neighbors, link.i, link.j) < cls.MIN_LINKS:
                    continue
                log.add(
                    f"Image matching | Loop closure: kept weak pair {link.i + 1}-{link.j + 1} "
                    f"({len(link.matches)} inliers)"
                )
            links.append(link)
        return links

    @staticmethod
    def _count_links(neighbors: Sequence[Sequence[int]], start: int, end: int) -> int:
        """Count the links between two images.

        Args:
            neighbors: Linked images of each image.
            start: Index of the first image.
            end: Index of the second image.

        Returns:
            Length of the shortest chain, -1 if they are not connected.
        """
        distance = {start: 0}
        waiting = deque([start])
        while waiting:
            at = waiting.popleft()
            for following in neighbors[at]:
                if following not in distance:
                    distance[following] = distance[at] + 1
                    waiting.append(following)
        return distance.get(end, -1)

    @staticmethod
    def connected_components(links: Sequence[ImagePair], count: int) -> list[int]:
        """Find the groups of images that are connected by links.

        Args:
            links: Links between the images.
            count: Number of images.

        Returns:
            Number of the group of each image, in the order of their first images.
        """
        parent = list(range(count))

        def root(image: int) -> int:
            while parent[image] != image:
                image = parent[image]
            return image

        for link in links:
            a, b = root(link.i), root(link.j)
            parent[max(a, b)] = min(a, b)
        numbers: dict[int, int] = {}
        return [numbers.setdefault(root(image), len(numbers)) for image in range(count)]
