"""Removal of matches that are clearly wrong."""

from __future__ import annotations

import numpy as np

from autopanostitch.utils.kernels import Jit, Kernels
from autopanostitch.utils.random_stream import RandomKernels, RandomStream


class OutlierKernels(Kernels):
    """With complex numbers a similarity is target = turn * source + shift."""

    TRIALS = 500
    MAX_OFFSET = 0.4  # of the image size; correct matches reach 0.24

    @Jit.serial
    def measure(source, target, turn, shift, errors):
        for k in range(errors.size):
            errors[k] = abs(target[k] - (turn * source[k] + shift))

    @Jit.serial
    def find(source, target, long_side, state):
        count = source.size
        errors = np.zeros(count)
        best, best_turn, best_shift = np.inf, 0j, 0j
        # Similarity through two matches with the smallest median error
        for _ in range(OutlierKernels.TRIALS):
            a, b = RandomKernels.below(state, count), RandomKernels.below(state, count)
            if abs(source[a] - source[b]) <= 1:
                continue
            turn = (target[a] - target[b]) / (source[a] - source[b])
            shift = target[a] - turn * source[a]
            OutlierKernels.measure(source, target, turn, shift, errors)
            middle = np.median(errors)
            if middle < best:
                best, best_turn, best_shift = middle, turn, shift
        if not np.isfinite(best):
            return np.zeros(count, np.bool_)

        # Least-squares fit to the matches near it
        OutlierKernels.measure(source, target, best_turn, best_shift, errors)
        near = np.flatnonzero(errors <= max(3 * best, 3.0))
        if near.size >= 3:
            mean_source, mean_target = np.mean(source[near]), np.mean(target[near])
            product, square = 0j, 0.0
            for k in near:
                offset = source[k] - mean_source
                product += np.conj(offset) * (target[k] - mean_target)
                square += offset.real**2 + offset.imag**2
            if square > 0:
                turn = product / square
                shift = mean_target - turn * mean_source
                OutlierKernels.measure(source, target, turn, shift, errors)
        return errors > OutlierKernels.MAX_OFFSET * long_side


class OutlierFilter:
    """Finds wrong matches that a homography bent itself to fit.

    They are far away from the similarity (shift, rotation and scale) that fits most matches.
    """

    @staticmethod
    def find_extreme(source: np.ndarray, target: np.ndarray, long_side: int) -> np.ndarray:
        """One flag per match; `long_side` is the larger side of the images in pixels."""
        if len(source) == 0:
            return np.zeros(0, np.bool_)
        a, b = (points[:, 0] + 1j * points[:, 1] for points in (source, target))
        result: np.ndarray = OutlierKernels.find(a, b, long_side, RandomStream(0).state)
        return result
