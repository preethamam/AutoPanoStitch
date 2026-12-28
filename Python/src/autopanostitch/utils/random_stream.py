"""Random numbers that are the same in every run, on every system and in every thread."""

from __future__ import annotations

import numpy as np

from .kernels import Jit, Kernels


class RandomKernels(Kernels):
    """SplitMix64. The state is an array with one number, so that compiled code can advance it."""

    @Jit.serial
    def advance(state):
        state[0] += np.uint64(0x9E3779B97F4A7C15)
        z = state[0]
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))

    @Jit.serial
    def start(state, seed, substream):
        state[0] = seed
        state[0] = RandomKernels.advance(state) ^ (substream * np.uint64(0xD1342543DE82EF95))
        state[0] = RandomKernels.advance(state)

    @Jit.serial
    def below(state, n):
        # Multiplying the upper 32 bits is fast; its bias is below 1e-6 for all lists used here
        upper = RandomKernels.advance(state) >> np.uint64(32)
        return np.int64((upper * np.uint64(n)) >> np.uint64(32))

    @Jit.serial
    def uniform(state, result):
        for k in range(result.size):
            result[k] = np.float64(RandomKernels.advance(state) >> np.uint64(11)) * 2.0**-53

    @Jit.serial
    def sample(state, n, result):
        """Fill `result` with different numbers below n."""
        for k in range(result.size):
            is_new = False
            while not is_new:
                result[k] = RandomKernels.below(state, n)
                is_new = True
                for other in range(k):
                    if result[other] == result[k]:
                        is_new = False

    @Jit.serial
    def permutation(state, n, count):
        numbers = np.arange(n)
        for k in range(count):
            other = k + RandomKernels.below(state, n - k)
            numbers[k], numbers[other] = numbers[other], numbers[k]
        return numbers[:count].copy()


class RandomStream:
    """Independent stream of random numbers."""

    def __init__(self, seed: int, substream: int = 0) -> None:
        #: State for compiled code.
        self.state = np.zeros(1, np.uint64)
        RandomKernels.start(self.state, np.uint64(seed), np.uint64(substream))

    @classmethod
    def for_pair(cls, seed: int, i: int, j: int) -> RandomStream:
        """Stream of an image pair i < j, independent of the order in which pairs are processed."""
        return cls(seed, 1 + i + j * (j - 1) // 2)

    def below(self, n: int) -> int:
        """Whole number from 0 to n - 1."""
        return int(RandomKernels.below(self.state, n))

    def uniform(self, count: int) -> np.ndarray:
        """Numbers from 0 up to 1."""
        result = np.empty(count)
        RandomKernels.uniform(self.state, result)
        return result

    def permutation(self, n: int, count: int) -> np.ndarray:
        """Return `count` different numbers below n in random order."""
        result: np.ndarray = RandomKernels.permutation(self.state, n, count)
        return result
