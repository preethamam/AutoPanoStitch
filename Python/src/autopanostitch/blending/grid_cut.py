"""Minimum cut of a grid."""

from __future__ import annotations

import numpy as np

from autopanostitch.utils.kernels import Jit, Kernels


class GridCut(Kernels):
    """Minimum cut between two groups of pixels, each connected to its four neighbors.

    It pushes as much flow as possible from the first group toward the second one, as in
    Goldberg and Tarjan, "A New Approach to the Maximum-Flow Problem" (JACM 1988), with the
    exact distances of Cherkassky and Goldberg, "On Implementing the Push-Relabel Method for
    the Maximum Flow Problem" (Algorithmica 1997).

    The second side is the set of pixels from which something can still flow to the second
    group. It is the same for every maximum flow, so the result does not depend on the method.

    The directions are right, down, left and up. The capacity of a pixel in a direction is what
    can still flow to that neighbor.
    """

    NONE, FIRST, SECOND = 0, 1, 2  # sides
    #: Raised pixels, relative to the number of pixels, after which all distances are renewed.
    RENEWAL = 0.2

    @Jit.serial
    def measure(capacity, distance, reached, used, ends, offset):
        """Compute the exact number of steps from each pixel to the second group.

        Pixels that cannot reach it get the number of all pixels as their distance.

        Args:
            capacity: What can still flow in each direction (int32 array, pixels x 4).
            distance: Distances, changed in place (int32 array, pixels).
            reached: Pixels with a distance, those of the second group first; changed in place
                (int32 array, pixels).
            used: How many pixels of `reached` have a distance before the call (int).
            ends: Number of pixels of the second group (int).
            offset: Index step to the neighbor in each direction (int array, 4).

        Returns:
            How many pixels of `reached` have a distance now.
        """
        far = distance.size
        for k in range(used):
            distance[reached[k]] = far
        used = ends
        for k in range(ends):
            distance[reached[k]] = 0
        following = 0
        while following < used:
            pixel = np.int64(reached[following])
            following += 1
            for direction in range(4):
                other = pixel + offset[direction]
                if distance[other] == far and capacity[other, direction ^ 2] > 0:
                    distance[other] = distance[pixel] + 1
                    reached[used] = other
                    used += 1
        return used

    @Jit.serial
    def solve(capacity, side, width):
        """Cut the grid.

        The outermost rows and columns must be empty and without capacity, so that every neighbor of
        a pixel exists.

        Args:
            capacity: What can flow in each direction, changed in place (int32 array, pixels x 4).
            side: At the start, the pixels whose side is fixed. At the end it is `SECOND` for the
                pixels of the second side; all others belong to the first one (uint8 array, pixels).
            width: Number of columns with the empty border (int).
        """
        size = side.size
        far = size
        offset = np.array([1, width, -1, -width])
        excess = np.zeros(size, np.int32)  # flow that has arrived and not left yet
        distance = np.full(size, far, np.int32)
        reached = np.empty(size, np.int32)
        ends = 0
        for pixel in range(size):
            if side[pixel] == GridCut.SECOND:
                reached[ends] = pixel
                ends += 1
            elif side[pixel] == GridCut.FIRST:
                distance[pixel] = far + 1  # nothing flows back
                for direction in range(4):
                    flow, other = capacity[pixel, direction], pixel + offset[direction]
                    if flow > 0 and side[other] != GridCut.FIRST:
                        excess[other] += flow
                        capacity[other, direction ^ 2] += flow
                        capacity[pixel, direction] = 0
        used = GridCut.measure(capacity, distance, reached, 0, ends, offset)

        # Pixels with flow that must go on, in a ring
        waiting = np.empty(size + 1, np.int32)
        is_waiting = np.zeros(size, np.bool_)
        first, last = 0, 0
        for k in range(ends, used):
            pixel = np.int64(reached[k])
            if excess[pixel] > 0:
                waiting[last] = pixel
                is_waiting[pixel] = True
                last += 1
        raised, most = 0, GridCut.RENEWAL * used
        while first != last:
            pixel = np.int64(waiting[first])
            first = first + 1 if first < size else 0
            is_waiting[pixel] = False
            rest = excess[pixel]
            while distance[pixel] < far:
                # Flow goes one step closer to the second group
                nearest = far
                for direction in range(4):
                    room = capacity[pixel, direction]
                    if room <= 0:
                        continue
                    other = pixel + offset[direction]
                    if distance[other] == distance[pixel] - 1:
                        flow = min(rest, room)
                        capacity[pixel, direction] = room - flow
                        capacity[other, direction ^ 2] += flow
                        rest -= flow
                        if distance[other] > 0:
                            excess[other] += flow
                            if not is_waiting[other]:
                                is_waiting[other] = True
                                waiting[last] = other
                                last = last + 1 if last < size else 0
                        if rest == 0:
                            break
                        if flow == room:
                            continue
                    nearest = min(nearest, distance[other])
                if rest == 0:
                    break
                distance[pixel] = min(nearest + 1, far)
                raised += 1
            excess[pixel] = rest
            if raised > most:
                raised = 0
                used = GridCut.measure(capacity, distance, reached, used, ends, offset)
        used = GridCut.measure(capacity, distance, reached, used, ends, offset)
        for k in range(used):
            side[reached[k]] = GridCut.SECOND
