"""Calculations for single pixels.

The kernels of the GPUs contain the same formulas, see blending.cu; change both together. All
numbers have single precision, so that both give the same result.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numba import prange

from autopanostitch.utils.kernels import Jit, Kernels


class Rays(NamedTuple):
    """Rays through a part of the canvas in the form [sx * cy, sy, cx * cy + cz].

    sx and cx belong to one coordinate of the surface, cy, sy and cz to the other one. Round
    projections have an own depth instead of cz and a mask for every pixel; the arrays are empty
    for the others.
    """

    sx: np.ndarray
    cx: np.ndarray
    cy: np.ndarray
    sy: np.ndarray
    cz: np.ndarray
    depth: np.ndarray
    visible: np.ndarray
    is_transposed: bool

    @classmethod
    def of(
        cls,
        sx: np.ndarray,
        cx: np.ndarray | float,
        cy: np.ndarray | float,
        sy: np.ndarray,
        cz: np.ndarray | float = 0,
        depth: np.ndarray | None = None,
        visible: np.ndarray | None = None,
    ) -> Rays:
        """Rays with numbers of single precision; single numbers count for all pixels."""
        a, b = len(sx), len(sy)
        parts = ((sx, a), (cx, a), (cy, b), (sy, b), (cz, b))
        x, z, down, up, back = (
            np.array(np.broadcast_to(values, count), np.float32) for values, count in parts
        )
        nothing = np.zeros((0, 0))
        depth = np.ascontiguousarray(nothing if depth is None else depth, np.float32)
        visible = np.ascontiguousarray(nothing if visible is None else visible, np.uint8)
        return cls(x, z, down, up, back, depth, visible, False)


class Frame(NamedTuple):
    """Mapping from rays to the pixels of an image, and the weight of these pixels."""

    #: Matrix, row by row.
    m: np.ndarray
    height: np.float32
    width: np.float32
    #: Pixels far from the optical axis weigh less.
    weighs_angle: bool
    #: The weight falls to the borders of the image.
    feathers: bool


class PixelKernels(Kernels):
    """Position and color of single pixels."""

    @Jit.inlined
    def project(rays, frame, x, y):
        """Position u, v of the canvas pixel (x, y) in an image, and its weight.

        The weight is 0 outside of the image.
        """
        one, two = np.float32(1), np.float32(2)
        smallest_depth, smallest_weight = np.float32(1e-6), np.float32(1e-4)
        x, y = np.int64(x), np.int64(y)  # the counter of a parallel loop has no sign
        a, b = (y, x) if rays.is_transposed else (x, y)
        ray_x = rays.sx[a] * rays.cy[b]
        ray_y = rays.sy[b]
        ray_z = rays.cx[a] * rays.cy[b] + (rays.depth[y, x] if rays.depth.size > 0 else rays.cz[b])
        m = frame.m
        depth = m[6] * ray_x + m[7] * ray_y + m[8] * ray_z
        is_inside = depth > smallest_depth
        if rays.visible.size > 0:
            is_inside = is_inside and rays.visible[y, x] != 0
        depth = max(depth, smallest_depth)
        u = (m[0] * ray_x + m[1] * ray_y + m[2] * ray_z) / depth
        v = (m[3] * ray_x + m[4] * ray_y + m[5] * ray_z) / depth
        right, bottom = frame.width - one, frame.height - one
        if not (is_inside and u >= 0 and u <= right and v >= 0 and v <= bottom):
            return u, v, np.float32(0)
        weight = one
        if frame.weighs_angle:
            weight = depth * depth / (ray_x * ray_x + ray_y * ray_y + ray_z * ray_z)
        if frame.feathers:
            half_width, half_height = max(right, one) / two, max(bottom, one) / two
            weight *= (one - abs(u - half_width) / half_width) * (
                one - abs(v - half_height) / half_height
            )
        return u, v, max(weight, smallest_weight)

    @Jit.serial
    def mark_inside(rays, frame, y, left, inside):
        """Whether the pixels of a row from `left` on belong to the image, as in `project`.

        There are no branches in the loop, so that the compiler can use vector instructions.
        """
        if rays.is_transposed or rays.depth.size > 0 or rays.visible.size > 0:
            for x in range(inside.size):
                inside[x] = PixelKernels.project(rays, frame, left + x, y)[2] > 0
            return
        smallest, zero = np.float32(1e-6), np.float32(0)
        right, bottom = frame.width - np.float32(1), frame.height - np.float32(1)
        sx, cx = rays.sx[left : left + inside.size], rays.cx[left : left + inside.size]
        cy, ray_y, cz = rays.cy[y], rays.sy[y], rays.cz[y]
        m0, m1, m2, m3, m4, m5, m6, m7, m8 = frame.m
        for x in range(inside.size):
            ray_x, ray_z = sx[x] * cy, cx[x] * cy + cz
            depth = m6 * ray_x + m7 * ray_y + m8 * ray_z
            is_inside = depth > smallest
            depth = max(depth, smallest)
            u = (m0 * ray_x + m1 * ray_y + m2 * ray_z) / depth
            v = (m3 * ray_x + m4 * ray_y + m5 * ray_z) / depth
            inside[x] = is_inside & (u >= zero) & (u <= right) & (v >= zero) & (v <= bottom)

    @Jit.inlined
    def sample(image, frame, u, v, to_unit):
        """Bilinear color at a position of the image `frame`; `image` can be smaller."""
        one, half, zero = np.float32(1), np.float32(0.5), np.float32(0)
        height, width = image.shape[0], image.shape[1]
        u = (u + half) * (np.float32(width) / frame.width) - half
        v = (v + half) * (np.float32(height) / frame.height) - half
        u = min(max(u, zero), np.float32(width - 1))
        v = min(max(v, zero), np.float32(height - 1))
        x, y = max(min(int(u), width - 2), 0), max(min(int(v), height - 2), 0)
        u -= np.float32(x)
        v -= np.float32(y)
        right, below = min(x + 1, width - 1), min(y + 1, height - 1)
        w00, w01 = (one - u) * (one - v) * to_unit, u * (one - v) * to_unit
        w10, w11 = (one - u) * v * to_unit, u * v * to_unit
        r = w00 * np.float32(image[y, x, 0]) + w01 * np.float32(image[y, right, 0])
        g = w00 * np.float32(image[y, x, 1]) + w01 * np.float32(image[y, right, 1])
        b = w00 * np.float32(image[y, x, 2]) + w01 * np.float32(image[y, right, 2])
        r = r + w10 * np.float32(image[below, x, 0]) + w11 * np.float32(image[below, right, 0])
        g = g + w10 * np.float32(image[below, x, 1]) + w11 * np.float32(image[below, right, 1])
        b = b + w10 * np.float32(image[below, x, 2]) + w11 * np.float32(image[below, right, 2])
        return r, g, b

    @Jit.inlined
    def corners(height, width, step_x, step_y, x, y):
        """The four values of a coarse grid around a canvas pixel, and their weights."""
        half, zero = np.float32(0.5), np.float32(0)
        u = (np.float32(x) + half) / step_x - half
        v = (np.float32(y) + half) / step_y - half
        u = min(max(u, zero), np.float32(width - 1))
        v = min(max(v, zero), np.float32(height - 1))
        i, j = int(v), int(u)
        return i, j, min(i + 1, height - 1), min(j + 1, width - 1), u - j, v - i

    @Jit.inlined
    def grid_value(grid, step_x, step_y, x, y):
        """Interpolated value of a grid whose cells have step_x times step_y canvas pixels."""
        one = np.float32(1)
        i, j, below, right, u, v = PixelKernels.corners(*grid.shape, step_x, step_y, x, y)
        u, v = np.float32(u), np.float32(v)
        return (one - v) * ((one - u) * grid[i, j] + u * grid[i, right]) + v * (
            (one - u) * grid[below, j] + u * grid[below, right]
        )

    @Jit.inlined
    def grid_share(labels, label, step_x, step_y, x, y):
        """Share of a label around a canvas pixel."""
        one, zero = np.float32(1), np.float32(0)
        i, j, below, right, u, v = PixelKernels.corners(*labels.shape, step_x, step_y, x, y)
        u, v = np.float32(u), np.float32(v)
        p00 = one if labels[i, j] == label else zero
        p01 = one if labels[i, right] == label else zero
        p10 = one if labels[below, j] == label else zero
        p11 = one if labels[below, right] == label else zero
        return (one - v) * ((one - u) * p00 + u * p01) + v * ((one - u) * p10 + u * p11)

    @Jit.parallel
    def cover(rays, frame, height, width):
        """Mask of the canvas pixels that show the image."""
        mask = np.empty((height, width), np.bool_)
        for y in prange(height):
            for x in range(width):
                mask[y, x] = PixelKernels.project(rays, frame, x, y)[2] > 0
        return mask

    @Jit.parallel
    def draw(image, rays, frame, height, width, gains, to_unit, extends):
        """Colors and mask of the canvas pixels."""
        colors = np.zeros((height, width, 3), np.float32)
        mask = np.zeros((height, width), np.bool_)
        for y in prange(height):
            for x in range(width):
                u, v, weight = PixelKernels.project(rays, frame, x, y)
                mask[y, x] = weight > 0
                if weight > 0 or extends:
                    r, g, b = PixelKernels.sample(image, frame, u, v, to_unit)
                    colors[y, x, 0] = r * gains[0]
                    colors[y, x, 1] = g * gains[1]
                    colors[y, x, 2] = b * gains[2]
        return colors, mask
