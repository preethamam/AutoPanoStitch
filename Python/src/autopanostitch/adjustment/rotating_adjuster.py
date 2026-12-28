"""Adjustment of a rotating camera."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from autopanostitch.rendering.camera import Camera, Size
from autopanostitch.settings.settings import AdjustmentSettings
from autopanostitch.utils.algebra import Rotation
from autopanostitch.utils.message_log import MessageLog

from .bundle_adjuster import BundleAdjuster
from .camera_initializer import CameraInitializer
from .camera_optimizer import CameraOptimizer
from .flat_adjuster import FlatAdjuster
from .linked_points import LinkedPoints


class RotatingAdjuster(BundleAdjuster):
    """Adds the images one at a time and adjusts all cameras after each one, as in the paper.

    It can detect flat scenes and then uses a `FlatAdjuster`.
    """

    ITERATIONS_PER_IMAGE = 10
    #: A flat scene looks like a very long focal length, relative to the image size, and nearly
    #: parallel views, whose directions differ by less than this angle in degrees.
    FLAT_RATIO = 4
    FLAT_SPAN = 60

    def __init__(self, settings: AdjustmentSettings, detect_flat: bool) -> None:
        """Initialize the adjuster.

        Args:
            settings: Settings of the adjustment.
            detect_flat: Whether to look for flat scenes.
        """
        self._settings = settings
        self._detect_flat = detect_flat
        self._flat = FlatAdjuster(settings, "auto")

    def adjust(
        self, links: Sequence[LinkedPoints], sizes: Sequence[Size], log: MessageLog
    ) -> tuple[list[Camera], int]:
        """See the base class."""
        count = len(sizes)
        counts = LinkedPoints.match_counts(links, count)
        seed = self.best_connected(counts)
        cameras = CameraInitializer(self._settings).initialize(links, sizes, seed, log).cameras
        start_focal = cameras[seed].focal
        # Fewer than 4 matches are not enough for a camera
        counts[np.minimum(counts, self._settings.max_matches) < 4] = 0
        optimizer = CameraOptimizer(links, self._settings)
        detect_flat = self._detect_flat
        is_added = np.zeros(count, np.bool_)
        is_added[seed] = True
        if self._settings.verbose:
            log.add(
                "\n=== Incremental Bundle Adjustment (Brown-Lowe) ===\n"
                f"Step 1/{count}: Initialized seed camera {seed + 1} (f={start_focal:.1f} px)"
            )

        for step in range(2, count + 1):
            # The image with the strongest single link to the images added so far
            open_counts = np.where(is_added[:, None] & ~is_added, counts, 0)
            best_match, added = divmod(int(open_counts.argmax()), count)
            if open_counts[best_match, added] == 0:
                if self._settings.verbose:
                    log.warn(f"No more images with matches to add (added {step - 1}/{count})")
                break
            cameras[added] = self._place(cameras, added, best_match, is_added, links)
            is_added[added] = True
            report = optimizer.refine(
                cameras,
                is_added,
                seed,
                min(self.ITERATIONS_PER_IMAGE, self._settings.max_iterations),
            )
            if self._settings.verbose:
                log.add(
                    f"Step {step}/{count}: Added camera {added + 1} (best match to "
                    f"{best_match + 1}: {counts[best_match, added]} pairs)  "
                    f"RMSE {report.rmse:.3f} px, {report.iterations} LM iters"
                )
            # The focal length of a camera that moves along a flat scene runs away
            focal = np.median(self._focal_lengths(cameras, is_added))
            if detect_flat and step >= 3 and focal > 2 * start_focal:
                text = (
                    "Early switch to PLANAR (translating camera): "
                    f"f grew {start_focal:.0f} -> {focal:.0f} px,"
                )
                was_flat, flat = self._try_flat(cameras, is_added, links, sizes, seed, text, log)
                if flat is not None:
                    return flat, seed
                detect_flat = not was_flat  # once is enough

        if np.count_nonzero(is_added) == 1:
            return cameras, seed
        report = optimizer.refine(cameras, is_added, seed, self._settings.max_iterations)
        log.add(
            f"Final bundle adjustment RMSE: {report.rmse:.3f} pixels ({report.iterations} LM iters)"
        )
        lengths = self._focal_lengths(cameras, is_added)
        log.add(
            f"Focal lengths: mean={np.mean(lengths):.1f} px, std={np.std(lengths, ddof=1):.1f} px, "
            f"range=[{min(lengths):.1f}, {max(lengths):.1f}]"
        )
        if detect_flat:
            text = "Final solution looks planar (translating camera):"
            _, flat = self._try_flat(cameras, is_added, links, sizes, seed, text, log)
            if flat is not None:
                return flat, seed
        return cameras, seed

    def _place(
        self,
        cameras: Sequence[Camera],
        added: int,
        best_match: int,
        is_added: np.ndarray,
        links: Sequence[LinkedPoints],
    ) -> Camera:
        """Compute the start value of an image that is added.

        It is the rotation that fits all matches with the images that already have a camera, and the
        focal length of the best match.

        Args:
            cameras: Cameras of all images.
            added: Index of the new image.
            best_match: Index of the added image with the most matches to the new one.
            is_added: Whether each image already has a camera.
            links: Matched points of the linked image pairs.

        Returns:
            Camera of the new image.
        """
        # The new camera keeps its own focal length here; that of the best match is copied only
        # afterwards. Copying it first changes how the focal length of flat scenes drifts, and
        # their detection relies on that
        camera, best = cameras[added], cameras[best_match]
        total = np.zeros((3, 3))
        used = 0
        for link in links:
            if added not in (link.i, link.j) or len(link) < 3:
                continue
            other = link.j if link.i == added else link.i
            if not is_added[other]:
                continue
            chosen = link.spread(self._settings.max_matches)
            own, others = link.points_i[chosen], link.points_j[chosen]
            if link.j == added:
                own, others = others, own
            rays = self._rays(cameras[other], others) @ cameras[other].rotation
            total += self._rays(camera, own).T @ rays
            used += len(chosen)
        if used >= 3 and np.isfinite(total).all():
            rotation = Rotation.nearest(total)
        else:
            h = LinkedPoints.homography_between(links, added, best_match)
            h = np.linalg.inv(camera.intrinsics) @ h @ best.intrinsics
            rotation = best.rotation
            if np.isfinite(h).all():
                rotation = Rotation.nearest(h) @ best.rotation
        return camera.with_focal(best.focal, rotation)

    @staticmethod
    def _rays(camera: Camera, points: np.ndarray) -> np.ndarray:
        """Compute the directions of points in a camera.

        Args:
            camera: Camera of the image.
            points: Points in the image, rows x, y in pixels.

        Returns:
            Directions with unit length, rows x, y, z.
        """
        rays = np.ones((len(points), 3))
        rays[:, :2] = (points - camera.intrinsics[:2, 2]) / camera.focal
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        return rays

    @staticmethod
    def _focal_lengths(cameras: Sequence[Camera], is_added: np.ndarray) -> list[float]:
        """Collect the focal lengths of the added images.

        Args:
            cameras: Cameras of all images.
            is_added: Whether each image already has a camera.

        Returns:
            Focal lengths in pixels.
        """
        return [camera.focal for camera, added in zip(cameras, is_added, strict=True) if added]

    def _try_flat(
        self,
        cameras: Sequence[Camera],
        is_added: np.ndarray,
        links: Sequence[LinkedPoints],
        sizes: Sequence[Size],
        seed: int,
        text: str,
        log: MessageLog,
    ) -> tuple[bool, list[Camera] | None]:
        """Adjust the scene as a flat one if it looks flat.

        Args:
            cameras: Cameras of all images.
            is_added: Whether each image already has a camera.
            links: Matched points of the linked image pairs.
            sizes: Height and width of each image in pixels.
            seed: Index of the reference image.
            text: Start of the message about a flat scene.
            log: Receives the messages.

        Returns:
            Whether the scene looks flat, and its flat cameras if they are plausible.
        """
        added = np.flatnonzero(is_added).tolist()
        side = np.median([max(sizes[k]) for k in added])
        ratio = float(np.median(self._focal_lengths(cameras, is_added)) / side)
        views = np.stack([cameras[k].rotation[2] for k in added])
        span = math.degrees(math.acos(min(max(float((views @ views.T).min()), -1.0), 1.0)))
        if not (ratio > self.FLAT_RATIO and span < self.FLAT_SPAN):
            return False, None
        view = 2 * math.degrees(math.atan(0.5 / ratio))
        log.add(f"{text} f/size = {ratio:.1f} (per-image FOV {view:.1f} deg), span {span:.1f} deg.")
        flat, is_sane = self._flat.adjust_from(links, sizes, seed, log)
        if is_sane:
            return True, flat
        log.add("Keeping the rotation model.")
        return True, None
