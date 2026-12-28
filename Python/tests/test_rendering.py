import copy
from collections import deque

import numpy as np
import pytest

from autopanostitch.blending.grid_cut import GridCut
from autopanostitch.gpu.device_pool import DevicePool
from autopanostitch.rendering.camera_rig import CameraRig
from autopanostitch.rendering.panorama_renderer import PanoramaRenderer, RenderedPanorama
from autopanostitch.rendering.pixel_kernels import PixelKernels
from autopanostitch.rendering.projection import Projection, RenderOptions
from autopanostitch.settings.settings import BlendingSettings
from autopanostitch.utils.kernels import Runtime
from autopanostitch.utils.message_log import MessageLog
from known_scene import KnownScene

BLENDINGS = {
    "seams": {},
    "feather": {"seam_base": "feather"},
    "average": {"seam_finder": "none"},
    "linear": {"method": "linear"},
    "none": {"method": "none"},
}


class RenderingCase:
    """Draws five known images."""

    @pytest.fixture(scope="class")
    @classmethod
    def scene(cls) -> KnownScene:
        return KnownScene([-30, -15, 0, 15, 30])

    @staticmethod
    def options(resolution: float, blending: str = "seams", tile_size: int = 0) -> RenderOptions:
        settings = BlendingSettings()
        for name, value in BLENDINGS[blending].items():
            setattr(settings, name, value)
        return RenderOptions(resolution, blending=settings, tile_size=tile_size)

    @staticmethod
    def render(
        scene: KnownScene, options: RenderOptions, projection: str, gpus: int = 0
    ) -> RenderedPanorama:
        pixels = [image.pixels for image in scene.images]
        renderer = PanoramaRenderer(options, DevicePool(gpus))
        return renderer.render(pixels, scene.cameras, 2, projection, MessageLog())


class TestProjections(RenderingCase):
    @pytest.mark.parametrize("name", Projection.names())
    def test_draws_the_scene(self, scene: KnownScene, name: str) -> None:
        picture = self.render(scene, self.options(200), name).picture
        assert min(picture.shape[:2]) > 50
        assert picture.any(axis=2).mean() > 0.4

    @pytest.mark.parametrize("name", Projection.names())
    def test_inverse_formulas_undo_the_forward_ones(self, scene: KnownScene, name: str) -> None:
        """Image pixel - ray - canvas - ray - image pixel; the inverse has single precision."""
        rig = CameraRig(scene.cameras, scene.sizes)
        canvas = Projection.create(name).create_canvas(rig, 2, self.options(200), MessageLog())
        for image, to_image in enumerate(canvas.to_image):
            for pixel in ((100, 80), (200, 150), (300, 220), (20, 280)):
                at = canvas.position(np.linalg.solve(to_image, [*pixel, 1]))
                assert np.isfinite(at).all()
                rays = canvas.rays(image, at[:1], at[1:])
                found = PixelKernels.project(rays, canvas.frame(image), 0, 0)[:2]
                assert found == pytest.approx(pixel, abs=0.01)


class TestBlender(RenderingCase):
    @pytest.mark.parametrize("blending", BLENDINGS)
    def test_tiles_and_threads_keep_all_pixels(self, scene: KnownScene, blending: str) -> None:
        whole = self.render(scene, self.options(500, blending, 8192), "cylindrical").picture
        options = self.options(500, blending, 200)
        assert np.array_equal(self.render(scene, options, "cylindrical").picture, whole)
        with Runtime.limited(1):
            assert np.array_equal(self.render(scene, options, "cylindrical").picture, whole)

    @pytest.mark.parametrize("blending", BLENDINGS)
    def test_gpu_equals_cpu(self, scene: KnownScene, blending: str) -> None:
        if len(DevicePool(8)) == 0:
            pytest.skip("no GPU")
        cpu = self.render(scene, self.options(300, blending), "spherical").picture
        gpu = self.render(scene, self.options(300, blending), "spherical", 1).picture
        assert gpu.shape == cpu.shape
        # Rounding can give single pixels at a border or a seam to another image
        assert (np.abs(gpu.astype(int) - cpu) > 2).mean() <= 1e-4
        tiles = self.render(scene, self.options(300, blending, 200), "spherical", 8).picture
        assert np.array_equal(tiles, gpu)

    @pytest.mark.parametrize("blending", BLENDINGS)
    def test_one_color_stays_one_color(self, scene: KnownScene, blending: str) -> None:
        """Gains, seams and all bands together must not change a constant image."""
        gray = copy.deepcopy(scene)
        for image in gray.images:
            image.pixels[:] = 120
        picture = self.render(gray, self.options(500, blending), "cylindrical").picture
        assert np.abs(picture[60:-60, 60:-60].astype(int) - 120).max() <= 1

    def test_size_limits_and_color(self, scene: KnownScene) -> None:
        options = self.options(500)
        options.panorama.max_width = 300
        options.panorama.canvas_color = "white"
        picture = self.render(scene, options, "stereographic").picture
        assert 280 <= picture.shape[1] <= 300
        assert (picture[0, 0] == 255).all()


class TestGridCut:
    @staticmethod
    def largest_flow(capacity: np.ndarray) -> int:
        """The slow method of Edmonds and Karp; it equals the cost of the minimum cut."""
        capacity = capacity.copy()
        start, end = len(capacity) - 2, len(capacity) - 1
        flow = 0
        while True:
            parent = {start: start}
            waiting = deque([start])
            while waiting and end not in parent:
                node = waiting.popleft()
                for following in np.flatnonzero(capacity[node]).tolist():
                    if following not in parent:
                        parent[following] = node
                        waiting.append(following)
            if end not in parent:
                return flow
            path, node = [], end
            while node != start:
                path.append((parent[node], node))
                node = parent[node]
            step = min(int(capacity[edge]) for edge in path)
            for a, b in path:
                capacity[a, b] -= step
                capacity[b, a] += step
            flow += step

    def test_finds_the_cheapest_cut(self) -> None:
        for seed in range(200):
            random = np.random.default_rng(seed)
            height, width = 4 + seed % 7, 5 + seed % 5
            count = height * width
            cost = random.integers(0, 50, (count, 2))
            sides = np.maximum(random.integers(-9, 3, count), 0).astype(np.uint8)
            sides[0], sides[-1] = 1, 2
            grid, edges = np.zeros((count, 4), np.int32), []
            for k in range(count):
                if k % width + 1 < width:
                    grid[k, 0] = grid[k + 1, 2] = cost[k, 0]
                    edges.append((k, k + 1, cost[k, 0]))
                if k // width + 1 < height:
                    grid[k, 1] = grid[k + width, 3] = cost[k, 1]
                    edges.append((k, k + width, cost[k, 1]))
            border = (1, 1), (1, 1)
            tree = np.pad(sides.reshape(height, width), border).ravel()
            grid = np.pad(grid.reshape(height, width, 4), (*border, (0, 0))).reshape(-1, 4)
            GridCut.solve(grid, tree, width + 2)
            is_first = tree.reshape(height + 2, width + 2)[1:-1, 1:-1].ravel() != GridCut.SECOND
            assert (is_first[sides == 1]).all()
            assert (~is_first[sides == 2]).all()
            network = np.zeros((count + 2, count + 2), np.int64)
            for a, b, value in edges:
                network[a, b] = network[b, a] = value
            network[count, :count][sides == 1] = 1000000
            network[:count, count + 1][sides == 2] = 1000000
            found = sum(value for a, b, value in edges if is_first[a] != is_first[b])
            assert found == self.largest_flow(network), seed
