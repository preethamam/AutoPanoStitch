#include <gtest/gtest.h>
#include <tbb/global_control.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>

#include "autopanostitch/device_pool.h"
#include "autopanostitch/message_log.h"
#include "autopanostitch/panorama_renderer.h"
#include "autopanostitch/projection.h"
#include "autopanostitch/settings.h"
#include "rendering/camera_rig.h"
#include "rendering/ray_table.h"
#include "synthetic_scene.h"

namespace autopanostitch {
namespace {

/// Offers what the tests of the drawing share.
class RenderingTest : public ::testing::Test {
 protected:
  /// Draw the scene.
  /// @param options Settings of the drawing.
  /// @param projection Name of the projection.
  /// @param gpus Largest number of GPUs.
  /// @return The panorama.
  [[nodiscard]] RenderedPanorama render(const RenderOptions& options, const std::string& projection,
                                        int gpus = 0) const {
    const DevicePool devices{gpus};
    std::vector<const Raster*> images;
    for (const Image& image : scene_.images) images.push_back(&image.pixels);
    MessageLog log;
    return PanoramaRenderer{options, devices}.render(images, scene_.cameras, 2, projection, log);
  }

  /// Share of the pixels that are not black.
  /// @param picture RGB image.
  /// @return 0 ... 1.
  static double covered(const Raster& picture) {
    std::size_t count = 0;
    for (int y = 0; y < picture.height(); ++y)
      for (int x = 0; x < picture.width(); ++x) {
        const std::uint8_t* p = picture.row(y) + 3 * static_cast<std::ptrdiff_t>(x);
        count += (p[0] | p[1] | p[2]) != 0 ? 1U : 0U;
      }
    return static_cast<double>(count) / (static_cast<double>(picture.height()) * picture.width());
  }

  /// @return Settings for all kinds of blending.
  static std::vector<BlendingSettings> blendings() {
    std::vector<BlendingSettings> result(5);
    result[1].seam_base = "feather";
    result[2].seam_finder = "none";
    result[3].method = "linear";
    result[4].method = "none";
    return result;
  }

  SyntheticScene scene_{{-30, -15, 0, 15, 30}, 500, {300, 400}};
};

TEST_F(RenderingTest, AllProjections) {
  RenderOptions options;
  options.resolution = 200;
  for (const std::string& name : Projection::names()) {
    const RenderedPanorama panorama = render(options, name);
    EXPECT_GT(std::min(panorama.picture.height(), panorama.picture.width()), 50) << name;
    EXPECT_GT(covered(panorama.picture), 0.4) << name;
  }
}

TEST_F(RenderingTest, InverseFormulasUndoTheForwardOnes) {
  // Image pixel -> ray -> canvas -> ray -> image pixel. The inverse uses single precision
  RenderOptions options;
  options.resolution = 200;
  const CameraRig rig{scene_.cameras, scene_.sizes};
  MessageLog log;
  for (const std::string& name : Projection::names()) {
    const Canvas canvas = Projection::create(name)->create_canvas(rig, 2, options, log);
    for (int image = 0; image < canvas.image_count(); ++image)
      for (const Vector2& pixel : {Vector2{100, 80}, Vector2{200, 150}, Vector2{300, 220}, Vector2{20, 280}}) {
        const Vector3 ray = canvas.to_image[static_cast<std::size_t>(image)].inverse() * pixel.homogeneous();
        const Vector2 at = canvas.position(ray);
        ASSERT_TRUE(at.allFinite()) << name;
        const std::array<double, 1> x{at.x()};
        const std::array<double, 1> y{at.y()};
        const RayTable rays = canvas.rays(image, x, y);
        const ProjectedPixel found = PixelFunctions::project(rays.view(), canvas.frame(image), 0, 0);
        EXPECT_NEAR(found.u, pixel.x(), 0.01) << name;
        EXPECT_NEAR(found.v, pixel.y(), 0.01) << name;
      }
  }
}

TEST_F(RenderingTest, TilesAndThreadsKeepAllPixels) {
  for (const BlendingSettings& blending : blendings()) {
    RenderOptions options;
    options.resolution = 500;
    options.blending = blending;
    options.tile_size = 8192;
    const Raster whole = render(options, "cylindrical").picture;
    options.tile_size = 200;
    EXPECT_EQ(render(options, "cylindrical").picture, whole) << blending.method.value() << blending.seam_finder.value();
    const tbb::global_control one{tbb::global_control::max_allowed_parallelism, 1};
    EXPECT_EQ(render(options, "cylindrical").picture, whole) << blending.method.value() << blending.seam_finder.value();
  }
}

TEST_F(RenderingTest, GpuEqualsCpu) {
  if (DevicePool{8}.empty()) GTEST_SKIP() << "no GPU";
  for (const BlendingSettings& blending : blendings()) {
    RenderOptions options;
    options.resolution = 300;
    options.blending = blending;
    const Raster cpu = render(options, "spherical").picture;
    const Raster gpu = render(options, "spherical", 1).picture;
    ASSERT_EQ(gpu.height(), cpu.height());
    ASSERT_EQ(gpu.width(), cpu.width());
    std::size_t different = 0;
    for (int y = 0; y < cpu.height(); ++y)
      for (std::size_t x = 0; x < cpu.stride(); ++x) different += std::abs(cpu.row(y)[x] - gpu.row(y)[x]) > 2 ? 1U : 0U;
    // Rounding can give single pixels at a border or a seam to another image
    EXPECT_LE(static_cast<double>(different), 1e-4 * static_cast<double>(cpu.stride()) * cpu.height())
        << blending.method.value();
    options.tile_size = 200;
    EXPECT_EQ(render(options, "spherical", 8).picture, gpu) << blending.method.value();
  }
}

TEST_F(RenderingTest, OneColorStaysOneColor) {
  // Gains, seams and all bands together must not change a constant image
  for (Image& image : scene_.images) std::fill_n(image.pixels.row(0), image.pixels.stride() * 300, std::uint8_t{120});
  for (const BlendingSettings& blending : blendings()) {
    RenderOptions options;
    options.resolution = 500;
    options.blending = blending;
    const Raster picture = render(options, "cylindrical").picture;
    int most = 0;
    for (int y = 60; y < picture.height() - 60; ++y)
      for (int x = 60; x < picture.width() - 60; ++x) most = std::max(most, std::abs(picture.row(y)[3 * x] - 120));
    EXPECT_LE(most, 1) << blending.method.value() << blending.seam_finder.value();
  }
}

TEST_F(RenderingTest, SizeLimitsAndColor) {
  Settings settings;
  settings.panorama.max_width = 300;
  settings.panorama.canvas_color = "white";
  const RenderedPanorama small = render(RenderOptions{settings, 500}, "stereographic");
  EXPECT_LE(small.picture.width(), 300);
  EXPECT_GE(small.picture.width(), 280);
  EXPECT_EQ(small.picture.row(0)[0], 255);
}

}  // namespace
}  // namespace autopanostitch
