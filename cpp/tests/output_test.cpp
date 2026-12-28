#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

#include "autopanostitch/device_pool.h"
#include "autopanostitch/message_log.h"
#include "autopanostitch/panorama_renderer.h"
#include "autopanostitch/panorama_writer.h"
#include "autopanostitch/settings.h"
#include "images/image_file.h"
#include "output/image_writer.h"
#include "output/panorama_annotator.h"
#include "output/panorama_cropper.h"
#include "rendering/coverage.h"
#include "rendering/ray_table.h"
#include "synthetic_scene.h"

namespace autopanostitch {
namespace {

/// An empty folder that is deleted after the test.
class OutputTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* test = ::testing::UnitTest::GetInstance()->current_test_info();
    folder_ = std::filesystem::path{::testing::TempDir()} / (std::string{"autopanostitch_output_"} + test->name());
    std::filesystem::remove_all(folder_);
    std::filesystem::create_directories(folder_);
  }
  void TearDown() override { std::filesystem::remove_all(folder_); }

  /// Compare two images of the same size.
  /// @param a First image.
  /// @param b Second image.
  /// @return Largest difference of a value.
  static int largest_difference(const Raster& a, const Raster& b) {
    int most = 0;
    for (int y = 0; y < a.height(); ++y)
      for (std::size_t x = 0; x < a.stride(); ++x) most = std::max(most, std::abs(a.row(y)[x] - b.row(y)[x]));
    return most;
  }

  std::filesystem::path folder_;
};

TEST_F(OutputTest, FilesKeepThePixels) {
  // Large enough for several strips; the last one is not complete
  const Raster image = SyntheticScene::noise_image({2310, 1503}, 1);
  for (const char* name : {"a.png", "a.tif", "a.jpg"}) {
    ImageWriter{95}.write(image, folder_ / name);
    const Raster found = ImageFile{folder_ / name}.read(true);
    ASSERT_EQ(found.height(), image.height()) << name;
    ASSERT_EQ(found.width(), image.width()) << name;
    if (std::string{name} == "a.jpg")
      EXPECT_LE(largest_difference(found, image), 40);
    else
      EXPECT_EQ(found, image) << name;
  }
}

TEST_F(OutputTest, SmallImages) {
  for (const ImageSize size : {ImageSize{1, 1}, ImageSize{9, 40}, ImageSize{17, 16}}) {
    const Raster image = SyntheticScene::noise_image(size, 2);
    ImageWriter{95}.write(image, folder_ / "small.jpg");
    EXPECT_EQ(ImageFile{folder_ / "small.jpg"}.read(true).height(), size.height);
    ImageWriter{95}.write(image, folder_ / "small.tif");
    EXPECT_EQ(ImageFile{folder_ / "small.tif"}.read(true), image);
  }
}

TEST_F(OutputTest, CropsTheLargestRectangle) {
  Raster picture{100, 200, 3};
  const auto fill = [&](int top, int bottom, int left, int right, int value) {
    for (int y = top; y <= bottom; ++y)
      std::fill(picture.row(y) + 3 * left, picture.row(y) + 3 * right + 3, static_cast<std::uint8_t>(value));
  };
  fill(10, 79, 20, 179, 100);
  fill(80, 95, 20, 60, 100);
  fill(30, 35, 90, 95, 0);  // black inside of an image is not background
  const auto box = PanoramaCropper{Settings{}.output, false}.find(picture);
  ASSERT_TRUE(box);
  EXPECT_EQ(box->top, 10);
  EXPECT_EQ(box->bottom, 79);
  EXPECT_EQ(box->left, 20);
  EXPECT_EQ(box->right, 179);
  const Raster cut = PanoramaCropper::cut(picture, *box);
  EXPECT_EQ(cut.height(), 70);
  EXPECT_EQ(cut.width(), 160);
  EXPECT_FALSE((PanoramaCropper{Settings{}.output, false}.find(Raster{50, 50, 3})));
}

TEST_F(OutputTest, WriterMakesAllCopies) {
  const SyntheticScene scene{{-30, -15, 0, 15, 30}, 500, {300, 400}};
  std::vector<const Raster*> images;
  for (const Image& image : scene.images) images.push_back(&image.pixels);
  const DevicePool devices{0};
  MessageLog log;
  RenderOptions options;
  options.resolution = 500;
  const RenderedPanorama panorama =
      PanoramaRenderer{options, devices}.render(images, scene.cameras, 2, "cylindrical", log);

  const Raster annotated = PanoramaAnnotator{true, true}.annotate(panorama);
  ASSERT_EQ(annotated.height(), panorama.picture.height());
  ASSERT_EQ(annotated.width(), panorama.picture.width());
  double changed = 0;
  for (int y = 0; y < annotated.height(); ++y)
    for (int x = 0; x < annotated.width(); ++x) {
      const std::uint8_t* p = annotated.row(y) + 3 * static_cast<std::ptrdiff_t>(x);
      changed += std::equal(p, p + 3, panorama.picture.row(y) + 3 * static_cast<std::ptrdiff_t>(x)) ? 0 : 1;
    }
  changed /= static_cast<double>(annotated.height()) * annotated.width();
  EXPECT_GT(changed, 0.01);
  EXPECT_LT(changed, 0.3);

  Settings settings;
  settings.files.save_folder = folder_.string();
  settings.output.crop = true;
  settings.output.format = "png";
  const PanoramaWriter writer{settings};
  const PanoramaWriter::Pictures pictures = writer.finish(panorama, log);
  EXPECT_EQ(pictures.annotated, annotated);
  EXPECT_LT(pictures.cropped.height(), pictures.panorama.height());
  const auto files = writer.save(pictures, "_rotating_1_1_Set", log);
  EXPECT_EQ(files.size(), 3U);
  for (const char* name : {"cylindrical_rotating_1_1_Set.png", "cylindrical_annotated_rotating_1_1_Set.png",
                           "cylindrical_cropped_rotating_1_1_Set.png"})
    EXPECT_TRUE(std::filesystem::exists(folder_ / name)) << name;
  EXPECT_EQ(ImageFile{folder_ / "cylindrical_cropped_rotating_1_1_Set.png"}.read(true), pictures.cropped);
}

TEST_F(OutputTest, OutlinesGrowWithThePanorama) {
  const SyntheticScene scene{{-30, -15, 0, 15, 30}, 500, {300, 400}};
  std::vector<const Raster*> images;
  for (const Image& image : scene.images) images.push_back(&image.pixels);
  const DevicePool devices{0};
  MessageLog log;
  for (const double resolution : {300.0, 2400.0}) {
    RenderOptions options;
    options.resolution = resolution;
    const RenderedPanorama panorama =
        PanoramaRenderer{options, devices}.render(images, scene.cameras, 2, "cylindrical", log);
    const Raster annotated = PanoramaAnnotator{true, false}.annotate(panorama);
    const auto color = PanoramaAnnotator::bright_colors(images.size()).front();
    const std::uint8_t* pixel = annotated.row(annotated.height() / 2);  // starts with the left edge of an image
    long width = 0;
    while (std::equal(color.begin(), color.end(), pixel + 3 * width)) ++width;
    const double size = std::sqrt(static_cast<double>(annotated.height()) * annotated.width());
    EXPECT_EQ(width, std::lround(2 * std::max(1.0, size / 1100)));
  }
}

/// Outlines against a direct search, for a scene with a gap or a full turn.
class OutlineTest : public ::testing::TestWithParam<const char*> {
 public:
  /// Whether a canvas pixel shows an image, as the renderer decides it.
  /// @param canvas Canvas of the panorama.
  /// @param image Position of the image.
  /// @param x Column of the canvas.
  /// @param y Row of the canvas.
  /// @return true: inside of the image.
  static bool is_inside(const Canvas& canvas, int image, int x, int y) {
    const std::array<double, 1> column{static_cast<double>(x)};
    const std::array<double, 1> row{static_cast<double>(y)};
    const RayTable rays = canvas.rays(image, column, row);
    return PixelFunctions::project(rays.view(), canvas.frame(image), 0, 0).weight > 0;
  }
};

TEST_P(OutlineTest, FollowTheBorderPixels) {
  constexpr int line_width = 2;  // of small images
  for (const auto& angles : {std::vector<double>{0, 25}, std::vector<double>{0, 60, 120, 180, 240, 300}}) {
    const SyntheticScene scene{angles, 110, {90, 120}};
    std::vector<const Raster*> images;
    for (const Image& image : scene.images) images.push_back(&image.pixels);
    const DevicePool devices{0};
    MessageLog log;
    RenderOptions options;
    options.resolution = 60;
    const RenderedPanorama panorama =
        PanoramaRenderer{options, devices}.render(images, scene.cameras, 0, GetParam(), log);
    const Raster annotated = PanoramaAnnotator{true, false}.annotate(panorama);
    const auto colors = PanoramaAnnotator::bright_colors(images.size());
    Raster expected = panorama.picture;
    for (int image = 0; image < static_cast<int>(images.size()); ++image)
      for (int y = 0; y < expected.height(); ++y)
        for (int x = 0; x < expected.width(); ++x) {
          const int column = x + panorama.left;
          const int row = y + panorama.top;
          if (!is_inside(panorama.canvas, image, column, row)) continue;
          bool is_border = false;
          for (int dy = -line_width; dy <= line_width; ++dy)
            for (int dx = -line_width; dx <= line_width; ++dx)
              is_border = is_border || (dx * dx + dy * dy <= line_width * line_width &&
                                        !is_inside(panorama.canvas, image, column + dx, row + dy));
          if (is_border)
            std::ranges::copy(colors[static_cast<std::size_t>(image)],
                              expected.row(y) + 3 * static_cast<std::ptrdiff_t>(x));
        }
    EXPECT_NE(annotated, panorama.picture);
    EXPECT_EQ(annotated, expected) << angles.size() << " images";
  }
}

INSTANTIATE_TEST_SUITE_P(Projections, OutlineTest,
                         ::testing::Values("spherical", "cylindrical", "stereographic", "fisheye", "orthographic",
                                           "transverseCylindrical"));

}  // namespace
}  // namespace autopanostitch
