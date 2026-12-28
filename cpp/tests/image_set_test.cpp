#include "autopanostitch/image_set.h"

#include <gtest/gtest.h>
#include <tbb/global_control.h>

#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <vector>

#include "autopanostitch/device_pool.h"
#include "autopanostitch/feature_detector.h"
#include "images/image_file.h"
#include "images/image_resizer.h"

namespace autopanostitch {
namespace {

/// Offers what the tests of the images share.
class ImageSetTest : public ::testing::Test {
 protected:
  /// Grayscale image whose values tell the position: 10 * row + column.
  /// @param height Number of rows.
  /// @param width Number of columns.
  /// @return The image.
  static Raster numbered(int height, int width) {
    Raster image{height, width, 1};
    for (int y = 0; y < height; ++y)
      for (int x = 0; x < width; ++x) image.row(y)[x] = static_cast<std::uint8_t>(10 * y + x);
    return image;
  }

  Settings settings_;
};

TEST_F(ImageSetTest, ResizeKeepsTheShape) {
  const Raster image{1000, 3000, 3};
  const Raster reduced = ImageResizer::reduce_to_limits(image, 800, 1200);
  EXPECT_EQ(reduced.height(), 400);
  EXPECT_EQ(reduced.width(), 1200);
  EXPECT_EQ(ImageResizer::reduce_to_limits(image, 5000, 5000), image);
}

TEST_F(ImageSetTest, ResizeToASizeKeepsThePositions) {
  // Brightness = position, so that a shifted result shows up
  Raster image{203, 251, 1};
  for (int y = 0; y < 203; ++y)
    for (int x = 0; x < 251; ++x) image.row(y)[x] = static_cast<std::uint8_t>(x);
  const Raster reduced = ImageResizer::resize_to(image, 71, 88);
  ASSERT_EQ(reduced.height(), 71);
  ASSERT_EQ(reduced.width(), 88);
  for (int x = 4; x < 84; ++x) EXPECT_NEAR(reduced.row(30)[x], (x + 0.5) * 251 / 88 - 0.5, 1) << x;
}

TEST_F(ImageSetTest, ResizeKeepsAFlatColor) {
  Raster image{501, 333, 3};
  std::fill_n(image.row(0), 501 * image.stride(), std::uint8_t{137});
  const Raster reduced = ImageResizer::resize(image, 0.37);
  for (int y = 0; y < reduced.height(); ++y)
    for (std::size_t x = 0; x < reduced.stride(); ++x) ASSERT_EQ(reduced.row(y)[x], 137);
}

TEST_F(ImageSetTest, OrientationTurnsTheImage) {
  // First row of a 2 x 3 image [0 1 2; 10 11 12] after each orientation
  const std::array<std::vector<int>, 9> first_rows{
      {{}, {0, 1, 2}, {2, 1, 0}, {12, 11, 10}, {10, 11, 12}, {0, 10}, {10, 0}, {12, 2}, {2, 12}}};
  for (int orientation = 1; orientation <= 8; ++orientation) {
    const Raster turned = ImageFile::upright(numbered(2, 3), orientation);
    const auto& expected = first_rows[static_cast<std::size_t>(orientation)];
    ASSERT_EQ(turned.width(), static_cast<int>(expected.size()));
    for (int x = 0; x < turned.width(); ++x)
      EXPECT_EQ(turned.row(0)[x], expected[static_cast<std::size_t>(x)]) << orientation;
  }
}

TEST_F(ImageSetTest, DamagedExifIsIgnored) {
  std::vector<std::uint8_t> bytes{0xFF, 0xD8, 0xFF, 0xE1, 0, 26, 'E',  'x', 'i', 'f', 0, 0, 'M', 'M', 0, 42, 0,
                                  0,    0,    8,    0,    1, 1,  0x12, 0,   3,   0,   0, 0, 1,   0,   6, 0,  0};
  bytes[5] = static_cast<std::uint8_t>(bytes.size() - 4);
  EXPECT_EQ(ImageFile::jpeg_orientation(bytes), 6);
  for (std::size_t size = 0; size < bytes.size(); ++size)
    EXPECT_EQ(ImageFile::jpeg_orientation(std::span{bytes}.first(size)), 1) << size;
}

TEST_F(ImageSetTest, DamagedFileNamesTheFile) {
  const auto file = std::filesystem::path{::testing::TempDir()} / "damaged.png";
  std::ofstream{file, std::ios::binary} << "\x89PNG\r\n\x1a\n and nothing else";
  try {
    static_cast<void>(ImageFile{file}.read(true));
    FAIL() << "no error";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(std::string{error.what()}.find("damaged.png"), std::string::npos);
  }
}

TEST_F(ImageSetTest, LoadKeepsOriginalsOnlyIfNeeded) {
  settings_.images.max_height = 200;
  const ImageSet reduced = ImageSet::load(AUTOPANOSTITCH_CHURCH_FOLDER, settings_);
  ASSERT_EQ(reduced.images().size(), 3U);
  for (const Image& image : reduced.images()) {
    EXPECT_LE(image.pixels.height(), 200);
    EXPECT_EQ(image.pixels.channels(), 3);
    EXPECT_TRUE(image.original.empty());
    EXPECT_FALSE(image.features.keypoints.empty());
  }
  settings_.panorama.full_size = true;
  const ImageSet full = ImageSet::load(AUTOPANOSTITCH_CHURCH_FOLDER, settings_);
  EXPECT_GT(full.images()[0].original.height(), 200);
}

TEST_F(ImageSetTest, ThreadsDoNotChangeTheResult) {
  const ImageSet many = ImageSet::load(AUTOPANOSTITCH_CHURCH_FOLDER, settings_);
  const tbb::global_control one_thread{tbb::global_control::max_allowed_parallelism, 1};
  const ImageSet one = ImageSet::load(AUTOPANOSTITCH_CHURCH_FOLDER, settings_);
  ASSERT_EQ(one.images().size(), many.images().size());
  for (std::size_t i = 0; i < one.images().size(); ++i) {
    EXPECT_EQ(one.images()[i].pixels, many.images()[i].pixels);
    EXPECT_EQ(one.images()[i].features.descriptors.numbers, many.images()[i].features.descriptors.numbers);
  }
}

/// Runs once for each detector.
class DetectorTest : public ::testing::TestWithParam<const char*> {};

TEST_P(DetectorTest, OneDescriptorPerPosition) {
  FeaturesSettings settings;
  settings.detector = GetParam();
  const auto files = ImageSet::image_files(AUTOPANOSTITCH_CHURCH_FOLDER);
  const Raster image = ImageResizer::reduce_to_limits(ImageFile{files.at(0)}.read(true), 800, 800);
  const auto detector = FeatureDetector::create(settings);
  const Features features = detector->extract(image);
  EXPECT_GT(features.keypoints.size(), 10U);
  EXPECT_EQ(features.keypoints.size(), features.descriptors.count());
  // An image without any structure, or of a single pixel, has no features but no error either
  EXPECT_TRUE(detector->extract(Raster{300, 300, 3}).keypoints.empty());
  EXPECT_TRUE(detector->extract(Raster{1, 1, 3}).keypoints.empty());
}

INSTANTIATE_TEST_SUITE_P(All, DetectorTest, ::testing::Values("SIFT", "HARRIS", "FAST", "SURF", "BRISK", "ORB", "KAZE"),
                         [](const auto& info) { return std::string{info.param}; });

TEST(DevicePoolTest, LimitsTheNumberOfGpus) {
  EXPECT_TRUE(DevicePool{0}.empty());
  EXPECT_LE(DevicePool{1}.devices().size(), 1U);
  const DevicePool all{100};
  if (!DevicePool::is_built_with_cuda()) {
    EXPECT_TRUE(all.empty());
  }
  for (const Device& device : all.devices()) EXPECT_GT(device.total_memory, 0U);
}

}  // namespace
}  // namespace autopanostitch
