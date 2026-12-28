#include "autopanostitch/stitcher.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <string>
#include <vector>

#include "autopanostitch/settings.h"
#include "output/image_writer.h"
#include "rendering/pixel_functions.h"
#include "synthetic_scene.h"

namespace autopanostitch {
namespace {

/// Runs the whole program on views of a known picture.
class StitcherTest : public ::testing::Test {
 protected:
  static constexpr ImageSize view{480, 640};

  void SetUp() override {
    const auto* test = ::testing::UnitTest::GetInstance()->current_test_info();
    folder_ = std::filesystem::path{::testing::TempDir()} / (std::string{"autopanostitch_stitcher_"} + test->name());
    std::filesystem::remove_all(folder_);
    settings_.files.save_folder = (folder_ / "results").string();
    settings_.output.format = "png";
  }
  void TearDown() override { std::filesystem::remove_all(folder_); }

  /// One image per mapping from the scene to the view.
  /// @param name Name of the image set.
  /// @param from_scene Homographies from the scene to the images.
  void write_views(const std::string& name, const std::vector<Matrix3>& from_scene) const {
    std::filesystem::create_directories(folder_ / name);
    const ImageFrame frame{
        .m = {}, .height = static_cast<float>(scene_.height()), .width = static_cast<float>(scene_.width())};
    const PixelView<std::uint8_t> pixels{scene_.row(0), scene_.height(), scene_.width(), 1};
    for (std::size_t k = 0; k < from_scene.size(); ++k) {
      Raster image{view.height, view.width, 3};
      const Matrix3 to_scene = from_scene[k].inverse();
      for (int y = 0; y < view.height; ++y)
        for (int x = 0; x < view.width; ++x) {
          const Vector2 at = (to_scene * Vector3(x, y, 1)).hnormalized();
          const Color color =
              PixelFunctions::sample(pixels, frame, static_cast<float>(at.x()), static_cast<float>(at.y()));
          std::uint8_t* p = image.row(y) + 3 * static_cast<std::ptrdiff_t>(x);
          p[0] = static_cast<std::uint8_t>(color.r + 0.5F);
          p[1] = static_cast<std::uint8_t>(color.g + 0.5F);
          p[2] = static_cast<std::uint8_t>(color.b + 0.5F);
        }
      ImageWriter{95}.write(image, folder_ / name / ("0" + std::to_string(k + 1) + ".png"));
    }
  }

  /// @return Number of panoramas in the results folder.
  [[nodiscard]] std::size_t saved_files() const {
    const std::filesystem::directory_iterator files{folder_ / "results"};
    return static_cast<std::size_t>(
        std::ranges::count_if(files, [](const auto& entry) { return entry.path().extension() == ".png"; }));
  }

  std::filesystem::path folder_;
  Settings settings_;
  Raster scene_ = SyntheticScene::noise_image({1400, 2200}, 7);
};

TEST_F(StitcherTest, RotatingCamera) {
  constexpr double focal = 900;
  Matrix3 to_scene;
  to_scene << 1200, 0, 1100, 0, 1200, 700, 0, 0, 1;
  std::vector<Matrix3> views;
  for (int k = -2; k <= 2; ++k) {
    const Camera camera{focal, view, Rotation::from_vector({0, -Rotation::radians(8.0 * k), 0})};
    views.push_back(camera.intrinsics * camera.rotation * to_scene.inverse());
  }
  write_views("Rotating", views);
  const auto results = Stitcher{settings_}.stitch(folder_ / "Rotating", 1);
  ASSERT_EQ(results.size(), 1U);
  EXPECT_EQ(results[0].panorama.images, (std::vector<int>{0, 1, 2, 3, 4}));
  EXPECT_FALSE(results[0].panorama.is_planar());
  for (const Camera& camera : results[0].panorama.cameras) EXPECT_NEAR(camera.focal() / focal, 1, 0.03);
  EXPECT_EQ(saved_files(), 2U);
}

TEST_F(StitcherTest, FlatScan) {
  std::vector<Matrix3> views(4, Matrix3::Identity());
  for (int k = 0; k < 4; ++k) {
    views[static_cast<std::size_t>(k)](0, 2) = -(300 + 250.0 * k);
    views[static_cast<std::size_t>(k)](1, 2) = -500;
  }
  write_views("Flat", views);
  settings_.panorama.camera_motion = "planar";
  const auto results = Stitcher{settings_}.stitch(folder_ / "Flat", 1, true);
  ASSERT_EQ(results.size(), 1U);
  ASSERT_TRUE(results[0].panorama.is_planar());
  ASSERT_EQ(results[0].pictures.size(), 1U);
  const Raster& picture = results[0].pictures[0].panorama;
  EXPECT_NEAR(picture.height(), 480, 3);
  EXPECT_NEAR(picture.width(), 640 + 750, 3);
  double sum = 0;
  int count = 0;
  for (int y = 20; y < 460; ++y)
    for (int x = 20; x < 1370; ++x, ++count)
      sum += std::abs(picture.row(y)[3 * x] - scene_.row(500 + y)[3 * (300 + x)]);
  EXPECT_LT(sum / count, 5);
}

TEST_F(StitcherTest, OneBadSetDoesNotStopTheOthers) {
  std::vector<Matrix3> views(2, Matrix3::Identity());
  views[1](0, 2) = -200;
  write_views("Good", views);
  std::filesystem::create_directories(folder_ / "Bad");
  std::ofstream{folder_ / "Bad" / "01.jpg"} << "not an image";
  const std::vector<std::filesystem::path> folders{folder_ / "Bad", folder_ / "Good"};
  settings_.output.format = "jpg";
  const std::vector<int> failed = Stitcher{settings_}.stitch_all(folders, {1, 2});
  EXPECT_EQ(failed, (std::vector<int>{1}));
}

TEST_F(StitcherTest, SetsAtTheSameTimeGiveTheSameFiles) {
  settings_.files.write_log = false;  // it holds the runtimes
  std::vector<std::filesystem::path> folders;
  for (const int count : {2, 5, 3}) {
    std::vector<Matrix3> views(static_cast<std::size_t>(count), Matrix3::Identity());
    for (int k = 0; k < count; ++k) views[static_cast<std::size_t>(k)](0, 2) = -200.0 * k - 10 * count;
    const std::string name = "Set " + std::to_string(count);
    write_views(name, views);
    folders.push_back(folder_ / name);
  }
  const auto contents = [&](const std::string& at_once) {
    settings_.parallel.image_sets = at_once;
    const std::filesystem::path results = folder_ / ("results " + at_once);
    settings_.files.save_folder = results.string();
    EXPECT_TRUE(Stitcher{settings_}.stitch_all(folders, {1, 2, 3}).empty());
    std::map<std::string, std::string> files;
    for (const auto& entry : std::filesystem::directory_iterator{results}) {
      std::ifstream file{entry.path(), std::ios::binary};
      files[entry.path().filename().string()] = {std::istreambuf_iterator<char>{file}, {}};
    }
    return files;
  };
  const auto alone = contents("1");
  EXPECT_GE(alone.size(), 3U);
  const auto together = contents("3");
  ASSERT_EQ(alone.size(), together.size());
  for (const auto& [name, content] : alone) EXPECT_TRUE(together.contains(name) && together.at(name) == content) << name;
}

}  // namespace
}  // namespace autopanostitch
