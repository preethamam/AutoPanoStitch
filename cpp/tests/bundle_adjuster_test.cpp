#include "autopanostitch/bundle_adjuster.h"

#include <gtest/gtest.h>
#include <tbb/global_control.h>

#include <algorithm>
#include <cmath>
#include <vector>

#include "autopanostitch/message_log.h"
#include "autopanostitch/settings.h"
#include "autopanostitch/straightener.h"
#include "synthetic_scene.h"

namespace autopanostitch {
namespace {

constexpr ImageSize size{300, 400};

/// Panoramas of a scene.
/// @param settings Settings of the adjustment.
/// @param scene Images and true matches.
/// @return The panoramas.
std::vector<Panorama> adjust(const Settings& settings, const SyntheticScene& scene) {
  MessageLog log;
  return BundleAdjuster::create(settings)->adjust_all(scene.images, scene.links,
                                                      std::vector<int>(scene.images.size(), 0), log);
}

/// Compares the cameras with those of the scene.
/// @param panorama Panorama with the adjusted cameras.
/// @param scene Scene with the true cameras.
/// @param focal_error Largest relative error of the focal length.
/// @param degrees Largest error of the rotation.
void expect_true_cameras(const Panorama& panorama, const SyntheticScene& scene, double focal_error, double degrees) {
  ASSERT_EQ(panorama.cameras.size(), scene.cameras.size());
  ASSERT_FALSE(panorama.is_planar());
  for (std::size_t k = 0; k < scene.cameras.size(); ++k) {
    EXPECT_NEAR(panorama.cameras[k].focal() / scene.cameras[k].focal(), 1, focal_error);
    // Rotations are known up to a common one
    const Matrix3 found = panorama.cameras[k].rotation * panorama.cameras[0].rotation.transpose();
    const Matrix3 truth = scene.cameras[k].rotation * scene.cameras[0].rotation.transpose();
    EXPECT_LT(Rotation::angle(found * truth.transpose()), degrees);
  }
}

TEST(BundleAdjusterTest, ExactPoints) {
  const SyntheticScene scene{{-30, -15, 0, 15, 30}, 500, size};
  const auto panoramas = adjust(Settings{}, scene);
  ASSERT_EQ(panoramas.size(), 1U);
  expect_true_cameras(panoramas[0], scene, 1e-4, 0.01);
}

TEST(BundleAdjusterTest, NoisyPointsInAllVariants) {
  const SyntheticScene scene{{-30, -15, 0, 15, 30}, 500, size, 0.5};
  for (const bool one_direction : {false, true})
    for (const char* method : {"shumSzeliskiOneHPaper", "wConstraint"}) {
      Settings settings;
      settings.adjustment.one_direction = one_direction;
      settings.adjustment.focal_method = method;
      const auto panoramas = adjust(settings, scene);
      ASSERT_EQ(panoramas.size(), 1U);
      expect_true_cameras(panoramas[0], scene, 0.01, 0.2);
    }
}

TEST(BundleAdjusterTest, FullTurn) {
  std::vector<double> angles;
  for (int k = 0; k < 18; ++k) angles.push_back(20.0 * k);
  const SyntheticScene scene{angles, 500, size, 0.3};
  const auto panoramas = adjust(Settings{}, scene);
  ASSERT_EQ(panoramas.size(), 1U);
  expect_true_cameras(panoramas[0], scene, 0.01, 0.3);
}

TEST(BundleAdjusterTest, ThreadsDoNotChangeTheCameras) {
  const SyntheticScene scene{{-30, -15, 0, 15, 30}, 500, size, 0.5};
  const auto all = adjust(Settings{}, scene);
  const tbb::global_control one{tbb::global_control::max_allowed_parallelism, 1};
  const auto single = adjust(Settings{}, scene);
  for (std::size_t k = 0; k < all[0].cameras.size(); ++k) {
    EXPECT_EQ(all[0].cameras[k].intrinsics, single[0].cameras[k].intrinsics);
    EXPECT_EQ(all[0].cameras[k].rotation, single[0].cameras[k].rotation);
  }
}

/// Flat scenes: every motion has to be recovered, and "auto" must not choose a simpler one.
class FlatSceneTest : public ::testing::TestWithParam<const char*> {
 protected:
  /// From image k to the first one.
  /// @param name Flat motion.
  /// @param k Position of the image.
  /// @return Homography.
  static Matrix3 motion(const std::string& name, int k) {
    const double t = k;
    Matrix3 result = Matrix3::Identity();
    result(0, 2) = 120 * t;
    result(1, 2) = 8 * t;
    if (name == "translation") return result;
    const double angle = 0.04 * t;
    const double scale = 1 + 0.02 * t;
    result.topLeftCorner<2, 2>() << scale * std::cos(angle), -scale * std::sin(angle), scale * std::sin(angle),
        scale * std::cos(angle);
    if (name == "planar") return result;
    result(0, 1) += 0.05 * t;
    result(1, 1) *= 1 + 0.03 * t;
    if (name == "planarSkew") return result;
    result(2, 0) = 5e-5 * t;
    result(2, 1) = -4e-5 * t;
    return result;
  }
};

TEST_P(FlatSceneTest, FindsTheMotion) {
  const std::string name = GetParam();
  constexpr int count = 4;
  RandomStream random{3};
  SyntheticScene scene{{0, 1, 2, 3}, 500, size};  // only for the images
  scene.links.clear();
  std::vector<std::vector<int>> seen(count, std::vector<int>(2500, -1));
  std::vector<Vector2> points(2500);
  for (Vector2& point : points) point = {900 * random.uniform() - 50, 450 * random.uniform() - 50};
  for (int k = 0; k < count; ++k) {
    auto& keypoints = scene.images[static_cast<std::size_t>(k)].features.keypoints;
    keypoints.clear();
    const Matrix3 from_plane = motion(name, k).inverse();
    for (std::size_t p = 0; p < points.size(); ++p) {
      const Vector2 x = (from_plane * points[p].homogeneous()).hnormalized();
      if (x.x() < 0 || x.y() < 0 || x.x() > 399 || x.y() > 299) continue;
      seen[static_cast<std::size_t>(k)][p] = static_cast<int>(keypoints.size());
      keypoints.push_back({static_cast<float>(x.x() + 0.3 * SyntheticScene::normal(random)),
                           static_cast<float>(x.y() + 0.3 * SyntheticScene::normal(random))});
    }
  }
  for (int j = 1; j < count; ++j)
    for (int i = 0; i < j; ++i) {
      ImagePair link{.i = i, .j = j, .matches = {}, .homography = motion(name, i).inverse() * motion(name, j)};
      for (std::size_t p = 0; p < points.size(); ++p) {
        const int a = seen[static_cast<std::size_t>(i)][p];
        const int b = seen[static_cast<std::size_t>(j)][p];
        if (a >= 0 && b >= 0) link.matches.push_back({static_cast<std::uint32_t>(a), static_cast<std::uint32_t>(b)});
      }
      if (link.matches.size() >= 20) scene.links.push_back(std::move(link));
    }

  Settings settings;
  settings.panorama.camera_motion = name;
  const auto panoramas = adjust(settings, scene);
  ASSERT_EQ(panoramas.size(), 1U);
  const Panorama& panorama = panoramas[0];
  ASSERT_TRUE(panorama.is_planar());
  EXPECT_EQ(panorama.cameras[0].flat_motion, name);
  double error = 0;
  for (int k = 0; k < count; ++k) {
    const Matrix3 truth = motion(name, panorama.reference).inverse() * motion(name, k);
    for (const Vector2& corner : {Vector2{0, 0}, Vector2{399, 0}, Vector2{0, 299}, Vector2{399, 299}})
      error = std::max(
          error,
          ((panorama.cameras[static_cast<std::size_t>(k)].plane_homography * corner.homogeneous()).hnormalized() -
           (truth * corner.homogeneous()).hnormalized())
              .norm());
  }
  EXPECT_LT(error, 1.5);
}

INSTANTIATE_TEST_SUITE_P(Motions, FlatSceneTest,
                         ::testing::Values("translation", "planar", "planarSkew", "planarPerspective"),
                         [](const auto& info) { return std::string{info.param}; });

TEST(StraightenerTest, LevelsATiltedPanorama) {
  const SyntheticScene scene{{-30, -15, 0, 15, 30}, 500, size};
  const Matrix3 tilt = Rotation::from_vector({0.15, 0, 0.2});
  std::vector<Panorama> panoramas(1);
  panoramas[0].images = {0, 1, 2, 3, 4};
  panoramas[0].cameras = scene.cameras;
  panoramas[0].reference = 2;
  for (Camera& camera : panoramas[0].cameras) camera.rotation = camera.rotation * tilt;
  MessageLog log;
  Straightener{Settings{}.straightening}.straighten(panoramas, log);
  // The horizontal axes of the level cameras have no vertical part
  for (const Camera& camera : panoramas[0].cameras) EXPECT_NEAR(camera.rotation(0, 1), 0, 1e-6);
  for (const Camera& camera : panoramas[0].cameras) EXPECT_GT(camera.rotation(1, 1), 0.9);

  Settings off;
  off.straightening.enabled = false;
  std::vector<Panorama> same = panoramas;
  same[0].cameras[0].rotation = tilt;
  Straightener{off.straightening}.straighten(same, log);
  EXPECT_EQ(same[0].cameras[0].rotation, tilt);
}

}  // namespace
}  // namespace autopanostitch
