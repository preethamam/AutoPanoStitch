#include "adjustment/normal_equations.h"

#include <gtest/gtest.h>

#include <Eigen/LU>
#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "adjustment/camera_optimizer.h"
#include "adjustment/flat_adjuster.h"
#include "adjustment/homography_optimizer.h"
#include "adjustment/motion_model.h"
#include "adjustment/rotating_adjuster.h"
#include "autopanostitch/message_log.h"
#include "autopanostitch/settings.h"
#include "grid_scene.h"
#include "synthetic_scene.h"

namespace autopanostitch {
namespace {

/// The sparse solver has to find the solution of the full matrix.
class BlockCholeskyTest : public ::testing::TestWithParam<int> {};

TEST_P(BlockCholeskyTest, SolvesLikeAFullMatrix) {
  const int count = GetParam();
  RandomStream random{11};
  std::vector<std::array<int, 2>> links;
  for (int i = 0; i + 1 < count; ++i) links.push_back({i, i + 1});
  for (int k = 0; k < count; ++k)
    if (const std::array<int, 2> link{random.below(count), random.below(count)}; link[0] != link[1])
      links.push_back(link);
  // Image 2 has one parameter, image 5 none and the others four
  std::vector<BlockCholesky::Range> images(static_cast<std::size_t>(count));
  int parameters = 0;
  for (int k = 0; k < count; ++k) {
    if (k == 5) continue;
    images[static_cast<std::size_t>(k)] = {.first = parameters, .width = k == 2 ? 1 : 4};
    parameters += k == 2 ? 1 : 4;
  }
  NormalEquations full{images, links, false};
  NormalEquations sparse{images, links, true};
  full.set_zero();
  sparse.set_zero();
  const auto noise = [&random] { return SyntheticScene::normal(random); };
  for (const std::array<int, 2>& link : links) {
    const std::array<int, 2> width{images[static_cast<std::size_t>(link[0])].width,
                                   images[static_cast<std::size_t>(link[1])].width};
    if (width[0] == 0 || width[1] == 0) continue;
    const Eigen::MatrixXd half = Eigen::MatrixXd::NullaryExpr(width[0] + width[1], 9, noise);
    const Eigen::MatrixXd system = half * half.transpose();
    for (std::size_t a = 0; a < 2; ++a)
      for (std::size_t b = 0; b < 2; ++b)
        for (NormalEquations* equations : {&full, &sparse})
          equations->add(link[a], link[b],
                         system.block(a == 0 ? 0 : width[0], b == 0 ? 0 : width[0], width[a], width[b]));
  }
  const Eigen::VectorXd gradient = Eigen::VectorXd::NullaryExpr(parameters, noise);
  const Eigen::VectorXd damping = Eigen::VectorXd::LinSpaced(parameters, 0.1, 1);
  Eigen::VectorXd expected;
  Eigen::VectorXd found;
  ASSERT_TRUE(full.solve(damping, gradient, expected));
  for (int repetition = 0; repetition < 2; ++repetition) {  // solving must not change the matrix
    ASSERT_TRUE(sparse.solve(damping, gradient, found));
    EXPECT_LT((found - expected).norm(), 1e-10 * expected.norm());
  }
  EXPECT_FALSE(sparse.solve(Eigen::VectorXd::Constant(parameters, -1e3), gradient, found));
}

INSTANTIATE_TEST_SUITE_P(Images, BlockCholeskyTest, ::testing::Values(7, 60));

TEST(BlockCholeskyMemoryTest, StoresFewBlocks) {
  const GridScene scene{"planarPerspective", 40, 26};
  std::vector<std::array<int, 2>> links;
  for (const LinkedPoints& link : scene.links) links.push_back({link.i, link.j});
  std::vector<BlockCholesky::Range> images;
  for (int k = 0; k < 1040; ++k) images.push_back({.first = 8 * k, .width = 8});
  EXPECT_LT(static_cast<double>(BlockCholesky(images, links).size()), 0.05 * 8320 * 8320);
}

/// Limits that make the normal equations of any scene full or sparse.
constexpr int always_full = 1'000'000;
constexpr int always_sparse = 1;

/// Largest distance between the corners of the images after mapping them with two homographies.
/// @param a Homography of each image.
/// @param b The other homographies.
/// @return Distance in pixels.
double largest_distance(const std::vector<Matrix3>& a, const std::vector<Matrix3>& b) {
  double distance = 0;
  for (std::size_t k = 0; k < a.size(); ++k)
    for (const Vector3& corner : {Vector3{0, 0, 1}, Vector3{799, 0, 1}, Vector3{0, 599, 1}, Vector3{799, 599, 1}})
      distance = std::max(distance, ((a[k] * corner).hnormalized() - (b[k] * corner).hnormalized()).norm());
  return distance;
}

/// The same for the homographies between linked images. Errors of the points add up over many
/// images, so the outer images of a large scene can be far off, although the fit is correct.
/// @param found Homography of each image.
/// @param scene Scene with the true homographies.
/// @return Distance in pixels.
double neighbor_error(const std::vector<Matrix3>& found, const GridScene& scene) {
  std::vector<Matrix3> a;
  std::vector<Matrix3> b;
  for (const LinkedPoints& link : scene.links) {
    const auto i = static_cast<std::size_t>(link.i);
    const auto j = static_cast<std::size_t>(link.j);
    a.push_back(found[i].inverse() * found[j]);
    b.push_back(scene.to_first[i].inverse() * scene.to_first[j]);
  }
  return largest_distance(a, b);
}

/// Plane homographies of cameras.
/// @param cameras The cameras.
/// @return One homography per camera.
std::vector<Matrix3> homographies_of(const std::vector<Camera>& cameras) {
  std::vector<Matrix3> result;
  for (const Camera& camera : cameras) result.push_back(camera.plane_homography);
  return result;
}

/// Compares two results of the same scene.
/// @param found Cameras to check.
/// @param expected The other cameras.
/// @param tolerance Largest error of the rotations in radians, and relative error of the focal lengths.
void expect_equal(const std::vector<Camera>& found, const std::vector<Camera>& expected, double tolerance) {
  ASSERT_EQ(found.size(), expected.size());
  for (std::size_t k = 0; k < found.size(); ++k) {
    EXPECT_EQ(found[k].flat_motion, expected[k].flat_motion);
    EXPECT_NEAR(found[k].focal() / expected[k].focal(), 1, tolerance);
    EXPECT_LT((found[k].rotation - expected[k].rotation).cwiseAbs().maxCoeff(), tolerance);
  }
  EXPECT_LT(largest_distance(homographies_of(found), homographies_of(expected)), 1e3 * tolerance);
}

/// Compares rotating cameras with those of the scene; the first one defines the world.
/// @param cameras Cameras to check.
/// @param scene Scene with the true cameras.
/// @param tolerance Largest error of the rotations in radians, and relative error of the focal lengths.
void expect_true_cameras(const std::vector<Camera>& cameras, const GridScene& scene, double tolerance) {
  for (std::size_t k = 0; k < cameras.size(); ++k) {
    EXPECT_NEAR(cameras[k].focal() / scene.cameras[k].focal(), 1, tolerance);
    const Matrix3 found = cameras[k].rotation * cameras[0].rotation.transpose();
    const Matrix3 truth = scene.cameras[k].rotation * scene.cameras[0].rotation.transpose();
    EXPECT_LT((found - truth).cwiseAbs().maxCoeff(), tolerance);
  }
}

/// Adjusts all cameras of a scene from wrong start values.
/// @param scene The scene.
/// @param settings Settings of the adjustment.
/// @param sparse_from Number of cameras from which on the equations are sparse.
/// @param cameras Start values; replaced by the adjusted cameras.
/// @return Error and number of steps.
CameraOptimizer::Report adjust(const GridScene& scene, const AdjustmentSettings& settings, int sparse_from,
                               std::vector<Camera>& cameras) {
  CameraOptimizer optimizer{scene.links, settings, sparse_from};
  return optimizer.refine(cameras, std::vector<char>(cameras.size(), 1), 0, 50);
}

TEST(RotatingEquationsTest, SparseEqualsFull) {
  GridScene scene{"rotating", 8, 5, 0.3};
  const std::vector<Camera> start = scene.wrong_cameras();
  for (const bool one_direction : {false, true}) {
    AdjustmentSettings settings;
    settings.one_direction = one_direction;
    std::vector<Camera> full = start;
    std::vector<Camera> sparse = start;
    const CameraOptimizer::Report expected = adjust(scene, settings, 41, full);
    const CameraOptimizer::Report found = adjust(scene, settings, 40, sparse);
    EXPECT_EQ(found.iterations, expected.iterations);
    EXPECT_NEAR(found.rmse, expected.rmse, 1e-9);
    expect_equal(sparse, full, 1e-8);
    expect_true_cameras(full, scene, 0.01);
  }
}

TEST(RotatingEquationsTest, FindsManyCameras) {
  GridScene scene = GridScene::large("rotating");
  std::vector<Camera> cameras = scene.wrong_cameras();
  adjust(scene, AdjustmentSettings{}, NormalEquations::sparse_from, cameras);
  expect_true_cameras(cameras, scene, 1e-4);
}

/// Every flat motion, on images that moved like that.
class FlatEquationsTest : public ::testing::TestWithParam<const char*> {
 protected:
  /// Adjusts all homographies of a scene from wrong start values.
  /// @param scene The scene.
  /// @param start Homography from each image to the first one.
  /// @param sparse_from Number of images from which on the equations are sparse.
  /// @return The adjusted homographies.
  static HomographyOptimizer::Result adjust_flat(const GridScene& scene, const std::vector<Matrix3>& start,
                                                 int sparse_from) {
    const auto models = MotionModel::simpler_than(GetParam(), true);
    return HomographyOptimizer{*models.front(), AdjustmentSettings{}, sparse_from}.refine(scene.links, scene.sizes, 0,
                                                                                          start);
  }
};

TEST_P(FlatEquationsTest, SparseEqualsFull) {
  GridScene scene{GetParam(), 8, 5, 0.3};
  const std::vector<Matrix3> start = scene.wrong_homographies();
  const HomographyOptimizer::Result full = adjust_flat(scene, start, 41);
  const HomographyOptimizer::Result sparse = adjust_flat(scene, start, 40);
  EXPECT_EQ(sparse.iterations, full.iterations);
  EXPECT_NEAR(sparse.rmse, full.rmse, 1e-9);
  EXPECT_LT(largest_distance(sparse.to_seed, full.to_seed), 1e-5);
  EXPECT_LT(neighbor_error(full.to_seed, scene), 2);
}

TEST_P(FlatEquationsTest, FindsManyHomographies) {
  GridScene scene = GridScene::large(GetParam(), 0.01);
  const auto fit = adjust_flat(scene, scene.wrong_homographies(), NormalEquations::sparse_from);
  EXPECT_EQ(fit.images, static_cast<int>(scene.sizes.size()));
  EXPECT_LT(neighbor_error(fit.to_seed, scene), 0.1);
}

INSTANTIATE_TEST_SUITE_P(Motions, FlatEquationsTest,
                         ::testing::Values("translation", "planar", "planarSkew", "planarPerspective"),
                         [](const auto& info) { return std::string{info.param}; });

/// The whole adjustment has to find every motion, given or detected, with all kinds of equations.
class CameraMotionTest : public ::testing::TestWithParam<const char*> {};

TEST_P(CameraMotionTest, WholeAdjustment) {
  const std::string motion = GetParam();
  const bool is_rotating = motion == "rotating";
  // More images than the usual limit: the first ones of a rotating camera have full equations
  const GridScene scene{motion, 16, 8, 0.3};
  ASSERT_GT(static_cast<int>(scene.sizes.size()), NormalEquations::sparse_from);
  for (const bool is_detected : {false, true}) {
    const auto adjust_all = [&](int sparse_from) {
      MessageLog log;
      const AdjustmentSettings settings;
      return is_rotating || is_detected
                 ? RotatingAdjuster{settings, is_detected, sparse_from}.adjust(scene.links, scene.sizes, log).cameras
                 : FlatAdjuster{settings, motion, sparse_from}.adjust(scene.links, scene.sizes, log).cameras;
    };
    const std::vector<Camera> full = adjust_all(always_full);
    expect_equal(adjust_all(always_sparse), full, 1e-6);
    expect_equal(adjust_all(NormalEquations::sparse_from), full, 1e-6);
    EXPECT_EQ(full[0].flat_motion, is_rotating ? "" : motion);
    if (is_rotating)
      expect_true_cameras(full, scene, 0.01);
    else
      EXPECT_LT(neighbor_error(homographies_of(full), scene), 2);
  }
}

INSTANTIATE_TEST_SUITE_P(Motions, CameraMotionTest,
                         ::testing::Values("rotating", "translation", "planar", "planarSkew", "planarPerspective"),
                         [](const auto& info) { return std::string{info.param}; });

}  // namespace
}  // namespace autopanostitch
