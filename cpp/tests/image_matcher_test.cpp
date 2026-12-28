#include "autopanostitch/image_matcher.h"

#include <gtest/gtest.h>
#include <tbb/global_control.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "autopanostitch/homography_estimator.h"
#include "autopanostitch/message_log.h"
#include "autopanostitch/settings.h"
#include "synthetic_scene.h"
#include "utils/rotation.h"

namespace autopanostitch {
namespace {

constexpr ImageSize size{300, 400};

/// Largest error of a homography at the image corners in pixels.
/// @param a First homography.
/// @param b Second homography.
/// @return The error.
double corner_error(const Matrix3& a, const Matrix3& b) {
  double error = 0;
  for (const Vector2& corner : {Vector2{0, 0}, Vector2{399, 0}, Vector2{0, 299}, Vector2{399, 299}})
    error =
        std::max(error, ((a * corner.homogeneous()).hnormalized() - (b * corner.homogeneous()).hnormalized()).norm());
  return error;
}

TEST(HomographyEstimatorTest, FindsTheModelDespiteWrongMatches) {
  const SyntheticScene scene{{0, 15}, 500, size, 0.3};
  const ImagePair& link = scene.links.at(0);
  const auto count = static_cast<Eigen::Index>(link.matches.size());
  PointPairs points{.from = Eigen::Matrix2Xd(2, count), .to = Eigen::Matrix2Xd(2, count)};
  for (Eigen::Index k = 0; k < count; ++k) {
    const Match& match = link.matches[static_cast<std::size_t>(k)];
    const Keypoint& a = scene.images[0].features.keypoints[match.i];
    const Keypoint& b = scene.images[1].features.keypoints[match.j];
    points.to.col(k) << a.x, a.y;
    points.from.col(k) << b.x, b.y;
  }
  RandomStream noise{9};
  const Eigen::Index wrong = count * 2 / 5;
  for (Eigen::Index k = 0; k < wrong; ++k) points.to.col(k) << 400 * noise.uniform(), 300 * noise.uniform();

  for (const char* method : {"ransac", "mlesac", "OpenCV"}) {
    int failures = 0;
    for (int seed = 0; seed < 50; ++seed) {
      Settings settings;
      if (std::string{method} == "OpenCV")
        settings.verification.use_opencv = true;
      else
        settings.verification.method = method;
      RandomStream random = RandomStream::for_pair(seed, 0, 1);
      const auto found = HomographyEstimator::create(settings.verification)->estimate(points, random);
      const bool is_right =
          found && corner_error(found->matrix, link.homography) < 3 && found->inliers >= (count - wrong) * 9 / 10;
      failures += is_right ? 0 : 1;
    }
    EXPECT_EQ(failures, 0) << method;
  }
}

/// @return Settings of RANSAC, MLESAC and OpenCV.
std::vector<Settings> all_estimators() {
  std::vector<Settings> result(3);
  result[1].verification.method = "mlesac";
  result[2].verification.use_opencv = true;
  return result;
}

/// Points whose partners follow a transform with a noise of 0.2 pixels; the first ones are wrong.
/// @param truth The transform.
/// @param count Number of pairs.
/// @param wrong Number of wrong pairs.
/// @param random Random numbers.
/// @return The points.
PointPairs make_points(const Matrix3& truth, Eigen::Index count, Eigen::Index wrong, RandomStream& random) {
  PointPairs points{.from = Eigen::Matrix2Xd(2, count), .to = Eigen::Matrix2Xd(2, count)};
  for (Eigen::Index k = 0; k < count; ++k) {
    points.from.col(k) << 600 * random.uniform(), 600 * random.uniform();
    if (k < wrong)
      points.to.col(k) << 600 * random.uniform(), 600 * random.uniform();
    else
      points.to.col(k) = (truth * points.from.col(k).homogeneous()).hnormalized() +
                         0.2 * Vector2{SyntheticScene::normal(random), SyntheticScene::normal(random)};
  }
  return points;
}

TEST(HomographyEstimatorTest, FindsAllTypesOfTransforms) {
  // The transforms and limits of testTransforms.m
  const double c = std::cos(Rotation::radians(10));
  const double s = std::sin(Rotation::radians(10));
  std::vector<std::pair<TransformType, Matrix3>> transforms(5);
  transforms[0].first = TransformType::translation;
  transforms[0].second << 1, 0, 40, 0, 1, -25, 0, 0, 1;
  transforms[1].first = TransformType::rigid;
  transforms[1].second << c, -s, 40, s, c, -25, 0, 0, 1;
  transforms[2].first = TransformType::similarity;
  transforms[2].second << 1.2 * c, -1.2 * s, 40, 1.2 * s, 1.2 * c, -25, 0, 0, 1;
  transforms[3].first = TransformType::affine;
  transforms[3].second << 1.1, 0.1, 40, -0.05, 0.9, -25, 0, 0, 1;
  transforms[4].first = TransformType::projective;
  transforms[4].second << 1.1, 0.1, 40, -0.05, 0.9, -25, 1e-4, -5e-5, 1;
  for (Settings& settings : all_estimators()) {
    settings.verification.max_distance = 2;
    settings.verification.max_trials = 2000;
    for (const auto& [type, truth] : transforms) {
      const auto estimator = HomographyEstimator::create(settings.verification, type);
      for (std::uint64_t seed = 0; seed < 20; ++seed) {
        RandomStream random{seed};
        const PointPairs points = make_points(truth, 200, 60, random);
        const auto found = estimator->estimate(points, random);
        ASSERT_TRUE(found) << static_cast<int>(type);
        EXPECT_LT(corner_error(found->matrix, truth), 1) << static_cast<int>(type);
        EXPECT_GT(std::ranges::count(found->is_inlier.begin() + 60, found->is_inlier.end(), 1), 130);
        EXPECT_EQ(std::ranges::count(found->is_inlier, 1), found->inliers);
      }
    }
  }
}

TEST(HomographyEstimatorTest, RigidKeepsTheScale) {
  // The points of the second image are 1% larger; a rigid transform must not follow them
  const double c = 1.01 * std::cos(Rotation::radians(10));
  const double s = 1.01 * std::sin(Rotation::radians(10));
  Matrix3 truth;
  truth << c, -s, 40, s, c, -25, 0, 0, 1;
  for (Settings& settings : all_estimators()) {
    settings.verification.max_distance = 2;
    settings.verification.max_trials = 2000;
    const auto estimator = HomographyEstimator::create(settings.verification, TransformType::rigid);
    for (std::uint64_t seed = 0; seed < 20; ++seed) {
      RandomStream random{seed};
      const auto found = estimator->estimate(make_points(truth, 200, 0, random), random);
      ASSERT_TRUE(found);
      const Eigen::Matrix2d turn = found->matrix.topLeftCorner<2, 2>();
      EXPECT_LT((turn.transpose() * turn - Eigen::Matrix2d::Identity()).norm(), 1e-12);
      EXPECT_GT(turn.determinant(), 0);
      EXPECT_LT(found->inliers, 150);
    }
  }
}

TEST(HomographyEstimatorTest, ManyPointsDoNotStopTheSearch) {
  // With more than 46,000 points the chance of a sample of right matches was rounded to 0 after the
  // first one, and the search ended with four inliers
  Matrix3 truth;
  truth << 1.1, 0.1, 40, -0.05, 0.9, -25, 1e-4, -5e-5, 1;
  RandomStream noise{3};
  const PointPairs points = make_points(truth, 50000, 15000, noise);
  for (const Settings& settings : all_estimators())
    for (std::uint64_t seed = 0; seed < 20; ++seed) {
      RandomStream random{seed};
      const auto found = HomographyEstimator::create(settings.verification)->estimate(points, random);
      ASSERT_TRUE(found);
      EXPECT_GT(found->inliers, 34000);
    }
}

TEST(HomographyEstimatorTest, TooFewPoints) {
  RandomStream random{1};
  for (const Settings& settings : all_estimators()) {
    for (const Eigen::Index count : {0, 3}) {
      const PointPairs points{.from = Eigen::Matrix2Xd::Random(2, count), .to = Eigen::Matrix2Xd::Random(2, count)};
      EXPECT_FALSE(HomographyEstimator::create(settings.verification)->estimate(points, random));
    }
    // The same point many times must not stop the program
    for (const auto type : {TransformType::projective, TransformType::affine, TransformType::similarity,
                            TransformType::rigid, TransformType::translation}) {
      const PointPairs points{.from = Eigen::Matrix2Xd::Ones(2, 10), .to = Eigen::Matrix2Xd::Ones(2, 10)};
      EXPECT_NO_THROW(
          static_cast<void>(HomographyEstimator::create(settings.verification, type)->estimate(points, random)));
    }
  }
}

TEST(ImageMatcherTest, SeparatesTwoPanoramas) {
  // The two groups show different directions
  const SyntheticScene scene{{0, 15, 30, 150, 165}, 500, size, 0.3};
  std::vector<ImagePair> pairs = ImagePair::all(5);
  for (const ImagePair& link : scene.links) pairs[ImagePair::number(link.i, link.j)].matches = link.matches;
  // Random matches between the groups
  RandomStream random{2};
  auto& wrong = pairs[ImagePair::number(1, 3)].matches;
  for (int k = 0; k < 40; ++k)
    wrong.push_back(
        {static_cast<std::uint32_t>(random.below(static_cast<int>(scene.images[1].features.keypoints.size()))),
         static_cast<std::uint32_t>(random.below(static_cast<int>(scene.images[3].features.keypoints.size())))});
  const Settings settings;
  MessageLog log;
  const auto run = [&] { return ImageMatcher{settings.verification}.match(scene.images, pairs, log); };
  const ImageMatcher::Result result = run();
  EXPECT_EQ(result.components, (std::vector<int>{0, 0, 0, 1, 1}));
  ASSERT_FALSE(result.links.empty());
  for (const ImagePair& link : result.links)
    EXPECT_LT(corner_error(link.homography, scene.homography(link.i, link.j)), 3);

  const tbb::global_control one{tbb::global_control::max_allowed_parallelism, 1};
  const ImageMatcher::Result again = run();
  ASSERT_EQ(again.links.size(), result.links.size());
  for (std::size_t k = 0; k < again.links.size(); ++k) {
    EXPECT_EQ(again.links[k].matches, result.links[k].matches);
    EXPECT_EQ(again.links[k].homography, result.links[k].homography);
  }
}

TEST(ImageMatcherTest, ConnectedComponents) {
  const std::vector<ImagePair> links{{.i = 0, .j = 3}, {.i = 2, .j = 4}, {.i = 3, .j = 5}};
  EXPECT_EQ(ImageMatcher::connected_components(links, 6), (std::vector<int>{0, 1, 2, 0, 2, 0}));
}

}  // namespace
}  // namespace autopanostitch
