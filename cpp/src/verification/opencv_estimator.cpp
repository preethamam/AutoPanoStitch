#include "verification/opencv_estimator.h"

#include <Eigen/Geometry>
#include <algorithm>
#include <limits>
#include <opencv2/calib3d.hpp>

#include "utils/random_stream.h"

namespace autopanostitch {

std::optional<Homography> OpenCvEstimator::estimate(const PointPairs& points, RandomStream& random) const {
  const int count = static_cast<int>(points.from.cols());
  if (count < sample_size()) return std::nullopt;
  std::vector<cv::Point2d> from;
  std::vector<cv::Point2d> to;
  for (Eigen::Index k = 0; k < points.from.cols(); ++k) {
    from.emplace_back(points.from(0, k), points.from(1, k));
    to.emplace_back(points.to(0, k), points.to(1, k));
  }

  // cv::USAC_DEFAULT with our random numbers. It scores with MSAC, as estgeotform2d does
  cv::UsacParams options;
  options.confidence = confidence_;
  options.maxIterations = max_trials_;
  options.threshold = max_distance_;
  options.score = cv::SCORE_METHOD_MSAC;
  options.sampler = cv::SAMPLING_UNIFORM;
  options.loMethod = cv::LOCAL_OPTIM_INNER_AND_ITER_LO;
  options.randomGeneratorState = random.below(std::numeric_limits<int>::max());

  cv::Mat model;
  cv::Mat mask;
  const auto trials = static_cast<std::size_t>(max_trials_);
  switch (type_) {
    case TransformType::projective:
      model = cv::findHomography(from, to, mask, options);
      break;
    case TransformType::affine:
      model = cv::estimateAffine2D(from, to, mask, options);
      break;
    case TransformType::similarity:
    case TransformType::rigid:
      model = cv::estimateAffinePartial2D(from, to, mask, cv::RANSAC, max_distance_, trials, confidence_);
      break;
    case TransformType::translation: {
      const cv::Vec2d shift = cv::estimateTranslation2D(from, to, mask, cv::RANSAC, max_distance_, trials, confidence_);
      model = cv::Mat::eye(2, 3, CV_64F);
      model.at<double>(0, 2) = shift[0];
      model.at<double>(1, 2) = shift[1];
      break;
    }
  }
  if (model.empty() || static_cast<int>(mask.total()) != count) return std::nullopt;
  model.convertTo(model, CV_64F);

  Homography result;
  for (int row = 0; row < model.rows; ++row)
    for (int column = 0; column < 3; ++column) result.matrix(row, column) = model.at<double>(row, column);
  for (int k = 0; k < count; ++k) result.is_inlier.push_back(mask.at<std::uint8_t>(k) != 0 ? 1 : 0);
  if (type_ == TransformType::rigid) make_rigid(points, result);
  result.inliers = static_cast<int>(std::ranges::count(result.is_inlier, 1));
  if (result.inliers < sample_size() || !result.matrix.allFinite()) return std::nullopt;
  return result;
}

void OpenCvEstimator::make_rigid(const PointPairs& points, Homography& result) const {
  const auto count = static_cast<Eigen::Index>(std::ranges::count(result.is_inlier, 1));
  if (count < sample_size()) return;
  Eigen::Matrix2Xd from(2, count);
  Eigen::Matrix2Xd to(2, count);
  Eigen::Index next = 0;
  for (Eigen::Index k = 0; k < points.from.cols(); ++k) {
    if (result.is_inlier[static_cast<std::size_t>(k)] == 0) continue;
    from.col(next) = points.from.col(k);
    to.col(next++) = points.to.col(k);
  }
  result.matrix = Eigen::umeyama(from, to, false);
  for (Eigen::Index k = 0; k < points.from.cols(); ++k) {
    const Vector2 mapped = (result.matrix * points.from.col(k).homogeneous()).head<2>();
    result.is_inlier[static_cast<std::size_t>(k)] = (mapped - points.to.col(k)).norm() < max_distance_ ? 1 : 0;
  }
}

}  // namespace autopanostitch
