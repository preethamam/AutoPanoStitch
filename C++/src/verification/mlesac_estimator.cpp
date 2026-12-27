#include "verification/mlesac_estimator.h"

#include <Eigen/LU>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>

#include "utils/random_stream.h"

namespace autopanostitch {

Matrix3 MlesacEstimator::normalization(const Eigen::Matrix2Xd& points, const std::vector<int>& used) {
  Vector2 center = Vector2::Zero();
  for (const int k : used) center += points.col(k);
  center /= static_cast<double>(used.size());
  double distance = 0;
  for (const int k : used) distance += (points.col(k) - center).norm();
  distance /= static_cast<double>(used.size());
  const double scale = distance > 0 ? std::numbers::sqrt2 / distance : 1;
  Matrix3 matrix = Matrix3::Identity();
  matrix(0, 0) = matrix(1, 1) = scale;
  matrix.topRightCorner<2, 1>() = -scale * center;
  return matrix;
}

Matrix3 MlesacEstimator::fit(const PointPairs& points, const std::vector<int>& used) const {
  if (type_ == TransformType::rigid) return fit_rigid(points, used);
  if (type_ == TransformType::translation) return fit_translation(points, used);
  return fit_linear(points, used, type_);
}

Matrix3 MlesacEstimator::fit_rigid(const PointPairs& points, const std::vector<int>& used) {
  Vector2 center_from = Vector2::Zero();
  Vector2 center_to = Vector2::Zero();
  for (const int k : used) {
    center_from += points.from.col(k);
    center_to += points.to.col(k);
  }
  center_from /= static_cast<double>(used.size());
  center_to /= static_cast<double>(used.size());
  Eigen::Matrix2d product = Eigen::Matrix2d::Zero();
  for (const int k : used) product += (points.from.col(k) - center_from) * (points.to.col(k) - center_to).transpose();
  if (!product.allFinite()) return Matrix3::Constant(std::numeric_limits<double>::quiet_NaN());
  const Eigen::JacobiSVD<Eigen::Matrix2d> svd{product, Eigen::ComputeFullU | Eigen::ComputeFullV};
  const double sign = (svd.matrixU() * svd.matrixV().transpose()).determinant() < 0 ? -1 : 1;  // no reflection
  const Eigen::Matrix2d rotation = svd.matrixV() * Eigen::Vector2d{1, sign}.asDiagonal() * svd.matrixU().transpose();
  Matrix3 matrix = Matrix3::Identity();
  matrix.topLeftCorner<2, 2>() = rotation;
  matrix.topRightCorner<2, 1>() = center_to - rotation * center_from;
  return matrix;
}

Matrix3 MlesacEstimator::fit_translation(const PointPairs& points, const std::vector<int>& used) {
  Vector2 shift = Vector2::Zero();
  for (const int k : used) shift += points.to.col(k) - points.from.col(k);
  Matrix3 matrix = Matrix3::Identity();
  matrix.topRightCorner<2, 1>() = shift / static_cast<double>(used.size());
  return matrix;
}

Matrix3 MlesacEstimator::fit_linear(const PointPairs& points, const std::vector<int>& used, TransformType type) {
  const Matrix3 from = normalization(points.from, used);
  const Matrix3 to = normalization(points.to, used);
  const Eigen::Index unknowns = type == TransformType::projective ? 9 : type == TransformType::affine ? 7 : 5;
  // At least as many rows as unknowns, so that the decomposition contains the last singular vector
  const Eigen::Index rows = 2 * static_cast<Eigen::Index>(used.size());
  Eigen::MatrixXd system = Eigen::MatrixXd::Zero(std::max(rows, unknowns), unknowns);
  Eigen::Index row = 0;
  for (const int k : used) {
    const Vector3 a = from * points.from.col(k).homogeneous();
    const Vector3 b = to * points.to.col(k).homogeneous();
    if (type == TransformType::similarity) {
      system.row(row) << -a.y(), a.x(), 0, -1, b.y();
      system.row(row + 1) << a.x(), a.y(), 1, 0, -b.x();
    } else {
      system.block<1, 3>(row, 3) = -a.transpose();
      system.block<1, 3>(row + 1, 0) = a.transpose();
      if (type == TransformType::affine) {
        system(row, 6) = b.y();
        system(row + 1, 6) = -b.x();
      } else {
        system.block<1, 3>(row, 6) = b.y() * a.transpose();
        system.block<1, 3>(row + 1, 6) = -b.x() * a.transpose();
      }
    }
    row += 2;
  }
  if (!system.allFinite()) return Matrix3::Constant(std::numeric_limits<double>::quiet_NaN());
  const Eigen::JacobiSVD<Eigen::MatrixXd> svd{system, Eigen::ComputeThinV};
  const Eigen::VectorXd h = svd.matrixV().col(unknowns - 1);
  Matrix3 normalized;
  if (type == TransformType::projective) {
    normalized = Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>{h.data()};
  } else if (type == TransformType::affine) {
    normalized << h[0], h[1], h[2], h[3], h[4], h[5], 0, 0, h[6];
  } else {
    normalized << h[0], h[1], h[2], -h[1], h[0], h[3], 0, 0, h[4];
  }
  const Matrix3 matrix = to.inverse() * normalized * from;
  return matrix / matrix(2, 2);
}

Eigen::ArrayXd MlesacEstimator::distances(const Matrix3& matrix, const PointPairs& points) {
  const Eigen::Matrix3Xd mapped = matrix * points.from.colwise().homogeneous();
  const Eigen::ArrayXd result = (mapped.colwise().hnormalized() - points.to).colwise().norm().transpose().array();
  return (mapped.row(2).transpose().array().abs() < std::numeric_limits<double>::epsilon())
      .select(std::numeric_limits<double>::infinity(), result);
}

std::optional<Homography> MlesacEstimator::estimate(const PointPairs& points, RandomStream& random) const {
  const int count = static_cast<int>(points.from.cols());
  const int smallest = sample_size();
  if (count < smallest) return std::nullopt;
  constexpr int max_skipped = 10000;
  int max_trials = max_trials_;
  int skipped = 0;
  double best_loss = max_distance_ * count;
  std::vector<int> inliers;
  std::vector<int> sample(static_cast<std::size_t>(smallest));

  for (int trial = 0; trial < max_trials && skipped < max_skipped;) {
    random.sample(count, sample);
    const Matrix3 matrix = fit(points, sample);
    if (!matrix.allFinite()) {
      ++skipped;
      continue;
    }
    ++trial;
    const Eigen::ArrayXd distance = distances(matrix, points);
    const double loss = distance.isNaN().any() ? best_loss : distance.min(max_distance_).sum();
    if (!(loss < best_loss)) continue;
    best_loss = loss;
    inliers.clear();
    for (int k = 0; k < count; ++k)
      if (distance[k] < max_distance_) inliers.push_back(k);
    max_trials = trials_needed(static_cast<int>(inliers.size()), count, max_trials);
  }
  if (inliers.size() < sample.size()) return std::nullopt;

  Homography result;
  result.matrix = fit(points, inliers);
  if (!result.matrix.allFinite()) return std::nullopt;
  const Eigen::ArrayXd distance = distances(result.matrix, points);
  for (int k = 0; k < count; ++k) {
    result.is_inlier.push_back(distance[k] < max_distance_ ? 1 : 0);
    result.inliers += result.is_inlier.back();
  }
  return result.inliers > 0 ? std::optional{std::move(result)} : std::nullopt;
}

}  // namespace autopanostitch
