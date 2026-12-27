#include "verification/ransac_estimator.h"

#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <Eigen/SVD>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

#include "utils/random_stream.h"
#include "utils/statistics.h"

namespace autopanostitch {

Matrix3 RansacEstimator::from_basis(const Eigen::Matrix2Xd& points, const int* sample) {
  Matrix3 corners;
  for (int k = 0; k < 3; ++k) corners.col(k) << points.col(sample[k]), 1;
  const Vector3 weights = corners.inverse() * Vector3{points(0, sample[3]), points(1, sample[3]), 1};
  return corners * weights.asDiagonal();
}

Matrix3 RansacEstimator::through_four(const PointPairs& points, const int* sample) {
  const Matrix3 matrix = from_basis(points.to, sample) * from_basis(points.from, sample).inverse();
  return matrix / matrix(2, 2);
}

bool RansacEstimator::is_valid(const Matrix3& matrix) {
  constexpr double eps = std::numeric_limits<double>::epsilon();
  if (!matrix.allFinite() || std::abs(matrix.determinant()) <= eps) return false;
  const double condition =
      matrix.cwiseAbs().colwise().sum().maxCoeff() * matrix.inverse().cwiseAbs().colwise().sum().maxCoeff();
  return 1 / condition > eps;
}

void RansacEstimator::squared_errors(const Matrix3& matrix, const PointPairs& points, Eigen::ArrayXd& errors) const {
  const auto distance = [](const Matrix3& h, const Eigen::Matrix2Xd& from, const Eigen::Matrix2Xd& to, Eigen::Index k) {
    const double w = h(2, 0) * from(0, k) + h(2, 1) * from(1, k) + h(2, 2);
    const double x = (h(0, 0) * from(0, k) + h(0, 1) * from(1, k) + h(0, 2)) / w - to(0, k);
    const double y = (h(1, 0) * from(0, k) + h(1, 1) * from(1, k) + h(1, 2)) / w - to(1, k);
    return x * x + y * y;
  };
  if (type_ != TransformType::projective) {
    for (Eigen::Index k = 0; k < errors.size(); ++k) errors[k] = distance(matrix, points.from, points.to, k);
    return;
  }
  const Matrix3 inverse = matrix.inverse();
  for (Eigen::Index k = 0; k < errors.size(); ++k)
    errors[k] = distance(matrix, points.from, points.to, k) + distance(inverse, points.to, points.from, k);
}

bool RansacEstimator::is_degenerate(const Eigen::Matrix2Xd& points, const std::vector<char>& used) const {
  if (type_ != TransformType::projective && type_ != TransformType::affine) return false;
  Vector2 sum = Vector2::Zero();
  int count = 0;
  for (Eigen::Index k = 0; k < points.cols(); ++k)
    if (used[static_cast<std::size_t>(k)] != 0) {
      sum += points.col(k);
      ++count;
    }
  const Vector2 center = sum / count;
  Eigen::Matrix2d spread = Eigen::Matrix2d::Zero();
  for (Eigen::Index k = 0; k < points.cols(); ++k)
    if (used[static_cast<std::size_t>(k)] != 0)
      spread += (points.col(k) - center) * (points.col(k) - center).transpose();
  const Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> solver{spread, Eigen::EigenvaluesOnly};
  return !(std::sqrt(std::max(solver.eigenvalues()[0], 0.0) / solver.eigenvalues()[1]) >= 1e-3);
}

Matrix3 RansacEstimator::fit_projective(const PointPairs& points, const std::vector<char>& used) {
  // Center 0 and mean distance 1 in both images
  const auto normalization = [&](const Eigen::Matrix2Xd& all) {
    Vector2 center = Vector2::Zero();
    double count = 0;
    for (Eigen::Index k = 0; k < all.cols(); ++k)
      if (used[static_cast<std::size_t>(k)] != 0) {
        center += all.col(k);
        ++count;
      }
    center /= count;
    double distance = 0;
    for (Eigen::Index k = 0; k < all.cols(); ++k)
      if (used[static_cast<std::size_t>(k)] != 0) distance += (all.col(k) - center).norm();
    const double scale = count / distance;
    Matrix3 matrix;
    matrix << scale, 0, -scale * center.x(), 0, scale, -scale * center.y(), 0, 0, 1;
    return matrix;
  };
  const Matrix3 from = normalization(points.from);
  const Matrix3 to = normalization(points.to);
  Eigen::Matrix<double, 9, 9> normal = Eigen::Matrix<double, 9, 9>::Zero();
  for (Eigen::Index k = 0; k < points.from.cols(); ++k) {
    if (used[static_cast<std::size_t>(k)] == 0) continue;
    const Vector3 a = from * points.from.col(k).homogeneous();
    const Vector3 b = to * points.to.col(k).homogeneous();
    Eigen::Matrix<double, 9, 1> row = Eigen::Matrix<double, 9, 1>::Zero();
    row.head<3>() = -a;
    row.tail<3>() = b.x() * a;
    normal.selfadjointView<Eigen::Lower>().rankUpdate(row);
    row.head<3>().setZero();
    row.segment<3>(3) = -a;
    row.tail<3>() = b.y() * a;
    normal.selfadjointView<Eigen::Lower>().rankUpdate(row);
  }
  if (!normal.allFinite()) return Matrix3::Constant(std::numeric_limits<double>::quiet_NaN());
  const Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 9, 9>> solver{normal};
  const Eigen::Matrix<double, 9, 1> h = solver.eigenvectors().col(0);
  Matrix3 matrix;
  matrix << h.head<3>().transpose(), h.segment<3>(3).transpose(), h.tail<3>().transpose();
  matrix = to.inverse() * matrix * from;
  return matrix / matrix(2, 2);
}

Matrix3 RansacEstimator::normalize(Eigen::Matrix2Xd& points) {
  const Vector2 center = points.rowwise().mean();
  points.colwise() -= center;
  const double scale = 1 / points.colwise().norm().mean();
  points *= scale;
  Matrix3 matrix;
  matrix << scale, 0, -scale * center.x(), 0, scale, -scale * center.y(), 0, 0, 1;
  return matrix;
}

Eigen::Matrix2d RansacEstimator::rotation(const Eigen::Matrix2Xd& from, const Eigen::Matrix2Xd& to) {
  const Eigen::Matrix2d product = to * from.transpose();
  const Eigen::JacobiSVD<Eigen::Matrix2d> svd{product, Eigen::ComputeFullU | Eigen::ComputeFullV};
  if (svd.singularValues()[0] < std::numeric_limits<double>::epsilon()) return Eigen::Matrix2d::Identity();
  const Eigen::Matrix2d v = svd.matrixV().transpose();
  const double sign = (svd.matrixU() * v).determinant();  // no reflection
  return svd.matrixU() * Eigen::Vector2d{1, sign}.asDiagonal() * v;
}

Matrix3 RansacEstimator::fit_affine(const PointPairs& points) {
  PointPairs unit = points;
  const Matrix3 from = normalize(unit.from);
  const Matrix3 to = normalize(unit.to);
  if (!from.allFinite() || !to.allFinite()) return Matrix3::Constant(std::numeric_limits<double>::quiet_NaN());
  const Eigen::MatrixXd system = unit.from.colwise().homogeneous().transpose();
  Eigen::JacobiSVD<Eigen::MatrixXd> svd{system, Eigen::ComputeThinU | Eigen::ComputeThinV};
  svd.setThreshold(1e-10);
  const Eigen::MatrixXd right = unit.to.transpose();
  const Eigen::MatrixXd rows = svd.solve(right);
  Matrix3 matrix = Matrix3::Identity();
  matrix.topRows<2>() = rows.transpose();
  matrix = to.inverse() * matrix * from;
  matrix.row(2) << 0, 0, 1;
  return matrix;
}

Matrix3 RansacEstimator::fit_similarity(const PointPairs& points) {
  PointPairs unit = points;
  const Matrix3 from = normalize(unit.from);
  const Matrix3 to = normalize(unit.to);
  if (!from.allFinite() || !to.allFinite()) return Matrix3::Constant(std::numeric_limits<double>::quiet_NaN());
  // Mean of two scales: the ratio of the spreads and the median ratio of the single points
  double scale = unit.to.norm() / unit.from.norm();
  std::vector<double> ratios;
  for (Eigen::Index k = 0; k < unit.from.cols(); ++k) {
    const double length = unit.from.col(k).norm();
    if (length > 1e-10) ratios.push_back(unit.to.col(k).norm() / length);
  }
  if (!ratios.empty()) scale = (scale + Statistics::median(std::move(ratios))) / 2;
  Matrix3 matrix = Matrix3::Identity();
  matrix.topLeftCorner<2, 2>() = scale * rotation(unit.from, unit.to);
  matrix = to.inverse() * matrix * from;
  matrix.row(2) << 0, 0, 1;
  return matrix;
}

Matrix3 RansacEstimator::fit_rigid(const PointPairs& points) {
  // No normalization: a separate one for each image would hide a change of scale
  const Vector2 center_from = points.from.rowwise().mean();
  const Vector2 center_to = points.to.rowwise().mean();
  const Eigen::Matrix2Xd from = points.from.colwise() - center_from;
  const Eigen::Matrix2Xd to = points.to.colwise() - center_to;
  // Coincident points do not define a rotation
  if (!((to * from.transpose()).norm() >= std::numeric_limits<double>::epsilon()))
    return Matrix3::Constant(std::numeric_limits<double>::quiet_NaN());
  const Eigen::Matrix2d turn = rotation(from, to);
  Matrix3 matrix = Matrix3::Identity();
  matrix.topLeftCorner<2, 2>() = turn;
  matrix.topRightCorner<2, 1>() = center_to - turn * center_from;
  return matrix;
}

Matrix3 RansacEstimator::fit_translation(const PointPairs& points) {
  Matrix3 matrix = Matrix3::Identity();
  for (Eigen::Index axis = 0; axis < 2; ++axis) {
    const Eigen::VectorXd shifts = points.to.row(axis) - points.from.row(axis);
    matrix(axis, 2) = Statistics::median({shifts.begin(), shifts.end()});
  }
  return matrix;
}

Matrix3 RansacEstimator::fit_all(const PointPairs& points) const {
  switch (type_) {
    case TransformType::affine:
      return fit_affine(points);
    case TransformType::similarity:
      return fit_similarity(points);
    case TransformType::rigid:
      return fit_rigid(points);
    default:
      return fit_translation(points);
  }
}

Matrix3 RansacEstimator::fit_sample(const PointPairs& points, std::span<const int> sample) const {
  if (type_ == TransformType::projective) return through_four(points, sample.data());
  const auto count = static_cast<Eigen::Index>(sample.size());
  PointPairs chosen{Eigen::Matrix2Xd(2, count), Eigen::Matrix2Xd(2, count)};
  for (Eigen::Index k = 0; k < count; ++k) {
    chosen.from.col(k) = points.from.col(sample[static_cast<std::size_t>(k)]);
    chosen.to.col(k) = points.to.col(sample[static_cast<std::size_t>(k)]);
  }
  return fit_all(chosen);
}

Matrix3 RansacEstimator::fit(const PointPairs& points, const std::vector<char>& used) const {
  if (type_ == TransformType::projective) return fit_projective(points, used);
  const auto count = static_cast<Eigen::Index>(std::ranges::count(used, 1));
  PointPairs chosen{Eigen::Matrix2Xd(2, count), Eigen::Matrix2Xd(2, count)};
  Eigen::Index next = 0;
  for (std::size_t k = 0; k < used.size(); ++k) {
    if (used[k] == 0) continue;
    chosen.from.col(next) = points.from.col(static_cast<Eigen::Index>(k));
    chosen.to.col(next++) = points.to.col(static_cast<Eigen::Index>(k));
  }
  return fit_all(chosen);
}

std::optional<Homography> RansacEstimator::estimate(const PointPairs& points, RandomStream& random) const {
  const int count = static_cast<int>(points.from.cols());
  const int smallest = sample_size();
  if (count < smallest) return std::nullopt;
  const double limit = max_distance_ * max_distance_;
  int max_trials = max_trials_;
  const int max_skipped = 10 * max_trials;
  int skipped = 0;
  double best_error = std::numeric_limits<double>::infinity();
  Homography best;
  best.is_inlier.assign(static_cast<std::size_t>(count), 0);
  std::vector<char> current(best.is_inlier.size());
  Eigen::ArrayXd errors(count);

  // Marks the inliers and returns their number
  const auto judge = [&](const Matrix3& matrix) {
    squared_errors(matrix, points, errors);
    return static_cast<int>((errors < limit).count());
  };
  const auto mark = [&] {
    for (std::size_t k = 0; k < current.size(); ++k) current[k] = errors[static_cast<Eigen::Index>(k)] < limit ? 1 : 0;
  };

  for (int trial = 0; trial < max_trials && skipped < max_skipped;) {
    std::array<int, 4> numbers{};
    const std::span<int> sample{numbers.data(), static_cast<std::size_t>(smallest)};
    random.sample(count, sample);
    const Matrix3 matrix = fit_sample(points, sample);
    if (!is_valid(matrix)) {
      ++skipped;
      continue;
    }
    ++trial;
    const int inliers = judge(matrix);
    if (inliers < std::max(smallest, best.inliers)) continue;
    const double error = (errors < limit).select(errors.sqrt(), 0.0).sum() / inliers;
    if (inliers == best.inliers && error >= best_error) continue;
    mark();
    if (is_degenerate(points.from, current)) continue;
    best.matrix = matrix;
    best.inliers = inliers;
    best.is_inlier = current;
    best_error = error;
    max_trials = trials_needed(inliers, count, max_trials);
  }
  if (best.inliers < smallest) return std::nullopt;

  // Fit to all inliers, and keep the result if it is valid
  const Matrix3 refined = fit(points, best.is_inlier);
  if (is_valid(refined)) {
    const int inliers = judge(refined);
    mark();
    if (inliers >= smallest && !is_degenerate(points.from, current)) {
      best.matrix = refined;
      best.inliers = inliers;
      best.is_inlier = current;
    }
  }
  return best;
}

}  // namespace autopanostitch
