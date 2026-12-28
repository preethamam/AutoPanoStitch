#include "adjustment/focal_estimator.h"

#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <limits>

#include "utils/statistics.h"

namespace autopanostitch {

std::unique_ptr<FocalEstimator> FocalEstimator::create(const std::string& name) {
  if (name == "wConstraint") return std::make_unique<ConstraintFocal>();
  return std::make_unique<ShumSzeliskiFocal>();
}

Matrix3 FocalEstimator::centered(const Matrix3& homography, ImageSize to, ImageSize from) {
  const auto shift = [](ImageSize size, double sign) {
    Matrix3 matrix = Matrix3::Identity();
    matrix.topRightCorner<2, 1>() = sign * Camera::principal_point(size);
    return matrix;
  };
  return shift(to, -1) * homography * shift(from, 1);
}

Matrix3 FocalEstimator::normalized(const LinkedPoints& link, const std::vector<ImageSize>& sizes) {
  const Matrix3 h =
      centered(link.homography, sizes[static_cast<std::size_t>(link.i)], sizes[static_cast<std::size_t>(link.j)]);
  return h / std::cbrt(h.determinant());
}

double ShumSzeliskiFocal::combine(double value1, double weight1, double value2, double weight2) {
  if (value1 < value2) std::swap(value1, value2);  // the weights stay, as in the reference
  if (value1 > 0 && value2 > 0) return std::sqrt(std::abs(weight1) > std::abs(weight2) ? value1 : value2);
  return value1 > 0 ? std::sqrt(value1) : std::numeric_limits<double>::quiet_NaN();
}

double ShumSzeliskiFocal::from_homography(const Matrix3& h) {
  double d1 = h(2, 0) * h(2, 1);
  double d2 = (h(2, 1) - h(2, 0)) * (h(2, 1) + h(2, 0));
  const double f1 = combine(-(h(0, 0) * h(0, 1) + h(1, 0) * h(1, 1)) / d1, d1,
                            (h(0, 0) * h(0, 0) + h(1, 0) * h(1, 0) - h(0, 1) * h(0, 1) - h(1, 1) * h(1, 1)) / d2, d2);
  d1 = h(0, 0) * h(1, 0) + h(0, 1) * h(1, 1);
  d2 = h(0, 0) * h(0, 0) + h(0, 1) * h(0, 1) - h(1, 0) * h(1, 0) - h(1, 1) * h(1, 1);
  const double f0 = combine(-h(0, 2) * h(1, 2) / d1, d1, (h(1, 2) * h(1, 2) - h(0, 2) * h(0, 2)) / d2, d2);
  return std::sqrt(f1 * f0);
}

std::optional<double> ShumSzeliskiFocal::estimate(const std::vector<LinkedPoints>& links,
                                                  const std::vector<ImageSize>& sizes) const {
  constexpr double largest = 5e4;
  std::vector<double> found;
  for (const LinkedPoints& link : links) {
    const Matrix3 h = normalized(link, sizes);
    if (!h.allFinite()) continue;
    for (const double f : {from_homography(h), from_homography(h.inverse())})
      if (f > 0 && f < largest) found.push_back(f);
  }
  return found.empty() ? std::nullopt : std::optional{Statistics::median(found)};
}

std::optional<double> ConstraintFocal::estimate(const std::vector<LinkedPoints>& links,
                                                const std::vector<ImageSize>& sizes) const {
  // Both constraints are linear in w = 1 / f^2
  std::vector<double> found;
  for (const LinkedPoints& link : links) {
    const Matrix3 h = normalized(link, sizes);
    if (!h.allFinite()) continue;
    const Vector3 a = h.col(0);
    const Vector3 b = h.col(1);
    const double d1 = a.x() * b.x() + a.y() * b.y();
    const double d2 = a.x() * a.x() + a.y() * a.y() - (b.x() * b.x() + b.y() * b.y());
    for (const auto& [top, bottom] : {std::pair{-a.z() * b.z(), d1}, std::pair{b.z() * b.z() - a.z() * a.z(), d2}}) {
      const double w = top / bottom;
      if (std::abs(bottom) > std::numeric_limits<double>::epsilon() && std::isfinite(w) && w > 0) found.push_back(w);
    }
  }
  if (found.empty()) return std::nullopt;
  // Remove outliers (median absolute deviation) and implausible values
  const double middle = Statistics::median(found);
  std::vector<double> deviation;
  for (const double w : found) deviation.push_back(std::abs(w - middle));
  double tolerance = 3 * Statistics::median(deviation);
  if (tolerance == 0) tolerance = 1e-6 * std::max(1.0, middle);
  std::vector<double> sides;
  for (const ImageSize& size : sizes) sides.push_back(std::max(size.height, size.width));
  const double side = Statistics::median(sides);
  std::vector<double> focal;
  for (const double w : found) {
    const double f = 1 / std::sqrt(w);
    if (std::abs(w - middle) <= tolerance && f >= 0.3 * side && f <= 6 * side) focal.push_back(f);
  }
  return focal.empty() ? std::nullopt : std::optional{Statistics::median(focal)};
}

}  // namespace autopanostitch
