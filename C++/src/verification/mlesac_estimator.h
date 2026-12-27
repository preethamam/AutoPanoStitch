#pragma once

#include "autopanostitch/homography_estimator.h"

namespace autopanostitch {

/// MLESAC with the error in one image: the transform with the smallest sum of errors wins,
/// where an outlier counts as much as the largest allowed error.
class MlesacEstimator final : public HomographyEstimator {
 public:
  explicit MlesacEstimator(const VerificationSettings& settings, TransformType type = TransformType::projective)
      : HomographyEstimator{settings, type} {}

  [[nodiscard]] std::optional<Homography> estimate(const PointPairs& points, RandomStream& random) const override;

 private:
  /// Least-squares fit to the listed pairs.
  [[nodiscard]] Matrix3 fit(const PointPairs& points, const std::vector<int>& used) const;
  /// Projective, affine and similarity: normalized points and singular value decomposition.
  [[nodiscard]] static Matrix3 fit_linear(const PointPairs& points, const std::vector<int>& used, TransformType type);
  /// Rotation and shift without scale.
  [[nodiscard]] static Matrix3 fit_rigid(const PointPairs& points, const std::vector<int>& used);
  /// Mean shift.
  [[nodiscard]] static Matrix3 fit_translation(const PointPairs& points, const std::vector<int>& used);
  /// Center 0 and mean distance sqrt(2).
  [[nodiscard]] static Matrix3 normalization(const Eigen::Matrix2Xd& points, const std::vector<int>& used);
  /// Distances between the mapped and the matched points.
  [[nodiscard]] static Eigen::ArrayXd distances(const Matrix3& matrix, const PointPairs& points);
};

}  // namespace autopanostitch
