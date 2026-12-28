#pragma once

#include "autopanostitch/homography_estimator.h"

namespace autopanostitch {

/// MLESAC with the error in one image: the transform with the smallest sum of errors wins,
/// where an outlier counts as much as the largest allowed error.
class MlesacEstimator final : public HomographyEstimator {
 public:
  /// Takes the limits from the settings.
  /// @param settings Settings of the user; the needed values are copied.
  /// @param type Transform to fit.
  explicit MlesacEstimator(const VerificationSettings& settings, TransformType type = TransformType::projective)
      : HomographyEstimator{settings, type} {}

  [[nodiscard]] std::optional<Homography> estimate(const PointPairs& points, RandomStream& random) const override;

 private:
  /// Least-squares fit to the listed pairs.
  /// @param points Matched points of the two images.
  /// @param used Positions of the pairs to use.
  /// @return The transform; it can contain values that are not finite.
  [[nodiscard]] Matrix3 fit(const PointPairs& points, const std::vector<int>& used) const;
  /// Projective, affine and similarity: normalized points and singular value decomposition.
  /// @param points Matched points of the two images.
  /// @param used Positions of the pairs to use.
  /// @param type Transform to fit.
  /// @return The transform.
  [[nodiscard]] static Matrix3 fit_linear(const PointPairs& points, const std::vector<int>& used, TransformType type);
  /// Rotation and shift without scale.
  /// @param points Matched points of the two images.
  /// @param used Positions of the pairs to use.
  /// @return The transform.
  [[nodiscard]] static Matrix3 fit_rigid(const PointPairs& points, const std::vector<int>& used);
  /// Mean shift.
  /// @param points Matched points of the two images.
  /// @param used Positions of the pairs to use.
  /// @return The transform.
  [[nodiscard]] static Matrix3 fit_translation(const PointPairs& points, const std::vector<int>& used);
  /// Transform that moves the points to center 0 and mean distance sqrt(2).
  /// @param points Points of one image.
  /// @param used Positions of the pairs to use.
  /// @return The matrix.
  [[nodiscard]] static Matrix3 normalization(const Eigen::Matrix2Xd& points, const std::vector<int>& used);
  /// Distances between the mapped and the matched points.
  /// @param matrix Transform from the first points to the second ones.
  /// @param points Matched points of the two images.
  /// @return Distance of each pair in pixels.
  [[nodiscard]] static Eigen::ArrayXd distances(const Matrix3& matrix, const PointPairs& points);
};

}  // namespace autopanostitch
