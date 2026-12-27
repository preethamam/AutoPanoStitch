#pragma once

#include <optional>
#include <span>
#include <vector>

#include "autopanostitch/homography_estimator.h"

namespace autopanostitch {

/// RANSAC: the transform with the most inliers wins. The error of a homography is measured in both
/// images, that of the simpler transforms in the second one.
class RansacEstimator final : public HomographyEstimator {
 public:
  explicit RansacEstimator(const VerificationSettings& settings, TransformType type = TransformType::projective)
      : HomographyEstimator{settings, type} {}

  [[nodiscard]] std::optional<Homography> estimate(const PointPairs& points, RandomStream& random) const override;

 private:
  /// Transform through a sample.
  [[nodiscard]] Matrix3 fit_sample(const PointPairs& points, std::span<const int> sample) const;
  /// Least-squares fit to the marked pairs.
  [[nodiscard]] Matrix3 fit(const PointPairs& points, const std::vector<char>& used) const;
  /// Fit to all pairs, for the types without perspective.
  [[nodiscard]] Matrix3 fit_all(const PointPairs& points) const;

  /// Exact homography of four pairs; not valid if three points are on a line.
  [[nodiscard]] static Matrix3 through_four(const PointPairs& points, const int* sample);
  /// Maps the corners (1,0,0), (0,1,0), (0,0,1), (1,1,1) to four points.
  [[nodiscard]] static Matrix3 from_basis(const Eigen::Matrix2Xd& points, const int* sample);
  /// Direct linear transform with normalized points.
  [[nodiscard]] static Matrix3 fit_projective(const PointPairs& points, const std::vector<char>& used);
  /// Least squares; the solution of smallest length if the points are on a line.
  [[nodiscard]] static Matrix3 fit_affine(const PointPairs& points);
  /// Rotation by singular value decomposition, scale from the spread of the points.
  [[nodiscard]] static Matrix3 fit_similarity(const PointPairs& points);
  /// Rotation and shift of the points, without a scale.
  [[nodiscard]] static Matrix3 fit_rigid(const PointPairs& points);
  /// Median shift.
  [[nodiscard]] static Matrix3 fit_translation(const PointPairs& points);
  /// Rotation that turns the centered points `from` to `to`.
  [[nodiscard]] static Eigen::Matrix2d rotation(const Eigen::Matrix2Xd& from, const Eigen::Matrix2Xd& to);
  /// Moves the points to center 0 and mean distance 1, and returns the matrix that does it.
  static Matrix3 normalize(Eigen::Matrix2Xd& points);

  [[nodiscard]] static bool is_valid(const Matrix3& matrix);
  void squared_errors(const Matrix3& matrix, const PointPairs& points, Eigen::ArrayXd& errors) const;
  /// Points on a line do not define a homography or an affine transform.
  [[nodiscard]] bool is_degenerate(const Eigen::Matrix2Xd& points, const std::vector<char>& used) const;
};

}  // namespace autopanostitch
