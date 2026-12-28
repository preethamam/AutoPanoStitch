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
  /// Takes the limits from the settings.
  /// @param settings Settings of the user; the needed values are copied.
  /// @param type Transform to fit.
  explicit RansacEstimator(const VerificationSettings& settings, TransformType type = TransformType::projective)
      : HomographyEstimator{settings, type} {}

  [[nodiscard]] std::optional<Homography> estimate(const PointPairs& points, RandomStream& random) const override;

 private:
  /// Transform through a sample.
  /// @param points Matched points of the two images.
  /// @param sample Positions of the pairs to use.
  /// @return The transform; check it with is_valid().
  [[nodiscard]] Matrix3 fit_sample(const PointPairs& points, std::span<const int> sample) const;
  /// Least-squares fit to the marked pairs.
  /// @param points Matched points of the two images.
  /// @param used One flag per pair.
  /// @return The transform; check it with is_valid().
  [[nodiscard]] Matrix3 fit(const PointPairs& points, const std::vector<char>& used) const;
  /// Fit to all pairs, for the types without perspective.
  /// @param points Matched points of the two images.
  /// @return The transform.
  [[nodiscard]] Matrix3 fit_all(const PointPairs& points) const;

  /// Exact homography of four pairs; not valid if three points are on a line.
  /// @param points Matched points of the two images.
  /// @param sample Positions of the pairs to use.
  /// @return The homography.
  [[nodiscard]] static Matrix3 through_four(const PointPairs& points, const int* sample);
  /// Maps the corners (1,0,0), (0,1,0), (0,0,1), (1,1,1) to four points.
  /// @param points Points of one image.
  /// @param sample Positions of the four points.
  /// @return The matrix.
  [[nodiscard]] static Matrix3 from_basis(const Eigen::Matrix2Xd& points, const int* sample);
  /// Direct linear transform with normalized points.
  /// @param points Matched points of the two images.
  /// @param used One flag per pair.
  /// @return The homography.
  [[nodiscard]] static Matrix3 fit_projective(const PointPairs& points, const std::vector<char>& used);
  /// Least squares; the solution of smallest length if the points are on a line.
  /// @param points Matched points of the two images.
  /// @return The transform.
  [[nodiscard]] static Matrix3 fit_affine(const PointPairs& points);
  /// Rotation by singular value decomposition, scale from the spread of the points.
  /// @param points Matched points of the two images.
  /// @return The transform.
  [[nodiscard]] static Matrix3 fit_similarity(const PointPairs& points);
  /// Rotation and shift of the points, without a scale.
  /// @param points Matched points of the two images.
  /// @return The transform.
  [[nodiscard]] static Matrix3 fit_rigid(const PointPairs& points);
  /// Median shift.
  /// @param points Matched points of the two images.
  /// @return The transform.
  [[nodiscard]] static Matrix3 fit_translation(const PointPairs& points);
  /// Rotation that turns the centered points `from` to `to`.
  /// @param from Centered points of the first image.
  /// @param to Centered points of the second image.
  /// @return 2-by-2 rotation.
  [[nodiscard]] static Eigen::Matrix2d rotation(const Eigen::Matrix2Xd& from, const Eigen::Matrix2Xd& to);
  /// Moves the points to center 0 and mean distance 1, and returns the matrix that does it.
  /// @param points Points of one image; changed.
  /// @return The matrix from the old to the new points.
  static Matrix3 normalize(Eigen::Matrix2Xd& points);

  /// Whether a matrix can be used as a transform.
  /// @param matrix Transform from the first points to the second ones.
  /// @return false: not finite or nearly singular.
  [[nodiscard]] static bool is_valid(const Matrix3& matrix);
  /// Squared error of each match in pixels.
  /// @param matrix Transform from the first points to the second ones.
  /// @param points Matched points of the two images.
  /// @param errors Gets one value per pair.
  void squared_errors(const Matrix3& matrix, const PointPairs& points, Eigen::ArrayXd& errors) const;
  /// Points on a line do not define a homography or an affine transform.
  /// @param points Points of one image.
  /// @param used One flag per pair.
  /// @return true: the marked points are not enough.
  [[nodiscard]] bool is_degenerate(const Eigen::Matrix2Xd& points, const std::vector<char>& used) const;
};

}  // namespace autopanostitch
