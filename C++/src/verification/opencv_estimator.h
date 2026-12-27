#pragma once

#include <optional>
#include <vector>

#include "autopanostitch/homography_estimator.h"

namespace autopanostitch {

/// Robust fit with the functions of OpenCV, set up like estgeotform2d of MATLAB.
class OpenCvEstimator final : public HomographyEstimator {
 public:
  explicit OpenCvEstimator(const VerificationSettings& settings, TransformType type = TransformType::projective)
      : HomographyEstimator{settings, type} {}

  [[nodiscard]] std::optional<Homography> estimate(const PointPairs& points, RandomStream& random) const override;

 private:
  /// OpenCV has no robust fit without scale: rotation and shift of the inliers of a similarity.
  void make_rigid(const PointPairs& points, Homography& result) const;
};

}  // namespace autopanostitch
