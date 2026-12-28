#pragma once

#include <vector>

#include "autopanostitch/homography_estimator.h"

namespace autopanostitch {

/// Finds wrong matches that a homography bent itself to fit: they are far away from the
/// similarity (shift, rotation and scale) that fits most of the matches.
class OutlierFilter {
 public:
  /// One flag per match; `long_side` is the larger side of the images in pixels.
  /// @param points Inliers of a homography.
  /// @param long_side Unit for the distance limit.
  /// @return 1 for the matches to remove.
  [[nodiscard]] static std::vector<char> find_extreme(const PointPairs& points, int long_side);
};

}  // namespace autopanostitch
