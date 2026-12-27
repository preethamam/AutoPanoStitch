#pragma once

#include <vector>

#include "adjustment/flat_adjuster.h"
#include "autopanostitch/bundle_adjuster.h"

namespace autopanostitch {

/// Rotating camera: adds the images one at a time and adjusts all cameras after each one, as
/// in the paper. It can detect flat scenes and then uses a FlatAdjuster.
class RotatingAdjuster final : public BundleAdjuster {
 public:
  RotatingAdjuster(const AdjustmentSettings& settings, bool detect_flat);

  [[nodiscard]] Result adjust(const std::vector<LinkedPoints>& links, const std::vector<ImageSize>& sizes,
                              MessageLog& log) const override;

 private:
  /// Start value for image `added`: the rotation that fits all its matches with the images
  /// that already have a camera, and the focal length of the best match.
  [[nodiscard]] Camera place(const std::vector<Camera>& cameras, int added, int best_match,
                             const std::vector<char>& is_added, const std::vector<LinkedPoints>& links) const;

  /// A flat scene looks like a very long focal length and nearly parallel views.
  struct FlatCheck {
    double focal_ratio = 0;  // focal length / image size
    double span = 0;         // largest angle between two views in degrees
    [[nodiscard]] bool is_flat() const noexcept { return focal_ratio > 4 && span < 60; }
  };
  [[nodiscard]] static FlatCheck check_flat(const std::vector<Camera>& cameras, const std::vector<char>& is_added,
                                            const std::vector<ImageSize>& sizes);
  [[nodiscard]] static std::vector<double> focal_lengths(const std::vector<Camera>& cameras,
                                                         const std::vector<char>& is_added);

  AdjustmentSettings settings_;
  bool detect_flat_;
  FlatAdjuster flat_;
};

}  // namespace autopanostitch
