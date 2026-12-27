#pragma once

#include <string>
#include <vector>

#include "autopanostitch/bundle_adjuster.h"

namespace autopanostitch {

/// Images of a flat scene: one homography per image instead of a rotating camera.
class FlatAdjuster final : public BundleAdjuster {
 public:
  /// `motion` is a flat motion, or "auto" to choose the simplest one that explains the matches.
  FlatAdjuster(const AdjustmentSettings& settings, std::string motion);

  [[nodiscard]] Result adjust(const std::vector<LinkedPoints>& links, const std::vector<ImageSize>& sizes,
                              MessageLog& log) const override;

  struct Fit {
    std::vector<Camera> cameras;
    /// false: some images are strongly distorted.
    bool is_sane = false;
  };
  /// The same with a given reference image.
  [[nodiscard]] Fit adjust_from(const std::vector<LinkedPoints>& links, const std::vector<ImageSize>& sizes, int seed,
                                MessageLog& log) const;

 private:
  /// Whether all images keep their orientation and roughly their size.
  [[nodiscard]] static bool is_sane(const std::vector<Camera>& cameras, const std::vector<ImageSize>& sizes,
                                    MessageLog& log);

  AdjustmentSettings settings_;
  std::string motion_;
};

}  // namespace autopanostitch
