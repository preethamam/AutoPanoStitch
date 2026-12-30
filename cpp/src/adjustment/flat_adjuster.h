#pragma once

#include <string>
#include <vector>

#include "adjustment/normal_equations.h"
#include "autopanostitch/bundle_adjuster.h"

namespace autopanostitch {

/// Images of a flat scene: one homography per image instead of a rotating camera.
class FlatAdjuster final : public BundleAdjuster {
 public:
  /// `motion` is a flat motion, or "auto" to choose the simplest one that explains the matches.
  /// @param settings Settings of the user; the needed values are copied.
  /// @param motion Value of the setting panorama.cameraMotion.
  /// @param sparse_from Number of images from which on the normal equations are sparse.
  FlatAdjuster(const AdjustmentSettings& settings, std::string motion, int sparse_from = NormalEquations::sparse_from);

  [[nodiscard]] Result adjust(const std::vector<LinkedPoints>& links, const std::vector<ImageSize>& sizes,
                              MessageLog& log) const override;

  /// Cameras of a flat scene and whether they make sense.
  struct Fit {
    std::vector<Camera> cameras;
    /// false: some images are strongly distorted.
    bool is_sane = false;
  };
  /// The same with a given reference image.
  /// @param links Matched points of all linked pairs.
  /// @param sizes Size of each image.
  /// @param seed The reference image.
  /// @param log Gets the messages.
  /// @return The cameras and whether they make sense.
  [[nodiscard]] Fit adjust_from(const std::vector<LinkedPoints>& links, const std::vector<ImageSize>& sizes, int seed,
                                MessageLog& log) const;

 private:
  /// Whether all images keep their orientation and roughly their size.
  /// @param cameras Cameras with their plane homographies.
  /// @param sizes Size of each image.
  /// @param log Gets the reason if it is not so.
  /// @return false: some images are mirrored or strongly distorted.
  [[nodiscard]] static bool is_sane(const std::vector<Camera>& cameras, const std::vector<ImageSize>& sizes,
                                    MessageLog& log);

  AdjustmentSettings settings_;
  std::string motion_;
  int sparse_from_;
};

}  // namespace autopanostitch
