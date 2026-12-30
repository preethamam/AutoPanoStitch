#pragma once

#include <vector>

#include "adjustment/flat_adjuster.h"
#include "adjustment/normal_equations.h"
#include "autopanostitch/bundle_adjuster.h"

namespace autopanostitch {

/// Rotating camera: adds the images one at a time and adjusts all cameras after each one, as
/// in the paper. It can detect flat scenes and then uses a FlatAdjuster.
class RotatingAdjuster final : public BundleAdjuster {
 public:
  /// With `detect_flat` flat scenes are recognized; otherwise the camera always rotates.
  /// @param settings Settings of the user; the needed values are copied.
  /// @param detect_flat Whether flat scenes are looked for.
  /// @param sparse_from Number of images from which on the normal equations are sparse.
  RotatingAdjuster(const AdjustmentSettings& settings, bool detect_flat,
                   int sparse_from = NormalEquations::sparse_from);

  [[nodiscard]] Result adjust(const std::vector<LinkedPoints>& links, const std::vector<ImageSize>& sizes,
                              MessageLog& log) const override;

 private:
  /// Start value for image `added`: the rotation that fits all its matches with the images
  /// that already have a camera, and the focal length of the best match.
  /// @param cameras Cameras of all images; only those with a flag count.
  /// @param added Image that gets a camera.
  /// @param best_match Image with a camera that has the most matches with it.
  /// @param is_added One flag per image.
  /// @param links Matched points of all linked pairs.
  /// @return The camera of the new image.
  [[nodiscard]] Camera place(const std::vector<Camera>& cameras, int added, int best_match,
                             const std::vector<char>& is_added, const std::vector<LinkedPoints>& links) const;

  /// A flat scene looks like a very long focal length and nearly parallel views.
  struct FlatCheck {
    double focal_ratio = 0;  // focal length / image size
    double span = 0;         // largest angle between two views in degrees
    /// Whether both values are in the range of flat scenes.
    /// @return true: the cameras look like those of a flat scene.
    [[nodiscard]] bool is_flat() const noexcept { return focal_ratio > 4 && span < 60; }
  };
  /// Values of the cameras that were added so far.
  /// @param cameras Cameras of all images; only those with a flag count.
  /// @param is_added One flag per image.
  /// @param sizes Size of each image.
  /// @return Focal length relative to the image size, and the span.
  [[nodiscard]] static FlatCheck check_flat(const std::vector<Camera>& cameras, const std::vector<char>& is_added,
                                            const std::vector<ImageSize>& sizes);
  /// Focal lengths of the cameras that were added so far.
  /// @param cameras Cameras of all images; only those with a flag count.
  /// @param is_added One flag per image.
  /// @return Focal lengths in pixels.
  [[nodiscard]] static std::vector<double> focal_lengths(const std::vector<Camera>& cameras,
                                                         const std::vector<char>& is_added);

  AdjustmentSettings settings_;
  bool detect_flat_;
  FlatAdjuster flat_;
  int sparse_from_;
};

}  // namespace autopanostitch
