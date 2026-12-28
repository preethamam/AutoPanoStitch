#pragma once

#include <array>
#include <vector>

#include "autopanostitch/canvas.h"
#include "autopanostitch/raster.h"
#include "autopanostitch/settings.h"

namespace autopanostitch {

class Coverage;

/// Finds one factor per image and color channel that makes overlapping images equally bright.
class GainCompensator {
 public:
  /// Factors for red, green and blue of each image.
  using Gains = std::vector<std::array<float, 3>>;

  /// @param settings Standard deviations of the intensity error and of the gains.
  explicit GainCompensator(const GainsSettings& settings);

  /// Images without an overlap keep the gain 1.
  /// Solve the linear system of the paper for each color channel.
  /// @param images RGB images in the order of the cameras of the canvas.
  /// @param canvas Mapping between the panorama and the images.
  /// @param coverage Part of the canvas that each image covers.
  /// @return One entry per image.
  [[nodiscard]] Gains compute(const std::vector<const Raster*>& images, const Canvas& canvas,
                              const Coverage& coverage) const;

 private:
  double sigma_n_;
  double sigma_g_;
};

}  // namespace autopanostitch
