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
  using Gains = std::vector<std::array<float, 3>>;

  explicit GainCompensator(const GainsSettings& settings);

  /// Images without an overlap keep the gain 1.
  [[nodiscard]] Gains compute(const std::vector<const Raster*>& images, const Canvas& canvas,
                              const Coverage& coverage) const;

 private:
  double sigma_n_;
  double sigma_g_;
};

}  // namespace autopanostitch
