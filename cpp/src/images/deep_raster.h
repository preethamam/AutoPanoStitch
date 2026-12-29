#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace autopanostitch {

/// RGB image with 16 bits per channel, as scientific cameras save it. Only a step between a file and a Raster.
struct DeepRaster {
  int height = 0;
  int width = 0;
  /// Rows from top to bottom, the three channels of a pixel next to each other; empty: no image.
  std::vector<std::uint16_t> values;
};

}  // namespace autopanostitch
