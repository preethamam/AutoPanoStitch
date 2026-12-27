#pragma once

#include <vector>

#include "autopanostitch/raster.h"

namespace autopanostitch {

/// Resizing with antialiasing, as MATLAB's imresize does it.
class ImageResizer {
 public:
  /// Reduce an image that is larger than the limits, with one factor for both sides.
  /// Other images are returned unchanged.
  [[nodiscard]] static Raster reduce_to_limits(Raster image, double max_height, double max_width);

  /// Bicubic resizing of both sides by the same factor.
  [[nodiscard]] static Raster resize(const Raster& image, double scale);
  /// Bicubic resizing to a size, each side by its own factor: the borders stay the borders.
  [[nodiscard]] static Raster resize_to(const Raster& image, int height, int width);

  /// Bilinear reduction with antialiasing; the values are 0 ... 1.
  [[nodiscard]] static std::vector<float> reduce_smoothly(const Raster& image, int height, int width);

 private:
  enum class Kernel { linear, cubic };

  /// Weighted sum of input positions for every output position.
  struct Weights {
    int taps = 0;
    std::vector<int> index;     // taps per output position
    std::vector<float> weight;  // taps per output position
  };

  [[nodiscard]] static Weights weights(Kernel kernel, int input, int output, double scale);
  [[nodiscard]] static Raster resize(const Raster& image, const Weights& vertical, const Weights& horizontal);
};

}  // namespace autopanostitch
