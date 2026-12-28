#pragma once

#include <vector>

#include "autopanostitch/raster.h"

namespace autopanostitch {

/// Resizing with antialiasing, as MATLAB's imresize does it.
class ImageResizer {
 public:
  /// Reduce an image that is larger than the limits, with one factor for both sides.
  /// Other images are returned unchanged.
  /// @param image Image with any number of channels.
  /// @param max_height Largest height in pixels.
  /// @param max_width Largest width in pixels.
  /// @return The reduced image.
  [[nodiscard]] static Raster reduce_to_limits(Raster image, double max_height, double max_width);

  /// Bicubic resizing of both sides by the same factor.
  /// @param image Image with any number of channels.
  /// @param scale Factor for both sides.
  /// @return The resized image.
  [[nodiscard]] static Raster resize(const Raster& image, double scale);
  /// Bicubic resizing to a size, each side by its own factor: the borders stay the borders.
  /// @param image Image with any number of channels.
  /// @param height Rows of the result.
  /// @param width Columns of the result.
  /// @return The resized image.
  [[nodiscard]] static Raster resize_to(const Raster& image, int height, int width);

  /// Bilinear reduction with antialiasing; the values are 0 ... 1.
  /// @param image Image with any number of channels.
  /// @param height Rows of the result.
  /// @param width Columns of the result.
  /// @return Values row by row, the channels next to each other.
  [[nodiscard]] static std::vector<float> reduce_smoothly(const Raster& image, int height, int width);

 private:
  /// Interpolation between the pixels.
  enum class Kernel { linear, cubic };

  /// Weighted sum of input positions for every output position.
  struct Weights {
    int taps = 0;
    std::vector<int> index;     // taps per output position
    std::vector<float> weight;  // taps per output position
  };

  /// Weights for one direction, from `input` to `output` positions.
  /// @param kernel Interpolation.
  /// @param input Number of input positions.
  /// @param output Number of output positions.
  /// @param scale Factor between them.
  /// @return Positions and weights for every output position.
  [[nodiscard]] static Weights weights(Kernel kernel, int input, int output, double scale);
  /// Apply the weights of both directions.
  /// @param image Image with any number of channels.
  /// @param vertical Weights for the rows.
  /// @param horizontal Weights for the columns.
  /// @return The resized image.
  [[nodiscard]] static Raster resize(const Raster& image, const Weights& vertical, const Weights& horizontal);
};

}  // namespace autopanostitch
