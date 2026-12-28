#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "autopanostitch/raster.h"
#include "autopanostitch/settings.h"
#include "rendering/coverage.h"

namespace autopanostitch {

/// Finds the largest rectangle of a panorama without background.
class PanoramaCropper {
 public:
  /// `is_white` tells the color of the empty canvas.
  /// @param output Limits for the brightness of the background.
  /// @param is_white Whether the empty canvas is white.
  PanoramaCropper(const OutputSettings& output, bool is_white)
      : limit_{is_white ? output.white_range : output.black_range}, is_white_{is_white} {}

  /// Nothing if the picture has only background.
  /// @param picture RGB image.
  /// @return The rectangle.
  [[nodiscard]] std::optional<Box> find(const Raster& picture) const;
  /// Copy of a part of the picture.
  /// @param picture RGB image.
  /// @param box Part to keep.
  /// @return The smaller image.
  [[nodiscard]] static Raster cut(const Raster& picture, const Box& box);

 private:
  using Mask = std::vector<std::uint8_t>;

  /// 1 for the background that is connected with the border: dark or bright spots inside of
  /// the images are not background.
  /// @param gray Brightness of the picture.
  /// @return The mask, row by row.
  [[nodiscard]] Mask background(const Raster& gray) const;
  /// Largest rectangle without a background pixel.
  /// @param background Result of background().
  /// @param height Number of rows.
  /// @param width Number of columns.
  /// @return The rectangle; nothing if every pixel is background.
  [[nodiscard]] static std::optional<Box> largest_rectangle(const Mask& background, int height, int width);

  double limit_;
  bool is_white_;
};

}  // namespace autopanostitch
