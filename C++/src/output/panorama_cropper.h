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
  PanoramaCropper(const OutputSettings& output, bool is_white)
      : limit_{is_white ? output.white_range : output.black_range}, is_white_{is_white} {}

  /// Nothing if the picture has only background.
  [[nodiscard]] std::optional<Box> find(const Raster& picture) const;
  [[nodiscard]] static Raster cut(const Raster& picture, const Box& box);

 private:
  using Mask = std::vector<std::uint8_t>;

  /// 1 for the background that is connected with the border: dark or bright spots inside of
  /// the images are not background.
  [[nodiscard]] Mask background(const Raster& gray) const;
  [[nodiscard]] static std::optional<Box> largest_rectangle(const Mask& background, int height, int width);

  double limit_;
  bool is_white_;
};

}  // namespace autopanostitch
