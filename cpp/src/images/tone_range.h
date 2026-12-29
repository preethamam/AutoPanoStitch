#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "autopanostitch/raster.h"
#include "images/deep_raster.h"

namespace autopanostitch {

class ImageSource;

/// The brightness range of all 16-bit images of a set, which becomes 0 to 255. Scientific cameras often use a small
/// part of the 65536 values, and dividing by 256 would leave a few gray levels. One range for the whole set keeps the
/// images equally bright.
class ToneRange {
 public:
  /// Number of different values.
  static constexpr int levels = 65536;

  /// @param low Value that becomes 0, like all smaller ones.
  /// @param high Value that becomes 255, like all larger ones; larger than low.
  ToneRange(int low, int high);

  /// Find the range that leaves out the darkest and the brightest 0.1% of the pixels.
  /// @param counts How often each of the 65536 values occurs.
  /// @return The range.
  [[nodiscard]] static ToneRange of_counts(std::span<const std::uint64_t> counts);

  /// Find the range of an image set.
  /// @param source Images of the set.
  /// @return Range of all 16-bit images together; empty if there are none.
  [[nodiscard]] static std::optional<ToneRange> of(const ImageSource& source);

  /// @return Value that becomes 0.
  [[nodiscard]] int low() const noexcept { return low_; }
  /// @return Value that becomes 255.
  [[nodiscard]] int high() const noexcept { return high_; }

  /// Reduce an image to 8 bits.
  /// @param image Image with 16 bits.
  /// @return RGB image with 8 bits.
  [[nodiscard]] Raster reduce(const DeepRaster& image) const;

 private:
  int low_;
  int high_;
  std::vector<std::uint8_t> table_;
};

}  // namespace autopanostitch
