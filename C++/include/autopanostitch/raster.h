#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace autopanostitch {

/// 8-bit image: rows from top to bottom, the channels of a pixel next to each other,
/// RGB if there are three. The center of the first pixel is (0, 0).
class Raster {
 public:
  Raster() = default;
  Raster(int height, int width, int channels);

  [[nodiscard]] int height() const noexcept { return height_; }
  [[nodiscard]] int width() const noexcept { return width_; }
  [[nodiscard]] int channels() const noexcept { return channels_; }
  [[nodiscard]] bool empty() const noexcept { return values_.empty(); }
  /// Bytes from one row to the next.
  [[nodiscard]] std::size_t stride() const noexcept {
    return static_cast<std::size_t>(width_) * static_cast<std::size_t>(channels_);
  }

  [[nodiscard]] std::uint8_t* row(int y) noexcept { return values_.data() + static_cast<std::size_t>(y) * stride(); }
  [[nodiscard]] const std::uint8_t* row(int y) const noexcept {
    return values_.data() + static_cast<std::size_t>(y) * stride();
  }

  /// Brightness with the weights of MATLAB's rgb2gray; a grayscale image is copied.
  [[nodiscard]] Raster gray() const;

  bool operator==(const Raster&) const = default;

 private:
  int height_ = 0;
  int width_ = 0;
  int channels_ = 0;
  std::vector<std::uint8_t> values_;
};

}  // namespace autopanostitch
