#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace autopanostitch {

/// 8-bit image: rows from top to bottom, the channels of a pixel next to each other,
/// RGB if there are three. The center of the first pixel is (0, 0).
class Raster {
 public:
  /// Empty image without pixels.
  Raster() = default;
  /// Black image. Throws std::invalid_argument if a number is smaller than 1.
  /// @param height Rows.
  /// @param width Columns.
  /// @param channels Values per pixel: 1 for grayscale, 3 for RGB.
  Raster(int height, int width, int channels);

  /// @return Number of rows.
  [[nodiscard]] int height() const noexcept { return height_; }
  /// @return Number of columns.
  [[nodiscard]] int width() const noexcept { return width_; }
  /// @return Values per pixel.
  [[nodiscard]] int channels() const noexcept { return channels_; }
  /// @return Whether the image has no pixels.
  [[nodiscard]] bool empty() const noexcept { return values_.empty(); }
  /// @return Bytes from one row to the next.
  [[nodiscard]] std::size_t stride() const noexcept {
    return static_cast<std::size_t>(width_) * static_cast<std::size_t>(channels_);
  }

  /// First value of a row; the rows follow each other without gaps.
  /// @param y Row from 0.
  /// @return Address of the values of the row.
  [[nodiscard]] std::uint8_t* row(int y) noexcept { return values_.data() + static_cast<std::size_t>(y) * stride(); }
  /// The same for an image that must not change.
  /// @param y Row from 0.
  /// @return Address of the values of the row.
  [[nodiscard]] const std::uint8_t* row(int y) const noexcept {
    return values_.data() + static_cast<std::size_t>(y) * stride();
  }

  /// @return Brightness with the weights of MATLAB's rgb2gray; a grayscale image is copied.
  [[nodiscard]] Raster gray() const;

  bool operator==(const Raster&) const = default;

 private:
  int height_ = 0;
  int width_ = 0;
  int channels_ = 0;
  std::vector<std::uint8_t> values_;
};

}  // namespace autopanostitch
