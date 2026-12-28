#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "autopanostitch/canvas.h"

namespace autopanostitch {

/// Rectangle of pixels with its first and last rows and columns.
struct Box {
  int top = 0;
  int bottom = -1;
  int left = 0;
  int right = -1;

  /// @return Whether the box contains no pixel.
  [[nodiscard]] bool empty() const noexcept { return bottom < top || right < left; }
  /// @return Number of rows.
  [[nodiscard]] int height() const noexcept { return bottom - top + 1; }
  /// @return Number of columns.
  [[nodiscard]] int width() const noexcept { return right - left + 1; }
};

/// Which image covers which part of the canvas, on a coarse grid.
class Coverage {
 public:
  /// Projects a grid of at most 512 x 512 canvas pixels into each image.
  /// @param canvas Canvas with the mapping to the images.
  explicit Coverage(const Canvas& canvas);

  /// The part of `area` that each image covers; the grid may miss nothing larger than a cell.
  /// @param area Rows and columns of the canvas.
  /// @return One box per image; empty if the image is not in the area.
  [[nodiscard]] std::vector<Box> boxes(const Box& area) const;
  /// @return Canvas pixels that each image covers, roughly.
  [[nodiscard]] std::vector<double> footprints() const;
  /// Image pixels in an area, roughly.
  /// @param area Rows and columns of the canvas.
  /// @return Sum over all images.
  [[nodiscard]] double work(const Box& area) const;

 private:
  /// Positions of the grid along one side of the canvas.
  /// @param length Length of the side in pixels.
  /// @return Positions in pixels, from the first to the last one.
  [[nodiscard]] static std::vector<double> grid(int length);
  /// Mask of an image in a row of the grid.
  /// @param image Position of the image.
  /// @param y Row of the grid.
  /// @return Address of one flag per column.
  [[nodiscard]] const std::uint8_t* row(std::size_t image, std::size_t y) const noexcept {
    return mask_.data() + (image * y_.size() + y) * x_.size();
  }

  ImageSize size_;
  std::size_t images_;
  std::vector<double> x_, y_;
  std::vector<std::uint8_t> mask_;  // image by image, row by row
  double step_x_ = 0;
  double step_y_ = 0;
};

}  // namespace autopanostitch
