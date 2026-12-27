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

  [[nodiscard]] bool empty() const noexcept { return bottom < top || right < left; }
  [[nodiscard]] int height() const noexcept { return bottom - top + 1; }
  [[nodiscard]] int width() const noexcept { return right - left + 1; }
};

/// Which image covers which part of the canvas, on a coarse grid.
class Coverage {
 public:
  explicit Coverage(const Canvas& canvas);

  /// The part of `area` that each image covers; the grid may miss nothing larger than a cell.
  [[nodiscard]] std::vector<Box> boxes(const Box& area) const;
  /// Canvas pixels that each image covers, roughly.
  [[nodiscard]] std::vector<double> footprints() const;
  /// Image pixels in an area, roughly.
  [[nodiscard]] double work(const Box& area) const;

 private:
  [[nodiscard]] static std::vector<double> grid(int length);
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
