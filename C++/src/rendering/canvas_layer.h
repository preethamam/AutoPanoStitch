#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <vector>

#include "autopanostitch/canvas.h"
#include "rendering/coverage.h"
#include "rendering/pixel_functions.h"

namespace autopanostitch {

/// One image drawn on a reduced copy of the canvas.
struct CanvasLayer {
  /// Rows and columns of the reduced canvas.
  Box box;
  std::vector<Color> colors{};  // row by row
  std::vector<std::uint8_t> mask{};

  [[nodiscard]] bool empty() const noexcept { return colors.empty(); }
  [[nodiscard]] std::size_t at(int row, int column) const noexcept {
    return static_cast<std::size_t>(row - box.top) * static_cast<std::size_t>(box.width()) +
           static_cast<std::size_t>(column - box.left);
  }

  /// Draw an image at the canvas columns x and rows y, which belong to the box. With
  /// `extends` the colors continue outside of the image.
  template <typename T>
  [[nodiscard]] static CanvasLayer draw(const PixelView<T>& pixels, const Canvas& canvas, int image, const Box& box,
                                        std::span<const double> x, std::span<const double> y,
                                        const std::array<float, 3>& gains, bool extends);

  /// The part that two layers share.
  [[nodiscard]] static Box common(const CanvasLayer& a, const CanvasLayer& b) noexcept;
};

}  // namespace autopanostitch
