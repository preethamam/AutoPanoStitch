#pragma once

#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

#include "rendering/pixel_functions.h"

namespace autopanostitch {

/// Rays through the pixels of a part of the canvas; see RayView for the form.
struct RayTable {
  std::vector<float> sx, cx;      // one value per surface position a
  std::vector<float> cy, sy, cz;  // one value per surface position b
  std::vector<float> depth;       // round projections: one value per pixel, row by row
  std::vector<std::uint8_t> visible;
  bool is_transposed = false;

  /// The values with single precision, as the pixel functions use them.
  /// @param values Values with double precision.
  /// @return The rounded values.
  [[nodiscard]] static std::vector<float> to_float(std::span<const double> values) {
    std::vector<float> result(values.size());
    std::ranges::transform(values, result.begin(), [](double value) { return static_cast<float>(value); });
    return result;
  }

  /// @return The same rays for the pixel functions; the table must exist as long as the view.
  [[nodiscard]] RayView view() const noexcept {
    return {sx.data(),
            cx.data(),
            cy.data(),
            sy.data(),
            cz.data(),
            depth.empty() ? nullptr : depth.data(),
            visible.empty() ? nullptr : visible.data(),
            static_cast<int>(sx.size()),
            is_transposed};
  }
};

}  // namespace autopanostitch
