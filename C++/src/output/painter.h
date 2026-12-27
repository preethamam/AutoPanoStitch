#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "autopanostitch/matrix.h"
#include "autopanostitch/raster.h"

namespace autopanostitch {

/// Draws smooth lines, boxes and numbers on an image.
class Painter {
 public:
  using Ink = std::array<std::uint8_t, 3>;
  using Line = std::vector<Vector2>;

  static constexpr Ink red{255, 0, 0};
  static constexpr Ink white{255, 255, 255};

  /// `image` must exist as long as the painter.
  explicit Painter(Raster& image) : image_{image} {}

  /// Line through some points.
  void draw_line(const Line& points, double width, const Ink& ink);
  /// Text of digits and spaces in a box; `corner` is the upper left one.
  void draw_number(const std::string& digits, const Vector2& corner, double font_size, const Ink& ink, const Ink& box);
  void fill(double left, double top, double width, double height, const Ink& ink);

 private:
  /// Share of a pixel that a line covers.
  struct Dot {
    std::uint64_t pixel;
    float cover;
  };

  /// Pixels near one straight piece.
  void add_piece(const Vector2& from, const Vector2& to, double width, std::vector<Dot>& dots) const;
  void blend(std::vector<Dot>& dots, const Ink& ink);
  /// Strokes of a digit in a box of width 0.6 and height 1.
  [[nodiscard]] static std::vector<Line> strokes(char digit);
  [[nodiscard]] static Line arc(const Vector2& center, double radius_x, double radius_y, double from, double to);

  Raster& image_;
};

}  // namespace autopanostitch
