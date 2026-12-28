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
  /// Red, green and blue.
  using Ink = std::array<std::uint8_t, 3>;
  /// Points of a line in pixels.
  using Line = std::vector<Vector2>;

  static constexpr Ink red{255, 0, 0};
  static constexpr Ink white{255, 255, 255};

  /// `image` must exist as long as the painter.
  /// @param image RGB image to draw on.
  explicit Painter(Raster& image) : image_{image} {}

  /// Line through some points.
  /// @param points Points of the line in pixels.
  /// @param width Width of the line in pixels.
  /// @param ink Color to draw with.
  void draw_line(const Line& points, double width, const Ink& ink);
  /// Text of digits and spaces in a box; `corner` is the upper left one.
  /// @param digits Digits and spaces.
  /// @param corner Upper left corner of the box in pixels.
  /// @param font_size Size of the font in pixels; the digits are 0.75 times as high.
  /// @param ink Color of the digits.
  /// @param box Color of the box.
  void draw_number(const std::string& digits, const Vector2& corner, double font_size, const Ink& ink, const Ink& box);
  /// Fill a rectangle with one color.
  /// @param left Left side in pixels.
  /// @param top Upper side in pixels.
  /// @param width Width in pixels.
  /// @param height Height in pixels.
  /// @param ink Color to draw with.
  void fill(double left, double top, double width, double height, const Ink& ink);

 private:
  /// Share of a pixel that a line covers.
  struct Dot {
    std::uint64_t pixel;
    float cover;
  };

  /// Pixels near one straight piece.
  /// @param from Start of the piece.
  /// @param to End of the piece.
  /// @param width Width of the line in pixels.
  /// @param dots Gets the pixels that the piece covers.
  void add_piece(const Vector2& from, const Vector2& to, double width, std::vector<Dot>& dots) const;
  /// Mix a color into the pixels of a line, by the share that the line covers.
  /// @param dots Pixels of a line; they are sorted.
  /// @param ink Color to draw with.
  void blend(std::vector<Dot>& dots, const Ink& ink);
  /// Strokes of a digit in a box of width 0.6 and height 1.
  /// @param digit Digit from '0' to '9', or a space.
  /// @return Lines that form the digit.
  [[nodiscard]] static std::vector<Line> strokes(char digit);
  /// Part of an ellipse; the angles are in degrees.
  /// @param center Center of the ellipse.
  /// @param radius_x Horizontal radius.
  /// @param radius_y Vertical radius.
  /// @param from First angle; 0 is to the right, 90 down.
  /// @param to Last angle.
  /// @return Points of the arc.
  [[nodiscard]] static Line arc(const Vector2& center, double radius_x, double radius_y, double from, double to);

  Raster& image_;
};

}  // namespace autopanostitch
