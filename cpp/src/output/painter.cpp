#include "output/painter.h"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace autopanostitch {

void Painter::add_piece(const Vector2& from, const Vector2& to, double width, std::vector<Dot>& dots) const {
  const double reach = width / 2 + 0.5;  // center of the line to the last pixel
  const Vector2 low = from.cwiseMin(to).array() - reach;
  const Vector2 high = from.cwiseMax(to).array() + reach;
  if (high.x() < 0 || high.y() < 0 || low.x() > image_.width() - 1 || low.y() > image_.height() - 1) return;
  const int left = std::max(0, static_cast<int>(std::ceil(low.x())));
  const int right = std::min(image_.width() - 1, static_cast<int>(std::floor(high.x())));
  const int top = std::max(0, static_cast<int>(std::ceil(low.y())));
  const int bottom = std::min(image_.height() - 1, static_cast<int>(std::floor(high.y())));
  const Vector2 step = to - from;
  const double length = std::max(step.squaredNorm(), 1e-12);
  for (int y = top; y <= bottom; ++y) {
    for (int x = left; x <= right; ++x) {
      const Vector2 at = Vector2{x, y} - from;
      const double along = std::clamp(at.dot(step) / length, 0.0, 1.0);
      const double cover = std::min(reach - (at - along * step).norm(), 1.0);
      if (cover > 0)
        dots.push_back(
            {static_cast<std::uint64_t>(y) * static_cast<std::uint64_t>(image_.width()) + static_cast<std::uint64_t>(x),
             static_cast<float>(cover)});
    }
  }
}

void Painter::blend(std::vector<Dot>& dots, const Ink& ink) {
  // A pixel can belong to several pieces: the largest share counts
  std::ranges::sort(
      dots, [](const Dot& a, const Dot& b) { return a.pixel != b.pixel ? a.pixel < b.pixel : a.cover > b.cover; });
  std::uint8_t* pixels = image_.row(0);
  for (std::size_t k = 0; k < dots.size(); ++k) {
    if (k > 0 && dots[k].pixel == dots[k - 1].pixel) continue;
    std::uint8_t* to = pixels + 3 * dots[k].pixel;
    for (std::size_t c = 0; c < 3; ++c) {
      const float old = to[c];
      to[c] = static_cast<std::uint8_t>(old + dots[k].cover * (static_cast<float>(ink[c]) - old) + 0.5F);
    }
  }
}

void Painter::draw_line(const Line& points, double width, const Ink& ink) {
  std::vector<Dot> dots;
  const double piece = std::max(16.0, 4 * width);  // short pieces have few pixels around them
  for (std::size_t k = 1; k < points.size(); ++k) {
    // Only the part that can touch the image
    const Vector2 step = points[k] - points[k - 1];
    double first = 0;
    double last = 1;
    const Vector2 limit{image_.width() + width, image_.height() + width};
    for (int d = 0; d < 2; ++d) {
      if (step[d] == 0) continue;
      const double a = (-width - points[k - 1][d]) / step[d];
      const double b = (limit[d] - points[k - 1][d]) / step[d];
      first = std::max(first, std::min(a, b));
      last = std::min(last, std::max(a, b));
    }
    if (first > last) continue;
    const int count = std::max(1, static_cast<int>(std::ceil((last - first) * step.norm() / piece)));
    for (int n = 0; n < count; ++n)
      add_piece(points[k - 1] + (first + (last - first) * n / count) * step,
                points[k - 1] + (first + (last - first) * (n + 1) / count) * step, width, dots);
  }
  blend(dots, ink);
}

void Painter::fill(double left, double top, double width, double height, const Ink& ink) {
  const int first_x = std::max(0, static_cast<int>(std::lround(left)));
  const int last_x = std::min(image_.width(), static_cast<int>(std::lround(left + width)));
  for (int y = std::max(0, static_cast<int>(std::lround(top)));
       y < std::min(image_.height(), static_cast<int>(std::lround(top + height))); ++y)
    for (int x = first_x; x < last_x; ++x) std::ranges::copy(ink, image_.row(y) + 3 * static_cast<std::ptrdiff_t>(x));
}

void Painter::draw_number(const std::string& digits, const Vector2& corner, double font_size, const Ink& ink,
                          const Ink& box) {
  const double height = 0.75 * font_size;  // of a digit
  const double advance = 0.62 * font_size;
  const double border = 0.25 * font_size;
  fill(corner.x(), corner.y(), static_cast<double>(digits.size()) * advance + 2 * border - (advance - 0.6 * height),
       height + 2 * border, box);
  for (std::size_t k = 0; k < digits.size(); ++k) {
    const Vector2 origin = corner + Vector2{border + static_cast<double>(k) * advance, border};
    for (Line line : strokes(digits[k])) {
      for (Vector2& point : line) point = origin + height * point;
      draw_line(line, std::max(1.0, 0.1 * font_size), ink);
    }
  }
}

Painter::Line Painter::arc(const Vector2& center, double radius_x, double radius_y, double from, double to) {
  constexpr int pieces = 24;
  Line line;
  for (int k = 0; k <= pieces; ++k) {
    const double angle = (from + (to - from) * k / pieces) * std::numbers::pi / 180;
    line.push_back(center + Vector2{radius_x * std::cos(angle), radius_y * std::sin(angle)});
  }
  return line;
}

std::vector<Painter::Line> Painter::strokes(char digit) {
  // The angles run clockwise from the right, as y points down
  switch (digit) {
    case '0':
      return {arc({0.3, 0.5}, 0.28, 0.5, 0, 360)};
    case '1':
      return {{{0.1, 0.2}, {0.35, 0}, {0.35, 1}}};
    case '2': {
      Line line = arc({0.3, 0.28}, 0.27, 0.28, 190, 390);
      line.insert(line.end(), {{0.02, 1}, {0.58, 1}});
      return {line};
    }
    case '3':
      return {arc({0.28, 0.25}, 0.26, 0.25, 200, 450), arc({0.28, 0.75}, 0.3, 0.25, 270, 520)};
    case '4':
      return {{{0.45, 1}, {0.45, 0}, {0, 0.68}, {0.6, 0.68}}};
    case '5': {
      Line line{{0.53, 0}, {0.1, 0}, {0.06, 0.45}};
      const Line bow = arc({0.28, 0.68}, 0.3, 0.32, 225, 515);
      line.insert(line.end(), bow.begin(), bow.end());
      return {line};
    }
    case '6':
      return {arc({0.3, 0.68}, 0.28, 0.32, 0, 360), {{0.02, 0.68}, {0.08, 0.35}, {0.25, 0.08}, {0.48, 0}}};
    case '7':
      return {{{0.02, 0}, {0.58, 0}, {0.22, 1}}};
    case '8':
      return {arc({0.3, 0.25}, 0.24, 0.25, 0, 360), arc({0.3, 0.75}, 0.28, 0.25, 0, 360)};
    case '9':
      return {arc({0.3, 0.32}, 0.28, 0.32, 0, 360), {{0.58, 0.32}, {0.52, 0.65}, {0.35, 0.92}, {0.12, 1}}};
    default:
      return {};
  }
}

}  // namespace autopanostitch
