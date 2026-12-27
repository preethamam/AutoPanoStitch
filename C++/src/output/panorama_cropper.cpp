#include "output/panorama_cropper.h"

#include <algorithm>
#include <cstring>

namespace autopanostitch {

std::optional<Box> PanoramaCropper::find(const Raster& picture) const {
  return largest_rectangle(background(picture.gray()), picture.height(), picture.width());
}

Raster PanoramaCropper::cut(const Raster& picture, const Box& box) {
  Raster result{box.height(), box.width(), picture.channels()};
  for (int y = 0; y < result.height(); ++y)
    std::memcpy(result.row(y), picture.row(box.top + y) + static_cast<std::ptrdiff_t>(box.left) * picture.channels(),
                result.stride());
  return result;
}

PanoramaCropper::Mask PanoramaCropper::background(const Raster& gray) const {
  const auto width = static_cast<std::size_t>(gray.width());
  const std::size_t pixels = static_cast<std::size_t>(gray.height()) * width;
  const std::uint8_t* values = gray.row(0);
  Mask result(pixels);
  std::vector<std::size_t> open;
  const auto visit = [&](std::size_t at) {
    if (result[at] != 0 || (is_white_ ? values[at] <= limit_ : values[at] > limit_)) return;
    result[at] = 1;
    open.push_back(at);
  };
  for (std::size_t x = 0; x < width; ++x) {
    visit(x);
    visit(pixels - width + x);
  }
  for (std::size_t at = 0; at < pixels; at += width) {
    visit(at);
    visit(at + width - 1);
  }
  while (!open.empty()) {
    const std::size_t at = open.back();
    open.pop_back();
    if (at % width > 0) visit(at - 1);
    if (at % width + 1 < width) visit(at + 1);
    if (at >= width) visit(at - width);
    if (at + width < pixels) visit(at + width);
  }
  return result;
}

std::optional<Box> PanoramaCropper::largest_rectangle(const Mask& background, int height, int width) {
  std::optional<Box> best;
  std::int64_t largest = 0;
  std::vector<int> rows(static_cast<std::size_t>(width) + 1,
                        0);  // without background above each column; the last one ends the row
  struct Step {
    int left;
    int rows;
  };
  std::vector<Step> steps;  // rising heights
  for (int y = 0; y < height; ++y) {
    const std::uint8_t* line = background.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(width);
    for (int x = 0; x < width; ++x)
      rows[static_cast<std::size_t>(x)] = line[x] != 0 ? 0 : rows[static_cast<std::size_t>(x)] + 1;
    steps.clear();
    for (int x = 0; x <= width; ++x) {
      const int now = rows[static_cast<std::size_t>(x)];
      int left = x;
      while (!steps.empty() && steps.back().rows >= now) {
        const Step step = steps.back();
        steps.pop_back();
        left = step.left;
        const std::int64_t area = static_cast<std::int64_t>(step.rows) * (x - step.left);
        if (area <= largest) continue;
        largest = area;
        best = Box{y - step.rows + 1, y, step.left, x - 1};
      }
      steps.push_back({left, now});
    }
  }
  return best;
}

}  // namespace autopanostitch
