#include "rendering/coverage.h"

#include <tbb/parallel_for.h>

#include <algorithm>
#include <cmath>
#include <numeric>

#include "rendering/ray_table.h"

namespace autopanostitch {

std::vector<double> Coverage::grid(int length) {
  constexpr int most = 512;
  const int count = std::min(length, most);
  std::vector<double> result;
  for (int k = 0; k < count; ++k) result.push_back(count == 1 ? 0 : std::floor(k * (length - 1.0) / (count - 1) + 0.5));
  return result;
}

Coverage::Coverage(const Canvas& canvas)
    : size_{canvas.size},
      images_{canvas.to_image.size()},
      x_{grid(canvas.size.width)},
      y_{grid(canvas.size.height)},
      mask_(images_ * x_.size() * y_.size()) {
  for (std::size_t k = 1; k < x_.size(); ++k) step_x_ = std::max(step_x_, x_[k] - x_[k - 1]);
  for (std::size_t k = 1; k < y_.size(); ++k) step_y_ = std::max(step_y_, y_[k] - y_[k - 1]);
  const RayTable shared = canvas.shares_rays() ? canvas.rays(0, x_, y_) : RayTable{};
  tbb::parallel_for(std::size_t{0}, images_, [&](std::size_t image) {
    const RayTable own = canvas.shares_rays() ? RayTable{} : canvas.rays(static_cast<int>(image), x_, y_);
    const RayView rays = canvas.shares_rays() ? shared.view() : own.view();
    ImageFrame frame = canvas.frame(static_cast<int>(image));
    frame.feathers = false;
    std::uint8_t* to = mask_.data() + image * x_.size() * y_.size();
    for (std::size_t y = 0; y < y_.size(); ++y)
      for (std::size_t x = 0; x < x_.size(); ++x)
        *to++ = PixelFunctions::project(rays, frame, static_cast<int>(x), static_cast<int>(y)).weight > 0 ? 1 : 0;
  });
}

std::vector<Box> Coverage::boxes(const Box& area) const {
  std::vector<Box> result(images_);
  const auto range = [](const std::vector<double>& positions, double low, double high) {
    return std::pair{static_cast<std::size_t>(std::ranges::lower_bound(positions, low) - positions.begin()),
                     static_cast<std::size_t>(std::ranges::upper_bound(positions, high) - positions.begin())};
  };
  const auto [first_x, last_x] = range(x_, area.left - step_x_, area.right + step_x_);
  const auto [first_y, last_y] = range(y_, area.top - step_y_, area.bottom + step_y_);
  for (std::size_t image = 0; image < images_; ++image) {
    std::size_t low_x = last_x;
    std::size_t high_x = 0;
    std::size_t low_y = last_y;
    std::size_t high_y = 0;
    for (std::size_t y = first_y; y < last_y; ++y) {
      const std::uint8_t* line = row(image, y);
      const std::uint8_t* first = std::find(line + first_x, line + last_x, std::uint8_t{1});
      if (first == line + last_x) continue;
      const std::uint8_t* last = line + last_x - 1;
      while (*last == 0) --last;
      low_x = std::min(low_x, static_cast<std::size_t>(first - line));
      high_x = std::max(high_x, static_cast<std::size_t>(last - line));
      low_y = std::min(low_y, y);
      high_y = y;
    }
    if (low_x == last_x) continue;
    const Box box{static_cast<int>(std::max<double>(y_[low_y] - step_y_, area.top)),
                  static_cast<int>(std::min<double>(y_[high_y] + step_y_, area.bottom)),
                  static_cast<int>(std::max<double>(x_[low_x] - step_x_, area.left)),
                  static_cast<int>(std::min<double>(x_[high_x] + step_x_, area.right))};
    if (!box.empty()) result[image] = box;
  }
  return result;
}

std::vector<double> Coverage::footprints() const {
  std::vector<double> result;
  const std::size_t points = x_.size() * y_.size();
  for (std::size_t image = 0; image < images_; ++image) {
    const std::uint8_t* first = row(image, 0);
    result.push_back(std::accumulate(first, first + points, 0.0) / static_cast<double>(points) * size_.height *
                     size_.width);
  }
  return result;
}

double Coverage::work(const Box& area) const {
  std::size_t points = 0;
  const std::ptrdiff_t left = std::ranges::lower_bound(x_, area.left) - x_.begin();
  const std::ptrdiff_t right = std::ranges::upper_bound(x_, area.right) - x_.begin();
  for (std::size_t image = 0; image < images_; ++image)  // in the order of the memory
    for (std::size_t y = 0; y < y_.size(); ++y)
      if (y_[y] >= area.top && y_[y] <= area.bottom)
        points = std::accumulate(row(image, y) + left, row(image, y) + right, points);
  return static_cast<double>(points) * size_.height * size_.width / static_cast<double>(x_.size() * y_.size());
}

}  // namespace autopanostitch
