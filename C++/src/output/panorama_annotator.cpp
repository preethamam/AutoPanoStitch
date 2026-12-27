#include "output/panorama_annotator.h"

#include <tbb/parallel_for.h>

#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <random>
#include <string>

#include "autopanostitch/projection.h"
#include "rendering/ray_table.h"
#include "utils/statistics.h"

namespace autopanostitch {

void PanoramaAnnotator::find_border(const RayView& rays, const ImageFrame& frame, const Box& area, const Box& box,
                                    int width, std::vector<std::uint8_t>& border) {
  const auto columns = static_cast<std::size_t>(box.width());
  const int rows = box.height();
  border.assign(columns * static_cast<std::size_t>(rows), 0);

  // Distance to the next pixel outside of the image in the same row, up to width + 1. The pixels
  // around the box tell where the image really ends
  const int left = box.left - area.left;  // in the rays, of the first pixel around the box
  const int top = box.top - area.top;
  const int around = box.width() + 2 * width;
  const int far = width + 1;
  std::vector<int> line(static_cast<std::size_t>(around));
  std::vector<std::uint16_t> distance(columns * static_cast<std::size_t>(rows + 2 * width));
  bool ends = false;
  for (int y = 0; y < rows + 2 * width; ++y) {
    int since = far;
    for (int x = 0; x < around; ++x) {
      const bool is_inside = PixelFunctions::project(rays, frame, left + x, top + y).weight > 0;
      since = is_inside ? std::min(since + 1, far) : 0;
      line[static_cast<std::size_t>(x)] = since;
      ends = ends || !is_inside;
    }
    since = far;
    for (int x = around - 1; x >= 0; --x) {
      int& value = line[static_cast<std::size_t>(x)];
      since = value == 0 ? 0 : std::min(since + 1, far);
      value = std::min(value, since);
    }
    std::uint16_t* to = distance.data() + static_cast<std::size_t>(y) * columns;
    for (std::size_t x = 0; x < columns; ++x)
      to[x] = static_cast<std::uint16_t>(line[x + static_cast<std::size_t>(width)]);
  }
  if (!ends) return;

  // A circle with the radius width around the pixel, row by row
  for (int dy = -width; dy <= width; ++dy) {
    const auto reach = static_cast<std::uint16_t>(std::sqrt(static_cast<double>(width * width - dy * dy)));
    for (int y = 0; y < rows; ++y) {
      const std::uint16_t* from = distance.data() + static_cast<std::size_t>(y + width + dy) * columns;
      std::uint8_t* to = border.data() + static_cast<std::size_t>(y) * columns;
      for (std::size_t x = 0; x < columns; ++x) to[x] |= static_cast<std::uint8_t>(from[x] <= reach);
    }
  }
  for (int y = 0; y < rows; ++y) {
    const std::uint16_t* own = distance.data() + static_cast<std::size_t>(y + width) * columns;
    std::uint8_t* to = border.data() + static_cast<std::size_t>(y) * columns;
    for (std::size_t x = 0; x < columns; ++x) to[x] &= static_cast<std::uint8_t>(own[x] > 0);
  }
}

void PanoramaAnnotator::draw_outlines(const RenderedPanorama& panorama, const Coverage& coverage, int width,
                                      Raster& picture) {
  constexpr int tile = 512;
  const Canvas& canvas = panorama.canvas;
  const std::vector<Painter::Ink> colors = bright_colors(canvas.to_image.size());
  const auto positions = [width](int first, int last) {
    std::vector<double> result(static_cast<std::size_t>(last - first + 1 + 2 * width));
    std::iota(result.begin(), result.end(), first - width);
    return result;
  };
  const int tile_rows = (picture.height() + tile - 1) / tile;
  const int tile_columns = (picture.width() + tile - 1) / tile;
  tbb::parallel_for(0, tile_rows * tile_columns, [&](int number) {
    Box area;
    area.top = panorama.top + number / tile_columns * tile;
    area.left = panorama.left + number % tile_columns * tile;
    area.bottom = std::min(area.top + tile, panorama.top + picture.height()) - 1;
    area.right = std::min(area.left + tile, panorama.left + picture.width()) - 1;
    const std::vector<double> x = positions(area.left, area.right);
    const std::vector<double> y = positions(area.top, area.bottom);
    const RayTable shared = canvas.shares_rays() ? canvas.rays(0, x, y) : RayTable{};
    const std::vector<Box> boxes = coverage.boxes(area);
    std::vector<std::uint8_t> border;
    for (std::size_t image = 0; image < boxes.size(); ++image) {  // later images are on top
      const Box& box = boxes[image];
      if (box.empty()) continue;
      const int index = static_cast<int>(image);
      const RayTable own = canvas.shares_rays() ? RayTable{} : canvas.rays(index, x, y);
      ImageFrame frame = canvas.frame(index);
      frame.feathers = false;
      find_border(canvas.shares_rays() ? shared.view() : own.view(), frame, area, box, width, border);
      const std::uint8_t* mark = border.data();
      for (int row = box.top; row <= box.bottom; ++row) {
        std::uint8_t* to = picture.row(row - panorama.top) + 3 * static_cast<std::ptrdiff_t>(box.left - panorama.left);
        for (int column = box.left; column <= box.right; ++column, to += 3)
          if (*mark++ != 0) std::ranges::copy(colors[image], to);
      }
    }
  });
}

Vector2 PanoramaAnnotator::first_turn(Vector2 point, const Canvas& canvas) {
  if (!std::isfinite(canvas.period)) return point;
  double& turning = canvas.projection->is_transposed() ? point.y() : point.x();
  turning -= std::floor(turning / canvas.period) * canvas.period;
  return point;
}

std::vector<Painter::Ink> PanoramaAnnotator::bright_colors(std::size_t count) {
  // The random numbers of MATLAB for the seed 0, so that both versions use the same colors
  std::mt19937 random{5489};
  std::vector<double> values(3 * count);
  for (double& value : values) {
    const auto high = static_cast<double>(random() >> 5U);
    const auto low = static_cast<double>(random() >> 6U);
    value = (high * 67108864 + low) / 9007199254740992;
  }
  std::vector<Painter::Ink> colors(count);
  for (std::size_t i = 0; i < count; ++i) {
    const double most = std::max({values[i], values[count + i], values[2 * count + i], 1e-9});
    for (std::size_t c = 0; c < 3; ++c)
      colors[i][c] = static_cast<std::uint8_t>(std::lround(255 * values[c * count + i] / most));
  }
  return colors;
}

Raster PanoramaAnnotator::annotate(const RenderedPanorama& panorama) const {
  const Canvas& canvas = panorama.canvas;
  Raster picture = panorama.picture;
  const int height = picture.height();
  const int width = picture.width();
  const auto count = static_cast<std::size_t>(canvas.image_count());
  const Coverage coverage{canvas};

  // The sizes follow the images: the median, so that one odd image does not set the scale. The
  // lines also grow with the panorama, to stay visible when a large one is shown as a whole. Flat
  // projections stretch the canvas far beyond the image size, so their numbers grow as well
  std::vector<double> sides;
  for (const ImageSize& size : canvas.image_sizes) sides.push_back(std::max(size.height, size.width));
  double scale = std::max(1.0, Statistics::median(sides) / 800);
  const double line_scale = std::max(scale, std::sqrt(static_cast<double>(height) * width) / 1100);
  if (canvas.projection->is_stretched()) scale = line_scale;
  const int line_width = static_cast<int>(std::lround(2 * line_scale));
  const double font_size = std::min(200.0, std::round(24 * scale));

  if (shows_outlines_) draw_outlines(panorama, coverage, line_width, picture);
  if (!shows_numbers_) return picture;

  // Numbers at the projected image centers, kept on the picture
  Painter painter{picture};
  const std::vector<Box> boxes =
      coverage.boxes({panorama.top, panorama.top + height - 1, panorama.left, panorama.left + width - 1});
  for (std::size_t i = 0; i < count; ++i) {
    const ImageSize size = canvas.image_sizes[i];
    const Vector3 center{(size.width - 1) / 2.0, (size.height - 1) / 2.0, 1};
    Vector2 at = canvas.position(canvas.to_image[i].inverse() * center) - Vector2{panorama.left, panorama.top};
    at = first_turn(at, canvas);
    if (!at.allFinite() || boxes[i].empty()) continue;  // not shown
    const Vector2 limit{width - 2 * font_size, height - 2 * font_size};
    at = at.cwiseMin(limit).cwiseMax(Vector2::Zero());
    painter.draw_number(std::to_string(i + 1), at, font_size, Painter::white, Painter::red);
  }
  return picture;
}

}  // namespace autopanostitch
