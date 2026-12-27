#include "rendering/canvas_layer.h"

#include <tbb/parallel_for.h>

#include <algorithm>

#include "rendering/ray_table.h"

namespace autopanostitch {

template <typename T>
CanvasLayer CanvasLayer::draw(const PixelView<T>& pixels, const Canvas& canvas, int image, const Box& box,
                              std::span<const double> x, std::span<const double> y, const std::array<float, 3>& gains,
                              bool extends) {
  CanvasLayer layer{.box = box};
  layer.colors.resize(x.size() * y.size());
  layer.mask.resize(layer.colors.size());
  const RayTable table = canvas.rays(image, x, y);
  const RayView rays = table.view();
  const ImageFrame frame = canvas.frame(image);
  tbb::parallel_for(std::size_t{0}, y.size(), [&](std::size_t row) {
    std::size_t at = row * x.size();
    for (std::size_t column = 0; column < x.size(); ++column, ++at) {
      const ProjectedPixel pixel =
          PixelFunctions::project(rays, frame, static_cast<int>(column), static_cast<int>(row));
      layer.mask[at] = pixel.weight > 0 ? 1 : 0;
      if (pixel.weight <= 0 && !extends) continue;
      const Color color = PixelFunctions::sample(pixels, frame, pixel.u, pixel.v);
      layer.colors[at] = {color.r * gains[0], color.g * gains[1], color.b * gains[2]};
    }
  });
  return layer;
}

template CanvasLayer CanvasLayer::draw(const PixelView<std::uint8_t>&, const Canvas&, int, const Box&,
                                       std::span<const double>, std::span<const double>, const std::array<float, 3>&,
                                       bool);
template CanvasLayer CanvasLayer::draw(const PixelView<float>&, const Canvas&, int, const Box&, std::span<const double>,
                                       std::span<const double>, const std::array<float, 3>&, bool);

Box CanvasLayer::common(const CanvasLayer& a, const CanvasLayer& b) noexcept {
  if (a.empty() || b.empty()) return {};
  return {std::max(a.box.top, b.box.top), std::min(a.box.bottom, b.box.bottom), std::max(a.box.left, b.box.left),
          std::min(a.box.right, b.box.right)};
}

}  // namespace autopanostitch
