#include "autopanostitch/canvas.h"

#include "autopanostitch/projection.h"
#include "rendering/ray_table.h"

namespace autopanostitch {

Vector2 Canvas::position(const Vector3& ray) const {
  Vector2 at = projection->to_surface(ray);
  if (projection->is_transposed()) at = Vector2{at.y(), at.x()};
  return (at - origin).cwiseProduct(scale);
}

bool Canvas::shares_rays() const { return !projection->centers_frames(); }

RayTable Canvas::rays(int image, std::span<const double> x, std::span<const double> y) const {
  Matrix3 unused = to_image[static_cast<std::size_t>(image)];
  Vector2 first = origin;
  projection->center_frame(unused, first, image_sizes[static_cast<std::size_t>(image)]);
  std::vector<double> a(x.size());
  std::vector<double> b(y.size());
  for (std::size_t k = 0; k < a.size(); ++k) a[k] = first.x() + x[k] / scale.x();
  for (std::size_t k = 0; k < b.size(); ++k) b[k] = first.y() + y[k] / scale.y();
  if (projection->is_transposed()) std::swap(a, b);
  RayTable table;
  table.is_transposed = projection->is_transposed();
  projection->fill_rays(a, b, table);
  return table;
}

ImageFrame Canvas::frame(int image) const {
  const auto at = static_cast<std::size_t>(image);
  Matrix3 matrix = to_image[at];
  Vector2 unused = origin;
  projection->center_frame(matrix, unused, image_sizes[at]);
  ImageFrame frame;
  for (int k = 0; k < 9; ++k) frame.m[k] = static_cast<float>(matrix(k / 3, k % 3));
  frame.height = static_cast<float>(image_sizes[at].height);
  frame.width = static_cast<float>(image_sizes[at].width);
  frame.weighs_angle = weighs_angle;
  return frame;
}

}  // namespace autopanostitch
