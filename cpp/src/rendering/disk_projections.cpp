#include "rendering/disk_projections.h"

#include <tbb/parallel_for.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>

#include "rendering/camera_rig.h"
#include "rendering/ray_table.h"

namespace autopanostitch {

Vector2 DiskProjection::to_surface(const Vector3& ray) const {
  const double across = std::hypot(ray.x(), ray.y());
  const double scale = distance(across, ray.z()) / std::max(across, std::numeric_limits<double>::min());
  return {ray.x() * scale, ray.y() * scale};
}

void DiskProjection::fill_rays(std::span<const double> a, std::span<const double> b, RayTable& rays) const {
  // Outside of the circle the ray stays at its edge, so that the colors continue smoothly
  // for the blending
  rays.sx = RayTable::to_float(a);
  rays.cx.assign(a.size(), 0);
  rays.cy.assign(b.size(), 1);
  rays.sy = RayTable::to_float(b);
  rays.cz.assign(b.size(), 0);
  rays.depth.resize(a.size() * b.size());
  rays.visible.resize(rays.depth.size());
  tbb::parallel_for(std::size_t{0}, b.size(), [&](std::size_t y) {
    for (std::size_t x = 0; x < a.size(); ++x) {
      const double from_center = std::hypot(a[x], b[y]);
      rays.depth[y * a.size() + x] = static_cast<float>(depth(from_center));
      rays.visible[y * a.size() + x] = from_center <= radius_ ? 1 : 0;
    }
  });
}

Projection::Layout DiskProjection::arrange(const CameraRig& rig, int /*reference*/, const RenderOptions& options,
                                           MessageLog& log) const {
  Layout layout{.cameras = rig.cameras(), .view = rig.view_toward()};
  layout.limits = surface_limits(rig, layout.view, Vector2::Constant(radius_), "more than 90 deg from the center", log);
  const Vector2 border = options.margin * (layout.limits.high - layout.limits.low);
  layout.limits.low = (layout.limits.low - border).cwiseMax(-radius_);
  layout.limits.high = (layout.limits.high + border).cwiseMin(radius_);
  return layout;
}

Fisheye::Fisheye() : DiskProjection{"fisheye", std::numbers::pi - 1e-3} {}

double Fisheye::distance(double across, double along) const {
  const double angle = std::atan2(across, along);
  return angle > radius_ ? std::numeric_limits<double>::quiet_NaN() : angle;
}

double Fisheye::depth(double distance) const {
  return std::max(distance, 1e-9) / std::tan(std::clamp(distance, 1e-9, radius_));
}

double Orthographic::distance(double across, double along) const {
  return along < 0 ? std::numeric_limits<double>::quiet_NaN()
                   : across / std::hypot(across, along);  // far side of the globe
}

double Orthographic::depth(double distance) const { return std::sqrt(std::max(1 - distance * distance, 0.0)); }

}  // namespace autopanostitch
