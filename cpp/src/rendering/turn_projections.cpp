#include "rendering/turn_projections.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <numbers>

#include "rendering/ray_table.h"
#include "utils/rotation.h"

namespace autopanostitch {
namespace {

constexpr double pi = std::numbers::pi;

/// Swaps right and down for surfaces with a horizontal axis.
/// @return The matrix that does it.
Matrix3 swapped_axes() {
  Matrix3 matrix;
  matrix << 0, 1, 0, 1, 0, 0, 0, 0, 1;
  return matrix;
}

/// Sine and cosine of the azimuth of each column.
/// @param a Azimuth of each column in radians.
/// @param rays Gets the values.
void fill_azimuth(std::span<const double> a, RayTable& rays) {
  for (const double x : a) {
    rays.sx.push_back(static_cast<float>(std::sin(x)));
    rays.cx.push_back(static_cast<float>(std::cos(x)));
  }
}

}  // namespace

TurnProjection::TurnProjection(const std::string& name, bool is_transverse)
    : Projection{is_transverse ? "transverse" + name : static_cast<char>(std::tolower(name.front())) + name.substr(1),
                 is_transverse, false} {}

Projection::Layout TurnProjection::arrange(const CameraRig& rig, int /*reference*/, const RenderOptions& options,
                                           MessageLog& log) const {
  // Cut a full turn inside an empty gap, not through an image
  const CameraRig used = (is_transposed() ? rig.turned(swapped_axes() * rig.view_toward(0.0)) : rig).with_seam_in_gap();
  Layout layout{.cameras = used.cameras()};
  const CameraRig::Bounds range = turn_bounds(used, log);
  // Margins; the azimuth never covers more than a full turn
  const double middle = (range.azimuth_low + range.azimuth_high) / 2;
  const double span = std::min((range.azimuth_high - range.azimuth_low) * (1 + 2 * options.margin), 2 * pi);
  const double border = options.margin * (range.high - range.low);
  layout.limits = {Vector2{middle - span / 2, range.low - border}, Vector2{middle + span / 2, range.high + border}};
  layout.period = 2 * pi * options.resolution;
  return layout;
}

void TurnProjection::limit_range(CameraRig::Bounds& bounds, double largest, int degrees, MessageLog& log) const {
  if (std::max(std::abs(bounds.low), std::abs(bounds.high)) <= largest) return;
  warn_hidden(
      std::format("more than {} deg {}", degrees, is_transposed() ? "left or right" : "above or below the horizon"),
      log);
  bounds.low = std::clamp(bounds.low, -largest, largest);
  bounds.high = std::clamp(bounds.high, -largest, largest);
  if (bounds.low >= bounds.high) {  // nothing visible
    bounds.low = -largest;
    bounds.high = largest;
  }
}

Vector2 Cylindrical::to_surface(const Vector3& ray) const {
  return {std::atan2(ray.x(), ray.z()), ray.y() / std::hypot(ray.x(), ray.z())};
}

void Cylindrical::fill_rays(std::span<const double> a, std::span<const double> b, RayTable& rays) const {
  fill_azimuth(a, rays);
  rays.cy.assign(b.size(), 1);
  rays.sy = RayTable::to_float(b);
  rays.cz.assign(b.size(), 0);
}

CameraRig::Bounds Cylindrical::turn_bounds(const CameraRig& rig, MessageLog& log) const {
  CameraRig::Bounds bounds = rig.bounds(true);
  if (is_transposed()) limit_range(bounds, std::tan(Rotation::radians(80)), 80, log);
  return bounds;
}

Vector2 Spherical::to_surface(const Vector3& ray) const {
  return {std::atan2(ray.x(), ray.z()), std::atan2(ray.y(), std::hypot(ray.x(), ray.z()))};
}

void Spherical::fill_rays(std::span<const double> a, std::span<const double> b, RayTable& rays) const {
  fill_azimuth(a, rays);
  for (const double y : b) {
    rays.cy.push_back(static_cast<float>(std::cos(y)));
    rays.sy.push_back(static_cast<float>(std::sin(y)));
  }
  rays.cz.assign(b.size(), 0);
}

CameraRig::Bounds Spherical::turn_bounds(const CameraRig& rig, MessageLog& /*log*/) const { return rig.bounds(); }

Vector2 Mercator::to_surface(const Vector3& ray) const {
  return {std::atan2(ray.x(), ray.z()), std::asinh(ray.y() / std::hypot(ray.x(), ray.z()))};
}

void Mercator::fill_rays(std::span<const double> a, std::span<const double> b, RayTable& rays) const {
  fill_azimuth(a, rays);
  for (const double y : b) {
    rays.cy.push_back(static_cast<float>(1 / std::cosh(y)));
    rays.sy.push_back(static_cast<float>(std::tanh(y)));
  }
  rays.cz.assign(b.size(), 0);
}

CameraRig::Bounds Mercator::turn_bounds(const CameraRig& rig, MessageLog& log) const {
  CameraRig::Bounds bounds = rig.bounds();
  bounds.low = std::asinh(std::tan(bounds.low));
  bounds.high = std::asinh(std::tan(bounds.high));
  limit_range(bounds, std::asinh(std::tan(Rotation::radians(85))), 85, log);
  return bounds;
}

Vector2 Vedutismo::to_surface(const Vector3& ray) const {
  const double level = std::hypot(ray.x(), ray.z());  // length in the horizontal plane
  const double depth = (level + ray.z()) / 2;
  if (depth <= 1e-3 * level)
    return Vector2::Constant(std::numeric_limits<double>::quiet_NaN());  // straight behind the viewer
  return {ray.x() / depth, ray.y() / depth};
}

void Vedutismo::fill_rays(std::span<const double> a, std::span<const double> b, RayTable& rays) const {
  for (const double x : a) {
    rays.sx.push_back(static_cast<float>(x));
    rays.cx.push_back(static_cast<float>(1 - x * x / 4));
  }
  rays.cy.assign(b.size(), 1);
  rays.sy = RayTable::to_float(b);
  rays.cz.assign(b.size(), 0);
}

Projection::Layout Vedutismo::arrange(const CameraRig& rig, int /*reference*/, const RenderOptions& options,
                                      MessageLog& log) const {
  Layout layout{.cameras = rig.cameras()};
  // Level, so that vertical lines stay vertical
  layout.view = is_transposed() ? Matrix3{swapped_axes() * rig.view_toward()} : rig.view_toward(0.0);
  layout.limits = surface_limits(rig, layout.view, Vector2{2 * std::tan(Rotation::radians(60)), 4},
                                 "more than 120 deg from the center, or too close to the axis", log);
  const Vector2 border = options.margin * (layout.limits.high - layout.limits.low);
  layout.limits = {layout.limits.low - border, layout.limits.high + border};
  return layout;
}

}  // namespace autopanostitch
