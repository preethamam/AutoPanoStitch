#include "rendering/plane_projections.h"

#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>

#include "rendering/camera_rig.h"
#include "rendering/ray_table.h"

namespace autopanostitch {
namespace {
constexpr double nan = std::numeric_limits<double>::quiet_NaN();
}

Projection::Layout PlaneProjection::arrange(const CameraRig& rig, int reference, const RenderOptions& options,
                                            MessageLog& /*log*/) const {
  constexpr int edge_points = 512;
  const std::vector<Eigen::Matrix3Xd> rays = rig.rays(edge_points);
  Layout layout{.cameras = rig.cameras()};
  layout.view = choose_view(rig, rays, reference, options);
  layout.limits = pad(adjust_limits(view_limits(rays, layout.view, options), rig, layout.view, options), options);
  layout.edge_pad = options.edge_pad;
  return layout;
}

Projection::Limits PlaneProjection::adjust_limits(Limits limits, const CameraRig& /*rig*/, const Matrix3& /*view*/,
                                                  const RenderOptions& /*options*/) const {
  return limits;
}

Matrix3 PlaneProjection::smallest_view(const CameraRig& rig, const std::vector<Eigen::Matrix3Xd>& rays,
                                       const RenderOptions& options) const {
  double smallest = std::numeric_limits<double>::infinity();
  Matrix3 best = rig.cameras().front().rotation;
  for (const Camera& camera : rig.cameras()) {
    const Limits limits = pad(view_limits(rays, camera.rotation, options), options);
    const double area = (limits.high - limits.low).prod();
    if (area >= smallest) continue;
    smallest = area;
    best = camera.rotation;
  }
  return best;
}

Projection::Limits PlaneProjection::view_limits(const std::vector<Eigen::Matrix3Xd>& rays, const Matrix3& view,
                                                const RenderOptions& options) const {
  constexpr double inf = std::numeric_limits<double>::infinity();
  Limits limits{Vector2::Constant(inf), Vector2::Constant(-inf)};
  // Percentile of sorted values, interpolated like MATLAB's prctile
  const auto percentile = [](const std::vector<double>& sorted, double percent) {
    const auto count = static_cast<double>(sorted.size());
    const double position = std::clamp(percent / 100 * count + 0.5, 1.0, count);
    const double before = std::floor(position);
    const auto at = static_cast<std::size_t>(before) - 1;
    return sorted[at] * (1 - position + before) + sorted[std::min(at + 1, sorted.size() - 1)] * (position - before);
  };
  std::array<std::vector<double>, 2> values;
  for (const Eigen::Matrix3Xd& image : rays) {
    values[0].clear();
    values[1].clear();
    for (Eigen::Index k = 0; k < image.cols(); ++k) {
      const Vector3 ray = view * image.col(k);
      const double depth = usable_depth(ray);
      if (std::isnan(depth)) continue;
      for (int axis = 0; axis < 2; ++axis)
        values[static_cast<std::size_t>(axis)].push_back(
            std::clamp(ray[axis] / depth, -options.largest_coordinate, options.largest_coordinate));
    }
    for (int axis = 0; axis < 2; ++axis) {
      std::vector<double>& list = values[static_cast<std::size_t>(axis)];
      if (list.empty()) continue;
      std::ranges::sort(list);
      limits.low[axis] = std::min(limits.low[axis], percentile(list, options.low_percentile));
      limits.high[axis] = std::max(limits.high[axis], percentile(list, options.high_percentile));
    }
  }
  for (int axis = 0; axis < 2; ++axis) {
    if (limits.low[axis] < limits.high[axis]) continue;  // otherwise nothing is usable
    limits.low[axis] = -1;
    limits.high[axis] = 1;
  }
  return limits;
}

Projection::Limits PlaneProjection::pad(Limits limits, const RenderOptions& options) {
  const Vector2 border =
      options.margin * (limits.high - limits.low) + Vector2::Constant(options.edge_pad / options.resolution);
  return {limits.low - border, limits.high + border};
}

Vector2 Planar::to_surface(const Vector3& ray) const {
  return ray.z() > 0 ? Vector2{ray.x() / ray.z(), ray.y() / ray.z()} : Vector2{nan, nan};  // behind the plane
}

void Planar::fill_rays(std::span<const double> a, std::span<const double> b, RayTable& rays) const {
  rays.sx = RayTable::to_float(a);
  rays.cx.assign(a.size(), 1);
  rays.cy.assign(b.size(), 1);
  rays.sy = RayTable::to_float(b);
  rays.cz.assign(b.size(), 0);
}

double Planar::usable_depth(const Vector3& ray) const { return ray.z() > 1e-4 ? ray.z() : nan; }

Matrix3 Planar::choose_view(const CameraRig& rig, const std::vector<Eigen::Matrix3Xd>& rays, int reference,
                            const RenderOptions& options) const {
  const Matrix3 own = rig.cameras()[static_cast<std::size_t>(reference)].rotation;
  const std::string& kind = options.panorama.planar_view;
  if (kind == "center" && rig.span() < std::numbers::pi) return rig.centered_view(own);
  return kind == "reference" ? own : smallest_view(rig, rays, options);
}

Projection::Limits Planar::adjust_limits(Limits limits, const CameraRig& rig, const Matrix3& view,
                                         const RenderOptions& options) const {
  if (options.panorama.planar_full_height) return limits;
  // The corners of a wide panorama flare out far beyond the height of the scene, so the
  // canvas is limited to a multiple of that height
  const CameraRig::Bounds scene = rig.turned(view).bounds(true);
  const double middle = (scene.low + scene.high) / 2;
  const double half = options.planar_stretch * (scene.high - scene.low) / 2;
  limits.low.y() = std::max(limits.low.y(), middle - half);
  limits.high.y() = std::min(limits.high.y(), middle + half);
  return limits;
}

Canvas FlatScan::create_canvas(const CameraRig& rig, int /*reference*/, const RenderOptions& /*options*/,
                               MessageLog& /*log*/) const {
  Canvas canvas;
  canvas.projection = shared_from_this();
  canvas.image_sizes = rig.sizes();
  canvas.weighs_angle = false;
  Vector2 low = Vector2::Constant(std::numeric_limits<double>::infinity());
  Vector2 high = -low;
  for (std::size_t k = 0; k < rig.cameras().size(); ++k) {
    const Matrix3& plane = rig.cameras()[k].plane_homography;
    const double right = rig.sizes()[k].width - 1;
    const double bottom = rig.sizes()[k].height - 1;
    for (const Vector3& corner :
         {Vector3{0, 0, 1}, Vector3{right, 0, 1}, Vector3{right, bottom, 1}, Vector3{0, bottom, 1}}) {
      const Vector2 at = (plane * corner).hnormalized();
      if (!at.allFinite()) continue;
      low = low.cwiseMin(at);
      high = high.cwiseMax(at);
    }
    const Vector3 center = Camera::principal_point(rig.sizes()[k]).homogeneous();
    canvas.to_image.push_back((plane * center).z() < 0 ? Matrix3{-plane.inverse()} : Matrix3{plane.inverse()});
  }
  const Vector2 extent = high - low;
  canvas.size = {std::max(1, static_cast<int>(std::lround(extent.y()))),
                 std::max(1, static_cast<int>(std::lround(extent.x())))};
  canvas.origin = low;
  canvas.scale = Vector2{canvas.size.width / extent.x(), canvas.size.height / extent.y()};
  return canvas;
}

void FlatScan::center_frame(Matrix3& to_image, Vector2& origin, ImageSize size) const {
  // Rays from the center of the image keep the digits that single precision would lose on
  // large canvases. The center must not depend on the tile: tiles have to agree at their borders
  const Vector2 center = (to_image.inverse() * Vector3{Camera::principal_point(size).homogeneous()}).hnormalized();
  Matrix3 shift = Matrix3::Identity();
  shift.topRightCorner<2, 1>() = center;
  to_image *= shift;
  to_image /= std::abs(to_image(2, 2));
  origin -= center;
}

Vector2 Stereographic::to_surface(const Vector3& ray) const {
  const double depth = ray.z() + ray.norm();
  return depth > 0 ? Vector2{ray.x() / depth, ray.y() / depth} : Vector2{nan, nan};  // the opposite pole
}

void Stereographic::fill_rays(std::span<const double> a, std::span<const double> b, RayTable& rays) const {
  for (const double x : a) {
    rays.sx.push_back(static_cast<float>(2 * x));
    rays.cx.push_back(static_cast<float>(1 - x * x));
  }
  for (const double y : b) {
    rays.cy.push_back(1);
    rays.sy.push_back(static_cast<float>(2 * y));
    rays.cz.push_back(static_cast<float>(-y * y));
  }
}

double Stereographic::usable_depth(const Vector3& ray) const {
  const double length = ray.norm();
  return ray.z() + length > 1e-6 * length ? ray.z() + length : nan;
}

Matrix3 Stereographic::choose_view(const CameraRig& rig, const std::vector<Eigen::Matrix3Xd>& rays, int /*reference*/,
                                   const RenderOptions& options) const {
  return smallest_view(rig, rays, options);
}

Projection::Limits Stereographic::view_limits(const std::vector<Eigen::Matrix3Xd>& rays, const Matrix3& view,
                                              const RenderOptions& options) const {
  const Limits limits = PlaneProjection::view_limits(rays, view, options);
  const double largest = std::max(limits.low.cwiseAbs().maxCoeff(), limits.high.cwiseAbs().maxCoeff());
  return {Vector2::Constant(-largest), Vector2::Constant(largest)};
}

Matrix3 StereographicDown::choose_view(const CameraRig& rig, const std::vector<Eigen::Matrix3Xd>& /*rays*/,
                                       int /*reference*/, const RenderOptions& /*options*/) const {
  return rig.view_toward(std::numbers::pi / 2);
}

}  // namespace autopanostitch
