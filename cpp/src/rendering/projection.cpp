#include "autopanostitch/projection.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

#include "rendering/camera_rig.h"
#include "rendering/disk_projections.h"
#include "rendering/plane_projections.h"
#include "rendering/turn_projections.h"
#include "utils/rotation.h"

namespace autopanostitch {

Canvas Projection::create_canvas(const CameraRig& rig, int reference, const RenderOptions& options,
                                 MessageLog& log) const {
  Layout layout = arrange(rig, reference, options, log);
  if (is_transposed()) {
    std::swap(layout.limits.low.x(), layout.limits.low.y());
    std::swap(layout.limits.high.x(), layout.limits.high.y());
  }
  const Vector2 pixels = options.resolution * (layout.limits.high - layout.limits.low);
  Canvas canvas;
  canvas.projection = shared_from_this();
  canvas.size = {std::max(1, static_cast<int>(std::ceil(pixels.y()))),
                 std::max(1, static_cast<int>(std::ceil(pixels.x())))};
  canvas.origin = layout.limits.low;
  canvas.scale = Vector2::Constant(options.resolution);
  canvas.image_sizes = rig.sizes();
  canvas.period = layout.period;
  canvas.edge_pad = layout.edge_pad;
  for (const Camera& camera : layout.cameras)
    canvas.to_image.push_back(camera.intrinsics * camera.rotation * layout.view.transpose());
  return canvas;
}

void Projection::center_frame(Matrix3& /*to_image*/, Vector2& /*origin*/, ImageSize /*size*/) const {}

const std::vector<std::string>& Projection::names() {
  static const std::vector<std::string> names{"planar",
                                              "cylindrical",
                                              "spherical",
                                              "equirectangular",
                                              "stereographic",
                                              "mercator",
                                              "vedutismo",
                                              "fisheye",
                                              "orthographic",
                                              "transverseCylindrical",
                                              "transverseSpherical",
                                              "transverseMercator",
                                              "transverseVedutismo",
                                              "circularFisheye",
                                              "stereographicDown",
                                              "littlePlanet",
                                              "cubeFace",
                                              "fullSphere"};
  return names;
}

std::shared_ptr<const Projection> Projection::create(const std::string& name) {
  if (name == "planar" || name == "cubeFace") return std::make_shared<Planar>();
  if (name == "cylindrical") return std::make_shared<Cylindrical>(false);
  if (name == "transverseCylindrical") return std::make_shared<Cylindrical>(true);
  if (name == "spherical" || name == "equirectangular" || name == "fullSphere")
    return std::make_shared<Spherical>(false);
  if (name == "transverseSpherical") return std::make_shared<Spherical>(true);
  if (name == "mercator") return std::make_shared<Mercator>(false);
  if (name == "transverseMercator") return std::make_shared<Mercator>(true);
  if (name == "vedutismo") return std::make_shared<Vedutismo>(false);
  if (name == "transverseVedutismo") return std::make_shared<Vedutismo>(true);
  if (name == "stereographic") return std::make_shared<Stereographic>();
  if (name == "stereographicDown" || name == "littlePlanet") return std::make_shared<StereographicDown>();
  if (name == "fisheye" || name == "circularFisheye") return std::make_shared<Fisheye>();
  if (name == "orthographic") return std::make_shared<Orthographic>();
  throw std::invalid_argument("Unknown projection: " + name);
}

std::shared_ptr<const Projection> Projection::create_flat() { return std::make_shared<FlatScan>(); }

std::shared_ptr<const Projection> Projection::choose(const CameraRig& rig, MessageLog& log) {
  constexpr double limit = std::numbers::pi / 4;  // a plane or a cylinder stretches 2 times there
  const CameraRig::Bounds range = rig.with_seam_in_gap().bounds();
  std::string name = std::max(std::abs(range.low), std::abs(range.high)) <= limit ? "cylindrical" : "spherical";
  if (range.azimuth_high - range.azimuth_low < std::numbers::pi) {
    const Matrix3 view = rig.centered_view(Matrix3::Identity());
    bool fits = true;  // within 45 degrees of the view direction
    for (const Eigen::Matrix3Xd& rays : rig.rays()) {
      const Eigen::Matrix3Xd seen = view * rays;
      fits = fits && (seen.topRows<2>().cwiseAbs().colwise().maxCoeff().array() <= seen.row(2).array()).all();
    }
    if (fits) name = "planar";
  }
  log.add("Automatic projection: {} (the images cover {:.0f} x {:.0f} deg)\n", name,
          Rotation::degrees(range.azimuth_high - range.azimuth_low), Rotation::degrees(range.high - range.low));
  return create(name);
}

Projection::Limits Projection::surface_limits(const CameraRig& rig, const Matrix3& view, const Vector2& largest,
                                              const char* hidden_part, MessageLog& log) const {
  constexpr int edge_points = 512;
  Limits limits{Vector2::Constant(std::numeric_limits<double>::infinity()),
                Vector2::Constant(-std::numeric_limits<double>::infinity())};
  double shown = 0;
  double total = 0;
  for (const Eigen::Matrix3Xd& rays : rig.rays(edge_points)) {
    for (Eigen::Index k = 0; k < rays.cols(); ++k) {
      const Vector2 at = to_surface(view * rays.col(k));
      ++total;
      if (std::abs(at.x()) <= largest.x() && std::abs(at.y()) <= largest.y()) ++shown;
      if (!at.allFinite()) continue;
      // An image that crosses a limit reaches the edge of the canvas
      const Vector2 cut = at.cwiseMax(-largest).cwiseMin(largest);
      limits.low = limits.low.cwiseMin(cut);
      limits.high = limits.high.cwiseMax(cut);
    }
  }
  if (shown / total < 0.99) warn_hidden(hidden_part, log);
  if (!(limits.low.array() < limits.high.array()).all()) return {-largest, largest};  // nothing visible
  return limits;
}

void Projection::warn_hidden(const std::string& hidden_part, MessageLog& log) const {
  log.warn("The {} projection does not show parts of the images ({}).", name_, hidden_part);
}

}  // namespace autopanostitch
