#include "rendering/camera_rig.h"

#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>

namespace autopanostitch {
namespace {
constexpr double pi = std::numbers::pi;
}

CameraRig::CameraRig(std::vector<Camera> cameras, std::vector<ImageSize> sizes)
    : cameras_{std::move(cameras)}, sizes_{std::move(sizes)} {}

CameraRig::Rays CameraRig::image_rays(const Camera& camera, ImageSize size, int edge_points) {
  constexpr int columns = 48;
  constexpr int rows = 32;
  const double right = size.width - 1;
  const double bottom = size.height - 1;
  Eigen::Matrix3Xd pixels(3, columns * rows + 4 * edge_points);
  pixels.row(2).setOnes();
  Eigen::Index at = 0;
  for (int x = 0; x < columns; ++x)
    for (int y = 0; y < rows; ++y) pixels.col(at++).head<2>() << right * x / (columns - 1), bottom * y / (rows - 1);
  for (int k = 0; k < edge_points; ++k) {
    const double along = static_cast<double>(k) / (edge_points - 1);
    pixels.col(at++).head<2>() << right * along, 0;
    pixels.col(at++).head<2>() << right * along, bottom;
    pixels.col(at++).head<2>() << 0, bottom * along;
    pixels.col(at++).head<2>() << right, bottom * along;
  }
  return camera.rotation.transpose() * camera.intrinsics.inverse() * pixels;
}

std::vector<CameraRig::Rays> CameraRig::rays(int edge_points) const {
  std::vector<Rays> all;
  for (std::size_t k = 0; k < cameras_.size(); ++k) all.push_back(image_rays(cameras_[k], sizes_[k], edge_points));
  return all;
}

CameraRig::Bounds CameraRig::bounds(bool as_height) const {
  constexpr double inf = std::numeric_limits<double>::infinity();
  Bounds result{inf, -inf, inf, -inf};
  for (const Rays& part : rays()) {
    for (Eigen::Index k = 0; k < part.cols(); ++k) {
      const double azimuth = std::atan2(part(0, k), part(2, k));
      const double radius = std::hypot(part(0, k), part(2, k));
      const double elevation = as_height ? part(1, k) / radius : std::atan2(part(1, k), radius);
      result.azimuth_low = std::min(result.azimuth_low, azimuth);
      result.azimuth_high = std::max(result.azimuth_high, azimuth);
      result.low = std::min(result.low, elevation);
      result.high = std::max(result.high, elevation);
    }
  }
  return result;
}

CameraRig CameraRig::turned(const Matrix3& view) const {
  CameraRig result = *this;
  for (Camera& camera : result.cameras_) camera.rotation *= view.transpose();
  return result;
}

CameraRig CameraRig::with_seam_in_gap() const {
  constexpr int bins = 3600;  // of 0.1 degrees, the first one starts at -180 degrees
  constexpr double width = 2 * pi / bins;
  const auto modulo = [](double value, double divisor) { return value - std::floor(value / divisor) * divisor; };
  std::vector<char> is_covered(bins, 0);
  for (std::size_t k = 0; k < cameras_.size(); ++k) {
    // Azimuths of the image, measured from its optical axis
    const double axis = std::atan2(cameras_[k].rotation(2, 0), cameras_[k].rotation(2, 2));
    double low = std::numeric_limits<double>::infinity();
    double high = -low;
    const Rays all = image_rays(cameras_[k], sizes_[k], 0);
    for (Eigen::Index r = 0; r < all.cols(); ++r) {
      const double relative = modulo(std::atan2(all(0, r), all(2, r)) - axis + pi, 2 * pi) - pi;
      low = std::min(low, relative);
      high = std::max(high, relative);
    }
    const int first = static_cast<int>(std::floor((axis + low + pi) / width));
    const int last = static_cast<int>(std::floor((axis + high + pi) / width));
    for (int bin = first; bin <= last; ++bin) is_covered[static_cast<std::size_t>(((bin % bins) + bins) % bins)] = 1;
  }
  if (std::ranges::count(is_covered, 1) == bins || is_covered.front() == 0 || is_covered.back() == 0) return *this;

  // Widest run of empty bins; the first bin is covered, so no run continues at the start
  int best_first = 0;
  int best_last = -1;
  for (int bin = 0; bin < bins; ++bin) {
    if (is_covered[static_cast<std::size_t>(bin)] != 0) continue;
    const int first = bin;
    while (is_covered[static_cast<std::size_t>(bin)] == 0) ++bin;
    if (bin - 1 - first > best_last - best_first) {
      best_first = first;
      best_last = bin - 1;
    }
  }
  const double gap = (best_first + best_last) / 2.0 * width + width / 2 - pi;
  const double angle = pi - gap;  // moves the gap to 180 degrees
  Matrix3 view;
  view << std::cos(angle), 0, std::sin(angle), 0, 1, 0, -std::sin(angle), 0, std::cos(angle);
  return turned(view);
}

Matrix3 CameraRig::view_toward(std::optional<double> pitch) const {
  // The bounds must not wrap around at 180 degrees
  const CameraRig shifted = with_seam_in_gap();
  const Bounds range = shifted.bounds();
  const double t = (range.azimuth_low + range.azimuth_high) / 2;
  const double p = pitch.value_or((range.low + range.high) / 2);
  Matrix3 view;
  view << std::cos(t), 0, -std::sin(t),                                     //
      -std::sin(p) * std::sin(t), std::cos(p), -std::sin(p) * std::cos(t),  //
      std::cos(p) * std::sin(t), std::sin(p), std::cos(p) * std::cos(t);
  // Undo the turn through the first camera
  return view * shifted.cameras_.front().rotation.transpose() * cameras_.front().rotation;
}

double CameraRig::span() const {
  const Bounds range = with_seam_in_gap().bounds();
  return range.azimuth_high - range.azimuth_low;
}

Matrix3 CameraRig::centered_view(const Matrix3& fallback) const { return span() < pi ? view_toward() : fallback; }

bool CameraRig::exceeds_plane() const {
  if (span() < pi) return false;
  Vector3 axis = Vector3::Zero();
  for (const Camera& camera : cameras_) axis += camera.rotation.row(2).transpose();
  // An image is in front of the plane when all four corners are
  for (std::size_t k = 0; k < cameras_.size(); ++k) {
    const double right = sizes_[k].width - 1;
    const double bottom = sizes_[k].height - 1;
    for (const Vector3& corner :
         {Vector3{0, 0, 1}, Vector3{right, 0, 1}, Vector3{right, bottom, 1}, Vector3{0, bottom, 1}})
      if (axis.dot(cameras_[k].rotation.transpose() * cameras_[k].intrinsics.inverse() * corner) <= 0) return true;
  }
  return false;
}

}  // namespace autopanostitch
