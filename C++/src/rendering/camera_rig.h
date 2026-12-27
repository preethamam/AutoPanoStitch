#pragma once

#include <optional>
#include <vector>

#include "autopanostitch/camera.h"

namespace autopanostitch {

/// The cameras of a panorama and the directions that they see.
class CameraRig {
 public:
  using Rays = Eigen::Matrix3Xd;

  /// Azimuth range in radians, and the range of the elevation (or height).
  struct Bounds {
    double azimuth_low, azimuth_high;
    double low, high;
  };

  CameraRig(std::vector<Camera> cameras, std::vector<ImageSize> sizes);

  [[nodiscard]] const std::vector<Camera>& cameras() const noexcept { return cameras_; }
  [[nodiscard]] const std::vector<ImageSize>& sizes() const noexcept { return sizes_; }
  [[nodiscard]] bool is_planar() const noexcept { return cameras_.front().is_planar(); }

  /// World rays through a grid of each image, and through `edge_points` pixels of each edge.
  [[nodiscard]] std::vector<Rays> rays(int edge_points = 0) const;

  /// Bounds of all rays; the elevation is an angle, or with `as_height` the height on a
  /// cylinder of radius 1.
  [[nodiscard]] Bounds bounds(bool as_height = false) const;

  /// The rig in a turned world.
  [[nodiscard]] CameraRig turned(const Matrix3& view) const;

  /// Turned about the vertical axis so that the cut at 180 degrees lies in the widest gap
  /// between the images, not in an image.
  [[nodiscard]] CameraRig with_seam_in_gap() const;

  /// View toward the middle of all images, or with a given pitch in radians.
  [[nodiscard]] Matrix3 view_toward(std::optional<double> pitch = std::nullopt) const;

  /// Horizontal angle that all images cover, in radians.
  [[nodiscard]] double span() const;

  /// View toward the middle, or `fallback` if the images cover 180 degrees or more.
  [[nodiscard]] Matrix3 centered_view(const Matrix3& fallback) const;

  /// Whether some images cannot be shown on a plane.
  [[nodiscard]] bool exceeds_plane() const;

 private:
  [[nodiscard]] static Rays image_rays(const Camera& camera, ImageSize size, int edge_points);

  std::vector<Camera> cameras_;
  std::vector<ImageSize> sizes_;
};

}  // namespace autopanostitch
