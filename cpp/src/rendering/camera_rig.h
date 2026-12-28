#pragma once

#include <optional>
#include <vector>

#include "autopanostitch/camera.h"

namespace autopanostitch {

/// The cameras of a panorama and the directions that they see.
class CameraRig {
 public:
  /// One direction per column.
  using Rays = Eigen::Matrix3Xd;

  /// Azimuth range in radians, and the range of the elevation (or height).
  struct Bounds {
    double azimuth_low, azimuth_high;
    double low, high;
  };

  /// One camera and one size per image.
  /// @param cameras Cameras of the images.
  /// @param sizes Sizes of the images.
  CameraRig(std::vector<Camera> cameras, std::vector<ImageSize> sizes);

  /// @return The cameras in the order of the images.
  [[nodiscard]] const std::vector<Camera>& cameras() const noexcept { return cameras_; }
  /// @return The sizes of the images.
  [[nodiscard]] const std::vector<ImageSize>& sizes() const noexcept { return sizes_; }
  /// @return Whether it is a flat scene.
  [[nodiscard]] bool is_planar() const noexcept { return cameras_.front().is_planar(); }

  /// World rays through a grid of each image, and through `edge_points` pixels of each edge.
  /// @param edge_points Number of additional points on each edge.
  /// @return The rays of each image.
  [[nodiscard]] std::vector<Rays> rays(int edge_points = 0) const;

  /// Bounds of all rays; the elevation is an angle, or with `as_height` the height on a
  /// cylinder of radius 1.
  /// @param as_height Kind of the second range.
  /// @return Both ranges.
  [[nodiscard]] Bounds bounds(bool as_height = false) const;

  /// The rig in a turned world.
  /// @param view Rotation from the old world to the new one.
  /// @return The turned cameras with the same sizes.
  [[nodiscard]] CameraRig turned(const Matrix3& view) const;

  /// Turned about the vertical axis so that the cut at 180 degrees lies in the widest gap between the images, not in an
  /// image.
  /// @return The turned rig.
  [[nodiscard]] CameraRig with_seam_in_gap() const;

  /// View toward the middle of all images, or with a given pitch in radians.
  /// @param pitch Angle above (negative) or below the horizon; empty: that of the images.
  /// @return Rotation from the world to the view.
  [[nodiscard]] Matrix3 view_toward(std::optional<double> pitch = std::nullopt) const;

  /// @return Horizontal angle that all images cover, in radians.
  [[nodiscard]] double span() const;

  /// View toward the middle, or `fallback` if the images cover 180 degrees or more.
  /// @param fallback View for wide panoramas.
  /// @return Rotation from the world to the view.
  [[nodiscard]] Matrix3 centered_view(const Matrix3& fallback) const;

  /// @return Whether some images cannot be shown on a plane.
  [[nodiscard]] bool exceeds_plane() const;

 private:
  /// World rays through a grid of 48 x 32 pixels and through the edges of one image.
  /// @param camera Camera of the image.
  /// @param size Size of the image.
  /// @param edge_points Number of additional points on each edge.
  /// @return The rays; the last ones belong to the edges.
  [[nodiscard]] static Rays image_rays(const Camera& camera, ImageSize size, int edge_points);

  std::vector<Camera> cameras_;
  std::vector<ImageSize> sizes_;
};

}  // namespace autopanostitch
