#pragma once

#include <string>
#include <vector>

#include "autopanostitch/matrix.h"

namespace autopanostitch {

/// Height and width of an image in pixels.
struct ImageSize {
  int height = 0;
  int width = 0;

  bool operator==(const ImageSize&) const = default;
};

/// Position of one image in a panorama: a rotating camera, or an image of a flat scene.
class Camera {
 public:
  Camera() = default;
  /// Camera with a focal length in pixels and the principal point in the image center.
  Camera(double focal, ImageSize size, const Matrix3& rotation = Matrix3::Identity());

  /// Maps directions in the camera to pixels.
  Matrix3 intrinsics = Matrix3::Identity();
  /// From the world to the camera; x points right, y down and z forward.
  Matrix3 rotation = Matrix3::Identity();
  /// Flat scenes: homography from the image to the plane of the reference image.
  Matrix3 plane_homography = Matrix3::Identity();
  /// Flat scenes: "translation", "planar", "planarSkew" or "planarPerspective"; otherwise empty.
  std::string flat_motion;

  [[nodiscard]] double focal() const noexcept { return intrinsics(0, 0); }
  [[nodiscard]] double center_x() const noexcept { return intrinsics(0, 2); }
  [[nodiscard]] double center_y() const noexcept { return intrinsics(1, 2); }
  [[nodiscard]] bool is_planar() const noexcept { return !flat_motion.empty(); }

  /// Principal point of an image, the same as in the MATLAB version.
  [[nodiscard]] static Vector2 principal_point(ImageSize size) noexcept {
    return {size.width / 2.0 - 1, size.height / 2.0 - 1};
  }

  /// The same cameras for images of another size. `reference` is the image that defines the
  /// plane of a flat scene.
  [[nodiscard]] static std::vector<Camera> scaled(std::vector<Camera> cameras, int reference,
                                                  const std::vector<ImageSize>& from, const std::vector<ImageSize>& to);
};

}  // namespace autopanostitch
