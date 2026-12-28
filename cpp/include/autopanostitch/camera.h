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
  /// @param focal Focal length in pixels.
  /// @param size Size of the image.
  /// @param rotation From the world to the camera.
  Camera(double focal, ImageSize size, const Matrix3& rotation = Matrix3::Identity());

  /// Maps directions in the camera to pixels.
  Matrix3 intrinsics = Matrix3::Identity();
  /// From the world to the camera; x points right, y down and z forward.
  Matrix3 rotation = Matrix3::Identity();
  /// Flat scenes: homography from the image to the plane of the reference image.
  Matrix3 plane_homography = Matrix3::Identity();
  /// Flat scenes: "translation", "planar", "planarSkew" or "planarPerspective"; otherwise empty.
  std::string flat_motion;

  /// @return Focal length in pixels.
  [[nodiscard]] double focal() const noexcept { return intrinsics(0, 0); }
  /// @return Column of the principal point in pixels.
  [[nodiscard]] double center_x() const noexcept { return intrinsics(0, 2); }
  /// @return Row of the principal point in pixels.
  [[nodiscard]] double center_y() const noexcept { return intrinsics(1, 2); }
  /// @return Whether the image belongs to a flat scene.
  [[nodiscard]] bool is_planar() const noexcept { return !flat_motion.empty(); }

  /// Principal point of an image, the same as in the MATLAB version.
  /// @param size Size of the image.
  /// @return Column and row, counted from 0.
  [[nodiscard]] static Vector2 principal_point(ImageSize size) noexcept {
    return {size.width / 2.0 - 1, size.height / 2.0 - 1};
  }

  /// The same cameras for images of another size. `reference` is the image that defines the
  /// plane of a flat scene.
  /// @param cameras Cameras of one panorama.
  /// @param reference Position of the reference image in `cameras`.
  /// @param from Image sizes that the cameras belong to.
  /// @param to Wanted image sizes, in the same order.
  /// @return The cameras for the images of the new sizes.
  [[nodiscard]] static std::vector<Camera> scaled(std::vector<Camera> cameras, int reference,
                                                  const std::vector<ImageSize>& from, const std::vector<ImageSize>& to);
};

}  // namespace autopanostitch
