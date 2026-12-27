#include "autopanostitch/camera.h"

#include <Eigen/LU>

namespace autopanostitch {

Camera::Camera(double focal, ImageSize size, const Matrix3& turn) : rotation{turn} {
  const Vector2 center = principal_point(size);
  intrinsics << focal, 0, center.x(), 0, focal, center.y(), 0, 0, 1;
}

std::vector<Camera> Camera::scaled(std::vector<Camera> cameras, int reference, const std::vector<ImageSize>& from,
                                   const std::vector<ImageSize>& to) {
  const auto scaling = [&](std::size_t k) {
    const double x = static_cast<double>(to[k].width) / from[k].width;
    const double y = static_cast<double>(to[k].height) / from[k].height;
    Matrix3 matrix;  // the first pixel reaches from -0.5 to 0.5
    matrix << x, 0, 0.5 * (x - 1), 0, y, 0.5 * (y - 1), 0, 0, 1;
    return matrix;
  };
  const Matrix3 plane = scaling(static_cast<std::size_t>(reference));
  for (std::size_t k = 0; k < cameras.size(); ++k) {
    cameras[k].intrinsics = scaling(k) * cameras[k].intrinsics;
    if (cameras[k].is_planar())
      cameras[k].plane_homography = plane * cameras[k].plane_homography * scaling(k).inverse();
  }
  return cameras;
}

}  // namespace autopanostitch
