#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>

namespace autopanostitch {

/// 3-by-3 matrix: a rotation, a homography or the intrinsics of a camera.
using Matrix3 = Eigen::Matrix3d;
/// Direction in space, or a homogeneous point of an image.
using Vector3 = Eigen::Vector3d;
/// Point [x y] of an image or of the surface of a panorama.
using Vector2 = Eigen::Vector2d;

}  // namespace autopanostitch
