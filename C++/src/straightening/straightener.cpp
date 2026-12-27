#include "autopanostitch/straightener.h"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <limits>

#include "utils/rotation.h"

namespace autopanostitch {

Straightener::Straightener(const StraighteningSettings& settings)
    : is_enabled_{settings.enabled}, up_angles_{settings.up_angles.value()}, max_rotation_{settings.max_rotation} {}

void Straightener::straighten(std::vector<Panorama>& panoramas, MessageLog& log) const {
  if (!is_enabled_) return;
  for (Panorama& panorama : panoramas) {
    if (panorama.is_planar()) continue;  // no rotation to straighten
    const Upright upright = find_upright(panorama.cameras);
    const double rotation = Rotation::angle(upright.rotation);
    const double up_angle = Rotation::degrees(std::acos(std::min(1.0, std::abs(upright.up.y()))));
    const char* action = "Applying";
    const char* reason = "";
    if (up_angle > up_angles_[0] && up_angle < up_angles_[2]) {
      action = "Skipping";  // "up" is nearly horizontal: tall or rotated on purpose
    } else if (up_angle > up_angles_[1] && rotation > max_rotation_) {
      action = "Skipping";
      reason = ", extreme distortion";
    }
    log.add("Connected Component {}: {} {} panorama straightening{} (rotation={:.1f}°, up-angle={:.1f}°)\n",
            panorama.number + 1, action, upright.sweep, reason, rotation, up_angle);
    if (action[0] == 'S') continue;
    for (Camera& camera : panorama.cameras) camera.rotation *= upright.rotation;
  }
}

Straightener::Upright Straightener::find_upright(const std::vector<Camera>& cameras) {
  // The rows of a rotation are the axes of the camera in world coordinates
  Matrix3 all_x = Matrix3::Zero();
  Matrix3 all_y = Matrix3::Zero();
  Vector3 mean_x = Vector3::Zero();
  Vector3 mean_y = Vector3::Zero();
  Vector3 forward = Vector3::Zero();
  for (const Camera& camera : cameras) {
    const Vector3 x = camera.rotation.row(0);
    const Vector3 y = camera.rotation.row(1);
    all_x += x * x.transpose();
    all_y += y * y.transpose();
    mean_x += x / static_cast<double>(cameras.size());
    mean_y += y / static_cast<double>(cameras.size());
    forward += camera.rotation.row(2).transpose();
  }
  const Eigen::SelfAdjointEigenSolver<Matrix3> spread_x{all_x};  // smallest value first
  const Eigen::SelfAdjointEigenSolver<Matrix3> spread_y{all_y};
  Upright result;
  result.up = spread_x.eigenvectors().col(0);  // the X-axes vary least in this direction
  // "Up" becomes the world Y-axis, so it must point the same way as the average camera Y-axis
  // (down in the images); the calculation above leaves its sign open
  const Vector3 average_y = mean_y.normalized();
  if (result.up.dot(average_y) < 0) result.up = -result.up;

  // Vertical sweep: the cameras pitch about their shared X-axis, so the X-axes barely vary
  // while the Y-axes fan out. "Up" is then set by noise; use the mean axes instead. Turning
  // sideways always spreads X at least as much as Y, so such panoramas never get here
  if (spread_x.eigenvalues()[1] < 0.1 * spread_y.eigenvalues()[1] && mean_y.norm() > 0.1 && mean_x.norm() > 0.1) {
    mean_x.normalize();
    const Vector3 up = average_y - average_y.dot(mean_x) * mean_x;
    if (up.norm() > 0.1) {
      result.up = up.normalized();
      forward = mean_x.cross(result.up);  // gives x = mean_x below
      result.sweep = "vertical";
    }
  }

  constexpr double eps = std::numeric_limits<double>::epsilon();
  Vector3 x = result.up.cross(forward);
  if (x.norm() < eps) {  // parallel: use another axis
    Eigen::Index smallest = 0;
    result.up.cwiseAbs().minCoeff(&smallest);
    x = result.up.cross(Vector3::Unit(smallest));
  }
  x.normalize();
  const Vector3 z = x.cross(result.up);
  if (z.allFinite() && z.norm() >= eps) result.rotation << x, result.up, z.normalized();
  return result;
}

}  // namespace autopanostitch
