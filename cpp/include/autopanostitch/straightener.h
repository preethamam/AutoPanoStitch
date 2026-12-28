#pragma once

#include <vector>

#include "autopanostitch/message_log.h"
#include "autopanostitch/panorama.h"
#include "autopanostitch/settings.h"

namespace autopanostitch {

/// Turns the cameras of a panorama so that its horizon is level.
class Straightener {
 public:
  /// @param settings Limits of the tilt and the rotation.
  explicit Straightener(const StraighteningSettings& settings);

  /// Flat scenes and views that are tilted on purpose stay as they are.
  /// @param panoramas Panoramas of an image set; their cameras are turned.
  /// @param log Gets what was done with each one.
  void straighten(std::vector<Panorama>& panoramas, MessageLog& log) const;

 private:
  /// The rotation that levels the cameras.
  struct Upright {
    Matrix3 rotation = Matrix3::Identity();
    Vector3 up;  ///< vertical direction of the scene, as the cameras show it
    const char* sweep = "horizontal";  ///< "vertical" if the camera was turned up and down
  };

  /// The vertical direction is the one in which the X-axes of the cameras vary least, as in the paper. In vertical
  /// sweeps the mean axes decide instead.
  /// @param cameras Cameras of one panorama.
  /// @return Rotation, vertical direction and kind of sweep.
  [[nodiscard]] static Upright find_upright(const std::vector<Camera>& cameras);

  bool is_enabled_;
  std::vector<double> up_angles_;
  double max_rotation_;
};

}  // namespace autopanostitch
