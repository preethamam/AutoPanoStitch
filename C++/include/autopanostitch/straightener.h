#pragma once

#include <vector>

#include "autopanostitch/message_log.h"
#include "autopanostitch/panorama.h"
#include "autopanostitch/settings.h"

namespace autopanostitch {

/// Turns the cameras of a panorama so that its horizon is level.
class Straightener {
 public:
  explicit Straightener(const StraighteningSettings& settings);

  /// Flat scenes and views that are tilted on purpose stay as they are.
  void straighten(std::vector<Panorama>& panoramas, MessageLog& log) const;

 private:
  struct Upright {
    Matrix3 rotation = Matrix3::Identity();
    Vector3 up;
    const char* sweep = "horizontal";
  };

  [[nodiscard]] static Upright find_upright(const std::vector<Camera>& cameras);

  bool is_enabled_;
  std::vector<double> up_angles_;
  double max_rotation_;
};

}  // namespace autopanostitch
