#pragma once

#include <string>
#include <vector>

#include "autopanostitch/camera.h"

namespace autopanostitch {

/// The images that form one panorama, with their cameras.
struct Panorama {
  /// Number of the connected component, from 0.
  int number = 0;
  /// Indices into the image set.
  std::vector<int> images{};
  /// One camera per entry of `images`.
  std::vector<Camera> cameras{};
  /// Reference image, as an index into `images`.
  int reference = 0;

  /// @return Whether it is a flat scene.
  [[nodiscard]] bool is_planar() const noexcept { return !cameras.empty() && cameras.front().is_planar(); }

  /// The setting panorama.cameraMotion, or the detected motion for "auto".
  /// @param requested Value of the setting panorama.cameraMotion.
  /// @return Name of the motion, as it stands in the file names.
  [[nodiscard]] std::string motion(const std::string& requested) const {
    if (requested != "auto") return requested;
    return is_planar() ? cameras.front().flat_motion : "rotating";
  }
};

}  // namespace autopanostitch
