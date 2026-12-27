#pragma once

#include "autopanostitch/matrix.h"

namespace autopanostitch {

/// Calculations with 3 x 3 rotations.
class Rotation {
 public:
  /// The rotation that is closest to a matrix.
  [[nodiscard]] static Matrix3 nearest(const Matrix3& matrix);

  /// Rotation about a vector by its length in radians.
  [[nodiscard]] static Matrix3 from_vector(const Vector3& vector);

  /// Angle of a rotation in degrees.
  [[nodiscard]] static double angle(const Matrix3& rotation);

  static constexpr double degrees(double radians) noexcept { return radians * 57.295779513082320877; }
  static constexpr double radians(double degrees) noexcept { return degrees / 57.295779513082320877; }
};

}  // namespace autopanostitch
