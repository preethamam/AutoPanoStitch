#pragma once

#include "autopanostitch/matrix.h"

namespace autopanostitch {

/// Calculations with 3 x 3 rotations.
class Rotation {
 public:
  /// The rotation that is closest to a matrix.
  /// @param matrix Any 3-by-3 matrix.
  /// @return The rotation.
  [[nodiscard]] static Matrix3 nearest(const Matrix3& matrix);

  /// Rotation about a vector by its length in radians.
  /// @param vector Axis of the rotation, as long as the angle in radians.
  /// @return The rotation.
  [[nodiscard]] static Matrix3 from_vector(const Vector3& vector);

  /// Angle of a rotation in degrees.
  /// @param rotation The rotation.
  /// @return 0 ... 180 degrees.
  [[nodiscard]] static double angle(const Matrix3& rotation);

  /// Convert radians to degrees.
  /// @param radians Angle in radians.
  /// @return Angle in degrees.
  static constexpr double degrees(double radians) noexcept { return radians * 57.295779513082320877; }
  /// Convert degrees to radians.
  /// @param degrees Angle in degrees.
  /// @return Angle in radians.
  static constexpr double radians(double degrees) noexcept { return degrees / 57.295779513082320877; }
};

}  // namespace autopanostitch
