#include "utils/rotation.h"

#include <Eigen/LU>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>

namespace autopanostitch {

Matrix3 Rotation::nearest(const Matrix3& matrix) {
  const Eigen::JacobiSVD<Matrix3> svd{matrix, Eigen::ComputeFullU | Eigen::ComputeFullV};
  const double sign = (svd.matrixU() * svd.matrixV().transpose()).determinant() < 0 ? -1 : 1;
  return svd.matrixU() * Vector3{1, 1, sign}.asDiagonal() * svd.matrixV().transpose();
}

Matrix3 Rotation::from_vector(const Vector3& vector) {
  const double angle = vector.norm();
  Matrix3 cross;
  cross << 0, -vector.z(), vector.y(), vector.z(), 0, -vector.x(), -vector.y(), vector.x(), 0;
  if (angle < 1e-12) return nearest(Matrix3::Identity() + cross);
  cross /= angle;
  return Matrix3::Identity() + std::sin(angle) * cross + (1 - std::cos(angle)) * cross * cross;
}

double Rotation::angle(const Matrix3& rotation) {
  return degrees(std::acos(std::clamp((rotation.trace() - 1) / 2, -1.0, 1.0)));
}

}  // namespace autopanostitch
