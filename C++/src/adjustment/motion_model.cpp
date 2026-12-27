#include "adjustment/motion_model.h"

#include <Eigen/QR>
#include <algorithm>

namespace autopanostitch {

std::vector<std::unique_ptr<MotionModel>> MotionModel::simpler_than(const std::string& motion, bool with_translation) {
  std::vector<std::unique_ptr<MotionModel>> models;
  models.push_back(std::make_unique<ProjectiveMotion>());
  models.push_back(std::make_unique<AffineMotion>());
  models.push_back(std::make_unique<SimilarityMotion>());
  if (with_translation || motion == "translation") models.push_back(std::make_unique<TranslationMotion>());
  const auto first = std::ranges::find_if(models, [&](const auto& model) { return motion == model->setting(); });
  models.erase(models.begin(), first);
  return models;
}

Matrix3 MotionModel::unit(int row, int column) {
  Matrix3 matrix = Matrix3::Zero();
  matrix(row, column) = 1;
  return matrix;
}

MotionModel::Basis TranslationMotion::basis(double sigma, double size) const {
  return {{unit(0, 2), unit(1, 2)}, {sigma * size, sigma * size}};
}

std::optional<Matrix3> TranslationMotion::fit(const Eigen::Matrix2Xd& from, const Eigen::Matrix2Xd& to) const {
  Matrix3 matrix = Matrix3::Identity();
  matrix.topRightCorner<2, 1>() = (to - from).rowwise().mean();
  return matrix;
}

MotionModel::Basis SimilarityMotion::basis(double sigma, double size) const {
  return {{unit(0, 0) + unit(1, 1), unit(1, 0) - unit(0, 1), unit(0, 2), unit(1, 2)},
          {sigma, sigma, sigma * size, sigma * size}};
}

std::optional<Matrix3> SimilarityMotion::fit(const Eigen::Matrix2Xd& from, const Eigen::Matrix2Xd& to) const {
  // Closed solution around the centers of the points
  const Vector2 center_from = from.rowwise().mean();
  const Vector2 center_to = to.rowwise().mean();
  const Eigen::Matrix2Xd a = from.colwise() - center_from;
  const Eigen::Matrix2Xd b = to.colwise() - center_to;
  const double cosine = a.cwiseProduct(b).sum() / a.squaredNorm();
  const double sine = (a.row(0).dot(b.row(1)) - a.row(1).dot(b.row(0))) / a.squaredNorm();
  Matrix3 matrix = Matrix3::Identity();
  matrix.topLeftCorner<2, 2>() << cosine, -sine, sine, cosine;
  matrix.topRightCorner<2, 1>() = center_to - matrix.topLeftCorner<2, 2>() * center_from;
  return matrix;
}

MotionModel::Basis AffineMotion::basis(double sigma, double size) const {
  return {{unit(0, 0), unit(0, 1), unit(0, 2), unit(1, 0), unit(1, 1), unit(1, 2)},
          {sigma, sigma, sigma * size, sigma, sigma, sigma * size}};
}

std::optional<Matrix3> AffineMotion::fit(const Eigen::Matrix2Xd& from, const Eigen::Matrix2Xd& to) const {
  const Eigen::MatrixX3d points = from.colwise().homogeneous().transpose();
  Matrix3 matrix = Matrix3::Identity();
  matrix.topRows<2>() = points.colPivHouseholderQr().solve(to.transpose()).transpose();
  return matrix;
}

MotionModel::Basis ProjectiveMotion::basis(double sigma, double size) const {
  return {{unit(0, 0), unit(0, 1), unit(0, 2), unit(1, 0), unit(1, 1), unit(1, 2), unit(2, 0), unit(2, 1)},
          {sigma, sigma, sigma * size, sigma, sigma, sigma * size, sigma / size, sigma / size}};
}

}  // namespace autopanostitch
