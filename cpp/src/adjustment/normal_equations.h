#pragma once

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <array>
#include <optional>
#include <vector>

#include "utils/block_cholesky.h"

namespace autopanostitch {

/// Linear equations of the bundle adjustment.
///
/// Only linked images share entries, so the matrix of a large panorama consists almost only of
/// zeros. It is stored and solved as a full matrix, which is exact and fast for few images, or as
/// a sparse one.
class NormalEquations {
 public:
  /// Number of images from which on the matrix is sparse.
  static constexpr int sparse_from = 100;

  /// Reserves the memory.
  /// @param images Parameters of each image.
  /// @param links The two images of each link.
  /// @param is_sparse Whether only the blocks of linked images are stored.
  NormalEquations(std::vector<BlockCholesky::Range> images, const std::vector<std::array<int, 2>>& links,
                  bool is_sparse);

  /// Sets all entries to zero.
  void set_zero();
  /// Adds the block of two images. Both (a, b) and (b, a) are needed.
  /// @param a Image of the rows.
  /// @param b Image of the columns.
  /// @param block One row and column per parameter of the images.
  void add(int a, int b, const Eigen::Ref<const Eigen::MatrixXd>& block);
  /// Finds the step of the Levenberg-Marquardt method.
  /// @param damping Values that are added to the diagonal.
  /// @param gradient Gradient of the cost.
  /// @param step Gets the change of the parameters.
  /// @return False if the damped matrix is not positive definite.
  [[nodiscard]] bool solve(const Eigen::VectorXd& damping, const Eigen::VectorXd& gradient, Eigen::VectorXd& step);

 private:
  std::vector<BlockCholesky::Range> images_;
  std::optional<BlockCholesky> sparse_;  // empty: full matrix
  Eigen::MatrixXd normal_;
  Eigen::MatrixXd system_;
  Eigen::LLT<Eigen::MatrixXd> solver_;
};

}  // namespace autopanostitch
