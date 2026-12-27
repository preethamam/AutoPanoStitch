#pragma once

#include <vector>

#include "adjustment/motion_model.h"
#include "autopanostitch/bundle_adjuster.h"

namespace autopanostitch {

/// Levenberg-Marquardt adjustment of the homographies of a flat scene.
class HomographyOptimizer {
 public:
  struct Result {
    /// Homography from each image to the seed image.
    std::vector<Matrix3> to_seed;
    double cost = 0;
    double rmse_start = 0;  // pixels
    double rmse = 0;
    int iterations = 0;
    int observations = 0;
    int images = 1;  // that are linked to the seed
  };

  HomographyOptimizer(const MotionModel& model, const AdjustmentSettings& settings);

  [[nodiscard]] Result refine(std::vector<LinkedPoints> links, const std::vector<ImageSize>& sizes, int seed,
                              std::vector<Matrix3> to_seed) const;

 private:
  static constexpr int most_parameters = 8;
  using Block = Eigen::Matrix<double, 2 * most_parameters, 2 * most_parameters>;
  using Gradient = Eigen::Matrix<double, 2 * most_parameters, 1>;

  struct Cost {
    double huber = 0;
    double squares = 0;
  };

  [[nodiscard]] Cost cost_of(const std::vector<Matrix3>& to_seed, const std::vector<LinkedPoints>& links) const;
  /// Normal equations; `column` is the first parameter of each image, -1: fixed.
  void linearize(const std::vector<Matrix3>& to_seed, const std::vector<LinkedPoints>& links,
                 const std::vector<int>& column, const MotionModel::Basis& basis, Eigen::MatrixXd& normal,
                 Eigen::VectorXd& gradient) const;
  [[nodiscard]] int optimize(std::vector<Matrix3>& to_seed, const std::vector<LinkedPoints>& links,
                             const std::vector<int>& column, const MotionModel::Basis& basis) const;
  /// Seed first, then always the image with the most matches to the images before it.
  [[nodiscard]] static std::vector<int> adding_order(const std::vector<LinkedPoints>& links, int image_count, int seed);
  [[nodiscard]] static Matrix3 normalized(const Matrix3& matrix);

  const MotionModel& model_;
  double huber_;
  double lambda_ = 1e-3;
  double max_matches_;
  int max_iterations_;
};

}  // namespace autopanostitch
