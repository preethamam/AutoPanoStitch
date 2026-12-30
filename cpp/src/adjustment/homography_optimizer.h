#pragma once

#include <vector>

#include "adjustment/motion_model.h"
#include "adjustment/normal_equations.h"
#include "autopanostitch/bundle_adjuster.h"

namespace autopanostitch {

/// Levenberg-Marquardt adjustment of the homographies of a flat scene.
class HomographyOptimizer {
 public:
  /// The adjusted homographies and how well they explain the matches.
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

  /// `model` must exist as long as the optimizer.
  /// @param model Flat motion of the images.
  /// @param settings Settings of the user; the needed values are copied.
  /// @param sparse_from Number of images from which on the normal equations are sparse.
  HomographyOptimizer(const MotionModel& model, const AdjustmentSettings& settings,
                      int sparse_from = NormalEquations::sparse_from);

  /// Adjust all images that are linked to the image `seed`; `to_seed` holds the start values.
  /// @param links Matched points of all linked pairs.
  /// @param sizes Size of each image.
  /// @param seed Image that stays as it is.
  /// @param to_seed Homography from each image to the seed image.
  /// @return The adjusted homographies, errors and number of steps.
  [[nodiscard]] Result refine(std::vector<LinkedPoints> links, const std::vector<ImageSize>& sizes, int seed,
                              std::vector<Matrix3> to_seed) const;

 private:
  static constexpr int most_parameters = 8;
  using Block = Eigen::Matrix<double, 2 * most_parameters, 2 * most_parameters>;
  using Gradient = Eigen::Matrix<double, 2 * most_parameters, 1>;

  /// Sums of the errors of all matches: with the Huber cost, and squared.
  struct Cost {
    double huber = 0;
    double squares = 0;
  };

  /// Errors of the matches with given homographies.
  /// @param to_seed Homography from each image to the seed image.
  /// @param links Matched points of all linked pairs.
  /// @return The two sums.
  [[nodiscard]] Cost cost_of(const std::vector<Matrix3>& to_seed, const std::vector<LinkedPoints>& links) const;
  /// Normal equations; `column` is the first parameter of each image, -1: fixed.
  /// @param to_seed Homography from each image to the seed image.
  /// @param links Matched points of all linked pairs.
  /// @param column First parameter of each image, -1: fixed.
  /// @param basis Directions in which the homographies can change.
  /// @param normal Gets the matrix of the equations.
  /// @param gradient Gets the right side.
  void linearize(const std::vector<Matrix3>& to_seed, const std::vector<LinkedPoints>& links,
                 const std::vector<int>& column, const MotionModel::Basis& basis, NormalEquations& normal,
                 Eigen::VectorXd& gradient) const;
  /// Take steps until the cost hardly falls any more. Returns their number.
  /// @param to_seed Start values; replaced by the adjusted homographies.
  /// @param links Matched points of all linked pairs.
  /// @param column First parameter of each image, -1: fixed.
  /// @param basis Directions in which the homographies can change.
  /// @return Number of steps.
  [[nodiscard]] int optimize(std::vector<Matrix3>& to_seed, const std::vector<LinkedPoints>& links,
                             const std::vector<int>& column, const MotionModel::Basis& basis) const;
  /// Seed first, then always the image with the most matches to the images before it.
  /// @param links Matched points of all linked pairs.
  /// @param image_count Number of images.
  /// @param seed First image.
  /// @return The images that are linked with the seed.
  [[nodiscard]] static std::vector<int> adding_order(const std::vector<LinkedPoints>& links, int image_count, int seed);
  /// The same homography with a 1 in the last place, unless there is a 0.
  /// @param matrix Homography with any scale.
  /// @return The scaled homography.
  [[nodiscard]] static Matrix3 normalized(const Matrix3& matrix);

  const MotionModel& model_;
  double huber_;
  double lambda_ = 1e-3;
  double max_matches_;
  int max_iterations_;
  int sparse_from_;
};

}  // namespace autopanostitch
