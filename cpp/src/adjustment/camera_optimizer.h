#pragma once

#include <cstddef>
#include <optional>
#include <vector>

#include "adjustment/normal_equations.h"
#include "autopanostitch/bundle_adjuster.h"

namespace autopanostitch {

/// Levenberg-Marquardt adjustment of the rotation and the focal length of rotating cameras.
/// The errors are measured in pixels with a Huber cost, and the damping uses the expected
/// size of the parameters, as in the paper.
class CameraOptimizer {
 public:
  /// Error and number of steps of a call of refine().
  struct Report {
    double rmse = 0;  // pixels
    int iterations = 0;
  };

  /// Prepares the matches once for all calls of refine().
  /// @param links Matched points of all linked pairs.
  /// @param settings Settings of the user; the needed values are copied.
  /// @param sparse_from Number of cameras from which on the normal equations are sparse.
  CameraOptimizer(const std::vector<LinkedPoints>& links, const AdjustmentSettings& settings,
                  int sparse_from = NormalEquations::sparse_from);

  /// Adjusts the cameras with is_active != 0. The rotation of the seed camera stays.
  /// @param cameras Start values; replaced by the adjusted cameras.
  /// @param is_active One flag per camera.
  /// @param seed Camera that defines the world.
  /// @param max_iterations Largest number of steps.
  /// @return Remaining error and number of steps.
  Report refine(std::vector<Camera>& cameras, const std::vector<char>& is_active, int seed, int max_iterations);

 private:
  using Packet = Eigen::Array4d;  // four matches at the same time

  /// Matches of one link as seen from one of the two images.
  struct Direction {
    int observer = 0;  // camera in which the error is measured
    int source = 0;
    std::size_t first = 0;  // range of the packets
    std::size_t last = 0;
    int count = 0;
  };
  /// Four matches: the point in the observing image and its partner in the other one.
  struct Points {
    Packet observed_x, observed_y, source_x, source_y;
    Packet is_used;  // 1, or 0 for the entries that fill up the last packet
  };
  /// Sums over the matches of one direction.
  struct Sums {
    double cost = 0;
    double squares = 0;
    int behind = 0;  // points behind the observing camera
    Eigen::Matrix<double, 8, 8> normal;
    Eigen::Matrix<double, 8, 1> gradient;
  };
  /// The parameters of all cameras.
  struct State {
    std::vector<Matrix3> rotation;
    std::vector<double> focal;
  };
  /// Sums over all active matches.
  struct Evaluation {
    double cost = 0;
    double rmse = 0;
    int behind = 0;
  };

  /// Put the chosen matches of a link into packets.
  /// @param observer Image in which the error is measured.
  /// @param source Image with the other points.
  /// @param observed Points in the observer.
  /// @param from Their partners in the source.
  /// @param chosen Columns of the matches to use.
  void add_direction(int observer, int source, const Eigen::Matrix2Xd& observed, const Eigen::Matrix2Xd& from,
                     const std::vector<Eigen::Index>& chosen);
  /// Cost of all active matches, and with `Derivatives` the normal equations.
  /// @param state Rotations and focal lengths of all cameras.
  /// @return Cost, error and the number of points behind a camera.
  template <bool Derivatives>
  Evaluation evaluate(const State& state);
  /// Cost of one direction, and with `Derivatives` its part of the normal equations.
  /// @param direction Matches of a link as seen from one image.
  /// @param state Rotations and focal lengths of all cameras.
  /// @param sums Gets the results.
  template <bool Derivatives>
  void sum_up(const Direction& direction, const State& state, Sums& sums) const;
  /// Moves the cameras by the solution of the normal equations.
  /// @param from Parameters before the step.
  /// @param step Change of the parameters.
  /// @param to Gets the parameters after the step.
  void move(const State& from, const Eigen::VectorXd& step, State& to) const;

  double lambda_;
  double huber_;
  int sparse_from_;
  std::vector<Direction> directions_;
  std::vector<Points> points_;

  // Workspace of refine()
  std::vector<const Direction*> active_;
  std::vector<Sums> sums_;
  std::vector<BlockCholesky::Range> parameters_;  // of each camera: three angles and f, or only f
  std::vector<Vector2> centers_;
  int seed_ = 0;
  std::optional<NormalEquations> normal_;
  Eigen::VectorXd gradient_;
};

}  // namespace autopanostitch
