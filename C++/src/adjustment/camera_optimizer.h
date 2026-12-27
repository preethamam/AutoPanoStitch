#pragma once

#include <cstddef>
#include <vector>

#include "autopanostitch/bundle_adjuster.h"

namespace autopanostitch {

/// Levenberg-Marquardt adjustment of the rotation and the focal length of rotating cameras.
/// The errors are measured in pixels with a Huber cost, and the damping uses the expected
/// size of the parameters, as in the paper.
class CameraOptimizer {
 public:
  struct Report {
    double rmse = 0;  // pixels
    int iterations = 0;
  };

  /// Prepares the matches once for all calls of refine().
  CameraOptimizer(const std::vector<LinkedPoints>& links, const AdjustmentSettings& settings);

  /// Adjusts the cameras with is_active != 0. The rotation of the seed camera stays.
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
  struct State {
    std::vector<Matrix3> rotation;
    std::vector<double> focal;
  };
  struct Evaluation {
    double cost = 0;
    double rmse = 0;
    int behind = 0;
  };

  void add_direction(int observer, int source, const Eigen::Matrix2Xd& observed, const Eigen::Matrix2Xd& from,
                     const std::vector<Eigen::Index>& chosen);
  /// Cost of all active matches, and with `Derivatives` the normal equations.
  template <bool Derivatives>
  Evaluation evaluate(const State& state);
  template <bool Derivatives>
  void sum_up(const Direction& direction, const State& state, Sums& sums) const;
  /// Moves the cameras by the solution of the normal equations.
  void move(const State& from, const Eigen::VectorXd& step, State& to) const;

  double lambda_;
  double huber_;
  std::vector<Direction> directions_;
  std::vector<Points> points_;

  // Workspace of refine()
  std::vector<const Direction*> active_;
  std::vector<Sums> sums_;
  std::vector<int> first_parameter_;  // of each camera: three angles and f, or only f; -1: not adjusted
  std::vector<Vector2> centers_;
  int seed_ = 0;
  Eigen::MatrixXd normal_;
  Eigen::VectorXd gradient_;
};

}  // namespace autopanostitch
