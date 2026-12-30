#include "adjustment/camera_optimizer.h"

#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <numeric>

#include "utils/rotation.h"

namespace autopanostitch {

CameraOptimizer::CameraOptimizer(const std::vector<LinkedPoints>& links, const AdjustmentSettings& settings,
                                 int sparse_from)
    : lambda_{settings.lambda}, huber_{settings.huber_sigma}, sparse_from_{sparse_from} {
  const double most = settings.max_matches;
  std::vector<Eigen::Index> chosen;
  std::vector<std::vector<Eigen::Index>> all;
  for (const LinkedPoints& link : links) {
    chosen.clear();
    if (link.count() > most) {  // spread out over the list, the same in every run
      const int kept = std::max(1, static_cast<int>(most));
      for (int k = 0; k < kept; ++k)
        chosen.push_back(static_cast<Eigen::Index>(
            std::floor(kept == 1 ? link.count() - 1 : k * (link.count() - 1.0) / (kept - 1) + 0.5)));
      chosen.erase(std::ranges::unique(chosen).begin(), chosen.end());
    } else {
      chosen.resize(static_cast<std::size_t>(link.count()));
      std::iota(chosen.begin(), chosen.end(), Eigen::Index{0});
    }
    add_direction(link.i, link.j, link.points_i, link.points_j, chosen);
    all.push_back(chosen);
  }
  if (settings.one_direction) return;
  for (std::size_t k = 0; k < links.size(); ++k)
    add_direction(links[k].j, links[k].i, links[k].points_j, links[k].points_i, all[k]);
}

void CameraOptimizer::add_direction(int observer, int source, const Eigen::Matrix2Xd& observed,
                                    const Eigen::Matrix2Xd& from, const std::vector<Eigen::Index>& chosen) {
  Direction direction{observer, source, points_.size(), 0, static_cast<int>(chosen.size())};
  for (std::size_t k = 0; k < chosen.size(); k += 4) {
    Points& packet = points_.emplace_back();
    for (std::size_t n = 0; n < 4; ++n) {
      const Eigen::Index at = chosen[std::min(k + n, chosen.size() - 1)];
      const auto to = static_cast<Eigen::Index>(n);
      packet.observed_x[to] = observed(0, at);
      packet.observed_y[to] = observed(1, at);
      packet.source_x[to] = from(0, at);
      packet.source_y[to] = from(1, at);
      packet.is_used[to] = k + n < chosen.size() ? 1 : 0;
    }
  }
  direction.last = points_.size();
  directions_.push_back(direction);
}

template <bool Derivatives>
void CameraOptimizer::sum_up(const Direction& direction, const State& state, Sums& sums) const {
  const auto o = static_cast<std::size_t>(direction.observer);
  const auto s = static_cast<std::size_t>(direction.source);
  const double fo = state.focal[o];
  const double fs = state.focal[s];
  const Matrix3 turn = state.rotation[o] * state.rotation[s].transpose();
  Matrix3 to_ray = turn;  // from pixels of the source to rays of the observer
  to_ray.leftCols<2>() /= fs;
  to_ray.col(2) -= to_ray.leftCols<2>() * centers_[s];

  constexpr int columns = 6;  // five derivatives and the residual
  std::array<Packet, columns*(columns + 1) / 2 - 1> products;
  products.fill(Packet::Zero());
  Packet cost = Packet::Zero();
  Packet squares = Packet::Zero();
  Packet behind = Packet::Zero();
  for (std::size_t p = direction.first; p < direction.last; ++p) {
    const Points& points = points_[p];
    // Ray in the observing camera, divided by its depth: [x y 1]
    const Packet depth = to_ray(2, 0) * points.source_x + to_ray(2, 1) * points.source_y + to_ray(2, 2);
    const Packet inverse = depth.inverse();
    const Packet x = (to_ray(0, 0) * points.source_x + to_ray(0, 1) * points.source_y + to_ray(0, 2)) * inverse;
    const Packet y = (to_ray(1, 0) * points.source_x + to_ray(1, 1) * points.source_y + to_ray(1, 2)) * inverse;
    const Packet error_x = points.observed_x - (fo * x + centers_[o].x());
    const Packet error_y = points.observed_y - (fo * y + centers_[o].y());
    const Packet square = error_x * error_x + error_y * error_y;
    const Packet error = square.sqrt();
    cost += (error >= huber_).select(2 * huber_ * error - huber_ * huber_, square) * points.is_used;
    squares += square * points.is_used;
    behind += (depth <= 0).select(points.is_used, 0.0);
    if constexpr (Derivatives) {
      // Five derivatives per match give all eight parameters of a direction:
      //   0-2: rotation of the observer, divided by -fo
      //   3:   focal length of the observer, divided by -1
      //   4:   focal length of the source, divided by -fo / fs
      // A turn e of the source moves the ray q by -(turn * e) x q, so its derivatives are
      // the columns 0-2 times fo * turn
      const Packet weight = (error >= huber_).select(huber_ / error, 1.0) * points.is_used;
      const std::array<Packet, columns> jx{-x * y, 1 + x * x, -y, x, (turn(0, 2) - x * turn(2, 2)) * inverse, error_x};
      const std::array<Packet, columns> jy{-1 - y * y, x * y, x, y, (turn(1, 2) - y * turn(2, 2)) * inverse, error_y};
      std::size_t k = 0;
      for (std::size_t c = 0; c < columns; ++c) {
        const Packet wx = weight * jx[c];
        const Packet wy = weight * jy[c];
        for (std::size_t r = 0; r <= c && k < products.size(); ++r, ++k) products[k] += wx * jx[r] + wy * jy[r];
      }
    }
  }
  sums.cost = cost.sum();
  sums.squares = squares.sum();
  sums.behind = static_cast<int>(behind.sum());
  if constexpr (Derivatives) {
    Eigen::Matrix<double, 5, 5> normal;
    Eigen::Matrix<double, 5, 1> gradient;
    std::size_t k = 0;
    for (int c = 0; c < columns - 1; ++c)
      for (int r = 0; r <= c; ++r, ++k) normal(r, c) = normal(c, r) = products[k].sum();
    for (int r = 0; r < columns - 1; ++r, ++k) gradient[r] = products[k].sum();
    // Parameters: rotation and f of the observer, rotation and f of the source
    Eigen::Matrix<double, 5, 8> chain = Eigen::Matrix<double, 5, 8>::Zero();
    chain.block<3, 3>(0, 0) = -fo * Matrix3::Identity();
    chain(3, 3) = -1;
    chain.block<3, 3>(0, 4) = fo * turn;
    chain(4, 7) = -fo / fs;
    sums.normal.noalias() = chain.transpose() * normal * chain;
    sums.gradient.noalias() = chain.transpose() * gradient;
  }
}

template <bool Derivatives>
CameraOptimizer::Evaluation CameraOptimizer::evaluate(const State& state) {
  constexpr std::size_t grain = 8;  // directions with up to 500 matches take about 5 microseconds
  tbb::parallel_for(tbb::blocked_range<std::size_t>(0, active_.size(), grain), [&](const auto& part) {
    for (std::size_t k = part.begin(); k < part.end(); ++k) sum_up<Derivatives>(*active_[k], state, sums_[k]);
  });
  // Added in a fixed order: the same result with any number of threads
  Evaluation result;
  double squares = 0;
  double count = 0;
  if constexpr (Derivatives) {
    normal_->set_zero();
    gradient_.setZero();
  }
  for (std::size_t k = 0; k < active_.size(); ++k) {
    const Sums& sums = sums_[k];
    result.cost += sums.cost;
    result.behind += sums.behind;
    squares += sums.squares;
    count += active_[k]->count;
    if constexpr (Derivatives) {
      const std::array<int, 2> camera{active_[k]->observer, active_[k]->source};
      for (int a = 0; a < 2; ++a) {
        const int fixed_a = camera[static_cast<std::size_t>(a)] == seed_ ? 3 : 0;  // the seed has only f
        const int at_a = parameters_[static_cast<std::size_t>(camera[static_cast<std::size_t>(a)])].first;
        gradient_.segment(at_a, 4 - fixed_a) += sums.gradient.segment(4 * a + fixed_a, 4 - fixed_a);
        for (int b = 0; b < 2; ++b) {
          const int fixed_b = camera[static_cast<std::size_t>(b)] == seed_ ? 3 : 0;
          normal_->add(camera[static_cast<std::size_t>(a)], camera[static_cast<std::size_t>(b)],
                       sums.normal.block(4 * a + fixed_a, 4 * b + fixed_b, 4 - fixed_a, 4 - fixed_b));
        }
      }
    }
  }
  result.rmse = std::sqrt(squares / (2 * count));
  return result;
}

void CameraOptimizer::move(const State& from, const Eigen::VectorXd& step, State& to) const {
  for (std::size_t c = 0; c < from.focal.size(); ++c) {
    int at = parameters_[c].first;
    to.rotation[c] = from.rotation[c];
    to.focal[c] = from.focal[c];
    if (at < 0) continue;
    if (static_cast<int>(c) != seed_) {
      to.rotation[c] = Rotation::from_vector(step.segment<3>(at)) * from.rotation[c];
      at += 3;
    }
    to.focal[c] = std::max(from.focal[c] + step[at], 1.0);
  }
}

CameraOptimizer::Report CameraOptimizer::refine(std::vector<Camera>& cameras, const std::vector<char>& is_active,
                                                int seed, int max_iterations) {
  constexpr double tolerance = 1e-3;  // smallest relative decrease of the cost
  Report report;
  active_.clear();
  for (const Direction& direction : directions_)
    if (is_active[static_cast<std::size_t>(direction.observer)] != 0 &&
        is_active[static_cast<std::size_t>(direction.source)] != 0)
      active_.push_back(&direction);
  if (active_.empty()) return report;
  sums_.resize(active_.size());
  seed_ = seed;

  State state;
  centers_.clear();
  parameters_.assign(cameras.size(), {});
  int parameters = 0;
  double focal_sum = 0;
  int active_cameras = 0;
  for (std::size_t c = 0; c < cameras.size(); ++c) {
    state.rotation.push_back(cameras[c].rotation);
    state.focal.push_back(cameras[c].focal());
    centers_.emplace_back(cameras[c].center_x(), cameras[c].center_y());
    if (is_active[c] == 0) continue;
    parameters_[c] = {.first = parameters, .width = static_cast<int>(c) == seed ? 1 : 4};
    parameters += parameters_[c].width;
    focal_sum += cameras[c].focal();
    ++active_cameras;
  }
  // Expected size of the parameters, as in the paper: pi / 16 and a tenth of the mean f
  const double focal_sigma = focal_sum / active_cameras / 10;
  Eigen::VectorXd damping = Eigen::VectorXd::Constant(parameters, 256 / (std::numbers::pi * std::numbers::pi));
  for (std::size_t c = 0; c < cameras.size(); ++c)
    if (parameters_[c].first >= 0)
      damping[parameters_[c].first + parameters_[c].width - 1] = 1 / (focal_sigma * focal_sigma);
  std::vector<std::array<int, 2>> links;
  for (const Direction* direction : active_) links.push_back({direction->observer, direction->source});
  normal_.emplace(parameters_, links, active_cameras >= sparse_from_);
  gradient_.resize(parameters);

  State trial = state;
  Eigen::VectorXd step;
  double lambda = lambda_;
  Evaluation current = evaluate<true>(state);
  report.rmse = current.rmse;
  for (report.iterations = 1;; ++report.iterations) {
    bool is_accepted = false;
    Evaluation next;
    if (normal_->solve(lambda * damping, gradient_, step)) {
      move(state, step, trial);
      // A step that changes any f by more than 2x counts as failed. Otherwise such a step can
      // be accepted (the Huber cost drops), and the result is a degenerate f of 1 pixel
      bool is_moderate = true;
      for (std::size_t c = 0; c < cameras.size(); ++c) {
        const double ratio = trial.focal[c] / state.focal[c];
        is_moderate = is_moderate && ratio <= 2 && ratio >= 0.5;
      }
      if (is_moderate) {
        next = evaluate<false>(trial);
        // The projections of points behind a camera are meaningless, so a step that adds
        // some is rejected even if the cost drops
        is_accepted = next.cost < current.cost && next.behind <= current.behind;
      }
    }
    if (!is_accepted) {
      lambda *= 10;
      if (lambda > 1e12 || report.iterations >= max_iterations) break;
      continue;
    }
    const double decrease = (current.cost - next.cost) / std::max(current.cost, std::numeric_limits<double>::epsilon());
    std::swap(state, trial);
    lambda = std::max(lambda / 10, 1e-12);
    report.rmse = next.rmse;
    if (decrease < tolerance || report.iterations >= max_iterations) break;
    current = evaluate<true>(state);
  }
  for (std::size_t c = 0; c < cameras.size(); ++c) {
    if (is_active[c] == 0) continue;
    cameras[c].rotation = state.rotation[c];
    cameras[c].intrinsics(0, 0) = cameras[c].intrinsics(1, 1) = state.focal[c];
  }
  return report;
}

}  // namespace autopanostitch
