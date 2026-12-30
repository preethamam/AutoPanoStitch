#include "adjustment/homography_optimizer.h"

#include <tbb/parallel_for.h>

#include <Eigen/LU>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <queue>
#include <utility>

#include "utils/random_stream.h"
#include "utils/statistics.h"

namespace autopanostitch {

HomographyOptimizer::HomographyOptimizer(const MotionModel& model, const AdjustmentSettings& settings, int sparse_from)
    : model_{model},
      huber_{settings.huber_sigma},
      max_matches_{settings.max_matches},
      max_iterations_{settings.max_iterations},
      sparse_from_{sparse_from} {}

Matrix3 HomographyOptimizer::normalized(const Matrix3& matrix) {
  return std::abs(matrix(2, 2)) > std::numeric_limits<double>::epsilon() ? Matrix3{matrix / matrix(2, 2)} : matrix;
}

HomographyOptimizer::Cost HomographyOptimizer::cost_of(const std::vector<Matrix3>& to_seed,
                                                       const std::vector<LinkedPoints>& links) const {
  Cost cost;
  for (const LinkedPoints& link : links) {
    const Matrix3 h =
        to_seed[static_cast<std::size_t>(link.i)].partialPivLu().solve(to_seed[static_cast<std::size_t>(link.j)]);
    for (Eigen::Index k = 0; k < link.points_i.cols(); ++k) {
      const Vector3 mapped = h * Vector3{link.points_j(0, k), link.points_j(1, k), 1};
      const double x = link.points_i(0, k) - mapped.x() / mapped.z();
      const double y = link.points_i(1, k) - mapped.y() / mapped.z();
      const double square = x * x + y * y;
      const double error = std::sqrt(square);
      cost.squares += square;
      cost.huber += error >= huber_ ? 2 * huber_ * error - huber_ * huber_ : square;
    }
  }
  return cost;
}

void HomographyOptimizer::linearize(const std::vector<Matrix3>& to_seed, const std::vector<LinkedPoints>& links,
                                    const std::vector<int>& column, const MotionModel::Basis& basis,
                                    NormalEquations& normal, Eigen::VectorXd& gradient) const {
  const int count = static_cast<int>(basis.sigma.size());
  std::vector<Block> blocks(links.size());
  std::vector<Gradient> gradients(links.size());
  tbb::parallel_for(std::size_t{0}, links.size(), [&](std::size_t p) {
    const LinkedPoints& link = links[p];
    Block& block = blocks[p];
    block.setZero();
    gradients[p].setZero();
    const Matrix3 h =
        to_seed[static_cast<std::size_t>(link.i)].partialPivLu().solve(to_seed[static_cast<std::size_t>(link.j)]);
    // Change of the mapped point, for a change of image i (applied after h) and image j (before h)
    std::array<Matrix3, most_parameters> change_i;
    std::array<Matrix3, most_parameters> change_j;
    for (std::size_t n = 0; n < static_cast<std::size_t>(count); ++n) {
      change_i[n] = -basis.sigma[n] * basis.directions[n] * h;
      change_j[n] = basis.sigma[n] * h * basis.directions[n];
    }
    Gradient dx = Gradient::Zero();
    Gradient dy = Gradient::Zero();
    for (Eigen::Index k = 0; k < link.points_i.cols(); ++k) {
      const Vector3 source{link.points_j(0, k), link.points_j(1, k), 1};
      const Vector3 mapped = h * source;
      const double x = mapped.x() / mapped.z();
      const double y = mapped.y() / mapped.z();
      const double error_x = link.points_i(0, k) - x;
      const double error_y = link.points_i(1, k) - y;
      const double error = std::hypot(error_x, error_y);
      const double weight = error >= huber_ ? huber_ / error : 1;
      for (int n = 0; n < count; ++n) {
        const Vector3 di = change_i[static_cast<std::size_t>(n)] * source;
        const Vector3 dj = change_j[static_cast<std::size_t>(n)] * source;
        dx[n] = -(di.x() - x * di.z()) / mapped.z();
        dy[n] = -(di.y() - y * di.z()) / mapped.z();
        dx[most_parameters + n] = -(dj.x() - x * dj.z()) / mapped.z();
        dy[most_parameters + n] = -(dj.y() - y * dj.z()) / mapped.z();
      }
      block.noalias() += weight * (dx * dx.transpose() + dy * dy.transpose());
      gradients[p].noalias() += weight * (error_x * dx + error_y * dy);
    }
  });
  normal.set_zero();
  gradient.setZero();
  for (std::size_t p = 0; p < links.size(); ++p) {
    const std::array<int, 2> image{links[p].i, links[p].j};
    const std::array<int, 2> at{column[static_cast<std::size_t>(links[p].i)],
                                column[static_cast<std::size_t>(links[p].j)]};
    for (int a = 0; a < 2; ++a) {
      const int at_a = at[static_cast<std::size_t>(a)];
      if (at_a < 0) continue;
      gradient.segment(at_a, count) += gradients[p].segment(a * most_parameters, count);
      for (int b = 0; b < 2; ++b)
        if (at[static_cast<std::size_t>(b)] >= 0)
          normal.add(image[static_cast<std::size_t>(a)], image[static_cast<std::size_t>(b)],
                     blocks[p].block(a * most_parameters, b * most_parameters, count, count));
    }
  }
}

int HomographyOptimizer::optimize(std::vector<Matrix3>& to_seed, const std::vector<LinkedPoints>& links,
                                  const std::vector<int>& column, const MotionModel::Basis& basis) const {
  constexpr double tolerance = 1e-6;  // smallest relative decrease of the cost
  constexpr double largest_lambda = 1e10;
  const int count = static_cast<int>(basis.sigma.size());
  const int parameters = count * static_cast<int>(std::ranges::count_if(column, [](int at) { return at >= 0; }));
  if (parameters == 0 || links.empty()) return 0;
  std::vector<BlockCholesky::Range> ranges;
  for (const int at : column) ranges.push_back({.first = at, .width = at < 0 ? 0 : count});
  std::vector<std::array<int, 2>> pairs;
  for (const LinkedPoints& link : links) pairs.push_back({link.i, link.j});
  // The seed has no parameters, but it is an image, too
  NormalEquations normal{std::move(ranges), pairs, parameters / count + 1 >= sparse_from_};
  Eigen::VectorXd gradient(parameters);
  Eigen::VectorXd step;
  std::vector<Matrix3> trial = to_seed;
  double lambda = lambda_;
  double cost = cost_of(to_seed, links).huber;
  linearize(to_seed, links, column, basis, normal, gradient);
  for (int iteration = 1; iteration <= max_iterations_; ++iteration) {
    for (;;) {
      double next = std::numeric_limits<double>::infinity();
      if (normal.solve(Eigen::VectorXd::Constant(parameters, lambda), gradient, step)) {
        for (std::size_t image = 0; image < column.size(); ++image) {
          if (column[image] < 0) continue;
          Matrix3 change = Matrix3::Identity();
          for (int n = 0; n < count; ++n)
            change += step[column[image] + n] * basis.sigma[static_cast<std::size_t>(n)] *
                      basis.directions[static_cast<std::size_t>(n)];
          trial[image] = normalized(to_seed[image] * change);
        }
        next = cost_of(trial, links).huber;
      }
      if (next < cost) {
        const double decrease = (cost - next) / std::max(cost, std::numeric_limits<double>::epsilon());
        to_seed = trial;
        cost = next;
        lambda = std::max(lambda / 10, 1e-12);
        if (decrease < tolerance) return iteration;
        break;
      }
      lambda *= 10;
      if (lambda > largest_lambda) return iteration;
    }
    linearize(to_seed, links, column, basis, normal, gradient);
  }
  return max_iterations_;
}

std::vector<int> HomographyOptimizer::adding_order(const std::vector<LinkedPoints>& links, int image_count, int seed) {
  const auto count = static_cast<std::size_t>(image_count);
  std::vector<std::vector<std::pair<int, int>>> near(count);  // linked image, matches
  for (const LinkedPoints& link : links) {
    near[static_cast<std::size_t>(link.i)].emplace_back(link.j, link.count());
    near[static_cast<std::size_t>(link.j)].emplace_back(link.i, link.count());
  }
  std::vector<int> order;
  std::vector<char> is_added(count, 0);
  std::vector<int> score(count, 0);
  // Most matches first, then the first image. An image is in the queue once for each of its scores
  std::priority_queue<std::pair<int, int>> queue;
  queue.emplace(0, -seed);
  while (!queue.empty()) {
    const int image = -queue.top().second;
    queue.pop();
    if (is_added[static_cast<std::size_t>(image)] != 0) continue;
    is_added[static_cast<std::size_t>(image)] = 1;
    order.push_back(image);
    for (const auto& [other, matches] : near[static_cast<std::size_t>(image)]) {
      const auto at = static_cast<std::size_t>(other);
      if (is_added[at] != 0 || matches == 0) continue;
      score[at] += matches;
      queue.emplace(score[at], -other);
    }
  }
  return order;
}

HomographyOptimizer::Result HomographyOptimizer::refine(std::vector<LinkedPoints> links,
                                                        const std::vector<ImageSize>& sizes, int seed,
                                                        std::vector<Matrix3> to_seed) const {
  // Expressed so that the homography of the seed is the identity
  const auto at_seed = static_cast<std::size_t>(seed);
  const Matrix3 back = to_seed[at_seed].inverse();
  for (Matrix3& matrix : to_seed) matrix = normalized(back * matrix);
  to_seed[at_seed] = Matrix3::Identity();
  Result result;

  for (LinkedPoints& link : links) {
    if (link.count() <= max_matches_) continue;
    const int kept = std::max(1, static_cast<int>(max_matches_));
    const std::vector<int> chosen = RandomStream::for_pair(1, link.i, link.j).permutation(link.count(), kept);
    link.points_i = Eigen::Matrix2Xd{link.points_i(Eigen::placeholders::all, chosen)};
    link.points_j = Eigen::Matrix2Xd{link.points_j(Eigen::placeholders::all, chosen)};
  }
  std::erase_if(links, [](const LinkedPoints& link) { return link.count() == 0; });
  for (const LinkedPoints& link : links) result.observations += link.count();
  if (links.empty()) {
    result.to_seed = std::move(to_seed);
    return result;
  }

  std::vector<double> sides;
  for (const ImageSize& size : sizes) sides.push_back(std::max(size.height, size.width));
  const MotionModel::Basis basis = model_.basis(std::numbers::pi / 16, Statistics::median(sides));
  const std::vector<int> order = adding_order(links, static_cast<int>(sizes.size()), seed);
  result.images = static_cast<int>(order.size());

  // Simple motions start with a chain of their own fits instead of the measured homographies
  std::vector<char> is_placed(sizes.size(), 0);
  is_placed[at_seed] = 1;
  std::vector<std::vector<const LinkedPoints*>> links_of(sizes.size());
  for (const LinkedPoints& link : links) {
    links_of[static_cast<std::size_t>(link.i)].push_back(&link);
    links_of[static_cast<std::size_t>(link.j)].push_back(&link);
  }
  for (std::size_t k = 1; k < order.size(); ++k) {
    const int image = order[k];
    const LinkedPoints* strongest = nullptr;
    for (const LinkedPoints* link : links_of[static_cast<std::size_t>(image)]) {
      const int other = link->i == image ? link->j : link->i;
      if (is_placed[static_cast<std::size_t>(other)] == 0) continue;
      if (strongest == nullptr || link->count() > strongest->count()) strongest = link;
    }
    is_placed[static_cast<std::size_t>(image)] = 1;
    const bool is_first = strongest->i == image;
    const std::optional<Matrix3> fit = is_first ? model_.fit(strongest->points_i, strongest->points_j)
                                                : model_.fit(strongest->points_j, strongest->points_i);
    if (fit)
      to_seed[static_cast<std::size_t>(image)] =
          to_seed[static_cast<std::size_t>(is_first ? strongest->j : strongest->i)] * *fit;
  }
  const auto rmse = [&](const Cost& cost) { return std::sqrt(cost.squares / result.observations); };
  result.rmse_start = rmse(cost_of(to_seed, links));

  // All linked images together; the seed stays
  std::vector<int> column(sizes.size(), -1);
  int next = 0;
  for (std::size_t image = 0; image < sizes.size(); ++image)
    if (is_placed[image] != 0 && image != at_seed) column[image] = static_cast<int>(basis.sigma.size()) * next++;
  std::vector<LinkedPoints> inside;
  std::ranges::copy_if(links, std::back_inserter(inside), [&](const LinkedPoints& link) {
    return is_placed[static_cast<std::size_t>(link.i)] != 0 && is_placed[static_cast<std::size_t>(link.j)] != 0;
  });
  result.iterations = optimize(to_seed, inside, column, basis);
  const Cost cost = cost_of(to_seed, links);
  result.cost = cost.huber;
  result.rmse = rmse(cost);
  for (Matrix3& matrix : to_seed) matrix = normalized(matrix);
  result.to_seed = std::move(to_seed);
  return result;
}

}  // namespace autopanostitch
