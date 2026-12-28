#include "verification/outlier_filter.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>

#include "utils/random_stream.h"
#include "utils/statistics.h"

namespace autopanostitch {

std::vector<char> OutlierFilter::find_extreme(const PointPairs& points, int long_side) {
  constexpr double max_offset = 0.4;  // of the image size; correct matches reach 0.24
  constexpr int trials = 500;
  using Complex = std::complex<double>;
  // With complex numbers a similarity is to = turn * from + shift
  const auto count = static_cast<std::size_t>(points.from.cols());
  std::vector<Complex> from(count);
  std::vector<Complex> to(count);
  for (std::size_t k = 0; k < count; ++k) {
    from[k] = {points.from(0, static_cast<Eigen::Index>(k)), points.from(1, static_cast<Eigen::Index>(k))};
    to[k] = {points.to(0, static_cast<Eigen::Index>(k)), points.to(1, static_cast<Eigen::Index>(k))};
  }
  std::vector<char> is_extreme(count, 0);
  std::vector<double> errors(count);
  const auto measure = [&](Complex turn, Complex shift) {
    for (std::size_t k = 0; k < count; ++k) {
      const double x = to[k].real() - (turn.real() * from[k].real() - turn.imag() * from[k].imag() + shift.real());
      const double y = to[k].imag() - (turn.real() * from[k].imag() + turn.imag() * from[k].real() + shift.imag());
      errors[k] = std::sqrt(x * x + y * y);
    }
  };

  // Similarity through two matches with the smallest median error
  RandomStream random{0};
  double best = std::numeric_limits<double>::infinity();
  Complex best_turn;
  Complex best_shift;
  for (int t = 0; t < trials && count > 0; ++t) {
    const auto a = static_cast<std::size_t>(random.below(static_cast<int>(count)));
    const auto b = static_cast<std::size_t>(random.below(static_cast<int>(count)));
    if (std::abs(from[a] - from[b]) <= 1) continue;
    const Complex turn = (to[a] - to[b]) / (from[a] - from[b]);
    const Complex shift = to[a] - turn * from[a];
    measure(turn, shift);
    const double middle = Statistics::median(errors);
    if (middle < best) {
      best = middle;
      best_turn = turn;
      best_shift = shift;
    }
  }
  if (!std::isfinite(best)) return is_extreme;

  // Least-squares fit to the matches near it
  measure(best_turn, best_shift);
  const double limit = std::max(3 * best, 3.0);
  Complex mean_from;
  Complex mean_to;
  double near = 0;
  for (std::size_t k = 0; k < count; ++k) {
    if (errors[k] > limit) continue;
    mean_from += from[k];
    mean_to += to[k];
    ++near;
  }
  if (near >= 3) {
    mean_from /= near;
    mean_to /= near;
    Complex product;
    double square = 0;
    for (std::size_t k = 0; k < count; ++k) {
      if (errors[k] > limit) continue;
      product += std::conj(from[k] - mean_from) * (to[k] - mean_to);
      square += std::norm(from[k] - mean_from);
    }
    if (square > 0) measure(product / square, mean_to - product / square * mean_from);
  }
  for (std::size_t k = 0; k < count; ++k) is_extreme[k] = errors[k] > max_offset * long_side ? 1 : 0;
  return is_extreme;
}

}  // namespace autopanostitch
