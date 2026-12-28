#include "autopanostitch/gain_compensator.h"

#include <tbb/parallel_for.h>

#include <Eigen/LU>
#include <algorithm>
#include <cmath>

#include "rendering/canvas_layer.h"
#include "rendering/coverage.h"

namespace autopanostitch {

GainCompensator::GainCompensator(const GainsSettings& settings)
    : sigma_n_{settings.sigma_n}, sigma_g_{settings.sigma_g} {}

GainCompensator::Gains GainCompensator::compute(const std::vector<const Raster*>& images, const Canvas& canvas,
                                                const Coverage& coverage) const {
  constexpr double min_samples = 50;  // smallest overlap that is used
  constexpr double most_pixels = 4e6;
  const auto count = images.size();
  Gains gains(count, {1, 1, 1});
  // Every 4th canvas pixel, or fewer on very large canvases
  const int stride = std::max(4, static_cast<int>(std::ceil(std::sqrt(static_cast<double>(canvas.size.height) *
                                                                      canvas.size.width / most_pixels))));
  const std::vector<Box> boxes = coverage.boxes({0, canvas.size.height - 1, 0, canvas.size.width - 1});
  std::vector<CanvasLayer> layers(count);
  tbb::parallel_for(std::size_t{0}, count, [&](std::size_t i) {
    if (boxes[i].empty()) return;
    const Box box{(boxes[i].top + stride - 1) / stride, boxes[i].bottom / stride, (boxes[i].left + stride - 1) / stride,
                  boxes[i].right / stride};
    if (box.empty()) return;
    std::vector<double> x;
    std::vector<double> y;
    for (int k = box.left; k <= box.right; ++k) x.push_back(k * stride);
    for (int k = box.top; k <= box.bottom; ++k) y.push_back(k * stride);
    layers[i] = CanvasLayer::draw(PixelView<std::uint8_t>{images[i]->row(0), images[i]->height(), images[i]->width()},
                                  canvas, static_cast<int>(i), box, x, y, {1, 1, 1}, false);
  });

  // Number of common pixels and sums of their colors for each image pair
  struct Overlap {
    double count = 0;
    std::array<double, 3> first{};
    std::array<double, 3> second{};
  };
  std::vector<Overlap> overlaps(count * count);
  tbb::parallel_for(std::size_t{0}, count, [&](std::size_t i) {
    for (std::size_t j = i + 1; j < count; ++j) {
      const Box common = CanvasLayer::common(layers[i], layers[j]);
      Overlap& overlap = overlaps[i * count + j];
      for (int row = common.top; row <= common.bottom; ++row) {
        std::size_t a = layers[i].at(row, common.left);
        std::size_t b = layers[j].at(row, common.left);
        for (int column = common.left; column <= common.right; ++column, ++a, ++b) {
          if (layers[i].mask[a] == 0 || layers[j].mask[b] == 0) continue;
          const Color& p = layers[i].colors[a];
          const Color& q = layers[j].colors[b];
          ++overlap.count;
          overlap.first = {overlap.first[0] + p.r, overlap.first[1] + p.g, overlap.first[2] + p.b};
          overlap.second = {overlap.second[0] + q.r, overlap.second[1] + q.g, overlap.second[2] + q.b};
        }
      }
    }
  });

  // One linear system per color channel
  const auto size = static_cast<Eigen::Index>(count);
  for (std::size_t channel = 0; channel < 3; ++channel) {
    Eigen::MatrixXd system = 1e-8 * Eigen::MatrixXd::Identity(size, size);
    Eigen::VectorXd right = Eigen::VectorXd::Zero(size);
    for (std::size_t i = 0; i < count; ++i) {
      for (std::size_t j = i + 1; j < count; ++j) {
        const Overlap& overlap = overlaps[i * count + j];
        if (overlap.count < min_samples) continue;
        const auto p = static_cast<Eigen::Index>(i);
        const auto q = static_cast<Eigen::Index>(j);
        const double data = overlap.count / (sigma_n_ * sigma_n_);
        const double prior = overlap.count / (sigma_g_ * sigma_g_);
        const double first = overlap.first[channel] / overlap.count;
        const double second = overlap.second[channel] / overlap.count;
        system(p, p) += data * first * first + prior;
        system(q, q) += data * second * second + prior;
        system(p, q) -= data * first * second;
        system(q, p) -= data * first * second;
        right[p] += prior;
        right[q] += prior;
      }
    }
    for (Eigen::Index k = 0; k < size; ++k) {
      if (right[k] > 0) continue;  // no overlap
      system(k, k) = 1;
      right[k] = 1;
    }
    const Eigen::VectorXd solution = system.partialPivLu().solve(right);
    for (std::size_t i = 0; i < count; ++i)
      gains[i][channel] = static_cast<float>(std::clamp(solution[static_cast<Eigen::Index>(i)], 0.25, 4.0));
  }
  return gains;
}

}  // namespace autopanostitch
