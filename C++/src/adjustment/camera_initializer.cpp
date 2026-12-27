#include "adjustment/camera_initializer.h"

#include <Eigen/LU>
#include <algorithm>
#include <limits>
#include <numeric>
#include <queue>

#include "adjustment/focal_estimator.h"
#include "utils/rotation.h"
#include "utils/statistics.h"

namespace autopanostitch {

CameraInitializer::CameraInitializer(const AdjustmentSettings& settings)
    : focal_method_{settings.focal_method.value()}, is_verbose_{settings.verbose_init} {}

Matrix3 CameraInitializer::homography(const std::vector<LinkedPoints>& links, int to, int from) {
  for (const LinkedPoints& link : links) {
    if (link.i == to && link.j == from) return link.homography;
    if (link.i == from && link.j == to) return link.homography.inverse();
  }
  return Matrix3::Constant(std::numeric_limits<double>::quiet_NaN());
}

CameraInitializer::Result CameraInitializer::initialize(const std::vector<LinkedPoints>& links,
                                                        const std::vector<ImageSize>& sizes, int seed,
                                                        MessageLog& log) const {
  const std::unique_ptr<FocalEstimator> estimator = FocalEstimator::create(focal_method_);
  double focal = 0;
  if (const std::optional<double> found = estimator->estimate(links, sizes)) {
    focal = *found;
    log.add("{}: {:.4f} pixels\n", estimator->label(), focal);
  } else {
    std::vector<double> sides;
    for (const ImageSize& size : sizes) sides.push_back(0.8 * std::max(size.height, size.width));
    focal = Statistics::median(sides);
    log.add("Cannot estimate the focal length from the image pairs. Using max(h,w) x 0.8 | f used: {:.4f} pixels\n",
            focal);
  }

  Result result;
  for (const ImageSize& size : sizes) result.cameras.emplace_back(focal, size);
  result.to_seed.assign(sizes.size(), Matrix3::Identity());
  const std::vector<std::vector<int>> tree = strongest_tree(links, static_cast<int>(sizes.size()));
  std::vector<char> is_visited(sizes.size(), 0);
  is_visited[static_cast<std::size_t>(seed)] = 1;
  std::queue<int> waiting{{seed}};
  while (!waiting.empty()) {
    const int i = waiting.front();
    const auto at_i = static_cast<std::size_t>(i);
    waiting.pop();
    for (const int j : tree[at_i]) {
      const auto at_j = static_cast<std::size_t>(j);
      if (is_visited[at_j] != 0) continue;
      is_visited[at_j] = 1;
      waiting.push(j);
      const Matrix3 h = homography(links, i, j);
      const Matrix3 turn = relative_rotation(h, sizes[at_i], sizes[at_j], focal);
      result.cameras[at_j].rotation = Rotation::nearest(turn.transpose() * result.cameras[at_i].rotation);
      const Matrix3 chained = result.to_seed[at_i] * h;
      result.to_seed[at_j] = chained / chained(2, 2);
    }
  }
  if (is_verbose_) report(result, links, sizes, log);
  return result;
}

std::vector<std::vector<int>> CameraInitializer::strongest_tree(const std::vector<LinkedPoints>& links,
                                                                int image_count) {
  // Strongest links first; equal ones in the order of the pairs (by j, then i)
  std::vector<std::size_t> order(links.size());
  std::iota(order.begin(), order.end(), std::size_t{0});
  std::ranges::sort(order, [&](std::size_t a, std::size_t b) {
    if (links[a].count() != links[b].count()) return links[a].count() > links[b].count();
    return ImagePair::number(links[a].i, links[a].j) < ImagePair::number(links[b].i, links[b].j);
  });
  std::vector<int> group(static_cast<std::size_t>(image_count));
  std::iota(group.begin(), group.end(), 0);
  std::vector<std::vector<int>> tree(group.size());
  for (const std::size_t k : order) {
    const int a = group[static_cast<std::size_t>(links[k].i)];
    const int b = group[static_cast<std::size_t>(links[k].j)];
    if (a == b || links[k].count() == 0) continue;
    std::ranges::replace(group, b, a);
    tree[static_cast<std::size_t>(links[k].i)].push_back(links[k].j);
    tree[static_cast<std::size_t>(links[k].j)].push_back(links[k].i);
  }
  for (std::vector<int>& neighbors : tree) std::ranges::sort(neighbors);
  return tree;
}

Matrix3 CameraInitializer::relative_rotation(const Matrix3& homography, ImageSize size_i, ImageSize size_j,
                                             double focal) {
  const Matrix3 centered = FocalEstimator::centered(homography, size_i, size_j);
  const Vector3 scale{focal, focal, 1};
  const Matrix3 turn = scale.cwiseInverse().asDiagonal() * centered * scale.asDiagonal();
  return Rotation::nearest(turn / std::cbrt(centered.determinant()));
}

void CameraInitializer::report(const Result& result, const std::vector<LinkedPoints>& links,
                               const std::vector<ImageSize>& sizes, MessageLog& log) {
  std::vector<double> errors;
  for (const LinkedPoints& link : links) {
    const auto i = static_cast<std::size_t>(link.i);
    const auto j = static_cast<std::size_t>(link.j);
    const Matrix3 chained = result.cameras[i].rotation * result.cameras[j].rotation.transpose();
    errors.push_back(Rotation::angle(
        chained.transpose() * relative_rotation(link.homography, sizes[i], sizes[j], result.cameras[i].focal())));
  }
  log.add("Init rotation consistency: mean={:.2f}°, median={:.2f}°, max={:.2f}°\n",
          std::accumulate(errors.begin(), errors.end(), 0.0) / static_cast<double>(errors.size()),
          Statistics::median(errors), *std::ranges::max_element(errors));
  for (std::size_t k = 0; k < result.cameras.size(); ++k)
    log.add("Cam {:2}  |  det(R)={:.3f}  |  angle={:7.2f}°\n", k + 1, result.cameras[k].rotation.determinant(),
            Rotation::angle(result.cameras[k].rotation));
}

}  // namespace autopanostitch
