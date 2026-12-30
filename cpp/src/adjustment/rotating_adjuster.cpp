#include "adjustment/rotating_adjuster.h"

#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <optional>

#include "adjustment/camera_initializer.h"
#include "adjustment/camera_optimizer.h"
#include "utils/rotation.h"
#include "utils/statistics.h"

namespace autopanostitch {

RotatingAdjuster::RotatingAdjuster(const AdjustmentSettings& settings, bool detect_flat, int sparse_from)
    : settings_{settings}, detect_flat_{detect_flat}, flat_{settings, "auto", sparse_from}, sparse_from_{sparse_from} {}

BundleAdjuster::Result RotatingAdjuster::adjust(const std::vector<LinkedPoints>& links,
                                                const std::vector<ImageSize>& sizes, MessageLog& log) const {
  constexpr int iterations_per_image = 10;
  const int count = static_cast<int>(sizes.size());
  Eigen::MatrixXi counts = match_counts(links, count);
  const int seed = best_connected(counts);
  std::vector<Camera> cameras = CameraInitializer{settings_}.initialize(links, sizes, seed, log).cameras;
  const double start_focal = cameras[static_cast<std::size_t>(seed)].focal();
  const double most = settings_.max_matches;
  counts = (counts.cast<double>().array().min(most) < 4).select(0, counts);  // too few for a camera
  CameraOptimizer optimizer{links, settings_, sparse_from_};
  bool detect_flat = detect_flat_;

  std::vector<char> is_added(sizes.size(), 0);
  is_added[static_cast<std::size_t>(seed)] = 1;
  if (settings_.verbose)
    log.add(
        "\n=== Incremental Bundle Adjustment (Brown-Lowe) ===\nStep 1/{}: Initialized seed camera {} (f={:.1f} px)\n",
        count, seed + 1, start_focal);
  const auto try_flat = [&](const std::string& message) -> std::optional<Result> {
    const FlatCheck check = check_flat(cameras, is_added, sizes);
    if (!check.is_flat()) return std::nullopt;
    detect_flat = false;  // once is enough
    log.add("{} f/size = {:.1f} (per-image FOV {:.1f} deg), span {:.1f} deg.\n", message, check.focal_ratio,
            2 * Rotation::degrees(std::atan(0.5 / check.focal_ratio)), check.span);
    FlatAdjuster::Fit fit = flat_.adjust_from(links, sizes, seed, log);
    if (fit.is_sane) return Result{std::move(fit.cameras), seed};
    log.add("Keeping the rotation model.\n");
    return std::nullopt;
  };

  for (int step = 2; step <= count; ++step) {
    // The image with the strongest single link to the images added so far
    int added = -1;
    int best_match = -1;
    int best_count = 0;
    for (int j = 0; j < count; ++j) {
      if (is_added[static_cast<std::size_t>(j)] == 0) continue;
      for (int i = 0; i < count; ++i) {
        if (is_added[static_cast<std::size_t>(i)] != 0 || counts(i, j) <= best_count) continue;
        best_count = counts(i, j);
        added = i;
        best_match = j;
      }
    }
    if (added < 0) {
      if (settings_.verbose) log.warn("No more images with matches to add (added {}/{})", step - 1, count);
      break;
    }
    cameras[static_cast<std::size_t>(added)] = place(cameras, added, best_match, is_added, links);
    is_added[static_cast<std::size_t>(added)] = 1;
    const CameraOptimizer::Report report =
        optimizer.refine(cameras, is_added, seed, std::min(iterations_per_image, settings_.max_iterations.value()));
    if (settings_.verbose)
      log.add("Step {}/{}: Added camera {} (best match to {}: {} pairs)  RMSE {:.3f} px, {} LM iters\n", step, count,
              added + 1, best_match + 1, best_count, report.rmse, report.iterations);
    // The focal length of a camera that moves along a flat scene runs away
    const double focal = Statistics::median(focal_lengths(cameras, is_added));
    if (detect_flat && step >= 3 && focal > 2 * start_focal)
      if (std::optional<Result> flat = try_flat(std::format(
              "Early switch to PLANAR (translating camera): f grew {:.0f} -> {:.0f} px,", start_focal, focal)))
        return *std::move(flat);
  }

  const std::vector<double> before = focal_lengths(cameras, is_added);
  if (before.size() == 1) return {std::move(cameras), seed};
  const CameraOptimizer::Report report = optimizer.refine(cameras, is_added, seed, settings_.max_iterations);
  log.add("Final bundle adjustment RMSE: {:.3f} pixels ({} LM iters)\n", report.rmse, report.iterations);
  const std::vector<double> focal = focal_lengths(cameras, is_added);
  const auto number = static_cast<double>(focal.size());
  const double mean = std::accumulate(focal.begin(), focal.end(), 0.0) / number;
  double square = 0;
  for (const double f : focal) square += (f - mean) * (f - mean);
  log.add("Focal lengths: mean={:.1f} px, std={:.1f} px, range=[{:.1f}, {:.1f}]\n", mean,
          std::sqrt(square / (number - 1)), *std::ranges::min_element(focal), *std::ranges::max_element(focal));
  if (detect_flat)
    if (std::optional<Result> flat = try_flat("Final solution looks planar (translating camera):"))
      return *std::move(flat);
  return {std::move(cameras), seed};
}

Camera RotatingAdjuster::place(const std::vector<Camera>& cameras, int added, int best_match,
                               const std::vector<char>& is_added, const std::vector<LinkedPoints>& links) const {
  Camera camera = cameras[static_cast<std::size_t>(added)];
  const Camera& best = cameras[static_cast<std::size_t>(best_match)];
  const auto ray = [](const Camera& from, const Eigen::Matrix2Xd& points, Eigen::Index k) {
    return Vector3{(points(0, k) - from.center_x()) / from.focal(), (points(1, k) - from.center_y()) / from.focal(), 1}
        .normalized();
  };
  // The new camera keeps its own focal length here; that of the best match is copied only
  // afterwards. Copying it first changes how the focal length of flat scenes drifts, and
  // their detection relies on that
  Matrix3 sum = Matrix3::Zero();
  int used = 0;
  for (const LinkedPoints& link : links) {
    if (link.i != added && link.j != added) continue;
    const auto other = static_cast<std::size_t>(link.i == added ? link.j : link.i);
    if (is_added[other] == 0 || link.count() < 3) continue;
    const Eigen::Matrix2Xd& own_points = link.i == added ? link.points_i : link.points_j;
    const Eigen::Matrix2Xd& other_points = link.i == added ? link.points_j : link.points_i;
    // The same matches as in the adjustment
    const int kept = static_cast<int>(std::min<double>(link.count(), std::max(1.0, settings_.max_matches.value())));
    for (int k = 0; k < kept; ++k) {
      const auto at = kept == link.count() || kept == 1
                          ? static_cast<Eigen::Index>(k)
                          : static_cast<Eigen::Index>(std::floor(k * (link.count() - 1.0) / (kept - 1) + 0.5));
      sum += ray(camera, own_points, at) *
             (cameras[other].rotation.transpose() * ray(cameras[other], other_points, at)).transpose();
    }
    used += kept;
  }
  if (used >= 3 && sum.allFinite()) {
    camera.rotation = Rotation::nearest(sum);
  } else {
    const Matrix3 h =
        camera.intrinsics.inverse() * CameraInitializer::homography(links, added, best_match) * best.intrinsics;
    camera.rotation = h.allFinite() ? Matrix3{Rotation::nearest(h) * best.rotation} : best.rotation;
  }
  camera.intrinsics(0, 0) = camera.intrinsics(1, 1) = best.focal();
  return camera;
}

std::vector<double> RotatingAdjuster::focal_lengths(const std::vector<Camera>& cameras,
                                                    const std::vector<char>& is_added) {
  std::vector<double> focal;
  for (std::size_t k = 0; k < cameras.size(); ++k)
    if (is_added[k] != 0) focal.push_back(cameras[k].focal());
  return focal;
}

RotatingAdjuster::FlatCheck RotatingAdjuster::check_flat(const std::vector<Camera>& cameras,
                                                         const std::vector<char>& is_added,
                                                         const std::vector<ImageSize>& sizes) {
  std::vector<double> sides;
  std::vector<Vector3> views;
  for (std::size_t k = 0; k < cameras.size(); ++k) {
    if (is_added[k] == 0) continue;
    sides.push_back(std::max(sizes[k].height, sizes[k].width));
    views.emplace_back(cameras[k].rotation.row(2));
  }
  double smallest = 1;
  for (const Vector3& a : views)
    for (const Vector3& b : views) smallest = std::min(smallest, a.dot(b));
  return {Statistics::median(focal_lengths(cameras, is_added)) / Statistics::median(sides),
          Rotation::degrees(std::acos(std::max(smallest, -1.0)))};
}

}  // namespace autopanostitch
