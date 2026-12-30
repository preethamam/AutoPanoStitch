#include "adjustment/flat_adjuster.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>

#include "adjustment/camera_initializer.h"
#include "adjustment/homography_optimizer.h"
#include "adjustment/motion_model.h"

namespace autopanostitch {
namespace {

/// Fits all flat motions and chooses the simplest one that explains the matches well, with
/// the Bayesian information criterion.
class MotionChoice {
 public:
  using Models = std::vector<std::unique_ptr<MotionModel>>;
  using Fits = std::vector<HomographyOptimizer::Result>;

  /// Index of the chosen model; the models are sorted from general to simple.
  /// @param models All flat motions, from general to simple.
  /// @param fits Adjusted homographies of each model.
  /// @param log Gets the choice and the scores.
  /// @return Position of the chosen model in `models`.
  [[nodiscard]] static std::size_t choose(const Models& models, const Fits& fits, MessageLog& log) {
    constexpr double min_sigma = 0.5;      // noise of the keypoints in pixels
    constexpr double min_difference = 10;  // smaller differences are ties
    const double numbers = 2.0 * fits.front().observations;
    const double sigma = std::max(min_sigma, std::sqrt(fits.front().cost / numbers));
    std::vector<double> score;
    double lowest = std::numeric_limits<double>::infinity();
    for (std::size_t k = 0; k < models.size(); ++k) {
      const auto parameters = static_cast<double>(models[k]->basis(1, 1).sigma.size());
      score.push_back(fits[k].cost / (sigma * sigma) + parameters * (fits[k].images - 1) * std::log(numbers));
      if (score.back() < lowest) lowest = score.back();
    }
    std::size_t best = 0;  // the homography if no score is usable
    std::string text;
    for (std::size_t k = models.size(); k-- > 0;) {
      if (score[k] - lowest < min_difference && best == 0) best = k;
      text += std::format("{}{} {:.0f}", text.empty() ? "" : ", ", models[k]->name(), score[k] - lowest);
    }
    log.add("Flat motion chosen by BIC: {} (above the lowest BIC: {}).\n", models[best]->setting(), text);
    return best;
  }
};

}  // namespace

FlatAdjuster::FlatAdjuster(const AdjustmentSettings& settings, std::string motion, int sparse_from)
    : settings_{settings}, motion_{std::move(motion)}, sparse_from_{sparse_from} {}

BundleAdjuster::Result FlatAdjuster::adjust(const std::vector<LinkedPoints>& links, const std::vector<ImageSize>& sizes,
                                            MessageLog& log) const {
  const int seed = best_connected(match_counts(links, static_cast<int>(sizes.size())));
  return {adjust_from(links, sizes, seed, log).cameras, seed};
}

FlatAdjuster::Fit FlatAdjuster::adjust_from(const std::vector<LinkedPoints>& links, const std::vector<ImageSize>& sizes,
                                            int seed, MessageLog& log) const {
  const CameraInitializer::Result start = CameraInitializer{settings_}.initialize(links, sizes, seed, log);
  const auto fit = [&](const MotionModel& model) {
    HomographyOptimizer::Result result =
        HomographyOptimizer{model, settings_, sparse_from_}.refine(links, sizes, seed, start.to_seed);
    if (settings_.verbose)
      log.add("Flat scene ({}): RMSE {:.4f} px at the start, {:.4f} px after {} iterations\n", model.name(),
              result.rmse_start, result.rmse, result.iterations);
    return result;
  };
  const auto cameras_of = [&](const MotionModel& model, const HomographyOptimizer::Result& result) {
    std::vector<Camera> cameras = start.cameras;
    for (std::size_t k = 0; k < cameras.size(); ++k) {
      cameras[k].plane_homography = result.to_seed[k];
      cameras[k].flat_motion = model.setting();
    }
    return cameras;
  };

  Fit result;
  if (motion_ == "auto") {
    const auto models = MotionModel::simpler_than("planarPerspective", true);
    MotionChoice::Fits fits;
    for (const auto& model : models) fits.push_back(fit(*model));
    const std::size_t best = MotionChoice::choose(models, fits, log);
    result.cameras = cameras_of(*models[best], fits[best]);
    result.is_sane = is_sane(result.cameras, sizes, log);
    return result;
  }
  const auto models = MotionModel::simpler_than(motion_, false);
  for (std::size_t k = 0; k < models.size(); ++k) {
    const HomographyOptimizer::Result found = fit(*models[k]);
    log.add("Flat scene bundle adjustment ({}): RMSE {:.3f} pixels ({} LM iters)\n", models[k]->name(), found.rmse,
            found.iterations);
    result.cameras = cameras_of(*models[k], found);
    result.is_sane = is_sane(result.cameras, sizes, log);
    if (result.is_sane) return result;
    if (k + 1 < models.size()) log.add("Trying the simpler {} model.\n", models[k + 1]->name());
  }
  log.warn("The images do not fit the camera motion \"{}\" well. The panorama may be distorted.", motion_);
  return result;
}

bool FlatAdjuster::is_sane(const std::vector<Camera>& cameras, const std::vector<ImageSize>& sizes, MessageLog& log) {
  std::string bad;
  for (std::size_t k = 0; k < cameras.size(); ++k) {
    const double h = sizes[k].height;
    const double w = sizes[k].width;
    Eigen::Matrix<double, 3, 4> corners;
    corners << 0, w - 1, w - 1, 0, 0, 0, h - 1, h - 1, 1, 1, 1, 1;
    corners = cameras[k].plane_homography * corners;
    bool is_good = corners.allFinite();
    for (int c = 0; c < 4; ++c) is_good = is_good && corners(2, c) * corners(2, 0) > 0;
    if (is_good) {
      // All turns at the corners must have the same direction
      const Eigen::Matrix<double, 2, 4> points = corners.colwise().hnormalized();
      int positive = 0;
      int negative = 0;
      double area = 0;
      for (int c = 0; c < 4; ++c) {
        const Vector2 a = points.col((c + 1) % 4) - points.col(c);
        const Vector2 b = points.col((c + 2) % 4) - points.col((c + 1) % 4);
        const double turn = a.x() * b.y() - a.y() * b.x();
        positive += turn > 0 ? 1 : 0;
        negative += turn < 0 ? 1 : 0;
        area += (points(0, c) * points(1, (c + 1) % 4) - points(0, (c + 1) % 4) * points(1, c)) / 2;
      }
      const double ratio = std::abs(area) / (h * w);
      is_good = (positive == 4 || negative == 4) && ratio >= 0.2 && ratio <= 5;
    }
    if (!is_good) bad += std::format("{}{}", bad.empty() ? "" : " ", k + 1);
  }
  if (!bad.empty())
    log.add(
        "Planar solution rejected: degenerate homographies for image(s) [{}] (weak link between image groups, or not a "
        "flat scene).\n",
        bad);
  return bad.empty();
}

}  // namespace autopanostitch
