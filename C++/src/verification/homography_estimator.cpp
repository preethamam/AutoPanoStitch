#include "autopanostitch/homography_estimator.h"

#include <cmath>
#include <limits>

#include "verification/mlesac_estimator.h"
#include "verification/opencv_estimator.h"
#include "verification/ransac_estimator.h"

namespace autopanostitch {

HomographyEstimator::HomographyEstimator(const VerificationSettings& settings, TransformType type)
    : type_{type},
      max_trials_{settings.max_trials},
      max_distance_{settings.max_distance},
      confidence_{settings.confidence / 100} {}

int HomographyEstimator::sample_size() const noexcept {
  switch (type_) {
    case TransformType::projective:
      return 4;
    case TransformType::affine:
      return 3;
    case TransformType::similarity:
    case TransformType::rigid:
      return 2;
    case TransformType::translation:
      break;
  }
  return 1;
}

int HomographyEstimator::trials_needed(int inliers, int count, int most) const {
  const double all_good = std::pow(static_cast<double>(inliers) / count, sample_size());
  // 1 - all_good would be 1, and its logarithm 0
  if (all_good < std::numeric_limits<double>::epsilon()) return most;
  const double needed = std::ceil(std::log(1 - confidence_) / std::log(1 - all_good));
  return needed < most ? static_cast<int>(needed) : most;
}

std::unique_ptr<HomographyEstimator> HomographyEstimator::create(const VerificationSettings& settings,
                                                                 TransformType type) {
  if (settings.use_opencv) return std::make_unique<OpenCvEstimator>(settings, type);
  if (settings.method.value() == "mlesac") return std::make_unique<MlesacEstimator>(settings, type);
  return std::make_unique<RansacEstimator>(settings, type);
}

}  // namespace autopanostitch
