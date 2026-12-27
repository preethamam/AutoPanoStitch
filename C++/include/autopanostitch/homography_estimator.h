#pragma once

#include <memory>
#include <optional>
#include <vector>

#include "autopanostitch/matrix.h"
#include "autopanostitch/settings.h"

namespace autopanostitch {

class RandomStream;

/// Transforms that an estimator can fit. The matching of images always uses `projective`.
enum class TransformType { projective, affine, similarity, rigid, translation };

/// Matched points of two images; column k of both matrices belongs together.
struct PointPairs {
  Eigen::Matrix2Xd from;
  Eigen::Matrix2Xd to;
};

/// Homography, or a simpler transform as a 3-by-3 matrix, with the matches that agree with it.
struct Homography {
  Matrix3 matrix = Matrix3::Identity();
  std::vector<char> is_inlier;
  int inliers = 0;
};

/// Estimates a transform although some of the matches are wrong.
class HomographyEstimator {
 public:
  virtual ~HomographyEstimator() = default;
  HomographyEstimator(const HomographyEstimator&) = delete;
  HomographyEstimator(HomographyEstimator&&) = delete;
  HomographyEstimator& operator=(const HomographyEstimator&) = delete;
  HomographyEstimator& operator=(HomographyEstimator&&) = delete;

  /// Transform from `points.from` to `points.to`, or nothing if there is none.
  [[nodiscard]] virtual std::optional<Homography> estimate(const PointPairs& points, RandomStream& random) const = 0;

  /// Estimator chosen by the settings verification.useOpenCV and verification.method.
  [[nodiscard]] static std::unique_ptr<HomographyEstimator> create(const VerificationSettings& settings,
                                                                   TransformType type = TransformType::projective);

 protected:
  HomographyEstimator(const VerificationSettings& settings, TransformType type);

  /// Matches that define a transform.
  [[nodiscard]] int sample_size() const noexcept;
  /// Trials after which a sample without wrong matches was drawn with the wanted confidence;
  /// at most `most`.
  [[nodiscard]] int trials_needed(int inliers, int count, int most) const;

  TransformType type_;
  int max_trials_;
  double max_distance_;
  double confidence_;  // 0 ... 1
};

}  // namespace autopanostitch
