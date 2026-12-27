#pragma once

#include <memory>
#include <vector>

#include "autopanostitch/homography_estimator.h"
#include "autopanostitch/image.h"
#include "autopanostitch/image_pair.h"
#include "autopanostitch/message_log.h"
#include "autopanostitch/settings.h"

namespace autopanostitch {

/// Decides which images overlap, and which of them form a panorama.
class ImageMatcher {
 public:
  struct Result {
    /// Verified pairs: only the inliers, with a homography.
    std::vector<ImagePair> links;
    /// Number of the panorama of each image, from 0. Linked images have the same number.
    std::vector<int> components;
    /// Pairs that were checked, with all their matches.
    std::vector<ImagePair> candidates;
  };

  explicit ImageMatcher(const VerificationSettings& settings);

  [[nodiscard]] Result match(const std::vector<Image>& images, std::vector<ImagePair> pairs, MessageLog& log) const;

  /// Number of the connected group of each image, from 0.
  [[nodiscard]] static std::vector<int> connected_components(const std::vector<ImagePair>& links, int image_count);

 private:
  struct Verified {
    ImagePair link;
    bool is_accepted = false;
    bool is_weak = false;
  };

  static void drop_static_matches(std::vector<ImagePair>& pairs, const std::vector<Image>& images, MessageLog& log);
  [[nodiscard]] std::vector<ImagePair> select_candidates(std::vector<ImagePair> pairs, int image_count) const;
  [[nodiscard]] Verified verify(const ImagePair& pair, const std::vector<Image>& images) const;
  [[nodiscard]] static std::vector<ImagePair> close_loops(std::vector<Verified> verified, int image_count,
                                                          MessageLog& log);

  int max_candidates_;
  int seed_;
  std::unique_ptr<HomographyEstimator> estimator_;
};

}  // namespace autopanostitch
