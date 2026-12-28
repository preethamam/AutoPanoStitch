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
  /// What match() found.
  struct Result {
    /// Verified pairs: only the inliers, with a homography.
    std::vector<ImagePair> links;
    /// Number of the panorama of each image, from 0. Linked images have the same number.
    std::vector<int> components;
    /// Pairs that were checked, with all their matches.
    std::vector<ImagePair> candidates;
  };

  /// @param settings Candidates per image, seed and the settings of the robust estimation.
  explicit ImageMatcher(const VerificationSettings& settings);

  /// Choose the pairs with the most matches, verify them with a homography and group the images.
  /// @param images Images with their keypoints.
  /// @param pairs Matches of all pairs, from a FeatureMatcher.
  /// @param log Gets the messages.
  /// @return The links between the images, their groups and the checked pairs.
  [[nodiscard]] Result match(const std::vector<Image>& images, std::vector<ImagePair> pairs, MessageLog& log) const;

  /// Number of the connected group of each image, from 0.
  /// @param links Pairs of images that belong together.
  /// @param image_count Number of images, also of those without a link.
  /// @return One number per image; the groups are numbered in the order of their first images.
  [[nodiscard]] static std::vector<int> connected_components(const std::vector<ImagePair>& links, int image_count);

 private:
  /// A checked pair. A weak one has enough inliers to close a loop, but not to be a link by itself.
  struct Verified {
    ImagePair link;
    bool is_accepted = false;
    bool is_weak = false;
  };

  /// Remove matches at the same place in both images: captions and logos printed on them. Pairs of images that look
  /// alike keep them.
  /// @param pairs Matches of all pairs; the static ones are removed.
  /// @param images Images with their keypoints.
  /// @param log Gets the number of removed matches.
  static void drop_static_matches(std::vector<ImagePair>& pairs, const std::vector<Image>& images, MessageLog& log);
  /// Keep the pairs that are among the best `max_candidates_` of one of their images.
  /// @param pairs Matches of all pairs.
  /// @param image_count Number of images of the set.
  /// @return The pairs worth checking, in the same order.
  [[nodiscard]] std::vector<ImagePair> select_candidates(std::vector<ImagePair> pairs, int image_count) const;
  /// Fit a homography to a pair and keep its inliers. A pair is accepted if its inliers are more than 8 + 0.3 times its
  /// matches, as in the paper.
  /// @param pair Two images with all their matches.
  /// @param images Images with their keypoints.
  /// @return The link with its inliers and homography, or an entry that is not accepted.
  [[nodiscard]] Verified verify(const ImagePair& pair, const std::vector<Image>& images) const;
  /// All links, and the weak pairs that connect two images at least 4 links apart in the same group.
  /// @param verified Accepted and weak pairs.
  /// @param image_count Number of images of the set.
  /// @param log Gets the weak pairs that are kept.
  /// @return The links of the image set.
  [[nodiscard]] static std::vector<ImagePair> close_loops(std::vector<Verified> verified, int image_count,
                                                          MessageLog& log);

  int max_candidates_;
  int seed_;
  std::unique_ptr<HomographyEstimator> estimator_;
};

}  // namespace autopanostitch
