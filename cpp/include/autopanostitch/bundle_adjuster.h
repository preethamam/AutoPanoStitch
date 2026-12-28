#pragma once

#include <memory>
#include <vector>

#include "autopanostitch/image.h"
#include "autopanostitch/image_pair.h"
#include "autopanostitch/message_log.h"
#include "autopanostitch/panorama.h"
#include "autopanostitch/settings.h"

namespace autopanostitch {

/// Matched points of two images of one panorama.
struct LinkedPoints {
  /// The two images, as positions in the list of the images of the panorama.
  int i = 0;
  int j = 0;
  /// From image j to image i.
  Matrix3 homography = Matrix3::Identity();
  /// Matched points in pixels; column k of both matrices belongs together.
  Eigen::Matrix2Xd points_i;
  Eigen::Matrix2Xd points_j;

  /// @return Number of matches.
  [[nodiscard]] int count() const noexcept { return static_cast<int>(points_i.cols()); }
};

/// Finds the cameras of all images of a panorama together.
class BundleAdjuster {
 public:
  /// The adjusted cameras, one per image, and the position of the reference image among them.
  struct Result {
    std::vector<Camera> cameras;
    int reference = 0;
  };

  virtual ~BundleAdjuster() = default;
  BundleAdjuster(const BundleAdjuster&) = delete;
  BundleAdjuster(BundleAdjuster&&) = delete;
  BundleAdjuster& operator=(const BundleAdjuster&) = delete;
  BundleAdjuster& operator=(BundleAdjuster&&) = delete;

  /// Cameras of one panorama.
  /// @param links Matched points of all linked pairs of the panorama.
  /// @param sizes Size of each image.
  /// @param log Gets the messages about the steps.
  /// @return One camera per image, and the reference image.
  [[nodiscard]] virtual Result adjust(const std::vector<LinkedPoints>& links, const std::vector<ImageSize>& sizes,
                                      MessageLog& log) const = 0;

  /// All panoramas of an image set; images without links are left out.
  /// @param images All images of the set.
  /// @param links Verified pairs with their inliers.
  /// @param components Number of the connected component of each image, from ImageMatcher.
  /// @param log Gets the messages; those of a panorama stay together.
  /// @return The panoramas with at least two images.
  [[nodiscard]] std::vector<Panorama> adjust_all(const std::vector<Image>& images, const std::vector<ImagePair>& links,
                                                 const std::vector<int>& components, MessageLog& log) const;

  /// Adjuster chosen by the setting panorama.cameraMotion.
  /// @param settings Settings of the user; the adjuster keeps what it needs.
  /// @return A RotatingAdjuster or a FlatAdjuster.
  [[nodiscard]] static std::unique_ptr<BundleAdjuster> create(const Settings& settings);

 protected:
  BundleAdjuster() = default;

  /// Number of matches between every two images.
  /// @param links Matched points of all linked pairs.
  /// @param image_count Number of images of the panorama.
  /// @return Symmetric matrix with one row and column per image.
  [[nodiscard]] static Eigen::MatrixXi match_counts(const std::vector<LinkedPoints>& links, int image_count);
  /// Image with the most matches.
  /// @param counts Result of match_counts().
  /// @return Position of the image; the first one if several are equal.
  [[nodiscard]] static int best_connected(const Eigen::MatrixXi& counts);
};

}  // namespace autopanostitch
