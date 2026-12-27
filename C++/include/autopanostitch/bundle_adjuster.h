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
  int i = 0;
  int j = 0;
  /// From image j to image i.
  Matrix3 homography = Matrix3::Identity();
  Eigen::Matrix2Xd points_i;
  Eigen::Matrix2Xd points_j;

  [[nodiscard]] int count() const noexcept { return static_cast<int>(points_i.cols()); }
};

/// Finds the cameras of all images of a panorama together.
class BundleAdjuster {
 public:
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
  [[nodiscard]] virtual Result adjust(const std::vector<LinkedPoints>& links, const std::vector<ImageSize>& sizes,
                                      MessageLog& log) const = 0;

  /// All panoramas of an image set; images without links are left out.
  [[nodiscard]] std::vector<Panorama> adjust_all(const std::vector<Image>& images, const std::vector<ImagePair>& links,
                                                 const std::vector<int>& components, MessageLog& log) const;

  /// Adjuster chosen by the setting panorama.cameraMotion.
  [[nodiscard]] static std::unique_ptr<BundleAdjuster> create(const Settings& settings);

 protected:
  BundleAdjuster() = default;

  /// Number of matches between every two images.
  [[nodiscard]] static Eigen::MatrixXi match_counts(const std::vector<LinkedPoints>& links, int image_count);
  /// Image with the most matches.
  [[nodiscard]] static int best_connected(const Eigen::MatrixXi& counts);
};

}  // namespace autopanostitch
