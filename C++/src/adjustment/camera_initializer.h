#pragma once

#include <vector>

#include "autopanostitch/bundle_adjuster.h"

namespace autopanostitch {

/// Start values of the cameras: one focal length for all, and rotations chained along the
/// strongest links.
class CameraInitializer {
 public:
  struct Result {
    std::vector<Camera> cameras;
    /// Homography from each image to the seed image.
    std::vector<Matrix3> to_seed;
  };

  explicit CameraInitializer(const AdjustmentSettings& settings);

  [[nodiscard]] Result initialize(const std::vector<LinkedPoints>& links, const std::vector<ImageSize>& sizes, int seed,
                                  MessageLog& log) const;

  /// Homography from image `from` to image `to`; not finite if they are not linked.
  [[nodiscard]] static Matrix3 homography(const std::vector<LinkedPoints>& links, int to, int from);

 private:
  /// Linked images of each image in the tree with the most matches.
  [[nodiscard]] static std::vector<std::vector<int>> strongest_tree(const std::vector<LinkedPoints>& links,
                                                                    int image_count);
  /// Rotation from camera j to camera i that explains a homography best.
  [[nodiscard]] static Matrix3 relative_rotation(const Matrix3& homography, ImageSize size_i, ImageSize size_j,
                                                 double focal);
  static void report(const Result& result, const std::vector<LinkedPoints>& links, const std::vector<ImageSize>& sizes,
                     MessageLog& log);

  std::string focal_method_;
  bool is_verbose_;
};

}  // namespace autopanostitch
