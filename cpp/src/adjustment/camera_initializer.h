#pragma once

#include <vector>

#include "autopanostitch/bundle_adjuster.h"

namespace autopanostitch {

/// Start values of the cameras: one focal length for all, and rotations chained along the
/// strongest links.
class CameraInitializer {
 public:
  /// The start values.
  struct Result {
    std::vector<Camera> cameras;
    /// Homography from each image to the seed image.
    std::vector<Matrix3> to_seed;
  };

  /// Takes the method for the focal length from the settings.
  /// @param settings Settings of the user; the needed values are copied.
  explicit CameraInitializer(const AdjustmentSettings& settings);

  /// Start values of all images of a panorama. The camera of the image `seed` has no rotation.
  /// @param links Matched points of all linked pairs.
  /// @param sizes Size of each image.
  /// @param seed Image whose camera defines the world.
  /// @param log Gets the messages.
  /// @return The cameras, and the homographies to the seed image.
  [[nodiscard]] Result initialize(const std::vector<LinkedPoints>& links, const std::vector<ImageSize>& sizes, int seed,
                                  MessageLog& log) const;

  /// Homography from image `from` to image `to`; not finite if they are not linked.
  /// @param links Matched points of all linked pairs.
  /// @param to Target image.
  /// @param from Source image.
  /// @return Homography that maps pixels of `from` to pixels of `to`.
  [[nodiscard]] static Matrix3 homography(const std::vector<LinkedPoints>& links, int to, int from);

 private:
  /// Linked images of each image in the tree with the most matches.
  /// @param links Matched points of all linked pairs.
  /// @param image_count Number of images.
  /// @return List of the neighbors in the tree, for each image.
  [[nodiscard]] static std::vector<std::vector<int>> strongest_tree(const std::vector<LinkedPoints>& links,
                                                                    int image_count);
  /// Rotation from camera j to camera i that explains a homography best.
  /// @param homography Homography from image j to image i.
  /// @param size_i Size of image i.
  /// @param size_j Size of image j.
  /// @param focal Focal length of both cameras in pixels.
  /// @return The closest rotation.
  [[nodiscard]] static Matrix3 relative_rotation(const Matrix3& homography, ImageSize size_i, ImageSize size_j,
                                                 double focal);
  /// Log how well the chained rotations agree with the homographies of all links.
  /// @param result The start values.
  /// @param links Matched points of all linked pairs.
  /// @param sizes Size of each image.
  /// @param log Gets the messages.
  static void report(const Result& result, const std::vector<LinkedPoints>& links, const std::vector<ImageSize>& sizes,
                     MessageLog& log);

  std::string focal_method_;
  bool is_verbose_;
};

}  // namespace autopanostitch
