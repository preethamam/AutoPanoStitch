#pragma once

#include <limits>
#include <memory>
#include <span>
#include <vector>

#include "autopanostitch/camera.h"
#include "autopanostitch/matrix.h"

namespace autopanostitch {

class Projection;
struct RayTable;
struct ImageFrame;

/// The surface of a panorama, unrolled into pixels: it maps canvas pixels to the images and
/// directions to canvas pixels. The center of the first pixel is (0, 0).
class Canvas {
 public:
  std::shared_ptr<const Projection> projection;
  ImageSize size;
  /// Surface position of the first pixel.
  Vector2 origin = Vector2::Zero();
  /// Pixels per surface unit.
  Vector2 scale = Vector2::Ones();
  /// Maps rays to pixels, for each image.
  std::vector<Matrix3> to_image;
  std::vector<ImageSize> image_sizes;
  /// true: pixels far from the optical axis of an image weigh less.
  bool weighs_angle = true;
  /// Pixels of a full turn, infinite without wrap-around.
  double period = std::numeric_limits<double>::infinity();
  /// Border pixels that do not shrink with the panorama.
  double edge_pad = 0;

  [[nodiscard]] int image_count() const noexcept { return static_cast<int>(to_image.size()); }

  /// Canvas position of a ray, not finite if the projection does not show it.
  [[nodiscard]] Vector2 position(const Vector3& ray) const;

  /// Rays through the canvas pixels at the columns x and the rows y, for one image.
  [[nodiscard]] RayTable rays(int image, std::span<const double> x, std::span<const double> y) const;
  /// Whether rays() gives the same for all images.
  [[nodiscard]] bool shares_rays() const;

  /// Mapping from the rays to one image.
  [[nodiscard]] ImageFrame frame(int image) const;
};

}  // namespace autopanostitch
