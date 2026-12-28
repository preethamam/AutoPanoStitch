#ifndef AUTOPANOSTITCH_TESTS_SYNTHETIC_SCENE_H_
#define AUTOPANOSTITCH_TESTS_SYNTHETIC_SCENE_H_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <utility>
#include <vector>

#include "autopanostitch/camera.h"
#include "autopanostitch/image.h"
#include "autopanostitch/image_pair.h"
#include "autopanostitch/raster.h"
#include "utils/random_stream.h"
#include "utils/rotation.h"

namespace autopanostitch {

/// Images of a known scene: a camera that turns about a vertical axis, and the true matches.
class SyntheticScene {
 public:
  /// Images, keypoints and matches of a camera that turns.
  /// @param angles Direction of each image in degrees.
  /// @param focal Focal length in pixels.
  /// @param size Size of the images.
  /// @param noise Standard deviation of the keypoints in pixels.
  SyntheticScene(const std::vector<double>& angles, double focal, ImageSize size, double noise = 0) {
    RandomStream random{4};
    const auto count = static_cast<int>(angles.size());
    const auto [low, high] = std::ranges::minmax(angles);
    std::vector<Vector3> rays(static_cast<std::size_t>(400 * count));
    for (Vector3& ray : rays) {
      const double azimuth = Rotation::radians(low - 40 + (high - low + 80) * random.uniform());
      ray = {std::sin(azimuth), 0.8 * random.uniform() - 0.4, std::cos(azimuth)};
    }
    std::vector<std::vector<int>> seen(angles.size(), std::vector<int>(rays.size(), -1));
    for (std::size_t i = 0; i < angles.size(); ++i) {
      cameras.emplace_back(focal, size, Rotation::from_vector({0, -Rotation::radians(angles[i]), 0}));
      sizes.push_back(size);
      Image image;
      image.pixels = noise_image(size, i);
      for (std::size_t r = 0; r < rays.size(); ++r) {
        const Vector3 p = cameras[i].intrinsics * cameras[i].rotation * rays[r];
        const Vector2 x = p.hnormalized();
        if (p.z() <= 0 || x.x() < 0 || x.y() < 0 || x.x() > size.width - 1 || x.y() > size.height - 1) continue;
        seen[i][r] = static_cast<int>(image.features.keypoints.size());
        image.features.keypoints.push_back(
            {static_cast<float>(x.x() + noise * normal(random)), static_cast<float>(x.y() + noise * normal(random))});
      }
      images.push_back(std::move(image));
    }
    for (int j = 1; j < count; ++j)
      for (int i = 0; i < j; ++i) {
        ImagePair link{.i = i, .j = j, .matches = {}, .homography = homography(i, j)};
        const auto& a = seen[static_cast<std::size_t>(i)];
        const auto& b = seen[static_cast<std::size_t>(j)];
        for (std::size_t r = 0; r < rays.size(); ++r)
          if (a[r] >= 0 && b[r] >= 0)
            link.matches.push_back({static_cast<std::uint32_t>(a[r]), static_cast<std::uint32_t>(b[r])});
        if (link.matches.size() >= 20) links.push_back(std::move(link));
      }
  }

  /// True homography from image j to image i.
  /// @param i Target image.
  /// @param j Source image.
  /// @return The homography.
  [[nodiscard]] Matrix3 homography(int i, int j) const {
    const Camera& a = cameras[static_cast<std::size_t>(i)];
    const Camera& b = cameras[static_cast<std::size_t>(j)];
    return a.intrinsics * a.rotation * b.rotation.transpose() * b.intrinsics.inverse();
  }

  /// Smooth spots of random colors.
  /// @param size Size of the image.
  /// @param seed Seed of the random numbers.
  /// @return RGB image.
  static Raster noise_image(ImageSize size, std::uint64_t seed) {
    constexpr int step = 15;
    RandomStream random{seed + 100};
    const int columns = size.width / step + 2;
    std::vector<double> spots(static_cast<std::size_t>(3 * columns * (size.height / step + 2)));
    for (double& spot : spots) spot = 60 + 130 * random.uniform();
    Raster image{size.height, size.width, 3};
    for (int y = 0; y < size.height; ++y)
      for (int x = 0; x < size.width; ++x)
        for (int c = 0; c < 3; ++c) {
          const auto at = [&](int row, int column) {
            return spots[static_cast<std::size_t>(3 * (row * columns + column) + c)];
          };
          const double u = static_cast<double>(x % step) / step;
          const double v = static_cast<double>(y % step) / step;
          const int row = y / step;
          const int column = x / step;
          image.row(y)[3 * x + c] =
              static_cast<std::uint8_t>((1 - v) * ((1 - u) * at(row, column) + u * at(row, column + 1)) +
                                        v * ((1 - u) * at(row + 1, column) + u * at(row + 1, column + 1)));
        }
    return image;
  }

  /// Random number with a normal distribution.
  /// @param random Random numbers.
  /// @return Number with mean 0 and standard deviation 1.
  static double normal(RandomStream& random) {
    return std::sqrt(-2 * std::log(1 - random.uniform())) * std::cos(2 * std::numbers::pi * random.uniform());
  }

  std::vector<Image> images;
  std::vector<Camera> cameras;
  std::vector<ImageSize> sizes;
  std::vector<ImagePair> links;
};

}  // namespace autopanostitch

#endif  // AUTOPANOSTITCH_TESTS_SYNTHETIC_SCENE_H_
