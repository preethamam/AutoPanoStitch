#ifndef AUTOPANOSTITCH_TESTS_GRID_SCENE_H_
#define AUTOPANOSTITCH_TESTS_GRID_SCENE_H_

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include "autopanostitch/bundle_adjuster.h"
#include "autopanostitch/camera.h"
#include "synthetic_scene.h"
#include "utils/random_stream.h"
#include "utils/rotation.h"

namespace autopanostitch {

/// Matched points of a grid of images, each linked to its neighbors. The points are made for each
/// link on its own, so that a scene with thousands of images takes only seconds.
///
/// The motion is that of the setting panorama.cameraMotion. A rotating camera turns to all sides, with
/// 9 degrees between the columns; 40 columns close the full turn. The others move along a plane, and
/// every image differs a little: "translation" only in its place, "planar" in rotation and scale,
/// "planarSkew" in skew and "planarPerspective" in tilt.
class GridScene {
 public:
  /// Cameras, homographies and matched points of a grid.
  /// @param motion Value of the setting panorama.cameraMotion, not "auto".
  /// @param columns Images per row.
  /// @param rows Rows of images.
  /// @param noise Standard deviation of the points in pixels.
  GridScene(const std::string& motion, int columns, int rows, double noise = 0)
      : sizes(static_cast<std::size_t>(columns * rows), size), is_flat_{motion != "rotating"}, noise_{noise} {
    for (int k = 0; k < columns * rows; ++k) {
      const int row = k / columns;
      const int column = k % columns;
      const double tilt = Rotation::radians(3 * (row - (rows - 1) / 2.0));
      const double pan = -Rotation::radians(9.0 * column);
      cameras.emplace_back(2000, size, Rotation::from_vector({tilt, 0, 0}) * Rotation::from_vector({0, pan, 0}));
      Matrix3 change = Matrix3::Identity();
      if (k > 0) {
        for (int c = 0; c < 3; ++c) {
          if (c < 2 && motion == "translation") continue;
          change(0, c) += between(c < 2 ? 0.02 : 5);
          change(1, c) += between(c < 2 ? 0.02 : 5);
        }
        if (motion == "planar") {
          change(0, 1) = -change(1, 0);
          change(1, 1) = change(0, 0);
        }
        if (motion == "planarPerspective") {
          change(2, 0) += between(1e-5);
          change(2, 1) += between(1e-5);
        }
      }
      Matrix3 shift = Matrix3::Identity();
      shift(0, 2) = 300 * column;
      shift(1, 2) = 220 * row;
      to_first.push_back(shift * change);
    }
    const bool is_closed = !is_flat_ && columns == 40;
    for (const auto& [right, down] : {std::pair{1, 0}, std::pair{0, 1}, std::pair{1, 1}})
      for (int i = 0; i < columns * rows; ++i) {
        const int row = i / columns + down;
        const int column = is_closed ? (i % columns + right) % columns : i % columns + right;
        if (row < rows && column < columns) add_link(i, columns * row + column);
      }
  }

  /// Grid with many images: 1040, or the size in the environment variable AUTOPANOSTITCH_GRID, for
  /// example 100x100. More than 10,000 images take minutes to hours.
  /// @param motion Value of the setting panorama.cameraMotion, not "auto".
  /// @param noise Standard deviation of the points in pixels.
  /// @return The grid.
  [[nodiscard]] static GridScene large(const std::string& motion, double noise = 0) {
    int columns = 40;
    int rows = 26;
    if (const char* value = std::getenv("AUTOPANOSTITCH_GRID")) {
      const std::string text{value};
      columns = std::stoi(text);
      rows = std::stoi(text.substr(text.find('x') + 1));
    }
    return {motion, columns, rows, noise};
  }

  /// Start values: up to 2% error in f and some tenths of a degree in the rotation.
  /// @return One camera per image.
  [[nodiscard]] std::vector<Camera> wrong_cameras() {
    std::vector<Camera> result = cameras;
    for (Camera& camera : result) {
      camera.intrinsics(0, 0) = camera.intrinsics(1, 1) = camera.focal() * (1 + between(0.02));
      const Vector3 turn{between(0.005), between(0.005), between(0.005)};
      camera.rotation = Rotation::from_vector(turn) * camera.rotation;
    }
    return result;
  }

  /// Start values: up to 2 pixels of error in the position.
  /// @return One homography per image.
  [[nodiscard]] std::vector<Matrix3> wrong_homographies() {
    std::vector<Matrix3> result = to_first;
    for (std::size_t k = 1; k < result.size(); ++k) {
      result[k](0, 2) += between(2);
      result[k](1, 2) += between(2);
    }
    return result;
  }

  static constexpr ImageSize size{600, 800};
  std::vector<ImageSize> sizes;
  std::vector<Camera> cameras;
  std::vector<Matrix3> to_first;  // homography from each image to the first one
  std::vector<LinkedPoints> links;

 private:
  /// Random number.
  /// @param limit Largest absolute value.
  /// @return Number from -limit to limit.
  double between(double limit) { return limit * (2 * random_.uniform() - 1); }

  /// Makes the matched points of two images; without enough of them there is no link.
  /// @param i First image.
  /// @param j Second image.
  void add_link(int i, int j) {
    const auto a = static_cast<std::size_t>(i);
    const auto b = static_cast<std::size_t>(j);
    LinkedPoints link{.i = i, .j = j, .homography = {}, .points_i = {}, .points_j = {}};
    link.homography = is_flat_ ? Matrix3{to_first[a].inverse() * to_first[b]}
                               : Matrix3{cameras[a].intrinsics * cameras[a].rotation * cameras[b].rotation.transpose() *
                                         cameras[b].intrinsics.inverse()};
    std::vector<Vector2> points_i;
    std::vector<Vector2> points_j;
    for (int k = 0; k < 150; ++k) {
      const Vector2 from{(size.width - 1) * random_.uniform(), (size.height - 1) * random_.uniform()};
      const Vector2 to = (link.homography * from.homogeneous()).hnormalized();
      if (to.x() < 0 || to.y() < 0 || to.x() > size.width - 1 || to.y() > size.height - 1) continue;
      points_i.emplace_back(to.x() + noise_ * SyntheticScene::normal(random_),
                            to.y() + noise_ * SyntheticScene::normal(random_));
      points_j.emplace_back(from.x() + noise_ * SyntheticScene::normal(random_),
                            from.y() + noise_ * SyntheticScene::normal(random_));
    }
    if (points_i.size() < 8) return;
    link.points_i.resize(2, static_cast<Eigen::Index>(points_i.size()));
    link.points_j.resizeLike(link.points_i);
    for (std::size_t k = 0; k < points_i.size(); ++k) {
      link.points_i.col(static_cast<Eigen::Index>(k)) = points_i[k];
      link.points_j.col(static_cast<Eigen::Index>(k)) = points_j[k];
    }
    links.push_back(std::move(link));
  }

  bool is_flat_;
  double noise_;
  RandomStream random_{7};
};

}  // namespace autopanostitch

#endif  // AUTOPANOSTITCH_TESTS_GRID_SCENE_H_
