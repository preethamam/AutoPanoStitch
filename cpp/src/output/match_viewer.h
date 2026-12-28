#pragma once

#include <string>
#include <vector>

#include "autopanostitch/image.h"
#include "autopanostitch/image_pair.h"
#include "autopanostitch/message_log.h"
#include "output/painter.h"

namespace autopanostitch {

/// Shows the links between the images of a set.
class MatchViewer {
 public:
  /// All matches and the inliers of each linked pair.
  /// @param set Name of the image set, for the title.
  /// @param images All images of the set.
  /// @param candidates Pairs that were checked, with all their matches.
  /// @param links Verified pairs with their inliers.
  /// @param log Gets the place of the page.
  static void show_matches(const std::string& set, const std::vector<Image>& images,
                           const std::vector<ImagePair>& candidates, const std::vector<ImagePair>& links,
                           MessageLog& log);
  /// Number of matches of all pairs, and the linked images as a graph.
  /// @param set Name of the image set, for the title.
  /// @param links Verified pairs with their inliers.
  /// @param image_count Number of images.
  /// @param log Gets the place of the page.
  static void show_graph(const std::string& set, const std::vector<ImagePair>& links, int image_count, MessageLog& log);

 private:
  /// Two images side by side with lines between their matches.
  /// @param first First image.
  /// @param second Second image.
  /// @param matches Matches between them.
  /// @return The picture.
  [[nodiscard]] static Raster draw_matches(const Image& first, const Image& second, const std::vector<Match>& matches);
  /// Table of all image pairs; the color of a cell shows the number of matches.
  /// @param links Verified pairs with their inliers.
  /// @param image_count Number of images.
  /// @return The picture.
  [[nodiscard]] static Raster draw_table(const std::vector<ImagePair>& links, int image_count);
  /// The images on a circle with a line for each link.
  /// @param links Verified pairs with their inliers.
  /// @param image_count Number of images.
  /// @return The picture.
  [[nodiscard]] static Raster draw_graph(const std::vector<ImagePair>& links, int image_count);
  /// Color between blue (0) and red (1).
  /// @param value Value from 0 to 1.
  /// @return The color.
  [[nodiscard]] static Painter::Ink heat(double value);
};

}  // namespace autopanostitch
