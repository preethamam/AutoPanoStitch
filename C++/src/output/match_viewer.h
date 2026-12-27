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
  static void show_matches(const std::string& set, const std::vector<Image>& images,
                           const std::vector<ImagePair>& candidates, const std::vector<ImagePair>& links,
                           MessageLog& log);
  /// Number of matches of all pairs, and the linked images as a graph.
  static void show_graph(const std::string& set, const std::vector<ImagePair>& links, int image_count, MessageLog& log);

 private:
  [[nodiscard]] static Raster draw_matches(const Image& first, const Image& second, const std::vector<Match>& matches);
  [[nodiscard]] static Raster draw_table(const std::vector<ImagePair>& links, int image_count);
  [[nodiscard]] static Raster draw_graph(const std::vector<ImagePair>& links, int image_count);
  /// Color between blue (0) and red (1).
  [[nodiscard]] static Painter::Ink heat(double value);
};

}  // namespace autopanostitch
