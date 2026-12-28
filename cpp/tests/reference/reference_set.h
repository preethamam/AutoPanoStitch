#pragma once

#include <string>
#include <vector>

#include "autopanostitch/image.h"
#include "autopanostitch/image_pair.h"
#include "autopanostitch/panorama.h"

namespace autopanostitch {

/// Input and output of every step of the MATLAB program for one image set. Indices start at
/// 0 and the center of the first pixel is (0, 0), as everywhere in the C++ version.
struct ReferenceSet {
  struct Rendered {
    std::string projection;
    int height = 0;
    int width = 0;
    std::vector<double> origin;  // surface position of the first pixel [x y]
    std::vector<double> scale;   // pixels per surface unit [x y]
    std::vector<double> gains;   // N x 3, column by column
    Raster panorama;
  };

  std::vector<Image> images;
  std::vector<ImagePair> pairs;
  std::vector<ImagePair> links;
  std::vector<int> components;
  std::vector<Panorama> adjusted;
  std::vector<Panorama> straight;
  std::vector<Rendered> rendered;

  /// Read a MAT file of version 7 or earlier.
  /// @param file Path of the file.
  /// @return The saved data.
  [[nodiscard]] static ReferenceSet read(const std::string& file);
};

}  // namespace autopanostitch
