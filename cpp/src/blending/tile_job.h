#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "rendering/pixel_functions.h"
#include "rendering/ray_table.h"

namespace autopanostitch {

/// How the images are combined.
enum class BlendMode {
  seams,    // one image per pixel, mixed at the seams in several bands
  average,  // weighted average in several bands
  linear,   // weighted average
  last,     // the last image is on top
  heaviest  // the image with the largest weight is on top
};

/// One image of a tile. The box is the part of the tile that it covers.
struct TileImage {
  int number = 0;
  PixelView<std::uint8_t> pixels;
  ImageFrame frame;
  float gains[3] = {1, 1, 1};
  const float* block_gains = nullptr;
  int top = 0;
  int left = 0;
  int height = 0;
  int width = 0;
};

/// Everything that a CPU or a GPU needs to blend a tile. Only standard types, because the
/// CUDA compiler reads this file, too.
struct TileJob {
  // Tile with its margins, in canvas pixels
  int top = 0;
  int left = 0;
  int height = 0;
  int width = 0;
  // Part that is written, relative to the tile
  int inner_top = 0;
  int inner_left = 0;
  int inner_height = 0;
  int inner_width = 0;

  BlendMode mode = BlendMode::seams;
  int bands = 1;
  float sigma = 0;
  bool feathers_base = false;
  std::uint8_t background = 0;

  std::vector<TileImage> images;
  std::vector<RayTable> rays;  // one for all images, or one per image
  GridMap label_grid;
  const std::uint16_t* labels = nullptr;
  GridMap gain_grid;
};

/// Rows and columns of the written part that contain image pixels.
struct CoveredLines {
  std::vector<std::uint8_t> rows;
  std::vector<std::uint8_t> columns;
};

}  // namespace autopanostitch
