#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "autopanostitch/raster.h"

namespace autopanostitch {

/// Position of a feature in pixels; the center of the first pixel is (0, 0).
struct Keypoint {
  float x = 0;
  float y = 0;
};

/// Descriptors of the features of one image, one after another in memory.
struct Descriptors {
  /// Numbers (or bytes, if binary) per descriptor.
  int length = 0;
  /// true: compared with the Hamming distance, stored in `bits`.
  bool is_binary = false;
  /// Values of descriptors that are not binary.
  std::vector<float> numbers;
  /// Values of binary descriptors.
  std::vector<std::uint8_t> bits;

  /// @return Number of descriptors.
  [[nodiscard]] std::size_t count() const noexcept {
    return length == 0 ? 0 : (is_binary ? bits.size() : numbers.size()) / static_cast<std::size_t>(length);
  }
};

/// Features of one image; keypoint k belongs to descriptor k.
struct Features {
  std::vector<Keypoint> keypoints;
  Descriptors descriptors;
};

/// One input image.
struct Image {
  /// File name with extension.
  std::string name;
  /// RGB image, reduced to the size limits.
  Raster pixels;
  /// Image at its original size; empty unless it is needed for the panorama.
  Raster original;
  /// Keypoints in pixels of `pixels`, with their descriptors.
  Features features;
};

}  // namespace autopanostitch
