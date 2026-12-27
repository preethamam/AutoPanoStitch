#pragma once

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

#include "autopanostitch/raster.h"

namespace autopanostitch {

/// Writes RGB images as JPEG, PNG or TIFF files.
class ImageWriter {
 public:
  /// `quality` is the one of JPEG files, 1 ... 100.
  explicit ImageWriter(int quality) : quality_{quality} {}

  /// The extension decides the format: .jpg, .png or .tif.
  void write(const Raster& image, const std::filesystem::path& file) const;

  /// JPEG data. The threads compress parts of the image, which become one normal file.
  [[nodiscard]] std::vector<std::uint8_t> jpeg(const Raster& image) const;

 private:
  using Bytes = std::vector<std::uint8_t>;

  [[nodiscard]] Bytes compress(const std::uint8_t* pixels, int height, int width) const;
  [[nodiscard]] static Bytes png(const Raster& image);
  static void write_tiff(const Raster& image, const std::filesystem::path& file);
  static void write_bytes(std::span<const std::uint8_t> bytes, const std::filesystem::path& file);
  /// Position of a segment of a JPEG file, given by its marker.
  [[nodiscard]] static std::size_t find_segment(const Bytes& bytes, std::uint8_t marker);

  int quality_;
};

}  // namespace autopanostitch
