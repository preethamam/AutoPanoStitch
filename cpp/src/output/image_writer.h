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
  /// @param quality Quality of JPEG files.
  explicit ImageWriter(int quality) : quality_{quality} {}

  /// The extension decides the format: .jpg, .png or .tif.
  /// @param image RGB image.
  /// @param file Path of the new file.
  void write(const Raster& image, const std::filesystem::path& file) const;

  /// JPEG data. The threads compress parts of the image, which become one normal file.
  /// @param image RGB image.
  /// @return Contents of the file.
  [[nodiscard]] std::vector<std::uint8_t> jpeg(const Raster& image) const;

 private:
  using Bytes = std::vector<std::uint8_t>;

  /// JPEG data of some rows.
  /// @param pixels First pixel of the rows.
  /// @param height Number of rows.
  /// @param width Number of columns.
  /// @return A complete JPEG file with these rows.
  [[nodiscard]] Bytes compress(const std::uint8_t* pixels, int height, int width) const;
  /// Contents of a PNG file.
  /// @param image RGB image.
  /// @return The bytes of the file.
  [[nodiscard]] static Bytes png(const Raster& image);
  /// Write a TIFF file, as BigTIFF if it is too large for the normal format.
  /// @param image RGB image.
  /// @param file Path of the new file.
  static void write_tiff(const Raster& image, const std::filesystem::path& file);
  /// Write a file and throw an error if that fails.
  /// @param bytes Contents of the file.
  /// @param file Path of the new file.
  static void write_bytes(std::span<const std::uint8_t> bytes, const std::filesystem::path& file);
  /// Position of a segment of a JPEG file, given by its marker.
  /// @param bytes Contents of a JPEG file.
  /// @param marker Second byte of the marker.
  /// @return Position of the first byte of the marker.
  [[nodiscard]] static std::size_t find_segment(const Bytes& bytes, std::uint8_t marker);

  int quality_;
};

}  // namespace autopanostitch
