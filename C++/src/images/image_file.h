#pragma once

#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

#include "autopanostitch/raster.h"

namespace autopanostitch {

/// Reads JPEG, PNG and TIFF files as RGB images. The content decides the format, not the
/// extension.
class ImageFile {
 public:
  explicit ImageFile(std::filesystem::path path);

  /// Decode the image; `auto_orientation` turns it upright with its EXIF data.
  [[nodiscard]] Raster read(bool auto_orientation) const;

  /// Whether the extension belongs to a supported format.
  [[nodiscard]] static bool is_supported(const std::filesystem::path& path);

  /// Turn or mirror an image as the EXIF orientation 1 ... 8 says.
  [[nodiscard]] static Raster upright(Raster image, int orientation);

  /// EXIF orientation of a JPEG file, 1 if there is none.
  [[nodiscard]] static int jpeg_orientation(std::span<const std::uint8_t> bytes);

 private:
  struct Decoded {
    Raster image;
    int orientation = 1;
  };

  [[nodiscard]] Decoded read_jpeg(std::span<const std::uint8_t> bytes) const;
  [[nodiscard]] Decoded read_png(std::span<const std::uint8_t> bytes) const;
  [[nodiscard]] Decoded read_tiff() const;
  [[noreturn]] void fail(const char* reason) const;

  std::filesystem::path path_;
};

}  // namespace autopanostitch
