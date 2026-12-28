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
  /// The file is not opened before read().
  /// @param path Path of the file.
  explicit ImageFile(std::filesystem::path path);

  /// Decode the image; `auto_orientation` turns it upright with its EXIF data.
  /// @param auto_orientation Whether the EXIF orientation is applied.
  /// @return RGB image. A file that cannot be read throws an error.
  [[nodiscard]] Raster read(bool auto_orientation) const;

  /// Whether the extension belongs to a supported format.
  /// @param path Path of the file.
  /// @return true for .jpg, .jpeg, .png, .tif and .tiff.
  [[nodiscard]] static bool is_supported(const std::filesystem::path& path);

  /// Turn or mirror an image as the EXIF orientation 1 ... 8 says.
  /// @param image Image as it is stored.
  /// @param orientation EXIF orientation; 1: unchanged.
  /// @return The upright image.
  [[nodiscard]] static Raster upright(Raster image, int orientation);

  /// EXIF orientation of a JPEG file, 1 if there is none.
  /// @param bytes Contents of the file.
  /// @return 1 ... 8.
  [[nodiscard]] static int jpeg_orientation(std::span<const std::uint8_t> bytes);

 private:
  /// An image as it is stored, with its EXIF orientation.
  struct Decoded {
    Raster image;
    int orientation = 1;
  };

  /// Decode the contents of a JPEG file.
  /// @param bytes Contents of the file.
  /// @return RGB image and its orientation.
  [[nodiscard]] Decoded read_jpeg(std::span<const std::uint8_t> bytes) const;
  /// Decode the contents of a PNG file.
  /// @param bytes Contents of the file.
  /// @return RGB image; its orientation is always 1.
  [[nodiscard]] Decoded read_png(std::span<const std::uint8_t> bytes) const;
  /// Decode a TIFF file; the library reads it by its path.
  /// @return RGB image and its orientation.
  [[nodiscard]] Decoded read_tiff() const;
  /// Throw an error with the name of the file.
  /// @param reason End of the message.
  [[noreturn]] void fail(const char* reason) const;

  std::filesystem::path path_;
};

}  // namespace autopanostitch
