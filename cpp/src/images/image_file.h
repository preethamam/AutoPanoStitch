#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "autopanostitch/raster.h"
#include "images/deep_raster.h"

namespace autopanostitch {

class ToneRange;

/// Reads JPEG, PNG and TIFF files as RGB images. The content decides the format, not the
/// extension.
class ImageFile {
 public:
  /// The file is not opened before read().
  /// @param path Path of the file.
  explicit ImageFile(std::filesystem::path path);
  /// Image file that is in the memory already.
  /// @param path Name of the image for the messages.
  /// @param bytes Contents of the file.
  ImageFile(std::filesystem::path path, std::vector<std::uint8_t> bytes);

  /// So many bytes from the start are enough for can_be_deep().
  static constexpr std::size_t head_size = 26;

  /// Decode the image; `auto_orientation` turns it upright with its EXIF data.
  /// @param auto_orientation Whether the EXIF orientation is applied.
  /// @param tones Brightness range that 16-bit images are reduced to; nullptr: all 65536 values. Images with 8 bits
  /// never change.
  /// @return RGB image. A file that cannot be read throws an error.
  [[nodiscard]] Raster read(bool auto_orientation, const ToneRange* tones = nullptr) const;

  /// Decode an image with 16 bits per channel, without its orientation.
  /// @return RGB image; empty if the image has another number of bits. A damaged file throws an error.
  [[nodiscard]] DeepRaster read_deep() const;

  /// Whether the image may have 16 bits per channel.
  /// @return true for PNG files with 16 bits and for all TIFF files.
  [[nodiscard]] bool can_be_deep() const;

  /// Read a file without decoding it.
  /// @param path Path of the file.
  /// @param most Read only so many bytes from the start; empty: the whole file.
  /// @return Contents of the file. A file that cannot be opened throws an error.
  [[nodiscard]] static std::vector<std::uint8_t> content(const std::filesystem::path& path,
                                                         std::optional<std::size_t> most = {});

  /// @return Extensions of the supported formats, in lower case.
  [[nodiscard]] static const std::vector<std::string>& extensions();
  /// Extension of a file.
  /// @param path Path of the file.
  /// @return The extension in lower case, with the dot.
  [[nodiscard]] static std::string extension(const std::filesystem::path& path);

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
  /// The formats that can be read.
  enum class Format { jpeg, png, tiff };

  /// Contents of the file, from the memory or the disk.
  /// @param storage Keeps the contents if they come from the disk.
  /// @return The contents.
  [[nodiscard]] std::span<const std::uint8_t> bytes(std::vector<std::uint8_t>& storage) const;
  /// Find the format by the first bytes.
  /// @param bytes Contents of the file.
  /// @return The format; an unknown one throws an error.
  [[nodiscard]] Format format(std::span<const std::uint8_t> bytes) const;
  /// Decode an image with 16 bits per channel.
  /// @param bytes Contents of the file.
  /// @param format Format of the file.
  /// @param orientation Gets the EXIF orientation.
  /// @return RGB image; empty if the image has another number of bits.
  [[nodiscard]] DeepRaster read_deep(std::span<const std::uint8_t> bytes, Format format, int& orientation) const;

  /// Decode the contents of a JPEG file.
  /// @param bytes Contents of the file.
  /// @return RGB image and its orientation.
  [[nodiscard]] Decoded read_jpeg(std::span<const std::uint8_t> bytes) const;
  /// Decode the contents of a PNG file.
  /// @param bytes Contents of the file.
  /// @return RGB image; its orientation is always 1.
  [[nodiscard]] Decoded read_png(std::span<const std::uint8_t> bytes) const;
  /// Decode the contents of a TIFF file.
  /// @param bytes Contents of the file.
  /// @return RGB image and its orientation.
  [[nodiscard]] Decoded read_tiff(std::span<const std::uint8_t> bytes) const;
  /// Throw an error with the name of the file.
  /// @param reason End of the message.
  [[noreturn]] void fail(const char* reason) const;

  std::filesystem::path path_;
  /// Contents of the file; empty: read() reads them from the disk.
  std::optional<std::vector<std::uint8_t>> bytes_;
};

}  // namespace autopanostitch
