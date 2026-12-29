#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "images/image_file.h"

namespace autopanostitch {

/// Where the images of a set come from: loose files, an HDF5 file or Arrow files. Containers hold the original image
/// files byte for byte, so an image gives the same pixels wherever it is stored.
class ImageSource {
 public:
  virtual ~ImageSource() = default;
  ImageSource(const ImageSource&) = delete;
  ImageSource(ImageSource&&) = delete;
  ImageSource& operator=(const ImageSource&) = delete;
  ImageSource& operator=(ImageSource&&) = delete;

  /// Find the images of a folder: loose images first, then an HDF5 file (.h5, .hdf5), then Arrow files (.arrow), also
  /// those in a subfolder named train.
  /// @param folder Folder of the image set.
  /// @return The source; it has no images if the folder has none. A damaged container throws an error.
  [[nodiscard]] static std::unique_ptr<ImageSource> open(const std::filesystem::path& folder);

  /// Count the images of a folder.
  /// @param folder Folder of the image set.
  /// @return Number of images; 0 if they cannot be read, which is reported when the set is stitched.
  [[nodiscard]] static std::size_t count(const std::filesystem::path& folder);

  /// Order of file names: without regard to case, as Windows lists them.
  /// @param a First name.
  /// @param b Second name.
  /// @return Whether a comes before b.
  [[nodiscard]] static bool comes_before(const std::string& a, const std::string& b);

  /// @return Number of images.
  [[nodiscard]] std::size_t size() const noexcept { return order_.size(); }
  /// File name of an image; the images are sorted by it.
  /// @param index Number of the image, from 0.
  /// @return The name with its extension.
  [[nodiscard]] const std::string& name(std::size_t index) const { return names_.at(order_.at(index)); }

  /// Read the content of an image file without decoding it. Several threads can do this at the same time.
  /// @param index Number of the image, from 0.
  /// @param most Read only so many bytes from the start; empty: the whole file.
  /// @return Image file in the memory. Missing data throw an error.
  [[nodiscard]] ImageFile image(std::size_t index, std::optional<std::size_t> most = {}) const;

 protected:
  /// @param names File names in the order of the storage.
  explicit ImageSource(std::vector<std::string> names);

  /// Content of an image file.
  struct Content {
    /// Path for the messages; that of an image in a container does not exist on the disk.
    std::filesystem::path path;
    std::vector<std::uint8_t> bytes;
  };

  /// Read the content of an image file.
  /// @param stored Position in the storage.
  /// @param most Largest number of bytes; empty: the whole file.
  /// @return Path and content.
  [[nodiscard]] virtual Content read(std::size_t stored, std::optional<std::size_t> most) const = 0;

  /// @return File names in the order of the storage.
  [[nodiscard]] const std::vector<std::string>& stored_names() const noexcept { return names_; }

 private:
  std::vector<std::string> names_;
  /// Position in the storage of every image, sorted by name.
  std::vector<std::size_t> order_;
};

}  // namespace autopanostitch
