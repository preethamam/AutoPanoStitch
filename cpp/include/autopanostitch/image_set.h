#pragma once

#include <filesystem>
#include <vector>

#include "autopanostitch/image.h"
#include "autopanostitch/settings.h"

namespace autopanostitch {

/// The images of one folder with their features.
class ImageSet {
 public:
  /// Read all images of a folder in parallel, reduce them and extract their features.
  /// @param folder Folder with the images.
  /// @param settings Settings of the user; the groups images, features and panorama matter.
  /// @return The images in the order of image_files().
  [[nodiscard]] static ImageSet load(const std::filesystem::path& folder, const Settings& settings);

  /// Image files of a folder, sorted by name.
  /// @param folder Folder with the images.
  /// @return Full paths of the JPEG, PNG and TIFF files.
  [[nodiscard]] static std::vector<std::filesystem::path> image_files(const std::filesystem::path& folder);

  /// Folders of all image sets inside a folder, sorted by name.
  /// @param folder Folder that holds one subfolder per image set.
  /// @return Full paths. The numbers of the image sets are the positions in this list, from 1.
  [[nodiscard]] static std::vector<std::filesystem::path> folders(const std::filesystem::path& folder);

  /// @return The images, sorted by file name.
  [[nodiscard]] const std::vector<Image>& images() const noexcept { return images_; }

  /// Release the descriptors, which only the matching needs.
  void drop_descriptors();

 private:
  std::vector<Image> images_;
};

}  // namespace autopanostitch
