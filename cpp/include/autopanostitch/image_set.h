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
  /// @param folder Folder with image files, one HDF5 file or Arrow files.
  /// @param settings Settings of the user; the groups images, features and panorama matter.
  /// @return The images, sorted by name without regard to case.
  [[nodiscard]] static ImageSet load(const std::filesystem::path& folder, const Settings& settings);

  /// Folders of all image sets inside a folder, sorted by name.
  /// @param folder Folder that holds one subfolder per image set.
  /// @return Full paths. The numbers of the image sets are the positions in this list, from 1.
  [[nodiscard]] static std::vector<std::filesystem::path> folders(const std::filesystem::path& folder);

  /// Read the folders of image sets from a text file with one folder per line. Empty lines and lines that start with #
  /// are left out. A wrong file throws a SettingsError.
  /// @param file The text file.
  /// @param root Folder at which relative folders start.
  /// @return The folders in the order of the file.
  [[nodiscard]] static std::vector<std::filesystem::path> listed_folders(const std::filesystem::path& file,
                                                                         const std::filesystem::path& root);

  /// @return The images, sorted by file name.
  [[nodiscard]] const std::vector<Image>& images() const noexcept { return images_; }

  /// Release the descriptors, which only the matching needs.
  void drop_descriptors();

 private:
  std::vector<Image> images_;
};

}  // namespace autopanostitch
