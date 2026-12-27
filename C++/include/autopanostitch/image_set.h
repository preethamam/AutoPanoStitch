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
  [[nodiscard]] static ImageSet load(const std::filesystem::path& folder, const Settings& settings);

  /// Image files of a folder, sorted by name.
  [[nodiscard]] static std::vector<std::filesystem::path> image_files(const std::filesystem::path& folder);

  /// Folders of all image sets inside a folder, sorted by name.
  [[nodiscard]] static std::vector<std::filesystem::path> folders(const std::filesystem::path& folder);

  [[nodiscard]] const std::vector<Image>& images() const noexcept { return images_; }

  /// Release the descriptors, which only the matching needs.
  void drop_descriptors();

 private:
  std::vector<Image> images_;
};

}  // namespace autopanostitch
