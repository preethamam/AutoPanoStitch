#include "autopanostitch/image_set.h"

#include <tbb/parallel_for.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

#include "autopanostitch/feature_detector.h"
#include "images/image_file.h"
#include "images/image_resizer.h"

namespace autopanostitch {
namespace {

/// Order of file names: without regard to case, as Windows lists them.
class NameOrder {
 public:
  /// Compare two files by their names.
  /// @param a First file.
  /// @param b Second file.
  /// @return Whether a comes before b.
  bool operator()(const std::filesystem::path& a, const std::filesystem::path& b) const {
    const std::string x = a.filename().string();
    const std::string y = b.filename().string();
    const std::string upper_x = upper(x);
    const std::string upper_y = upper(y);
    return upper_x != upper_y ? upper_x < upper_y : x < y;
  }

 private:
  /// Change the letters a to z to capital ones.
  /// @param text Text to change.
  /// @return The changed text.
  static std::string upper(std::string text) {
    std::ranges::transform(text, text.begin(),
                           [](char c) { return c >= 'a' && c <= 'z' ? static_cast<char>(c - 32) : c; });
    return text;
  }
};

}  // namespace

std::vector<std::filesystem::path> ImageSet::image_files(const std::filesystem::path& folder) {
  std::vector<std::filesystem::path> files;
  for (const auto& entry : std::filesystem::directory_iterator{folder})
    if (entry.is_regular_file() && ImageFile::is_supported(entry.path())) files.push_back(entry.path());
  std::ranges::sort(files, NameOrder{});
  return files;
}

std::vector<std::filesystem::path> ImageSet::folders(const std::filesystem::path& folder) {
  std::vector<std::filesystem::path> found;
  for (const auto& entry : std::filesystem::directory_iterator{folder})
    if (entry.is_directory()) found.push_back(entry.path());
  // Capital letters first, as MATLAB lists folders: the numbers are part of the file names
  std::ranges::sort(found, {}, [](const std::filesystem::path& path) { return path.filename().u8string(); });
  return found;
}

ImageSet ImageSet::load(const std::filesystem::path& folder, const Settings& settings) {
  const std::vector<std::filesystem::path> files = image_files(folder);
  const std::unique_ptr<FeatureDetector> detector = FeatureDetector::create(settings.features);
  ImageSet set;
  set.images_.resize(files.size());

  tbb::parallel_for(std::size_t{0}, files.size(), [&](std::size_t i) {
    Image& image = set.images_[i];
    const std::u8string name = files[i].filename().u8string();
    image.name.assign(name.begin(), name.end());
    Raster original = ImageFile{files[i]}.read(settings.images.auto_orientation);
    if (settings.panorama.full_size) image.original = original;
    image.pixels =
        ImageResizer::reduce_to_limits(std::move(original), settings.images.max_height, settings.images.max_width);
    image.features = detector->extract(image.pixels);
  });
  return set;
}

void ImageSet::drop_descriptors() {
  for (Image& image : images_) image.features.descriptors = Descriptors{};
}

}  // namespace autopanostitch
