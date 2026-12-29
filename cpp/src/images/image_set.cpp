#include "autopanostitch/image_set.h"

#include <tbb/parallel_for.h>

#include <algorithm>
#include <fstream>
#include <optional>
#include <string>
#include <utility>

#include "autopanostitch/feature_detector.h"
#include "images/image_resizer.h"
#include "images/image_source.h"
#include "images/tone_range.h"

namespace autopanostitch {
std::vector<std::filesystem::path> ImageSet::folders(const std::filesystem::path& folder) {
  std::vector<std::filesystem::path> found;
  for (const auto& entry : std::filesystem::directory_iterator{folder})
    if (entry.is_directory()) found.push_back(entry.path());
  // Capital letters first, as MATLAB lists folders: the numbers are part of the file names
  std::ranges::sort(found, {}, [](const std::filesystem::path& path) { return path.filename().u8string(); });
  return found;
}

std::vector<std::filesystem::path> ImageSet::listed_folders(const std::filesystem::path& file,
                                                            const std::filesystem::path& root) {
  std::ifstream stream{file};
  if (!stream) throw SettingsError("Cannot read the list of image sets " + file.string() + ".");
  std::vector<std::filesystem::path> found;
  std::string line;
  for (int number = 1; std::getline(stream, line); ++number) {
    if (number == 1 && line.starts_with("\xEF\xBB\xBF")) line.erase(0, 3);  // mark of UTF-8 files
    constexpr const char* blank = " \t\r";
    const std::size_t start = line.find_first_not_of(blank);
    if (start == std::string::npos || line[start] == '#') continue;
    std::string name = line.substr(start, line.find_last_not_of(blank) - start + 1);
    std::ranges::replace(name, '\\', '/');
    std::filesystem::path folder = root / name;
    if (!std::filesystem::is_directory(folder))
      throw SettingsError(file.string() + ", line " + std::to_string(number) + ": there is no folder " +
                          folder.string() + ".");
    found.push_back(std::move(folder));
  }
  return found;
}

ImageSet ImageSet::load(const std::filesystem::path& folder, const Settings& settings) {
  const std::unique_ptr<ImageSource> source = ImageSource::open(folder);
  const std::optional<ToneRange> tones = ToneRange::of(*source);
  const std::unique_ptr<FeatureDetector> detector = FeatureDetector::create(settings.features);
  ImageSet set;
  set.images_.resize(source->size());

  tbb::parallel_for(std::size_t{0}, source->size(), [&](std::size_t i) {
    Image& image = set.images_[i];
    image.name = source->name(i);
    Raster original = source->image(i).read(settings.images.auto_orientation, tones ? &*tones : nullptr);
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
