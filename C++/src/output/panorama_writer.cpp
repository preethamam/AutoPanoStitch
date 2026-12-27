#include "autopanostitch/panorama_writer.h"

#include <tbb/parallel_for.h>

#include <algorithm>
#include <array>
#include <cmath>

#include "output/image_writer.h"
#include "output/panorama_annotator.h"
#include "output/panorama_cropper.h"
#include "utils/stopwatch.h"

namespace autopanostitch {

PanoramaWriter::PanoramaWriter(const Settings& settings)
    : output_{settings.output},
      folder_{settings.files.save_folder.value()},
      is_white_{settings.panorama.canvas_color.value() == "white"} {
  if (output_.save && folder_.empty())
    throw SettingsError("Set the setting files.saveFolder, or output.save to false.");
}

PanoramaWriter::Pictures PanoramaWriter::finish(RenderedPanorama panorama, MessageLog& log) const {
  Pictures result;
  result.projection = panorama.projection;
  if (output_.image_outlines || output_.image_numbers) {
    const Stopwatch time;
    result.annotated = PanoramaAnnotator{output_.image_outlines, output_.image_numbers}.annotate(panorama);
    log.add("Annotated in {:.3f} seconds\n", time.seconds());
  }
  if (output_.crop) {
    const Stopwatch time;
    const std::optional<Box> box = PanoramaCropper{output_, is_white_}.find(panorama.picture);
    if (!box) log.warn("Cannot crop the image. It has only background.");
    result.cropped = box ? PanoramaCropper::cut(panorama.picture, *box) : panorama.picture;
    log.add("Cropped in {:.3f} seconds\n", time.seconds());
  }
  result.panorama = std::move(panorama.picture);
  return result;
}

std::vector<std::filesystem::path> PanoramaWriter::save(const Pictures& pictures, const std::string& ending,
                                                        MessageLog& log) const {
  const Stopwatch time;
  std::filesystem::create_directories(folder_);
  struct Item {
    const Raster* picture;
    std::filesystem::path file;
  };
  std::vector<Item> items;
  constexpr int most_jpeg = 65500;
  const std::array<std::pair<const Raster*, const char*>, 3> all{
      {{&pictures.panorama, ""}, {&pictures.cropped, "_cropped"}, {&pictures.annotated, "_annotated"}}};
  for (const auto& [picture, kind] : all) {
    if (picture->empty()) continue;
    const std::string name = pictures.projection + kind + ending;
    std::string format = output_.format;
    if (format == "jpg" && std::max(picture->height(), picture->width()) > most_jpeg) {
      log.warn("JPEG files are limited to {} pixels per side; saving {} as PNG.", most_jpeg, name);
      format = "png";
    }
    items.push_back({picture, folder_ / (name + "." + format)});
  }
  const ImageWriter writer{static_cast<int>(std::lround(output_.jpeg_quality))};
  tbb::parallel_for(std::size_t{0}, items.size(),
                    [&](std::size_t k) { writer.write(*items[k].picture, items[k].file); });
  std::vector<std::filesystem::path> files;
  for (const Item& item : items) files.push_back(item.file);
  log.add("Saved {} file(s) in {:.3f} seconds\n", files.size(), time.seconds());
  return files;
}

void PanoramaWriter::copy(const std::vector<std::filesystem::path>& files, const std::string& projection,
                          const std::string& name) {
  for (const std::filesystem::path& file : files)
    std::filesystem::copy_file(file, file.parent_path() / (name + file.filename().string().substr(projection.size())),
                               std::filesystem::copy_options::overwrite_existing);
}

}  // namespace autopanostitch
