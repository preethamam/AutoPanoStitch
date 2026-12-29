#include "autopanostitch/stitcher.h"

#include <tbb/global_control.h>

#include <algorithm>
#include <atomic>
#include <fstream>
#include <map>
#include <mutex>
#include <optional>
#include <thread>

#include "autopanostitch/projection.h"
#include "images/image_source.h"
#include "output/match_viewer.h"
#include "output/painter.h"
#include "output/panorama_cropper.h"
#include "output/picture_viewer.h"
#include "utils/stopwatch.h"
#include "utils/system_memory.h"

namespace autopanostitch {

Stitcher::Stitcher(Settings settings, MessageLog::Sink sink)
    : settings_{std::move(settings)},
      sink_{std::move(sink)},
      devices_{std::make_unique<DevicePool>(settings_.parallel.max_gpus)},
      feature_matcher_{FeatureMatcher::create(settings_, *devices_)},
      image_matcher_{settings_.verification},
      adjuster_{BundleAdjuster::create(settings_)},
      straightener_{settings_.straightening},
      writer_{settings_} {
  if (!sink_) sink_ = [](std::string_view) {};
}

std::vector<Stitcher::Result> Stitcher::stitch(const std::filesystem::path& folder, int number,
                                               bool keeps_pictures) const {
  MessageLog log{sink_};
  return stitch(folder, number, keeps_pictures, log);
}

std::vector<Stitcher::Result> Stitcher::stitch(const std::filesystem::path& folder, int number, bool keeps_pictures,
                                               MessageLog& log) const {
  const Stopwatch total;
  const std::string name = folder.filename().string();
  std::string names;
  for (const std::string& projection : settings_.panorama.projection.value())
    names += (names.empty() ? "" : ", ") + projection;
  log.add("Image set {}: {}\nCamera motion: {} | Projection: {}\n", number, name,
          settings_.panorama.camera_motion.value(), names);

  Stopwatch stage;
  ImageSet set = ImageSet::load(folder, settings_);
  const std::vector<Image>& images = set.images();
  std::size_t features = 0;
  for (const Image& image : images) features += image.features.keypoints.size();
  log.add("Loaded {} images with {} features: {:.3f} seconds\n", images.size(), features, stage.seconds());

  stage = {};
  std::vector<ImagePair> pairs = feature_matcher_->match(images);
  set.drop_descriptors();
  log.add("Matched the features: {:.3f} seconds\n", stage.seconds());

  stage = {};
  const ImageMatcher::Result matched = image_matcher_.match(images, std::move(pairs), log);
  log.add("Matched the images, {} links: {:.3f} seconds\n", matched.links.size(), stage.seconds());
  if (settings_.verification.show_matches)
    MatchViewer::show_matches(name, images, matched.candidates, matched.links, log);
  if (settings_.verification.show_graph)
    MatchViewer::show_graph(name, matched.links, static_cast<int>(images.size()), log);

  stage = {};
  std::vector<Panorama> panoramas = adjuster_->adjust_all(images, matched.links, matched.components, log);
  log.add("Recognized {} panorama(s) and adjusted them: {:.3f} seconds\n", panoramas.size(), stage.seconds());

  stage = {};
  straightener_.straighten(panoramas, log);
  log.add("Straightening: {:.3f} seconds\n", stage.seconds());

  stage = {};
  std::vector<Result> results;
  for (Panorama& panorama : panoramas)
    results.push_back(draw(name, images, std::move(panorama), number, keeps_pictures, log));
  log.add("Rendering and saving: {:.3f} seconds\n", stage.seconds());
  const std::string line(88, '-');
  log.add("{}\nTotal runtime (stitching): {:.3f} seconds\n{}\n\n", line, total.seconds(), line);
  return results;
}

std::vector<std::string> Stitcher::projections(bool is_planar) const {
  const std::vector<std::string>& wanted = settings_.panorama.projection;
  if (std::ranges::find(wanted, "all") == wanted.end()) return wanted;
  if (is_planar) return {"planar"};
  return Projection::names();
}

Stitcher::Result Stitcher::draw(const std::string& set, const std::vector<Image>& images, Panorama panorama, int number,
                                bool keeps_pictures, MessageLog& log) const {
  // Aligned on the reduced images; rendered from the original ones if wanted
  std::vector<const Raster*> pixels;
  std::vector<ImageSize> reduced;
  std::vector<ImageSize> sizes;
  for (const int i : panorama.images) {
    const Image& image = images[static_cast<std::size_t>(i)];
    pixels.push_back(settings_.panorama.full_size ? &image.original : &image.pixels);
    reduced.push_back({image.pixels.height(), image.pixels.width()});
    sizes.push_back({pixels.back()->height(), pixels.back()->width()});
  }
  const std::vector<Camera> cameras = Camera::scaled(panorama.cameras, panorama.reference, reduced, sizes);
  const PanoramaRenderer renderer{
      RenderOptions{settings_, cameras[static_cast<std::size_t>(panorama.reference)].focal()}, *devices_};

  const std::string motion = panorama.motion(settings_.panorama.camera_motion);
  const std::string ending = std::format("_{}_{}_{}_{}", motion, number, panorama.number + 1, set);
  const std::vector<std::string> names = projections(panorama.is_planar());
  Result result;
  struct Drawn {
    std::string name;
    std::vector<std::filesystem::path> files;
  };
  std::map<std::string, Drawn> drawn;  // by the first name of the projection
  for (std::size_t k = 0; k < names.size(); ++k) {
    log.add("\nPanorama {} with {} images | Camera motion: {} | Projection {} of {}: {}\n", panorama.number + 1,
            panorama.images.size(), motion, k + 1, names.size(), names[k]);
    // Second names, such as "equirectangular" for "spherical", give the same picture
    const std::string first = panorama.is_planar() ? "planar"
                              : names[k] == "auto" ? names[k]
                                                   : Projection::create(names[k])->name();
    if (const auto same = drawn.find(first); same != drawn.end()) {
      log.add("Same picture as {}\n", same->second.name);
      if (names[k] != same->second.name &&
          (panorama.is_planar() || Projection::create(same->second.name)->name() == first))
        PanoramaWriter::copy(same->second.files, same->second.name, names[k]);
      continue;
    }
    RenderedPanorama rendered = renderer.render(pixels, cameras, panorama.reference, names[k], log);
    log.add("Panorama: {} x {} pixels\n", rendered.picture.width(), rendered.picture.height());
    // A wide planar panorama becomes cylindrical; "auto" gets the name of its projection
    const std::string actual = rendered.projection;
    if (names[k] != "auto" && actual == first) rendered.projection = names[k];
    const bool is_used = settings_.output.save || settings_.output.show || keeps_pictures;
    if (!is_used) continue;
    PanoramaWriter::Pictures pictures = writer_.finish(std::move(rendered), log);
    Drawn entry{pictures.projection, {}};
    if (settings_.output.save) entry.files = writer_.save(pictures, ending, log);
    if (settings_.output.show)
      show(pictures, std::format("{} panorama {} of {}", pictures.projection, panorama.number + 1, set), log);
    drawn.insert({first, entry});
    drawn.insert({actual, std::move(entry)});
    if (keeps_pictures) result.pictures.push_back(std::move(pictures));
  }
  log.add("\n");
  result.panorama = std::move(panorama);
  return result;
}

void Stitcher::show(const PanoramaWriter::Pictures& pictures, const std::string& title, MessageLog& log) const {
  std::vector<PictureViewer::Picture> shown{{"Panorama", pictures.panorama}};
  if (!pictures.cropped.empty()) shown.push_back({"Cropped", pictures.cropped});
  if (!pictures.annotated.empty()) shown.push_back({"Annotated", pictures.annotated});
  PictureViewer::show(title, shown, log);
}

bool Stitcher::try_stitch(const std::filesystem::path& folder, int number, MessageLog& log) const {
  try {
    static_cast<void>(stitch(folder, number, false, log));
    return true;
  } catch (const std::exception& error) {
    log.warn("image set {} ({}) failed: {}\n", number, folder.filename().string(), error.what());
    return false;
  }
}

int Stitcher::sets_at_once(MessageLog& log) const {
  constexpr double gigabytes_per_set = 5;
  const std::string& setting = settings_.parallel.image_sets;
  if (setting != "auto") return std::stoi(setting);
  const int wanted = 2 * std::max(1, static_cast<int>(devices_->devices().size()));
  const double free = SystemMemory::free_gigabytes();
  const int fitting = std::max(1, static_cast<int>(free / gigabytes_per_set));
  if (free <= 0 || fitting >= wanted) return wanted;
  log.add("{:.0f} GB of memory are free: stitching {} image set(s) at the same time instead of {}.\n", free, fitting,
          wanted);
  return fitting;
}

std::vector<int> Stitcher::stitch_all(const std::vector<std::filesystem::path>& folders,
                                      std::vector<int> selected) const {
  std::optional<tbb::global_control> limit;
  if (settings_.parallel.num_workers > 0)
    limit.emplace(tbb::global_control::max_allowed_parallelism,
                  static_cast<std::size_t>(settings_.parallel.num_workers.value()));

  // The messages also go to log.txt
  std::ofstream file;
  const std::string& log_folder = settings_.files.log_folder.value().empty() ? settings_.files.save_folder.value()
                                                                             : settings_.files.log_folder.value();
  if (settings_.files.write_log && !log_folder.empty()) {
    std::filesystem::create_directories(log_folder);
    file.open(std::filesystem::path{log_folder} / "log.txt");
  }
  MessageLog log{[&](std::string_view text) {
    sink_(text);
    if (file.is_open()) file << text << std::flush;
  }};

  std::vector<int> failed;
  const auto folder_of = [&](int number) -> const std::filesystem::path& {
    return folders.at(static_cast<std::size_t>(number - 1));
  };
  const int at_once = selected.size() > 1 ? std::min(sets_at_once(log), static_cast<int>(selected.size())) : 1;
  if (at_once == 1) {
    for (const int number : selected)
      if (!try_stitch(folder_of(number), number, log)) failed.push_back(number);
  } else {
    // Sets with the most images first, so that no long one is left for the end. The threads
    // below only start the sets; the work of all sets shares the threads of TBB
    std::vector<std::pair<std::size_t, int>> queue;
    for (const int number : selected) queue.emplace_back(ImageSource::count(folder_of(number)), number);
    std::ranges::stable_sort(queue, std::greater{}, &std::pair<std::size_t, int>::first);
    std::mutex mutex;
    std::atomic<std::size_t> next{0};
    std::vector<std::jthread> threads;
    for (int t = 0; t < at_once; ++t) {
      threads.emplace_back([&] {
        for (std::size_t k = next++; k < queue.size(); k = next++) {
          const int number = queue[k].second;
          MessageLog own;  // so that the messages of the sets do not mix
          const bool is_done = try_stitch(folder_of(number), number, own);
          log.append(own);
          const std::scoped_lock lock{mutex};
          if (!is_done) failed.push_back(number);
        }
      });
    }
    threads.clear();  // waits for all sets
  }
  std::ranges::sort(failed);
  return failed;
}

}  // namespace autopanostitch
