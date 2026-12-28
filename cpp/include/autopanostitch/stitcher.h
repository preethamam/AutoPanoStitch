#pragma once

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "autopanostitch/bundle_adjuster.h"
#include "autopanostitch/device_pool.h"
#include "autopanostitch/feature_matcher.h"
#include "autopanostitch/image_matcher.h"
#include "autopanostitch/image_set.h"
#include "autopanostitch/message_log.h"
#include "autopanostitch/panorama.h"
#include "autopanostitch/panorama_writer.h"
#include "autopanostitch/settings.h"
#include "autopanostitch/straightener.h"

namespace autopanostitch {

/// Runs all steps from the images to the panoramas.
///
///     Stitcher stitcher{settings};
///     stitcher.stitch("images/Church", 1);
class Stitcher {
 public:
  /// One panorama of an image set.
  struct Result {
    /// The images and their cameras.
    Panorama panorama;
    /// One entry per projection, if they were asked for.
    std::vector<PanoramaWriter::Pictures> pictures;
  };

  /// `sink` gets the messages, for example to print them.
  /// @param settings Settings of the user; the stitcher keeps a copy.
  /// @param sink Function that receives each message; empty: no messages.
  explicit Stitcher(Settings settings, MessageLog::Sink sink = {});

  /// Stitch the images of one folder. `number` is a part of the file names.
  /// @param folder Folder with the images.
  /// @param number Number of the image set.
  /// @param keeps_pictures true: return the pictures as well, which needs memory.
  /// @return The panoramas; an exception reports an image set that cannot be stitched.
  std::vector<Result> stitch(const std::filesystem::path& folder, int number, bool keeps_pictures = false) const;

  /// Stitch several image sets at the same time. `selected` holds the numbers of
  /// the folders, from 1. An error stops only its own set; the numbers of these are returned.
  /// @param folders Folders from ImageSet::folders().
  /// @param selected Numbers of the image sets to stitch.
  /// @return Numbers of the image sets that failed.
  std::vector<int> stitch_all(const std::vector<std::filesystem::path>& folders, std::vector<int> selected) const;

  /// @return The GPUs that the stitcher uses.
  [[nodiscard]] const DevicePool& devices() const noexcept { return *devices_; }

 private:
  /// The same with the messages in a given log.
  /// @param folder Folder with the images.
  /// @param number Number of the image set.
  /// @param keeps_pictures true: return the pictures as well.
  /// @param log Gets the messages.
  /// @return The panoramas of the image set.
  std::vector<Result> stitch(const std::filesystem::path& folder, int number, bool keeps_pictures,
                             MessageLog& log) const;
  /// Draw and save one panorama in all wanted projections. Second names of a projection give the same picture, which is
  /// only copied.
  /// @param set Name of the image set.
  /// @param images All images of the set.
  /// @param panorama Images and cameras of the panorama.
  /// @param number Number of the image set.
  /// @param keeps_pictures true: return the pictures as well.
  /// @param log Gets the messages.
  /// @return The panorama, with its pictures if they are kept.
  [[nodiscard]] Result draw(const std::string& set, const std::vector<Image>& images, Panorama panorama, int number,
                            bool keeps_pictures, MessageLog& log) const;
  /// Show a panorama and its copies in the browser.
  /// @param pictures The panorama and its copies.
  /// @param title Title of the page.
  /// @param log Gets the place of the page.
  void show(const PanoramaWriter::Pictures& pictures, const std::string& title, MessageLog& log) const;
  /// Whether an image set was stitched; errors go to the log.
  /// @param folder Folder with the images.
  /// @param number Number of the image set.
  /// @param log Gets the messages.
  /// @return false: an error stopped the image set.
  bool try_stitch(const std::filesystem::path& folder, int number, MessageLog& log) const;
  /// Number of small image sets at the same time.
  /// @param log Gets a message if the free memory limits the number.
  /// @return The setting parallel.imageSets, or for "auto" a number from the GPUs and the free memory.
  [[nodiscard]] int sets_at_once(MessageLog& log) const;
  /// The wanted projections; "all" stands for every one, and for "planar" if the scene is flat.
  /// @param is_planar Whether the scene is flat.
  /// @return Names of the projections.
  [[nodiscard]] std::vector<std::string> projections(bool is_planar) const;

  Settings settings_;
  MessageLog::Sink sink_;
  std::unique_ptr<DevicePool> devices_;
  std::unique_ptr<FeatureMatcher> feature_matcher_;
  ImageMatcher image_matcher_;
  std::unique_ptr<BundleAdjuster> adjuster_;
  Straightener straightener_;
  PanoramaWriter writer_;
};

}  // namespace autopanostitch
