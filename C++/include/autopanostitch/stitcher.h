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
  struct Result {
    Panorama panorama;
    /// One entry per projection, if they were asked for.
    std::vector<PanoramaWriter::Pictures> pictures;
  };

  /// `sink` gets the messages, for example to print them.
  explicit Stitcher(Settings settings, MessageLog::Sink sink = {});

  /// Stitch the images of one folder. `number` is a part of the file names.
  std::vector<Result> stitch(const std::filesystem::path& folder, int number, bool keeps_pictures = false) const;

  /// Stitch several image sets, small ones at the same time. `selected` holds the numbers of
  /// the folders, from 1. An error stops only its own set; the numbers of these are returned.
  std::vector<int> stitch_all(const std::vector<std::filesystem::path>& folders, std::vector<int> selected) const;

  [[nodiscard]] const DevicePool& devices() const noexcept { return *devices_; }

 private:
  std::vector<Result> stitch(const std::filesystem::path& folder, int number, bool keeps_pictures,
                             MessageLog& log) const;
  [[nodiscard]] Result draw(const std::string& set, const std::vector<Image>& images, Panorama panorama, int number,
                            bool keeps_pictures, MessageLog& log) const;
  void show(const PanoramaWriter::Pictures& pictures, const std::string& title, MessageLog& log) const;
  /// Whether an image set was stitched; errors go to the log.
  bool try_stitch(const std::filesystem::path& folder, int number, MessageLog& log) const;
  /// Number of small image sets at the same time.
  [[nodiscard]] int sets_at_once(MessageLog& log) const;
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
