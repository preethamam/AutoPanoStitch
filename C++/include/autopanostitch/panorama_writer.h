#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "autopanostitch/message_log.h"
#include "autopanostitch/panorama_renderer.h"
#include "autopanostitch/settings.h"

namespace autopanostitch {

/// Crops, annotates and saves panoramas.
class PanoramaWriter {
 public:
  /// A panorama and its copies; copies that nobody asked for are empty.
  struct Pictures {
    std::string projection;
    Raster panorama;
    Raster annotated;
    Raster cropped;
  };

  explicit PanoramaWriter(const Settings& settings);

  /// Add the annotated and the cropped copy to a panorama.
  [[nodiscard]] Pictures finish(RenderedPanorama panorama, MessageLog& log) const;

  /// Save the pictures as <projection>[_cropped|_annotated]<ending>.<format> and return the files.
  std::vector<std::filesystem::path> save(const Pictures& pictures, const std::string& ending, MessageLog& log) const;

  /// Copy files of a projection under its second name.
  static void copy(const std::vector<std::filesystem::path>& files, const std::string& projection,
                   const std::string& name);

 private:
  OutputSettings output_;
  std::filesystem::path folder_;
  bool is_white_;
};

}  // namespace autopanostitch
