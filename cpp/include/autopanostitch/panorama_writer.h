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

  /// Throws a SettingsError if panoramas have to be saved, but no folder is given.
  /// @param settings Settings of the user; the groups files, panorama and output matter.
  explicit PanoramaWriter(const Settings& settings);

  /// Add the annotated and the cropped copy to a panorama.
  /// @param panorama Panorama from a PanoramaRenderer.
  /// @param log Gets the messages.
  /// @return The panorama with the copies that the settings ask for.
  [[nodiscard]] Pictures finish(RenderedPanorama panorama, MessageLog& log) const;

  /// Save the pictures as <projection>[_cropped|_annotated]<ending>.<format> and return the files.
  /// @param pictures Pictures from finish(); empty ones are skipped.
  /// @param ending Part of the file names after the projection: motion, numbers and image set.
  /// @param log Gets the messages.
  /// @return Paths of the new files.
  std::vector<std::filesystem::path> save(const Pictures& pictures, const std::string& ending, MessageLog& log) const;

  /// Copy files of a projection under its second name.
  /// @param files Files from save().
  /// @param projection Name of the projection in these files.
  /// @param name Name that replaces it in the copies.
  static void copy(const std::vector<std::filesystem::path>& files, const std::string& projection,
                   const std::string& name);

 private:
  OutputSettings output_;
  std::filesystem::path folder_;
  bool is_white_;
};

}  // namespace autopanostitch
