#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include "autopanostitch/message_log.h"
#include "autopanostitch/raster.h"

namespace autopanostitch {

/// Shows pictures in the browser: it writes a page to the folder AutoPanoStitch in the
/// temporary folder of the system, opens it and logs its place. A page with the same title is replaced.
class PictureViewer {
 public:
  /// A picture with the text above it.
  struct Picture {
    std::string caption;
    Raster image;
  };

  /// Show some pictures on one page.
  /// @param title Title of the page.
  /// @param pictures Pictures with their captions.
  /// @param log Gets the place of the page.
  static void show(const std::string& title, const std::vector<Picture>& pictures, MessageLog& log);

 private:
  /// Open a file with the standard program of the system.
  /// @param file Path of the file.
  static void open(const std::filesystem::path& file);
};

}  // namespace autopanostitch
