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
  struct Picture {
    std::string caption;
    Raster image;
  };

  static void show(const std::string& title, const std::vector<Picture>& pictures, MessageLog& log);

 private:
  static void open(const std::filesystem::path& file);
};

}  // namespace autopanostitch
