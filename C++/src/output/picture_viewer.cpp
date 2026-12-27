#include "output/picture_viewer.h"

#include <algorithm>
#include <cstdlib>
#include <fstream>

#include "output/image_writer.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
// after windows.h
#include <shellapi.h>
#endif

namespace autopanostitch {

void PictureViewer::show(const std::string& title, const std::vector<Picture>& pictures, MessageLog& log) {
  constexpr int most_jpeg = 65500;
  std::string folder_name = title;
  std::ranges::replace_if(
      folder_name, [](char c) { return std::string{"<>:\"/\\|?*' "}.find(c) != std::string::npos; }, '_');
  const std::filesystem::path folder = std::filesystem::temp_directory_path() / "AutoPanoStitch" / folder_name;
  std::filesystem::create_directories(folder);
  const auto escaped = [](const std::string& text) {
    std::string result;
    for (const char c : text) {
      if (c == '<') {
        result += "&lt;";
      } else if (c == '&') {
        result += "&amp;";
      } else {
        result += c;
      }
    }
    return result;
  };
  std::ofstream page{folder / "index.html"};
  page << "<!DOCTYPE html><html><head><meta charset=\"utf-8\"><title>" << escaped(title)
       << "</title><style>body{font-family:sans-serif;margin:1em}img{max-width:100%}</style></head><body><h1>"
       << escaped(title) << "</h1>\n";
  for (std::size_t k = 0; k < pictures.size(); ++k) {
    const Raster& image = pictures[k].image;
    const std::string name =
        std::to_string(k + 1) + (std::max(image.height(), image.width()) > most_jpeg ? ".png" : ".jpg");
    ImageWriter{90}.write(image, folder / name);
    page << "<h2>" << escaped(pictures[k].caption) << "</h2><a href=\"" << name << "\"><img src=\"" << name
         << "\"></a>\n";
  }
  page << "</body></html>\n";
  page.close();
  log.add("{} (web browser): {}\n", title, (folder / "index.html").string());
  open(folder / "index.html");
}

void PictureViewer::open(const std::filesystem::path& file) {
#ifdef _WIN32
  ShellExecuteW(nullptr, L"open", file.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
#else
#ifdef __APPLE__
  const std::string program = "open";
#else
  const std::string program = "xdg-open";
#endif
  const std::string command = program + " '" + file.string() + "' > /dev/null 2>&1 &";  // the name has no quotes
  if (std::system(command.c_str()) != 0) return;                                        // no viewer: the file stays
#endif
}

}  // namespace autopanostitch
