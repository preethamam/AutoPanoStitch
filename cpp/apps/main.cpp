#include <chrono>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "autopanostitch/image_set.h"
#include "autopanostitch/process_exit.h"
#include "autopanostitch/settings.h"
#include "autopanostitch/stitcher.h"

/// Command line program: stitches the image sets of a folder with the settings of a file.
///
/// Examples for PowerShell, in the folder C++ after building the preset "release":
///
///     $app = ".\build\release\bin\autopanostitch.exe"
///
///     & $app ..\inputs.yaml                                # stitch all image sets
///     & $app ..\inputs.yaml --list                         # show the image sets and their numbers
///     & $app ..\inputs.yaml --sets 1,5,8-10                # stitch only these image sets
///     & $app ..\inputs.yaml --panorama.projection planar   # change a setting
///     & $app --help                                        # show all options

namespace {

constexpr const char* usage = R"(Stitches the images of each folder to panoramas.

Usage: autopanostitch [settings file] [options]

  --group.name value   change a setting, for example --panorama.projection planar
  --sets 1,5,8-10      stitch only these image sets (numbers as shown by --list)
  --list               list the image sets and their numbers
  --help               show this text

The settings file is written in YAML; inputs.yaml describes all settings.
)";

/// Numbers from a text such as "1,5,8-10".
/// @param text Numbers and ranges, separated by commas.
/// @param most Largest allowed number.
/// @return The numbers in the order of the text. A wrong text throws a SettingsError.
std::vector<int> parse_numbers(const std::string& text, int most) {
  std::vector<int> numbers;
  std::size_t at = 0;
  while (at <= text.size()) {
    const std::size_t end = std::min(text.find(',', at), text.size());
    const std::string part = text.substr(at, end - at);
    try {
      std::size_t used = 0;
      const int first = std::stoi(part, &used);
      int last = first;
      if (used < part.size() && part[used] == '-') {
        const std::string rest = part.substr(used + 1);
        last = std::stoi(rest, &used);
        used = used == rest.size() ? part.size() : 0;
      }
      if (used != part.size() || first < 1 || last < first || last > most) throw std::out_of_range("");
      for (int number = first; number <= last; ++number) numbers.push_back(number);
    } catch (const std::logic_error&) {
      throw autopanostitch::SettingsError("--sets: \"" + part + "\" is not a number or range from 1 to " +
                                          std::to_string(most) + ".");
    }
    at = end + 1;
  }
  return numbers;
}

/// Reads the settings, stitches the image sets and returns the exit code.
/// @param argc Number of arguments, with the name of the program.
/// @param argv The arguments.
/// @return 0: all image sets were stitched, 1: some failed, 2: wrong settings or another error.
int run(int argc, char* argv[]) {
  using autopanostitch::ImageSet;
  using autopanostitch::Settings;
  using autopanostitch::Stitcher;

  try {
    const auto start = std::chrono::steady_clock::now();
    std::vector<std::string> arguments;
    std::string sets;
    bool lists = false;
    Settings settings;
    for (int k = 1; k < argc; ++k) {
      const std::string argument = argv[k];
      if (argument == "--help" || argument == "-h") {
        std::fputs(usage, stdout);
        return 0;
      }
      if (argument == "--list") {
        lists = true;
      } else if (argument == "--sets" && k + 1 < argc) {
        sets = argv[++k];
      } else if (k == 1 && !argument.starts_with("--")) {
        settings.load(argument);
      } else {
        arguments.push_back(argument);
      }
    }
    settings.apply_arguments(arguments);
    const std::string& set_list = settings.files.set_list.value();
    if (settings.files.image_folder.value().empty() && set_list.empty()) {
      std::fputs(usage, stderr);
      std::fputs("\nThe setting files.imageFolder is missing.\n", stderr);
      return 2;
    }

    const std::filesystem::path root =
        std::filesystem::path{settings.files.image_folder.value()} / settings.files.subfolder.value();
    const std::vector<std::filesystem::path> folders =
        set_list.empty() ? ImageSet::folders(root) : ImageSet::listed_folders(set_list, root);
    if (lists) {
      for (std::size_t k = 0; k < folders.size(); ++k)
        std::printf("%4zu  %s\n", k + 1, folders[k].filename().string().c_str());
      return 0;
    }
    const auto most = static_cast<int>(folders.size());
    if (most == 0)
      throw std::runtime_error("There are no folders with images in " + (set_list.empty() ? root.string() : set_list) +
                               ".");
    const std::vector<int> selected = parse_numbers(sets.empty() ? "1-" + std::to_string(most) : sets, most);

    const Stitcher stitcher{settings, [](std::string_view text) {
                              std::fwrite(text.data(), 1, text.size(), stdout);
                              std::fflush(stdout);
                            }};
    for (const auto& device : stitcher.devices().devices())
      std::printf("GPU %d: %s, %.1f GB free\n", device.index + 1, device.name.c_str(),
                  static_cast<double>(device.free_memory) / 1e9);
    if (stitcher.devices().empty()) std::puts("No GPU: the CPU does all the work.");
    const std::vector<int> failed = stitcher.stitch_all(folders, selected);

    std::printf("Failed image sets: %zu\n", failed.size());
    for (const int number : failed)
      std::printf("  %d %s\n", number, folders[static_cast<std::size_t>(number - 1)].filename().string().c_str());
    std::printf("Total runtime: %.2f seconds\n",
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    return failed.empty() ? 0 : 1;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 2;
  }
}

}  // namespace

int main(int argc, char* argv[]) {
  autopanostitch::ProcessExit::handle_interrupts();
  autopanostitch::ProcessExit::leave(run(argc, argv));
}
