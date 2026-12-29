#include "images/image_source.h"

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <utility>

#include "images/arrow_file.h"
#include "images/hdf5_file.h"

namespace autopanostitch {
namespace {

/// Finds the files of a folder.
class FolderList {
 public:
  /// List the files with one of some extensions.
  /// @param folder Folder; it may be missing.
  /// @param extensions Extensions in lower case, with the dot.
  /// @return Files, sorted by name.
  static std::vector<std::filesystem::path> files(const std::filesystem::path& folder,
                                                  const std::vector<std::string>& extensions) {
    std::vector<std::filesystem::path> found;
    if (!std::filesystem::is_directory(folder)) return found;
    for (const auto& entry : std::filesystem::directory_iterator{folder})
      if (entry.is_regular_file() && std::ranges::count(extensions, ImageFile::extension(entry.path())) > 0)
        found.push_back(entry.path());
    std::ranges::sort(found);
    return found;
  }

  /// List the Arrow files of an image set.
  /// @param folder Folder of the image set, or the one above a folder named train.
  /// @return Files, sorted by name, without the intermediate results of Hugging Face.
  static std::vector<std::filesystem::path> arrow_files(const std::filesystem::path& folder) {
    for (const std::filesystem::path& place : {folder, folder / "train"}) {
      std::vector<std::filesystem::path> found = files(place, {".arrow"});
      std::erase_if(found, [](const auto& path) { return path.filename().string().starts_with("cache-"); });
      if (!found.empty()) return found;
    }
    return {};
  }

  /// File names without the folders.
  /// @param paths The files.
  /// @return Their names.
  static std::vector<std::string> names(const std::vector<std::filesystem::path>& paths) {
    std::vector<std::string> found;
    for (const std::filesystem::path& path : paths) {
      const std::u8string name = path.filename().u8string();
      found.emplace_back(name.begin(), name.end());
    }
    return found;
  }
};

/// Loose image files in a folder.
class FolderSource final : public ImageSource {
 public:
  /// @param files The files.
  explicit FolderSource(std::vector<std::filesystem::path> files)
      : ImageSource{FolderList::names(files)}, files_{std::move(files)} {}

 private:
  [[nodiscard]] Content read(std::size_t stored, std::optional<std::size_t> most) const override {
    return {files_[stored], ImageFile::content(files_[stored], most)};
  }

  std::vector<std::filesystem::path> files_;
};

/// The images of one HDF5 file.
class Hdf5Source final : public ImageSource {
 public:
  /// @param file The open file.
  explicit Hdf5Source(std::unique_ptr<Hdf5File> file) : ImageSource{file->names()}, file_{std::move(file)} {}

 private:
  [[nodiscard]] Content read(std::size_t stored, std::optional<std::size_t> most) const override {
    return {file_->path() / stored_names()[stored], file_->read(stored, most)};
  }

  std::unique_ptr<Hdf5File> file_;
};

/// The images of several Arrow files, which are the parts of one image set.
class ArrowSource final : public ImageSource {
 public:
  /// @param files The open files in the order of their rows.
  explicit ArrowSource(std::vector<std::unique_ptr<ArrowFile>> files)
      : ImageSource{file_names(files)}, files_{std::move(files)} {}

 private:
  /// Names without folders; a row without a name gets its number.
  /// @param files The open files.
  /// @return One name per row of all files.
  static std::vector<std::string> file_names(const std::vector<std::unique_ptr<ArrowFile>>& files) {
    std::vector<std::string> names;
    for (const auto& file : files) {
      for (const std::string& path : file->names()) {
        const std::size_t slash = path.find_last_of("/\\");
        std::string name = slash == std::string::npos ? path : path.substr(slash + 1);
        if (name.empty()) {
          name = std::to_string(names.size() + 1);
          name.insert(0, name.size() < 6 ? 6 - name.size() : 0, '0');
        }
        names.push_back(std::move(name));
      }
    }
    return names;
  }

  [[nodiscard]] Content read(std::size_t stored, std::optional<std::size_t> most) const override {
    std::size_t row = stored;
    auto file = files_.begin();
    for (; row >= (*file)->names().size(); ++file) row -= (*file)->names().size();
    return {(*file)->path() / stored_names()[stored], (*file)->read(row, most)};
  }

  std::vector<std::unique_ptr<ArrowFile>> files_;
};

}  // namespace

ImageSource::ImageSource(std::vector<std::string> names) : names_{std::move(names)}, order_(names_.size()) {
  std::iota(order_.begin(), order_.end(), std::size_t{0});
  std::ranges::stable_sort(order_, [this](std::size_t a, std::size_t b) { return comes_before(names_[a], names_[b]); });
}

std::unique_ptr<ImageSource> ImageSource::open(const std::filesystem::path& folder) {
  std::vector<std::filesystem::path> loose = FolderList::files(folder, ImageFile::extensions());
  if (loose.empty()) {
    const std::vector<std::filesystem::path> containers = FolderList::files(folder, {".h5", ".hdf5"});
    if (containers.size() > 1)
      throw std::runtime_error("There are several HDF5 files in " + folder.string() + ": only one is allowed.");
    if (!containers.empty()) return std::make_unique<Hdf5Source>(std::make_unique<Hdf5File>(containers.front()));
    std::vector<std::unique_ptr<ArrowFile>> parts;
    for (const std::filesystem::path& path : FolderList::arrow_files(folder))
      parts.push_back(std::make_unique<ArrowFile>(path));
    if (!parts.empty()) return std::make_unique<ArrowSource>(std::move(parts));
  }
  return std::make_unique<FolderSource>(std::move(loose));
}

std::size_t ImageSource::count(const std::filesystem::path& folder) {
  try {
    return open(folder)->size();
  } catch (const std::runtime_error&) {
    return 0;
  }
}

bool ImageSource::comes_before(const std::string& a, const std::string& b) {
  const auto upper = [](std::string text) {
    std::ranges::transform(text, text.begin(),
                           [](char c) { return c >= 'a' && c <= 'z' ? static_cast<char>(c - 32) : c; });
    return text;
  };
  const std::string upper_a = upper(a);
  const std::string upper_b = upper(b);
  return upper_a != upper_b ? upper_a < upper_b : a < b;
}

ImageFile ImageSource::image(std::size_t index, std::optional<std::size_t> most) const {
  Content content = read(order_.at(index), most);
  return ImageFile{std::move(content.path), std::move(content.bytes)};
}

}  // namespace autopanostitch
