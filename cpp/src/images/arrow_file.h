#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <istream>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace autopanostitch {

class FlatTable;

/// An Arrow file (stream or file format) with a column of encoded images. The column has the fields "bytes" and
/// "path", as the library "datasets" of Hugging Face saves images. Opening reads only the names, because the images can
/// be many gigabytes on a network drive.
class ArrowFile {
 public:
  /// Open the file and read the names. A file that is damaged, compressed or has no image column throws an error.
  /// @param path Path of the file.
  explicit ArrowFile(std::filesystem::path path);
  /// The same with an open stream, for example of a file in the memory.
  /// @param path Name of the file for the messages.
  /// @param stream Binary stream with the contents of the file.
  ArrowFile(std::filesystem::path path, std::unique_ptr<std::istream> stream);

  /// @return Path of the file.
  [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }
  /// @return Name of every image as it is stored; empty if it has none.
  [[nodiscard]] const std::vector<std::string>& names() const noexcept { return names_; }

  /// Read the content of an image file. Several threads can do this at the same time.
  /// @param row Number of the image, from 0.
  /// @param most Read only so many bytes from the start; empty: the whole file.
  /// @return Content of the image file. Missing data throw an error.
  [[nodiscard]] std::vector<std::uint8_t> read(std::size_t row, std::optional<std::size_t> most) const;

 private:
  /// Place of the image column in the list of all buffers.
  struct Column {
    /// Number of the first of its five buffers; -1: not known yet.
    std::int64_t first = -1;
    /// Bytes per position in the field "bytes".
    int content_width = 0;
    /// Bytes per position in the field "path".
    int name_width = 0;
  };
  /// Place of an image in the file.
  struct Place {
    std::int64_t at = 0;
    std::int64_t size = 0;
  };

  /// Read a part of the file; an error if it is not completely inside of the file.
  /// @param at Position of the first byte.
  /// @param size Number of bytes.
  /// @return The bytes.
  [[nodiscard]] std::vector<std::uint8_t> bytes(std::int64_t at, std::int64_t size) const;
  /// Go through all messages of the file.
  void read_messages();
  /// Find the image column.
  /// @param schema Description of the columns.
  /// @return Its place; an error if there is none.
  [[nodiscard]] static Column find_images(const FlatTable& schema);
  /// Read the names and places of some rows.
  /// @param batch Description of the rows.
  /// @param body Position of their data in the file.
  /// @param column Place of the image column.
  void read_batch(const FlatTable& batch, std::int64_t body, const Column& column);
  /// Read where the values of a column begin and end.
  /// @param at Position of the list in the file.
  /// @param rows Number of values.
  /// @param width Bytes per position, 4 or 8.
  /// @param most Size of the values together.
  /// @return rows + 1 positions that never decrease.
  [[nodiscard]] std::vector<std::int64_t> read_ends(std::int64_t at, std::int64_t rows, int width,
                                                    std::int64_t most) const;

  std::filesystem::path path_;
  std::int64_t size_ = 0;
  std::unique_ptr<std::istream> stream_;
  mutable std::mutex mutex_;
  std::vector<std::string> names_;
  std::vector<Place> places_;
};

}  // namespace autopanostitch
