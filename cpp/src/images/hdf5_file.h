#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace autopanostitch {

/// An HDF5 file with whole image files. "data" holds the content of all files one after another, "offsets" the start of
/// each file and the end of the last one, and "names" the file names.
class Hdf5File {
 public:
  /// Open the file and read the names. A file that is damaged or has another layout throws an error.
  /// @param path Path of the file.
  explicit Hdf5File(std::filesystem::path path);
  ~Hdf5File();
  Hdf5File(const Hdf5File&) = delete;
  Hdf5File(Hdf5File&&) = delete;
  Hdf5File& operator=(const Hdf5File&) = delete;
  Hdf5File& operator=(Hdf5File&&) = delete;

  /// @return Path of the file.
  [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }
  /// @return File name of every image.
  [[nodiscard]] const std::vector<std::string>& names() const noexcept { return names_; }

  /// Read the content of an image file. Several threads can do this at the same time.
  /// @param index Number of the image, from 0.
  /// @param most Read only so many bytes from the start; empty: the whole file.
  /// @return Content of the image file. Damaged data throw an error.
  [[nodiscard]] std::vector<std::uint8_t> read(std::size_t index, std::optional<std::size_t> most) const;

 private:
  /// Open the parts of the file and check them.
  void open();
  /// Close everything that is open.
  void close() noexcept;
  /// Throw an error with the name of the file.
  /// @param reason End of the message.
  [[noreturn]] void fail(const std::string& reason) const;

  std::filesystem::path path_;
  /// Numbers that the library gives to the open file and its data; -1: not open.
  std::int64_t file_ = -1;
  std::int64_t data_ = -1;
  std::vector<std::int64_t> offsets_;
  std::vector<std::string> names_;
};

}  // namespace autopanostitch
