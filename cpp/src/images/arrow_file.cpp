#include "images/arrow_file.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <span>
#include <stdexcept>
#include <utility>

namespace autopanostitch {

/// A table in the metadata of an Arrow file, which has the format FlatBuffers. Every access is checked; a position
/// outside of the data throws an error.
class FlatTable {
 public:
  /// @param data Metadata of a message.
  /// @param at Position of the table.
  FlatTable(std::span<const std::uint8_t> data, std::int64_t at)
      : data_{data}, at_{at}, fields_{at - number_at<std::int32_t>(at)} {}

  /// The outermost table.
  /// @param data Metadata of a message.
  /// @return The table.
  [[nodiscard]] static FlatTable root(std::span<const std::uint8_t> data) {
    std::uint32_t at = 0;
    if (data.size() < sizeof at) throw std::runtime_error("the metadata are damaged");
    std::memcpy(&at, data.data(), sizeof at);
    return {data, at};
  }

  /// Read a field with a number.
  /// @param field Number of the field in the definition of the table.
  /// @return The number, 0 if it is not stored.
  template <typename T>
  [[nodiscard]] T number(int field) const {
    const std::int64_t at = place(field);
    return at == 0 ? T{} : number_at<T>(at);
  }

  /// Whether a field is stored.
  /// @param field Number of the field.
  /// @return true if it is.
  [[nodiscard]] bool has(int field) const { return place(field) != 0; }

  /// Read a field with another table.
  /// @param field Number of the field.
  /// @return The table.
  [[nodiscard]] FlatTable table(int field) const {
    const std::int64_t at = place(field);
    return {data_, at + number_at<std::uint32_t>(at)};
  }

  /// Read a field with a text.
  /// @param field Number of the field.
  /// @return The text, empty if it is not stored.
  [[nodiscard]] std::string text(int field) const {
    const auto [start, count] = list(field);
    if (count > static_cast<std::int64_t>(data_.size()) - start) throw std::runtime_error("the metadata are damaged");
    const auto part = data_.subspan(static_cast<std::size_t>(start), static_cast<std::size_t>(count));
    return {part.begin(), part.end()};
  }

  /// Read a field with a list of tables.
  /// @param field Number of the field.
  /// @return The tables.
  [[nodiscard]] std::vector<FlatTable> tables(int field) const {
    const auto [start, count] = list(field);
    std::vector<FlatTable> found;
    for (std::int64_t k = 0; k < count; ++k) {
      const std::int64_t at = start + 4 * k;
      found.emplace_back(data_, at + number_at<std::uint32_t>(at));
    }
    return found;
  }

  /// Read the start of a buffer from a field with a list of buffers.
  /// @param field Number of the field.
  /// @param index Position in the list.
  /// @return Start and size of the buffer in bytes.
  [[nodiscard]] std::pair<std::int64_t, std::int64_t> buffer(int field, std::int64_t index) const {
    const auto [start, count] = list(field);
    if (index >= count) throw std::runtime_error("a buffer is missing");
    const std::int64_t at = start + 16 * index;
    return {number_at<std::int64_t>(at), number_at<std::int64_t>(at + 8)};
  }

 private:
  /// Read a number.
  /// @param at Position of its first byte.
  /// @return The number.
  template <typename T>
  [[nodiscard]] T number_at(std::int64_t at) const {
    T value{};
    const auto size = static_cast<std::int64_t>(data_.size());
    if (at < 0 || at > size - static_cast<std::int64_t>(sizeof value))
      throw std::runtime_error("the metadata are damaged");
    std::memcpy(&value, data_.data() + at, sizeof value);
    return value;
  }

  /// Find a field.
  /// @param field Number of the field.
  /// @return Its position, 0 if it has its default value.
  [[nodiscard]] std::int64_t place(int field) const {
    const int entry = 4 + 2 * field;
    if (entry >= number_at<std::uint16_t>(fields_)) return 0;
    const auto offset = number_at<std::uint16_t>(fields_ + entry);
    return offset == 0 ? 0 : at_ + offset;
  }

  /// Find a field with a list.
  /// @param field Number of the field.
  /// @return Position of the first element, and number of elements.
  [[nodiscard]] std::pair<std::int64_t, std::int64_t> list(int field) const {
    const std::int64_t at = place(field);
    if (at == 0) return {0, 0};
    const std::int64_t start = at + number_at<std::uint32_t>(at);
    return {start + 4, number_at<std::uint32_t>(start)};
  }

  std::span<const std::uint8_t> data_;
  std::int64_t at_;
  std::int64_t fields_;
};

namespace {

/// Knows the types of columns by their numbers in the definition of the format.
class ColumnType {
 public:
  /// Whether the column has fields of its own.
  /// @param column Description of the column.
  /// @return true for the type "struct".
  static bool is_struct(const FlatTable& column) {
    return column.number<std::uint8_t>(2) == 13 && !column.has(dictionary);
  }

  /// Bytes per position in a column with texts or binary data.
  /// @param column Description of the column.
  /// @return 4 or 8; 0 for other types.
  static int width(const FlatTable& column) {
    if (column.has(dictionary)) return 0;
    switch (column.number<std::uint8_t>(2)) {
      case 4:  // binary data
      case 5:  // text
        return 4;
      case 19:  // the same with more than 2 GB
      case 20:
        return 8;
      default:
        return 0;
    }
  }

  /// Count the buffers of a column with those of its fields.
  /// @param column Description of the column.
  /// @param depth Number of columns around it.
  /// @return Number of buffers; an error if the type is not supported.
  static std::int64_t buffers(const FlatTable& column, int depth = 0) {
    if (column.has(dictionary)) return 2;  // numbers of the values in a dictionary
    constexpr std::array<int, 22> own{-1, 0, 2, 2, 3, 3, 2, 2, 2, 2, 2, 2, 2, 1, -1, 2, 1, 2, 2, 3, 3, 2};
    const auto type = column.number<std::uint8_t>(2);
    if (type >= own.size() || own.at(type) < 0 || depth > 50)
      throw std::runtime_error("the column " + column.text(0) + " has an unknown type");
    std::int64_t count = own.at(type);
    for (const FlatTable& field : column.tables(5)) count += buffers(field, depth + 1);
    return count;
  }

 private:
  /// Number of the field that a column with a dictionary has.
  static constexpr int dictionary = 4;
};

}  // namespace

ArrowFile::ArrowFile(std::filesystem::path path)
    : ArrowFile{path, std::make_unique<std::ifstream>(path, std::ios::binary)} {}

ArrowFile::ArrowFile(std::filesystem::path path, std::unique_ptr<std::istream> stream)
    : path_{std::move(path)}, stream_{std::move(stream)} {
  const std::u8string name = path_.u8string();
  const std::string text{name.begin(), name.end()};
  if (!*stream_) throw std::runtime_error("Cannot open the Arrow file " + text + ".");
  try {
    stream_->seekg(0, std::ios::end);
    size_ = static_cast<std::int64_t>(stream_->tellg());
    read_messages();
  } catch (const std::exception& error) {
    throw std::runtime_error("Cannot read the Arrow file " + text + ": " + error.what());
  }
}

std::vector<std::uint8_t> ArrowFile::read(std::size_t row, std::optional<std::size_t> most) const {
  const Place place = places_.at(row);
  const auto fail = [&](const std::string& reason) {
    const std::u8string name = path_.u8string();
    throw std::runtime_error("Cannot read row " + std::to_string(row + 1) + " of " +
                             std::string{name.begin(), name.end()} + ": " + reason);
  };
  if (place.size == 0) fail("it has no image data");
  try {
    return bytes(place.at, most ? std::min(place.size, static_cast<std::int64_t>(*most)) : place.size);
  } catch (const std::runtime_error& error) {
    fail(error.what());
  }
  return {};
}

std::vector<std::uint8_t> ArrowFile::bytes(std::int64_t at, std::int64_t size) const {
  if (at < 0 || size < 0 || at > size_ || size > size_ - at)
    throw std::runtime_error("the file is damaged or incomplete");
  std::vector<std::uint8_t> data(static_cast<std::size_t>(size));
  const std::scoped_lock lock{mutex_};
  stream_->clear();
  stream_->seekg(at);
  stream_->read(reinterpret_cast<char*>(data.data()), size);
  if (!*stream_) throw std::runtime_error("the file is incomplete");
  return data;
}

void ArrowFile::read_messages() {
  constexpr std::array<std::uint8_t, 6> magic{'A', 'R', 'R', 'O', 'W', '1'};
  std::int64_t at = size_ >= 8 && std::ranges::equal(bytes(0, 6), magic) ? 8 : 0;
  Column column;
  while (size_ - at >= 8) {
    const std::vector<std::uint8_t> start = bytes(at, 8);
    std::uint32_t mark = 0;
    std::int32_t size = 0;
    std::memcpy(&mark, start.data(), 4);
    std::memcpy(&size, start.data() + 4, 4);
    if (mark != 0xFFFFFFFF) throw std::runtime_error("it is not in the Arrow format");
    if (size == 0) break;
    const std::vector<std::uint8_t> metadata = bytes(at + 8, size);
    const FlatTable message = FlatTable::root(metadata);
    const std::int64_t body = at + 8 + size;
    const auto kind = message.number<std::uint8_t>(1);
    if (kind == 1) column = find_images(message.table(2));
    if (kind == 3) read_batch(message.table(2), body, column);
    const auto body_size = message.number<std::int64_t>(3);
    if (body_size < 0 || body_size > size_ - body) throw std::runtime_error("the file is damaged or incomplete");
    at = body + body_size;
  }
  if (column.first < 0) throw std::runtime_error("it has no description of its columns");
}

ArrowFile::Column ArrowFile::find_images(const FlatTable& schema) {
  std::int64_t first = 0;
  for (const FlatTable& column : schema.tables(1)) {
    if (ColumnType::is_struct(column)) {
      const std::vector<FlatTable> fields = column.tables(5);
      if (fields.size() == 2 && fields[0].text(0) == "bytes" && fields[1].text(0) == "path" &&
          ColumnType::width(fields[0]) > 0 && ColumnType::width(fields[1]) > 0)
        // The first buffers of the column and of the field "bytes" tell which values are missing
        return {first + 2, ColumnType::width(fields[0]), ColumnType::width(fields[1])};
    }
    first += ColumnType::buffers(column);
  }
  throw std::runtime_error("it has no column with the fields bytes and path");
}

void ArrowFile::read_batch(const FlatTable& batch, std::int64_t body, const Column& column) {
  if (column.first < 0) throw std::runtime_error("it has no description of its columns");
  if (batch.has(3)) throw std::runtime_error("compressed Arrow files are not supported");
  const auto rows = batch.number<std::int64_t>(0);
  if (rows == 0) return;
  const auto [content_ends, content_ends_size] = batch.buffer(2, column.first);
  const auto [content, content_size] = batch.buffer(2, column.first + 1);
  const auto [name_ends, name_ends_size] = batch.buffer(2, column.first + 3);
  const auto [name, name_size] = batch.buffer(2, column.first + 4);
  const std::int64_t most = size_ - body;
  if (std::min({content_ends, content, name_ends, name}) < 0 ||
      std::max({content_ends, content, name_ends, name}) > most)
    throw std::runtime_error("the positions of the images are damaged");

  const std::vector<std::int64_t> ends = read_ends(body + content_ends, rows, column.content_width, content_size);
  const std::vector<std::int64_t> text_ends = read_ends(body + name_ends, rows, column.name_width, name_size);
  const std::vector<std::uint8_t> text = bytes(body + name, text_ends.back());
  for (std::size_t row = 0; row + 1 < ends.size(); ++row) {
    places_.push_back({body + content + ends[row], ends[row + 1] - ends[row]});
    names_.emplace_back(text.begin() + text_ends[row], text.begin() + text_ends[row + 1]);
  }
}

std::vector<std::int64_t> ArrowFile::read_ends(std::int64_t at, std::int64_t rows, int width, std::int64_t most) const {
  if (rows < 0 || rows >= size_) throw std::runtime_error("the number of rows is damaged");
  const std::vector<std::uint8_t> data = bytes(at, (rows + 1) * width);
  std::vector<std::int64_t> ends(static_cast<std::size_t>(rows) + 1);
  for (std::size_t k = 0; k < ends.size(); ++k) {
    if (width == 4) {
      std::int32_t value = 0;
      std::memcpy(&value, data.data() + 4 * k, 4);
      ends[k] = value;
    } else {
      std::memcpy(&ends[k], data.data() + 8 * k, 8);
    }
  }
  if (ends.front() < 0 || ends.back() > most || !std::ranges::is_sorted(ends))
    throw std::runtime_error("the positions of the images are damaged");
  return ends;
}

}  // namespace autopanostitch
