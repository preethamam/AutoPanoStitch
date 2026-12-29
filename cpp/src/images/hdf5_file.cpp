#include "images/hdf5_file.h"

#include <hdf5.h>

#include <algorithm>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace autopanostitch {
namespace {

/// The library must not be used by two threads at the same time, not even for different files.
std::mutex library_mutex;

/// Closes an object of the library at the end of its block.
class Handle {
 public:
  /// @param id Number of the object; negative: the library could not create it.
  /// @param close Function of the library that closes the object.
  Handle(hid_t id, herr_t (*close)(hid_t)) : id_{id}, close_{close} {}
  ~Handle() {
    if (id_ >= 0) close_(id_);
  }
  Handle(const Handle&) = delete;
  Handle(Handle&&) = delete;
  Handle& operator=(const Handle&) = delete;
  Handle& operator=(Handle&&) = delete;

  /// @return Number of the object.
  [[nodiscard]] hid_t id() const noexcept { return id_; }
  /// @return Whether the library created the object.
  [[nodiscard]] bool is_valid() const noexcept { return id_ >= 0; }

 private:
  hid_t id_;
  herr_t (*close_)(hid_t);
};

/// Number of values in a list.
/// @param dataset The list.
/// @return The number; -1 if the data are not a list.
hssize_t length(hid_t dataset) {
  const Handle space{H5Dget_space(dataset), H5Sclose};
  return space.is_valid() && H5Sget_simple_extent_ndims(space.id()) == 1 ? H5Sget_simple_extent_npoints(space.id())
                                                                         : -1;
}

/// Read a list of texts.
/// @param dataset The list.
/// @return The texts; empty if the data are something else.
std::vector<std::string> read_texts(hid_t dataset) {
  const hssize_t count = length(dataset);
  const Handle type{H5Dget_type(dataset), H5Tclose};
  if (count <= 0 || !type.is_valid() || H5Tget_class(type.id()) != H5T_STRING) return {};
  std::vector<std::string> texts(static_cast<std::size_t>(count));
  if (H5Tis_variable_str(type.id()) > 0) {
    std::vector<char*> found(texts.size(), nullptr);
    if (H5Dread(dataset, type.id(), H5S_ALL, H5S_ALL, H5P_DEFAULT, found.data()) < 0) return {};
    for (std::size_t k = 0; k < texts.size(); ++k)
      if (found[k] != nullptr) texts[k] = found[k];
    const Handle space{H5Dget_space(dataset), H5Sclose};
    H5Treclaim(type.id(), space.id(), H5P_DEFAULT, found.data());
  } else {
    const std::size_t size = H5Tget_size(type.id());
    std::vector<char> found(texts.size() * size);
    if (H5Dread(dataset, type.id(), H5S_ALL, H5S_ALL, H5P_DEFAULT, found.data()) < 0) return {};
    for (std::size_t k = 0; k < texts.size(); ++k) {
      const char* start = found.data() + k * size;
      texts[k].assign(start, std::find(start, start + size, '\0'));
    }
  }
  return texts;
}

}  // namespace

Hdf5File::Hdf5File(std::filesystem::path path) : path_{std::move(path)} {
  const std::scoped_lock lock{library_mutex};
  try {
    open();
  } catch (...) {
    close();
    throw;
  }
}

Hdf5File::~Hdf5File() {
  const std::scoped_lock lock{library_mutex};
  close();
}

void Hdf5File::close() noexcept {
  if (data_ >= 0) H5Dclose(data_);
  if (file_ >= 0) H5Fclose(file_);
  data_ = file_ = -1;
}

void Hdf5File::fail(const std::string& reason) const {
  const std::u8string name = path_.u8string();
  throw std::runtime_error("Cannot read the HDF5 file " + std::string{name.begin(), name.end()} + ": " + reason);
}

void Hdf5File::open() {
  H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr);  // errors are reported here, not printed by the library
  const std::u8string name = path_.u8string();
  const Handle access{H5Pcreate(H5P_FILE_ACCESS), H5Pclose};
  H5Pset_file_locking(access.id(), false, true);  // locking fails on some network drives; nothing is written here
  file_ = H5Fopen(reinterpret_cast<const char*>(name.c_str()), H5F_ACC_RDONLY, access.id());
  if (file_ < 0) fail("it is missing, damaged or has another format");

  data_ = H5Dopen2(file_, "data", H5P_DEFAULT);
  const Handle offsets{H5Dopen2(file_, "offsets", H5P_DEFAULT), H5Dclose};
  const Handle names{H5Dopen2(file_, "names", H5P_DEFAULT), H5Dclose};
  if (data_ < 0 || !offsets.is_valid() || !names.is_valid()) fail("it needs the datasets data, offsets and names");

  const hssize_t size = length(data_);
  const hssize_t count = length(offsets.id());
  if (size < 0 || count < 1) fail("data and offsets must be lists");
  offsets_.resize(static_cast<std::size_t>(count));
  if (H5Dread(offsets.id(), H5T_NATIVE_INT64, H5S_ALL, H5S_ALL, H5P_DEFAULT, offsets_.data()) < 0)
    fail("the offsets are damaged");
  names_ = read_texts(names.id());
  if (offsets_.size() != names_.size() + 1 || offsets_.front() < 0 || offsets_.back() > size ||
      !std::ranges::is_sorted(offsets_))
    fail("the offsets do not fit to the data and names");
}

std::vector<std::uint8_t> Hdf5File::read(std::size_t index, std::optional<std::size_t> most) const {
  const auto start = static_cast<hsize_t>(offsets_.at(index));
  hsize_t count = static_cast<hsize_t>(offsets_.at(index + 1)) - start;
  if (most) count = std::min<hsize_t>(count, *most);
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(count));
  if (bytes.empty()) return bytes;

  const std::scoped_lock lock{library_mutex};
  H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr);
  const Handle from{H5Dget_space(data_), H5Sclose};
  const Handle to{H5Screate_simple(1, &count, nullptr), H5Sclose};
  if (!from.is_valid() || !to.is_valid() ||
      H5Sselect_hyperslab(from.id(), H5S_SELECT_SET, &start, nullptr, &count, nullptr) < 0 ||
      H5Dread(data_, H5T_NATIVE_UINT8, to.id(), from.id(), H5P_DEFAULT, bytes.data()) < 0)
    fail("the data of " + names_[index] + " are damaged");  // a wrong checksum, or the network drive is gone
  return bytes;
}

}  // namespace autopanostitch
