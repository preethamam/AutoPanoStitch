#include "images/image_file.h"

#include <png.h>
#include <tiffio.h>
#include <turbojpeg.h>

#include <algorithm>
#include <array>
#include <bit>
#include <csetjmp>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "images/tone_range.h"

namespace autopanostitch {
namespace {

/// Reads the numbers of an EXIF block in its byte order, never outside of the block.
class ExifReader {
 public:
  /// The first letters of the block tell the byte order.
  /// @param bytes EXIF block without its header.
  explicit ExifReader(std::span<const std::uint8_t> bytes)
      : bytes_{bytes}, is_little_{bytes.size() > 1 && bytes[0] == 'I' && bytes[1] == 'I'} {}

  /// Look for the orientation in the first directory.
  /// @return 1 ... 8; 1 (upright) if there is none.
  [[nodiscard]] int orientation() const {
    const std::size_t directory = number(4, 4);
    const std::size_t entries = number(directory, 2);
    for (std::size_t i = 0; i < entries; ++i) {
      const std::size_t entry = directory + 2 + 12 * i;
      if (entry + 12 > bytes_.size()) break;
      if (number(entry, 2) == 0x0112) {
        const std::size_t value = number(entry + 8, 2);
        return value >= 1 && value <= 8 ? static_cast<int>(value) : 1;
      }
    }
    return 1;
  }

 private:
  /// A whole number without a sign.
  /// @param at Position of its first byte.
  /// @param size Number of bytes.
  /// @return The number; 0 if it is outside of the block.
  [[nodiscard]] std::size_t number(std::size_t at, std::size_t size) const {
    if (at > bytes_.size() || size > bytes_.size() - at) return 0;
    std::size_t value = 0;
    for (std::size_t i = 0; i < size; ++i) value = value << 8 | bytes_[is_little_ ? at + size - 1 - i : at + i];
    return value;
  }

  std::span<const std::uint8_t> bytes_;
  bool is_little_;
};

/// State of a PNG decoder. libpng reports errors with longjmp, so everything that needs
/// a destructor lives here, outside of the function that is left.
class PngDecoder {
 public:
  /// Starts the library.
  /// @param bytes Contents of the file.
  explicit PngDecoder(std::span<const std::uint8_t> bytes) : bytes_{bytes} {
    png_ = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, [](png_structp, png_const_charp) {});
    if (png_ != nullptr) info_ = png_create_info_struct(png_);
  }
  ~PngDecoder() { png_destroy_read_struct(&png_, &info_, nullptr); }
  PngDecoder(const PngDecoder&) = delete;
  PngDecoder(PngDecoder&&) = delete;
  PngDecoder& operator=(const PngDecoder&) = delete;
  PngDecoder& operator=(PngDecoder&&) = delete;

  /// Decode the whole image.
  /// @return RGB image; empty if the file is damaged.
  [[nodiscard]] Raster decode() {
    if (info_ == nullptr || !read_header(1)) return {};
    image_ = Raster{height_, width_, 3};
    rows_.resize(static_cast<std::size_t>(height_));
    for (int y = 0; y < height_; ++y) rows_[static_cast<std::size_t>(y)] = image_.row(y);
    if (!read_rows()) return {};
    return std::move(image_);
  }

  /// Decode the whole image with 16 bits per channel.
  /// @return RGB image; empty if the file is damaged.
  [[nodiscard]] DeepRaster decode_deep() {
    if (info_ == nullptr || !read_header(2)) return {};
    const std::size_t stride = static_cast<std::size_t>(width_) * 3;
    DeepRaster image{height_, width_, std::vector<std::uint16_t>(static_cast<std::size_t>(height_) * stride)};
    rows_.resize(static_cast<std::size_t>(height_));
    for (std::size_t y = 0; y < rows_.size(); ++y)
      rows_[y] = reinterpret_cast<png_bytep>(image.values.data() + y * stride);
    if (!read_rows()) return {};
    return image;
  }

 private:
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4611)  // setjmp: these two functions have no objects to destroy
#endif
  /// Read the size and ask the library for RGB.
  /// @param value_size Bytes per channel: 1 or 2.
  /// @return false: the file is damaged.
  bool read_header(int value_size) {
    if (setjmp(png_jmpbuf(png_)) != 0) return false;
    png_set_read_fn(png_, this, [](png_structp png, png_bytep to, png_size_t size) {
      auto& self = *static_cast<PngDecoder*>(png_get_io_ptr(png));
      if (size > self.bytes_.size() - self.position_) png_error(png, "end of file");
      std::memcpy(to, self.bytes_.data() + self.position_, size);
      self.position_ += size;
    });
    png_read_info(png_, info_);
    png_set_expand(png_);
    if (value_size == 1) {
      png_set_scale_16(png_);
    } else if constexpr (std::endian::native == std::endian::little) {
      png_set_swap(png_);
    }
    png_set_strip_alpha(png_);
    png_set_gray_to_rgb(png_);
    png_set_interlace_handling(png_);
    png_read_update_info(png_, info_);
    height_ = static_cast<int>(png_get_image_height(png_, info_));
    width_ = static_cast<int>(png_get_image_width(png_, info_));
    return png_get_rowbytes(png_, info_) == static_cast<std::size_t>(width_) * 3 * static_cast<std::size_t>(value_size);
  }

  /// Read the pixels.
  /// @return false: the file is damaged.
  bool read_rows() {
    if (setjmp(png_jmpbuf(png_)) != 0) return false;
    png_read_image(png_, rows_.data());
    return true;
  }
#ifdef _MSC_VER
#pragma warning(pop)
#endif

  std::span<const std::uint8_t> bytes_;
  std::size_t position_ = 0;
  png_structp png_ = nullptr;
  png_infop info_ = nullptr;
  int height_ = 0;
  int width_ = 0;
  Raster image_;
  std::vector<png_bytep> rows_;
};

/// A TIFF file in the memory.
class TiffDecoder {
 public:
  /// Opens the file.
  /// @param bytes Contents of the file.
  explicit TiffDecoder(std::span<const std::uint8_t> bytes) : bytes_{bytes} {
    TIFFSetWarningHandler(nullptr);  // unknown tags are common and harmless
    file_ = TIFFClientOpen("image", "rm", this, read, write, seek, close, size, nullptr, nullptr);
    if (file_ == nullptr) return;
    TIFFGetField(file_, TIFFTAG_IMAGELENGTH, &height_);
    TIFFGetField(file_, TIFFTAG_IMAGEWIDTH, &width_);
    TIFFGetFieldDefaulted(file_, TIFFTAG_ORIENTATION, &orientation_);
    if (orientation_ < 1 || orientation_ > 8) orientation_ = 1;
  }
  ~TiffDecoder() {
    if (file_ != nullptr) TIFFClose(file_);
  }
  TiffDecoder(const TiffDecoder&) = delete;
  TiffDecoder(TiffDecoder&&) = delete;
  TiffDecoder& operator=(const TiffDecoder&) = delete;
  TiffDecoder& operator=(TiffDecoder&&) = delete;

  /// @return Whether the file could be opened.
  [[nodiscard]] bool is_open() const noexcept { return file_ != nullptr; }
  /// @return Whether the image has a size.
  [[nodiscard]] bool has_size() const noexcept { return height_ > 0 && width_ > 0; }
  /// @return Orientation from 1 to 8.
  [[nodiscard]] int orientation() const noexcept { return orientation_; }

  /// Decode the image with 8 bits per channel.
  /// @return RGB image; empty if the file is damaged.
  [[nodiscard]] Raster decode() const {
    // Asking for the stored orientation returns the rows as they are in the file
    std::vector<std::uint32_t> packed(static_cast<std::size_t>(height_) * width_);
    if (TIFFReadRGBAImageOriented(file_, width_, height_, packed.data(), orientation_, 0) == 0) return {};
    Raster image{static_cast<int>(height_), static_cast<int>(width_), 3};
    std::uint8_t* to = image.row(0);
    for (const std::uint32_t pixel : packed) {
      *to++ = static_cast<std::uint8_t>(TIFFGetR(pixel));
      *to++ = static_cast<std::uint8_t>(TIFFGetG(pixel));
      *to++ = static_cast<std::uint8_t>(TIFFGetB(pixel));
    }
    return image;
  }

  /// Whether the image has 16 bits per channel without a sign, in gray or RGB.
  /// @return false for all others, which decode() reads.
  [[nodiscard]] bool is_deep() const {
    std::uint16_t bits = 1;
    std::uint16_t kind = SAMPLEFORMAT_UINT;
    std::uint16_t color = PHOTOMETRIC_MINISBLACK;
    TIFFGetFieldDefaulted(file_, TIFFTAG_BITSPERSAMPLE, &bits);
    TIFFGetFieldDefaulted(file_, TIFFTAG_SAMPLEFORMAT, &kind);
    TIFFGetField(file_, TIFFTAG_PHOTOMETRIC, &color);
    return bits == 16 && kind == SAMPLEFORMAT_UINT &&
           (color == PHOTOMETRIC_MINISBLACK || (color == PHOTOMETRIC_RGB && samples() >= 3));
  }

  /// Decode the image with 16 bits per channel; only if is_deep().
  /// @return RGB image; empty if the file is damaged.
  [[nodiscard]] DeepRaster decode_deep() const {
    std::uint16_t planes = PLANARCONFIG_CONTIG;
    TIFFGetFieldDefaulted(file_, TIFFTAG_PLANARCONFIG, &planes);
    const bool is_separate = planes == PLANARCONFIG_SEPARATE;
    DeepRaster image{static_cast<int>(height_), static_cast<int>(width_),
                     std::vector<std::uint16_t>(static_cast<std::size_t>(height_) * width_ * 3)};
    const std::uint16_t color_planes = is_separate && samples() >= 3 ? 3 : 1;
    for (std::uint16_t plane = 0; plane < color_planes; ++plane) {
      const Part part{plane, is_separate ? std::size_t{1} : samples(), !is_separate || color_planes == 1};
      if (!(TIFFIsTiled(file_) != 0 ? read_tiles(part, image) : read_rows(part, image))) return {};
    }
    return image;
  }

 private:
  /// The values that are read in one go.
  struct Part {
    /// Number of the color plane.
    std::uint16_t plane;
    /// Values per pixel in the file.
    std::size_t step;
    /// Whether all three channels are filled; false: only that of the plane.
    bool fills_all;
  };

  /// @return Values per pixel.
  [[nodiscard]] std::size_t samples() const {
    std::uint16_t count = 1;
    TIFFGetFieldDefaulted(file_, TIFFTAG_SAMPLESPERPIXEL, &count);
    return count;
  }

  /// Copy pixels that follow each other in a row.
  /// @param from Values of the first pixel in the file.
  /// @param count Number of pixels.
  /// @param part Values that were read.
  /// @param to First pixel in the image.
  static void copy(const std::uint16_t* from, std::size_t count, const Part& part, std::uint16_t* to) {
    const bool has_colors = part.step >= 3;
    for (std::size_t x = 0; x < count; ++x, from += part.step, to += 3) {
      if (part.fills_all) {
        for (std::size_t c = 0; c < 3; ++c) to[c] = from[has_colors ? c : 0];
      } else {
        to[part.plane] = *from;
      }
    }
  }

  /// Read an image that is stored in rows.
  /// @param part Values to read.
  /// @param image Gets the pixels.
  /// @return false: the file is damaged.
  bool read_rows(const Part& part, DeepRaster& image) const {
    std::vector<std::uint16_t> row(std::max(static_cast<std::size_t>(TIFFScanlineSize64(file_)) / 2 + 1,
                                            static_cast<std::size_t>(width_) * part.step));
    for (std::uint32_t y = 0; y < height_; ++y) {
      if (TIFFReadScanline(file_, row.data(), y, part.plane) < 0) return false;
      copy(row.data(), width_, part, image.values.data() + static_cast<std::size_t>(y) * width_ * 3);
    }
    return true;
  }

  /// Read an image that is stored in tiles.
  /// @param part Values to read.
  /// @param image Gets the pixels.
  /// @return false: the file is damaged.
  bool read_tiles(const Part& part, DeepRaster& image) const {
    std::uint32_t tile_height = 0;
    std::uint32_t tile_width = 0;
    TIFFGetField(file_, TIFFTAG_TILELENGTH, &tile_height);
    TIFFGetField(file_, TIFFTAG_TILEWIDTH, &tile_width);
    if (tile_height == 0 || tile_width == 0) return false;
    const std::size_t stride = tile_width * part.step;
    std::vector<std::uint16_t> tile(
        std::max(static_cast<std::size_t>(TIFFTileSize64(file_)) / 2 + 1, tile_height * stride));
    for (std::uint32_t y = 0; y < height_; y += tile_height) {
      for (std::uint32_t x = 0; x < width_; x += tile_width) {
        if (TIFFReadTile(file_, tile.data(), x, y, 0, part.plane) < 0) return false;
        for (std::uint32_t k = 0; k < std::min(tile_height, height_ - y); ++k)
          copy(tile.data() + k * stride, std::min(tile_width, width_ - x), part,
               image.values.data() + (static_cast<std::size_t>(y + k) * width_ + x) * 3);
      }
    }
    return true;
  }

  /// Gives the library some bytes.
  /// @param self The decoder.
  /// @param to Gets the bytes.
  /// @param size Number of bytes.
  /// @return Number of bytes that were left.
  static tmsize_t read(thandle_t self, void* to, tmsize_t size) {
    auto& decoder = *static_cast<TiffDecoder*>(self);
    if (size <= 0 || decoder.position_ >= decoder.bytes_.size()) return 0;
    const std::size_t count = std::min(static_cast<std::size_t>(size), decoder.bytes_.size() - decoder.position_);
    std::memcpy(to, decoder.bytes_.data() + decoder.position_, count);
    decoder.position_ += count;
    return static_cast<tmsize_t>(count);
  }

  /// Refuses to write.
  /// @return 0 bytes.
  static tmsize_t write(thandle_t /*self*/, void* /*from*/, tmsize_t /*size*/) { return 0; }

  /// Moves the position.
  /// @param self The decoder.
  /// @param offset New position, or the distance to it.
  /// @param origin SEEK_SET, SEEK_CUR or SEEK_END.
  /// @return The new position.
  static toff_t seek(thandle_t self, toff_t offset, int origin) {
    auto& decoder = *static_cast<TiffDecoder*>(self);
    if (origin == SEEK_CUR) offset += decoder.position_;
    if (origin == SEEK_END) offset += decoder.bytes_.size();
    decoder.position_ = static_cast<std::size_t>(offset);
    return offset;
  }

  /// Has nothing to close.
  /// @return 0: no error.
  static int close(thandle_t /*self*/) { return 0; }

  /// Size of the file.
  /// @param self The decoder.
  /// @return Number of bytes.
  static toff_t size(thandle_t self) { return static_cast<TiffDecoder*>(self)->bytes_.size(); }

  std::span<const std::uint8_t> bytes_;
  std::size_t position_ = 0;
  TIFF* file_ = nullptr;
  std::uint32_t height_ = 0;
  std::uint32_t width_ = 0;
  std::uint16_t orientation_ = 1;
};

}  // namespace

ImageFile::ImageFile(std::filesystem::path path) : path_{std::move(path)} {}

ImageFile::ImageFile(std::filesystem::path path, std::vector<std::uint8_t> bytes)
    : path_{std::move(path)}, bytes_{std::move(bytes)} {}

void ImageFile::fail(const char* reason) const {
  const std::u8string name = path_.u8string();
  throw std::runtime_error("Cannot read the image " + std::string{name.begin(), name.end()} + ": " + reason);
}

const std::vector<std::string>& ImageFile::extensions() {
  static const std::vector<std::string> known{".jpg", ".jpeg", ".png", ".tif", ".tiff"};
  return known;
}

std::string ImageFile::extension(const std::filesystem::path& path) {
  std::string extension = path.extension().string();
  std::ranges::transform(extension, extension.begin(),
                         [](char c) { return c >= 'A' && c <= 'Z' ? static_cast<char>(c + 32) : c; });
  return extension;
}

std::vector<std::uint8_t> ImageFile::content(const std::filesystem::path& path, std::optional<std::size_t> most) {
  std::ifstream stream{path, std::ios::binary | std::ios::ate};
  if (!stream) ImageFile{path}.fail("the file cannot be opened");
  auto size = static_cast<std::size_t>(stream.tellg());
  if (most) size = std::min(size, *most);
  std::vector<std::uint8_t> bytes(size);
  stream.seekg(0);
  stream.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(size));
  if (!stream) ImageFile{path}.fail("the file is damaged");
  return bytes;
}

std::span<const std::uint8_t> ImageFile::bytes(std::vector<std::uint8_t>& storage) const {
  if (bytes_) return *bytes_;
  storage = content(path_);
  return storage;
}

ImageFile::Format ImageFile::format(std::span<const std::uint8_t> bytes) const {
  if (bytes.size() < 8) fail("the file is damaged");
  if (bytes[0] == 0xFF && bytes[1] == 0xD8) return Format::jpeg;
  if (png_sig_cmp(bytes.data(), 0, 8) == 0) return Format::png;
  if ((bytes[0] == 'I' && bytes[1] == 'I') || (bytes[0] == 'M' && bytes[1] == 'M')) return Format::tiff;
  fail("it is not a JPEG, PNG or TIFF file");
}

Raster ImageFile::read(bool auto_orientation, const ToneRange* tones) const {
  std::vector<std::uint8_t> storage;
  const std::span<const std::uint8_t> bytes = this->bytes(storage);
  const Format format = this->format(bytes);

  Decoded decoded;
  if (tones != nullptr) {
    const DeepRaster deep = read_deep(bytes, format, decoded.orientation);
    if (!deep.values.empty()) decoded.image = tones->reduce(deep);
  }
  if (decoded.image.empty()) {
    if (format == Format::jpeg) decoded = read_jpeg(bytes);
    if (format == Format::png) decoded = read_png(bytes);
    if (format == Format::tiff) decoded = read_tiff(bytes);
  }
  return auto_orientation ? upright(std::move(decoded.image), decoded.orientation) : std::move(decoded.image);
}

DeepRaster ImageFile::read_deep() const {
  std::vector<std::uint8_t> storage;
  const std::span<const std::uint8_t> bytes = this->bytes(storage);
  int orientation = 1;
  return read_deep(bytes, format(bytes), orientation);
}

DeepRaster ImageFile::read_deep(std::span<const std::uint8_t> bytes, Format format, int& orientation) const {
  DeepRaster image;
  if (format == Format::png && bytes.size() >= head_size && bytes[24] == 16) {
    image = PngDecoder{bytes}.decode_deep();
    if (image.values.empty()) fail("the PNG data are damaged");
  } else if (format == Format::tiff) {
    const TiffDecoder decoder{bytes};
    if (!decoder.is_open()) fail("the TIFF data are damaged");
    if (!decoder.has_size()) fail("the TIFF file has no size");
    if (!decoder.is_deep()) return image;
    image = decoder.decode_deep();
    if (image.values.empty()) fail("the TIFF data are damaged");
    orientation = decoder.orientation();
  }
  return image;
}

bool ImageFile::can_be_deep() const {
  std::vector<std::uint8_t> storage;
  const std::span<const std::uint8_t> bytes = this->bytes(storage);
  const Format format = this->format(bytes);
  return format == Format::tiff || (format == Format::png && bytes.size() >= head_size && bytes[24] == 16);
}

ImageFile::Decoded ImageFile::read_jpeg(std::span<const std::uint8_t> bytes) const {
  const std::unique_ptr<void, decltype(&tj3Destroy)> decoder{tj3Init(TJINIT_DECOMPRESS), &tj3Destroy};
  if (!decoder) fail("no memory for the decoder");
  if (tj3DecompressHeader(decoder.get(), bytes.data(), bytes.size()) != 0) fail(tj3GetErrorStr(decoder.get()));

  const int height = tj3Get(decoder.get(), TJPARAM_JPEGHEIGHT);
  const int width = tj3Get(decoder.get(), TJPARAM_JPEGWIDTH);
  const int space = tj3Get(decoder.get(), TJPARAM_COLORSPACE);
  const bool is_cmyk = space == TJCS_CMYK || space == TJCS_YCCK;
  Raster image{height, width, is_cmyk ? 4 : 3};

  // A warning, such as a missing end of the file, still gives an image
  if (tj3Decompress8(decoder.get(), bytes.data(), bytes.size(), image.row(0), 0, is_cmyk ? TJPF_CMYK : TJPF_RGB) != 0 &&
      tj3GetErrorCode(decoder.get()) == TJERR_FATAL)
    fail(tj3GetErrorStr(decoder.get()));

  if (is_cmyk) {  // stored inverted, as Adobe programs do
    Raster rgb{height, width, 3};
    for (int y = 0; y < height; ++y) {
      const std::uint8_t* from = image.row(y);
      std::uint8_t* to = rgb.row(y);
      for (int x = 0; x < width; ++x, from += 4, to += 3)
        for (int c = 0; c < 3; ++c) to[c] = static_cast<std::uint8_t>((from[c] * from[3] + 127) / 255);
    }
    image = std::move(rgb);
  }
  return {std::move(image), jpeg_orientation(bytes)};
}

ImageFile::Decoded ImageFile::read_png(std::span<const std::uint8_t> bytes) const {
  Raster image = PngDecoder{bytes}.decode();
  if (image.empty()) fail("the PNG data are damaged");
  return {std::move(image), 1};
}

ImageFile::Decoded ImageFile::read_tiff(std::span<const std::uint8_t> bytes) const {
  const TiffDecoder decoder{bytes};
  if (!decoder.is_open()) fail("the TIFF data are damaged");
  if (!decoder.has_size()) fail("the TIFF file has no size");
  Raster image = decoder.decode();
  if (image.empty()) fail("the TIFF data are damaged");
  return {std::move(image), decoder.orientation()};
}

int ImageFile::jpeg_orientation(std::span<const std::uint8_t> bytes) {
  for (std::size_t at = 2; at + 4 <= bytes.size() && bytes[at] == 0xFF;) {
    const std::uint8_t marker = bytes[at + 1];
    if (marker == 0xFF) {  // fill byte
      ++at;
      continue;
    }
    if (marker == 0xDA || marker == 0xD9) break;  // the image data begin
    const std::size_t size = static_cast<std::size_t>(bytes[at + 2]) << 8 | bytes[at + 3];
    if (size < 2 || at + 2 + size > bytes.size()) break;
    const auto content = bytes.subspan(at + 4, size - 2);
    constexpr std::array<std::uint8_t, 6> exif{'E', 'x', 'i', 'f', 0, 0};
    if (marker == 0xE1 && content.size() > exif.size() && std::equal(exif.begin(), exif.end(), content.begin()))
      return ExifReader{content.subspan(exif.size())}.orientation();
    at += 2 + size;
  }
  return 1;
}

Raster ImageFile::upright(Raster image, int orientation) {
  if (orientation < 2 || orientation > 8) return image;
  const int h = image.height();
  const int w = image.width();
  const int channels = image.channels();
  const bool is_turned = orientation >= 5;
  Raster result{is_turned ? w : h, is_turned ? h : w, channels};

  // Source of the first output pixel, and steps in the source per output column and row
  const bool from_right = orientation == 2 || orientation == 3 || orientation == 7 || orientation == 8;
  const bool from_bottom = orientation == 3 || orientation == 4 || orientation == 6 || orientation == 7;
  const std::ptrdiff_t along = from_right ? -channels : channels;
  const std::ptrdiff_t down =
      from_bottom ? -static_cast<std::ptrdiff_t>(image.stride()) : static_cast<std::ptrdiff_t>(image.stride());
  const std::uint8_t* first =
      image.row(from_bottom ? h - 1 : 0) + static_cast<std::ptrdiff_t>(from_right ? w - 1 : 0) * channels;
  const std::ptrdiff_t column_step = is_turned ? down : along;
  const std::ptrdiff_t row_step = is_turned ? along : down;

  for (int y = 0; y < result.height(); ++y) {
    const std::uint8_t* from = first + y * row_step;
    std::uint8_t* to = result.row(y);
    for (int x = 0; x < result.width(); ++x, from += column_step, to += channels) std::copy_n(from, channels, to);
  }
  return result;
}

}  // namespace autopanostitch
