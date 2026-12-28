#include "images/image_file.h"

#include <png.h>
#include <tiffio.h>
#include <turbojpeg.h>

#include <algorithm>
#include <array>
#include <csetjmp>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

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
    if (info_ == nullptr || !read_header()) return {};
    image_ = Raster{height_, width_, 3};
    rows_.resize(static_cast<std::size_t>(height_));
    for (int y = 0; y < height_; ++y) rows_[static_cast<std::size_t>(y)] = image_.row(y);
    if (!read_rows()) return {};
    return std::move(image_);
  }

 private:
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4611)  // setjmp: these two functions have no objects to destroy
#endif
  /// Read the size and ask the library for RGB with 8 bits.
  /// @return false: the file is damaged.
  bool read_header() {
    if (setjmp(png_jmpbuf(png_)) != 0) return false;
    png_set_read_fn(png_, this, [](png_structp png, png_bytep to, png_size_t size) {
      auto& self = *static_cast<PngDecoder*>(png_get_io_ptr(png));
      if (size > self.bytes_.size() - self.position_) png_error(png, "end of file");
      std::memcpy(to, self.bytes_.data() + self.position_, size);
      self.position_ += size;
    });
    png_read_info(png_, info_);
    png_set_expand(png_);
    png_set_scale_16(png_);
    png_set_strip_alpha(png_);
    png_set_gray_to_rgb(png_);
    png_set_interlace_handling(png_);
    png_read_update_info(png_, info_);
    height_ = static_cast<int>(png_get_image_height(png_, info_));
    width_ = static_cast<int>(png_get_image_width(png_, info_));
    return png_get_rowbytes(png_, info_) == static_cast<std::size_t>(width_) * 3;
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

}  // namespace

ImageFile::ImageFile(std::filesystem::path path) : path_{std::move(path)} {}

void ImageFile::fail(const char* reason) const {
  const std::u8string name = path_.u8string();
  throw std::runtime_error("Cannot read the image " + std::string{name.begin(), name.end()} + ": " + reason);
}

bool ImageFile::is_supported(const std::filesystem::path& path) {
  std::string extension = path.extension().string();
  std::ranges::transform(extension, extension.begin(),
                         [](char c) { return c >= 'A' && c <= 'Z' ? static_cast<char>(c + 32) : c; });
  constexpr std::array known{".jpg", ".jpeg", ".png", ".tif", ".tiff"};
  return std::ranges::find(known, extension) != known.end();
}

Raster ImageFile::read(bool auto_orientation) const {
  std::ifstream stream{path_, std::ios::binary | std::ios::ate};
  if (!stream) fail("the file cannot be opened");
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(stream.tellg()));
  stream.seekg(0);
  stream.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  if (!stream || bytes.size() < 8) fail("the file is damaged");

  Decoded decoded;
  if (bytes[0] == 0xFF && bytes[1] == 0xD8) {
    decoded = read_jpeg(bytes);
  } else if (png_sig_cmp(bytes.data(), 0, 8) == 0) {
    decoded = read_png(bytes);
  } else if ((bytes[0] == 'I' && bytes[1] == 'I') || (bytes[0] == 'M' && bytes[1] == 'M')) {
    decoded = read_tiff();
  } else {
    fail("it is not a JPEG, PNG or TIFF file");
  }
  return auto_orientation ? upright(std::move(decoded.image), decoded.orientation) : std::move(decoded.image);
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

ImageFile::Decoded ImageFile::read_tiff() const {
  TIFFSetWarningHandler(nullptr);  // unknown tags are common and harmless
#ifdef _WIN32
  const std::unique_ptr<TIFF, decltype(&TIFFClose)> file{TIFFOpenW(path_.c_str(), "r"), &TIFFClose};
#else
  const std::unique_ptr<TIFF, decltype(&TIFFClose)> file{TIFFOpen(path_.c_str(), "r"), &TIFFClose};
#endif
  if (!file) fail("the TIFF data are damaged");
  std::uint32_t height = 0;
  std::uint32_t width = 0;
  std::uint16_t orientation = 1;
  TIFFGetField(file.get(), TIFFTAG_IMAGELENGTH, &height);
  TIFFGetField(file.get(), TIFFTAG_IMAGEWIDTH, &width);
  TIFFGetFieldDefaulted(file.get(), TIFFTAG_ORIENTATION, &orientation);
  if (height == 0 || width == 0) fail("the TIFF file has no size");
  if (orientation < 1 || orientation > 8) orientation = 1;

  // Asking for the stored orientation returns the rows as they are in the file
  std::vector<std::uint32_t> packed(static_cast<std::size_t>(height) * width);
  if (TIFFReadRGBAImageOriented(file.get(), width, height, packed.data(), orientation, 0) == 0)
    fail("the TIFF data are damaged");

  Raster image{static_cast<int>(height), static_cast<int>(width), 3};
  std::uint8_t* to = image.row(0);
  for (const std::uint32_t pixel : packed) {
    *to++ = static_cast<std::uint8_t>(TIFFGetR(pixel));
    *to++ = static_cast<std::uint8_t>(TIFFGetG(pixel));
    *to++ = static_cast<std::uint8_t>(TIFFGetB(pixel));
  }
  return {std::move(image), orientation};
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
