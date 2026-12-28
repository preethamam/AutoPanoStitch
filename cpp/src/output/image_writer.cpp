#include "output/image_writer.h"

#include <png.h>
#include <tbb/parallel_for.h>
#include <tiffio.h>
#include <turbojpeg.h>

#include <algorithm>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <thread>

namespace autopanostitch {

void ImageWriter::write(const Raster& image, const std::filesystem::path& file) const {
  const std::filesystem::path extension = file.extension();
  if (extension == ".tif") {
    write_tiff(image, file);
  } else {
    write_bytes(extension == ".png" ? png(image) : jpeg(image), file);
  }
}

void ImageWriter::write_bytes(std::span<const std::uint8_t> bytes, const std::filesystem::path& file) {
  std::ofstream stream{file, std::ios::binary};
  stream.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  if (!stream) throw std::runtime_error("Cannot write " + file.string() + ".");
}

ImageWriter::Bytes ImageWriter::compress(const std::uint8_t* pixels, int height, int width) const {
  const std::unique_ptr<void, decltype(&tj3Destroy)> encoder{tj3Init(TJINIT_COMPRESS), &tj3Destroy};
  if (!encoder) throw std::runtime_error("Cannot start the JPEG encoder.");
  tj3Set(encoder.get(), TJPARAM_QUALITY, std::clamp(quality_, 1, 100));
  tj3Set(encoder.get(), TJPARAM_SUBSAMP, TJSAMP_420);
  unsigned char* data = nullptr;
  std::size_t size = 0;
  const int status = tj3Compress8(encoder.get(), pixels, width, 0, height, TJPF_RGB, &data, &size);
  const std::unique_ptr<unsigned char, decltype(&tj3Free)> owner{data, &tj3Free};
  if (status != 0)
    throw std::runtime_error(std::string{"Cannot write the JPEG data: "} + tj3GetErrorStr(encoder.get()));
  return {data, data + size};
}

std::size_t ImageWriter::find_segment(const Bytes& bytes, std::uint8_t marker) {
  std::size_t at = 2;  // after the start marker
  while (at + 3 < bytes.size() && bytes[at] == 0xFF) {
    if (bytes[at + 1] == marker) return at;
    at += 2 + 256 * static_cast<std::size_t>(bytes[at + 2]) + bytes[at + 3];
  }
  throw std::runtime_error("Unexpected JPEG data.");
}

std::vector<std::uint8_t> ImageWriter::jpeg(const Raster& image) const {
  // A decoder starts anew at restart markers. So strips that are compressed separately
  // become one image when such markers join them
  constexpr int unit = 16;           // pixels per coding unit with 4:2:0 color
  constexpr int most_units = 65535;  // between two restart markers
  constexpr std::uint8_t start_of_scan = 0xDA;
  constexpr std::uint8_t start_of_frame = 0xC0;
  constexpr double small = 1e6;
  const int units_per_row = (image.width() + unit - 1) / unit;
  const int threads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
  const int unit_rows = std::min(most_units / units_per_row, std::max(1, image.height() / unit / (2 * threads) + 1));
  const int strip_height = unit_rows * unit;
  const auto strips = static_cast<std::size_t>((image.height() + strip_height - 1) / strip_height);
  if (strips < 2 || static_cast<double>(image.height()) * image.width() < small)
    return compress(image.row(0), image.height(), image.width());

  std::vector<Bytes> parts(strips);
  tbb::parallel_for(std::size_t{0}, strips, [&](std::size_t k) {
    const int first = static_cast<int>(k) * strip_height;
    parts[k] = compress(image.row(first), std::min(strip_height, image.height() - first), image.width());
  });

  // Header of the first strip with the full height and the restart interval
  const std::size_t scan = find_segment(parts[0], start_of_scan);
  const std::size_t frame = find_segment(parts[0], start_of_frame);
  const auto high = [](int value) { return static_cast<std::uint8_t>(value / 256); };
  const auto low = [](int value) { return static_cast<std::uint8_t>(value % 256); };
  Bytes result{parts[0].begin(), parts[0].begin() + static_cast<std::ptrdiff_t>(scan)};
  result[frame + 5] = high(image.height());
  result[frame + 6] = low(image.height());
  const int interval = unit_rows * units_per_row;
  result.insert(result.end(), {0xFF, 0xDD, 0, 4, high(interval), low(interval)});
  const std::size_t scan_header = 2 + 256 * static_cast<std::size_t>(parts[0][scan + 2]) + parts[0][scan + 3];
  result.insert(result.end(), parts[0].begin() + static_cast<std::ptrdiff_t>(scan),
                parts[0].begin() + static_cast<std::ptrdiff_t>(scan + scan_header));
  for (std::size_t k = 0; k < strips; ++k) {
    const std::size_t start = find_segment(parts[k], start_of_scan) + scan_header;
    result.insert(result.end(), parts[k].begin() + static_cast<std::ptrdiff_t>(start), parts[k].end() - 2);
    if (k + 1 < strips) result.insert(result.end(), {0xFF, static_cast<std::uint8_t>(0xD0 + k % 8)});
  }
  result.insert(result.end(), {0xFF, 0xD9});
  return result;
}

ImageWriter::Bytes ImageWriter::png(const Raster& image) {
  constexpr int fast = 3;  // compression level
  png_structp data = png_create_write_struct(
      PNG_LIBPNG_VER_STRING, nullptr,
      [](png_structp, png_const_charp message) { throw std::runtime_error(std::string{"PNG: "} + message); }, nullptr);
  png_infop info = png_create_info_struct(data);
  const auto release = [&](png_structp) { png_destroy_write_struct(&data, &info); };
  const std::unique_ptr<png_struct, decltype(release)> owner{data, release};
  Bytes result;
  png_set_write_fn(
      data, &result,
      [](png_structp target, png_bytep bytes, png_size_t size) {
        auto* to = static_cast<Bytes*>(png_get_io_ptr(target));
        to->insert(to->end(), bytes, bytes + size);
      },
      [](png_structp) {});
  png_set_user_limits(data, 0x7FFFFFFF, 0x7FFFFFFF);
  png_set_compression_level(data, fast);
  png_set_filter(data, PNG_FILTER_TYPE_BASE, PNG_FILTER_SUB | PNG_FILTER_UP);
  png_set_IHDR(data, info, static_cast<png_uint_32>(image.width()), static_cast<png_uint_32>(image.height()), 8,
               PNG_COLOR_TYPE_RGB, PNG_INTERLACE_NONE, PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
  png_write_info(data, info);
  for (int y = 0; y < image.height(); ++y) png_write_row(data, image.row(y));
  png_write_end(data, info);
  return result;
}

void ImageWriter::write_tiff(const Raster& image, const std::filesystem::path& file) {
  constexpr double large = 3.5e9;  // bytes; more need the format BigTIFF
  const char* mode = static_cast<double>(image.stride()) * image.height() > large ? "w8" : "w";
#ifdef _WIN32
  const std::unique_ptr<TIFF, decltype(&TIFFClose)> tiff{TIFFOpenW(file.c_str(), mode), &TIFFClose};
#else
  const std::unique_ptr<TIFF, decltype(&TIFFClose)> tiff{TIFFOpen(file.c_str(), mode), &TIFFClose};
#endif
  if (!tiff) throw std::runtime_error("Cannot write " + file.string() + ".");
  TIFFSetField(tiff.get(), TIFFTAG_IMAGEWIDTH, static_cast<std::uint32_t>(image.width()));
  TIFFSetField(tiff.get(), TIFFTAG_IMAGELENGTH, static_cast<std::uint32_t>(image.height()));
  TIFFSetField(tiff.get(), TIFFTAG_SAMPLESPERPIXEL, 3);
  TIFFSetField(tiff.get(), TIFFTAG_BITSPERSAMPLE, 8);
  TIFFSetField(tiff.get(), TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_RGB);
  TIFFSetField(tiff.get(), TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
  TIFFSetField(tiff.get(), TIFFTAG_ORIENTATION, ORIENTATION_TOPLEFT);
  TIFFSetField(tiff.get(), TIFFTAG_COMPRESSION, COMPRESSION_LZW);
  TIFFSetField(tiff.get(), TIFFTAG_PREDICTOR, PREDICTOR_HORIZONTAL);
  TIFFSetField(tiff.get(), TIFFTAG_ROWSPERSTRIP, TIFFDefaultStripSize(tiff.get(), 0));
  std::vector<std::uint8_t> line(image.stride());
  for (int y = 0; y < image.height(); ++y) {
    std::copy_n(image.row(y), line.size(), line.begin());  // the library changes the row
    if (TIFFWriteScanline(tiff.get(), line.data(), static_cast<std::uint32_t>(y)) < 0)
      throw std::runtime_error("Cannot write " + file.string() + ".");
  }
}

}  // namespace autopanostitch
