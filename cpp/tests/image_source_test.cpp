#include "images/image_source.h"

#include <gtest/gtest.h>
#include <hdf5.h>
#include <png.h>
#include <tiffio.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "arrow_sample.h"
#include "autopanostitch/image_set.h"
#include "images/arrow_file.h"
#include "images/tone_range.h"

namespace autopanostitch {
namespace {

using Bytes = std::vector<std::uint8_t>;
using Files = std::vector<std::pair<std::string, Bytes>>;

/// Offers a new folder and writes containers.
class ImageSourceTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* test = ::testing::UnitTest::GetInstance()->current_test_info();
    folder_ = std::filesystem::path{::testing::TempDir()} / (std::string{"autopanostitch_"} + test->name());
    std::filesystem::remove_all(folder_);
    std::filesystem::create_directories(folder_);
  }
  void TearDown() override {
    std::error_code ignored;
    std::filesystem::remove_all(folder_, ignored);
  }

  /// Write a file.
  /// @param name Name in the folder of the test.
  /// @param content Bytes of the file.
  /// @return Path of the file.
  template <typename Content>
  std::filesystem::path write(const std::string& name, const Content& content) const {
    const std::filesystem::path path = folder_ / name;
    std::ofstream{path, std::ios::binary}.write(reinterpret_cast<const char*>(content.data()),
                                                static_cast<std::streamsize>(content.size()));
    return path;
  }

  /// Save a list of values in an HDF5 file.
  /// @param file Number of the open file.
  /// @param name Name of the list.
  /// @param type Type of the values.
  /// @param count Number of values.
  /// @param values The values.
  /// @param is_checked Whether the values get checksums.
  static void save(hid_t file, const char* name, hid_t type, hsize_t count, const void* values,
                   bool is_checked = false) {
    const hid_t space = H5Screate_simple(1, &count, nullptr);
    const hid_t options = H5Pcreate(H5P_DATASET_CREATE);
    if (is_checked) {
      const hsize_t chunk = std::min<hsize_t>(count, 4096);
      H5Pset_chunk(options, 1, &chunk);
      H5Pset_fletcher32(options);
    }
    const hid_t data = H5Dcreate2(file, name, type, space, H5P_DEFAULT, options, H5P_DEFAULT);
    H5Dwrite(data, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, values);
    H5Dclose(data);
    H5Pclose(options);
    H5Sclose(space);
  }

  /// Save image files in an HDF5 file.
  /// @param files Names and contents.
  /// @param last_offset End of the last file; -1: the right one.
  /// @return Path of the HDF5 file.
  std::filesystem::path write_hdf5(const Files& files, std::int64_t last_offset = -1) const {
    const std::filesystem::path path = folder_ / "images.h5";
    Bytes data;
    std::vector<std::int64_t> offsets{0};
    std::vector<const char*> names;
    for (const auto& [name, content] : files) {
      data.insert(data.end(), content.begin(), content.end());
      offsets.push_back(static_cast<std::int64_t>(data.size()));
      names.push_back(name.c_str());
    }
    if (last_offset >= 0) offsets.back() = last_offset;
    const hid_t file = H5Fcreate(path.string().c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    const hid_t text = H5Tcopy(H5T_C_S1);
    H5Tset_size(text, H5T_VARIABLE);
    H5Tset_cset(text, H5T_CSET_UTF8);
    save(file, "data", H5T_NATIVE_UINT8, data.size(), data.data(), true);
    save(file, "offsets", H5T_NATIVE_INT64, offsets.size(), offsets.data());
    save(file, "names", text, names.size(), names.data());
    H5Tclose(text);
    H5Fclose(file);
    return path;
  }

  /// @return The three photos of the project, not in the order of their names.
  static Files photos() {
    Files files;
    for (const auto& entry : std::filesystem::directory_iterator{AUTOPANOSTITCH_CHURCH_FOLDER})
      if (entry.path().extension() == ".jpg")
        files.emplace_back(entry.path().filename().string(), ImageFile::content(entry.path()));
    std::ranges::sort(files, std::ranges::greater{}, &std::pair<std::string, Bytes>::first);
    return files;
  }

  /// Save a TIFF file with 16 bits.
  /// @param name Name in the folder of the test.
  /// @param height Number of rows.
  /// @param width Number of columns.
  /// @param values Rows of the image, with 1 or 3 values per pixel.
  /// @param is_tiled Whether the file has tiles of 16 x 16 pixels.
  /// @param is_separate Whether the color planes follow each other.
  void write_tiff(const std::string& name, std::uint32_t height, std::uint32_t width,
                  const std::vector<std::uint16_t>& values, bool is_tiled = false, bool is_separate = false) const {
    const std::size_t samples = values.size() / height / width;
    TIFF* file = TIFFOpen((folder_ / name).string().c_str(), "w");
    TIFFSetField(file, TIFFTAG_IMAGELENGTH, height);
    TIFFSetField(file, TIFFTAG_IMAGEWIDTH, width);
    TIFFSetField(file, TIFFTAG_BITSPERSAMPLE, 16);
    TIFFSetField(file, TIFFTAG_SAMPLESPERPIXEL, static_cast<int>(samples));
    TIFFSetField(file, TIFFTAG_PHOTOMETRIC, samples == 3 ? PHOTOMETRIC_RGB : PHOTOMETRIC_MINISBLACK);
    TIFFSetField(file, TIFFTAG_PLANARCONFIG, is_separate ? PLANARCONFIG_SEPARATE : PLANARCONFIG_CONTIG);
    if (is_tiled) {
      TIFFSetField(file, TIFFTAG_TILELENGTH, 16);
      TIFFSetField(file, TIFFTAG_TILEWIDTH, 16);
    }
    const std::size_t planes = is_separate ? samples : 1;
    const std::size_t step = samples / planes;
    const std::uint32_t block_height = is_tiled ? 16 : 1;
    const std::uint32_t block_width = is_tiled ? 16 : width;
    std::vector<std::uint16_t> block(block_height * block_width * step);
    for (std::size_t plane = 0; plane < planes; ++plane) {
      for (std::uint32_t top = 0; top < height; top += block_height) {
        for (std::uint32_t left = 0; left < width; left += block_width) {
          for (std::uint32_t y = top; y < std::min(height, top + block_height); ++y)
            for (std::uint32_t x = left; x < std::min(width, left + block_width); ++x)
              for (std::size_t s = 0; s < step; ++s)
                block[((y - top) * block_width + x - left) * step + s] =
                    values[(static_cast<std::size_t>(y) * width + x) * samples + plane + s];
          if (is_tiled) {
            TIFFWriteTile(file, block.data(), left, top, 0, static_cast<std::uint16_t>(plane));
          } else {
            TIFFWriteScanline(file, block.data(), top, static_cast<std::uint16_t>(plane));
          }
        }
      }
    }
    TIFFClose(file);
  }

  /// Save a grayscale PNG file with 16 bits.
  /// @param name Name in the folder of the test.
  /// @param height Number of rows.
  /// @param width Number of columns.
  /// @param values Rows of the image.
  void write_png(const std::string& name, std::uint32_t height, std::uint32_t width,
                 const std::vector<std::uint16_t>& values) const {
    png_image image{};
    image.version = PNG_IMAGE_VERSION;
    image.height = height;
    image.width = width;
    image.format = PNG_FORMAT_LINEAR_Y;
    ASSERT_NE(png_image_write_to_file(&image, (folder_ / name).string().c_str(), 0, values.data(), 0, nullptr), 0);
  }

  /// Message of the error that opening the folder gives.
  /// @return The message, empty without an error.
  [[nodiscard]] std::string error() const {
    try {
      static_cast<void>(ImageSource::open(folder_));
    } catch (const std::runtime_error& error) {
      return error.what();
    }
    return {};
  }

  std::filesystem::path folder_;
};

TEST_F(ImageSourceTest, Hdf5GivesTheSameAsLooseImages) {
  write_hdf5(photos());
  const Settings settings;
  const ImageSet loose = ImageSet::load(AUTOPANOSTITCH_CHURCH_FOLDER, settings);
  const ImageSet contained = ImageSet::load(folder_, settings);
  EXPECT_EQ(ImageSource::count(folder_), 3U);
  ASSERT_EQ(contained.images().size(), loose.images().size());
  for (std::size_t i = 0; i < loose.images().size(); ++i) {
    EXPECT_EQ(contained.images()[i].name, loose.images()[i].name);
    EXPECT_EQ(contained.images()[i].pixels, loose.images()[i].pixels);
    EXPECT_EQ(contained.images()[i].features.descriptors.numbers, loose.images()[i].features.descriptors.numbers);
  }
}

TEST_F(ImageSourceTest, ReadsTheStartOnly) {
  write_hdf5(photos());
  const auto source = ImageSource::open(folder_);
  EXPECT_FALSE(source->image(0, ImageFile::head_size).can_be_deep());
}

TEST_F(ImageSourceTest, SortsNamesAndPrefersLooseImages) {
  write("images.arrow", arrow_sample);
  for (const std::string name : {"b.jpg", "a.jpg", "C.PNG", "notes.txt"}) write(name, name);
  const auto source = ImageSource::open(folder_);
  ASSERT_EQ(source->size(), 3U);
  EXPECT_EQ(source->name(0), "a.jpg");
  EXPECT_EQ(source->name(1), "b.jpg");
  EXPECT_EQ(source->name(2), "C.PNG");
}

TEST_F(ImageSourceTest, EmptyFolderHasNoImages) { EXPECT_EQ(ImageSource::open(folder_)->size(), 0U); }

TEST_F(ImageSourceTest, ArrowFilesOfAFolderAreOneSet) {
  std::filesystem::create_directories(folder_ / "train");
  write("train/data-00000-of-00002.arrow", arrow_sample);
  write("train/data-00001-of-00002.arrow", arrow_sample);
  write("train/cache-1.arrow", std::string{"not for us"});
  const auto source = ImageSource::open(folder_);
  std::vector<std::string> names;
  for (std::size_t i = 0; i < source->size(); ++i) names.push_back(source->name(i));
  EXPECT_EQ(names,
            (std::vector<std::string>{"000003", "000007", "A.jpg", "A.jpg", "c.jpg", "c.jpg", "z.jpg", "z.jpg"}));
}

TEST_F(ImageSourceTest, ArrowFileReturnsTheContents) {
  const ArrowFile file{write("images.arrow", arrow_sample)};
  ASSERT_EQ(file.names(), (std::vector<std::string>{"photos/c.jpg", "A.jpg", "", "z.jpg"}));
  const auto text = [&](std::size_t row, std::optional<std::size_t> most = {}) {
    const Bytes bytes = file.read(row, most);
    return std::string{bytes.begin(), bytes.end()};
  };
  EXPECT_EQ(text(0), "third");
  EXPECT_EQ(text(1), "first");
  EXPECT_EQ(text(2), "second");
  EXPECT_EQ(text(2, 3), "sec");
  EXPECT_THROW(text(3), std::runtime_error);
}

TEST_F(ImageSourceTest, DamagedArrowFileIsAnError) {
  // Wherever the file ends or a byte is wrong: an error or a result, no crash
  const auto read = [&](const Bytes& content) {
    try {
      const ArrowFile file{"damaged.arrow",
                           std::make_unique<std::istringstream>(std::string{content.begin(), content.end()})};
      for (std::size_t row = 0; row < file.names().size(); ++row) static_cast<void>(file.read(row, {}));
    } catch (const std::runtime_error&) {
      return false;
    }
    return true;
  };
  const Bytes good{arrow_sample.begin(), arrow_sample.end()};
  for (std::size_t size = 0; size < good.size(); ++size)
    read({good.begin(), good.begin() + static_cast<std::ptrdiff_t>(size)});
  for (std::size_t at = 0; at < good.size(); ++at) {
    for (const int mask : {0xFF, 0x01, 0x80}) {
      Bytes wrong = good;
      wrong[at] = static_cast<std::uint8_t>(wrong[at] ^ mask);
      read(wrong);
    }
  }
  EXPECT_FALSE(read({good.begin(), good.begin() + 100}));
}

TEST_F(ImageSourceTest, DamagedHdf5FilesNameTheFile) {
  const std::filesystem::path path = write("images.h5", std::string{"not an HDF5 file"});
  EXPECT_NE(error().find("images.h5"), std::string::npos);
  EXPECT_EQ(ImageSource::count(folder_), 0U);

  write_hdf5(photos(), 1'000'000'000'000);
  EXPECT_NE(error().find("offsets"), std::string::npos);

  const hid_t file = H5Fcreate(path.string().c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
  H5Fclose(file);
  EXPECT_NE(error().find("names"), std::string::npos);

  write("second.hdf5", std::string{});
  EXPECT_NE(error().find("several"), std::string::npos);
}

TEST_F(ImageSourceTest, WrongChecksumIsAnError) {
  const Files files = photos();
  const std::filesystem::path path = write_hdf5(files);
  Bytes content = ImageFile::content(path);
  const Bytes& first = files.front().second;
  const auto at = std::search(content.begin(), content.end(), first.begin() + 1000, first.begin() + 1040);
  ASSERT_NE(at, content.end());
  *at ^= 1;
  write("images.h5", content);
  const auto source = ImageSource::open(folder_);
  int errors = 0;
  for (std::size_t i = 0; i < source->size(); ++i) {
    try {
      static_cast<void>(source->image(i));
    } catch (const std::runtime_error&) {
      ++errors;
    }
  }
  EXPECT_EQ(errors, 1);
}

TEST_F(ImageSourceTest, OneRangeForAllDeepImages) {
  // The same brightness stays the same in all images
  std::vector<std::uint16_t> dark;
  for (int y = 0; y < 100; ++y)
    for (int x = 0; x < 1000; ++x) dark.push_back(static_cast<std::uint16_t>(1000 + x));
  std::vector<std::uint16_t> bright = dark;
  for (std::uint16_t& value : bright) value = static_cast<std::uint16_t>(value + 1000);
  write_png("1.png", 100, 1000, dark);
  write_tiff("2.tif", 100, 1000, bright);

  const auto source = ImageSource::open(folder_);
  const auto tones = ToneRange::of(*source);
  ASSERT_TRUE(tones.has_value());
  EXPECT_EQ(tones->low(), 1002);
  EXPECT_EQ(tones->high(), 2997);
  const Raster first = source->image(0).read(true, &*tones);
  const Raster second = source->image(1).read(true, &*tones);
  EXPECT_EQ(first.row(0)[0], 0);
  EXPECT_EQ(second.row(0)[3 * 999], 255);
  EXPECT_NEAR(first.row(0)[3 * 999], second.row(0)[0], 1);
  EXPECT_GT((std::set<std::uint8_t>{first.row(0), first.row(1)}.size()), 120U);  // dividing by 256 would leave 4
}

TEST_F(ImageSourceTest, ReadsAllLayoutsOfDeepTiffFiles) {
  constexpr std::uint32_t height = 37;
  constexpr std::uint32_t width = 45;
  for (const std::size_t samples : {1U, 3U}) {
    std::vector<std::uint16_t> values;
    for (std::size_t k = 0; k < height * width * samples; ++k) values.push_back(static_cast<std::uint16_t>(7919 * k));
    for (const bool is_tiled : {false, true}) {
      for (const bool is_separate : {false, true}) {
        write_tiff("image.tif", height, width, values, is_tiled, is_separate);
        const DeepRaster image = ImageFile{folder_ / "image.tif"}.read_deep();
        ASSERT_EQ(image.values.size(), height * width * 3U);
        for (std::size_t k = 0; k < image.values.size(); ++k)
          ASSERT_EQ(image.values[k], values[samples == 3 ? k : k / 3]) << samples << is_tiled << is_separate;
      }
    }
  }
}

TEST(ToneRangeTest, RoundsAndLimits) {
  const DeepRaster image{1, 3, {0, 10, 11, 137, 138, 264, 265, 65535, 10}};
  const Raster reduced = ToneRange{10, 265}.reduce(image);
  EXPECT_EQ((std::vector<int>{reduced.row(0), reduced.row(0) + 9}),
            (std::vector<int>{0, 0, 1, 127, 128, 254, 255, 255, 0}));
  for (const std::size_t value : {0U, 7U, 65535U}) {  // images of a single brightness
    std::vector<std::uint64_t> counts(ToneRange::levels);
    counts[value] = 5;
    const ToneRange tones = ToneRange::of_counts(counts);
    EXPECT_GE(tones.low(), 0);
    EXPECT_LT(tones.low(), tones.high());
    EXPECT_LT(tones.high(), ToneRange::levels);
  }
}

TEST(ToneRangeTest, EightBitsNeverChange) {
  const auto source = ImageSource::open(AUTOPANOSTITCH_CHURCH_FOLDER);
  EXPECT_FALSE(ToneRange::of(*source).has_value());
  const ToneRange tones{100, 200};
  EXPECT_EQ(source->image(0).read(true), source->image(0).read(true, &tones));
}

TEST_F(ImageSourceTest, ListOfImageSets) {
  for (const std::string name : {"a", "b, with a comma", "c"})
    std::filesystem::create_directories(folder_ / "source" / name);
  const auto file = write("sets.txt", "\xEF\xBB\xBF# chosen sets\r\nsource\\c\r\n\n  source/b, with a comma  \n" +
                                          (folder_ / "source" / "a").string() + "\n");
  std::vector<std::string> names;
  for (const auto& path : ImageSet::listed_folders(file, folder_)) names.push_back(path.filename().string());
  EXPECT_EQ(names, (std::vector<std::string>{"c", "b, with a comma", "a"}));
  write("sets.txt", std::string{"source/c\nsource/missing\n"});
  EXPECT_THROW(static_cast<void>(ImageSet::listed_folders(file, folder_)), SettingsError);
  EXPECT_THROW(static_cast<void>(ImageSet::listed_folders(folder_ / "nothing.txt", folder_)), SettingsError);
}

}  // namespace
}  // namespace autopanostitch
