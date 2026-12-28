#include "autopanostitch/settings.h"

#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace autopanostitch {
namespace {

/// Writes its settings files to a temporary folder.
class SettingsTest : public ::testing::Test {
 protected:
  /// Message of the error that a value causes; empty if it is accepted.
  /// @param name Name of the setting.
  /// @param value Value as text.
  /// @return The message.
  static std::string error_of(const std::string& name, const std::string& value) {
    Settings settings;
    try {
      settings.set(name, value);
    } catch (const SettingsError& error) {
      return error.what();
    }
    return "";
  }

  /// Write a settings file to a temporary folder.
  /// @param text Contents of the file.
  /// @return Path of the file.
  static std::filesystem::path write_file(const std::string& text) {
    const auto* test = ::testing::UnitTest::GetInstance()->current_test_info();
    const auto file = std::filesystem::path{::testing::TempDir()} / (std::string{test->name()} + "_settings.yaml");
    std::ofstream{file} << text;
    return file;
  }

  Settings settings_;
};

TEST_F(SettingsTest, WrongValueNamesTheSetting) {
  const std::vector<std::vector<std::string>> wrong{{"matching.method", "fast"},
                                                    {"features.detector", "sfit"},
                                                    {"features.detector", "vl_SIFT"},
                                                    {"panorama.projection", "flat"},
                                                    {"panorama.cameraMotion", "walking"},
                                                    {"blending.method", "blur"},
                                                    {"output.format", "gif"},
                                                    {"matching.maxRatio", "2"},
                                                    {"matching.maxRatio", "0"},
                                                    {"matching.maxRatio", "0.5x"},
                                                    {"images.maxHeight", "-1"},
                                                    {"parallel.imageSets", "1.5"},
                                                    {"matching.k", "1"},
                                                    {"matching.pairwise", "yes"},
                                                    {"straightening.upAngles", "1,2"},
                                                    {"verification.confidence", "100"}};
  for (const auto& entry : wrong) {
    const std::string key = entry[0].substr(entry[0].find('.') + 1);
    EXPECT_NE(error_of(entry[0], entry[1]).find(key), std::string::npos) << entry[0] << " = " << entry[1];
  }
}

TEST_F(SettingsTest, WrongValueKeepsTheOldOne) {
  settings_.matching.max_ratio = 0.7;
  EXPECT_THROW(settings_.matching.max_ratio = 1.5, SettingsError);
  EXPECT_THROW(settings_.matching.max_ratio = std::nan(""), SettingsError);
  EXPECT_DOUBLE_EQ(settings_.matching.max_ratio, 0.7);
}

TEST_F(SettingsTest, ErrorListsTheAllowedValues) {
  EXPECT_NE(error_of("output.format", "gif").find("jpg, png, tif"), std::string::npos);
  EXPECT_NE(error_of("matching.maxRatio", "2").find("(0, 1]"), std::string::npos);
}

TEST_F(SettingsTest, CaseDoesNotMatter) {
  settings_.set("matching.method", "EXHAUSTIVE");
  settings_.set("panorama.projection", "PLANAR, transversevedutismo");
  EXPECT_EQ(settings_.matching.method.value(), "Exhaustive");
  EXPECT_EQ(settings_.panorama.projection.value().back(), "transverseVedutismo");
}

TEST_F(SettingsTest, UnknownKeyIsAnError) {
  EXPECT_THROW(settings_.set("matching.maxRatoi", "0.5"), SettingsError);
  EXPECT_THROW(settings_.set("macthing.maxRatio", "0.5"), SettingsError);
  EXPECT_THROW(settings_.load(write_file("matching:\n  maxRatoi: 0.5\n")), SettingsError);
}

TEST_F(SettingsTest, FileThenArguments) {
  settings_.load(write_file(
      "matching:\n  maxRatio: 0.7\n  k: 4\npanorama:\n  projection: [planar, spherical]\n  maxWidth: .inf\n"));
  settings_.apply_arguments(std::vector<std::string>{"--matching.k", "5", "--output.save=false"});
  EXPECT_DOUBLE_EQ(settings_.matching.max_ratio, 0.7);
  EXPECT_EQ(settings_.matching.k, 5);
  EXPECT_FALSE(settings_.output.save);
  EXPECT_EQ(settings_.panorama.projection.value(), (std::vector<std::string>{"planar", "spherical"}));
  EXPECT_TRUE(std::isinf(settings_.panorama.max_width.value()));
}

TEST_F(SettingsTest, WrongFileChangesNothing) {
  EXPECT_THROW(settings_.load(write_file("matching:\n  k: 4\n  maxRatio: 7\n")), SettingsError);
  EXPECT_EQ(settings_.matching.k, 10);
}

TEST_F(SettingsTest, RelativeFoldersStartAtTheFile) {
  const auto file = write_file("files:\n  imageFolder: sub/images\n  saveFolder: \"\"\n");
  settings_.load(file);
  EXPECT_EQ(std::filesystem::path{settings_.files.image_folder.value()},
            (file.parent_path() / "sub" / "images").lexically_normal());
  EXPECT_TRUE(settings_.files.save_folder.value().empty());
}

// inputs.yaml lists every setting. Its folders are the user's; other values may differ too.
TEST_F(SettingsTest, InputsFileIsComplete) {
  settings_.load(AUTOPANOSTITCH_INPUTS_FILE);
  std::ifstream stream{AUTOPANOSTITCH_INPUTS_FILE};
  const std::string text{std::istreambuf_iterator<char>{stream}, {}};
  for (SettingsGroup* group : settings_.groups()) {
    const std::size_t start = text.find("\n" + group->name() + ":\n");
    ASSERT_NE(start, std::string::npos) << group->name();
    const std::string section = text.substr(start, text.find("\n\n", start) - start);
    for (const AnySetting* setting : group->settings())
      EXPECT_NE(section.find("\n  " + setting->key() + ":"), std::string::npos)
          << group->name() << "." << setting->key();
  }
}

}  // namespace
}  // namespace autopanostitch
