#include "autopanostitch/settings.h"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <utility>

namespace autopanostitch {
namespace {

/// Finds texts regardless of upper and lower case.
class ChoiceRule {
 public:
  /// Rule for a list of texts.
  /// @param allowed The allowed texts in their usual spelling.
  explicit ChoiceRule(std::vector<std::string> allowed) : allowed_{std::move(allowed)} {}

  /// Whether a text is allowed; it is changed to the usual spelling.
  /// @param value Text to check; changed.
  /// @return Whether it is allowed.
  bool operator()(std::string& value) const {
    const auto match = std::ranges::find_if(allowed_, [&](const std::string& name) { return equal(name, value); });
    if (match == allowed_.end()) return false;
    value = *match;
    return true;
  }

  /// The same for all texts of a list, which must not be empty.
  /// @param values Texts to check; changed.
  /// @return Whether all are allowed.
  bool operator()(std::vector<std::string>& values) const {
    return !values.empty() && std::ranges::all_of(values, [this](std::string& value) { return (*this)(value); });
  }

  /// @return The allowed texts, separated by commas.
  [[nodiscard]] std::string description() const {
    std::string text;
    for (const std::string& name : allowed_) text += (text.empty() ? "" : ", ") + name;
    return text;
  }

 private:
  /// Change a capital letter A to Z to a small one.
  /// @param c Character.
  /// @return The changed character.
  static char lower(char c) { return c >= 'A' && c <= 'Z' ? static_cast<char>(c + 32) : c; }
  /// Compare two texts without regard to case.
  /// @param a First text.
  /// @param b Second text.
  /// @return Whether they are equal.
  static bool equal(const std::string& a, const std::string& b) {
    return std::ranges::equal(a, b, [](char x, char y) { return lower(x) == lower(y); });
  }

  std::vector<std::string> allowed_;
};

}  // namespace

// ---- Kinds of settings ----

Setting<bool> SettingsGroup::flag(std::string key, bool value) {
  return {std::move(key), value, "true, false", [](bool&) { return true; }};
}

Setting<int> SettingsGroup::count(std::string key, int value, int smallest) {
  return {std::move(key), value, "a whole number of at least " + std::to_string(smallest),
          [smallest](int& number) { return number >= smallest; }};
}

Setting<double> SettingsGroup::number(std::string key, double value, double low, double high, bool open_low,
                                      bool open_high) {
  const Setting<double> limits{"", low, "", [](double&) { return true; }};
  Setting<double> upper = limits;
  upper = high;
  const std::string range = std::string{"a number in the range "} + (open_low ? "(" : "[") + limits.text() + ", " +
                            upper.text() + (open_high ? ")" : "]");
  return {std::move(key), value, range, [=](double& number) {
            return (open_low ? number > low : number >= low) && (open_high ? number < high : number <= high);
          }};
}

Setting<std::string> SettingsGroup::any_text(std::string key) {
  return {std::move(key), "", "any text", [](std::string&) { return true; }};
}

Setting<std::string> SettingsGroup::choice(std::string key, std::string value, std::vector<std::string> allowed) {
  const ChoiceRule rule{std::move(allowed)};
  return {std::move(key), std::move(value), rule.description(), rule};
}

Setting<std::string> ParallelSettings::count_or_auto(std::string key) {
  return {std::move(key), "auto", "auto or a positive whole number", [](std::string& value) {
            if (ChoiceRule{{"auto"}}(value)) return true;
            return !value.empty() && value.size() < 7 && value.front() != '0' &&
                   std::ranges::all_of(value, [](char c) { return c >= '0' && c <= '9'; });
          }};
}

Setting<std::vector<double>> StraighteningSettings::three_angles(std::string key, std::vector<double> value) {
  return {std::move(key), std::move(value), "three numbers of at least 0", [](std::vector<double>& angles) {
            return angles.size() == 3 && std::ranges::all_of(angles, [](double a) { return a >= 0; });
          }};
}

const std::vector<std::string>& PanoramaSettings::projection_names() {
  static const std::vector<std::string> names{"auto",
                                              "all",
                                              "planar",
                                              "cylindrical",
                                              "spherical",
                                              "equirectangular",
                                              "stereographic",
                                              "mercator",
                                              "vedutismo",
                                              "fisheye",
                                              "orthographic",
                                              "transverseCylindrical",
                                              "transverseSpherical",
                                              "transverseMercator",
                                              "transverseVedutismo",
                                              "circularFisheye",
                                              "stereographicDown",
                                              "littlePlanet",
                                              "cubeFace",
                                              "fullSphere"};
  return names;
}

Setting<std::vector<std::string>> PanoramaSettings::projections(std::string key) {
  const ChoiceRule rule{projection_names()};
  return {std::move(key), {"auto"}, "one or several of " + rule.description(), rule};
}

// ---- Settings of each group ----

std::vector<AnySetting*> FilesSettings::settings() {
  return {&image_folder, &subfolder, &set_list, &save_folder, &write_log, &log_folder};
}
std::vector<AnySetting*> ParallelSettings::settings() { return {&num_workers, &image_sets, &large_set, &max_gpus}; }
std::vector<AnySetting*> ImagesSettings::settings() { return {&auto_orientation, &max_height, &max_width}; }
std::vector<AnySetting*> FeaturesSettings::settings() {
  return {&detector, &sigma, &layers_in_octave, &contrast_threshold, &edge_threshold};
}
std::vector<AnySetting*> MatchingSettings::settings() {
  return {&pairwise, &max_ratio, &use_opencv, &use_gpu, &method, &nearest_neighbor, &threshold, &k, &brute_force};
}
std::vector<AnySetting*> VerificationSettings::settings() {
  return {&use_opencv, &method, &max_candidates, &max_trials,  &max_distance,
          &confidence, &seed,   &show_graph,     &show_matches};
}
std::vector<AnySetting*> AdjustmentSettings::settings() {
  return {&max_iterations, &lambda, &huber_sigma, &max_matches, &one_direction, &focal_method, &verbose, &verbose_init};
}
std::vector<AnySetting*> StraighteningSettings::settings() { return {&enabled, &up_angles, &max_rotation}; }
std::vector<AnySetting*> PanoramaSettings::settings() {
  return {&camera_motion, &projection,         &full_size,         &scale, &max_width, &max_height, &canvas_color,
          &planar_view,   &planar_full_height, &planar_wide_action};
}
std::vector<AnySetting*> GainsSettings::settings() { return {&enabled, &sigma_n, &sigma_g, &per_block}; }
std::vector<AnySetting*> BlendingSettings::settings() {
  return {&method, &seam_finder, &seam_bands, &seam_base, &bands, &sigma};
}
std::vector<AnySetting*> OutputSettings::settings() {
  return {&save, &show, &format, &jpeg_quality, &image_numbers, &image_outlines, &crop, &black_range, &white_range};
}

// ---- All settings ----

std::vector<SettingsGroup*> Settings::groups() {
  return {&files,      &parallel,      &images,   &features, &matching, &verification,
          &adjustment, &straightening, &panorama, &gains,    &blending, &output};
}

AnySetting& Settings::find(const std::string& group, const std::string& key) {
  for (SettingsGroup* candidate : groups()) {
    if (candidate->name() != group) continue;
    std::string known;
    for (AnySetting* setting : candidate->settings()) {
      if (setting->key() == key) return *setting;
      known += (known.empty() ? "" : ", ") + setting->key();
    }
    throw SettingsError("Unknown setting: " + group + "." + key + ". The group " + group + " has: " + known + ".");
  }
  std::string known;
  for (const SettingsGroup* candidate : groups()) known += (known.empty() ? "" : ", ") + candidate->name();
  throw SettingsError("Unknown group of settings: " + group + ". The groups are: " + known + ".");
}

void Settings::load(const std::filesystem::path& file) {
  std::ifstream stream{file};
  if (!stream) throw SettingsError("Cannot read the settings file " + file.string() + ".");

  Settings loaded = *this;  // a wrong file changes nothing
  try {
    const YAML::Node root = YAML::Load(stream);
    if (!root.IsNull() && !root.IsMap()) throw SettingsError("The file must consist of groups.");

    for (const auto& group : root) {
      const auto group_name = group.first.as<std::string>();
      if (group.second.IsNull()) continue;
      if (!group.second.IsMap()) throw SettingsError("The group " + group_name + " has no settings.");
      for (const auto& entry : group.second) {
        AnySetting& setting = loaded.find(group_name, entry.first.as<std::string>());
        std::vector<std::string> parts;
        if (entry.second.IsSequence()) {
          for (const auto& part : entry.second) parts.push_back(part.as<std::string>());
        } else {
          parts.push_back(entry.second.IsNull() ? "" : entry.second.as<std::string>());
        }
        setting.assign_text(parts);

        const bool is_folder = &setting == &loaded.files.image_folder || &setting == &loaded.files.set_list ||
                               &setting == &loaded.files.save_folder || &setting == &loaded.files.log_folder;
        if (is_folder && !parts.front().empty()) {
          const std::u8string text{parts.front().begin(), parts.front().end()};
          const auto folder = std::filesystem::absolute(file).parent_path() / std::filesystem::path{text};
          const std::u8string full = folder.lexically_normal().u8string();
          setting.assign_text({std::string{full.begin(), full.end()}});
        }
      }
    }
  } catch (const YAML::Exception& error) {
    throw SettingsError(file.string() + ": " + error.what());
  } catch (const SettingsError& error) {
    throw SettingsError(file.string() + ": " + error.what());
  }
  *this = std::move(loaded);
}

void Settings::set(const std::string& name, const std::string& value) {
  const std::size_t dot = name.find('.');
  if (dot == std::string::npos) throw SettingsError("Write settings as group.name, not \"" + name + "\".");
  AnySetting& setting = find(name.substr(0, dot), name.substr(dot + 1));

  std::vector<std::string> parts{value};
  if (dynamic_cast<Setting<std::vector<double>>*>(&setting) ||
      dynamic_cast<Setting<std::vector<std::string>>*>(&setting)) {
    parts.clear();
    for (std::size_t start = 0; start <= value.size();) {
      const std::size_t end = std::min(value.find(',', start), value.size());
      std::string part = value.substr(start, end - start);
      std::erase(part, ' ');
      parts.push_back(std::move(part));
      start = end + 1;
    }
  }
  setting.assign_text(parts);
}

void Settings::apply_arguments(std::span<const std::string> arguments) {
  for (std::size_t i = 0; i < arguments.size(); ++i) {
    const std::string& argument = arguments[i];
    if (!argument.starts_with("--")) throw SettingsError("Unexpected argument: " + argument + ".");
    if (const std::size_t equal = argument.find('='); equal != std::string::npos) {
      set(argument.substr(2, equal - 2), argument.substr(equal + 1));
    } else {
      if (i + 1 == arguments.size()) throw SettingsError("The value of " + argument + " is missing.");
      set(argument.substr(2), arguments[++i]);
    }
  }
}

}  // namespace autopanostitch
