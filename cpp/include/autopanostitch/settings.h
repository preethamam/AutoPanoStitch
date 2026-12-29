#pragma once

#include <filesystem>
#include <limits>
#include <span>
#include <string>
#include <vector>

#include "autopanostitch/setting.h"

namespace autopanostitch {

/// Base class of the settings groups.
class SettingsGroup {
 public:
  virtual ~SettingsGroup() = default;

  /// @return Name of the group in the settings file.
  [[nodiscard]] virtual std::string name() const = 0;

  /// @return All settings of the group, in the order of the settings file.
  [[nodiscard]] virtual std::vector<AnySetting*> settings() = 0;

 protected:
  SettingsGroup() = default;
  SettingsGroup(const SettingsGroup&) = default;
  SettingsGroup(SettingsGroup&&) = default;
  SettingsGroup& operator=(const SettingsGroup&) = default;
  SettingsGroup& operator=(SettingsGroup&&) = default;

  /// Stands for "no limit".
  static constexpr double inf = std::numeric_limits<double>::infinity();

  /// Setting that is true or false.
  /// @param key Key in the settings file.
  /// @param value Default value.
  /// @return The setting.
  static Setting<bool> flag(std::string key, bool value);
  /// A whole number of at least `smallest`.
  /// @param key Key in the settings file.
  /// @param value Default value.
  /// @param smallest Smallest allowed value.
  /// @return The setting.
  static Setting<int> count(std::string key, int value, int smallest);
  /// A number in [low, high]; `open_low` and `open_high` exclude the limits themselves.
  /// @param key Key in the settings file.
  /// @param value Default value.
  /// @param low Lower limit.
  /// @param high Upper limit.
  /// @param open_low true: the lower limit itself is not allowed.
  /// @param open_high true: the upper limit itself is not allowed.
  /// @return The setting.
  static Setting<double> number(std::string key, double value, double low, double high, bool open_low = false,
                                bool open_high = false);
  /// A text without rules, at first empty; for folders.
  /// @param key Key in the settings file.
  /// @return The setting.
  static Setting<std::string> any_text(std::string key);
  /// One of several texts, regardless of upper and lower case.
  /// @param key Key in the settings file.
  /// @param value Default value.
  /// @param allowed The texts that can be chosen.
  /// @return The setting.
  static Setting<std::string> choice(std::string key, std::string value, std::vector<std::string> allowed);
};

/// Folders of the images and results, and the log file.
class FilesSettings final : public SettingsGroup {
 public:
  /// Folder that holds one subfolder of images per image set.
  Setting<std::string> image_folder = any_text("imageFolder");
  /// Folder inside image_folder that holds the image sets; empty: image_folder itself.
  Setting<std::string> subfolder = any_text("subfolder");
  /// Text file with one image set per line, as a folder inside image_folder and subfolder, or with its full path;
  /// empty: all folders.
  Setting<std::string> set_list = any_text("setList");
  /// Folder for the panoramas; needed if output.save is true.
  Setting<std::string> save_folder = any_text("saveFolder");
  /// Write the messages of a run to log.txt.
  Setting<bool> write_log = flag("writeLog", true);
  /// Folder for log.txt; empty: save_folder.
  Setting<std::string> log_folder = any_text("logFolder");

  [[nodiscard]] std::string name() const override { return "files"; }
  [[nodiscard]] std::vector<AnySetting*> settings() override;
};

/// Threads, GPUs and image sets at the same time.
class ParallelSettings final : public SettingsGroup {
 public:
  /// Number of threads; 0: all processors.
  Setting<int> num_workers = count("numWorkers", 0, 0);
  /// Image sets stitched at the same time: "auto" or a number.
  Setting<std::string> image_sets = count_or_auto("imageSets");
  /// Used by the Python version only: there, sets with more images get more threads.
  Setting<int> large_set = count("largeSet", 10, 0);
  /// Largest number of GPUs that work together. The result is the same.
  Setting<int> max_gpus = count("maxGPUs", std::numeric_limits<int>::max(), 0);

  [[nodiscard]] std::string name() const override { return "parallel"; }
  [[nodiscard]] std::vector<AnySetting*> settings() override;

 private:
  /// "auto", which is the default value, or a whole number of at least 1.
  /// @param key Key in the settings file.
  /// @return The setting.
  static Setting<std::string> count_or_auto(std::string key);
};

/// Orientation and size of the images for the alignment.
class ImagesSettings final : public SettingsGroup {
 public:
  /// Turn the images upright with their EXIF data.
  Setting<bool> auto_orientation = flag("autoOrientation", true);
  /// Largest image height for the alignment in pixels.
  Setting<double> max_height = number("maxHeight", 800, 0, inf, true);
  /// Largest image width for the alignment in pixels.
  Setting<double> max_width = number("maxWidth", 800, 0, inf, true);

  [[nodiscard]] std::string name() const override { return "images"; }
  [[nodiscard]] std::vector<AnySetting*> settings() override;
};

/// Feature detector and the settings of SIFT.
class FeaturesSettings final : public SettingsGroup {
 public:
  /// Not binary: SIFT, SURF, KAZE; binary: HARRIS, FAST, BRISK, ORB.
  Setting<std::string> detector =
      choice("detector", "SIFT", {"SIFT", "HARRIS", "FAST", "SURF", "BRISK", "ORB", "KAZE"});
  /// SIFT only: sigma of the Gaussian.
  Setting<double> sigma = number("sigma", 1.6, 0, inf, true, true);
  /// SIFT only: number of layers in each octave.
  Setting<int> layers_in_octave = count("layersInOctave", 4, 1);
  /// SIFT only: removes weak features in regions of low contrast.
  Setting<double> contrast_threshold = number("contrastThreshold", 0.00133, 0, 1);
  /// SIFT only: removes unstable features on edges.
  Setting<double> edge_threshold = number("edgeThreshold", 6, 1, inf, false, true);

  [[nodiscard]] std::string name() const override { return "features"; }
  [[nodiscard]] std::vector<AnySetting*> settings() override;
};

/// Search for matching features.
class MatchingSettings final : public SettingsGroup {
 public:
  /// true: match pairs of images; false: all images together.
  Setting<bool> pairwise = flag("pairwise", false);
  /// Ratio test.
  Setting<double> max_ratio = number("maxRatio", 0.6, 0, 1, true);
  /// Pairwise only. true: OpenCV, set up like matchFeatures of MATLAB; false: own code.
  Setting<bool> use_opencv = flag("useOpenCV", true);
  /// Compare all features on the GPUs: pairs with use_opencv, all images together with brute_force.
  Setting<bool> use_gpu = flag("useGPU", true);
  /// Pairwise only: search on the CPU, with OpenCV or own code.
  Setting<std::string> method = choice("method", "Approximate", {"Exhaustive", "Approximate"});
  /// Pairwise only: approximate search of the own code, from fast to slow.
  Setting<std::string> nearest_neighbor =
      choice("nearestNeighbor", "subsetpdist2", {"pca2nn", "subsetpdist2", "kdtree"});
  /// Pairwise only: largest distance of a match in percent; 10 or more for binary features.
  Setting<double> threshold = number("threshold", 1.5, 0, 100, true);
  /// Global only: neighbors per feature.
  Setting<int> k = count("k", 10, 2);
  /// Global only: compare all features (exact) instead of searching with FLANN.
  Setting<bool> brute_force = flag("bruteForce", false);

  [[nodiscard]] std::string name() const override { return "matching"; }
  [[nodiscard]] std::vector<AnySetting*> settings() override;
};

/// Check of the image pairs with a homography.
class VerificationSettings final : public SettingsGroup {
 public:
  /// true: findHomography of OpenCV, set up like estgeotform2d of MATLAB; false: method.
  Setting<bool> use_opencv = flag("useOpenCV", false);
  /// Robust estimation with own code.
  Setting<std::string> method = choice("method", "ransac", {"ransac", "mlesac"});
  /// Candidate pairs per image.
  Setting<int> max_candidates = count("maxCandidates", 6, 1);
  /// Largest number of trials.
  Setting<int> max_trials = count("maxTrials", 1000, 1);
  /// Largest distance of an inlier in pixels.
  Setting<double> max_distance = number("maxDistance", 3.5, 0, inf, true, true);
  /// Confidence to find the best model in percent.
  Setting<double> confidence = number("confidence", 99.9, 0, 100, true, true);
  /// Seed of the random numbers; every image pair has its own stream.
  Setting<int> seed = count("seed", 0, 0);
  /// Show the graph of the linked images.
  Setting<bool> show_graph = flag("showGraph", false);
  /// Show the matches of all linked pairs, one after another.
  Setting<bool> show_matches = flag("showMatches", false);

  [[nodiscard]] std::string name() const override { return "verification"; }
  [[nodiscard]] std::vector<AnySetting*> settings() override;
};

/// Bundle adjustment.
class AdjustmentSettings final : public SettingsGroup {
 public:
  /// Largest number of Levenberg-Marquardt iterations.
  Setting<int> max_iterations = count("maxIterations", 100, 1);
  /// First damping factor.
  Setting<double> lambda = number("lambda", 1e-3, 0, inf, true, true);
  /// Limit of the Huber cost in pixels.
  Setting<double> huber_sigma = number("huberSigma", 2, 0, inf, true);
  /// Largest number of matches per image pair.
  Setting<double> max_matches = number("maxMatches", 500, 0, inf, true);
  /// false: errors in both images; true: in one image.
  Setting<bool> one_direction = flag("oneDirection", false);
  /// Start value of the focal length.
  Setting<std::string> focal_method =
      choice("focalMethod", "shumSzeliskiOneHPaper", {"shumSzeliskiOneHPaper", "wConstraint"});
  /// Report every step of the adjustment.
  Setting<bool> verbose = flag("verbose", false);
  /// Report the start values of the cameras.
  Setting<bool> verbose_init = flag("verboseInit", false);

  [[nodiscard]] std::string name() const override { return "adjustment"; }
  [[nodiscard]] std::vector<AnySetting*> settings() override;
};

/// Straightening of the panoramas.
class StraighteningSettings final : public SettingsGroup {
 public:
  /// Straighten the panoramas of rotating cameras.
  Setting<bool> enabled = flag("enabled", true);
  /// Three limits of the angle between "up" and the world axis in degrees.
  Setting<std::vector<double>> up_angles = three_angles("upAngles", {60, 60, 105});
  /// Largest rotation in degrees.
  Setting<double> max_rotation = number("maxRotation", 90, 0, inf);

  [[nodiscard]] std::string name() const override { return "straightening"; }
  [[nodiscard]] std::vector<AnySetting*> settings() override;

 private:
  /// A list of three numbers.
  /// @param key Key in the settings file.
  /// @param value Default value.
  /// @return The setting.
  static Setting<std::vector<double>> three_angles(std::string key, std::vector<double> value);
};

/// Camera motion, projection and size of the panorama.
class PanoramaSettings final : public SettingsGroup {
 public:
  /// How the camera moved; "auto" detects flat scans and chooses their motion.
  Setting<std::string> camera_motion =
      choice("cameraMotion", "auto", {"auto", "rotating", "planar", "planarSkew", "planarPerspective", "translation"});
  /// One or several names of projection_names().
  Setting<std::vector<std::string>> projection = projections("projection");
  /// true: render the original images; false: the reduced ones.
  Setting<bool> full_size = flag("fullSize", false);
  /// Panorama size in percent of the full size.
  Setting<double> scale = number("scale", 100, 0, 100, true);
  /// Largest panorama width in pixels.
  Setting<double> max_width = number("maxWidth", inf, 0, inf, true);
  /// Largest panorama height in pixels.
  Setting<double> max_height = number("maxHeight", inf, 0, inf, true);
  /// Color of the empty canvas.
  Setting<std::string> canvas_color = choice("canvasColor", "black", {"black", "white"});
  /// View of the planar projection.
  Setting<std::string> planar_view = choice("planarView", "center", {"center", "minCanvas", "reference"});
  /// Planar projection: false crops it to about 1.2 times the scene height.
  Setting<bool> planar_full_height = flag("planarFullHeight", true);
  /// Planar projection of 180 degrees or more.
  Setting<std::string> planar_wide_action = choice("planarWideAction", "cylindrical", {"cylindrical", "warn"});

  /// @return Names of all projections, "auto" and "all".
  [[nodiscard]] static const std::vector<std::string>& projection_names();

  [[nodiscard]] std::string name() const override { return "panorama"; }
  [[nodiscard]] std::vector<AnySetting*> settings() override;

 private:
  /// One or more of projection_names().
  /// @param key Key in the settings file.
  /// @return The setting, with the default value "auto".
  static Setting<std::vector<std::string>> projections(std::string key);
};

/// Gain compensation.
class GainsSettings final : public SettingsGroup {
 public:
  /// One gain per image and color channel.
  Setting<bool> enabled = flag("enabled", true);
  /// Standard deviation of the intensity error.
  Setting<double> sigma_n = number("sigmaN", 10, 0, inf, true, true);
  /// Standard deviation of the gain.
  Setting<double> sigma_g = number("sigmaG", 0.1, 0, inf, true, true);
  /// With graph-cut seams: one gain per image block as well.
  Setting<bool> per_block = flag("perBlock", true);

  [[nodiscard]] std::string name() const override { return "gains"; }
  [[nodiscard]] std::vector<AnySetting*> settings() override;
};

/// Seams and blending.
class BlendingSettings final : public SettingsGroup {
 public:
  /// How the images are blended.
  Setting<std::string> method = choice("method", "multiband", {"multiband", "linear", "none"});
  /// Multiband only: one image per pixel, or a weighted average.
  Setting<std::string> seam_finder = choice("seamFinder", "graphcut", {"graphcut", "none"});
  /// Graph cut only: number of bands.
  Setting<int> seam_bands = count("seamBands", 7, 1);
  /// Graph cut only: coarsest band near the seams, or over the whole overlap.
  Setting<std::string> seam_base = choice("seamBase", "seam", {"seam", "feather"});
  /// Without seams only: number of bands.
  Setting<int> bands = count("bands", 3, 1);
  /// Without seams only: sigma of the Gaussian.
  Setting<double> sigma = number("sigma", 1, 0, inf, false, true);

  [[nodiscard]] std::string name() const override { return "blending"; }
  [[nodiscard]] std::vector<AnySetting*> settings() override;
};

/// Files of the panorama.
class OutputSettings final : public SettingsGroup {
 public:
  /// Save the panoramas.
  Setting<bool> save = flag("save", true);
  /// Show the panoramas on the screen.
  Setting<bool> show = flag("show", false);
  /// File format.
  Setting<std::string> format = choice("format", "jpg", {"jpg", "png", "tif"});
  /// Quality of JPEG files.
  Setting<double> jpeg_quality = number("jpegQuality", 95, 0, 100);
  /// Draw the image numbers on the annotated copy.
  Setting<bool> image_numbers = flag("imageNumbers", true);
  /// Draw the image outlines on the annotated copy.
  Setting<bool> image_outlines = flag("imageOutlines", true);
  /// Save a cropped copy as well.
  Setting<bool> crop = flag("crop", false);
  /// Cropping: largest value of a black canvas.
  Setting<double> black_range = number("blackRange", 0, 0, 255);
  /// Cropping: smallest value of a white canvas.
  Setting<double> white_range = number("whiteRange", 250, 0, 255);

  [[nodiscard]] std::string name() const override { return "output"; }
  [[nodiscard]] std::vector<AnySetting*> settings() override;
};

/// All settings, one object per group. A new object has the default values.
///
///     Settings settings;
///     settings.matching.max_ratio = 0.7;             // checked, throws SettingsError
///     settings.load("inputs.yaml");                  // only the values that differ
///     settings.set("panorama.projection", "planar"); // as on the command line
class Settings {
 public:
  FilesSettings files;  ///< folders and the log file
  ParallelSettings parallel;  ///< threads, GPUs and image sets at the same time
  ImagesSettings images;  ///< reading and reducing the images
  FeaturesSettings features;  ///< feature detector
  MatchingSettings matching;  ///< matching of the features
  VerificationSettings verification;  ///< check of the image pairs
  AdjustmentSettings adjustment;  ///< bundle adjustment
  StraighteningSettings straightening;  ///< leveling of the horizon
  PanoramaSettings panorama;  ///< camera motion, projection and size
  GainsSettings gains;  ///< gain compensation
  BlendingSettings blending;  ///< seams and blending
  OutputSettings output;  ///< files of the panoramas

  /// Read a YAML file. Relative folders start at the folder of the file, and an unknown
  /// key is an error.
  /// Throws a SettingsError for a wrong value or a file that cannot be read.
  /// @param file Settings file, such as inputs.yaml.
  void load(const std::filesystem::path& file);

  /// Set one value from text; `name` is for example "matching.maxRatio". Lists are
  /// separated by commas.
  /// @param name Group and key, separated by a point.
  /// @param value New value.
  void set(const std::string& name, const std::string& value);

  /// Apply arguments such as `--matching.maxRatio 0.7` or `--matching.maxRatio=0.7`.
  /// Throws a SettingsError for anything else.
  /// @param arguments Arguments without the name of the program.
  void apply_arguments(std::span<const std::string> arguments);

  /// @return All groups, in the order of the settings file.
  [[nodiscard]] std::vector<SettingsGroup*> groups();

 private:
  /// A setting by its names in the file; throws a SettingsError with the known names otherwise.
  /// @param group Name of the group.
  /// @param key Key of the setting.
  /// @return The setting, which can be changed.
  [[nodiscard]] AnySetting& find(const std::string& group, const std::string& key);
};

}  // namespace autopanostitch
