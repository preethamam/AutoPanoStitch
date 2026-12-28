#include <gtest/gtest.h>

#include <algorithm>
#include <map>
#include <memory>
#include <set>

#include "autopanostitch/bundle_adjuster.h"
#include "autopanostitch/feature_matcher.h"
#include "autopanostitch/image_matcher.h"
#include "autopanostitch/panorama_renderer.h"
#include "autopanostitch/straightener.h"
#include "reference_set.h"
#include "utils/rotation.h"

namespace autopanostitch {
namespace {

/// Every step gets the saved input of the MATLAB program, and its output is compared with
/// the saved output. The limits are those of the requirements.
class ReferenceTest : public testing::TestWithParam<std::string> {
 protected:
  void SetUp() override {
    static std::map<std::string, std::shared_ptr<const ReferenceSet>> sets;  // the last one only
    if (!sets.contains(GetParam())) {
      sets.clear();
      sets[GetParam()] = std::make_shared<ReferenceSet>(
          ReferenceSet::read(std::string{AUTOPANOSTITCH_REFERENCE_DATA} + "/" + GetParam() + ".mat"));
    }
    set_ = sets[GetParam()];
  }

  using LinkSet = std::set<std::pair<int, int>>;
  /// The images of each pair.
  /// @param pairs Pairs of images.
  /// @return Pairs of indices.
  static LinkSet names(const std::vector<ImagePair>& pairs) {
    LinkSet result;
    for (const ImagePair& pair : pairs) result.emplace(pair.i, pair.j);
    return result;
  }

  /// Number of matches that are only in one of two lists.
  /// @param a First list.
  /// @param b Second list.
  /// @return Number of matches.
  static std::size_t differences(std::vector<Match> a, std::vector<Match> b) {
    std::ranges::sort(a);
    std::ranges::sort(b);
    std::vector<Match> only;
    std::ranges::set_symmetric_difference(a, b, std::back_inserter(only));
    return only.size();
  }

  /// Compare the exact matches of all pairs with those of MATLAB.
  /// @param gpus Largest number of GPUs; 0: use OpenCV on the CPU.
  void expect_same_matches(int gpus) const {
    Settings settings;
    settings.matching.pairwise = true;
    settings.matching.method = "Exhaustive";
    const DevicePool devices{gpus};
    if (gpus > 0 && devices.empty()) GTEST_SKIP() << "No GPU";
    const std::vector<ImagePair> pairs = FeatureMatcher::create(settings, devices)->match(set_->images);
    ASSERT_EQ(pairs.size(), set_->pairs.size());
    std::size_t total = 0;
    std::size_t different = 0;
    for (std::size_t p = 0; p < pairs.size(); ++p) {
      total += set_->pairs[p].matches.size();
      different += differences(pairs[p].matches, set_->pairs[p].matches);
    }
    std::printf("  %zu matches, %zu different\n", total, different);
    EXPECT_LE(static_cast<double>(different), 1e-3 * static_cast<double>(total));  // ties and rounding
  }

  /// Mean distance between the predictions of two sets of cameras is not needed: the cameras
  /// themselves have to agree.
  /// @param found Panorama of this program.
  /// @param expected Panorama of MATLAB.
  /// @param most_corner Largest error at the corners of flat images in pixels.
  static void expect_same_cameras(const Panorama& found, const Panorama& expected, double most_corner = 0.5) {
    ASSERT_EQ(found.images, expected.images);
    EXPECT_EQ(found.reference, expected.reference);
    ASSERT_EQ(found.motion("auto"), expected.motion("auto"));
    double focal = 0;
    double angle = 0;
    double corner = 0;
    for (std::size_t k = 0; k < found.cameras.size(); ++k) {
      const Camera& a = found.cameras[k];
      const Camera& b = expected.cameras[k];
      if (a.is_planar()) {
        for (const Vector2& point : {Vector2{0, 0}, Vector2{2 * a.center_x(), 0}, Vector2{0, 2 * a.center_y()},
                                     Vector2{2 * a.center_x(), 2 * a.center_y()}})
          corner = std::max(corner, ((a.plane_homography * point.homogeneous()).hnormalized() -
                                     (b.plane_homography * point.homogeneous()).hnormalized())
                                        .norm());
      } else {
        focal = std::max(focal, std::abs(a.focal() / b.focal() - 1));
        angle = std::max(angle, Rotation::angle(a.rotation * b.rotation.transpose()));
      }
    }
    std::printf("  panorama %d, %zu images, %s: f %.4f%%, rotation %.4f deg, corners %.3f px\n", found.number + 1,
                found.images.size(), found.motion("auto").c_str(), 100 * focal, angle, corner);
    EXPECT_LE(focal, 1e-3);
    EXPECT_LE(angle, 0.01);
    EXPECT_LE(corner, most_corner);
  }

  std::shared_ptr<const ReferenceSet> set_;
};

TEST_P(ReferenceTest, ExhaustiveMatchingOnGpu) { expect_same_matches(1); }
TEST_P(ReferenceTest, ExhaustiveMatchingWithOpenCv) {
  if (set_->images.size() > 50) GTEST_SKIP() << "takes minutes on the CPU";
  expect_same_matches(0);
}

TEST_P(ReferenceTest, LinksInNineteenOfTwentyRuns) {
  // Pairs near the limit of the acceptance differ from run to run in the MATLAB version, too. Most
  // runs of 20 in which such a pair may differ from the saved data, from the share in MATLAB:
  // CMU0 10-34 10 of 40 and 22-34 4 of 40; ZirconCL 8-9 20 of 20 (the saved data hold an
  // exception) and 13-14 1 of 20; Faculty 57-58 54, 58-72 15, 23-24 4 and 70-75 1 of 100
  static const std::map<std::string, std::map<std::pair<int, int>, int>> borderline{
      {"CMU0", {{{9, 33}, 12}, {{21, 33}, 7}}},
      {"ZirconCL", {{{7, 8}, 20}, {{12, 13}, 5}}},
      {"Faculty of Engineering parking lot", {{{56, 57}, 18}, {{57, 71}, 9}, {{22, 23}, 4}, {{69, 74}, 4}}}};
  const auto entry = borderline.find(GetParam());
  const std::map<std::pair<int, int>, int> known =
      entry == borderline.end() ? std::map<std::pair<int, int>, int>{} : entry->second;
  const auto is_known = [&](const std::pair<int, int>& pair) { return known.contains(pair); };
  const LinkSet expected = names(set_->links);
  int same = 0;
  int same_groups = 0;
  std::map<std::pair<int, int>, int> wrong;
  for (int seed = 0; seed < 20; ++seed) {
    Settings settings;
    settings.verification.seed = seed;
    MessageLog log;
    const ImageMatcher::Result result = ImageMatcher{settings.verification}.match(set_->images, set_->pairs, log);
    const LinkSet found = names(result.links);
    std::vector<std::pair<int, int>> only;
    std::ranges::set_symmetric_difference(found, expected, std::back_inserter(only));
    for (const auto& pair : only) ++wrong[pair];
    // Without a borderline link a panorama can fall apart
    const bool has_borderline = std::ranges::any_of(only, is_known);
    same += std::ranges::all_of(only, is_known) ? 1 : 0;
    same_groups += has_borderline || result.components == set_->components ? 1 : 0;
  }
  std::printf("  %zu links: the same in %d of 20 runs, the same panoramas in %d\n", expected.size(), same, same_groups);
  for (const auto& [pair, count] : wrong) {
    std::printf("    %d-%d different in %d runs\n", pair.first + 1, pair.second + 1, count);
    if (is_known(pair)) EXPECT_LE(count, known.at(pair)) << pair.first + 1 << "-" << pair.second + 1;
  }
  EXPECT_GE(same, 19);
  EXPECT_GE(same_groups, 19);
}

TEST_P(ReferenceTest, BundleAdjustment) {
  MessageLog log;
  const std::vector<Panorama> found =
      BundleAdjuster::create(Settings{})->adjust_all(set_->images, set_->links, set_->components, log);
  ASSERT_EQ(found.size(), set_->adjusted.size());
  // Flat scenes use a random part of the matches if there are more than 500. In the MATLAB version
  // other parts of the same matches move the corners of this set by up to 13 pixels
  const bool is_random = std::string{GetParam()} == "Cracks - Set 1 thin";
  for (std::size_t p = 0; p < found.size(); ++p) expect_same_cameras(found[p], set_->adjusted[p], is_random ? 8 : 0.5);
  if (HasFailure()) std::puts(log.text().c_str());
}

TEST_P(ReferenceTest, Straightening) {
  MessageLog log;
  std::vector<Panorama> found = set_->adjusted;
  Straightener{StraighteningSettings{}}.straighten(found, log);
  for (std::size_t p = 0; p < found.size(); ++p) expect_same_cameras(found[p], set_->straight[p]);
}

TEST_P(ReferenceTest, Rendering) {
  const auto render = [&](std::size_t p, int gpus, int tile_size) {
    const Panorama& panorama = set_->straight[p];
    std::vector<const Raster*> images;
    for (const int image : panorama.images) images.push_back(&set_->images[static_cast<std::size_t>(image)].pixels);
    RenderOptions options{Settings{}, panorama.cameras[static_cast<std::size_t>(panorama.reference)].focal()};
    options.tile_size = tile_size;
    MessageLog log;
    return PanoramaRenderer{options, DevicePool{gpus}}.render(images, panorama.cameras, panorama.reference, "auto",
                                                              log);
  };
  // Mean and largest difference; `shift` moves the first picture [x y]
  const auto compare_shifted = [](const Raster& a, const Raster& b, int shift_x, int shift_y) {
    double sum = 0;
    double most = 0;
    const int height = std::min(a.height() - shift_y, b.height());
    const std::size_t stride = 3 * static_cast<std::size_t>(std::min(a.width() - shift_x, b.width()));
    for (int y = 0; y < height; ++y) {
      const std::uint8_t* p = a.row(y + shift_y) + 3 * static_cast<std::ptrdiff_t>(shift_x);
      for (std::size_t x = 0; x < stride; ++x) {
        const double difference = std::abs(static_cast<double>(p[x]) - b.row(y)[x]);
        sum += difference;
        most = std::max(most, difference);
      }
    }
    return std::pair{sum / (static_cast<double>(stride) * height), most};
  };
  const auto compare = [&](const Raster& a, const Raster& b) {
    auto best = compare_shifted(a, b, 0, 0);
    for (int y = 0; y <= std::max(0, a.height() - b.height()); ++y)
      for (int x = 0; x <= std::max(0, a.width() - b.width()); ++x) best = std::min(best, compare_shifted(a, b, x, y));
    return best;
  };
  const bool has_gpu = !DevicePool{1}.empty();
  for (std::size_t p = 0; p < set_->rendered.size(); ++p) {
    const ReferenceSet::Rendered& expected = set_->rendered[p];
    const RenderedPanorama found = render(p, 0, 0);
    std::printf("  panorama %zu, %s: canvas %d x %d (%d x %d), picture %d x %d (%d x %d)\n", p + 1,
                found.projection.c_str(), found.canvas.size.height, found.canvas.size.width, expected.height,
                expected.width, found.picture.height(), found.picture.width(), expected.panorama.height(),
                expected.panorama.width());
    EXPECT_EQ(found.projection, expected.projection);
    EXPECT_NEAR(found.canvas.size.height, expected.height, 1);
    EXPECT_NEAR(found.canvas.size.width, expected.width, 1);
    double gain = 0;
    const std::size_t count = found.gains.size();
    for (std::size_t i = 0; i < count; ++i)
      for (std::size_t c = 0; c < 3; ++c)
        gain = std::max(gain, std::abs(found.gains[i][c] - expected.gains[i + c * count]));
    EXPECT_LE(gain, 0.01);
    // The outermost image pixel can lie on either side of a pixel limit
    ASSERT_NEAR(found.picture.height(), expected.panorama.height(), 1);
    ASSERT_NEAR(found.picture.width(), expected.panorama.width(), 1);
    const auto [mean, most] = compare(found.picture, expected.panorama);
    std::printf("    gains %.5f, mean difference %.3f, largest %.0f gray levels\n", gain, mean, most);
    EXPECT_LT(mean, 1);
    const Raster tiled = render(p, 0, 512).picture;
    const auto [tile_mean, tile_most] = compare(found.picture, tiled);
    std::printf("    other tiles on the CPU: mean %.5f, largest %.0f\n", tile_mean, tile_most);
    EXPECT_LE(tile_most, 1);
    if (!has_gpu) continue;
    const Raster on_gpu = render(p, 1, 0).picture;
    const auto [gpu_mean, gpu_most] = compare(found.picture, on_gpu);
    const auto [gpu_tile_mean, gpu_tile_most] = compare(on_gpu, render(p, 4, 700).picture);
    std::printf("    GPU: mean %.5f, largest %.0f; its other tiles: mean %.5f, largest %.0f\n", gpu_mean, gpu_most,
                gpu_tile_mean, gpu_tile_most);
    EXPECT_LT(gpu_mean, 0.05);
    EXPECT_LE(gpu_tile_most, 1);
  }
}

INSTANTIATE_TEST_SUITE_P(Sets, ReferenceTest,
                         testing::Values("Church", "Castle building", "CMU0", "CMU1", "Grail", "Books", "Rainier",
                                         "ZirconCL", "Newspaper", "Cracks - Set 1 thin",
                                         "Faculty of Engineering parking lot"),
                         [](const auto& info) {
                           std::string name = info.param;
                           std::erase_if(name, [](char c) { return c == ' ' || c == '-'; });
                           return name;
                         });

}  // namespace
}  // namespace autopanostitch
