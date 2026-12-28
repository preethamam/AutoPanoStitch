#include <gtest/gtest.h>
#include <tbb/global_control.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <set>
#include <span>
#include <vector>

#include "autopanostitch/device_pool.h"
#include "autopanostitch/feature_matcher.h"
#include "autopanostitch/settings.h"
#include "matching/kd_tree.h"
#include "matching/neighbors.h"
#include "utils/random_stream.h"

namespace autopanostitch {
namespace {

/// Two images whose features k < 200 belong together, in reversed order; the others are random.
class MatchingTest : public ::testing::TestWithParam<bool> {
 public:
  static constexpr std::uint32_t pairs = 200;
  static constexpr std::uint32_t count = 300;

  /// Two images with random descriptors, of which 200 belong together.
  /// @param is_binary Kind of the descriptors.
  /// @return The images; they have no pixels.
  static std::vector<Image> make_images(bool is_binary) {
    RandomStream random{1};
    std::vector<Image> images(2);
    const int length = is_binary ? 32 : 128;
    for (Image& image : images) {
      image.features.keypoints.resize(count);
      image.features.descriptors.length = length;
      image.features.descriptors.is_binary = is_binary;
    }
    auto& a = images[0].features.descriptors;
    auto& b = images[1].features.descriptors;
    const auto size = static_cast<std::size_t>(length) * count;
    if (is_binary) {
      for (std::size_t k = 0; k < size; ++k) a.bits.push_back(static_cast<std::uint8_t>(random.below(256)));
      for (std::size_t k = 0; k < size; ++k) b.bits.push_back(static_cast<std::uint8_t>(random.below(256)));
    } else {
      for (std::size_t k = 0; k < size; ++k) a.numbers.push_back(static_cast<float>(random.uniform()));
      for (std::size_t k = 0; k < size; ++k) b.numbers.push_back(static_cast<float>(random.uniform()));
    }
    for (std::size_t k = 0; k < pairs; ++k)
      for (std::size_t n = 0; n < static_cast<std::size_t>(length); ++n) {
        const std::size_t from = k * static_cast<std::size_t>(length) + n;
        const std::size_t to = (count - 1 - k) * static_cast<std::size_t>(length) + n;
        if (is_binary)
          b.bits[to] = n == 0 ? static_cast<std::uint8_t>(a.bits[from] ^ 1U) : a.bits[from];
        else
          b.numbers[to] = a.numbers[from] + 0.02F * static_cast<float>(random.uniform());
      }
    return images;
  }

  /// Match two images.
  /// @param settings Settings of the matcher.
  /// @param images The two images.
  /// @param gpus Largest number of GPUs.
  /// @return The matches without duplicates.
  static std::set<Match> match(const Settings& settings, const std::vector<Image>& images, int gpus) {
    const DevicePool devices{gpus};
    const auto result = FeatureMatcher::create(settings, devices)->match(images);
    EXPECT_EQ(result.size(), ImagePair::all(static_cast<int>(images.size())).size());
    return {result.front().matches.begin(), result.front().matches.end()};
  }

  /// @return The true matches.
  static std::set<Match> truth() {
    std::set<Match> result;
    for (std::uint32_t k = 0; k < pairs; ++k) result.insert({k, count - 1 - k});
    return result;
  }

  /// Settings for all ways to match.
  /// @param is_binary Kind of the descriptors.
  /// @return One entry per way.
  static std::vector<Settings> variants(bool is_binary) {
    std::vector<Settings> result(1);
    result[0].matching.threshold = is_binary ? 10 : 1.5;
    result[0].matching.brute_force = is_binary;
    if (!is_binary) {
      result.push_back(result[0]);
      result.back().matching.brute_force = true;
    }
    for (const char* search : {"pca2nn", "subsetpdist2", "kdtree"}) {
      Settings settings = result[0];
      settings.matching.pairwise = true;
      settings.matching.use_opencv = false;
      settings.matching.nearest_neighbor = search;
      result.push_back(settings);
    }
    result.push_back(result.back());
    result.back().matching.method = "Exhaustive";
    for (const char* method : {"Approximate", "Exhaustive"}) {
      Settings settings = result[0];
      settings.matching.pairwise = true;
      settings.matching.method = method;
      result.push_back(settings);
    }
    return result;
  }
};

TEST_P(MatchingTest, FindsTheTruePairs) {
  const auto images = make_images(GetParam());
  for (const Settings& settings : variants(GetParam()))
    for (const int gpus : {0, 1, 8}) {
      const std::set<Match> found = match(settings, images, gpus);
      std::vector<Match> wrong;
      std::ranges::set_difference(found, truth(), std::back_inserter(wrong));
      EXPECT_LE(wrong.size(), 2U);
      EXPECT_GE(found.size(), 190U) << settings.matching.pairwise.value() << settings.matching.nearest_neighbor.value()
                                    << settings.matching.use_opencv.value() << gpus;
    }
}

TEST(HashingTest, FindsNoWrongPairs) {
  // Hashing rarely finds a second neighbor among random bits, so that the ratio test has nothing
  // to compare with and drops the match
  const std::set<Match> found = MatchingTest::match(Settings{}, MatchingTest::make_images(true), 0);
  EXPECT_GE(found.size(), 80U);
  EXPECT_TRUE(std::ranges::includes(MatchingTest::truth(), found));
}

TEST(HashingTest, SkipsMissingNeighbors) {
  // Random bits have hardly any neighbors in the hash tables; the missing ones must not count
  Settings settings;
  settings.matching.k = 10;
  auto images = MatchingTest::make_images(true);
  for (Image& image : images) {
    image.features.keypoints.resize(20);
    image.features.descriptors.bits.resize(20 * static_cast<std::size_t>(image.features.descriptors.length));
  }
  for (const Match& found : MatchingTest::match(settings, images, 0)) {
    EXPECT_LT(found.i, 20U);
    EXPECT_LT(found.j, 20U);
  }
}

TEST_P(MatchingTest, ExactSearchIsTheSameOnTheGpu) {
  if (DevicePool{8}.empty()) GTEST_SKIP() << "no GPU";
  const auto images = make_images(GetParam());
  Settings settings = variants(GetParam()).back();
  EXPECT_EQ(match(settings, images, 0), match(settings, images, 8));
  settings.matching.pairwise = false;
  settings.matching.brute_force = true;
  const std::set<Match> found = match(settings, images, 0);
  EXPECT_FALSE(found.empty());
  EXPECT_EQ(found, match(settings, images, 8));
  settings.matching.use_gpu = false;
  EXPECT_EQ(found, match(settings, images, 8));
}

TEST_P(MatchingTest, ThreadsDoNotChangeTheMatches) {
  const auto images = make_images(GetParam());
  for (const Settings& settings : variants(GetParam())) {
    if (settings.matching.pairwise || GetParam()) {
      const std::set<Match> all = match(settings, images, 0);
      const tbb::global_control one{tbb::global_control::max_allowed_parallelism, 1};
      EXPECT_EQ(match(settings, images, 0), all) << settings.matching.nearest_neighbor.value();
    }
  }
}

TEST_P(MatchingTest, FewFeatures) {
  for (const std::size_t left : {0U, 1U, 2U, 5U})
    for (const Settings& settings : variants(GetParam()))
      for (const int gpus : {0, 1}) {
        auto images = make_images(GetParam());
        for (Image& image : images) {
          image.features.keypoints.resize(left);
          const std::size_t size = left * static_cast<std::size_t>(image.features.descriptors.length);
          if (GetParam())
            image.features.descriptors.bits.resize(size);
          else
            image.features.descriptors.numbers.resize(size);
        }
        for (const Match& found : match(settings, images, gpus)) {
          EXPECT_LT(found.i, left);
          EXPECT_LT(found.j, left);
        }
      }
}

TEST_P(MatchingTest, FlannIsRepeatableAndTheDefault) {
  const auto images = make_images(GetParam());
  EXPECT_FALSE(Settings{}.matching.brute_force.value());
  EXPECT_EQ(match(Settings{}, images, 0), match(Settings{}, images, 8));  // never on the GPU
}

INSTANTIATE_TEST_SUITE_P(Descriptors, MatchingTest, ::testing::Bool(),
                         [](const auto& info) { return info.param ? "Bits" : "Numbers"; });

TEST(KdTreeTest, FindsNearlyAllNeighbors) {
  // Many more rows than the search looks at
  constexpr int length = 128;
  constexpr std::size_t rows = 4000;
  std::mt19937 random{1};
  std::normal_distribution<float> normal;
  std::vector<float> points(rows * length);
  for (float& value : points) value = normal(random);
  std::vector<float> queries = points;
  for (float& value : queries) value += 0.2F * normal(random);
  const ExactSearch::Pair found = KdTree{points, length}.two_nearest(queries);
  const ExactSearch::Pair exact = ExactSearch::two_nearest(queries, points, length);
  std::size_t same = 0;
  for (std::size_t k = 0; k < rows; ++k) {
    EXPECT_GE(found.nearest[k], exact.nearest[k] - 0.01F);
    EXPECT_LE(found.nearest[k], found.second[k]);
    same += found.partner[k] == exact.partner[k] ? 1 : 0;
  }
  EXPECT_GE(same, rows * 9 / 10);
}

TEST(KdTreeTest, HandlesFewRows) {
  const std::vector<float> points{0, 0, 3, 4};
  const ExactSearch::Pair two = KdTree{points, 2}.two_nearest(points);
  EXPECT_EQ(two.partner, (std::vector<int>{0, 1}));
  EXPECT_EQ(two.second, (std::vector<float>{25, 25}));
  const ExactSearch::Pair one = KdTree{std::span{points}.first(2), 2}.two_nearest(points);
  EXPECT_TRUE(std::isinf(one.second[0]));
  EXPECT_TRUE(std::isinf((KdTree{{}, 2}.two_nearest(points).nearest[0])));
}

}  // namespace
}  // namespace autopanostitch
