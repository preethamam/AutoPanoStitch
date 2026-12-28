#include "matching/global_matcher.h"

#include <algorithm>
#include <limits>
#include <optional>

#include "matching/flann_search.h"

#ifdef AUTOPANOSTITCH_HAS_CUDA
#include "cuda/cuda_neighbors.h"
#endif

namespace autopanostitch {

GlobalMatcher::GlobalMatcher(const Settings& settings, const DevicePool& devices)
    : k_{settings.matching.k},
      max_ratio_{settings.matching.max_ratio},
      compare_all_{settings.matching.brute_force},
      use_gpu_{settings.matching.use_gpu},
      seed_{settings.verification.seed},
      devices_{devices} {}

std::vector<ImagePair> GlobalMatcher::match(const std::vector<Image>& images) const {
  const DescriptorPool pool{images};
  if (images.size() < 2 || pool.count() == 0) return ImagePair::all(static_cast<int>(images.size()));
  return filter(search(pool), pool, max_ratio_);
}

Neighbors GlobalMatcher::search(const DescriptorPool& pool) const {
  if (!compare_all_) return FlannSearch::search(pool, k_, seed_);
#ifdef AUTOPANOSTITCH_HAS_CUDA
  if (use_gpu_ && !devices_.empty())
    if (std::optional<Neighbors> found = CudaNeighbors::search(pool, k_, devices_)) return *std::move(found);
#endif
  return pool.is_binary() ? ExactSearch::hamming(pool, k_) : ExactSearch::euclidean(pool, k_);
}

std::vector<ImagePair> GlobalMatcher::filter(const Neighbors& neighbors, const DescriptorPool& pool, double max_ratio) {
  const int images = pool.images();
  std::vector<ImagePair> pairs = ImagePair::all(images);
  std::vector<int> image_of;
  image_of.reserve(static_cast<std::size_t>(pool.count()));
  for (int i = 0; i < images; ++i) image_of.insert(image_of.end(), static_cast<std::size_t>(pool.count(i)), i);

  std::vector<int> last_query(static_cast<std::size_t>(images), -1);  // that matched each image
  for (int query = 0; query < pool.count(); ++query) {
    const int own = image_of[static_cast<std::size_t>(query)];
    const std::size_t first = static_cast<std::size_t>(query) * static_cast<std::size_t>(neighbors.k);
    int previous = -1;
    float previous_distance = 0;
    for (std::size_t n = first; n < first + static_cast<std::size_t>(neighbors.k); ++n) {
      const int found = neighbors.index[n];
      if (found < 0 || image_of[static_cast<std::size_t>(found)] == own) continue;
      const float distance = neighbors.distance[n];
      if (previous >= 0 && previous_distance / std::max(distance, std::numeric_limits<float>::epsilon()) <= max_ratio) {
        const int other = image_of[static_cast<std::size_t>(previous)];
        if (last_query[static_cast<std::size_t>(other)] != query) {
          last_query[static_cast<std::size_t>(other)] = query;
          const auto here = static_cast<std::uint32_t>(query - pool.first(own));
          const auto there = static_cast<std::uint32_t>(previous - pool.first(other));
          if (own < other) {
            pairs[ImagePair::number(own, other)].matches.push_back({here, there});
          } else {
            pairs[ImagePair::number(other, own)].matches.push_back({there, here});
          }
        }
      }
      previous = found;
      previous_distance = distance;
    }
  }
  return pairs;
}

}  // namespace autopanostitch
