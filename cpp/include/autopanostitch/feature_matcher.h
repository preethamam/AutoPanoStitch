#pragma once

#include <memory>
#include <vector>

#include "autopanostitch/device_pool.h"
#include "autopanostitch/image.h"
#include "autopanostitch/image_pair.h"
#include "autopanostitch/settings.h"

namespace autopanostitch {

/// Finds features that look alike in two images. The matches still contain errors.
class FeatureMatcher {
 public:
  virtual ~FeatureMatcher() = default;
  FeatureMatcher(const FeatureMatcher&) = delete;
  FeatureMatcher(FeatureMatcher&&) = delete;
  FeatureMatcher& operator=(const FeatureMatcher&) = delete;
  FeatureMatcher& operator=(FeatureMatcher&&) = delete;

  /// Matches of all image pairs, in the order of ImagePair::all.
  /// @param images Images with their features.
  /// @return One entry per pair, also for pairs without matches. They have no homography yet.
  [[nodiscard]] virtual std::vector<ImagePair> match(const std::vector<Image>& images) const = 0;

  /// Matcher chosen by the settings group matching. The pool must outlive it.
  /// @param settings Settings of the user; the matcher keeps what it needs.
  /// @param devices GPUs for the comparison of the descriptors.
  /// @return A GlobalMatcher, an OpenCvMatcher or an OwnMatcher.
  [[nodiscard]] static std::unique_ptr<FeatureMatcher> create(const Settings& settings, const DevicePool& devices);

 protected:
  FeatureMatcher() = default;
};

}  // namespace autopanostitch
