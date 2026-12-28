#include "autopanostitch/feature_matcher.h"

#include "matching/global_matcher.h"
#include "matching/opencv_matcher.h"
#include "matching/own_matcher.h"

namespace autopanostitch {

std::unique_ptr<FeatureMatcher> FeatureMatcher::create(const Settings& settings, const DevicePool& devices) {
  if (!settings.matching.pairwise) return std::make_unique<GlobalMatcher>(settings, devices);
  if (settings.matching.use_opencv)
    return std::make_unique<OpenCvMatcher>(settings.matching, settings.verification.seed, devices);
  return std::make_unique<OwnMatcher>(settings.matching, settings.verification.seed);
}

}  // namespace autopanostitch
