#include "autopanostitch/bundle_adjuster.h"

#include <tbb/parallel_for.h>

#include <algorithm>
#include <map>

#include "adjustment/flat_adjuster.h"
#include "adjustment/rotating_adjuster.h"

namespace autopanostitch {

std::unique_ptr<BundleAdjuster> BundleAdjuster::create(const Settings& settings) {
  const std::string& motion = settings.panorama.camera_motion;
  if (motion == "auto" || motion == "rotating")
    return std::make_unique<RotatingAdjuster>(settings.adjustment, motion == "auto");
  return std::make_unique<FlatAdjuster>(settings.adjustment, motion);
}

std::vector<Panorama> BundleAdjuster::adjust_all(const std::vector<Image>& images, const std::vector<ImagePair>& links,
                                                 const std::vector<int>& components, MessageLog& log) const {
  if (links.empty()) log.warn("No images matched.");
  std::map<int, std::vector<int>> members;
  for (std::size_t image = 0; image < components.size(); ++image)
    members[components[image]].push_back(static_cast<int>(image));
  log.add("Found {} panorama images set(s).\n", members.size());
  std::vector<Panorama> panoramas;
  for (const auto& [number, list] : members) {
    if (list.size() > 1) {
      panoramas.push_back({.number = number, .images = list});
    } else {
      log.add("Skipping bundle adjustment of image {}, which has no links.\n", list.front() + 1);
    }
  }

  std::vector<MessageLog> logs(panoramas.size());
  tbb::parallel_for(std::size_t{0}, panoramas.size(), [&](std::size_t p) {
    Panorama& panorama = panoramas[p];
    std::map<int, int> position;  // of each image in the panorama
    std::vector<ImageSize> sizes;
    for (const int image : panorama.images) {
      position.emplace(image, static_cast<int>(sizes.size()));
      const Raster& pixels = images[static_cast<std::size_t>(image)].pixels;
      sizes.push_back({pixels.height(), pixels.width()});
    }
    std::vector<LinkedPoints> own;
    for (const ImagePair& link : links) {
      if (components[static_cast<std::size_t>(link.i)] != panorama.number) continue;
      const auto count = static_cast<Eigen::Index>(link.matches.size());
      LinkedPoints& points = own.emplace_back(LinkedPoints{position.at(link.i), position.at(link.j), link.homography,
                                                           Eigen::Matrix2Xd(2, count), Eigen::Matrix2Xd(2, count)});
      for (Eigen::Index k = 0; k < count; ++k) {
        const Match& match = link.matches[static_cast<std::size_t>(k)];
        const Keypoint& a = images[static_cast<std::size_t>(link.i)].features.keypoints[match.i];
        const Keypoint& b = images[static_cast<std::size_t>(link.j)].features.keypoints[match.j];
        points.points_i.col(k) << a.x, a.y;
        points.points_j.col(k) << b.x, b.y;
      }
    }
    Result result = adjust(own, sizes, logs[p]);
    panorama.cameras = std::move(result.cameras);
    panorama.reference = result.reference;
  });
  for (const MessageLog& part : logs) log.append(part);
  return panoramas;
}

Eigen::MatrixXi BundleAdjuster::match_counts(const std::vector<LinkedPoints>& links, int image_count) {
  Eigen::MatrixXi counts = Eigen::MatrixXi::Zero(image_count, image_count);
  for (const LinkedPoints& link : links) {
    counts(link.i, link.j) += link.count();
    counts(link.j, link.i) += link.count();
  }
  return counts;
}

int BundleAdjuster::best_connected(const Eigen::MatrixXi& counts) {
  Eigen::Index best = 0;
  counts.colwise().sum().maxCoeff(&best);
  return static_cast<int>(best);
}

}  // namespace autopanostitch
