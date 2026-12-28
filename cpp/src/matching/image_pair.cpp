#include "autopanostitch/image_pair.h"

namespace autopanostitch {

std::vector<ImagePair> ImagePair::all(int count) {
  std::vector<ImagePair> pairs;
  for (int j = 1; j < count; ++j)
    for (int i = 0; i < j; ++i) pairs.push_back({.i = i, .j = j});
  return pairs;
}

}  // namespace autopanostitch
