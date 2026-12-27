#pragma once

#include <span>
#include <vector>

#include "matching/neighbors.h"

namespace autopanostitch {

/// Tree that finds the two nearest rows quickly, but not always. As in Lowe, "Distinctive Image
/// Features from Scale-Invariant Keypoints" (IJCV 2004), it visits the most promising buckets first
/// and stops after 200 rows. An exact search has to visit nearly all rows of long descriptors.
class KdTree {
 public:
  /// `points` holds `length` numbers per row; the tree keeps a copy.
  KdTree(std::span<const float> points, int length);

  /// The two nearest rows found for each row of `queries`, squared distances.
  [[nodiscard]] ExactSearch::Pair two_nearest(std::span<const float> queries) const;

 private:
  struct Node {
    int first = 0;  // range of order_
    int count = 0;
    int dimension = -1;  // -1: bucket
    float split = 0;
    int left = -1;  // node, or number of the bucket
    int right = -1;
  };
  /// Side of a node that was not visited yet.
  struct Branch {
    float bound;  // estimated squared distance to the query
    int node;
  };
  struct Best {
    int partner;
    float nearest;
    float second;
  };

  int build(std::span<const float> points, int first, int last);
  [[nodiscard]] int widest_dimension(std::span<const float> points, int first, int last) const;
  [[nodiscard]] Best search(const float* query, std::vector<Branch>& open) const;
  void compare(const Node& bucket, const float* query, Best& best) const;

  static constexpr int bucket_size = 8;
  static constexpr int max_checks = 200;
  int length_;
  std::vector<int> order_;
  std::vector<Node> nodes_;
  std::vector<float> buckets_;  // bucket_size rows each, the numbers of one dimension together
};

}  // namespace autopanostitch
