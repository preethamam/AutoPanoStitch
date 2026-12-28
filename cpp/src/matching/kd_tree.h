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
  /// @param points Rows one after another.
  /// @param length Numbers per row.
  KdTree(std::span<const float> points, int length);

  /// The two nearest rows found for each row of `queries`, squared distances.
  /// @param queries Rows of the same length.
  /// @return Neighbors of each query.
  [[nodiscard]] ExactSearch::Pair two_nearest(std::span<const float> queries) const;

 private:
  /// A split of the rows by one number, or a bucket with the last few rows.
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
  /// The two nearest rows found so far; the distances are squared.
  struct Best {
    int partner;
    float nearest;
    float second;
  };

  /// Build the node for a range of rows and everything below it. Returns its number.
  /// @param points Rows one after another.
  /// @param first First place of the range in the order of the rows.
  /// @param last Place after the range.
  /// @return Number of the node.
  int build(std::span<const float> points, int first, int last);
  /// The number with the largest variance in a range of rows.
  /// @param points Rows one after another.
  /// @param first First place of the range in the order of the rows.
  /// @param last Place after the range.
  /// @return Position of the number in a row.
  [[nodiscard]] int widest_dimension(std::span<const float> points, int first, int last) const;
  /// Search the neighbors of one row. `open` is memory for the sides that are not visited yet.
  /// @param query The row whose neighbors are wanted.
  /// @param open Memory for the branches; changed.
  /// @return The neighbors.
  [[nodiscard]] Best search(const float* query, std::vector<Branch>& open) const;
  /// Compare a row with all rows of a bucket.
  /// @param bucket Node without a split.
  /// @param query The row whose neighbors are wanted.
  /// @param best The neighbors so far; changed.
  void compare(const Node& bucket, const float* query, Best& best) const;

  static constexpr int bucket_size = 8;
  static constexpr int max_checks = 200;
  int length_;
  std::vector<int> order_;
  std::vector<Node> nodes_;
  std::vector<float> buckets_;  // bucket_size rows each, the numbers of one dimension together
};

}  // namespace autopanostitch
