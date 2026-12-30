#pragma once

#include <Eigen/Core>
#include <array>
#include <vector>

namespace autopanostitch {

/// Symmetric matrix of which only the blocks of linked images are stored, and its Cholesky
/// decomposition.
///
/// The images are eliminated in an order that keeps the number of blocks small. The number of an
/// image in this order is its rank. The matrix and its factor have the same blocks, those of the
/// lower triangle. The blocks of one image form a panel, a matrix with one column per parameter of
/// the image, stored row by row; the block on the diagonal comes first.
class BlockCholesky {
 public:
  /// Parameters of one image.
  struct Range {
    int first = -1;  // -1: the image has none
    int width = 0;
  };

  /// Finds the blocks of the linked images and those that the decomposition adds.
  /// @param images Parameters of each image.
  /// @param links The two images of each link.
  BlockCholesky(const std::vector<Range>& images, const std::vector<std::array<int, 2>>& links);

  /// Sets all entries to zero.
  void set_zero();
  /// Adds a block; one above the diagonal is ignored, because the matrix is symmetric.
  /// @param a Image of the rows.
  /// @param b Image of the columns.
  /// @param block One row and column per parameter of the images.
  void add(int a, int b, const Eigen::Ref<const Eigen::MatrixXd>& block);
  /// Solves the system with a larger diagonal; the matrix stays.
  /// @param damping Values that are added to the diagonal.
  /// @param right Right side; the solution replaces it.
  /// @return False if the matrix is not positive definite.
  [[nodiscard]] bool solve(const Eigen::VectorXd& damping, Eigen::VectorXd& right);
  /// @return Number of stored entries.
  [[nodiscard]] std::size_t size() const noexcept { return values_.size(); }

 private:
  /// Block of a panel.
  struct Block {
    std::size_t rank = 0;    // of the image of the rows
    std::size_t row_at = 0;  // first row within the panel
  };
  /// Blocks of one image, ascending by rank.
  struct Panel {
    std::size_t first = 0;  // parameter
    std::size_t width = 0;
    std::size_t height = 0;
    std::size_t start = 0;  // entry
    std::vector<Block> blocks;
  };

  /// Chooses the order: next is always the image with the fewest neighbors, the first one of several.
  /// @param linked Neighbors of each image, in any order; each link is listed for both images.
  /// @return For each step, the image and its neighbors at that time.
  [[nodiscard]] static std::vector<std::vector<std::size_t>> eliminate(std::vector<std::vector<std::size_t>> linked);
  /// Decomposes one panel.
  /// @param panel The panel.
  /// @return False if the matrix is not positive definite.
  [[nodiscard]] bool factor(const Panel& panel);
  /// Subtracts the products of the blocks of one panel from the panels of its neighbors.
  /// @param panel The decomposed panel.
  void update(const Panel& panel);
  /// Solves the two triangular systems of the factor.
  /// @param right Right side; the solution replaces it.
  void substitute(Eigen::VectorXd& right) const;

  static constexpr std::size_t none = static_cast<std::size_t>(-1);

  std::vector<std::size_t> rank_;  // of each image; none: without parameters
  std::vector<Panel> panels_;      // by rank
  std::vector<double> values_;
  std::vector<double> factor_;
  std::vector<double> turned_;  // transposed panel
};

}  // namespace autopanostitch
