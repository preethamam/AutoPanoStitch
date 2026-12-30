#include "adjustment/normal_equations.h"

#include <utility>

namespace autopanostitch {

NormalEquations::NormalEquations(std::vector<BlockCholesky::Range> images, const std::vector<std::array<int, 2>>& links,
                                 bool is_sparse)
    : images_{std::move(images)} {
  if (is_sparse) {
    sparse_.emplace(images_, links);
    return;
  }
  int parameters = 0;
  for (const BlockCholesky::Range& range : images_)
    if (range.first >= 0) parameters += range.width;
  normal_.resize(parameters, parameters);
  system_.resize(parameters, parameters);
}

void NormalEquations::set_zero() {
  if (sparse_)
    sparse_->set_zero();
  else
    normal_.setZero();
}

void NormalEquations::add(int a, int b, const Eigen::Ref<const Eigen::MatrixXd>& block) {
  if (sparse_) {
    sparse_->add(a, b, block);
    return;
  }
  normal_.block(images_[static_cast<std::size_t>(a)].first, images_[static_cast<std::size_t>(b)].first, block.rows(),
                block.cols()) += block;
}

bool NormalEquations::solve(const Eigen::VectorXd& damping, const Eigen::VectorXd& gradient, Eigen::VectorXd& step) {
  if (sparse_) {
    step = -gradient;
    return sparse_->solve(damping, step);
  }
  system_ = normal_;
  system_.diagonal() += damping;
  solver_.compute(system_);
  if (solver_.info() != Eigen::Success) return false;
  step = -solver_.solve(gradient);
  return true;
}

}  // namespace autopanostitch
