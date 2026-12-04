/**
 * @file anderson.hpp
 * @brief Anderson's mixing for a fixed-point iteration @f$x = G(x)@f$
 * that converges linearly and slowly by itself.
 */

#pragma once

#include <functional>
#include <vector>

#include "mfem.hpp"

namespace Calidore::detail {

/**
 * @brief The next iterate of @f$x = G(x)@f$ from the last few.
 *
 * With @f$f_k = G(x_k) - x_k@f$ and the differences of the last
 * @p depth pairs, the next iterate is
 * @f$x_{k+1} = G(x_k) - \Delta G\,\gamma@f$ with @f$\gamma@f$ the least
 * squares solution of @f$\Delta F\,\gamma = f_k@f$ (by its normal
 * equations, which are small). With no history it is the plain
 * iteration.
 */
class AndersonMixer {
 public:
  using DotProduct =
      std::function<mfem::real_t(const mfem::Vector&, const mfem::Vector&)>;

  /** @param dot The inner product of two iterates (over the ranks, for
   * vectors of true dofs); the Euclidean one when null. */
  explicit AndersonMixer(int depth, DotProduct dot = nullptr)
      : depth_(depth < 1 ? 1 : depth), dot_(std::move(dot)) {}

  /** @brief Given @f$x_k@f$ and @f$G(x_k)@f$, writes @f$x_{k+1}@f$ over
   * @p x. */
  void Next(mfem::Vector& x, const mfem::Vector& g) {
    mfem::Vector f(g);
    f -= x;
    if (have_last_) {
      dF_.emplace_back(f);
      dF_.back() -= f_last_;
      dG_.emplace_back(g);
      dG_.back() -= g_last_;
      if (static_cast<int>(dF_.size()) > depth_) {
        dF_.erase(dF_.begin());
        dG_.erase(dG_.begin());
      }
    }
    f_last_ = f;
    g_last_ = g;
    have_last_ = true;
    x = g;
    const int m = static_cast<int>(dF_.size());
    if (m == 0) {
      return;
    }
    mfem::DenseMatrix A(m);
    mfem::Vector rhs(m), gamma(m);
    for (int i = 0; i < m; i++) {
      rhs(i) = Dot(dF_[i], f);
      for (int j = 0; j <= i; j++) {
        A(i, j) = A(j, i) = Dot(dF_[i], dF_[j]);
      }
    }
    // A little of the diagonal against a nearly dependent history.
    for (int i = 0; i < m; i++) {
      A(i, i) *= 1.0 + 1e-12;
    }
    mfem::DenseMatrixInverse inverse(A);
    inverse.Mult(rhs, gamma);
    for (int i = 0; i < m; i++) {
      x.Add(-gamma(i), dG_[i]);
    }
  }

 private:
  mfem::real_t Dot(const mfem::Vector& a, const mfem::Vector& b) const {
    return dot_ ? dot_(a, b) : a * b;
  }

  int depth_;
  DotProduct dot_;
  bool have_last_ = false;
  std::vector<mfem::Vector> dF_, dG_;
  mfem::Vector f_last_, g_last_;
};

}  // namespace Calidore::detail
