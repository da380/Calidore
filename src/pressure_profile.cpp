#include "Calidore/pressure_profile.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace Calidore {

using mfem::real_t;

real_t PressureProfile::BulkModulus(real_t c) const {
  const real_t rho = Density(c), d = DensityDerivative(c);
  return d < 0.0 ? -rho * rho / d : std::numeric_limits<real_t>::infinity();
}

real_t PressureProfile::Stratification(real_t c) const {
  const real_t rho = Density(c);
  return -(DensityDerivative(c) + rho * rho / BulkModulus(c));
}

real_t PressureProfile::BullenExcess(real_t c) const {
  const real_t rho = Density(c);
  return rho > 0.0 ? Stratification(c) * BulkModulus(c) / (rho * rho) : 0.0;
}

void TabulatedProfile::SetBullenExcess(real_t excess) {
  excess_.assign(c_.size(), excess);
}

void TabulatedProfile::SetBullenExcess(std::vector<real_t> excess) {
  MFEM_VERIFY(excess.size() == c_.size(),
              "TabulatedProfile::SetBullenExcess: one value for each level.");
  excess_ = std::move(excess);
}

real_t TabulatedProfile::BulkModulus(real_t c) const {
  const real_t neutral = PressureProfile::BulkModulus(c);
  if (excess_.empty()) {
    return neutral;
  }
  const int n = static_cast<int>(c_.size());
  real_t excess;
  if (c <= c_.front()) {
    excess = excess_.front();
  } else if (c >= c_.back()) {
    excess = excess_.back();
  } else {
    const int i = std::clamp(
        static_cast<int>(std::upper_bound(c_.begin(), c_.end(), c) -
                         c_.begin()) - 1,
        0, n - 2);
    const real_t t = (c - c_[i]) / (c_[i + 1] - c_[i]);
    excess = excess_[i] + t * (excess_[i + 1] - excess_[i]);
  }
  return (1.0 + excess) * neutral;
}

TabulatedProfile::TabulatedProfile(std::vector<real_t> levels,
                                   std::vector<real_t> density)
    : c_(std::move(levels)), rho_(std::move(density)) {
  const int n = static_cast<int>(c_.size());
  MFEM_VERIFY(n >= 3 && rho_.size() == c_.size(),
              "TabulatedProfile: at least three levels, and a density for "
              "each.");
  for (int i = 0; i + 1 < n; i++) {
    MFEM_VERIFY(c_[i + 1] > c_[i],
                "TabulatedProfile: the levels must increase strictly.");
  }
  d_.resize(n);
  for (int i = 1; i + 1 < n; i++) {
    const real_t h0 = c_[i] - c_[i - 1], h1 = c_[i + 1] - c_[i];
    d_[i] = -h1 / (h0 * (h0 + h1)) * rho_[i - 1] +
            (h1 - h0) / (h0 * h1) * rho_[i] +
            h0 / (h1 * (h0 + h1)) * rho_[i + 1];
  }
  d_[0] = EndDerivative(0, 1, 2);
  d_[n - 1] = EndDerivative(n - 1, n - 2, n - 3);
  Finish();
}

TabulatedProfile::TabulatedProfile(std::vector<real_t> levels,
                                   std::vector<real_t> density,
                                   std::vector<real_t> derivative)
    : c_(std::move(levels)), rho_(std::move(density)),
      d_(std::move(derivative)) {
  const int n = static_cast<int>(c_.size());
  MFEM_VERIFY(n >= 3 && rho_.size() == c_.size() && d_.size() == c_.size(),
              "TabulatedProfile: at least three levels, and a density and "
              "a derivative for each.");
  for (int i = 0; i + 1 < n; i++) {
    MFEM_VERIFY(c_[i + 1] > c_[i],
                "TabulatedProfile: the levels must increase strictly.");
  }
  Finish();
}

void TabulatedProfile::SetContinuation(real_t b_lower, real_t b_upper) {
  MFEM_VERIFY(b_lower > 1.0 && b_upper > 1.0,
              "TabulatedProfile: the continuation's parameter must exceed "
              "one.");
  b_[0] = b_lower;
  b_[1] = b_upper;
}

real_t TabulatedProfile::SurfaceLevel() const {
  const int e = static_cast<int>(c_.size()) - 1;
  if (!(d_[e] < 0.0)) {
    return std::numeric_limits<real_t>::infinity();
  }
  // y = 0, with kappa_e / rho_e = -rho_e / rho'_e.
  return c_[e] - rho_[e] / (d_[e] * (b_[1] - 1.0));
}

// The derivative at c_i of the parabola through three points.
real_t TabulatedProfile::EndDerivative(int i, int j, int k) const {
  const real_t a = c_[j] - c_[i], b = c_[k] - c_[i];
  return (-(a + b) / (a * b)) * rho_[i] + (b / (a * (b - a))) * rho_[j] -
         (a / (b * (b - a))) * rho_[k];
}

void TabulatedProfile::Finish() {
  const int n = static_cast<int>(c_.size());
  // The integral of the cubic over each interval, exactly.
  I_.assign(n, 0.0);
  for (int i = 0; i + 1 < n; i++) {
    const real_t h = c_[i + 1] - c_[i];
    I_[i + 1] = I_[i] + h * (rho_[i] + rho_[i + 1]) / 2 +
                h * h * (d_[i] - d_[i + 1]) / 12;
  }
  // The b that makes the continuation's second derivative that of the
  // table at the end: along the adiabat
  //   rho'' = (2 - b) rho^3 / kappa^2.
  const auto b_of = [&](int e, int inner) {
    if (!(d_[e] < 0.0)) {
      return real_t(4.0);
    }
    const real_t kappa = -rho_[e] * rho_[e] / d_[e];
    const real_t second = (d_[inner] - d_[e]) / (c_[inner] - c_[e]);
    const real_t b =
        2.0 - second * kappa * kappa / (rho_[e] * rho_[e] * rho_[e]);
    return std::clamp(b, real_t(1.01), real_t(10.0));
  };
  // Over a fiftieth of the table, not one interval: a second difference
  // of the table's own differences is noise otherwise.
  const int span = std::max(1, (n - 1) / 50);
  b_[0] = b_of(0, span);
  b_[1] = b_of(n - 1, n - 1 - span);
}

real_t TabulatedProfile::Eval(real_t c, int which) const {
  const int n = static_cast<int>(c_.size());
  if (c < c_[0]) {
    return Beyond(c, 0, 0, which);
  }
  if (c > c_[n - 1]) {
    return Beyond(c, n - 1, 1, which);
  }
  int i = static_cast<int>(std::upper_bound(c_.begin(), c_.end(), c) -
                           c_.begin()) - 1;
  i = std::clamp(i, 0, n - 2);
  const real_t h = c_[i + 1] - c_[i], t = (c - c_[i]) / h;
  const real_t t2 = t * t, t3 = t2 * t, t4 = t3 * t;
  const real_t r0 = rho_[i], r1 = rho_[i + 1], m0 = h * d_[i],
               m1 = h * d_[i + 1];
  switch (which) {
    case 0:
      return -(I_[i] + h * ((t - t3 + t4 / 2) * r0 +
                            (t2 / 2 - 2 * t3 / 3 + t4 / 4) * m0 +
                            (t3 - t4 / 2) * r1 + (-t3 / 3 + t4 / 4) * m1));
    case 1:
      return (2 * t3 - 3 * t2 + 1) * r0 + (t3 - 2 * t2 + t) * m0 +
             (-2 * t3 + 3 * t2) * r1 + (t3 - t2) * m1;
    default:
      return ((6 * t2 - 6 * t) * r0 + (3 * t2 - 4 * t + 1) * m0 +
              (-6 * t2 + 6 * t) * r1 + (3 * t2 - 2 * t) * m1) / h;
  }
}

real_t TabulatedProfile::Beyond(real_t c, int e, int end, int which) const {
  const real_t re = rho_[e], de = d_[e], pe = -I_[e], s = c - c_[e];
  if (!(de < 0.0)) {
    return which == 0 ? pe - re * s : (which == 1 ? re : 0.0);
  }
  const real_t kappa = -re * re / de, b = b_[end];
  const real_t y = 1.0 - (b - 1.0) * re * s / kappa;
  if (y <= 0.0) {
    return which == 0 ? pe - kappa / b : 0.0;
  }
  switch (which) {
    case 0:
      return pe + (kappa / b) * (std::pow(y, b / (b - 1.0)) - 1.0);
    case 1:
      return re * std::pow(y, 1.0 / (b - 1.0));
    default:
      return de * std::pow(y, (2.0 - b) / (b - 1.0));
  }
}

}  // namespace Calidore
