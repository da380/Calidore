#include "Calidore/fluid_equation_of_state.hpp"

#include <algorithm>
#include <cmath>

namespace Calidore {

using namespace mfem;

// ---------------------------------------------------------------------------
// HomotheticEquationOfState

HomotheticEquationOfState::HomotheticEquationOfState(
    const PressureProfile& profile, real_t lowest_level, real_t highest_level,
    int intervals, real_t b_high_pressure, real_t b_low_pressure)
    : profile_(&profile),
      c0_(lowest_level),
      h_((highest_level - lowest_level) / intervals),
      n_(intervals),
      b_{b_high_pressure, b_low_pressure} {
  MFEM_VERIFY(highest_level > lowest_level && intervals >= 2,
              "HomotheticEquationOfState: an interval of levels, lowest "
              "first, on a grid of two intervals or more.");
  // sigma' = beta / rho_0 at the nodes and its slopes by differences:
  // the cubic Hermite interpolant between, with sigma its exact integral.
  ds_.resize(n_ + 1);
  for (int i = 0; i <= n_; i++) {
    const real_t c = c0_ + i * h_;
    const real_t rho = profile.Density(c);
    MFEM_VERIFY(rho > 0.0, "HomotheticEquationOfState: the profile's "
                           "density vanishes on the interval.");
    ds_[i] = profile.Stratification(c) / rho;
  }
  dds_.resize(n_ + 1);
  for (int i = 0; i <= n_; i++) {
    const int a = std::max(0, i - 1), b = std::min(n_, i + 1);
    dds_[i] = (ds_[b] - ds_[a]) / ((b - a) * h_);
  }
  sigma_.assign(n_ + 1, 0.0);
  omega_.assign(n_ + 1, 0.0);
  for (int i = 0; i < n_; i++) {
    sigma_[i + 1] = sigma_[i] + SigmaIncrement(i, 1.0);
    omega_[i + 1] = omega_[i] + OmegaIncrement(i, 1.0);
  }
  // The ends of the base adiabat, for its continuation.
  for (int e = 0; e < 2; e++) {
    const real_t c = e == 0 ? c0_ : c0_ + n_ * h_;
    if (!(b_[e] > 1.0)) {
      // d kappa / d p along the profile, one-sided within the interval.
      const real_t inward = e == 0 ? h_ : -h_;
      const real_t dk = (-3.0 * profile.BulkModulus(c) +
                         4.0 * profile.BulkModulus(c + inward) -
                         profile.BulkModulus(c + 2.0 * inward)) /
                        (2.0 * inward);
      b_[e] = std::min(real_t{10},
                       std::max(real_t{1.01}, -dk / profile.Density(c)));
    }
    end_level_[e] = c;
    end_y_[e] = e == 0 ? 0.0 : omega_[n_];
    end_dp_[e] = profile.Density(c) * std::exp(e == 0 ? 0.0 : sigma_[n_]);
    end_kappa_[e] = profile.BulkModulus(c);
  }
}

void HomotheticEquationOfState::Locate(real_t s, int& i, real_t& t) const {
  const real_t x = (s - c0_) / h_;
  i = std::min(n_ - 1, std::max(0, static_cast<int>(std::floor(x))));
  t = std::min(real_t{1}, std::max(real_t{0}, x - i));
}

// The cubic Hermite sigma' on the interval i at t in [0, 1], and its
// derivative in the level.
void HomotheticEquationOfState::SigmaSlope(int i, real_t t, real_t& d,
                                           real_t& dd) const {
  const real_t t2 = t * t, t3 = t2 * t;
  d = (2 * t3 - 3 * t2 + 1) * ds_[i] + (t3 - 2 * t2 + t) * h_ * dds_[i] +
      (-2 * t3 + 3 * t2) * ds_[i + 1] + (t3 - t2) * h_ * dds_[i + 1];
  dd = ((6 * t2 - 6 * t) * ds_[i] + (3 * t2 - 4 * t + 1) * h_ * dds_[i] +
        (-6 * t2 + 6 * t) * ds_[i + 1] + (3 * t2 - 2 * t) * h_ * dds_[i + 1]) /
       h_;
}

// The integral of sigma' from the node i to i + t: exact.
real_t HomotheticEquationOfState::SigmaIncrement(int i, real_t t) const {
  const real_t t2 = t * t, t3 = t2 * t, t4 = t3 * t;
  return h_ * ((t4 / 2 - t3 + t) * ds_[i] +
               (t4 / 4 - 2 * t3 / 3 + t2 / 2) * h_ * dds_[i] +
               (-t4 / 2 + t3) * ds_[i + 1] +
               (t4 / 4 - t3 / 3) * h_ * dds_[i + 1]);
}

// The integral of -exp(-sigma) from the node i to i + t, by Gauss's rule
// of four points (the integrand is smooth on the interval).
real_t HomotheticEquationOfState::OmegaIncrement(int i, real_t t) const {
  static const real_t x[4] = {0.0694318442029737, 0.3300094782075719,
                              0.6699905217924281, 0.9305681557970263};
  static const real_t w[4] = {0.1739274225687269, 0.3260725774312731,
                              0.3260725774312731, 0.1739274225687269};
  real_t sum = 0.0;
  for (int q = 0; q < 4; q++) {
    sum += w[q] * std::exp(-(sigma_[i] + SigmaIncrement(i, t * x[q])));
  }
  return -h_ * t * sum;
}

void HomotheticEquationOfState::Sigma(real_t s, real_t& sigma, real_t& d,
                                      real_t& dd) const {
  int i;
  real_t t;
  Locate(s, i, t);
  sigma = sigma_[i] + SigmaIncrement(i, t);
  SigmaSlope(i, t, d, dd);
}

real_t HomotheticEquationOfState::Omega(real_t s) const {
  int i;
  real_t t;
  Locate(s, i, t);
  return omega_[i] + OmegaIncrement(i, t);
}

void HomotheticEquationOfState::Base(real_t y, real_t& p, real_t& dp,
                                     real_t& ddp) const {
  if (y > end_y_[0] || y < end_y_[1]) {
    // Beyond the reference's pressures: kappa = kappa_e + b (p - p_e).
    const int e = y > end_y_[0] ? 0 : 1;
    const real_t b = b_[e], p_e = profile_->Pressure(end_level_[e]);
    const real_t z =
        1.0 + (b - 1.0) * end_dp_[e] * (y - end_y_[e]) / end_kappa_[e];
    if (z <= 0.0) {  // the free surface of the continuation
      p = p_e - end_kappa_[e] / b;
      dp = 0.0;
      ddp = 0.0;
      return;
    }
    p = p_e + (end_kappa_[e] / b) * (std::pow(z, b / (b - 1.0)) - 1.0);
    dp = end_dp_[e] * std::pow(z, 1.0 / (b - 1.0));
    ddp = end_dp_[e] * end_dp_[e] / end_kappa_[e] *
          std::pow(z, (2.0 - b) / (b - 1.0));
    return;
  }
  // The level c with omega(c) = y: omega falls with c.
  int lo = 0, hi = n_;
  while (hi - lo > 1) {
    const int mid = (lo + hi) / 2;
    (omega_[mid] >= y ? lo : hi) = mid;
  }
  real_t t = (omega_[lo] - y) / (omega_[lo] - omega_[lo + 1]);
  for (int it = 0; it < 30; it++) {
    const real_t sigma = sigma_[lo] + SigmaIncrement(lo, t);
    const real_t f = omega_[lo] + OmegaIncrement(lo, t) - y;
    const real_t step = f / (-std::exp(-sigma) * h_);
    t = std::min(real_t{1}, std::max(real_t{0}, t - step));
    if (std::abs(step) < 1e-15) {
      break;
    }
  }
  const real_t c = c0_ + (lo + t) * h_;
  real_t d, dd;
  SigmaSlope(lo, t, d, dd);
  const real_t e = std::exp(sigma_[lo] + SigmaIncrement(lo, t));
  p = profile_->Pressure(c);
  dp = profile_->Density(c) * e;
  // The exact derivative of dp with the interpolated sigma'; at the
  // grid's nodes it is dp^2 / kappa_0.
  ddp = -(profile_->DensityDerivative(c) + profile_->Density(c) * d) * e * e;
}

FluidEquationOfState::Value HomotheticEquationOfState::Evaluate(
    real_t b, real_t s) const {
  real_t sigma, d, dd;
  Sigma(s, sigma, d, dd);
  const real_t e = std::exp(-sigma), a = b + s;
  const real_t y = a * e + Omega(s);
  // omega' = -exp(-sigma) cancels the derivative of the label itself.
  const real_t y_b = e, y_s = -d * a * e;
  const real_t y_bs = -d * e, y_ss = (-dd * a - d + d * d * a) * e;
  real_t p, dp, ddp;
  Base(y, p, dp, ddp);
  Value v;
  v.p = p;
  v.p_b = dp * y_b;
  v.p_s = dp * y_s;
  v.p_bb = ddp * y_b * y_b;
  v.p_bs = ddp * y_b * y_s + dp * y_bs;
  v.p_ss = ddp * y_s * y_s + dp * y_ss;
  return v;
}

// ---------------------------------------------------------------------------
// PolynomialBernoulliBasis

void PolynomialBernoulliBasis::Eval(real_t s, Vector& b, Vector& db,
                                    Vector& ddb) const {
  const int n = Size();
  b.SetSize(n);
  db.SetSize(n);
  ddb.SetSize(n);
  b = 0.0;
  db = 0.0;
  ddb = 0.0;
  if (degree_ == 0) {
    b[0] = 1.0;
    return;
  }
  const real_t h = hi_ - lo_, dxi = 2.0 / h;
  const real_t xi = 2.0 * (s - lo_) / h - 1.0;
  b[0] = 0.5 * (1.0 - xi);
  db[0] = -0.5 * dxi;
  b[1] = 0.5 * (1.0 + xi);
  db[1] = 0.5 * dxi;
  // P_k and P_k' by their recurrences; (P_k - P_{k-2})' = (2k-1) P_{k-1}.
  real_t Pkm2 = 1.0, Pkm1 = xi, dPkm2 = 0.0, dPkm1 = 1.0;
  for (int k = 2; k <= degree_; k++) {
    const real_t Pk = ((2 * k - 1) * xi * Pkm1 - (k - 1) * Pkm2) / k;
    const real_t dPk = dPkm2 + (2 * k - 1) * Pkm1;
    b[k] = Pk - Pkm2;
    db[k] = (2 * k - 1) * Pkm1 * dxi;
    ddb[k] = (2 * k - 1) * dPkm1 * dxi * dxi;
    Pkm2 = Pkm1;
    Pkm1 = Pk;
    dPkm2 = dPkm1;
    dPkm1 = dPk;
  }
}

void PolynomialBernoulliBasis::Constant(Vector& coefficients) const {
  coefficients.SetSize(Size());
  coefficients = 0.0;
  coefficients[0] = 1.0;
  if (degree_ > 0) {
    coefficients[1] = 1.0;  // the two end functions sum to one
  }
}

// ---------------------------------------------------------------------------
// StratifiedPressure

StratifiedPressureValue StratifiedPressure(const FluidEquationOfState& eos,
                                           const BernoulliBasis& basis,
                                           const Vector& gamma, real_t c) {
  const int n = basis.Size();
  MFEM_VERIFY(gamma.Size() == n,
              "StratifiedPressure: one coefficient for each function of "
              "the basis.");
  const real_t lo = eos.LowestLabel(), hi = eos.HighestLabel();
  const real_t tol = 1e-14 * (hi - lo);
  Vector b, db, ddb;
  real_t dg = 0.0;
  FluidEquationOfState::Value v{};
  // F(s) = P(gamma(s) - c, s) and its first two derivatives in s.
  auto at = [&](real_t s, real_t& F_s, real_t& F_ss) {
    basis.Eval(s, b, db, ddb);
    const real_t g = gamma * b, ddg = gamma * ddb;
    dg = gamma * db;
    v = eos.Evaluate(g - c, s);
    F_s = v.p_b * dg + v.p_s;
    F_ss = v.p_bb * dg * dg + 2.0 * v.p_bs * dg + v.p_b * ddg + v.p_ss;
  };
  StratifiedPressureValue out;
  out.at_end = false;
  out.iterations = 0;
  real_t s = std::min(hi, std::max(lo, c)), F_s = 0.0, F_ss = 0.0;
  real_t a = lo, z = hi;  // the bracket: F rises at a and falls at z
  for (int it = 0; it < 80; it++) {
    at(s, F_s, F_ss);
    out.iterations = it + 1;
    if (F_s == 0.0) {
      break;  // stationary (every label is, in a neutral fluid)
    }
    if ((s <= lo && F_s < 0.0) || (s >= hi && F_s > 0.0)) {
      out.at_end = true;
      break;
    }
    (F_s > 0.0 ? a : z) = s;
    // A Newton step where F is concave and the step stays within the
    // bracket; a bisection otherwise.
    const bool newton = F_ss < 0.0;
    real_t next = newton ? s - F_s / F_ss : 0.5 * (a + z);
    if (newton && std::abs(next - s) <= tol) {
      break;  // the values held are at s, within rounding of the maximiser
    }
    if (next < a || next > z) {
      next = (next < a && a == lo)   ? lo
             : (next > z && z == hi) ? hi
                                     : 0.5 * (a + z);
    }
    if (z - a <= tol) {
      break;
    }
    s = next;
  }
  out.label = s;
  out.pressure = v.p;
  out.density = v.p_b;
  out.bulk_modulus = v.p_b * v.p_b / v.p_bb;
  // With theta one of c and gamma_k: F_c = -P_b, F_k = P_b b_k,
  // F_sc = -(P_bb gamma' + P_bs), F_sk = (P_bb gamma' + P_bs) b_k +
  // P_b b_k'. No Schur term at an end, nor where F is flat in the label
  // (a neutral fluid: the term's numerator vanishes with its
  // denominator).
  const real_t m = v.p_bb * dg + v.p_bs;
  const real_t inv = (out.at_end || !(F_ss < 0.0)) ? 0.0 : 1.0 / F_ss;
  out.density_derivative = -(v.p_bb - m * m * inv);
  out.d_gamma.SetSize(n);
  out.d_gamma_level.SetSize(n);
  out.d_gamma_gamma.SetSize(n);
  Vector F_sk(n);
  for (int k = 0; k < n; k++) {
    F_sk[k] = m * b[k] + v.p_b * db[k];
    out.d_gamma[k] = v.p_b * b[k];
    out.d_gamma_level[k] = -v.p_bb * b[k] + F_sk[k] * m * inv;
  }
  for (int k = 0; k < n; k++) {
    for (int l = 0; l < n; l++) {
      out.d_gamma_gamma(k, l) = v.p_bb * b[k] * b[l] - F_sk[k] * F_sk[l] * inv;
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// StratifiedProfile

StratifiedProfile::StratifiedProfile(const FluidEquationOfState& eos,
                                     const BernoulliBasis& basis)
    : eos_(&eos), basis_(&basis), gamma_(basis.Size()) {
  gamma_ = 0.0;
}

void StratifiedProfile::SetCoefficients(const Vector& gamma) {
  MFEM_VERIFY(gamma.Size() == gamma_.Size(),
              "StratifiedProfile::SetCoefficients: one for each function "
              "of the basis.");
  gamma_ = gamma;
  held_ = false;
}

const StratifiedPressureValue& StratifiedProfile::At(real_t c) const {
  if (!held_ || c != held_level_) {
    value_ = StratifiedPressure(*eos_, *basis_, gamma_, c);
    held_level_ = c;
    held_ = true;
  }
  return value_;
}

}  // namespace Calidore
