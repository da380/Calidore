#include "Calidore/fluid_equation_of_state.hpp"

#include <algorithm>
#include <cmath>

namespace Calidore {

using namespace mfem;

// ---------------------------------------------------------------------------
// HomotheticEquationOfState

HomotheticEquationOfState::HomotheticEquationOfState(
    const PressureProfile& profile, real_t lowest_level, real_t highest_level,
    int intervals, real_t b_high_pressure, real_t b_low_pressure,
    std::vector<real_t> breaks)
    : profile_(&profile), b_{b_high_pressure, b_low_pressure} {
  MFEM_VERIFY(highest_level > lowest_level && intervals >= 2,
              "HomotheticEquationOfState: an interval of levels, lowest "
              "first, on a grid of two intervals or more.");
  // The parts between the breaks, each with its share of the grid.
  std::sort(breaks.begin(), breaks.end());
  std::vector<real_t> ends{lowest_level};
  for (const real_t c : breaks) {
    MFEM_VERIFY(c > ends.back() && c < highest_level,
                "HomotheticEquationOfState: the breaks are distinct levels "
                "within the interval.");
    ends.push_back(c);
  }
  ends.push_back(highest_level);
  const real_t range = highest_level - lowest_level;
  for (size_t part = 0; part + 1 < ends.size(); part++) {
    const real_t lo = ends[part], hi = ends[part + 1];
    const int n = std::max(
        2, static_cast<int>(std::ceil(intervals * (hi - lo) / range)));
    const real_t h = (hi - lo) / n;
    // sigma' = beta / rho_0 at the part's nodes, the end ones read just
    // within the part (the stratification may jump at them); its slopes
    // by differences within the part.
    std::vector<real_t> value(n + 1), slope(n + 1);
    for (int i = 0; i <= n; i++) {
      const real_t c =
          i == 0 ? lo + 1e-7 * h : i == n ? hi - 1e-7 * h : lo + i * h;
      const real_t rho = profile.Density(c);
      MFEM_VERIFY(rho > 0.0, "HomotheticEquationOfState: the profile's "
                             "density vanishes on the interval.");
      value[i] = profile.Stratification(c) / rho;
    }
    for (int i = 0; i <= n; i++) {
      const int a = std::max(0, i - 1), z = std::min(n, i + 1);
      slope[i] = (value[z] - value[a]) / ((z - a) * h);
    }
    for (int i = 0; i < n; i++) {
      c_.push_back(lo + i * h);
      ds_lo_.push_back(value[i]);
      dds_lo_.push_back(slope[i]);
      ds_hi_.push_back(value[i + 1]);
      dds_hi_.push_back(slope[i + 1]);
    }
  }
  c_.push_back(highest_level);
  const int n = static_cast<int>(c_.size()) - 1;
  sigma_.assign(n + 1, 0.0);
  omega_.assign(n + 1, 0.0);
  for (int i = 0; i < n; i++) {
    sigma_[i + 1] = sigma_[i] + SigmaIncrement(i, 1.0);
    omega_[i + 1] = omega_[i] + OmegaIncrement(i, 1.0);
  }
  // The ends of the base adiabat, for its continuation.
  for (int e = 0; e < 2; e++) {
    const real_t c = e == 0 ? c_.front() : c_.back();
    if (!(b_[e] > 1.0)) {
      // d kappa / d p along the profile, one-sided within the interval.
      const real_t inward =
          e == 0 ? c_[1] - c_[0] : -(c_[n] - c_[n - 1]);
      const real_t dk = (-3.0 * profile.BulkModulus(c) +
                         4.0 * profile.BulkModulus(c + inward) -
                         profile.BulkModulus(c + 2.0 * inward)) /
                        (2.0 * inward);
      b_[e] = std::min(real_t{10},
                       std::max(real_t{1.01}, -dk / profile.Density(c)));
    }
    end_level_[e] = c;
    end_y_[e] = e == 0 ? 0.0 : omega_[n];
    end_dp_[e] = profile.Density(c) * std::exp(e == 0 ? 0.0 : sigma_[n]);
    end_kappa_[e] = profile.BulkModulus(c);
  }
}

// The grid's interval that holds a label and the place within it; at a
// node, the interval below it when the side is negative.
void HomotheticEquationOfState::Locate(real_t s, int side, int& i,
                                       real_t& t) const {
  const int n = static_cast<int>(c_.size()) - 1;
  i = static_cast<int>(std::upper_bound(c_.begin(), c_.end(), s) -
                       c_.begin()) -
      1;
  i = std::min(n - 1, std::max(0, i));
  if (side < 0 && i > 0 && s <= c_[i]) {
    i--;
  }
  t = std::min(real_t{1},
               std::max(real_t{0}, (s - c_[i]) / (c_[i + 1] - c_[i])));
}

// The cubic Hermite sigma' on the interval i at t in [0, 1], and its
// derivative in the level.
void HomotheticEquationOfState::SigmaSlope(int i, real_t t, real_t& d,
                                           real_t& dd) const {
  const real_t h = c_[i + 1] - c_[i];
  const real_t t2 = t * t, t3 = t2 * t;
  d = (2 * t3 - 3 * t2 + 1) * ds_lo_[i] + (t3 - 2 * t2 + t) * h * dds_lo_[i] +
      (-2 * t3 + 3 * t2) * ds_hi_[i] + (t3 - t2) * h * dds_hi_[i];
  dd = ((6 * t2 - 6 * t) * ds_lo_[i] + (3 * t2 - 4 * t + 1) * h * dds_lo_[i] +
        (-6 * t2 + 6 * t) * ds_hi_[i] + (3 * t2 - 2 * t) * h * dds_hi_[i]) /
       h;
}

// The integral of sigma' from the node i to the place t of its
// interval: exact.
real_t HomotheticEquationOfState::SigmaIncrement(int i, real_t t) const {
  const real_t h = c_[i + 1] - c_[i];
  const real_t t2 = t * t, t3 = t2 * t, t4 = t3 * t;
  return h * ((t4 / 2 - t3 + t) * ds_lo_[i] +
              (t4 / 4 - 2 * t3 / 3 + t2 / 2) * h * dds_lo_[i] +
              (-t4 / 2 + t3) * ds_hi_[i] + (t4 / 4 - t3 / 3) * h * dds_hi_[i]);
}

// The integral of -exp(-sigma) from the node i to the place t of its
// interval, by Gauss's rule of four points (the integrand is smooth on
// the interval).
real_t HomotheticEquationOfState::OmegaIncrement(int i, real_t t) const {
  static const real_t x[4] = {0.0694318442029737, 0.3300094782075719,
                              0.6699905217924281, 0.9305681557970263};
  static const real_t w[4] = {0.1739274225687269, 0.3260725774312731,
                              0.3260725774312731, 0.1739274225687269};
  real_t sum = 0.0;
  for (int q = 0; q < 4; q++) {
    sum += w[q] * std::exp(-(sigma_[i] + SigmaIncrement(i, t * x[q])));
  }
  return -(c_[i + 1] - c_[i]) * t * sum;
}

void HomotheticEquationOfState::Sigma(real_t s, real_t& sigma, real_t& d,
                                      real_t& dd, int side) const {
  int i;
  real_t t;
  Locate(s, side, i, t);
  sigma = sigma_[i] + SigmaIncrement(i, t);
  SigmaSlope(i, t, d, dd);
}

real_t HomotheticEquationOfState::Omega(real_t s) const {
  int i;
  real_t t;
  Locate(s, 0, i, t);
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
  int lo = 0, hi = static_cast<int>(c_.size()) - 1;
  while (hi - lo > 1) {
    const int mid = (lo + hi) / 2;
    (omega_[mid] >= y ? lo : hi) = mid;
  }
  const real_t h = c_[lo + 1] - c_[lo];
  real_t t = (omega_[lo] - y) / (omega_[lo] - omega_[lo + 1]);
  for (int it = 0; it < 30; it++) {
    const real_t sigma = sigma_[lo] + SigmaIncrement(lo, t);
    const real_t f = omega_[lo] + OmegaIncrement(lo, t) - y;
    const real_t step = f / (-std::exp(-sigma) * h);
    t = std::min(real_t{1}, std::max(real_t{0}, t - step));
    if (std::abs(step) < 1e-15) {
      break;
    }
  }
  const real_t c = c_[lo] + t * h;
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
    real_t b, real_t s, int side) const {
  real_t sigma, d, dd;
  Sigma(s, sigma, d, dd, side);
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
// The bases

int BernoulliBasis::LayerOf(real_t s) const {
  const int n = NumLayers();
  for (int j = 0; j + 1 < n; j++) {
    real_t lo, hi;
    LayerInterval(j, lo, hi);
    if (s <= hi) {
      return j;
    }
  }
  return n - 1;
}

namespace {

// On a layer [lo, hi] of degree p >= 1 at the label s: the two linear
// end functions and the interior modes P_k - P_{k-2}, k = 2..p, with two
// derivatives in the label. (P_k - P_{k-2})' = (2k-1) P_{k-1}.
void LayerPolynomials(real_t lo, real_t hi, int degree, real_t s, real_t& e0,
                      real_t& e1, real_t& de, Vector& m, Vector& dm,
                      Vector& ddm) {
  const real_t h = hi - lo, dxi = 2.0 / h;
  const real_t xi = 2.0 * (s - lo) / h - 1.0;
  e0 = 0.5 * (1.0 - xi);
  e1 = 0.5 * (1.0 + xi);
  de = 0.5 * dxi;
  m.SetSize(std::max(0, degree - 1));
  dm.SetSize(m.Size());
  ddm.SetSize(m.Size());
  real_t Pkm2 = 1.0, Pkm1 = xi, dPkm2 = 0.0, dPkm1 = 1.0;
  for (int k = 2; k <= degree; k++) {
    const real_t Pk = ((2 * k - 1) * xi * Pkm1 - (k - 1) * Pkm2) / k;
    const real_t dPk = dPkm2 + (2 * k - 1) * Pkm1;
    m[k - 2] = Pk - Pkm2;
    dm[k - 2] = (2 * k - 1) * Pkm1 * dxi;
    ddm[k - 2] = (2 * k - 1) * dPkm1 * dxi * dxi;
    Pkm2 = Pkm1;
    Pkm1 = Pk;
    dPkm2 = dPkm1;
    dPkm1 = dPk;
  }
}

}  // namespace

void PolynomialBernoulliBasis::EvalInLayer(int, real_t s, Vector& b, Vector& db,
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
  real_t e0, e1, de;
  Vector m, dm, ddm;
  LayerPolynomials(lo_, hi_, degree_, s, e0, e1, de, m, dm, ddm);
  b[0] = e0;
  db[0] = -de;
  b[1] = e1;
  db[1] = de;
  for (int k = 2; k <= degree_; k++) {
    b[k] = m[k - 2];
    db[k] = dm[k - 2];
    ddb[k] = ddm[k - 2];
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

LayeredBernoulliBasis::LayeredBernoulliBasis(std::vector<BernoulliLayer> layers)
    : layers_(std::move(layers)) {
  const int n = static_cast<int>(layers_.size());
  MFEM_VERIFY(n > 0, "LayeredBernoulliBasis: no layers.");
  v0_.resize(n);
  v1_.resize(n);
  bubble_.resize(n);
  int next = 0;
  for (int j = 0; j < n; j++) {
    const BernoulliLayer& L = layers_[j];
    MFEM_VERIFY(L.highest > L.lowest && L.degree >= 0,
                "LayeredBernoulliBasis: layer " << j << " is empty or of a "
                "negative degree.");
    MFEM_VERIFY(j == 0 || L.lowest == layers_[j - 1].highest,
                "LayeredBernoulliBasis: layer " << j << " does not begin "
                "where the one before ends.");
    v0_[j] = j == 0 ? next++ : v1_[j - 1];
    v1_[j] = L.degree == 0 ? v0_[j] : next++;
  }
  ends_ = next;
  for (int j = 0; j < n; j++) {
    bubble_[j] = next;
    next += std::max(0, layers_[j].degree - 1);
  }
  size_ = next;
}

void LayeredBernoulliBasis::EvalInLayer(int layer, real_t s, Vector& b,
                                        Vector& db, Vector& ddb) const {
  b.SetSize(size_);
  db.SetSize(size_);
  ddb.SetSize(size_);
  b = 0.0;
  db = 0.0;
  ddb = 0.0;
  const BernoulliLayer& L = layers_[layer];
  if (L.degree == 0) {
    b[v0_[layer]] = 1.0;
    return;
  }
  real_t e0, e1, de;
  Vector m, dm, ddm;
  LayerPolynomials(L.lowest, L.highest, L.degree, s, e0, e1, de, m, dm, ddm);
  b[v0_[layer]] = e0;
  db[v0_[layer]] = -de;
  b[v1_[layer]] = e1;
  db[v1_[layer]] = de;
  for (int k = 0; k < m.Size(); k++) {
    b[bubble_[layer] + k] = m[k];
    db[bubble_[layer] + k] = dm[k];
    ddb[bubble_[layer] + k] = ddm[k];
  }
}

void LayeredBernoulliBasis::Constant(Vector& coefficients) const {
  coefficients.SetSize(size_);
  coefficients = 0.0;
  for (int k = 0; k < ends_; k++) {
    coefficients[k] = 1.0;  // the end values: the interior modes vanish
  }
}

// ---------------------------------------------------------------------------
// StratifiedPressure

StratifiedPressureValue StratifiedPressure(const FluidEquationOfState& eos,
                                           const BernoulliBasis& basis,
                                           const Vector& gamma, real_t c) {
  const int n = basis.Size(), layers = basis.NumLayers();
  MFEM_VERIFY(gamma.Size() == n,
              "StratifiedPressure: one coefficient for each function of "
              "the basis.");
  const real_t lowest = eos.LowestLabel(), highest = eos.HighestLabel();
  const real_t tol = 1e-14 * (highest - lowest);
  Vector b, db, ddb;
  real_t dg = 0.0;
  FluidEquationOfState::Value v{};
  // F(s) = P(gamma(s) - c, s) and its first two derivatives in s, as
  // the layer j has them.
  auto at = [&](int j, real_t lo, real_t hi, real_t s, real_t& F_s,
                real_t& F_ss) {
    basis.EvalInLayer(j, s, b, db, ddb);
    const real_t g = gamma * b, ddg = gamma * ddb;
    dg = gamma * db;
    v = eos.Evaluate(g - c, s, s <= lo ? 1 : s >= hi ? -1 : 0);
    F_s = v.p_b * dg + v.p_s;
    F_ss = v.p_bb * dg * dg + 2.0 * v.p_bs * dg + v.p_b * ddg + v.p_ss;
  };
  // A slope of F that is none, to rounding (F_s is the density times a
  // number).
  auto level = [&](real_t slope) { return std::abs(slope) <= 1e-13 * v.p_b; };
  // The maximum on one layer from a start within it: where it is, by
  // Newton's method kept within a bracket of the sign of F_s.
  enum class Found { Within, Flat, LowerEnd, UpperEnd };
  real_t s = 0.0, F_s = 0.0, F_ss = 0.0;
  int iterations = 0;
  auto on_layer = [&](int j, real_t start) {
    real_t lo, hi;
    basis.LayerInterval(j, lo, hi);
    lo = std::max(lo, lowest);
    hi = std::min(hi, highest);
    s = std::min(hi, std::max(lo, start));
    real_t a = lo, z = hi;  // F rises at a and falls at z
    for (int it = 0; it < 80; it++) {
      at(j, lo, hi, s, F_s, F_ss);
      iterations++;
      // Where F has neither slope nor curvature it is flat: every label
      // of a neutral layer is one material. (To rounding: a neutral
      // profile's stratification is zero only so.)
      if (level(F_s) && std::abs(F_ss) * (hi - lo) <= 1e-10 * v.p_b) {
        return Found::Flat;
      }
      if (F_s == 0.0) {
        return Found::Within;
      }
      if (s <= lo && F_s < 0.0) {
        return Found::LowerEnd;
      }
      if (s >= hi && F_s > 0.0) {
        return Found::UpperEnd;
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
    return Found::Within;
  };
  // F_s at the end of a layer that faces the layer left: whether F goes
  // on rising beyond the label where they meet.
  auto slope_at_end = [&](int j, bool upper_end) {
    real_t lo, hi;
    basis.LayerInterval(j, lo, hi);
    lo = std::max(lo, lowest);
    hi = std::min(hi, highest);
    s = upper_end ? hi : lo;
    at(j, lo, hi, s, F_s, F_ss);
    iterations++;
    return F_s;
  };

  StratifiedPressureValue out;
  out.at_end = false;
  out.pinned = false;
  const real_t start = std::min(highest, std::max(lowest, c));
  int j = basis.LayerOf(start);
  bool schur = false;
  int direction = 0;  // of the last move between layers: -1 down, +1 up
  Found found = on_layer(j, start);
  for (int moves = 0; moves <= 2 * layers + 2; moves++) {
    if (found == Found::Within) {
      schur = F_ss < 0.0;
      break;
    }
    // Leaving the layer downwards or upwards; from a flat layer, to
    // whichever side F rises on (the side it was not entered from).
    bool down = found == Found::LowerEnd, up = found == Found::UpperEnd;
    if (found == Found::Flat) {
      real_t slope = 0.0;
      if (direction <= 0 && j > 0 &&
          (slope = slope_at_end(j - 1, true)) < 0.0 && !level(slope)) {
        down = true;
      } else if (direction >= 0 && j + 1 < layers &&
                 (slope = slope_at_end(j + 1, false)) > 0.0 && !level(slope)) {
        up = true;
      } else {
        // The flat layer is the maximum; its values, at any label of it.
        real_t lo, hi;
        basis.LayerInterval(j, lo, hi);
        s = std::min(std::min(hi, highest),
                     std::max(std::max(lo, lowest), start));
        at(j, lo, hi, s, F_s, F_ss);
        break;
      }
      j += down ? -1 : 1;
      direction = down ? -1 : 1;
      real_t lo, hi;
      basis.LayerInterval(j, lo, hi);
      found = on_layer(j, down ? hi : lo);
      continue;
    }
    if ((down && j == 0) || (up && j + 1 == layers)) {
      out.at_end = true;
      break;
    }
    // The next layer, at the label where the two meet: if F falls into
    // it, the maximum is held there.
    const int next = j + (down ? -1 : 1);
    const real_t slope = slope_at_end(next, down);
    if (!level(slope) && ((down && slope > 0.0) || (up && slope < 0.0))) {
      out.pinned = true;
      j = next;
      break;
    }
    j = next;
    direction = down ? -1 : 1;
    real_t lo, hi;
    basis.LayerInterval(j, lo, hi);
    found = on_layer(j, down ? hi : lo);
  }
  out.iterations = iterations;
  out.label = s;
  out.layer = j;
  out.pressure = v.p;
  out.density = v.p_b;
  out.bulk_modulus = v.p_b * v.p_b / v.p_bb;
  // With theta one of c and gamma_k: F_c = -P_b, F_k = P_b b_k,
  // F_sc = -(P_bb gamma' + P_bs), F_sk = (P_bb gamma' + P_bs) b_k +
  // P_b b_k'. The Schur term only at a maximiser within a layer where F
  // is concave.
  const real_t m = v.p_bb * dg + v.p_bs;
  const real_t inv = schur ? 1.0 / F_ss : 0.0;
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
