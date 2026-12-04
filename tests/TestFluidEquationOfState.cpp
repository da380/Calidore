#include <random>

#include "EquilibriumPotentialTestCommon.hpp"
#include "TestCommon.hpp"

/*
  Tests of the equation of state of a stratified fluid
  (fluid_equation_of_state.hpp): HomotheticEquationOfState made from the
  tests' radial model with its core's profile stably stratified, and
  StratifiedPressure(), the fluid's pressure under a change of its
  Bernoulli function.

  - In the reference state the maximising label is the level, and the
    pressure, the density, its derivative and the bulk modulus are the
    profile's.
  - The adiabats are ordered.
  - Away from the reference the first and second derivatives in the
    level and in the coefficients are those of differences.
  - Without stratification, and under a constant change, the fluid is
    the profile moved in level.
  - Beyond the reference's pressures a neutral table and the equation of
    state made from it with the table's own continuation are one fluid.
*/

namespace {

using namespace equilibrium_potential_test;

struct Fluid {
  Radial model;
  TabulatedProfile profile;
  real_t lo, hi, range;
  std::unique_ptr<HomotheticEquationOfState> eos;

  Fluid(int dim, real_t excess, bool own_continuation = false)
      : model(Model(dim)), profile(ModelProfile(model)) {
    profile.SetBullenExcess(excess);
    lo = profile.LowestLevel();
    hi = profile.HighestLevel();
    range = hi - lo;
    eos = own_continuation
              ? std::make_unique<HomotheticEquationOfState>(
                    profile, lo, hi, 400, profile.ContinuationLower(),
                    profile.ContinuationUpper())
              : std::make_unique<HomotheticEquationOfState>(profile, lo, hi);
  }
};

class EquationOfState
    : public testing::TestWithParam<std::tuple<int, real_t>> {};

TEST_P(EquationOfState, TheReferenceStateIsTheProfile) {
  const auto [dim, excess] = GetParam();
  Fluid f(dim, excess);
  PolynomialBernoulliBasis basis(f.lo, f.hi, 5);
  Vector gamma(basis.Size());
  gamma = 0.0;
  for (int i = 1; i < 40; i++) {
    const real_t c = f.lo + f.range * i / 40;
    const auto v = StratifiedPressure(*f.eos, basis, gamma, c);
    EXPECT_NEAR(v.label, c, 1e-10 * f.range);
    EXPECT_FALSE(v.at_end);
    EXPECT_NEAR(v.pressure, f.profile.Pressure(c),
                1e-12 * f.profile.Pressure(f.lo - f.range));
    EXPECT_NEAR(v.density / f.profile.Density(c), 1.0, 1e-12);
    EXPECT_NEAR(v.density_derivative / f.profile.DensityDerivative(c), 1.0,
                1e-6);
    const auto e = f.eos->Evaluate(-c, c);
    EXPECT_NEAR(e.p_b * e.p_b / e.p_bb / f.profile.BulkModulus(c), 1.0, 1e-6);
    EXPECT_LE(v.iterations, 2);
  }
}

TEST_P(EquationOfState, TheAdiabatsAreOrdered) {
  const auto [dim, excess] = GetParam();
  Fluid f(dim, excess);
  real_t last = 0.0;
  for (int i = 0; i <= 400; i++) {
    real_t s, d, dd;
    f.eos->Sigma(f.lo + f.range * i / 400, s, d, dd);
    EXPECT_GE(s, last);
    EXPECT_GE(d, 0.0);
    last = s;
  }
  EXPECT_GT(last, 0.0);
}

// A change of the Bernoulli function as a solution has it: a constant,
// and a smooth part of the stratification's size. (The maximiser is
// stationary where gamma' = sigma' (gamma - c + s), and the maximum is
// non-degenerate while gamma'' is below sigma'.) The steps of the
// differences in a coefficient are small beside the stratification for
// the same reason, and the rounding of a difference grows as they fall.
TEST_P(EquationOfState, DerivativesByDifferences) {
  const auto [dim, excess] = GetParam();
  Fluid f(dim, excess);
  for (int degree : {1, 5}) {
    PolynomialBernoulliBasis basis(f.lo, f.hi, degree);
    const int n = basis.Size();
    std::mt19937 gen(7);
    std::uniform_real_distribution<real_t> u(-1.0, 1.0);
    Vector gamma(n);
    for (int k = 0; k < n; k++) {
      gamma[k] = (k < 2 ? 0.03 * f.range : 0.0) +
                 excess * 0.03 * f.range * u(gen) / (k < 2 ? 1 : 10 * k * k);
    }
    const real_t h = 1e-4 * f.range,
                 hg = std::min(1e-3 * excess, 1e-4) * f.range;
    const real_t rounding =
        1e-15 / std::min(1e-3 * excess, 1e-4) * (degree > 1 ? 250 : 1);
    int most = 0;
    for (int i = 1; i < 24; i++) {
      const real_t c = f.lo + f.range * i / 24;
      const auto v = StratifiedPressure(*f.eos, basis, gamma, c);
      ASSERT_FALSE(v.at_end);
      most = std::max(most, v.iterations);
      auto shifted = [&](real_t dc, int k, real_t dg) {
        Vector g(gamma);
        if (k >= 0) {
          g[k] += dg;
        }
        return StratifiedPressure(*f.eos, basis, g, c + dc);
      };
      auto diff_by = [&](real_t step, auto&& value) {
        return (8.0 * (value(step) - value(-step)) -
                (value(2 * step) - value(-2 * step))) /
               (12.0 * step);
      };
      auto in_level = [&](auto&& value) { return diff_by(h, value); };
      // The interior modes have large second derivatives: a smaller
      // step for them, as their coefficients are smaller.
      auto in_gamma = [&](int k, auto&& value) {
        return diff_by(k < 2 ? hg : hg / (10 * k * k), value);
      };
      const real_t rho = v.density, drho = std::abs(v.density_derivative);
      EXPECT_NEAR(in_level([&](real_t d) { return shifted(d, -1, 0).pressure; }),
                  -v.density, 1e-8 * rho);
      EXPECT_NEAR(in_level([&](real_t d) { return shifted(d, -1, 0).density; }),
                  v.density_derivative, 1e-6 * drho);
      const real_t block = v.d_gamma_gamma.MaxMaxNorm();
      for (int k = 0; k < n; k++) {
        EXPECT_NEAR(
            in_gamma(k, [&](real_t d) { return shifted(0, k, d).pressure; }),
            v.d_gamma[k], (1e-8 + 10 * rounding) * rho);
        EXPECT_NEAR(
            in_level([&](real_t d) { return shifted(d, -1, 0).d_gamma[k]; }),
            v.d_gamma_level[k], 1e-6 * drho);
        for (int l = 0; l < n; l++) {
          // The block grows as one over the stratification: against its
          // own size.
          EXPECT_NEAR(in_gamma(l, [&](real_t d) {
                        return shifted(0, l, d).d_gamma[k];
                      }),
                      v.d_gamma_gamma(k, l), (1e-6 + 10 * rounding) * block);
        }
      }
    }
    EXPECT_LE(most, 6) << "inner iterations";
  }
}

INSTANTIATE_TEST_SUITE_P(
    Fluids, EquationOfState,
    testing::Values(std::make_tuple(2, 0.3), std::make_tuple(2, 1e-2),
                    std::make_tuple(2, 1e-4), std::make_tuple(3, 0.3)));

// Without stratification, and under a constant change whatever the
// basis, the fluid is the profile moved in level.
TEST(EquationOfStateLimits, ANeutralFluidIsItsProfileMovedInLevel) {
  Fluid f(2, 0.0);
  const real_t g0 = 0.02 * f.range;
  for (int degree : {0, 4}) {
    PolynomialBernoulliBasis basis(f.lo, f.hi, degree);
    Vector gamma(basis.Size());
    gamma = 0.0;
    gamma[0] = g0;
    if (degree > 0) {
      gamma[1] = g0;
    }
    for (int i = 2; i < 38; i++) {
      const real_t c = f.lo + f.range * i / 40;
      const auto v = StratifiedPressure(*f.eos, basis, gamma, c);
      EXPECT_NEAR(v.pressure / f.profile.Pressure(c - g0), 1.0, 1e-12);
      EXPECT_NEAR(v.density / f.profile.Density(c - g0), 1.0, 1e-12);
      EXPECT_NEAR(v.density_derivative / f.profile.DensityDerivative(c - g0),
                  1.0, 1e-9);
      // The neutral border: with Pi(c - gamma_0), d Pi / d gamma_0 is
      // the density, its derivative in the level the density's
      // derivative, and the second derivative minus that.
      if (degree == 0) {
        EXPECT_NEAR(v.d_gamma[0] / v.density, 1.0, 1e-12);
        EXPECT_NEAR(v.d_gamma_level[0] / v.density_derivative, 1.0, 1e-9);
        EXPECT_NEAR(v.d_gamma_gamma(0, 0) / v.density_derivative, -1.0, 1e-9);
      }
    }
  }
}

// A constant change moves the profile in level whatever the
// stratification: the stratification acts on what varies with the label.
TEST(EquationOfStateLimits, AConstantChangeMovesAStratifiedProfileToo) {
  Fluid f(2, 0.3);
  const real_t g0 = 0.02 * f.range;
  PolynomialBernoulliBasis basis(f.lo, f.hi, 0);
  Vector gamma(1);
  gamma = g0;
  for (int i = 2; i < 38; i++) {
    const real_t c = f.lo + f.range * i / 40;
    const auto v = StratifiedPressure(*f.eos, basis, gamma, c);
    EXPECT_NEAR(v.label, c - g0, 1e-10 * f.range);
    EXPECT_NEAR(v.density / f.profile.Density(c - g0), 1.0, 1e-12);
  }
}

// Beyond the reference's pressures the adiabat is data. A table
// continues itself with a bulk modulus linear in the pressure; with the
// same derivative the equation of state made from a neutral table is
// the table at every pressure, and with another it is not.
TEST(EquationOfStateLimits, TheContinuationIsTheTablesWithItsDerivative) {
  Fluid own(2, 0.0, true);
  Fluid other(2, 0.0);
  HomotheticEquationOfState stiff(other.profile, other.lo, other.hi, 400, 6.0,
                                  6.0);
  PolynomialBernoulliBasis basis(own.lo, own.hi, 0);
  Vector gamma(1);
  gamma = 0.0;
  real_t differs = 0.0;
  // Levels below the lowest of the reference (the centre compressed)
  // and above the highest.
  for (const real_t c : {own.lo - 0.05 * own.range, own.lo - 0.2 * own.range,
                         own.hi + 0.05 * own.range}) {
    const auto v = StratifiedPressure(*own.eos, basis, gamma, c);
    EXPECT_NEAR(v.pressure / own.profile.Pressure(c), 1.0, 1e-10);
    EXPECT_NEAR(v.density / own.profile.Density(c), 1.0, 1e-10);
    EXPECT_NEAR(v.density_derivative / own.profile.DensityDerivative(c), 1.0,
                1e-8);
    const auto w = StratifiedPressure(stiff, basis, gamma, c);
    differs = std::max(differs, std::abs(w.density / v.density - 1.0));
  }
  EXPECT_GT(differs, 1e-4);
  // In a stratified fluid the label there is the extreme one, at the
  // end of its interval (in a neutral fluid every label is the same).
  Fluid stratified(2, 0.3);
  EXPECT_TRUE(StratifiedPressure(*stratified.eos, basis, gamma,
                                 stratified.lo - 0.05 * stratified.range)
                  .at_end);
  EXPECT_TRUE(StratifiedPressure(*stratified.eos, basis, gamma,
                                 stratified.hi + 0.05 * stratified.range)
                  .at_end);
  // The default is the profile's own derivative at each end, close to
  // the table's fit of it.
  EXPECT_NEAR(other.eos->ContinuationHighPressure(),
              own.profile.ContinuationLower(), 0.1);
  EXPECT_NEAR(other.eos->ContinuationLowPressure(),
              own.profile.ContinuationUpper(), 0.1);
}

// The fluid at given coefficients is a pressure profile: the reference
// profile at zero, and a consistent one away from it.
TEST(StratifiedProfileTest, IsAPressureProfile) {
  Fluid f(2, 0.3);
  PolynomialBernoulliBasis basis(f.lo, f.hi, 3);
  StratifiedProfile profile(*f.eos, basis);
  ASSERT_EQ(profile.Size(), 4);
  for (int i = 1; i < 20; i++) {
    const real_t c = f.lo + f.range * i / 20;
    EXPECT_NEAR(profile.Pressure(c), f.profile.Pressure(c),
                1e-12 * f.profile.Pressure(f.lo));
    EXPECT_NEAR(profile.Density(c) / f.profile.Density(c), 1.0, 1e-12);
    // The fluid's own bulk modulus, not the neutral one of its profile
    // (which is 1 / 1.3 of it here).
    EXPECT_NEAR(profile.BulkModulus(c) / f.profile.BulkModulus(c), 1.0, 1e-6);
    EXPECT_NEAR(profile.BullenExcess(c), 0.3, 1e-5);
  }
}

TEST(StratifiedProfileTest, DerivativesAwayFromTheReference) {
  Fluid f(2, 0.3);
  PolynomialBernoulliBasis basis(f.lo, f.hi, 3);
  StratifiedProfile profile(*f.eos, basis);
  Vector gamma(4);
  gamma[0] = 0.02 * f.range;
  gamma[1] = 0.025 * f.range;
  gamma[2] = 1e-4 * f.range;
  gamma[3] = -5e-5 * f.range;
  profile.SetCoefficients(gamma);
  const real_t h = 1e-4 * f.range;
  for (int i = 2; i < 19; i++) {
    const real_t c = f.lo + f.range * i / 20;
    const real_t dp = (8.0 * (profile.Pressure0(c + h) - profile.Pressure0(c - h)) -
                       (profile.Pressure0(c + 2 * h) - profile.Pressure0(c - 2 * h))) /
                      (12.0 * h);
    const real_t drho = (8.0 * (profile.Density(c + h) - profile.Density(c - h)) -
                         (profile.Density(c + 2 * h) - profile.Density(c - 2 * h))) /
                        (12.0 * h);
    EXPECT_NEAR(-dp / profile.Density(c), 1.0, 1e-8);
    EXPECT_NEAR(drho / profile.DensityDerivative(c), 1.0, 1e-6);
  }
}

// ---------------------------------------------------------------------------
// Layers

// A core neutral below a level and stratified above it.
struct TwoLayers {
  Radial model{Model(2)};
  TabulatedProfile table{ModelProfile(model)};
  real_t lo = table.LowestLevel(), hi = table.HighestLevel(), range = hi - lo;
  real_t knot = lo + 0.6 * range;
  LayeredExcessProfile profile{table, {knot}, {0.0, 0.3}};
  HomotheticEquationOfState eos{profile, lo, hi, 400, 0.0, 0.0, {knot}};
  LayeredBernoulliBasis basis{{{lo, knot, 0}, {knot, hi, 3}}};
};

TEST(Layers, TheBasisIsContinuousAndHoldsTheConstant) {
  TwoLayers f;
  // The neutral layer's one value is the stratified layer's lower end.
  ASSERT_EQ(f.basis.Size(), 4);
  EXPECT_EQ(f.basis.EndCoefficient(0, false), f.basis.EndCoefficient(0, true));
  EXPECT_EQ(f.basis.EndCoefficient(0, true), f.basis.EndCoefficient(1, false));
  Vector below, above, d, dd, constant;
  f.basis.EvalInLayer(0, f.knot, below, d, dd);
  f.basis.EvalInLayer(1, f.knot, above, d, dd);
  below -= above;
  EXPECT_LT(below.Normlinf(), 1e-14);
  f.basis.Constant(constant);
  for (const real_t s : {f.lo, f.knot - 0.1, f.knot + 0.2, f.hi}) {
    f.basis.Eval(s, below, d, dd);
    EXPECT_NEAR(constant * below, 1.0, 1e-14);
    EXPECT_NEAR(constant * d, 0.0, 1e-13);
  }
}

TEST(Layers, TheReferenceStateIsTheProfileInEveryLayer) {
  TwoLayers f;
  Vector gamma(f.basis.Size());
  gamma = 0.0;
  int flat = 0;
  for (int i = 1; i < 40; i++) {
    const real_t c = f.lo + f.range * i / 40;
    const auto v = StratifiedPressure(f.eos, f.basis, gamma, c);
    EXPECT_FALSE(v.at_end);
    EXPECT_FALSE(v.pinned);
    EXPECT_EQ(v.layer, c <= f.knot ? 0 : 1);
    EXPECT_NEAR(v.pressure / f.profile.Pressure(c), 1.0, 1e-12);
    EXPECT_NEAR(v.density / f.profile.Density(c), 1.0, 1e-12);
    EXPECT_NEAR(v.density_derivative / f.profile.DensityDerivative(c), 1.0,
                1e-6);
    EXPECT_NEAR(v.bulk_modulus / f.profile.BulkModulus(c), 1.0, 1e-6);
    if (c > f.knot) {
      EXPECT_NEAR(v.label, c, 1e-10 * f.range);
    } else {
      flat++;
    }
  }
  EXPECT_GT(flat, 10);
}

// A constant change moves the profile in level, in the neutral layer,
// in the stratified one and for the fluid that passes from one to the
// other.
TEST(Layers, AConstantChangeMovesTheProfileAcrossTheLayers) {
  TwoLayers f;
  Vector gamma;
  f.basis.Constant(gamma);
  int crossed = 0;
  for (const real_t g0 : {0.03 * f.range, -0.03 * f.range}) {
    Vector g(gamma);
    g *= g0;
    for (int i = 3; i < 78; i++) {
      const real_t c = f.lo + f.range * i / 80;
      const auto v = StratifiedPressure(f.eos, f.basis, g, c);
      EXPECT_NEAR(v.pressure / f.profile.Pressure(c - g0), 1.0, 1e-11);
      EXPECT_NEAR(v.density / f.profile.Density(c - g0), 1.0, 1e-11);
      crossed += (c > f.knot) != (c - g0 > f.knot) ? 1 : 0;
    }
  }
  EXPECT_GT(crossed, 2);
}

// Away from the reference: the derivatives against differences, in the
// neutral layer and in the stratified one, at levels whose maximiser
// stays in one layer over the difference's steps.
TEST(Layers, DerivativesByDifferencesInEachLayer) {
  TwoLayers f;
  const real_t excess = 0.3;
  const int n = f.basis.Size();
  Vector gamma(n);
  gamma[0] = 0.02 * f.range;                    // the neutral layer, the knot
  gamma[1] = 0.02 * f.range * (1.0 + 0.5 * excess);  // the top
  gamma[2] = 2e-4 * excess * f.range;
  gamma[3] = -1e-4 * excess * f.range;
  // (A step in an end coefficient moves the maximiser by the step over
  // sigma' times the layer's width, a hundred times it: small steps.)
  const real_t h = 1e-4 * f.range, hg = 3e-5 * f.range;
  int tested[2] = {0, 0};
  for (int i = 2; i < 47; i++) {
    const real_t c = f.lo + f.range * i / 48;
    const auto v = StratifiedPressure(f.eos, f.basis, gamma, c);
    auto shifted = [&](real_t dc, int k, real_t dg) {
      Vector g(gamma);
      if (k >= 0) {
        g[k] += dg;
      }
      return StratifiedPressure(f.eos, f.basis, g, c + dc);
    };
    // The same layer and kind of maximum over the steps of a
    // difference, in the level or in a coefficient: where the maximiser
    // passes from one layer to the other within them the pressure is
    // once differentiable and the difference means nothing.
    auto steady = [&](int k, real_t step) {
      bool same = !v.at_end && !v.pinned;
      for (const real_t d : {-2 * step, -step, step, 2 * step}) {
        const auto w = k < 0 ? shifted(d, -1, 0) : shifted(0, k, d);
        same = same && w.layer == v.layer && !w.at_end && !w.pinned;
      }
      return same;
    };
    auto step_of = [&](int k) { return k < 2 ? hg : hg / (10 * k * k); };
    bool all = steady(-1, h);
    for (int k = 0; k < n; k++) {
      all = all && steady(k, step_of(k));
    }
    if (!all) {
      continue;
    }
    tested[v.layer]++;
    auto diff_by = [&](real_t step, auto&& value) {
      return (8.0 * (value(step) - value(-step)) -
              (value(2 * step) - value(-2 * step))) /
             (12.0 * step);
    };
    const real_t rho = v.density, drho = std::abs(v.density_derivative);
    EXPECT_NEAR(diff_by(h, [&](real_t d) { return shifted(d, -1, 0).pressure; }),
                -v.density, 1e-8 * rho);
    EXPECT_NEAR(diff_by(h, [&](real_t d) { return shifted(d, -1, 0).density; }),
                v.density_derivative, 1e-6 * drho);
    const real_t block = v.d_gamma_gamma.MaxMaxNorm();
    for (int k = 0; k < n; k++) {
      const real_t step = step_of(k);
      EXPECT_NEAR(
          diff_by(step, [&](real_t d) { return shifted(0, k, d).pressure; }),
          v.d_gamma[k], 2e-8 * rho)
          << "level " << i << ", coefficient " << k;
      EXPECT_NEAR(
          diff_by(h, [&](real_t d) { return shifted(d, -1, 0).d_gamma[k]; }),
          v.d_gamma_level[k], 1e-6 * drho);
      for (int l = 0; l < n; l++) {
        const real_t step_l = step_of(l);
        EXPECT_NEAR(diff_by(step_l, [&](real_t d) {
                      return shifted(0, l, d).d_gamma[k];
                    }),
                    v.d_gamma_gamma(k, l), 2e-6 * block)
            << "level " << i << ", coefficients " << k << ", " << l;
      }
    }
  }
  EXPECT_GT(tested[0], 8);
  EXPECT_GT(tested[1], 8);
}

// Two stratified layers, and a change with a peak where they meet: for
// levels about it the maximum is held at that label, and the pressure
// there is the equation of state's at a fixed label.
TEST(Layers, AMaximumHeldWhereTwoLayersMeet) {
  Radial model = Model(2);
  TabulatedProfile table = ModelProfile(model);
  table.SetBullenExcess(0.3);
  const real_t lo = table.LowestLevel(), hi = table.HighestLevel(),
               range = hi - lo, knot = lo + 0.5 * range;
  HomotheticEquationOfState eos(table, lo, hi);
  LayeredBernoulliBasis basis({{lo, knot, 1}, {knot, hi, 1}});
  ASSERT_EQ(basis.Size(), 3);
  Vector gamma(3);
  gamma = 0.0;
  gamma[1] = 0.02 * range;  // at the knot; zero at the two ends
  int held = 0;
  for (int i = 1; i < 80; i++) {
    const real_t c = lo + range * i / 80;
    const auto v = StratifiedPressure(eos, basis, gamma, c);
    if (!v.pinned) {
      continue;
    }
    held++;
    EXPECT_NEAR(v.label, knot, 1e-12 * range);
    const auto e = eos.Evaluate(gamma[1] - c, knot);
    EXPECT_NEAR(v.pressure, e.p, 1e-13 * std::abs(e.p));
    EXPECT_NEAR(v.density, e.p_b, 1e-13 * e.p_b);
    // No Schur term: the second derivatives are those at the label.
    EXPECT_NEAR(v.density_derivative, -e.p_bb, 1e-12 * std::abs(e.p_bb));
    EXPECT_NEAR(v.d_gamma[1], e.p_b, 1e-13 * e.p_b);
    EXPECT_NEAR(v.d_gamma[0], 0.0, 1e-13 * e.p_b);
  }
  EXPECT_GT(held, 0);
}

}  // namespace
