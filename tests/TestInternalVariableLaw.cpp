#include <algorithm>
#include <vector>

#include "NonlinearTestCommon.hpp"
#include "TestCommon.hpp"

/*
  Tests for internal_variable_law.hpp, at points: no problem is solved.

  Two laws. The material Maxwell law with a branch of a full tensor and
  a branch in shear, about an equilibrium stress, its coefficients
  varying over the body. And a law made for the tests, with one tensor
  of internal variables whose rate is not linear and derives from no
  potential, so that a stage needs Newton's method and its tangent is
  not symmetric.

  - A law's derivatives against central differences: the stress of the
    energy, its derivatives in the strain and in the internal variables,
    the energy's in the internal variables, the rate's in both.
  - The reference state is at rest, and the Maxwell law's stress there
    is the equilibrium stress.
  - A stage by Newton's method: the equations it solves, and the
    derivative of its solution in the strain against differences.
  - The Maxwell law's stage in closed form against Newton's method; and
    as the quadratic law the theory makes of it, with the effective
    tensor and the shifted stress.
  - A stage as a law (StageLaw), its start a field at quadrature points:
    the tangent against differences of the stress, symmetric for the
    Maxwell law and not for the other; an evaluation at a point that is
    not one of the rule's is refused.
  - Stages in sequence under a strain that varies in time are backward
    Euler: first order against the closed form for the Maxwell law, and
    against a fine integration for the other.
  - The Maxwell law dissipates.
  - A stage's solve stops at a floor of rounding in the rate, shown by
    a law with a noise put in; and the power law under an equilibrium
    stress has no such floor: its stage meets its tolerance at every
    pressure, and its norm is linear in a small strain down to 1e-10 of
    the pressure.
  - A law at every point at once (MaterialLaw::EvaluateAtPoints(),
    InternalVariableLaw::StageAtPoints(), RateAtPoints(),
    ReferenceStateAtPoints()): the fields are the values at each point,
    for the laws in the strain alone, a law about a mapped equilibrium
    with an inner law of each kind, and the stage of each law with
    internal variables, as a law and through StageLaw; a stage that does
    not converge at a point is counted and does not abort.
*/

namespace {

using namespace nonlinear_test;

// A mesh of the body, the quadrature space of a rule on it, and an
// element's point of that rule.
struct Points {
  Mesh mesh;
  QuadratureSpace space;

  explicit Points(int dim) : mesh(MakeBody(dim, 0, 2)), space(&mesh, 4) {}

  struct At {
    ElementTransformation* T;
    IntegrationPoint ip;
  };
  At Point(int element, int q) {
    At at;
    at.T = mesh.GetElementTransformation(element);
    at.ip = space.GetIntRule(element).IntPoint(q);
    at.T->SetIntPoint(&at.ip);
    return at;
  }
};

// A symmetric tensor of the given size as a Mandel vector, one for each
// phase.
Vector Tensor(int dim, real_t size, real_t phase) {
  auto A = DenseMatrix(dim);
  for (auto i = 0; i < dim; i++) {
    for (auto j = 0; j < dim; j++) {
      A(i, j) = size * std::sin(phase + 2.0 * i + 3.0 * j);
    }
  }
  auto e = Vector();
  MatrixToMandel(A, e);
  return e;
}

// The same without its trace.
Vector TraceFree(int dim, real_t size, real_t phase) {
  auto e = Tensor(dim, size, phase);
  auto P = DenseMatrix();
  SymmetricTensorBasis::DeviatoricProjector(dim, P);
  auto d = Vector(e.Size());
  P.Mult(e, d);
  return d;
}

// The derivative of a vector function of a vector along its components,
// by central differences: the matrix of rows the function's components.
template <class F>
DenseMatrix Differences(const Vector& at, int rows, F&& value) {
  const auto h = 1e-6;
  auto D = DenseMatrix(rows, at.Size());
  auto x = Vector(at), plus = Vector(rows), minus = Vector(rows);
  for (auto j = 0; j < at.Size(); j++) {
    x = at;
    x[j] += h;
    value(x, plus);
    x[j] -= 2.0 * h;
    value(x, minus);
    for (auto i = 0; i < rows; i++) {
      D(i, j) = (plus[i] - minus[i]) / (2.0 * h);
    }
  }
  return D;
}

real_t Distance(const DenseMatrix& A, const DenseMatrix& B) {
  auto D = DenseMatrix(A);
  D -= B;
  return D.MaxMaxNorm();
}

// The law's derivatives at a point against differences.
void CheckDerivatives(InternalVariableLaw& law, Points::At& at,
                      const Vector& e, const Vector& alpha) {
  const auto ns = law.StrainSize(), n = law.NumInternal();
  auto S = Vector(), dW_dalpha = Vector();
  auto dS_de = DenseMatrix(), dS_dalpha = DenseMatrix();
  law.Energy(*at.T, at.ip, e, alpha, &S, &dS_de, &dS_dalpha, &dW_dalpha);
  ASSERT_EQ(S.Size(), ns);
  ASSERT_EQ(dW_dalpha.Size(), n);
  ASSERT_EQ(dS_dalpha.Height(), ns);
  ASSERT_EQ(dS_dalpha.Width(), n);

  auto energy = [&](const Vector& strain, const Vector& internal) {
    return law.Energy(*at.T, at.ip, strain, internal, nullptr, nullptr,
                      nullptr, nullptr);
  };
  const auto dW_de = Differences(e, 1, [&](const Vector& x, Vector& w) {
    w[0] = energy(x, alpha);
  });
  const auto dW_da = Differences(alpha, 1, [&](const Vector& x, Vector& w) {
    w[0] = energy(e, x);
  });
  for (auto i = 0; i < ns; i++) {
    EXPECT_NEAR(dW_de(0, i), S[i], 1e-8);
  }
  for (auto i = 0; i < n; i++) {
    EXPECT_NEAR(dW_da(0, i), dW_dalpha[i], 1e-8);
  }
  const auto in_strain = Differences(e, ns, [&](const Vector& x, Vector& s) {
    law.Energy(*at.T, at.ip, x, alpha, &s, nullptr, nullptr, nullptr);
  });
  const auto in_internal =
      Differences(alpha, ns, [&](const Vector& x, Vector& s) {
        law.Energy(*at.T, at.ip, e, x, &s, nullptr, nullptr, nullptr);
      });
  EXPECT_LT(Distance(in_strain, dS_de), 1e-8);
  EXPECT_LT(Distance(in_internal, dS_dalpha), 1e-8);

  auto rate = Vector();
  auto drate_de = DenseMatrix(), drate_dalpha = DenseMatrix();
  law.Rate(*at.T, at.ip, e, alpha, rate, &drate_de, &drate_dalpha);
  ASSERT_EQ(rate.Size(), n);
  const auto rate_in_strain =
      Differences(e, n, [&](const Vector& x, Vector& r) {
        law.Rate(*at.T, at.ip, x, alpha, r, nullptr, nullptr);
      });
  const auto rate_in_internal =
      Differences(alpha, n, [&](const Vector& x, Vector& r) {
        law.Rate(*at.T, at.ip, e, x, r, nullptr, nullptr);
      });
  EXPECT_LT(Distance(rate_in_strain, drate_de), 1e-8);
  EXPECT_LT(Distance(rate_in_internal, drate_dalpha), 1e-8);
}

// Internal variables for the Maxwell law of the tests: a tensor for the
// first branch and a trace-free one for the branch in shear.
Vector MaxwellState(int dim, real_t size, real_t phase) {
  const auto ns = SymmetricTensorBasis::Size(dim);
  auto alpha = Vector(2 * ns);
  const auto first = Tensor(dim, size, phase);
  const auto second = TraceFree(dim, size, phase + 0.7);
  for (auto i = 0; i < ns; i++) {
    alpha[i] = first[i];
    alpha[ns + i] = second[i];
  }
  return alpha;
}

class InternalVariableLawTest : public testing::TestWithParam<int> {};

}  // namespace

TEST_P(InternalVariableLawTest, DerivativesByDifferences) {
  const auto dim = GetParam();
  auto points = Points(dim);
  auto at = points.Point(1, 2);
  const auto e = Tensor(dim, 0.1, 1.0);

  auto maxwell = Maxwell(dim);
  EXPECT_EQ(maxwell.law.NumInternal(), 2 * maxwell.law.StrainSize());
  CheckDerivatives(maxwell.law, at, e, MaxwellState(dim, 0.07, 2.2));

  auto steered = SteeredLaw(dim);
  CheckDerivatives(steered, at, e, Tensor(dim, 0.07, 2.2));
}

TEST_P(InternalVariableLawTest, TheReferenceStateIsAtRest) {
  const auto dim = GetParam();
  auto points = Points(dim);
  auto at = points.Point(0, 1);
  auto maxwell = Maxwell(dim);
  auto steered = SteeredLaw(dim);
  for (auto* law : {static_cast<InternalVariableLaw*>(&maxwell.law),
                    static_cast<InternalVariableLaw*>(&steered)}) {
    auto alpha = Vector(), rate = Vector();
    auto no_strain = Vector(law->StrainSize());
    no_strain = 0.0;
    law->ReferenceState(*at.T, at.ip, alpha);
    ASSERT_EQ(alpha.Size(), law->NumInternal());
    law->Rate(*at.T, at.ip, no_strain, alpha, rate, nullptr, nullptr);
    EXPECT_EQ(rate.Normlinf(), 0.0);
  }
  // The Maxwell law's stress there is the equilibrium stress, and its
  // tensor the unrelaxed one.
  auto alpha = Vector(), S = Vector(), t0 = Vector();
  auto no_strain = Vector(maxwell.law.StrainSize());
  no_strain = 0.0;
  auto dS_de = DenseMatrix(), T0 = DenseMatrix(), C = DenseMatrix();
  auto C1 = DenseMatrix(), P = DenseMatrix();
  maxwell.law.ReferenceState(*at.T, at.ip, alpha);
  maxwell.law.Energy(*at.T, at.ip, no_strain, alpha, &S, &dS_de, nullptr,
                     nullptr);
  maxwell.T0.Eval(T0, *at.T, at.ip);
  MatrixToMandel(T0, t0);
  t0 -= S;
  EXPECT_LT(t0.Normlinf(), 1e-15);
  maxwell.C.Eval(C, *at.T, at.ip);
  maxwell.C1.Eval(C1, *at.T, at.ip);
  SymmetricTensorBasis::DeviatoricProjector(dim, P);
  P *= 2.0 * maxwell.mu2.Eval(*at.T, at.ip);
  C += C1;
  C += P;
  EXPECT_LT(Distance(dS_de, C), 1e-14);
}

TEST_P(InternalVariableLawTest, AStageByNewtonsMethod) {
  const auto dim = GetParam();
  auto points = Points(dim);
  auto at = points.Point(2, 0);
  auto law = SteeredLaw(dim);
  const auto e = Tensor(dim, 0.1, 1.0), start = Tensor(dim, 0.06, 2.9);
  const auto h = 0.9;

  auto alpha = Vector();
  auto dalpha_de = DenseMatrix();
  const auto iterations =
      SolveStage(law, *at.T, at.ip, e, start, h, alpha, &dalpha_de);
  EXPECT_GT(iterations, 1);
  EXPECT_LT(iterations, 10);
  // alpha = a + h A(e, alpha).
  auto rate = Vector(), left = Vector(alpha);
  law.Rate(*at.T, at.ip, e, alpha, rate, nullptr, nullptr);
  left -= start;
  left.Add(-h, rate);
  EXPECT_LT(left.Normlinf(), 1e-15);
  // The stage moved the internal variables, and not as the rate at the
  // start would have.
  auto change = Vector(alpha);
  change -= start;
  EXPECT_GT(change.Normlinf(), 1e-2);
  law.Rate(*at.T, at.ip, e, start, rate, nullptr, nullptr);
  change.Add(-h, rate);
  EXPECT_GT(change.Normlinf(), 1e-3);

  const auto by_differences =
      Differences(e, law.NumInternal(), [&](const Vector& x, Vector& a) {
        ASSERT_GE(SolveStage(law, *at.T, at.ip, x, start, h, a), 0);
      });
  EXPECT_LT(Distance(by_differences, dalpha_de), 1e-8);
}

TEST_P(InternalVariableLawTest, TheMaxwellStageInClosedForm) {
  const auto dim = GetParam();
  auto points = Points(dim);
  auto at = points.Point(3, 1);
  auto maxwell = Maxwell(dim);
  auto& law = maxwell.law;
  const auto ns = law.StrainSize();
  const auto e = Tensor(dim, 0.1, 1.0);
  const auto start = MaxwellState(dim, 0.06, 2.9);
  const auto h = 0.9;

  auto closed = Vector(), newton = Vector();
  auto closed_de = DenseMatrix(), newton_de = DenseMatrix();
  EXPECT_EQ(SolveStage(law, *at.T, at.ip, e, start, h, closed, &closed_de), 0);
  const auto iterations = SolveStage(law, *at.T, at.ip, e, start, h, newton,
                                     &newton_de, {}, false);
  // The rate is linear: one correction, and a second that is rounding.
  EXPECT_EQ(iterations, 2);
  newton -= closed;
  EXPECT_LT(newton.Normlinf(), 1e-15);
  EXPECT_LT(Distance(newton_de, closed_de), 1e-14);
  // The branch in shear keeps its viscous strain trace-free.
  auto trace = real_t{0};
  for (auto j = 0; j < dim; j++) {
    trace += closed[ns + SymmetricTensorBasis::Index(dim, j, j)];
  }
  EXPECT_LT(std::abs(trace), 1e-16);

  // The stage is the quadratic law with the tensor
  // C_inf + sum C_k / (1 + h_k) and the stress
  // T_0 - sum C_k a_k / (1 + h_k) at zero strain.
  auto C = DenseMatrix(), C1 = DenseMatrix(), P = DenseMatrix();
  auto T0 = DenseMatrix();
  maxwell.C.Eval(C, *at.T, at.ip);
  maxwell.C1.Eval(C1, *at.T, at.ip);
  SymmetricTensorBasis::DeviatoricProjector(dim, P);
  P *= 2.0 * maxwell.mu2.Eval(*at.T, at.ip);
  const auto h1 = h / maxwell.tau1.Eval(*at.T, at.ip);
  const auto h2 = h / maxwell.tau2.Eval(*at.T, at.ip);
  auto effective = DenseMatrix(C);
  effective.Add(1.0 / (1.0 + h1), C1);
  effective.Add(1.0 / (1.0 + h2), P);
  auto expected = Vector(), a1 = Vector(ns), a2 = Vector(ns), term = Vector(ns);
  maxwell.T0.Eval(T0, *at.T, at.ip);
  MatrixToMandel(T0, expected);
  for (auto i = 0; i < ns; i++) {
    a1[i] = start[i];
    a2[i] = start[ns + i];
  }
  C1.Mult(a1, term);
  expected.Add(-1.0 / (1.0 + h1), term);
  P.Mult(a2, term);
  expected.Add(-1.0 / (1.0 + h2), term);
  effective.Mult(e, term);
  expected += term;

  auto field = QuadratureFunction(&points.space, law.NumInternal());
  for (auto i = 0; i < field.Size(); i++) {
    field[i] = 0.01 * std::sin(0.37 * i);
  }
  auto here = Vector();
  field.GetValues(at.T->ElementNo, at.ip.index, here);
  here = start;
  auto stage = StageLaw(law, field, h);
  EXPECT_TRUE(stage.SymmetricTangent());
  auto S = Vector();
  auto tangent = DenseMatrix();
  stage.Evaluate(*at.T, at.ip, e, &S, &tangent);
  S -= expected;
  EXPECT_LT(S.Normlinf(), 1e-14);
  EXPECT_LT(Distance(tangent, effective), 1e-14);
}

TEST_P(InternalVariableLawTest, AStageAsALaw) {
  const auto dim = GetParam();
  auto points = Points(dim);
  auto maxwell = Maxwell(dim);
  auto steered = SteeredLaw(dim);
  const auto e = Tensor(dim, 0.1, 1.0);
  const auto h = 0.9;
  struct Case {
    InternalVariableLaw* law;
    bool symmetric;
  };
  for (const auto& c : {Case{&maxwell.law, true}, Case{&steered, false}}) {
    auto& law = *c.law;
    const auto ns = law.StrainSize();
    auto field = QuadratureFunction(&points.space, law.NumInternal());
    for (auto i = 0; i < field.Size(); i++) {
      field[i] = 0.06 * std::sin(0.37 * i + 0.2);
    }
    auto stage = StageLaw(law, field, h);
    EXPECT_EQ(stage.SymmetricTangent(), c.symmetric);
    for (const auto element : {0, points.mesh.GetNE() - 1}) {
      for (const auto q : {0, 3}) {
        auto at = points.Point(element, q);
        auto S = Vector(), alpha = Vector(), start = Vector();
        auto tangent = DenseMatrix();
        stage.Evaluate(*at.T, at.ip, e, &S, &tangent);
        const auto by_differences =
            Differences(e, ns, [&](const Vector& x, Vector& s) {
              stage.Evaluate(*at.T, at.ip, x, &s, nullptr);
            });
        EXPECT_LT(Distance(by_differences, tangent), 1e-8);
        auto transposed = DenseMatrix(tangent);
        transposed.Transpose();
        if (c.symmetric) {
          EXPECT_LT(Distance(transposed, tangent), 1e-14);
        } else {
          EXPECT_GT(Distance(transposed, tangent), 1e-3);
        }
        // The stress is the law's at the stage's internal variables,
        // which solve the stage from the field's values at the point.
        stage.InternalVariables(*at.T, at.ip, e, alpha);
        auto direct = Vector(), rate = Vector();
        law.Energy(*at.T, at.ip, e, alpha, &direct, nullptr, nullptr, nullptr);
        direct -= S;
        EXPECT_LT(direct.Normlinf(), 1e-15);
        field.GetValues(element, q, start);
        law.Rate(*at.T, at.ip, e, alpha, rate, nullptr, nullptr);
        alpha -= start;
        alpha.Add(-h, rate);
        EXPECT_LT(alpha.Normlinf(), 1e-15);
      }
    }
  }
}

// Stages in sequence, each from the last one's internal variables, under
// a strain e_0 sin t: backward Euler, of first order. The Maxwell law's
// branch with a full tensor has the closed form
//   E^v = e_0 (sin t - tau cos t + tau exp(-t / tau)) / (1 + tau^2);
// the other law is held to a fine integration of its rate.
TEST_P(InternalVariableLawTest, StagesInSequenceAreBackwardEuler) {
  const auto dim = GetParam();
  auto points = Points(dim);
  auto at = points.Point(1, 1);
  const auto e0 = Tensor(dim, 0.1, 1.0);
  const auto end = 2.0;
  auto strain = [&](real_t t) {
    auto e = Vector(e0);
    e *= std::sin(t);
    return e;
  };
  auto march = [&](InternalVariableLaw& law, int steps) {
    auto alpha = Vector(), next = Vector();
    law.ReferenceState(*at.T, at.ip, alpha);
    const auto dt = end / steps;
    for (auto k = 1; k <= steps; k++) {
      EXPECT_GE(SolveStage(law, *at.T, at.ip, strain(k * dt), alpha, dt, next),
                0);
      alpha = next;
    }
    return alpha;
  };

  auto maxwell = Maxwell(dim);
  const auto ns = maxwell.law.StrainSize();
  const auto tau = maxwell.tau1.Eval(*at.T, at.ip);
  const auto exact = (std::sin(end) - tau * std::cos(end) +
                      tau * std::exp(-end / tau)) /
                     (1.0 + tau * tau);
  auto maxwell_error = [&](int steps) {
    const auto alpha = march(maxwell.law, steps);
    auto worst = real_t{0};
    for (auto i = 0; i < ns; i++) {
      worst = std::max(worst, std::abs(alpha[i] - exact * e0[i]));
    }
    return worst;
  };
  const auto coarse = maxwell_error(40), fine = maxwell_error(80);
  EXPECT_NEAR(coarse / fine, 2.0, 0.1);
  EXPECT_LT(fine, 1e-3);

  // The other law: the classical Runge-Kutta scheme on its rate, with
  // steps a hundredth of the finest stage's.
  auto steered = SteeredLaw(dim);
  auto reference = Vector();
  steered.ReferenceState(*at.T, at.ip, reference);
  {
    const auto n = 16000;
    const auto dt = end / n;
    auto k1 = Vector(), k2 = Vector(), k3 = Vector(), k4 = Vector();
    auto x = Vector(reference.Size());
    auto rate = [&](real_t t, const Vector& a, Vector& k) {
      steered.Rate(*at.T, at.ip, strain(t), a, k, nullptr, nullptr);
    };
    for (auto i = 0; i < n; i++) {
      const auto t = i * dt;
      rate(t, reference, k1);
      add(reference, 0.5 * dt, k1, x);
      rate(t + 0.5 * dt, x, k2);
      add(reference, 0.5 * dt, k2, x);
      rate(t + 0.5 * dt, x, k3);
      add(reference, dt, k3, x);
      rate(t + dt, x, k4);
      reference.Add(dt / 6.0, k1);
      reference.Add(dt / 3.0, k2);
      reference.Add(dt / 3.0, k3);
      reference.Add(dt / 6.0, k4);
    }
  }
  auto steered_error = [&](int steps) {
    auto alpha = march(steered, steps);
    alpha -= reference;
    return alpha.Normlinf();
  };
  const auto steered_coarse = steered_error(80), steered_fine = steered_error(160);
  EXPECT_NEAR(steered_coarse / steered_fine, 2.0, 0.1);
  EXPECT_GT(reference.Normlinf(), 1e-2);
}

TEST_P(InternalVariableLawTest, TheMaxwellLawDissipates) {
  const auto dim = GetParam();
  auto points = Points(dim);
  auto maxwell = Maxwell(dim);
  for (auto k = 0; k < 6; k++) {
    auto at = points.Point(k % points.mesh.GetNE(), k % 3);
    const auto e = Tensor(dim, 0.1, 1.0 + k);
    const auto alpha = MaxwellState(dim, 0.08, 0.3 + 1.7 * k);
    auto dW_dalpha = Vector(), rate = Vector();
    maxwell.law.Energy(*at.T, at.ip, e, alpha, nullptr, nullptr, nullptr,
                       &dW_dalpha);
    maxwell.law.Rate(*at.T, at.ip, e, alpha, rate, nullptr, nullptr);
    // The force conjugate to the internal variables, on their rate.
    EXPECT_GT(-(dW_dalpha * rate), 0.0);
  }
}

// The Maxwell law with relaxation times that fall with the stress
// (PowerLawMaxwellLaw).
//
// - Its derivatives by differences, with the equilibrium stress in the
//   norm and without; the reference at rest; with no power law set, or
//   with gamma zero, the Maxwell law.
// - The norm is that of the Cauchy stress's deviator: computed here from
//   a deformation gradient, T = F S F^T / J, with nothing of the law's
//   own formula in material quantities.
// - At small strain about a hydrostatic equilibrium: with the
//   equilibrium stress in, 2 (mu - p_0) |dev E|, the stress of the shear
//   modulus of small motions; without it 2 mu |dev E|, mu the unrelaxed
//   shear modulus of the law's tensors.
// - A stage: Newton's method, the tangent by differences and not
//   symmetric; stages in sequence of first order against a fine
//   integration.
TEST_P(InternalVariableLawTest, ThePowerLawsDerivatives) {
  const auto dim = GetParam();
  auto points = Points(dim);
  auto at = points.Point(1, 2);
  const auto e = Tensor(dim, 0.1, 1.0);
  const auto alpha = MaxwellState(dim, 0.07, 2.2);
  auto power = PowerLaw(dim);
  for (const auto in_norm : {true, false}) {
    power.law.SetEquilibriumStressInNorm(in_norm);
    CheckDerivatives(power.law, at, e, alpha);
  }
  EXPECT_FALSE(power.law.SymmetricStage());
  // At rest in the reference.
  auto alpha0 = Vector(), rate = Vector(), no_strain = Vector(e.Size());
  no_strain = 0.0;
  power.law.ReferenceState(*at.T, at.ip, alpha0);
  power.law.Rate(*at.T, at.ip, no_strain, alpha0, rate, nullptr, nullptr);
  EXPECT_EQ(rate.Normlinf(), 0.0);

  // The rates are the Maxwell law's times 1 + gamma (s / 2 mu_0)^(n-1),
  // branch by branch.
  const auto ns = power.law.StrainSize();
  auto maxwell_rate = Vector();
  power.law.SetEquilibriumStressInNorm(true);
  power.law.Rate(*at.T, at.ip, e, alpha, rate, nullptr, nullptr);
  power.body.law.Rate(*at.T, at.ip, e, alpha, maxwell_rate, nullptr, nullptr);
  const auto s = power.law.StressNorm(*at.T, at.ip, e, alpha);
  const real_t factors[2] = {1.0 + 1.0 * std::pow(s / 0.3, 2.0),
                             1.0 + 0.7 * std::pow(s / 0.4, 1.5)};
  EXPECT_GT(factors[0], 1.1);
  for (auto i = 0; i < 2 * ns; i++) {
    EXPECT_NEAR(rate[i], factors[i / ns] * maxwell_rate[i], 1e-14);
  }

  // With no power law the law is the Maxwell law.
  auto plain = PowerLawMaxwellLaw(dim, power.body.C, &power.body.T0);
  plain.AddBranch(power.body.C1, power.body.tau1);
  plain.AddShearBranch(power.body.mu2, power.body.tau2);
  EXPECT_TRUE(plain.SymmetricStage());
  auto closed = Vector();
  EXPECT_EQ(SolveStage(plain, *at.T, at.ip, e, alpha, 0.9, closed), 0);
  plain.Rate(*at.T, at.ip, e, alpha, rate, nullptr, nullptr);
  rate -= maxwell_rate;
  EXPECT_EQ(rate.Normlinf(), 0.0);
}

TEST_P(InternalVariableLawTest, ThePowerLawsNormIsTheCauchyDeviators) {
  const auto dim = GetParam();
  auto points = Points(dim);
  auto at = points.Point(2, 1);
  auto power = PowerLaw(dim);
  const auto alpha = MaxwellState(dim, 0.07, 2.2);
  // A deformation gradient, not symmetric, and its Green strain.
  auto F = DenseMatrix(dim);
  for (auto i = 0; i < dim; i++) {
    for (auto j = 0; j < dim; j++) {
      F(i, j) = (i == j ? 1.0 : 0.0) + 0.15 * std::cos(1.0 + i + 2.0 * j);
    }
  }
  auto e = Vector(), stress = Vector(), t0 = Vector();
  GreenStrain(F, e);
  auto T0 = DenseMatrix();
  power.body.T0.Eval(T0, *at.T, at.ip);
  MatrixToMandel(T0, t0);
  for (const auto in_norm : {true, false}) {
    power.law.SetEquilibriumStressInNorm(in_norm);
    power.law.Energy(*at.T, at.ip, e, alpha, &stress, nullptr, nullptr,
                     nullptr);
    if (!in_norm) {
      stress -= t0;
    }
    auto S = DenseMatrix(), FS = DenseMatrix(dim), cauchy = DenseMatrix(dim);
    MandelToMatrix(dim, stress, S);
    Mult(F, S, FS);
    MultABt(FS, F, cauchy);
    cauchy *= 1.0 / F.Det();
    auto trace = real_t{0}, square = real_t{0};
    for (auto i = 0; i < dim; i++) {
      trace += cauchy(i, i);
    }
    for (auto i = 0; i < dim; i++) {
      for (auto j = 0; j < dim; j++) {
        const auto deviator = cauchy(i, j) - (i == j ? trace / dim : 0.0);
        square += deviator * deviator;
      }
    }
    EXPECT_NEAR(power.law.StressNorm(*at.T, at.ip, e, alpha),
                std::sqrt(square), 1e-14);
    EXPECT_GT(square, 1e-4);
  }

  // At small strain from the reference state.
  auto alpha0 = Vector();
  power.law.ReferenceState(*at.T, at.ip, alpha0);
  auto small = Tensor(dim, 1e-6, 1.0);
  auto P = DenseMatrix();
  auto deviator = Vector(small.Size());
  SymmetricTensorBasis::DeviatoricProjector(dim, P);
  P.Mult(small, deviator);
  const auto mu = power.body.mu.Eval(*at.T, at.ip) +
                  power.body.mu1.Eval(*at.T, at.ip) +
                  power.body.mu2.Eval(*at.T, at.ip);
  const auto pressure = -T0(0, 0);
  ASSERT_GT(pressure, 0.01);
  power.law.SetEquilibriumStressInNorm(true);
  EXPECT_NEAR(power.law.StressNorm(*at.T, at.ip, small, alpha0) /
                  (2.0 * (mu - pressure) * deviator.Norml2()),
              1.0, 1e-4);
  power.law.SetEquilibriumStressInNorm(false);
  EXPECT_NEAR(power.law.StressNorm(*at.T, at.ip, small, alpha0) /
                  (2.0 * mu * deviator.Norml2()),
              1.0, 1e-4);
}

TEST_P(InternalVariableLawTest, AStageOfThePowerLaw) {
  const auto dim = GetParam();
  auto points = Points(dim);
  auto at = points.Point(2, 0);
  auto power = PowerLaw(dim);
  auto& law = power.law;
  const auto ns = law.StrainSize();
  const auto e = Tensor(dim, 0.1, 1.0);
  const auto start = MaxwellState(dim, 0.06, 2.9);
  const auto h = 0.9;

  auto alpha = Vector();
  auto dalpha_de = DenseMatrix();
  const auto iterations =
      SolveStage(law, *at.T, at.ip, e, start, h, alpha, &dalpha_de);
  EXPECT_GT(iterations, 2);
  EXPECT_LT(iterations, 12);
  auto rate = Vector(), left = Vector(alpha);
  law.Rate(*at.T, at.ip, e, alpha, rate, nullptr, nullptr);
  left -= start;
  left.Add(-h, rate);
  EXPECT_LT(left.Normlinf(), 1e-15);
  const auto by_differences =
      Differences(e, law.NumInternal(), [&](const Vector& x, Vector& a) {
        ASSERT_GE(SolveStage(law, *at.T, at.ip, x, start, h, a), 0);
      });
  EXPECT_LT(Distance(by_differences, dalpha_de), 1e-8);

  // As a law: the tangent by differences, and not symmetric.
  auto field = QuadratureFunction(&points.space, law.NumInternal());
  field = 0.0;
  auto here = Vector();
  field.GetValues(at.T->ElementNo, at.ip.index, here);
  here = start;
  auto stage = StageLaw(law, field, h);
  EXPECT_FALSE(stage.SymmetricTangent());
  auto S = Vector();
  auto tangent = DenseMatrix();
  stage.Evaluate(*at.T, at.ip, e, &S, &tangent);
  const auto tangent_by_differences =
      Differences(e, ns, [&](const Vector& x, Vector& s) {
        stage.Evaluate(*at.T, at.ip, x, &s, nullptr);
      });
  EXPECT_LT(Distance(tangent_by_differences, tangent), 1e-8);
  auto transposed = DenseMatrix(tangent);
  transposed.Transpose();
  EXPECT_GT(Distance(transposed, tangent), 1e-4);

  // Stages in sequence under a strain e_0 sin t, against the classical
  // Runge-Kutta scheme on the rate with fine steps: first order.
  const auto end = 2.0;
  auto strain = [&](real_t t) {
    auto x = Vector(e);
    x *= std::sin(t);
    return x;
  };
  auto reference = Vector();
  law.ReferenceState(*at.T, at.ip, reference);
  {
    const auto n = 16000;
    const auto dt = end / n;
    auto k1 = Vector(), k2 = Vector(), k3 = Vector(), k4 = Vector();
    auto x = Vector(reference.Size());
    auto rate_at = [&](real_t t, const Vector& a, Vector& k) {
      law.Rate(*at.T, at.ip, strain(t), a, k, nullptr, nullptr);
    };
    for (auto i = 0; i < n; i++) {
      const auto t = i * dt;
      rate_at(t, reference, k1);
      add(reference, 0.5 * dt, k1, x);
      rate_at(t + 0.5 * dt, x, k2);
      add(reference, 0.5 * dt, k2, x);
      rate_at(t + 0.5 * dt, x, k3);
      add(reference, dt, k3, x);
      rate_at(t + dt, x, k4);
      reference.Add(dt / 6.0, k1);
      reference.Add(dt / 3.0, k2);
      reference.Add(dt / 3.0, k3);
      reference.Add(dt / 6.0, k4);
    }
  }
  auto error = [&](int steps) {
    auto state = Vector(), next = Vector();
    law.ReferenceState(*at.T, at.ip, state);
    const auto dt = end / steps;
    for (auto k = 1; k <= steps; k++) {
      EXPECT_GE(SolveStage(law, *at.T, at.ip, strain(k * dt), state, dt, next),
                0);
      state = next;
    }
    state -= reference;
    return state.Normlinf();
  };
  EXPECT_NEAR(error(80) / error(160), 2.0, 0.1);
  EXPECT_GT(reference.Normlinf(), 1e-2);
}

INSTANTIATE_TEST_SUITE_P(Dims, InternalVariableLawTest, testing::Values(2, 3));

// The floor of rounding in a stage's solve. About an equilibrium stress
// of order one, at a strain of a few parts in a thousand, the power
// law's rate carries the rounding of the stress's norm, and Newton's
// corrections stop falling at some parts in 1e16 of the stress: above
// the tolerance on the internal variables for some pressures and not
// for others. The solve stops there, and the stage's equations are met
// to that rounding.
// ---------------------------------------------------------------------------
// A law at every point at once.

namespace {

// A field of symmetric tensors at the points, another at each point.
QuadratureFunction TensorField(Points& points, int dim, real_t size,
                               real_t phase) {
  auto field =
      QuadratureFunction(&points.space, SymmetricTensorBasis::Size(dim));
  auto at = Vector();
  auto point = 0;
  for (auto element = 0; element < points.mesh.GetNE(); element++) {
    const auto n = points.space.GetIntRule(element).GetNPoints();
    for (auto q = 0; q < n; q++, point++) {
      // (Copied: assigning the temporary would move its data in and
      // leave the field's untouched.)
      const auto value = Tensor(dim, size, phase + 0.37 * point);
      field.GetValues(element, q, at);
      at.Set(1.0, value);
    }
  }
  return field;
}

// Internal variables of the Maxwell law of the tests at the points.
QuadratureFunction MaxwellField(Points& points, int dim, real_t size) {
  const auto ns = SymmetricTensorBasis::Size(dim);
  auto field = QuadratureFunction(&points.space, 2 * ns);
  auto at = Vector();
  auto point = 0;
  for (auto element = 0; element < points.mesh.GetNE(); element++) {
    const auto n = points.space.GetIntRule(element).GetNPoints();
    for (auto q = 0; q < n; q++, point++) {
      const auto value = MaxwellState(dim, size, 0.9 + 0.53 * point);
      field.GetValues(element, q, at);
      at.Set(1.0, value);
    }
  }
  return field;
}

// A mapping of the body that is not affine.
CallableDiffeomorphism Bent(int dim) {
  return CallableDiffeomorphism(
      dim,
      [](const Vector& x, Vector& y) {
        y = x;
        y[0] += 0.1 * x[0] * x[1];
        y[1] += 0.05 * x[0] * x[0];
      },
      [](const Vector& x, DenseMatrix& F) {
        F = 0.0;
        for (auto i = 0; i < F.Height(); i++) {
          F(i, i) = 1.0;
        }
        F(0, 0) += 0.1 * x[1];
        F(0, 1) += 0.1 * x[0];
        F(1, 0) += 0.1 * x[0];
      });
}

// The fields of a law in the strain alone against the law at each point.
void CheckAtPoints(MaterialLaw& law, Points& points,
                   const QuadratureFunction& strain) {
  const auto ns = law.StrainSize();
  auto energy = QuadratureFunction(), stress = QuadratureFunction();
  auto tangent = QuadratureFunction(), alone = QuadratureFunction();
  EXPECT_EQ(law.EvaluateAtPoints(strain, &energy, &stress, &tangent), 0);
  // The stress asked for alone is the same stress.
  EXPECT_EQ(law.EvaluateAtPoints(strain, nullptr, &alone, nullptr), 0);
  ASSERT_EQ(energy.Size(), points.space.GetSize());
  ASSERT_EQ(stress.Size(), ns * points.space.GetSize());
  ASSERT_EQ(tangent.Size(), ns * ns * points.space.GetSize());
  ASSERT_EQ(alone.Size(), stress.Size());
  auto e = Vector(), S = Vector();
  auto D = DenseMatrix();
  auto point = 0;
  for (auto element = 0; element < points.mesh.GetNE(); element++) {
    const auto n = points.space.GetIntRule(element).GetNPoints();
    for (auto q = 0; q < n; q++, point++) {
      auto at = points.Point(element, q);
      strain.GetValues(element, q, e);
      const auto W = law.Evaluate(*at.T, at.ip, e, &S, &D);
      EXPECT_DOUBLE_EQ(energy[point], W);
      for (auto i = 0; i < ns; i++) {
        EXPECT_DOUBLE_EQ(stress[point * ns + i], S[i]);
        EXPECT_DOUBLE_EQ(alone[point * ns + i], S[i]);
        for (auto j = 0; j < ns; j++) {
          EXPECT_DOUBLE_EQ(tangent[(point * ns + j) * ns + i], D(i, j));
        }
      }
    }
  }
}

// The stage of a law with internal variables at every point: against
// SolveStage() and the stage as a law at each point, and through
// StageLaw's fields; the rate and the reference state likewise.
void CheckStageAtPoints(InternalVariableLaw& law, Points& points,
                        const QuadratureFunction& strain,
                        const QuadratureFunction& start, real_t h) {
  const auto ns = law.StrainSize(), n = law.NumInternal();
  auto alpha = QuadratureFunction(), energy = QuadratureFunction();
  auto stress = QuadratureFunction(), tangent = QuadratureFunction();
  EXPECT_EQ(law.StageAtPoints(strain, start, h, StageOptions(), alpha, &energy,
                              &stress, &tangent),
            0);
  auto only = QuadratureFunction();
  EXPECT_EQ(law.StageAtPoints(strain, start, h, StageOptions(), only, nullptr,
                              nullptr, nullptr),
            0);
  auto stage = StageLaw(law, start, h);
  auto stage_energy = QuadratureFunction(), stage_stress = QuadratureFunction();
  auto stage_tangent = QuadratureFunction();
  EXPECT_EQ(stage.EvaluateAtPoints(strain, &stage_energy, &stage_stress,
                                   &stage_tangent),
            0);
  auto rate = QuadratureFunction(), reference = QuadratureFunction();
  law.RateAtPoints(strain, alpha, rate);
  reference.SetSpace(&points.space, n);
  law.ReferenceStateAtPoints(reference);
  ASSERT_EQ(alpha.Size(), n * points.space.GetSize());
  ASSERT_EQ(stage.LastInternalVariables().Size(), alpha.Size());
  ASSERT_EQ(rate.Size(), alpha.Size());

  auto e = Vector(), a = Vector(), found = Vector(), S = Vector();
  auto r = Vector(), at_rest = Vector();
  auto D = DenseMatrix();
  auto point = 0;
  for (auto element = 0; element < points.mesh.GetNE(); element++) {
    const auto count = points.space.GetIntRule(element).GetNPoints();
    for (auto q = 0; q < count; q++, point++) {
      auto at = points.Point(element, q);
      strain.GetValues(element, q, e);
      start.GetValues(element, q, a);
      ASSERT_GE(SolveStage(law, *at.T, at.ip, e, a, h, found), 0);
      const auto W = stage.Evaluate(*at.T, at.ip, e, &S, &D);
      law.Rate(*at.T, at.ip, e, found, r, nullptr, nullptr);
      law.ReferenceState(*at.T, at.ip, at_rest);
      EXPECT_DOUBLE_EQ(energy[point], W);
      EXPECT_DOUBLE_EQ(stage_energy[point], W);
      for (auto i = 0; i < n; i++) {
        EXPECT_DOUBLE_EQ(alpha[point * n + i], found[i]);
        EXPECT_DOUBLE_EQ(only[point * n + i], found[i]);
        EXPECT_DOUBLE_EQ(stage.LastInternalVariables()[point * n + i],
                         found[i]);
        EXPECT_DOUBLE_EQ(rate[point * n + i], r[i]);
        EXPECT_DOUBLE_EQ(reference[point * n + i], at_rest[i]);
      }
      for (auto i = 0; i < ns; i++) {
        EXPECT_DOUBLE_EQ(stress[point * ns + i], S[i]);
        EXPECT_DOUBLE_EQ(stage_stress[point * ns + i], S[i]);
        for (auto j = 0; j < ns; j++) {
          EXPECT_DOUBLE_EQ(tangent[(point * ns + j) * ns + i], D(i, j));
          EXPECT_DOUBLE_EQ(stage_tangent[(point * ns + j) * ns + i], D(i, j));
        }
      }
    }
  }
}

}  // namespace

TEST_P(InternalVariableLawTest, ALawAtEveryPointIsTheLawAtEachPoint) {
  const auto dim = GetParam();
  auto points = Points(dim);
  auto material = Material(dim);
  auto skewed = SkewedLaw(material.cubic, 0.2);
  const auto strain = TensorField(points, dim, 0.05, 0.4);
  // The strains are of the size asked for at every point.
  for (auto point = 0; point < points.space.GetSize(); point++) {
    auto largest = real_t{0};
    for (auto i = 0; i < strain.GetVDim(); i++) {
      largest =
          std::max(largest, std::abs(strain[point * strain.GetVDim() + i]));
    }
    ASSERT_GT(largest, 0.005);
  }
  CheckAtPoints(material.quadratic, points, strain);
  CheckAtPoints(material.cubic, points, strain);
  CheckAtPoints(skewed, points, strain);
  // About an equilibrium that is a mapping of the mesh: the inner law
  // one in the strain, and one that is a stage.
  auto bent = Bent(dim);
  auto mapped = MappedMaterialLaw(material.cubic, bent);
  CheckAtPoints(mapped, points, strain);
  auto maxwell = Maxwell(dim);
  const auto start = MaxwellField(points, dim, 0.03);
  auto stage = StageLaw(maxwell.law, start, 0.6);
  auto mapped_stage = MappedMaterialLaw(stage, bent);
  CheckAtPoints(mapped_stage, points, strain);
}

TEST_P(InternalVariableLawTest, AStageAtEveryPointIsTheStageAtEachPoint) {
  const auto dim = GetParam();
  auto points = Points(dim);
  const auto strain = TensorField(points, dim, 0.02, 0.4);
  auto maxwell = Maxwell(dim);
  auto power = PowerLaw(dim);
  auto steered = SteeredLaw(dim);
  const auto maxwell_start = MaxwellField(points, dim, 0.03);
  CheckStageAtPoints(maxwell.law, points, strain, maxwell_start, 0.6);
  CheckStageAtPoints(power.law, points, strain, maxwell_start, 0.6);
  const auto steered_start = TensorField(points, dim, 0.03, 1.9);
  CheckStageAtPoints(steered, points, strain, steered_start, 0.6);
}

// The Maxwell law's own stage at all the points (its closed form on
// arrays, its coefficients sampled at the points) against the default's
// loop over the points; against the stage by Newton's method at each
// point, to that method's tolerance; and for the law with power laws to
// set, the same where none is set.
TEST_P(InternalVariableLawTest, TheMaxwellLawsOwnStageAtThePoints) {
  const auto dim = GetParam();
  auto points = Points(dim);
  auto maxwell = Maxwell(dim);
  const auto strain = TensorField(points, dim, 0.02, 0.4);
  const auto start = MaxwellField(points, dim, 0.03);
  const auto h = 0.6;
  struct Fields {
    QuadratureFunction alpha, energy, stress, tangent;
  };
  Fields own, by_default, newton, unset;
  EXPECT_EQ(
      maxwell.law.StageAtPoints(strain, start, h, StageOptions(), own.alpha,
                                &own.energy, &own.stress, &own.tangent),
      0);
  EXPECT_EQ(maxwell.law.InternalVariableLaw::StageAtPoints(
                strain, start, h, StageOptions(), by_default.alpha,
                &by_default.energy, &by_default.stress, &by_default.tangent),
            0);
  EXPECT_EQ(maxwell.law.StageAtPoints(strain, start, h, StageOptions(),
                                      newton.alpha, &newton.energy,
                                      &newton.stress, &newton.tangent, false),
            0);
  // The same body with power laws to set, and none set.
  auto plain = PowerLawMaxwellLaw(dim, maxwell.C, &maxwell.T0);
  plain.AddBranch(maxwell.C1, maxwell.tau1);
  plain.AddShearBranch(maxwell.mu2, maxwell.tau2);
  EXPECT_EQ(plain.StageAtPoints(strain, start, h, StageOptions(), unset.alpha,
                                &unset.energy, &unset.stress, &unset.tangent),
            0);
  const auto apart = [](const Vector& a, const Vector& b) {
    EXPECT_EQ(a.Size(), b.Size());
    auto d = Vector(a);
    d -= b;
    return d.Normlinf();
  };
  ASSERT_GT(own.alpha.Normlinf(), 0.01);
  ASSERT_GT(own.tangent.Normlinf(), 0.1);
  for (const auto* other : {&by_default, &unset}) {
    EXPECT_LT(apart(own.alpha, other->alpha), 1e-15);
    EXPECT_LT(apart(own.energy, other->energy), 1e-15);
    EXPECT_LT(apart(own.stress, other->stress), 1e-14);
    EXPECT_LT(apart(own.tangent, other->tangent), 1e-14);
  }
  EXPECT_LT(apart(own.alpha, newton.alpha), 1e-13);
  EXPECT_LT(apart(own.stress, newton.stress), 1e-12);
  EXPECT_LT(apart(own.tangent, newton.tangent), 1e-12);
  // The internal variables alone.
  auto alone = QuadratureFunction();
  EXPECT_EQ(maxwell.law.StageAtPoints(strain, start, h, StageOptions(), alone,
                                      nullptr, nullptr, nullptr),
            0);
  EXPECT_LT(apart(alone, own.alpha), 1e-15);
}

// A stage that does not converge at a point: counted, the internal
// variables left at the start there, and nothing aborts.
TEST(InternalVariableLawAtPoints, AStageThatFailsIsCounted) {
  const auto dim = 2;
  auto points = Points(dim);
  auto power = PowerLaw(dim);
  const auto strain = TensorField(points, dim, 0.02, 0.4);
  const auto start = MaxwellField(points, dim, 0.03);
  auto options = StageOptions();
  options.max_iterations = 1;
  const auto n = power.law.NumInternal();
  // At each point.
  auto failed = std::vector<bool>();
  auto e = Vector(), a = Vector(), found = Vector();
  for (auto element = 0; element < points.mesh.GetNE(); element++) {
    const auto count = points.space.GetIntRule(element).GetNPoints();
    for (auto q = 0; q < count; q++) {
      auto at = points.Point(element, q);
      strain.GetValues(element, q, e);
      start.GetValues(element, q, a);
      failed.push_back(SolveStage(power.law, *at.T, at.ip, e, a, 0.6, found,
                                  nullptr, options) < 0);
    }
  }
  const auto expected =
      static_cast<int>(std::count(failed.begin(), failed.end(), true));
  ASSERT_GT(expected, 0);
  auto alpha = QuadratureFunction(), stress = QuadratureFunction();
  auto tangent = QuadratureFunction();
  EXPECT_EQ(power.law.StageAtPoints(strain, start, 0.6, options, alpha, nullptr,
                                    &stress, &tangent),
            expected);
  for (auto point = 0u; point < failed.size(); point++) {
    if (failed[point]) {
      for (auto i = 0; i < n; i++) {
        EXPECT_EQ(alpha[point * n + i], start[point * n + i]);
      }
    }
  }
  for (auto i = 0; i < stress.Size(); i++) {
    EXPECT_TRUE(std::isfinite(stress[i]));
  }
  for (auto i = 0; i < tangent.Size(); i++) {
    EXPECT_TRUE(std::isfinite(tangent[i]));
  }
  // As a law: the count comes back where the stage at a point aborts.
  auto stage = StageLaw(power.law, start, 0.6);
  stage.Options() = options;
  EXPECT_EQ(stage.EvaluateAtPoints(strain, nullptr, &stress, nullptr),
            expected);
}

namespace {

// A law whose rate carries a noise that does not fall, of one size and
// a sign that turns at each evaluation: the solution of its stage is
// known to the noise and no better, and the corrections of Newton's
// method go on at the noise's size. One internal variable, following
// the strain's first component.
class NoisyLaw : public InternalVariableLaw {
 public:
  NoisyLaw(int dim, real_t noise)
      : InternalVariableLaw(dim, 1), noise_(noise) {}
  void ReferenceState(ElementTransformation&, const IntegrationPoint&,
                      Vector& alpha) override {
    alpha.SetSize(1);
    alpha = 0.0;
  }
  real_t Energy(ElementTransformation&, const IntegrationPoint&,
                const Vector& e, const Vector&, Vector* S, DenseMatrix* dS_de,
                DenseMatrix* dS_dalpha, Vector* dW_dalpha) override {
    const auto ns = StrainSize();
    if (S) {
      *S = e;
    }
    if (dS_de) {
      dS_de->SetSize(ns);
      *dS_de = 0.0;
      for (auto i = 0; i < ns; i++) {
        (*dS_de)(i, i) = 1.0;
      }
    }
    if (dS_dalpha) {
      dS_dalpha->SetSize(ns, 1);
      *dS_dalpha = 0.0;
    }
    if (dW_dalpha) {
      dW_dalpha->SetSize(1);
      *dW_dalpha = 0.0;
    }
    return 0.5 * (e * e);
  }
  void Rate(ElementTransformation&, const IntegrationPoint&, const Vector& e,
            const Vector& alpha, Vector& rate, DenseMatrix* drate_de,
            DenseMatrix* drate_dalpha) override {
    const auto tau = 0.8;
    rate.SetSize(1);
    rate[0] = (e[0] - alpha[0]) / tau + (calls_++ % 2 ? noise_ : -noise_);
    if (drate_de) {
      drate_de->SetSize(1, StrainSize());
      *drate_de = 0.0;
      (*drate_de)(0, 0) = 1.0 / tau;
    }
    if (drate_dalpha) {
      drate_dalpha->SetSize(1);
      (*drate_dalpha)(0, 0) = -1.0 / tau;
    }
  }

 private:
  real_t noise_;
  int calls_ = 0;
};

}  // namespace

// The floor of rounding in a stage's solve (StageOptions::floor_tol): a
// rate with a noise above the tolerance and below the floor's rule
// stops the solve as converged, at the solution to the noise; without
// the rule the solve runs out its iterations.
TEST(InternalVariableLawFloor, AStageStopsAtTheFloorOfRounding) {
  const auto dim = 2;
  auto points = Points(dim);
  auto at = points.Point(0, 0);
  auto law = NoisyLaw(dim, 5e-14);
  const auto e = Tensor(dim, 1e-3, 0.4);
  auto start = Vector(1);
  start = 0.0;
  const auto h = 0.25;
  auto alpha = Vector();
  const auto iterations = SolveStage(law, *at.T, at.ip, e, start, h, alpha);
  ASSERT_GE(iterations, 0);
  EXPECT_LE(iterations, 6);
  // The stage without the noise: alpha = (h / tau) e / (1 + h / tau).
  const auto exact = (h / 0.8) * e[0] / (1.0 + h / 0.8);
  EXPECT_NEAR(alpha[0], exact, 1e-9 * std::abs(exact));
  EXPECT_GT(std::abs(alpha[0] - exact), 1e-12 * std::abs(exact));
  auto strict = StageOptions();
  strict.floor_tol = 0.0;
  EXPECT_LT(SolveStage(law, *at.T, at.ip, e, start, h, alpha, nullptr, strict),
            0);
}

// The power law under an equilibrium stress, at pressures up to half
// the shear modulus: the stage's solve meets its tolerance at every
// one, with the floor's rule off. (The norm of the stress is formed
// with the equilibrium stress apart from the rest; formed from their
// sum it lost digits by the pressure's square, and the solve stalled
// at some pressures.)
TEST(InternalVariableLawPreStress, AStageMeetsItsToleranceAtEveryPressure) {
  const auto dim = 2;
  auto points = Points(dim);
  auto at = points.Point(0, 0);
  auto lambda = ConstantCoefficient(16.0), mu = ConstantCoefficient(8.0);
  auto mu1 = ConstantCoefficient(4.0), tau = ConstantCoefficient(0.8);
  auto gamma = ConstantCoefficient(1.0), n = ConstantCoefficient(3.0);
  auto mu0 = ConstantCoefficient(0.1);
  auto C = IsotropicElasticTensorCoefficient(dim, lambda, mu);
  auto e = Vector({0.00011161985707364153, 0.00030983298782443012,
                   -0.003889882381271248});
  auto start = Vector(3);
  start = 0.0;
  const auto h = 0.25;
  auto beyond_tolerance = 0;
  for (auto k = 0; k <= 2000; k++) {
    auto stress = DenseMatrix(dim);
    stress = 0.0;
    stress(0, 0) = stress(1, 1) = -4.0 * k / 2000;
    auto T0 = MatrixConstantCoefficient(stress);
    auto law = PowerLawMaxwellLaw(dim, C, &T0);
    law.AddShearBranch(mu1, tau);
    law.SetPowerLaw(0, gamma, n, mu0);
    auto alpha = Vector(), rate = Vector();
    const auto iterations = SolveStage(law, *at.T, at.ip, e, start, h, alpha);
    ASSERT_GE(iterations, 0) << "at the pressure " << 4.0 * k / 2000;
    EXPECT_LE(iterations, 8);
    law.Rate(*at.T, at.ip, e, alpha, rate, nullptr, nullptr);
    auto left = Vector(alpha);
    left -= start;
    left.Add(-h, rate);
    EXPECT_LT(left.Normlinf(), 1e-13 * alpha.Normlinf());
    auto strict = StageOptions();
    strict.floor_tol = 0.0;
    if (SolveStage(law, *at.T, at.ip, e, start, h, alpha, nullptr, strict) <
        0) {
      beyond_tolerance++;
    }
  }
  EXPECT_EQ(beyond_tolerance, 0);
}

// The norm of the power law at strains small against the equilibrium
// stress: it is linear in the strain to first order, with the modulus
// of small motions where the equilibrium stress is in the norm (the
// bare shear modulus less the pressure) and the bare one where it is
// not, and it stays so down to strains of 1e-10 of the pressure.
TEST_P(InternalVariableLawTest, ThePowerLawsNormAtSmallStrains) {
  const auto dim = GetParam();
  auto points = Points(dim);
  auto at = points.Point(0, 0);
  const auto pressure = 4.0, shear = 8.0, branch = 4.0;
  auto lambda = ConstantCoefficient(16.0), mu = ConstantCoefficient(shear);
  auto mu1 = ConstantCoefficient(branch), tau = ConstantCoefficient(0.8);
  auto gamma = ConstantCoefficient(1.0), n = ConstantCoefficient(3.0);
  auto mu0 = ConstantCoefficient(0.1);
  auto C = IsotropicElasticTensorCoefficient(dim, lambda, mu);
  auto stress = DenseMatrix(dim);
  stress = 0.0;
  for (auto i = 0; i < dim; i++) {
    stress(i, i) = -pressure;
  }
  auto T0 = MatrixConstantCoefficient(stress);
  auto law = PowerLawMaxwellLaw(dim, C, &T0);
  law.AddShearBranch(mu1, tau);
  law.SetPowerLaw(0, gamma, n, mu0);
  const auto ns = law.StrainSize();
  const auto direction = Tensor(dim, 1.0, 0.4);
  auto alpha = Vector(ns);
  alpha = 0.0;
  // The size of the direction's deviator, as a tensor.
  auto P = DenseMatrix();
  SymmetricTensorBasis::DeviatoricProjector(dim, P);
  auto deviator = Vector(ns);
  P.Mult(direction, deviator);
  const auto size = deviator.Norml2();
  for (const auto in_norm : {true, false}) {
    law.SetEquilibriumStressInNorm(in_norm);
    const auto modulus =
        2.0 * (shear + branch - (in_norm ? pressure : 0.0)) * size;
    for (const auto scale : {1e-4, 1e-6, 1e-8, 1e-10}) {
      auto e = Vector(direction);
      e *= scale;
      const auto s = law.StressNorm(*at.T, at.ip, e, alpha);
      // To first order, the next being of the order of the strain.
      EXPECT_NEAR(s / scale, modulus, 50.0 * scale * modulus + 1e-9 * modulus)
          << "at a strain of " << scale << (in_norm ? ", in the norm" : "");
    }
  }
}

namespace {

void EvaluateOffTheRule() {
  auto points = Points(2);
  auto maxwell = Maxwell(2);
  auto field = QuadratureFunction(&points.space, maxwell.law.NumInternal());
  field = 0.0;
  auto stage = StageLaw(maxwell.law, field, 0.5);
  auto* T = points.mesh.GetElementTransformation(0);
  const auto centre =
      Geometries.GetCenter(points.mesh.GetElementBaseGeometry(0));
  T->SetIntPoint(&centre);
  auto S = Vector();
  stage.Evaluate(*T, centre, Tensor(2, 0.1, 1.0), &S, nullptr);
}

}  // namespace

// The internal variables are at the points of one rule, and a stage is
// evaluated there alone.
TEST(InternalVariableLawDeathTest, AStageOffItsRuleIsRefused) {
  EXPECT_DEATH(EvaluateOffTheRule(), "not one of its rule's");
}
