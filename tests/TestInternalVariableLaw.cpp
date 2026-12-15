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

// The Maxwell law of the tests: coefficients that vary over the body, a
// branch with a full tensor and a branch in shear, about a hydrostatic
// equilibrium stress.
struct Maxwell {
  FunctionCoefficient lambda{[](const Vector& x) { return 1.0 + 0.3 * x[0]; }};
  FunctionCoefficient mu{[](const Vector& x) { return 0.8 + 0.2 * x[1]; }};
  FunctionCoefficient lambda1{[](const Vector& x) { return 0.4 + 0.1 * x[1]; }};
  FunctionCoefficient mu1{[](const Vector& x) { return 0.5 - 0.1 * x[0]; }};
  FunctionCoefficient tau1{[](const Vector& x) { return 0.7 + 0.5 * x[0]; }};
  FunctionCoefficient mu2{[](const Vector& x) { return 0.3 + 0.2 * x[0]; }};
  FunctionCoefficient tau2{[](const Vector& x) { return 2.0 - 0.6 * x[1]; }};
  IsotropicElasticTensorCoefficient C, C1;
  MatrixFunctionCoefficient T0;
  MaxwellLaw law;

  explicit Maxwell(int dim)
      : C(dim, lambda, mu),
        C1(dim, lambda1, mu1),
        T0(dim,
           [dim](const Vector& x, DenseMatrix& S) {
             S.SetSize(dim);
             S = 0.0;
             for (auto j = 0; j < dim; j++) {
               S(j, j) = -Pressure(x);
             }
           }),
        law(dim, C, &T0) {
    law.AddBranch(C1, tau1);
    law.AddShearBranch(mu2, tau2);
  }
};

// A law for the tests: one tensor of internal variables,
//   W = e.C0 e / 2 + (e - a).C1 (e - a) / 2,
//   A = (1 + g e.e + q a.a) (e - a) / tau,
// whose rate is not linear and derives from no potential.
class SteeredLaw : public InternalVariableLaw {
 public:
  explicit SteeredLaw(int dim)
      : InternalVariableLaw(dim, SymmetricTensorBasis::Size(dim)) {
    Isotropic(dim, 1.1, 0.9, C0_);
    Isotropic(dim, 0.5, 0.6, C1_);
  }
  void ReferenceState(ElementTransformation&, const IntegrationPoint&,
                      Vector& alpha) override {
    alpha.SetSize(NumInternal());
    alpha = 0.0;
  }
  real_t Energy(ElementTransformation&, const IntegrationPoint&,
                const Vector& e, const Vector& alpha, Vector* S,
                DenseMatrix* dS_de, DenseMatrix* dS_dalpha,
                Vector* dW_dalpha) override {
    const auto n = NumInternal();
    auto s0 = Vector(n), s1 = Vector(n), d = Vector(n);
    subtract(e, alpha, d);
    C0_.Mult(e, s0);
    C1_.Mult(d, s1);
    if (S) {
      *S = s0;
      *S += s1;
    }
    if (dS_de) {
      *dS_de = C0_;
      *dS_de += C1_;
    }
    if (dS_dalpha) {
      *dS_dalpha = C1_;
      *dS_dalpha *= -1.0;
    }
    if (dW_dalpha) {
      *dW_dalpha = s1;
      *dW_dalpha *= -1.0;
    }
    return 0.5 * (s0 * e) + 0.5 * (s1 * d);
  }
  void Rate(ElementTransformation&, const IntegrationPoint&, const Vector& e,
            const Vector& alpha, Vector& rate, DenseMatrix* drate_de,
            DenseMatrix* drate_dalpha) override {
    const auto n = NumInternal();
    const auto factor = 1.0 + kG * (e * e) + kQ * (alpha * alpha);
    rate.SetSize(n);
    subtract(e, alpha, rate);
    for (auto i = 0; i < n; i++) {
      for (auto j = 0; j < n; j++) {
        const auto unit = i == j ? 1.0 : 0.0;
        if (drate_de) {
          drate_de->SetSize(n);
          (*drate_de)(i, j) = (factor * unit + 2.0 * kG * rate[i] * e[j]) / kTau;
        }
        if (drate_dalpha) {
          drate_dalpha->SetSize(n);
          (*drate_dalpha)(i, j) =
              (-factor * unit + 2.0 * kQ * rate[i] * alpha[j]) / kTau;
        }
      }
    }
    rate *= factor / kTau;
  }

 private:
  // lambda 1 1^T + 2 mu on Mandel vectors: the unit less the deviator's
  // projection is 1 1^T / d.
  static void Isotropic(int dim, real_t lambda, real_t mu, DenseMatrix& C) {
    SymmetricTensorBasis::DeviatoricProjector(dim, C);
    C *= -lambda * dim;
    for (auto i = 0; i < C.Height(); i++) {
      C(i, i) += lambda * dim + 2.0 * mu;
    }
  }
  static constexpr real_t kG = 30.0, kQ = 20.0, kTau = 0.8;
  DenseMatrix C0_, C1_;
};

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

INSTANTIATE_TEST_SUITE_P(Dims, InternalVariableLawTest, testing::Values(2, 3));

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
