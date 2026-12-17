#include <cmath>
#include <functional>
#include <iostream>
#include <memory>
#include <vector>

#include "GravitatingHistoryTestCommon.hpp"
#include "NonlinearTestCommon.hpp"
#include "TestCommon.hpp"

/*
  The static adjoint of the general self-gravitating class
  (QuasiStaticSelfGravitatingProblem::SolveTangent(), with GetState(),
  SetState(), Residual() and Pair() on the state's rows).

  On the disc with a fluid core, a quadratic law and a surface load of
  finite size. An objective is linear in the state, with a part in each
  row: the displacement's flux through the surface against a weight, the
  potential against a weight, and the fluid's shift against the
  potential's mean. Its adjoint state is one solve with the tangent at
  the state found, the objective's derivative as the load; the
  objective's derivative along a direction of the coefficients is then
  minus the adjoint state paired with the residual's derivative along
  it, which is taken here by differences of the residual at the state
  held.

  - Taylor tests: the objective by solving again with the coefficients
    moved, against the adjoint's first order; the remainder falls as the
    square of the step. Directions: the load's size and the two moduli.
  - The same derivative the other way: the state's derivative along the
    direction by a solve of the tangent, paired with the objective's.
    The two agree to the solves' tolerance (the tangent is symmetric).
  - An objective that is not invariant under the null vectors (in two
    dimensions, the fluid's shift without the potential's mean) is
    refused.
  - A state read from one problem and set on another has its residual.
*/

namespace {

using namespace gravitating_history_test;
using Rows = QuasiStaticSelfGravitatingProblem::StateRows;

struct Disc {
  HistoryBody b{2, 2};
  real_t load_size = 0.03;
  FunctionCoefficient sigma;
  QuadraticMaterialLaw law;
  real_t mu0, lambda0;

  Disc()
      : sigma([this](const Vector& x) { return Load(x, load_size); }),
        law(2, b.C_unrelaxed, &b.T0),
        mu0(b.mu_unrelaxed.constant),
        lambda0(b.lambda_unrelaxed.constant) {}

  std::unique_ptr<QuasiStaticSelfGravitatingProblem> Problem() {
    auto p = b.Problem(law, &sigma);
    p->Options().rel_tol = 1e-12;
    return p;
  }

  // The coefficients at a distance h along a direction: 0 the load's
  // size, 1 the shear modulus, 2 the first Lame modulus, each by its own
  // size.
  void Move(int direction, real_t h) {
    load_size = 0.03 * (direction == 0 ? 1.0 + h : 1.0);
    b.mu_unrelaxed.constant = mu0 * (direction == 1 ? 1.0 + h : 1.0);
    b.lambda_unrelaxed.constant = lambda0 * (direction == 2 ? 1.0 + h : 1.0);
  }

  // The objective's derivative in the state. Its parts: 1 the
  // displacement's flux through the surface against a weight of degree
  // two, 2 the potential against a weight without a mean, 4 the fluid's
  // shift alone, 8 the fluid's shift less the potential's mean.
  Rows Objective(int parts) {
    Rows d;
    FunctionCoefficient weight([](const Vector& x) {
      const real_t r2 = x * x;
      return (x(0) * x(0) - x(1) * x(1)) / r2 + 0.7 * x(0) * x(1) / r2;
    });
    FunctionCoefficient potential_weight([](const Vector& x) {
      return x(0) * x(1) * std::exp(-(x * x)) +
             0.3 * (x(0) * x(0) - x(1) * x(1));
    });
    LinearForm flux(&b.fes_u);
    flux.AddBoundaryIntegrator(new VectorBoundaryFluxLFIntegrator(weight),
                               b.surface);
    flux.Assemble();
    d.u = flux;
    LinearForm on_potential(&b.fes_zeta);
    on_potential.AddDomainIntegrator(new DomainLFIntegrator(potential_weight));
    on_potential.Assemble();
    d.zeta = on_potential;
    d.zeta -= d.zeta.Sum() / d.zeta.Size();
    d.gamma.SetSize(1);
    d.gamma = 0.0;
    if (!(parts & 1)) {
      d.u = 0.0;
    }
    if (!(parts & 2)) {
      d.zeta = 0.0;
    }
    if (parts & (4 | 8)) {
      d.gamma = 0.2;
    }
    if (parts & 8) {
      d.zeta -= 0.2 / d.zeta.Size();
    }
    return d;
  }

  // The residual's derivative along a direction at a state held, by
  // central differences.
  Rows ResidualDerivative(int direction, const Rows& state) {
    const real_t eps = 1e-5;
    Rows plus, minus;
    Move(direction, eps);
    {
      auto q = Problem();
      q->SetState(state);
      q->Residual(plus);
    }
    Move(direction, -eps);
    {
      auto q = Problem();
      q->SetState(state);
      q->Residual(minus);
    }
    Move(direction, 0.0);
    for (Vector* row : {&plus.u, &plus.zeta, &plus.gamma}) {
      *row *= 0.5 / eps;
    }
    plus.u.Add(-0.5 / eps, minus.u);
    plus.zeta.Add(-0.5 / eps, minus.zeta);
    plus.gamma.Add(-0.5 / eps, minus.gamma);
    return plus;
  }
};

const char* const kDirections[3] = {"the load's size", "the shear modulus",
                                    "the first Lame modulus"};

}  // namespace

TEST(StaticAdjoint, AStateSetOnAnotherProblemHasItsResidual) {
  Disc d;
  auto p = d.Problem();
  ASSERT_TRUE(p->Solve());
  Rows state, found, again;
  p->GetState(state);
  p->Residual(found);
  auto q = d.Problem();
  q->Residual(again);
  const real_t load = std::sqrt(q->Pair(again, again));
  q->SetState(state);
  q->Residual(again);
  Rows back;
  q->GetState(back);
  back.u -= state.u;
  back.zeta -= state.zeta;
  back.gamma -= state.gamma;
  again.u -= found.u;
  again.zeta -= found.zeta;
  again.gamma -= found.gamma;
  std::cout << "the residual at the reference " << load
            << ", at the state found " << std::sqrt(p->Pair(found, found))
            << "; of the state set on another problem, apart by "
            << std::sqrt(q->Pair(again, again)) << "\n";
  EXPECT_EQ(std::sqrt(q->Pair(back, back)), 0.0);
  EXPECT_LT(std::sqrt(q->Pair(again, again)), 1e-12 * load);
  EXPECT_LT(std::sqrt(p->Pair(found, found)), 1e-6 * load);
}

TEST(StaticAdjoint, TaylorTestsOnADiscWithAFluidCore) {
  Disc d;
  auto p = d.Problem();
  ASSERT_TRUE(p->Solve());
  ASSERT_TRUE(p->TangentIsSymmetric());
  Rows state;
  p->GetState(state);
  for (const int parts : {1 | 2, 8}) {
    const Rows objective = d.Objective(parts);
    const real_t J0 = p->Pair(objective, state);
    Rows adjoint;
    ASSERT_TRUE(p->SolveTangent(objective, adjoint));
    const auto defect = p->LastTangentDefect();
    std::cout << "the objective's parts " << parts << ": its value " << J0
              << "; the tangent on the adjoint state off the load by "
              << defect.u << " (displacement), " << defect.zeta
              << " (potential), " << defect.borders << " (the fluid's)\n";
    EXPECT_LT(defect.u, 2e-2);
    for (int direction = 0; direction < 3; direction++) {
      const Rows dr = d.ResidualDerivative(direction, state);
      const real_t predicted = -p->Pair(adjoint, dr);
      real_t remainder[2], change[2];
      const real_t steps[2] = {0.02, 0.01};
      for (int k = 0; k < 2; k++) {
        d.Move(direction, steps[k]);
        auto q = d.Problem();
        ASSERT_TRUE(q->Solve());
        Rows moved;
        q->GetState(moved);
        change[k] = q->Pair(objective, moved) - J0;
        remainder[k] = std::abs(change[k] - steps[k] * predicted);
      }
      d.Move(direction, 0.0);
      const real_t order = std::log2(remainder[0] / remainder[1]);
      std::cout << "  " << kDirections[direction]
                << ": the adjoint's derivative " << predicted
                << ", the change over the step " << change[1] / steps[1]
                << "; the remainder over the change "
                << remainder[1] / std::abs(change[1]) << ", its order " << order
                << "\n";
      EXPECT_GT(order, 1.7);
      EXPECT_LT(order, 2.3);
      EXPECT_LT(remainder[1], 2e-2 * std::abs(change[1]));
    }
  }
}

// The same number by the state's derivative: the tangent solved with
// minus the residual's derivative as its load, paired with the
// objective's. One solve for each direction where the adjoint takes one
// for each objective; the tangent is symmetric and the two agree.
TEST(StaticAdjoint, TheAdjointPairsWithTheStatesDerivative) {
  Disc d;
  auto p = d.Problem();
  ASSERT_TRUE(p->Solve());
  Rows state;
  p->GetState(state);
  const Rows objective = d.Objective(1 | 2 | 8);
  Rows adjoint;
  ASSERT_TRUE(p->SolveTangent(objective, adjoint));
  for (int direction = 0; direction < 3; direction++) {
    Rows load = d.ResidualDerivative(direction, state);
    const real_t by_adjoint = -p->Pair(adjoint, load);
    load.u.Neg();
    load.zeta.Neg();
    load.gamma.Neg();
    Rows derivative;
    // (The residual's derivative has the mesh's part along the rigid
    // motions, which the solve projects out; the rows that are held are
    // the potential's and the fluid's.)
    ASSERT_TRUE(p->SolveTangent(load, derivative));
    const real_t by_tangent = p->Pair(objective, derivative);
    std::cout << kDirections[direction] << ": by the adjoint " << by_adjoint
              << ", by the state's derivative " << by_tangent << "\n";
    EXPECT_NEAR(by_tangent, by_adjoint, 1e-7 * std::abs(by_adjoint));
  }
}

// In two dimensions a constant added to the potential and to the fluid's
// shift is a null vector of the whole. The shift alone is not invariant
// under it: its derivative is no compatible load, and the solve says so.
TEST(StaticAdjoint, AnObjectiveThatIsNotInvariantIsRefused) {
  Disc d;
  auto p = d.Problem();
  ASSERT_TRUE(p->Solve());
  Rows adjoint;
  testing::internal::CaptureStdout();
  const bool taken = p->SolveTangent(d.Objective(4), adjoint);
  const std::string said = testing::internal::GetCapturedStdout();
  const auto defect = p->LastTangentDefect();
  std::cout << "the fluid's shift alone as an objective: the tangent on the "
               "solution off the load by "
            << defect.zeta << " in the potential's row\n";
  EXPECT_FALSE(taken);
  EXPECT_GT(defect.zeta, 1e-3);
  EXPECT_NE(said.find("not compatible"), std::string::npos);
  // With the potential's mean taken off it, it is one.
  EXPECT_TRUE(p->SolveTangent(d.Objective(8), adjoint));
  EXPECT_LT(p->LastTangentDefect().zeta, 1e-9);
}

// The kernel of a coefficient of the law (LawKernel()): of the two
// moduli of a quadratic law that vary over the body. It is minus the
// rows it is given paired with the residual's derivative in the
// coefficient, whatever the rows: held, against a change of each modulus
// about a place in the mantle, to differences of the residual with the
// modulus so changed. The law is asked nothing but its stress, with the
// modulus moved uniformly.
TEST(StaticAdjoint, TheKernelOfAModulusIsTheResidualsDerivative) {
  const int dim = 2;
  HistoryBody b(dim, 2);
  const real_t mu0 = b.mu_unrelaxed.constant,
               lambda0 = b.lambda_unrelaxed.constant;
  const auto about = [](const Vector& x) {
    const real_t dx = x(0) - 0.55, dy = x(1) - 0.5;
    return std::exp(-8.0 * (dx * dx + dy * dy));
  };
  // Each modulus: its value, a uniform shift, and a change about a place.
  real_t shift[2] = {0.0, 0.0}, change[2] = {0.0, 0.0};
  FunctionCoefficient mu([&](const Vector& x) {
    return mu0 * (1.0 + 0.2 * x(0)) + shift[0] + change[0] * about(x);
  });
  FunctionCoefficient lambda([&](const Vector& x) {
    return lambda0 * (1.0 - 0.1 * x(1)) + shift[1] + change[1] * about(x);
  });
  IsotropicElasticTensorCoefficient C(dim, lambda, mu);
  QuadraticMaterialLaw law(dim, C, &b.T0);
  FunctionCoefficient sigma([](const Vector& x) { return Load(x, 0.03); });
  FunctionCoefficient place(about);
  const auto make = [&] { return b.Problem(law, &sigma); };
  auto p = make();
  ASSERT_TRUE(p->Solve());
  Rows state;
  p->GetState(state);
  // The rows: the state's own, which are nowhere nothing.
  const Rows& along = state;
  const char* const names[2] = {"the shear modulus", "the first Lame modulus"};
  for (int which = 0; which < 2; which++) {
    QuadratureFunction kernel;
    p->LawKernel(
        along, [&](real_t h) { shift[which] = h; }, 1e-3 * mu0, kernel);
    const real_t by_kernel = p->LawIntegral(kernel, place);
    const real_t eps = 1e-5 * mu0;
    Rows plus, minus;
    change[which] = eps;
    {
      auto q = make();
      q->SetState(state);
      q->Residual(plus);
    }
    change[which] = -eps;
    {
      auto q = make();
      q->SetState(state);
      q->Residual(minus);
    }
    change[which] = 0.0;
    plus.u -= minus.u;
    plus.zeta -= minus.zeta;
    plus.gamma -= minus.gamma;
    const real_t by_residual = -p->Pair(along, plus) / (2.0 * eps);
    std::cout << names[which] << ": the derivative along a change about a "
              << "place, by the kernel " << by_kernel
              << ", by the residual's differences " << by_residual
              << " (apart by " << std::abs(by_kernel / by_residual - 1.0)
              << ")\n";
    EXPECT_NEAR(by_kernel, by_residual, 1e-7 * std::abs(by_residual));
    EXPECT_GT(std::abs(by_kernel), 0.0);
  }
}

// The clamped class (QuasiStaticClampedProblem::SolveTangent(),
// LawKernel()): a square clamped below and pulled above, with a law of
// third order in the strain. The objective is the displacement of the
// top against a weight. Its derivative in the shear modulus about a
// place, by the adjoint displacement with the law's kernel and with
// differences of the residual, and in the traction's size; each against
// the objective at states found again.
TEST(StaticAdjoint, TheClampedClass) {
  using nonlinear_test::MakeBody;
  using nonlinear_test::Marker;
  using nonlinear_test::TopAttribute;
  using nonlinear_test::TopTraction;
  const int dim = 2;
  Mesh mesh = MakeBody(dim, 0, 4);
  H1_FECollection fec(2, dim);
  FiniteElementSpace fes(&mesh, &fec, dim);
  const auto about = [](const Vector& x) {
    const real_t dx = x(0) - 0.5, dy = x(1) - 0.6;
    return std::exp(-8.0 * (dx * dx + dy * dy));
  };
  real_t shift = 0.0, change = 0.0, pull = 0.05;
  FunctionCoefficient lambda([](const Vector& x) { return 1.0 + 0.3 * x[0]; });
  FunctionCoefficient mu([&](const Vector& x) {
    return 0.8 + 0.2 * x[1] + shift + change * about(x);
  });
  IsotropicElasticTensorCoefficient C(dim, lambda, mu);
  QuadraticMaterialLaw quadratic(dim, C);
  ConstantCoefficient nu1(3.0), nu2(0.8), nu3(-0.5);
  ThirdOrderIsotropicLaw law(quadratic, nu1, nu2, nu3);
  VectorFunctionCoefficient traction(dim, [&](const Vector&, Vector& t) {
    t = TopTraction(dim, pull);
  });
  const Array<int> bottom = Marker(mesh, 1), top = Marker(mesh, TopAttribute(dim));
  const auto make = [&] {
    auto q = std::make_unique<QuasiStaticClampedProblem>(&fes, law, bottom,
                                                         traction, top);
    q->Options().rel_tol = 1e-12;
    q->Options().refresh_contraction = 0.0;
    return q;
  };
  FunctionCoefficient place(about);
  // The objective: the top's displacement against a weight.
  VectorFunctionCoefficient weight(dim, [](const Vector& x, Vector& w) {
    w(0) = std::sin(3.0 * x(0));
    w(1) = 1.0 + x(0);
  });
  LinearForm objective(&fes);
  objective.AddBoundaryIntegrator(new VectorBoundaryLFIntegrator(weight),
                                  const_cast<Array<int>&>(top));
  objective.Assemble();

  auto p = make();
  ASSERT_TRUE(p->Solve());
  ASSERT_TRUE(p->TangentIsSymmetric());
  const Vector u(p->Displacement());
  const real_t J0 = p->Pair(objective, u);
  Vector adjoint;
  ASSERT_TRUE(p->SolveTangent(objective, adjoint));

  // The residual's slope in a number, at the state held.
  const auto slope_in = [&](real_t& number, real_t eps) {
    const real_t held = number;
    Vector plus, minus;
    number = held + eps;
    {
      auto q = make();
      q->Displacement() = u;
      q->Residual(plus);
    }
    number = held - eps;
    {
      auto q = make();
      q->Displacement() = u;
      q->Residual(minus);
    }
    number = held;
    plus -= minus;
    plus *= 0.5 / eps;
    return plus;
  };
  const auto taylor = [&](real_t& number, real_t size, real_t predicted,
                          const char* name) {
    const real_t held = number;
    const real_t steps[2] = {0.04 * size, 0.02 * size};
    real_t remainder[2], gained[2];
    for (int k = 0; k < 2; k++) {
      number = held + steps[k];
      auto q = make();
      EXPECT_TRUE(q->Solve());
      gained[k] = q->Pair(objective, q->Displacement()) - J0;
      remainder[k] = std::abs(gained[k] - steps[k] * predicted);
    }
    number = held;
    const real_t order = std::log2(remainder[0] / remainder[1]);
    std::cout << name << ": the adjoint's derivative " << predicted
              << ", the change over the step " << gained[1] / steps[1]
              << "; the remainder over the change "
              << remainder[1] / std::abs(gained[1]) << ", its order " << order
              << "\n";
    EXPECT_GT(order, 1.7);
    EXPECT_LT(order, 2.3);
  };

  // The shear modulus about a place: by the law's kernel and by the
  // residual's differences, which agree; and against states found again.
  QuadratureFunction kernel;
  p->LawKernel(
      adjoint, [&](real_t h) { shift = h; }, 1e-4, kernel);
  const real_t by_kernel = p->LawIntegral(kernel, place);
  const real_t by_residual = -p->Pair(slope_in(change, 1e-6), adjoint);
  std::cout << "the objective " << J0 << "; in the shear modulus about a "
            << "place: by the kernel " << by_kernel
            << ", by the residual's differences " << by_residual << "\n";
  EXPECT_NEAR(by_kernel, by_residual, 1e-6 * std::abs(by_residual));
  taylor(change, 1.0, by_kernel, "the shear modulus about a place");
  // The traction's size.
  taylor(pull, 0.05, -p->Pair(slope_in(pull, 1e-7), adjoint),
         "the traction's size");
}

// At the reference the general class's tangent is the linear referential
// problem with all its borders, and its adjoint the linear problem's.
// Two things that says. The tangent's solve is symmetric: an objective's
// derivative on the response to another's, either way about, is one
// number (reciprocity). And the adjoint state made at the reference,
// with no load, gives the response to a small load: the objective under
// a load of size epsilon, over epsilon, comes to it as epsilon falls,
// the difference falling with it.
TEST(StaticAdjoint, AtTheReferenceItIsTheLinearProblems) {
  Disc d;
  // No load: the reference is the state.
  d.Move(0, -1.0);
  auto p = d.Problem();
  Rows reference;
  p->GetState(reference);
  const Rows first = d.Objective(1), second = d.Objective(2 | 8);
  Rows to_first, to_second;
  ASSERT_TRUE(p->SolveTangent(first, to_first));
  ASSERT_TRUE(p->SolveTangent(second, to_second));
  const real_t one_way = p->Pair(first, to_second),
               other_way = p->Pair(second, to_first);
  std::cout << "the displacement's objective on the response to the "
               "potential's, "
            << one_way << "; the other way about, " << other_way << "\n";
  EXPECT_NEAR(one_way, other_way, 1e-8 * std::abs(one_way));

  // The residual at the reference under the whole load is the load's
  // rows (the residual is affine in the load, and nothing without it).
  d.Move(0, 0.0);
  Rows load;
  {
    auto q = d.Problem();
    q->Residual(load);
  }
  const Rows objective = d.Objective(1 | 2 | 8);
  Rows adjoint;
  ASSERT_TRUE(p->SolveTangent(objective, adjoint));
  const real_t linear = -p->Pair(adjoint, load);
  const real_t J0 = p->Pair(objective, reference);
  real_t off[2];
  const real_t sizes[2] = {1e-2, 1e-3};
  for (int k = 0; k < 2; k++) {
    d.Move(0, sizes[k] - 1.0);
    auto q = d.Problem();
    // (A small load's corrections meet the floor of rounding before a
    // tolerance of 1e-12 of its displacement.)
    q->Options().floor_tol = 1e-6;
    ASSERT_TRUE(q->Solve());
    Rows state;
    q->GetState(state);
    off[k] = std::abs((q->Pair(objective, state) - J0) / sizes[k] / linear - 1.0);
  }
  d.Move(0, 0.0);
  std::cout << "the objective's response to the whole load by the adjoint "
               "state at the reference, "
            << linear << "; the general class under a hundredth and a "
            << "thousandth of the load, over that, differs from it by "
            << off[0] << " and " << off[1] << "\n";
  EXPECT_LT(off[1], 0.2 * off[0]);
  EXPECT_LT(off[1], 1e-3);
}
