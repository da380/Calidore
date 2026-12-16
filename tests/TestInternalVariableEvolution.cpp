#include "NonlinearTestCommon.hpp"
#include "TestCommon.hpp"

/*
  InternalVariableEvolution over QuasiStaticClampedProblem: the internal
  variables of a law in time, the static problem solved at each stage,
  by mfem's solvers in time.

  - Relaxation at a strain the boundary holds. A homogeneous Maxwell
    body with an affine displacement prescribed all round keeps that
    displacement, and its viscous strain goes to the strain: backward
    Euler's own recursion E (1 - (1 + dt / tau)^-n) to the solvers'
    tolerances, the third-order scheme against E (1 - exp(-t / tau));
    and the rate at the reference is E / tau.
  - Orders in time, under a traction that varies smoothly, on a body
    whose law varies from point to point: one, two and three for
    backward Euler, SDIRK23Solver(2) and SDIRK33Solver against a fine
    run, for the Maxwell law; one and three for the law whose stage is
    not symmetric and for the Maxwell law with a power law, whose stage
    is solved by Newton's method at each point.
  - The fields are functions of the state: after a step of a scheme
    whose last stage is the step's end, the displacement is the one
    SolveAt() finds at the new state.
  - The small-load limit: the linear layer (the clamped linear class
    with a Maxwell rheology, its internal variables collocated, backward
    Euler) on the same mesh gives the same displacement to the order of
    the load.
  - The power law at a small load against the linear layer's
    (PowerLawRelaxation), both by the classical Runge-Kutta scheme, which
    calls for rates alone.
  - With the load held, the functional at the state falls at every step.
  - A static solve that fails inside a step is recorded where asked.
*/

namespace {

using namespace nonlinear_test;

struct Body {
  Mesh mesh;
  H1_FECollection fec;
  FiniteElementSpace fes;
  Array<int> bottom, top, all, none;

  Body(int dim, int order, int type, int n)
      : mesh(MakeBody(dim, type, n)),
        fec(order, dim),
        fes(&mesh, &fec, dim),
        bottom(Marker(mesh, 1)),
        top(Marker(mesh, TopAttribute(dim))),
        all(mesh.bdr_attributes.Max()),
        none(Marker(mesh, 0)) {
    all = 1;
  }
};

real_t L2Norm(const GridFunction& u) {
  auto zero = Vector(u.FESpace()->GetVDim());
  zero = 0.0;
  auto z = VectorConstantCoefficient(zero);
  return u.ComputeL2Error(z);
}

// The size of a field at the points of a space: the root of the
// integral of its square.
real_t PointNorm(QuadratureSpace& space, const Vector& field, int n) {
  auto* mesh = space.GetMesh();
  auto sum = real_t{0};
  auto offset = 0;
  for (auto e = 0; e < mesh->GetNE(); e++) {
    auto* T = mesh->GetElementTransformation(e);
    const auto& rule = space.GetIntRule(e);
    for (auto q = 0; q < rule.GetNPoints(); q++) {
      const auto& ip = rule.IntPoint(q);
      T->SetIntPoint(&ip);
      for (auto c = 0; c < n; c++, offset++) {
        sum += ip.weight * T->Weight() * field[offset] * field[offset];
      }
    }
  }
  return std::sqrt(sum);
}

// A traction on the top that varies smoothly in time.
VectorFunctionCoefficient TractionInTime(int dim, real_t size) {
  return VectorFunctionCoefficient(
      dim, [dim, size](const Vector&, real_t t, Vector& f) {
        f = TopTraction(dim, size);
        f *= std::sin(1.3 * t) + 0.4 * t;
      });
}

// The state after a run of `steps` steps to the time `end` from the
// reference.
template <class Solver>
Vector March(InternalVariableEvolution& evolution, Solver&& solver, real_t end,
             int steps) {
  auto alpha = Vector();
  evolution.ReferenceState(alpha);
  evolution.Problem().Displacement() = 0.0;
  solver.Init(evolution);
  auto t = real_t{0}, dt = end / steps;
  for (auto k = 0; k < steps; k++) {
    solver.Step(alpha, t, dt);
  }
  return alpha;
}

using Param = std::tuple<int, int, int>;  // dim, order, element type

class EvolutionTest : public testing::TestWithParam<Param> {};

}  // namespace

TEST_P(EvolutionTest, RelaxationAtAHeldStrain) {
  const auto [dim, order, type] = GetParam();
  auto body = Body(dim, order, type, 2);
  const auto ns = SymmetricTensorBasis::Size(dim);
  const auto tau = 0.8;
  auto lambda = ConstantCoefficient(1.2), mu = ConstantCoefficient(0.9);
  auto lambda1 = ConstantCoefficient(0.4), mu1 = ConstantCoefficient(0.5);
  auto tau1 = ConstantCoefficient(tau);
  auto C = IsotropicElasticTensorCoefficient(dim, lambda, mu);
  auto C1 = IsotropicElasticTensorCoefficient(dim, lambda1, mu1);
  auto law = MaxwellLaw(dim, C);
  law.AddBranch(C1, tau1);

  auto A = DenseMatrix(dim);
  for (auto i = 0; i < dim; i++) {
    for (auto j = 0; j < dim; j++) {
      A(i, j) = 0.03 * std::sin(0.4 + 1.9 * i + 0.8 * j);
    }
  }
  auto affine = VectorFunctionCoefficient(
      dim, [&A](const Vector& x, Vector& u) { A.Mult(x, u); });
  auto no_traction = VectorConstantCoefficient(TopTraction(dim, 0.0));
  auto stage = StageLaw(law);
  auto problem = QuasiStaticClampedProblem(&body.fes, stage, body.all,
                                           no_traction, body.none, &affine);
  problem.Options().refresh_contraction = 0.0;
  auto evolution = InternalVariableEvolution(problem, stage);
  ASSERT_EQ(evolution.Height(), evolution.Space().GetSize() * ns);

  // The strain the boundary holds.
  auto F = DenseMatrix(A);
  for (auto i = 0; i < dim; i++) {
    F(i, i) += 1.0;
  }
  auto E = Vector();
  GreenStrain(F, E);
  auto worst = [&](const Vector& field, real_t factor) {
    auto error = real_t{0};
    for (auto i = 0; i < field.Size(); i++) {
      error = std::max(error, std::abs(field[i] - factor * E[i % ns]));
    }
    return error;
  };

  // The rate at the reference: E / tau.
  auto alpha = Vector(), k = Vector();
  evolution.ReferenceState(alpha);
  evolution.Mult(alpha, k);
  EXPECT_LT(worst(k, 1.0 / tau), 1e-10);
  EXPECT_LT(problem.Displacement().ComputeL2Error(affine), 1e-10);

  // Backward Euler's own recursion, and the displacement kept.
  const auto dt = 0.25;
  const auto steps = 4;
  const auto euler = March(evolution, BackwardEulerSolver(), steps * dt, steps);
  EXPECT_LT(worst(euler, 1.0 - std::pow(1.0 + dt / tau, -steps)), 1e-10);
  EXPECT_LT(problem.Displacement().ComputeL2Error(affine), 1e-10);
  // The third-order scheme against the exponential.
  const auto exact = 1.0 - std::exp(-steps * dt / tau);
  const auto third = March(evolution, SDIRK33Solver(), steps * dt, steps);
  const auto third_fine = March(evolution, SDIRK33Solver(), steps * dt, 2 * steps);
  EXPECT_LT(worst(third, exact), 1e-3 * E.Normlinf());
  EXPECT_NEAR(worst(third, exact) / worst(third_fine, exact), 8.0, 1.5);
  EXPECT_EQ(evolution.SolveFailures(), 0);
}

TEST_P(EvolutionTest, OrdersInTime) {
  const auto [dim, order, type] = GetParam();
  auto body = Body(dim, order, type, dim == 2 ? 4 : 2);
  auto maxwell = Maxwell(dim);
  auto steered = SteeredLaw(dim);
  auto power = PowerLaw(dim);
  auto traction = TractionInTime(dim, 0.04);
  const auto end = 1.0;
  struct Case {
    InternalVariableLaw* law;
    bool second_order;
    const char* name;
  };
  for (const auto& c : {Case{&maxwell.law, true, "the Maxwell law"},
                        Case{&steered, false, "the steered law"},
                        Case{&power.law, false, "the power law"}}) {
    auto stage = StageLaw(*c.law);
    auto problem = QuasiStaticClampedProblem(&body.fes, stage, body.bottom,
                                             traction, body.top);
    problem.Options().refresh_contraction = 0.0;
    auto evolution = InternalVariableEvolution(problem, stage);
    const auto n = c.law->NumInternal();
    const auto reference = March(evolution, SDIRK33Solver(), end, 96);
    const auto size = PointNorm(evolution.Space(), reference, n);
    ASSERT_GT(size, 1e-3);
    auto error = [&](const Vector& alpha) {
      auto difference = Vector(alpha);
      difference -= reference;
      return PointNorm(evolution.Space(), difference, n) / size;
    };
    auto measured = [&](auto&& make, int steps) {
      const auto coarse = error(March(evolution, make(), end, steps));
      const auto fine = error(March(evolution, make(), end, 2 * steps));
      return std::make_pair(std::log2(coarse / fine), fine);
    };
    const auto [first, first_error] =
        measured([] { return BackwardEulerSolver(); }, 8);
    const auto [third, third_error] =
        measured([] { return SDIRK33Solver(); }, 4);
    std::cout << dim << "-D order " << order << ", " << c.name
              << ": backward Euler order " << first << " (error "
              << first_error << "), SDIRK33 order " << third << " (error "
              << third_error << ")";
    EXPECT_NEAR(first, 1.0, 0.15);
    EXPECT_NEAR(third, 3.0, 0.35);
    EXPECT_LT(third_error, 1e-2 * first_error);
    if (c.second_order) {
      const auto [second, second_error] =
          measured([] { return SDIRK23Solver(2); }, 4);
      std::cout << ", SDIRK23(2) order " << second << " (error "
                << second_error << ")";
      EXPECT_NEAR(second, 2.0, 0.25);
    }
    std::cout << "; " << evolution.NumSolves() << " static solves\n";
    EXPECT_EQ(evolution.SolveFailures(), 0);
  }
}

TEST_P(EvolutionTest, TheFieldsAreFunctionsOfTheState) {
  const auto [dim, order, type] = GetParam();
  auto body = Body(dim, order, type, dim == 2 ? 4 : 2);
  auto steered = SteeredLaw(dim);
  auto traction = TractionInTime(dim, 0.04);
  auto stage = StageLaw(steered);
  auto problem = QuasiStaticClampedProblem(&body.fes, stage, body.bottom,
                                           traction, body.top);
  problem.Options().refresh_contraction = 0.0;
  auto evolution = InternalVariableEvolution(problem, stage);
  for (const auto third : {false, true}) {
    const auto alpha = third ? March(evolution, SDIRK33Solver(), 0.9, 3)
                             : March(evolution, BackwardEulerSolver(), 0.9, 3);
    const auto after_step = GridFunction(problem.Displacement());
    problem.Displacement() = 0.0;
    ASSERT_TRUE(evolution.SolveAt(alpha));
    auto difference = GridFunction(problem.Displacement());
    difference -= after_step;
    EXPECT_GT(L2Norm(after_step), 1e-3);
    EXPECT_LT(L2Norm(difference), 1e-8 * L2Norm(after_step));
  }
}

// The functional at the state under a load that is held, the Maxwell
// law: it falls at every step of backward Euler, to the state of the
// long-term tensor.
TEST_P(EvolutionTest, TheFunctionalFallsUnderAHeldLoad) {
  const auto [dim, order, type] = GetParam();
  auto body = Body(dim, order, type, dim == 2 ? 4 : 2);
  auto maxwell = Maxwell(dim);
  auto traction = VectorConstantCoefficient(TopTraction(dim, 0.04));
  auto stage = StageLaw(maxwell.law);
  auto problem = QuasiStaticClampedProblem(&body.fes, stage, body.bottom,
                                           traction, body.top);
  problem.Options().refresh_contraction = 0.0;
  auto evolution = InternalVariableEvolution(problem, stage);
  auto alpha = Vector();
  evolution.ReferenceState(alpha);
  ASSERT_TRUE(evolution.SolveAt(alpha));
  auto last = problem.Energy();
  const auto first = last;
  auto solver = BackwardEulerSolver();
  solver.Init(evolution);
  auto t = real_t{0}, dt = real_t{0.5};
  for (auto k = 0; k < 8; k++) {
    solver.Step(alpha, t, dt);
    const auto now = problem.Energy();
    EXPECT_LT(now, last);
    last = now;
  }
  EXPECT_LT(last, first - 1e-6);
}

INSTANTIATE_TEST_SUITE_P(Evolution, EvolutionTest,
                         testing::Values(Param{2, 2, 0}, Param{2, 1, 1},
                                         Param{3, 1, 1}));

// The linear layer on the same mesh, at a small load: the same
// displacement to the order of the load. Triangles with straight sides,
// on which the two classes integrate with one rule and the linear
// layer's internal variables are at its points.
TEST(EvolutionSmallLoad, AgainstTheLinearLayer) {
  const auto dim = 2;
  auto body = Body(dim, 2, 0, 4);
  auto kappa = ConstantCoefficient(2.0), mu_inf = ConstantCoefficient(0.3);
  auto mu1 = ConstantCoefficient(0.7), tau1 = ConstantCoefficient(0.8);
  auto lambda = ConstantCoefficient(2.0 - 2.0 * 0.3 / dim);
  auto C = IsotropicElasticTensorCoefficient(dim, lambda, mu_inf);
  auto law = MaxwellLaw(dim, C);
  law.AddShearBranch(mu1, tau1);
  const auto dt = 0.4;
  const auto steps = 3;

  real_t differences[2];
  auto k = 0;
  for (const auto load : {1e-6, 1e-3}) {
    auto traction = VectorConstantCoefficient(TopTraction(dim, load));
    // The linear layer.
    auto rheology = IsotropicMaxwellRheology(
        dim, kappa, mu_inf, std::vector<MaxwellBranch>{{&mu1, &tau1}});
    auto linear = LinearQuasiStaticClampedProblem(&body.fes, rheology,
                                                  body.bottom, traction,
                                                  body.top);
    linear.SetRelTol(1e-13);
    auto visco = ViscoelasticOperator(linear);
    ASSERT_TRUE(visco.Collocated());
    auto ode = BackwardEulerSolver();
    ode.Init(visco);
    auto m = Vector(visco.Height());
    m = 0.0;
    auto t = real_t{0}, step = real_t{dt};
    for (auto i = 0; i < steps; i++) {
      ode.Step(m, t, step);
    }
    ASSERT_TRUE(visco.SolveElastic(m, t));

    auto stage = StageLaw(law);
    auto problem = QuasiStaticClampedProblem(&body.fes, stage, body.bottom,
                                             traction, body.top);
    problem.Options().refresh_contraction = 0.0;
    auto evolution = InternalVariableEvolution(problem, stage);
    March(evolution, BackwardEulerSolver(), steps * dt, steps);
    auto difference = GridFunction(problem.Displacement());
    difference -= linear.Displacement();
    differences[k++] = L2Norm(difference) / L2Norm(linear.Displacement());
  }
  std::cout << "against the linear layer: the displacements differ by "
            << differences[0] << " at a load of 1e-6 and by " << differences[1]
            << " at 1e-3\n";
  EXPECT_LT(differences[0], 1e-5);
  EXPECT_GT(differences[1], 50.0 * differences[0]);
  EXPECT_LT(differences[1], 2e-2);
}

// The Maxwell law with a power law at a small load against the linear
// layer's, by the classical Runge-Kutta scheme on both: an explicit
// scheme asks for rates alone, and the two are then one scheme (the
// linear layer's implicit step predicts and corrects its relaxation
// times, which is another). The power law's stress is set about the
// stress the load makes, so that it acts.
TEST(EvolutionSmallLoad, ThePowerLawAgainstTheLinearLayers) {
  const auto dim = 2;
  auto body = Body(dim, 2, 0, 4);
  const auto load = 1e-6;
  auto kappa = ConstantCoefficient(2.0), mu_inf = ConstantCoefficient(0.3);
  auto mu1 = ConstantCoefficient(0.7), tau1 = ConstantCoefficient(0.8);
  auto lambda = ConstantCoefficient(2.0 - 2.0 * 0.3 / dim);
  auto gamma = ConstantCoefficient(1.0), n = ConstantCoefficient(3.0);
  auto mu0 = ConstantCoefficient(0.5 * load);
  auto no_gamma = ConstantCoefficient(0.0);
  auto C = IsotropicElasticTensorCoefficient(dim, lambda, mu_inf);
  auto traction = VectorConstantCoefficient(TopTraction(dim, load));
  const auto dt = 0.1;
  const auto steps = 4;

  // The linear layer.
  auto relaxation = PowerLawRelaxation(gamma, n, mu0);
  auto rheology = IsotropicMaxwellRheology(
      dim, kappa, mu_inf,
      std::vector<MaxwellBranch>{{&mu1, &tau1, &relaxation}});
  auto linear = LinearQuasiStaticClampedProblem(&body.fes, rheology,
                                                body.bottom, traction, body.top);
  linear.SetRelTol(1e-13);
  auto visco = ViscoelasticOperator(linear);
  ASSERT_TRUE(visco.Collocated());
  ASSERT_FALSE(visco.IsLinear());
  {
    auto ode = RK4Solver();
    ode.Init(visco);
    auto m = Vector(visco.Height());
    m = 0.0;
    auto t = real_t{0}, step = real_t{dt};
    for (auto i = 0; i < steps; i++) {
      ode.Step(m, t, step);
    }
    ASSERT_TRUE(visco.SolveElastic(m, t));
  }

  // The same with the law at finite strain, and with no power law for
  // the size of what the power law does.
  auto run = [&](Coefficient& g) {
    auto law = PowerLawMaxwellLaw(dim, C);
    law.AddShearBranch(mu1, tau1);
    law.SetPowerLaw(0, g, n, mu0);
    auto stage = StageLaw(law);
    auto problem = QuasiStaticClampedProblem(&body.fes, stage, body.bottom,
                                             traction, body.top);
    problem.Options().refresh_contraction = 0.0;
    auto evolution = InternalVariableEvolution(problem, stage);
    const auto alpha = March(evolution, RK4Solver(), steps * dt, steps);
    evolution.SetTime(steps * dt);
    EXPECT_TRUE(evolution.SolveAt(alpha));
    return GridFunction(problem.Displacement());
  };
  const auto with_power = run(gamma), newtonian = run(no_gamma);
  auto difference = GridFunction(with_power);
  difference -= linear.Displacement();
  auto effect = GridFunction(with_power);
  effect -= newtonian;
  const auto size = L2Norm(linear.Displacement());
  std::cout << "the power law against the linear layer's: the displacements "
               "differ by "
            << L2Norm(difference) / size << "; the power law changes them by "
            << L2Norm(effect) / size << "\n";
  EXPECT_LT(L2Norm(difference), 1e-5 * size);
  EXPECT_GT(L2Norm(effect), 1e-3 * size);
}

// A static solve that fails inside a step: recorded where asked, with
// the time.
TEST(EvolutionFailures, AFailedSolveIsRecorded) {
  const auto dim = 2;
  auto body = Body(dim, 2, 0, 4);
  auto maxwell = Maxwell(dim);
  auto traction = VectorConstantCoefficient(TopTraction(dim, 0.3));
  auto stage = StageLaw(maxwell.law);
  auto problem = QuasiStaticClampedProblem(&body.fes, stage, body.bottom,
                                           traction, body.top);
  // One iteration is not enough at this load.
  problem.Options().max_iterations = 1;
  auto evolution = InternalVariableEvolution(problem, stage);
  evolution.SetAbortOnSolveFailure(false);
  auto alpha = Vector();
  evolution.ReferenceState(alpha);
  auto solver = BackwardEulerSolver();
  solver.Init(evolution);
  auto t = real_t{0}, dt = real_t{0.5};
  solver.Step(alpha, t, dt);
  EXPECT_EQ(evolution.SolveFailures(), 1);
  EXPECT_NE(evolution.FirstSolveFailure().find("did not converge"),
            std::string::npos);
  evolution.ClearSolveFailures();
  EXPECT_EQ(evolution.SolveFailures(), 0);
}

// Solves that stop at the floor of rounding are counted, and are not
// failures.
TEST(EvolutionFailures, SolvesAtTheFloorAreCounted) {
  const auto dim = 2;
  auto body = Body(dim, 2, 0, 4);
  auto maxwell = Maxwell(dim);
  auto traction = VectorConstantCoefficient(TopTraction(dim, 1e-6));
  auto stage = StageLaw(maxwell.law);
  auto problem = QuasiStaticClampedProblem(&body.fes, stage, body.bottom,
                                           traction, body.top);
  problem.Options().refresh_contraction = 0.0;
  problem.Options().rel_tol = 1e-15;
  problem.Options().floor_tol = 1e-6;
  auto evolution = InternalVariableEvolution(problem, stage);
  evolution.SetAbortOnSolveFailure(false);
  auto alpha = Vector();
  evolution.ReferenceState(alpha);
  auto solver = BackwardEulerSolver();
  solver.Init(evolution);
  auto t = real_t{0}, dt = real_t{0.5};
  solver.Step(alpha, t, dt);
  solver.Step(alpha, t, dt);
  EXPECT_EQ(evolution.SolveFailures(), 0);
  EXPECT_EQ(evolution.NumSolves(), 2);
  EXPECT_EQ(evolution.SolvesAtFloor(), 2);
  // Without the option nothing is counted, and at this tolerance the
  // solves fail.
  problem.Options().floor_tol = 0.0;
  solver.Step(alpha, t, dt);
  EXPECT_EQ(evolution.SolvesAtFloor(), 2);
  EXPECT_EQ(evolution.SolveFailures(), 1);
}

TEST(EvolutionFailuresDeathTest, AFailedSolveAbortsByDefault) {
  const auto dim = 2;
  auto body = Body(dim, 2, 0, 4);
  auto maxwell = Maxwell(dim);
  auto traction = VectorConstantCoefficient(TopTraction(dim, 0.3));
  auto stage = StageLaw(maxwell.law);
  auto problem = QuasiStaticClampedProblem(&body.fes, stage, body.bottom,
                                           traction, body.top);
  problem.Options().max_iterations = 1;
  auto evolution = InternalVariableEvolution(problem, stage);
  auto alpha = Vector();
  evolution.ReferenceState(alpha);
  EXPECT_DEATH(evolution.SolveAt(alpha), "did not converge");
}
