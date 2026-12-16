#include "GravitatingHistoryTestCommon.hpp"
#include "TestCommon.hpp"

/*
  QuasiStaticSelfGravitatingProblem with a law that holds a history, and
  its internal variables in time (InternalVariableEvolution).

  The canned ball with a fluid core and a buffer; the tests' radial
  model, its core a profile fluid; a mantle with the material Maxwell law
  about the hydrostatic stress of the radial reference: a long-term
  tensor and a branch in shear, the unrelaxed tensor that of the other
  tests of this body's kind. And the same with a power law on the
  branch, whose stage is not symmetric.

  - The reference stays a solution: with the reference state as the
    start of a stage and no load, the three residuals vanish, whatever
    the weight. A history is a load: with another start the residual
    does not vanish.
  - With a history present the tangent, with the fluid's border, is the
    derivative of the residual both ways round; symmetric for the
    Maxwell law and not with the power law.
  - The two elastic limits, on the one discretisation. At the reference
    state the fields under a load are those of the quadratic law with
    the unrelaxed tensor; after steps long against the relaxation time
    they are those of the quadratic law with the long-term tensor. The
    fluid's shift with them.
  - The same limits on a body at rest in a turning frame, the
    centrifugal potential applied.
  - Under a held load the functional at the state falls at every step
    of backward Euler, with the fluid core, and on a body at rest in a
    turning frame.
  - The law evaluated at all the points of the rule at once (the
    default) and asked at each point by each coefficient
    (SetLawAtPoints(false)): the same residual, energy, tangent, solve
    and internal variables; at the points the law is asked once a point
    at a state; a stage that does not converge at a point fails the
    solve.
  - The power law at loads of GIA's size on the body under its own
    pressure: steps in time go through.
  - Loads in time: after SetTime() the surface load is read again, the
    solve that of a problem made with the load of that time.
  - Orders in time under a load that varies smoothly, against a fine
    run: one for backward Euler and three for SDIRK33Solver.
  - A short history in three dimensions with the fluid core, a thin
    ocean and ice that grows in time from the ocean's water: at every
    step the fluid's mass and the water's are kept, the ocean shrinks,
    and the mantle's internal variables move.
*/

namespace {

using namespace gravitating_history_test;

}  // namespace

TEST(GravitatingHistory, TheReferenceStaysASolutionAndAHistoryIsALoad) {
  const int dim = 2;
  HistoryBody b(dim, 2);
  for (auto* law : {static_cast<InternalVariableLaw*>(&b.maxwell),
                    static_cast<InternalVariableLaw*>(&b.with_power)}) {
    StageLaw stage(*law);
    auto p = b.Problem(stage);
    QuadratureFunction start(&p->LawSpace(), law->NumInternal());
    start = 0.0;
    stage.SetStart(start);
    stage.SetWeight(0.9);
    Vector r_u, r_zeta, r_gamma;
    p->Residual(r_u, r_zeta, r_gamma);
    EXPECT_LT(r_u.Normlinf(), 1e-11);
    EXPECT_LT(r_zeta.Normlinf(), 1e-11);
    EXPECT_LT(std::abs(r_gamma(0)), 1e-12);
    // The imbalance is the reference's, the history's stress no part of
    // it.
    const real_t imbalance = p->ReferenceImbalance();
    FillByPlace(start, 1e-3, 0.4);
    p->Residual(r_u, r_zeta, r_gamma);
    EXPECT_GT(r_u.Normlinf(), 1e-6);
    StageLaw other(*law);
    auto q = b.Problem(other);
    QuadratureFunction other_start(&q->LawSpace(), law->NumInternal());
    FillByPlace(other_start, 1e-3, 0.4);
    other.SetStart(other_start);
    other.SetWeight(0.9);
    EXPECT_NEAR(q->ReferenceImbalance(), imbalance, 1e-12);
  }
}

TEST(GravitatingHistory, ResidualAndTangentWithAHistory) {
  const int dim = 2;
  HistoryBody b(dim, 2);
  FunctionCoefficient sigma([](const Vector& x) { return Load(x, 0.03); });
  struct Case {
    InternalVariableLaw* law;
    bool symmetric;
  };
  for (const auto& c :
       {Case{&b.maxwell, true}, Case{&b.with_power, false}}) {
    StageLaw stage(*c.law);
    auto p = b.Problem(stage, &sigma);
    QuadratureFunction start(&p->LawSpace(), c.law->NumInternal());
    FillByPlace(start, 5e-3, 0.4);
    stage.SetStart(start);
    stage.SetWeight(0.9);

    VectorFunctionCoefficient u_c(
        dim, [](const Vector& x, Vector& u) { SmoothField(x, u, 0.02, 0.3); });
    VectorFunctionCoefficient v_c(
        dim, [](const Vector& x, Vector& u) { SmoothField(x, u, 1.0, 1.1); });
    VectorFunctionCoefficient w_c(
        dim, [](const Vector& x, Vector& u) { SmoothField(x, u, 1.0, 2.7); });
    FunctionCoefficient z_c([](const Vector& x) {
      return 0.05 * std::sin(1.7 * x[0] + 0.4) * std::cos(1.1 * x[1] - 0.2);
    });
    FunctionCoefficient chi_c([](const Vector& x) {
      return std::cos(1.3 * x[0] - 0.6) * std::sin(0.9 * x[1] + 0.5);
    });
    FunctionCoefficient psi_c(
        [](const Vector& x) { return std::sin(0.8 * x[0] + 1.9 * x[1]); });
    GridFunction u0(&b.fes_u), v(&b.fes_u), w(&b.fes_u);
    GridFunction z0(&b.fes_zeta), chi(&b.fes_zeta), psi(&b.fes_zeta);
    u0.ProjectCoefficient(u_c);
    v.ProjectCoefficient(v_c);
    w.ProjectCoefficient(w_c);
    z0.ProjectCoefficient(z_c);
    z0 += p->ReferencePotential();
    chi.ProjectCoefficient(chi_c);
    psi.ProjectCoefficient(psi_c);
    const real_t gamma0 = 0.03, v_gamma = 0.7, w_gamma = -1.3;
    auto set = [&](real_t step, const GridFunction& du, const GridFunction& dz,
                   real_t dgamma) {
      p->Displacement() = u0;
      p->Displacement().Add(step, du);
      p->Potential() = z0;
      p->Potential().Add(step, dz);
      p->LevelShifts()(0) = gamma0 + step * dgamma;
    };
    const real_t h = 1e-4;
    auto derivative = [&](const GridFunction& du, const GridFunction& dz,
                          real_t dgamma, const GridFunction& with_u,
                          const GridFunction& with_z, real_t with_gamma) {
      auto at = [&](real_t step) {
        set(step, du, dz, dgamma);
        Vector a_u, a_zeta, a_gamma;
        p->Residual(a_u, a_zeta, a_gamma);
        return a_u * with_u + a_zeta * with_z + a_gamma(0) * with_gamma;
      };
      return (8.0 * (at(h) - at(-h)) - (at(2.0 * h) - at(-2.0 * h))) /
             (12.0 * h);
    };
    set(0.0, v, chi, v_gamma);
    auto& tangent = p->Tangent();
    auto form = [&](const GridFunction& first_u, const GridFunction& first_z,
                    real_t first_gamma, const GridFunction& second_u,
                    const GridFunction& second_z, real_t second_gamma) {
      Vector k_u, k_zeta;
      tangent.ApplyBlockOperator(second_u, second_z, k_u, k_zeta);
      k_u.Add(second_gamma, tangent.ProfileFluidColumnU(0));
      k_zeta.Add(second_gamma, tangent.ProfileFluidColumnZeta(0));
      const real_t k_gamma = tangent.ProfileFluidColumnU(0) * second_u +
                             tangent.ProfileFluidColumnZeta(0) * second_z +
                             tangent.ProfileFluidBlock()(0, 0) * second_gamma;
      return k_u * first_u + k_zeta * first_z + k_gamma * first_gamma;
    };
    const real_t vKw = form(v, chi, v_gamma, w, psi, w_gamma);
    const real_t wKv = form(w, psi, w_gamma, v, chi, v_gamma);
    const real_t dr = derivative(w, psi, w_gamma, v, chi, v_gamma);
    const real_t dr_transposed = derivative(v, chi, v_gamma, w, psi, w_gamma);
    std::cout << (c.symmetric ? "the Maxwell law" : "with the power law")
              << ": v K w " << vKw << " against " << dr << ", w K v " << wKv
              << " against " << dr_transposed << "\n";
    EXPECT_NEAR(dr, vKw, 1e-6 * std::abs(vKw));
    EXPECT_NEAR(dr_transposed, wKv, 1e-6 * std::abs(wKv));
    if (c.symmetric) {
      EXPECT_NEAR(wKv, vKw, 1e-9 * std::abs(vKw));
    } else {
      EXPECT_GT(std::abs(wKv - vKw), 1e-5 * std::abs(vKw));
      EXPECT_NEAR(dr_transposed - dr, wKv - vKw,
                  1e-2 * std::abs(wKv - vKw));
    }
  }
}

TEST(GravitatingHistory, TheTwoElasticLimits) {
  const int dim = 2;
  HistoryBody b(dim, 2);
  FunctionCoefficient sigma([](const Vector& x) { return Load(x, 0.02); });
  // The quadratic law with the unrelaxed tensor, and with the long-term
  // one.
  QuadraticMaterialLaw unrelaxed(dim, b.C_unrelaxed, &b.T0);
  QuadraticMaterialLaw long_term(dim, b.C_long, &b.T0);
  auto at_once = b.Problem(unrelaxed, &sigma);
  auto at_last = b.Problem(long_term, &sigma);
  ASSERT_TRUE(at_once->Solve());
  ASSERT_TRUE(at_last->Solve());

  StageLaw stage(b.maxwell);
  auto p = b.Problem(stage, &sigma);
  InternalVariableEvolution evolution(*p, stage);
  Vector alpha;
  evolution.ReferenceState(alpha);
  ASSERT_TRUE(evolution.SolveAt(alpha));
  const real_t first = RelDiff(p->Displacement(), at_once->Displacement());
  const real_t first_shift =
      p->LevelShifts()(0) / at_once->LevelShifts()(0) - 1.0;
  // Steps long against the relaxation time.
  BackwardEulerSolver solver;
  solver.Init(evolution);
  real_t t = 0.0, dt = 1e7 * kTau;
  for (int k = 0; k < 2; k++) {
    solver.Step(alpha, t, dt);
  }
  const real_t last = RelDiff(p->Displacement(), at_last->Displacement());
  const real_t last_shift =
      p->LevelShifts()(0) / at_last->LevelShifts()(0) - 1.0;
  const real_t between =
      RelDiff(at_last->Displacement(), at_once->Displacement());
  std::cout << "the elastic limits: at the reference state u differs from "
               "the unrelaxed body's by "
            << first << " (the shift " << first_shift
            << "), after long steps from the long-term body's by " << last
            << " (the shift " << last_shift
            << "); the two bodies differ by " << between << "\n";
  EXPECT_LT(first, 1e-8);
  EXPECT_LT(std::abs(first_shift), 1e-8);
  EXPECT_LT(last, 1e-6);
  EXPECT_LT(std::abs(last_shift), 1e-6);
  EXPECT_GT(between, 1e-2);
  EXPECT_EQ(evolution.SolveFailures(), 0);
}

// The same two limits on a body at rest in a turning frame (two
// dimensions, the centrifugal potential applied, the reference the
// turning disc's): the rotation is in the static problem, and a history
// beside it changes nothing of how the two meet.
TEST(GravitatingHistory, TheTwoElasticLimitsOfATurningBody) {
  const int dim = 2;
  HistoryBody b(dim, 2, 0, 1.0);
  HistoryBody still(dim, 2);
  FunctionCoefficient sigma([](const Vector& x) { return Load(x, 0.02); });
  QuadraticMaterialLaw unrelaxed(dim, b.C_unrelaxed, &b.T0);
  QuadraticMaterialLaw long_term(dim, b.C_long, &b.T0);
  auto at_once = b.Problem(unrelaxed, &sigma);
  auto at_last = b.Problem(long_term, &sigma);
  ASSERT_TRUE(at_once->Solve());
  ASSERT_TRUE(at_last->Solve());

  StageLaw stage(b.maxwell);
  auto p = b.Problem(stage, &sigma);
  // The reference is a solution with the history's reference state.
  {
    StageLaw unloaded_stage(b.maxwell);
    auto unloaded = b.Problem(unloaded_stage);
    QuadratureFunction start(&unloaded->LawSpace(), b.maxwell.NumInternal());
    start = 0.0;
    unloaded_stage.SetStart(start);
    unloaded_stage.SetWeight(0.9);
    Vector r_u, r_zeta, r_gamma;
    unloaded->Residual(r_u, r_zeta, r_gamma);
    EXPECT_LT(r_u.Normlinf(), 1e-11);
    EXPECT_LT(r_zeta.Normlinf(), 1e-11);
  }
  InternalVariableEvolution evolution(*p, stage);
  Vector alpha;
  evolution.ReferenceState(alpha);
  ASSERT_TRUE(evolution.SolveAt(alpha));
  const real_t first = RelDiff(p->Displacement(), at_once->Displacement());
  BackwardEulerSolver solver;
  solver.Init(evolution);
  real_t t = 0.0, dt = 1e7 * kTau;
  for (int k = 0; k < 2; k++) {
    solver.Step(alpha, t, dt);
  }
  const real_t last = RelDiff(p->Displacement(), at_last->Displacement());
  // The rotation is seen: the body at rest under the same load is
  // another.
  QuadraticMaterialLaw still_law(dim, still.C_unrelaxed, &still.T0);
  auto at_rest = still.Problem(still_law, &sigma);
  ASSERT_TRUE(at_rest->Solve());
  const real_t rotation =
      RelDiff(at_once->Displacement(), at_rest->Displacement());
  std::cout << "a turning body: at the reference state u differs from the "
               "unrelaxed body's by "
            << first << ", after long steps from the long-term body's by "
            << last << "; the rotation changes the unrelaxed body's response "
               "by "
            << rotation << "\n";
  EXPECT_LT(first, 1e-8);
  EXPECT_LT(last, 1e-6);
  EXPECT_GT(rotation, 1e-3);
  EXPECT_EQ(evolution.SolveFailures(), 0);
}

// The functional at the state is the stored energy at the stage's
// internal variables with the potential's, the fluid's and the load's
// parts, stationary in the potential and the fluid's shift at a solved
// state. Under a load that is held the steps of backward Euler take it
// down, from the unrelaxed state on, by less each time.
TEST(GravitatingHistory, TheFunctionalFallsUnderAHeldLoad) {
  const int dim = 2;
  for (const real_t omega2 : {0.0, 0.05}) {
    HistoryBody b(dim, 2, 0, omega2);
    FunctionCoefficient sigma([](const Vector& x) { return Load(x, 0.02); });
    StageLaw stage(b.maxwell);
    auto p = b.Problem(stage, &sigma);
    InternalVariableEvolution evolution(*p, stage);
    Vector alpha;
    evolution.ReferenceState(alpha);
    ASSERT_TRUE(evolution.SolveAt(alpha));
    real_t last = p->Energy(), fall = 0.0;
    BackwardEulerSolver solver;
    solver.Init(evolution);
    real_t t = 0.0;
    for (int k = 0; k < 4; k++) {
      real_t dt = 0.5;
      solver.Step(alpha, t, dt);
      ASSERT_EQ(evolution.SolveFailures(), 0);
      const real_t now = p->Energy();
      std::cout << "omega^2 " << omega2 << ", t " << t
                << ": the functional changes by " << now - last << "\n";
      EXPECT_LT(now, last);
      // Well above the rounding of the functional's value.
      EXPECT_GT(last - now, 1e-9 * std::abs(now));
      if (k > 0) {
        EXPECT_LT(last - now, fall);
      }
      fall = last - now;
      last = now;
    }
  }
}

namespace {

// A law that counts how often it is asked at a point.
class CountingLaw : public MaterialLaw {
 public:
  explicit CountingLaw(MaterialLaw& law)
      : MaterialLaw(law.SpaceDim()), law_(&law) {}
  real_t Evaluate(ElementTransformation& T, const IntegrationPoint& ip,
                  const Vector& e, Vector* S, DenseMatrix* tangent) override {
    count++;
    return law_->Evaluate(T, ip, e, S, tangent);
  }
  long count = 0;

 private:
  MaterialLaw* law_;
};

}  // namespace

// The two ways to the law: at all the points at once, and asked at each
// point by each coefficient. At a state that is not the reference the
// three residuals, the energy and the tangent's action; then a solve
// under a load from the reference, the fields, the fluid's shift, the
// corrections and, with a history, the internal variables read off.
TEST(GravitatingLawAtPoints, TheTwoWaysAgree) {
  const int dim = 2;
  HistoryBody b(dim, 2);
  FunctionCoefficient sigma([](const Vector& x) { return Load(x, 0.03); });
  QuadraticMaterialLaw elastic(dim, b.C_unrelaxed, &b.T0);
  struct Case {
    MaterialLaw* law;
    InternalVariableLaw* with_history;
  };
  for (const auto& c : {Case{&elastic, nullptr}, Case{nullptr, &b.maxwell},
                        Case{nullptr, &b.with_power}}) {
    struct Side {
      std::unique_ptr<StageLaw> stage;
      std::unique_ptr<QuasiStaticSelfGravitatingProblem> problem;
      QuadratureFunction start, record;
      Vector r_u, r_zeta, r_gamma, k_u, k_zeta;
      real_t energy = 0.0;
    };
    Side sides[2];
    for (int k = 0; k < 2; k++) {
      auto& side = sides[k];
      auto* law = c.law;
      if (c.with_history) {
        side.stage = std::make_unique<StageLaw>(*c.with_history);
        law = side.stage.get();
      }
      side.problem = b.Problem(*law, &sigma);
      side.problem->SetLawAtPoints(k == 0);
      ASSERT_EQ(side.problem->LawIsAtPoints(), k == 0);
      if (c.with_history) {
        const int n = c.with_history->NumInternal();
        side.start.SetSpace(&side.problem->LawSpace(), n);
        side.record.SetSpace(&side.problem->LawSpace(), n);
        FillByPlace(side.start, 5e-3, 0.4);
        side.stage->SetStart(side.start);
        side.stage->SetWeight(0.9);
      }
    }

    VectorFunctionCoefficient u_c(
        dim, [](const Vector& x, Vector& u) { SmoothField(x, u, 0.02, 0.3); });
    VectorFunctionCoefficient w_c(
        dim, [](const Vector& x, Vector& u) { SmoothField(x, u, 1.0, 2.7); });
    FunctionCoefficient z_c([](const Vector& x) {
      return 0.05 * std::sin(1.7 * x[0] + 0.4) * std::cos(1.1 * x[1] - 0.2);
    });
    FunctionCoefficient psi_c(
        [](const Vector& x) { return std::sin(0.8 * x[0] + 1.9 * x[1]); });
    GridFunction w(&b.fes_u), psi(&b.fes_zeta);
    w.ProjectCoefficient(w_c);
    psi.ProjectCoefficient(psi_c);
    for (auto& side : sides) {
      auto& p = *side.problem;
      p.Displacement().ProjectCoefficient(u_c);
      p.Potential().ProjectCoefficient(z_c);
      p.Potential() += p.ReferencePotential();
      p.LevelShifts()(0) = 0.03;
      p.Residual(side.r_u, side.r_zeta, side.r_gamma);
      side.energy = p.Energy();
      p.Tangent().ApplyBlockOperator(w, psi, side.k_u, side.k_zeta);
    }
    EXPECT_LT(RelDiff(sides[0].r_u, sides[1].r_u), 1e-12);
    EXPECT_LT(RelDiff(sides[0].r_zeta, sides[1].r_zeta), 1e-12);
    EXPECT_NEAR(sides[0].r_gamma(0), sides[1].r_gamma(0),
                1e-12 * std::abs(sides[1].r_gamma(0)));
    EXPECT_NEAR(sides[0].energy, sides[1].energy,
                1e-12 * std::abs(sides[1].energy));
    EXPECT_LT(RelDiff(sides[0].k_u, sides[1].k_u), 1e-12);
    EXPECT_LT(RelDiff(sides[0].k_zeta, sides[1].k_zeta), 1e-12);

    for (auto& side : sides) {
      auto& p = *side.problem;
      p.Displacement() = 0.0;
      p.Potential() = p.ReferencePotential();
      p.LevelShifts() = 0.0;
      ASSERT_TRUE(p.Solve());
      if (c.with_history) {
        ASSERT_TRUE(p.EvaluateLaw());
        side.record = side.stage->LastInternalVariables();
      }
    }
    auto& at_points = *sides[0].problem;
    auto& at_each = *sides[1].problem;
    const auto& steps = at_points.Corrections();
    const auto& steps_each = at_each.Corrections();
    ASSERT_EQ(steps.size(), steps_each.size());
    for (std::size_t k = 0; k < steps.size(); k++) {
      if (steps_each[k] > 1e-8 * steps_each[0]) {
        EXPECT_NEAR(steps[k], steps_each[k], 1e-5 * steps_each[k]);
      }
    }
    EXPECT_GT(at_each.Displacement().Norml2(), 1e-4);
    EXPECT_LT(RelDiff(at_points.Displacement(), at_each.Displacement()), 1e-9);
    EXPECT_LT(RelDiff(at_points.Potential(), at_each.Potential()), 1e-10);
    EXPECT_NEAR(at_points.LevelShifts()(0), at_each.LevelShifts()(0),
                1e-9 * std::abs(at_each.LevelShifts()(0)));
    if (c.with_history) {
      Vector moved(sides[1].record), apart(sides[0].record);
      moved -= sides[1].start;
      apart -= sides[1].record;
      EXPECT_GT(moved.Normlinf(), 1e-4);
      EXPECT_LT(apart.Normlinf(), 1e-10);
    }
  }
}

// At the points the law is asked once a point at each state of a solve,
// beside the two evaluations of the reference; asked by each
// coefficient it is asked several times over.
TEST(GravitatingLawAtPoints, TheLawIsAskedOnceAPointAtAState) {
  const int dim = 2;
  HistoryBody b(dim, 2);
  FunctionCoefficient sigma([](const Vector& x) { return Load(x, 0.03); });
  QuadraticMaterialLaw elastic(dim, b.C_unrelaxed, &b.T0);
  long counts[2];
  int iterations[2], points = 0;
  for (const bool at_points : {true, false}) {
    CountingLaw law(elastic);
    auto p = b.Problem(law, &sigma);
    p->SetLawAtPoints(at_points);
    points = p->LawSpace().GetSize();
    ASSERT_TRUE(p->Solve());
    counts[at_points ? 0 : 1] = law.count;
    iterations[at_points ? 0 : 1] = p->Iterations();
  }
  std::cout << points << " points, " << iterations[0]
            << " iterations: the law asked " << counts[0]
            << " times at the points, " << counts[1]
            << " times by the coefficients\n";
  EXPECT_EQ(iterations[0], iterations[1]);
  // The reference's imbalance, the reference's stress at the points,
  // and each iteration's state.
  EXPECT_EQ(counts[0], static_cast<long>(points) * (2 + iterations[0]));
  EXPECT_GE(counts[1], 2 * counts[0]);
}

// A stage that does not converge at a point fails the solve.
TEST(GravitatingLawAtPoints, AStageThatFailsFailsTheSolve) {
  const int dim = 2;
  HistoryBody b(dim, 2);
  FunctionCoefficient sigma([](const Vector& x) { return Load(x, 0.03); });
  StageLaw stage(b.with_power);
  stage.Options().max_iterations = 1;
  auto p = b.Problem(stage, &sigma);
  QuadratureFunction start(&p->LawSpace(), b.with_power.NumInternal());
  FillByPlace(start, 5e-3, 0.4);
  stage.SetStart(start);
  stage.SetWeight(0.9);
  EXPECT_FALSE(p->Solve());
  stage.Options() = StageOptions();
  p->Displacement() = 0.0;
  p->Potential() = p->ReferencePotential();
  p->LevelShifts() = 0.0;
  EXPECT_TRUE(p->Solve());
}

// The power law at loads of the size of GIA's, on the body under its
// own pressure: steps in time go through, the relaxation times set by a
// stress of the load's size. (With the stress's norm formed from the
// whole stress the stage's solve stalled at such loads.)
TEST(GravitatingHistory, ThePowerLawAtSmallLoads) {
  const int dim = 2;
  for (const real_t size : {1e-4, 1e-6}) {
    HistoryBody b(dim, 2);
    b.mu0.constant = 5.0 * size;
    FunctionCoefficient sigma(
        [size](const Vector& x) { return Load(x, size); });
    StageLaw stage(b.with_power);
    auto p = b.Problem(stage, &sigma);
    // (Above the floor of rounding of Newton's method at these loads.)
    p->Options().rel_tol = 1e-8;
    InternalVariableEvolution evolution(*p, stage);
    evolution.SetAbortOnSolveFailure(false);
    Vector alpha;
    evolution.ReferenceState(alpha);
    BackwardEulerSolver solver;
    solver.Init(evolution);
    real_t t = 0.0, dt = 0.5;
    solver.Step(alpha, t, dt);
    EXPECT_EQ(evolution.SolveFailures(), 0) << "at a load of " << size;
    // The internal variables have moved, by the load's order.
    EXPECT_GT(alpha.Normlinf(), 0.05 * size);
    EXPECT_LT(alpha.Normlinf(), 5.0 * size);
  }
}

TEST(GravitatingHistory, LoadsInTime) {
  const int dim = 2;
  HistoryBody b(dim, 2);
  QuadraticMaterialLaw law(dim, b.C_unrelaxed, &b.T0);
  FunctionCoefficient sigma([](const Vector& x, real_t t) {
    return Load(x, 0.01 * t);
  });
  auto p = b.Problem(law, &sigma);
  real_t shifts[2];
  int k = 0;
  for (const real_t t : {0.7, 2.0}) {
    p->SetTime(t);
    ASSERT_TRUE(p->Solve());
    FunctionCoefficient fixed([t](const Vector& x) { return Load(x, 0.01 * t); });
    auto fresh = b.Problem(law, &fixed);
    ASSERT_TRUE(fresh->Solve());
    // (The second solve starts from the first's state, the fresh one
    // from the reference: the two meet the solve's tolerance from
    // different sides.)
    EXPECT_LT(RelDiff(p->Displacement(), fresh->Displacement()), 1e-6);
    EXPECT_NEAR(p->LevelShifts()(0) / fresh->LevelShifts()(0), 1.0, 1e-6);
    shifts[k++] = fresh->LevelShifts()(0);
  }
  EXPECT_GT(std::abs(shifts[1]), 2.0 * std::abs(shifts[0]));
}

TEST(GravitatingHistory, OrdersInTime) {
  const int dim = 2;
  HistoryBody b(dim, 1);
  FunctionCoefficient sigma([](const Vector& x, real_t t) {
    return Load(x, 0.02 * (std::sin(1.3 * t) + 0.4 * t));
  });
  const real_t end = 1.0;
  for (auto* law : {static_cast<InternalVariableLaw*>(&b.maxwell),
                    static_cast<InternalVariableLaw*>(&b.with_power)}) {
    StageLaw stage(*law);
    auto p = b.Problem(stage, &sigma);
    InternalVariableEvolution evolution(*p, stage);
    const int n = law->NumInternal();
    auto march = [&](ODESolver&& solver, int steps) {
      Vector alpha;
      evolution.ReferenceState(alpha);
      p->Displacement() = 0.0;
      p->Potential() = p->ReferencePotential();
      p->LevelShifts() = 0.0;
      solver.Init(evolution);
      real_t t = 0.0, dt = end / steps;
      for (int k = 0; k < steps; k++) {
        solver.Step(alpha, t, dt);
      }
      return alpha;
    };
    const Vector reference = march(SDIRK33Solver(), 24);
    const real_t size = PointNorm(evolution.Space(), reference, n);
    ASSERT_GT(size, 1e-5);
    auto error = [&](const Vector& alpha) {
      Vector difference(alpha);
      difference -= reference;
      return PointNorm(evolution.Space(), difference, n) / size;
    };
    const real_t first = std::log2(error(march(BackwardEulerSolver(), 4)) /
                                   error(march(BackwardEulerSolver(), 8)));
    const real_t third_coarse = error(march(SDIRK33Solver(), 2));
    const real_t third_fine = error(march(SDIRK33Solver(), 4));
    const real_t third = std::log2(third_coarse / third_fine);
    std::cout << (law == &b.maxwell ? "the Maxwell law" : "with the power law")
              << ": backward Euler order " << first << ", SDIRK33 order "
              << third << " (error " << third_fine << "); "
              << evolution.NumSolves() << " static solves\n";
    EXPECT_NEAR(first, 1.0, 0.2);
    EXPECT_NEAR(third, 3.0, 0.5);
    EXPECT_EQ(evolution.SolveFailures(), 0);
  }
}

// Three dimensions, with the fluid core, a thin ocean and ice that grows
// in time from the ocean's water (SetIce, its second coefficient in
// time): three steps of backward Euler.
TEST(GravitatingHistory, AFluidCoreAnOceanAndIceInTime) {
  const int dim = 3;
  HistoryBody b(dim, 1);
  const real_t g = b.model.q.back() / (kR * kR);
  FunctionCoefficient depth([](const Vector& x) {
    const real_t r = x.Norml2();
    return 0.03 * (-x[2] / r + 0.3 * x[0] * x[1] / (r * r));
  });
  ConstantCoefficient gravity(g);
  FunctionCoefficient none([](const Vector&) { return 0.0; });
  // A cap on the land of the north, growing.
  FunctionCoefficient cap([](const Vector& x, real_t t) {
    const real_t m =
        std::max((0.8 * x[2] + 0.6 * x[0]) / x.Norml2() - 0.5, real_t(0));
    return 0.01 * t * m * m;
  });
  StageLaw stage(b.maxwell);
  auto p = b.Problem(stage);
  p->SetOcean(depth, gravity, 0.4, b.surface);
  p->SetIce(none, cap);
  InternalVariableEvolution evolution(*p, stage);
  Vector alpha;
  evolution.ReferenceState(alpha);
  BackwardEulerSolver solver;
  solver.Init(evolution);
  real_t t = 0.0, dt = 0.5;
  real_t area = p->OceanArea(), state = 0.0;
  const real_t first_area = area;
  for (int k = 0; k < 3; k++) {
    solver.Step(alpha, t, dt);
    Vector r_u, r_zeta, r_gamma;
    p->Residual(r_u, r_zeta, r_gamma);
    // The ice's mass now, on the surface.
    real_t ice_mass = 0.0;
    for (int be = 0; be < b.body.GetNBE(); be++) {
      if (!b.surface[b.body.GetBdrAttribute(be) - 1]) {
        continue;
      }
      auto* T = b.body.GetBdrElementTransformation(be);
      const IntegrationRule& rule = IntRules.Get(T->GetGeometryType(), 8);
      for (int q = 0; q < rule.GetNPoints(); q++) {
        const IntegrationPoint& ip = rule.IntPoint(q);
        T->SetIntPoint(&ip);
        ice_mass += ip.weight * T->Weight() * cap.Eval(*T, ip);
      }
    }
    const real_t now = PointNorm(evolution.Space(), alpha,
                                 b.maxwell.NumInternal());
    std::cout << "t = " << t << ": the ocean's area " << p->OceanArea()
              << ", the sea level's change over g " << p->SeaLevel() / g
              << "; the water's row over the ice's mass "
              << p->SeaResidual() / ice_mass << ", the fluid's over its mass "
              << r_gamma(0) / p->FluidMasses()(0)
              << "; the internal variables' size " << now << "; "
              << p->Iterations() << " iterations\n";
    EXPECT_LT(std::abs(p->SeaResidual()), 1e-8 * ice_mass);
    EXPECT_LT(std::abs(r_gamma(0)), 1e-9 * p->FluidMasses()(0));
    EXPECT_LT(p->OceanArea(), area);
    EXPECT_GT(now, state);
    area = p->OceanArea();
    state = now;
  }
  EXPECT_LT(area, 0.99 * first_area);
  EXPECT_LT(p->SeaLevel(), 0.0);
  EXPECT_EQ(evolution.SolveFailures(), 0);
}
