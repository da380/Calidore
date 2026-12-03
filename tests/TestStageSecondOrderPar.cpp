/*
  Parallel tests of the second-order adjoint of a run taken by one of
  mfem's diagonally implicit Runge-Kutta solvers
  (stage_second_order.hpp). Run with 1, 2 and 4 ranks; a standalone MPI
  program that fails if any check does.

  A free body of curved elements under traction, a Maxwell body whose
  rigidity and relaxation time vary, through steps of two sizes; the
  stiffness assembled, the internal variables at the points of its rule.
  Directions in kappa, in the branch's mu and in its eta, each its own
  blob. Of the Hessian-vector product H[v, delta]:

  - against central differences along v of the first-order adjoint's
    derivative along delta (the forward run and the adjoint again at the
    model moved either way along v);
  - its symmetry, H[v, delta] = H[delta, v], the two from different
    derivative sweeps.

  Tetrahedra of order 2 and hexahedra of order 2; the two-stage solver
  (SDIRK23Solver(2)) on all nine pairs of directions, an observation at
  the end; the same with an observation continuous in time, by the nodes'
  trapezoid and by the solver's own quadrature; the other solvers on the
  pairs with eta.
*/

#include <mpi.h>

#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "Calidore.hpp"
#include "mfem.hpp"

using namespace mfem;
using namespace Calidore;

namespace {

using VO = ViscoelasticOperator;

int num_checks = 0;
int num_fails = 0;

void Check(double err, double tol, const std::string& what) {
  num_checks++;
  if (!(err <= tol)) {
    num_fails++;
    if (Mpi::Root()) {
      std::cout << "FAIL: " << what << "  (err = " << err << ", tol = " << tol
                << ")\n";
    }
  }
}

const bool verbose = std::getenv("CALIDORE_TEST_VERBOSE") != nullptr;

struct Bumped {
  std::unique_ptr<SumCoefficient> one_plus;
  std::unique_ptr<ProductCoefficient> value;
};
Bumped Bump(Coefficient& m0, Coefficient& chi, real_t s) {
  Bumped b;
  b.one_plus = std::make_unique<SumCoefficient>(1.0, chi, 1.0, s);
  b.value = std::make_unique<ProductCoefficient>(m0, *b.one_plus);
  return b;
}

struct Scheme {
  std::string name;
  std::function<std::unique_ptr<ODESolver>()> solver;
  DirkTableau tableau;
};

void Jiggle(const Vector& x, Vector& y) {
  y = x;
  y[0] += 0.05 * std::sin(3.0 * x[1]) * x[2];
  y[1] += 0.04 * std::sin(2.5 * x[2] + 0.3) * x[0];
  y[2] += 0.05 * std::sin(2.0 * x[0] + 0.7) * x[1];
}

void Pull(const Vector& x, Vector& t) {
  t = 0.0;
  if (std::abs(x[2] - 0.5) > 0.4) {
    t[2] = (2.0 * x[2] - 1.0) * (1.0 + 0.3 * x[0]);
  }
}

void Opening(const Vector& x, Vector& t) {
  t = 0.0;
  if (std::abs(x[1] - 0.5) > 0.4) {
    t[1] = (2.0 * x[1] - 1.0) * (1.0 + 0.5 * x[0] * x[2]);
  }
}

void Run(bool tetrahedra) {
  const int dim = 3, order = 2;
  const std::string label =
      tetrahedra ? "curved tetrahedra" : "curved hexahedra";
  auto smesh = Mesh::MakeCartesian3D(
      2, 2, 2, tetrahedra ? Element::TETRAHEDRON : Element::HEXAHEDRON);
  smesh.SetCurvature(2);
  smesh.Transform(Jiggle);
  ParMesh pmesh(MPI_COMM_WORLD, smesh);
  H1_FECollection fec(order, dim);
  ParFiniteElementSpace fes(&pmesh, &fec, dim);
  ConstantCoefficient kappa(2.0);
  FunctionCoefficient mu([](const Vector& x) { return 1.0 + 0.5 * x[2]; });
  // Relaxation times from 0.1 to 10 against steps of 0.4 and 0.8.
  FunctionCoefficient eta([](const Vector& x) {
    return (1.0 + 0.5 * x[2]) * std::pow(10.0, -1.0 + 1.5 * x[2] + 0.5 * x[0]);
  });
  Coefficient* base[] = {&kappa, &mu, &eta};
  const char* names[] = {"kappa", "mu", "eta"};
  // A blob a parameter, overlapping.
  FunctionCoefficient chi0([](const Vector& x) {
    const double dx = x[0] - 0.4, dy = x[1] - 0.55, dz = x[2] - 0.6;
    return std::exp(-(dx * dx + dy * dy + dz * dz) / 0.08);
  });
  FunctionCoefficient chi1([](const Vector& x) {
    const double dx = x[0] - 0.6, dy = x[1] - 0.4, dz = x[2] - 0.5;
    return std::exp(-(dx * dx + dy * dy + dz * dz) / 0.1);
  });
  FunctionCoefficient chi2([](const Vector& x) {
    const double dx = x[0] - 0.5, dy = x[1] - 0.6, dz = x[2] - 0.35;
    return std::exp(-(dx * dx + dy * dy + dz * dz) / 0.09);
  });
  Coefficient* chi[] = {&chi0, &chi1, &chi2};
  ProductCoefficient d0(kappa, chi0), d1(mu, chi1), d2(eta, chi2);
  Coefficient* dcoef[] = {&d0, &d1, &d2};
  auto direction = [&](int p) {
    TangentDirection dir;
    dir.mu.assign(1, nullptr);
    dir.eta.assign(1, nullptr);
    if (p == 0) dir.kappa = dcoef[0];
    if (p == 1) dir.mu[0] = dcoef[1];
    if (p == 2) dir.eta[0] = dcoef[2];
    return dir;
  };

  VectorFunctionCoefficient pull(3, Pull), opening(3, Opening);
  Vector zero(3);
  zero = 0.0;
  VectorConstantCoefficient none(zero);
  Array<int> all(pmesh.bdr_attributes.Max());
  all = 1;
  ParLinearForm g(&fes);
  g.AddBoundaryIntegrator(new VectorBoundaryLFIntegrator(opening), all);
  g.Assemble();
  g.HostRead();

  auto make = [&](const Calidore::Rheology& rheology, bool loaded) {
    auto p = std::make_unique<LinearQuasiStaticTractionProblem>(
        &fes, rheology,
        loaded ? static_cast<VectorCoefficient&>(pull)
               : static_cast<VectorCoefficient&>(none),
        all);
    p->SetRelTol(1e-13);
    return std::unique_ptr<LinearQuasiStaticProblem>(std::move(p));
  };
  const std::vector<real_t> steps = {0.4, 0.4, 0.8};
  real_t t_end = 0.0;
  for (real_t dt : steps) t_end += dt;
  auto forward = [&](VO& op, ODESolver& solver, StageTrajectory& trajectory) {
    solver.Init(op);
    Vector m(op.Height());
    m = 0.0;
    real_t t = 0.0;
    trajectory.Record(m, t);
    for (real_t dt : steps) {
      solver.Step(m, t, dt);
      trajectory.Record(m, t);
    }
  };

  AdjointForce force_end, force_cont;
  force_end.AddObservation(t_end, g);
  force_cont.AddContinuous(
      [&](real_t t, Vector& f) { f.Add(t / t_end, g); });

  // The first-order derivative along delta at the model moved by s along
  // v.
  auto gradient = [&](const Scheme& scheme, const AdjointForce& force,
                      bool stage_quadrature, int pv, real_t s, int pd) {
    auto kp = Bump(kappa, *chi[0], pv == 0 ? s : 0.0);
    auto mp = Bump(mu, *chi[1], pv == 1 ? s : 0.0);
    auto ep = Bump(eta, *chi[2], pv == 2 ? s : 0.0);
    RatioCoefficient tau(*ep.value, *mp.value);
    auto rheology =
        IsotropicMaxwellRheology::Maxwell(dim, *kp.value, *mp.value, tau);
    auto prob = make(rheology, true);
    VO op(*prob);
    StageTrajectory trajectory(op, scheme.tableau);
    auto solver = scheme.solver();
    forward(op, *solver, trajectory);
    auto twin = make(rheology, false);
    auto source_twin = make(rheology, false);
    DiscreteAdjointSolver discrete(*twin, *source_twin, trajectory,
                                   scheme.tableau);
    discrete.SetForce(force);
    discrete.SetStageQuadrature(stage_quadrature);
    Check(discrete.Run() ? 0.0 : 1.0, 0.0, "an adjoint run");
    return discrete.Directional(direction(pd));
  };

  auto test = [&](const Scheme& scheme, const AdjointForce& force,
                  bool stage_quadrature, const std::string& what,
                  const std::vector<int>& vs, const std::vector<int>& ds,
                  bool differences) {
    const std::string tag = label + ", " + scheme.name + ", " + what;
    RatioCoefficient tau0(eta, mu);
    auto rheology0 = IsotropicMaxwellRheology::Maxwell(dim, kappa, mu, tau0);
    auto prob = make(rheology0, true);
    VO op(*prob);
    Check(op.Collocated() ? 0.0 : 1.0, 0.0, tag + ": collocated");
    StageTrajectory trajectory(op, scheme.tableau);
    {
      auto solver = scheme.solver();
      forward(op, *solver, trajectory);
    }
    auto twin = make(rheology0, false);
    auto source_twin = make(rheology0, false);
    DiscreteAdjointSolver discrete(*twin, *source_twin, trajectory,
                                   scheme.tableau);
    discrete.SetForce(force);
    discrete.SetStageQuadrature(stage_quadrature);
    Check(discrete.Run() ? 0.0 : 1.0, 0.0, tag + ": the adjoint's run");

    real_t H[3][3];
    bool have[3][3] = {};
    for (const int pv : vs) {
      auto tangent_twin = make(rheology0, false);
      auto solver = scheme.solver();
      TangentLinearSolver tangent(*tangent_twin, trajectory, *solver);
      tangent.SetDirection(direction(pv));
      TangentStageRecord record;
      tangent.Operator()->SetStageRecord(&record);
      Check(tangent.Run() ? 0.0 : 1.0, 0.0, tag + ": the tangent's run");
      auto derivative_twin = make(rheology0, false);
      auto source_twin_v = make(rheology0, false);
      StageSecondOrderSolver second(discrete, *derivative_twin, *source_twin_v,
                                    trajectory, scheme.tableau,
                                    tangent.Trajectory(), record,
                                    direction(pv));
      Check(second.Run() ? 0.0 : 1.0, 0.0, tag + ": the derivative sweep");
      for (const int pd : ds) {
        auto source_twin_d = make(rheology0, false);
        H[pv][pd] = second.Directional(direction(pd), *source_twin_d);
        have[pv][pd] = true;
        if (!differences) continue;
        const real_t eps = 1e-3;
        const real_t fd =
            (gradient(scheme, force, stage_quadrature, pv, eps, pd) -
             gradient(scheme, force, stage_quadrature, pv, -eps, pd)) /
            (2.0 * eps);
        const double err = std::abs(H[pv][pd] / fd - 1.0);
        if (verbose && Mpi::Root()) {
          std::cout << tag << ", H[" << names[pv] << ", " << names[pd]
                    << "] = " << H[pv][pd] << ", differences " << fd
                    << " | ratio - 1 = " << err << "\n";
        }
        Check(err, 2e-5,
              tag + ": against differences, H[" + names[pv] + ", " +
                  names[pd] + "]");
      }
    }
    for (int a = 0; a < 3; a++) {
      for (int b = a + 1; b < 3; b++) {
        if (!have[a][b] || !have[b][a]) continue;
        const double err = std::abs(H[a][b] - H[b][a]) /
                           std::max(std::abs(H[a][b]), std::abs(H[b][a]));
        if (verbose && Mpi::Root()) {
          std::cout << tag << ", symmetry [" << names[a] << ", " << names[b]
                    << "]: " << H[a][b] << " and " << H[b][a] << " | " << err
                    << "\n";
        }
        Check(err, 1e-7,
              tag + ": symmetric in " + names[a] + " and " + names[b]);
      }
    }
  };

  const Scheme two_stage = {"SDIRK23(2)",
                            [] { return std::make_unique<SDIRK23Solver>(2); },
                            DirkTableau::SDIRK23(2)};
  const std::vector<Scheme> others = {
      {"backward Euler", [] { return std::make_unique<BackwardEulerSolver>(); },
       DirkTableau::BackwardEuler()},
      {"implicit midpoint",
       [] { return std::make_unique<ImplicitMidpointSolver>(); },
       DirkTableau::ImplicitMidpoint()},
      {"SDIRK33", [] { return std::make_unique<SDIRK33Solver>(); },
       DirkTableau::SDIRK33()},
  };
  test(two_stage, force_end, false, "end", {0, 1, 2}, {0, 1, 2}, true);
  if (!tetrahedra) return;
  test(two_stage, force_cont, false, "continuous at the nodes", {1, 2}, {1, 2},
       true);
  test(two_stage, force_cont, true, "continuous at the stages", {1, 2}, {1, 2},
       true);
  for (const Scheme& scheme : others) {
    test(scheme, force_end, false, "end", {1, 2}, {1, 2}, true);
  }
}

}  // namespace

int main(int argc, char* argv[]) {
  Mpi::Init(argc, argv);
  Hypre::Init();
  Device device("cpu");
  const std::string only = argc > 1 ? argv[1] : "";
  if (only.empty() || only == "tetrahedra") Run(true);
  if (only.empty() || only == "hexahedra") Run(false);
  if (Mpi::Root()) {
    std::cout << num_checks - num_fails << " of " << num_checks
              << " checks passed\n";
  }
  return num_fails == 0 ? 0 : 1;
}
