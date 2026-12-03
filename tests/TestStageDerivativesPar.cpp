/*
  Parallel tests of the tangent and the discrete adjoint of a run taken by
  one of mfem's diagonally implicit Runge-Kutta solvers
  (stage_trajectory.hpp). Run with 1, 2 and 4 ranks; a standalone MPI
  program that fails if any check does.

  The forward run is the solver's own on a ViscoelasticOperator, recorded
  stage by stage. The tangent is the same solver on the tangent operator;
  the discrete adjoint is the transposed sweep with the solver's table.
  Of each: the tangent's derivative against central differences of the
  forward run, and the discrete adjoint's against the tangent's (which is
  also the check that the table entered here is the solver's); the
  adjoint's derivative along a load against the solver's own run under
  that load (the problem is linear in it), on the ball also as the load
  duals paired with the load; and the kernels as dual vectors against the
  adjoint's derivative along a nodal direction.

  - A free body of curved hexahedra under traction, a Maxwell body whose
    rigidity and relaxation time vary, through steps of two sizes;
    an observation at the end and one continuous in time; directions in
    kappa, in the branch's mu and in its eta. The two-stage solver
    (SDIRK23Solver(2)) on three routes: assembled, the stiffness with no
    matrix on the integrators' own rules, and on a named rule with the
    internal variables collocated; the other solvers on the last. Also
    assembled on a named rule, where the internal variables are at the
    rule's points and their elimination in a step is exact. The
    record of the run keeps the stages' states, or forms them from the
    solver's table (which checks the table as the run is recorded).
  - The same body of curved tetrahedra (order 2): assembled, on the
    integrators' own rules and on a named rule with the internal
    variables at its points (RuleNodalElement), all the solvers.
  - The self-gravitating mixed problem on the ball of tetrahedra with
    nothing assembled, the two-stage solver.
  - The same on the cubed sphere of hexahedra, nothing assembled, on a
    named rule with the internal variables collocated.

  The device is CALIDORE_TEST_DEVICE (cpu if unset; cuda, ceed-cpu, ...). An
  argument picks one case: "hexahedra", "tetrahedra", "ball" or "cubed".
*/

#include <mpi.h>

#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <memory>
#include <numbers>
#include <string>
#include <vector>

#include "Calidore.hpp"
#include "MixedProblemTestCommon.hpp"
#include "mfem.hpp"

using namespace mfem;
using namespace Calidore;
using namespace self_grav_test;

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

// <g, u> over all ranks, g a rank's partial sums.
double Pair(const Vector& g, const GridFunction& u) {
  auto* fes = static_cast<ParFiniteElementSpace*>(
      const_cast<FiniteElementSpace*>(u.FESpace()));
  Vector gt(fes->GetTrueVSize()), ut(fes->GetTrueVSize());
  fes->GetProlongationMatrix()->MultTranspose(g, gt);
  u.GetTrueDofs(ut);
  return InnerProduct(fes->GetComm(), gt, ut);
}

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

Scheme TwoStage() {
  return {"SDIRK23(2)", [] { return std::make_unique<SDIRK23Solver>(2); },
          DirkTableau::SDIRK23(2)};
}

std::vector<Scheme> OtherSchemes() {
  return {
      {"backward Euler", [] { return std::make_unique<BackwardEulerSolver>(); },
       DirkTableau::BackwardEuler()},
      {"implicit midpoint",
       [] { return std::make_unique<ImplicitMidpointSolver>(); },
       DirkTableau::ImplicitMidpoint()},
      {"SDIRK23(1)", [] { return std::make_unique<SDIRK23Solver>(1); },
       DirkTableau::SDIRK23(1)},
      {"SDIRK33", [] { return std::make_unique<SDIRK33Solver>(); },
       DirkTableau::SDIRK33()},
  };
}

struct Case {
  std::string label;
  // (rheology, loaded or a zero-load twin, route) -> a problem.
  std::function<std::unique_ptr<LinearQuasiStaticProblem>(
      const Calidore::Rheology&, bool, int)>
      make;
  Coefficient *kappa, *mu, *eta, *chi;
  std::vector<real_t> steps;
  const Vector* g;  // the observation's dual, displacement rows
  bool continuous = false;
  // The load's direction: (rheology, route, load) -> a twin whose own load
  // is the direction. With load_shape, the load handed over is that shape
  // as a field of the load duals' space times a ramp in time, and the load
  // duals are checked on the boundary marked in surface; without, the twin
  // has a load of its own.
  std::function<std::unique_ptr<LinearQuasiStaticProblem>(
      const Calidore::Rheology&, int, Coefficient*)>
      make_load;
  Coefficient* load_shape = nullptr;
  const Array<int>* surface = nullptr;
  bool kernels = true;
  // The tolerance of the tangent against differences: the differences'
  // own noise is what it must clear.
  real_t fd_tol = 1e-5;
};

// The solver's own run; the node's displacement the unrelaxed solve for
// its state (as StageTrajectory records it).
void Forward(VO& op, ODESolver& solver, const std::vector<real_t>& steps,
             StageTrajectory* trajectory) {
  solver.Init(op);
  Vector m(op.Height());
  m = 0.0;
  real_t t = 0.0;
  if (trajectory) trajectory->Record(m, t);
  for (real_t dt : steps) {
    solver.Step(m, t, dt);
    if (trajectory) trajectory->Record(m, t);
  }
  if (!trajectory) {
    op.InvalidateDisplacement();
    Check(op.SolveElastic(m, t) ? 0.0 : 1.0, 0.0, "a forward solve");
  }
}

void Run(const Case& c, const Scheme& scheme, int route,
         const std::vector<int>& fd_dirs, bool compact) {
  const int dim = 3;
  const real_t eps = 1e-3;
  const char* names[] = {"kappa", "mu", "eta"};
  const std::string label = c.label + ", " + scheme.name + ", route " +
                            std::to_string(route) +
                            (compact ? ", states from the table" : "");
  real_t t_end = 0.0;
  for (real_t dt : c.steps) t_end += dt;
  auto direction = [&](int p, ProductCoefficient& d) {
    TangentDirection dir;
    dir.mu.assign(1, nullptr);
    dir.eta.assign(1, nullptr);
    if (p == 0) dir.kappa = &d;
    if (p == 1) dir.mu[0] = &d;
    if (p == 2) dir.eta[0] = &d;
    return dir;
  };
  auto objective = [&](int p, real_t s) {
    auto kp = Bump(*c.kappa, *c.chi, p == 0 ? s : 0.0);
    auto mp = Bump(*c.mu, *c.chi, p == 1 ? s : 0.0);
    auto ep = Bump(*c.eta, *c.chi, p == 2 ? s : 0.0);
    RatioCoefficient tau(*ep.value, *mp.value);
    auto rheology =
        IsotropicMaxwellRheology::Maxwell(dim, *kp.value, *mp.value, tau);
    auto prob = c.make(rheology, true, route);
    VO op(*prob);
    auto solver = scheme.solver();
    Forward(op, *solver, c.steps, nullptr);
    return Pair(*c.g, prob->Displacement());
  };

  RatioCoefficient tau0(*c.eta, *c.mu);
  auto rheology0 =
      IsotropicMaxwellRheology::Maxwell(dim, *c.kappa, *c.mu, tau0);
  auto prob = c.make(rheology0, true, route);
  VO op(*prob);
  // The record with the stages' states kept, or with them formed from the
  // table.
  std::unique_ptr<StageTrajectory> record =
      compact ? std::make_unique<StageTrajectory>(op, scheme.tableau)
              : std::make_unique<StageTrajectory>(op);
  StageTrajectory& trajectory = *record;
  {
    auto solver = scheme.solver();
    Forward(op, *solver, c.steps, &trajectory);
  }
  Check(trajectory.NumStages(0) == scheme.tableau.Stages() ? 0.0 : 1.0, 0.0,
        label + ": the stages recorded are the table's");

  AdjointForce force_end, force_cont;
  force_end.AddObservation(t_end, *c.g);
  force_cont.AddContinuous(
      [&](real_t t, Vector& f) { f.Add(t / t_end, *c.g); });
  const AdjointForce* forces[] = {&force_end, &force_cont};
  const char* fnames[] = {"end", "continuous"};
  const int nf = c.continuous ? 2 : 1;

  std::vector<std::vector<real_t>> tangent_dJ(3, std::vector<real_t>(nf));
  for (int p = 0; p < 3; p++) {
    ProductCoefficient d(p == 0 ? *c.kappa : p == 1 ? *c.mu : *c.eta, *c.chi);
    auto twin = c.make(rheology0, false, route);
    auto solver = scheme.solver();
    TangentLinearSolver tangent(*twin, trajectory, *solver);
    tangent.SetDirection(direction(p, d));
    Check(tangent.Run() ? 0.0 : 1.0, 0.0, label + ": the tangent's run");
    for (int f = 0; f < nf; f++) tangent_dJ[p][f] = tangent.Pair(*forces[f]);
  }
  for (const int p : fd_dirs) {
    const real_t fd = (objective(p, eps) - objective(p, -eps)) / (2.0 * eps);
    const double err = std::abs(tangent_dJ[p][0] / fd - 1.0);
    if (verbose && Mpi::Root()) {
      std::cout << label << ", " << names[p] << ": tangent " << tangent_dJ[p][0]
                << " differences " << fd << " | ratio - 1 = " << err << "\n";
    }
    Check(err, c.fd_tol,
          label + ": the tangent against differences, " + names[p]);
  }

  auto twin = c.make(rheology0, false, route);
  auto source_twin = c.make(rheology0, false, route);
  DiscreteAdjointSolver discrete(*twin, *source_twin, trajectory,
                                 scheme.tableau);

  // The load's direction. The problem is linear in its load, so the
  // derivative along it is the objective of the solver's own run under
  // that load from rest: a reference that owes nothing to the tangent.
  auto ramp = [t_end](real_t t) { return 0.5 + t / t_end; };
  FunctionCoefficient ramp_c(
      [ramp](const Vector&, real_t t) { return ramp(t); });
  std::unique_ptr<ParGridFunction> load_gf;
  std::unique_ptr<GridFunctionCoefficient> load_gf_c;
  std::unique_ptr<ProductCoefficient> load_c;
  if (c.load_shape) {
    load_gf = std::make_unique<ParGridFunction>(
        &dynamic_cast<ParFiniteElementSpace&>(discrete.LoadDualSpace()));
    load_gf->ProjectCoefficient(*c.load_shape);
    load_gf->HostRead();
    load_gf_c = std::make_unique<GridFunctionCoefficient>(load_gf.get());
    load_c = std::make_unique<ProductCoefficient>(ramp_c, *load_gf_c);
  }
  auto load_twin = c.make_load(rheology0, route, load_c.get());
  std::vector<real_t> load_J(nf, 0.0);
  real_t load_J_stages = 0.0;  // the continuous one by the solver's rule
  {
    VO load_op(*load_twin);
    StageTrajectory run(load_op);
    auto solver = scheme.solver();
    Forward(load_op, *solver, c.steps, &run);
    if (nf > 1) {
      load_J_stages = StageObjective(run, scheme.tableau, force_cont);
    }
    ForwardTrajectory& nodes = run.Nodes();
    const int N = nodes.Size() - 1;
    load_J[0] = Pair(*c.g, nodes.Displacement(N));
    if (nf > 1) {
      // The continuous observation as the adjoint samples it: at the
      // nodes, with the trapezoid's weights.
      for (int n = 0; n <= N; n++) {
        const real_t wR =
            n < N ? 0.5 * (nodes.Time(n + 1) - nodes.Time(n)) : 0.0;
        const real_t wL =
            n > 0 ? 0.5 * (nodes.Time(n) - nodes.Time(n - 1)) : 0.0;
        load_J[1] += (wL + wR) * (nodes.Time(n) / t_end) *
                     Pair(*c.g, nodes.Displacement(n));
      }
    }
  }

  using P = DiscreteAdjointSolver::Parameter;
  const int ik[] = {discrete.AddKernel(P::Kappa), discrete.AddKernel(P::Mu, 0),
                    discrete.AddKernel(P::Eta, 0)};
  for (int f = 0; f < nf; f++) {
    discrete.SetForce(*forces[f]);
    Check(discrete.Run() ? 0.0 : 1.0, 0.0, label + ": the adjoint's run");
    {
      const real_t dJ = discrete.DirectionalLoad(*load_twin);
      const double err = std::abs(dJ / load_J[f] - 1.0);
      if (verbose && Mpi::Root()) {
        std::cout << label << ", load, " << fnames[f] << ": adjoint " << dJ
                  << " forward " << load_J[f] << " | ratio - 1 = " << err
                  << "\n";
      }
      Check(err, 1e-7,
            label + ": the load derivative against the run under it, " +
                fnames[f]);
      if (c.load_shape) {
        discrete.AssembleLoadDuals(*c.surface);
        real_t paired = 0.0;
        for (int n = 0; n < discrete.NumLoadDuals(); n++) {
          paired += ramp(discrete.LoadDualTime(n)) *
                    discrete.PairLoad(discrete.LoadDual(n), *load_gf);
        }
        const double derr = std::abs(paired / dJ - 1.0);
        if (verbose && Mpi::Root()) {
          std::cout << label << ", load duals, " << fnames[f] << ": " << paired
                    << " | ratio - 1 = " << derr << "\n";
        }
        Check(derr, 1e-9, label + ": the load duals, " + fnames[f]);
      }
    }
    if (c.kernels) {
      // The kernels as dual vectors, against the derivative along a nodal
      // direction read back as a coefficient (both sides see one function).
      discrete.AssembleKernels();
      FiniteElementSpace& sfes = discrete.Operator().InternalScalarSpace();
      for (int p = 0; p < 3; p++) {
        ProductCoefficient d(p == 0   ? *c.kappa
                             : p == 1 ? *c.mu
                                      : *c.eta,
                             *c.chi);
        GridFunction nodal(&sfes);
        nodal.ProjectCoefficient(d);
        nodal.HostRead();
        GridFunctionCoefficient nodal_c(&nodal);
        TangentDirection dir;
        dir.mu.assign(1, nullptr);
        dir.eta.assign(1, nullptr);
        if (p == 0) dir.kappa = &nodal_c;
        if (p == 1) dir.mu[0] = &nodal_c;
        if (p == 2) dir.eta[0] = &nodal_c;
        const real_t dJ = discrete.Directional(dir);
        const real_t paired = discrete.Pair(ik[p], nodal);
        const double err = std::abs(paired / dJ - 1.0);
        if (verbose && Mpi::Root()) {
          std::cout << label << ", " << names[p] << ", " << fnames[f]
                    << ": kernel dual " << paired << " adjoint " << dJ
                    << " | ratio - 1 = " << err << "\n";
        }
        Check(err, 1e-8,
              label + ": the kernel dual, " + names[p] + ", " + fnames[f]);
      }
    }
    for (int p = 0; p < 3; p++) {
      ProductCoefficient d(p == 0 ? *c.kappa : p == 1 ? *c.mu : *c.eta, *c.chi);
      const real_t dJ = discrete.Directional(direction(p, d));
      const double err = std::abs(dJ / tangent_dJ[p][f] - 1.0);
      if (verbose && Mpi::Root()) {
        std::cout << label << ", " << names[p] << ", " << fnames[f]
                  << ": adjoint " << dJ << " tangent " << tangent_dJ[p][f]
                  << " | ratio - 1 = " << err << "\n";
      }
      Check(err, 1e-7,
            label + ": the adjoint is the tangent's transpose, " + names[p] +
                ", " + fnames[f]);
    }
  }

  // The continuous observation by the solver's own quadrature (the
  // stages' displacements with the table's weights): the load derivative
  // against the run under the load, the derivative along a parameter
  // against differences of that objective, the kernel duals against the
  // derivative along a nodal direction.
  if (nf > 1) {
    const std::string qlabel = label + ", the solver's quadrature";
    discrete.SetStageQuadrature(true);
    discrete.SetForce(force_cont);
    Check(discrete.Run() ? 0.0 : 1.0, 0.0, qlabel + ": the adjoint's run");
    {
      const real_t dJ = discrete.DirectionalLoad(*load_twin);
      const double err = std::abs(dJ / load_J_stages - 1.0);
      if (verbose && Mpi::Root()) {
        std::cout << qlabel << ", load: adjoint " << dJ << " forward "
                  << load_J_stages << " | ratio - 1 = " << err << "\n";
      }
      Check(err, 1e-7, qlabel + ": the load derivative against the run");
    }
    auto objective_stages = [&](int p, real_t s) {
      auto kp = Bump(*c.kappa, *c.chi, p == 0 ? s : 0.0);
      auto mp = Bump(*c.mu, *c.chi, p == 1 ? s : 0.0);
      auto ep = Bump(*c.eta, *c.chi, p == 2 ? s : 0.0);
      RatioCoefficient tau(*ep.value, *mp.value);
      auto rheology =
          IsotropicMaxwellRheology::Maxwell(dim, *kp.value, *mp.value, tau);
      auto bumped = c.make(rheology, true, route);
      VO bumped_op(*bumped);
      StageTrajectory run(bumped_op);
      auto solver = scheme.solver();
      Forward(bumped_op, *solver, c.steps, &run);
      return StageObjective(run, scheme.tableau, force_cont);
    };
    for (const int p : fd_dirs) {
      ProductCoefficient d(p == 0 ? *c.kappa : p == 1 ? *c.mu : *c.eta, *c.chi);
      const real_t dJ = discrete.Directional(direction(p, d));
      const real_t fd =
          (objective_stages(p, eps) - objective_stages(p, -eps)) / (2.0 * eps);
      const double err = std::abs(dJ / fd - 1.0);
      if (verbose && Mpi::Root()) {
        std::cout << qlabel << ", " << names[p] << ": adjoint " << dJ
                  << " differences " << fd << " | ratio - 1 = " << err << "\n";
      }
      Check(err, c.fd_tol, qlabel + ": the adjoint against differences, " +
                               names[p]);
    }
    if (c.kernels) {
      discrete.AssembleKernels();
      FiniteElementSpace& sfes = discrete.Operator().InternalScalarSpace();
      for (int p = 0; p < 3; p++) {
        ProductCoefficient d(p == 0   ? *c.kappa
                             : p == 1 ? *c.mu
                                      : *c.eta,
                             *c.chi);
        GridFunction nodal(&sfes);
        nodal.ProjectCoefficient(d);
        nodal.HostRead();
        GridFunctionCoefficient nodal_c(&nodal);
        TangentDirection dir;
        dir.mu.assign(1, nullptr);
        dir.eta.assign(1, nullptr);
        if (p == 0) dir.kappa = &nodal_c;
        if (p == 1) dir.mu[0] = &nodal_c;
        if (p == 2) dir.eta[0] = &nodal_c;
        const real_t dJ = discrete.Directional(dir);
        const real_t paired = discrete.Pair(ik[p], nodal);
        const double err = std::abs(paired / dJ - 1.0);
        if (verbose && Mpi::Root()) {
          std::cout << qlabel << ", " << names[p] << ": kernel dual "
                    << paired << " adjoint " << dJ << " | ratio - 1 = " << err
                    << "\n";
        }
        Check(err, 1e-8, qlabel + ": the kernel dual, " + names[p]);
      }
    }
    discrete.SetStageQuadrature(false);
  }
}

// --- the body of curved hexahedra -------------------------------------------

const double kPi = std::numbers::pi;

void Jiggle(const Vector& x, Vector& y) {
  y = x;
  const double s = 0.06;
  y[0] += s * std::sin(kPi * x[0]) * std::sin(kPi * x[1]);
  y[1] += s * std::cos(0.5 * kPi * x[0]) * std::sin(kPi * x[1]);
  y[2] += s * std::sin(kPi * x[2]) * std::cos(kPi * x[0]);
}

// A traction on the faces near x = 0 and x = 1.
void Pull(const Vector& x, Vector& t) {
  t = 0.0;
  if (std::abs(x[0] - 0.5) > 0.4) {
    t[0] = 2.0 * x[0] - 1.0;
  }
}

// The load's direction: a traction on the faces near z = 0 and z = 1,
// growing in time.
void Push(const Vector& x, real_t t, Vector& v) {
  v = 0.0;
  if (std::abs(x[2] - 0.5) > 0.4) {
    v[2] = (2.0 * x[2] - 1.0) * (1.0 + 0.3 * x[0]) * (0.5 + t);
  }
}

// The observation: the opening of the faces near y = 0 and y = 1,
// weighted across them.
void Opening(const Vector& x, Vector& t) {
  t = 0.0;
  if (std::abs(x[1] - 0.5) > 0.4) {
    t[1] = (2.0 * x[1] - 1.0) * (1.0 + 0.5 * x[0] * x[2]);
  }
}

double Blob(const Vector& x) {
  const double dx = x[0] - 0.4, dy = x[1] - 0.55, dz = x[2] - 0.6;
  return std::exp(-(dx * dx + dy * dy + dz * dz) / 0.06);
}

void CurvedElements(bool tetrahedra) {
  const int order = tetrahedra ? 2 : 3;
  // The named rule of the assembled stiffness (route 3).
  const int assembled_excess = tetrahedra ? 0 : 1;
  auto smesh = Mesh::MakeCartesian3D(
      3, 3, 3, tetrahedra ? Element::TETRAHEDRON : Element::HEXAHEDRON);
  smesh.SetCurvature(2);
  smesh.Transform(Jiggle);
  ParMesh pmesh(MPI_COMM_WORLD, smesh);
  H1_FECollection fec(order, 3);
  ParFiniteElementSpace fes(&pmesh, &fec, 3);
  ConstantCoefficient kappa(2.0);
  FunctionCoefficient mu([](const Vector& x) { return 1.0 + 0.5 * x[2]; });
  // Relaxation times from 0.1 to 10 against steps of 0.4 and 0.8.
  FunctionCoefficient eta([](const Vector& x) {
    return (1.0 + 0.5 * x[2]) * std::pow(10.0, -1.0 + 1.5 * x[2] + 0.5 * x[0]);
  });
  FunctionCoefficient chi(Blob);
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

  Case c;
  c.label = tetrahedra ? "curved tetrahedra" : "curved hexahedra";
  // 0: assembled; 1: no matrix, the integrators' own rules; 2: no matrix,
  // the rules of order 2 p + 1 (collocated, the moduli at the points);
  // 3: assembled on a named rule (collocated).
  c.make = [&](const Calidore::Rheology& rheology, bool loaded, int route) {
    auto p = std::make_unique<LinearQuasiStaticTractionProblem>(
        &fes, rheology,
        loaded ? static_cast<VectorCoefficient&>(pull)
               : static_cast<VectorCoefficient&>(none),
        all);
    MatrixFreePMultigrid::Options options;
    options.quadrature_excess = route == 2 ? 1 : -1;
    if (route == 1 || route == 2) p->SetMatrixFree(true, options);
    if (route == 3) p->SetStiffnessQuadrature(assembled_excess);
    p->SetRelTol(1e-12);
    return std::unique_ptr<LinearQuasiStaticProblem>(std::move(p));
  };
  VectorFunctionCoefficient push(3, Push);
  c.make_load = [&](const Calidore::Rheology& rheology, int route, Coefficient*) {
    auto p = std::make_unique<LinearQuasiStaticTractionProblem>(&fes, rheology,
                                                                push, all);
    MatrixFreePMultigrid::Options options;
    options.quadrature_excess = route == 2 ? 1 : -1;
    if (route == 1 || route == 2) p->SetMatrixFree(true, options);
    if (route == 3) p->SetStiffnessQuadrature(assembled_excess);
    p->SetRelTol(1e-12);
    return std::unique_ptr<LinearQuasiStaticProblem>(std::move(p));
  };
  c.kappa = &kappa;
  c.mu = &mu;
  c.eta = &eta;
  c.chi = &chi;
  c.steps = {0.4, 0.4, 0.8};
  c.g = &g;
  c.continuous = true;
  {
    // Assembled on a named rule: the internal variables at its points,
    // and their elimination in a step exact (the displacement a step
    // leaves is the unrelaxed solve's for the new state).
    RatioCoefficient tau(eta, mu);
    auto rheology = IsotropicMaxwellRheology::Maxwell(3, kappa, mu, tau);
    auto prob = c.make(rheology, true, 3);
    VO op(*prob);
    Check(op.Collocated() && !op.RefreshesModuliAtPoints() ? 0.0 : 1.0, 0.0,
          c.label + ": assembled on a named rule, collocated");
    BackwardEulerSolver solver;
    solver.Init(op);
    Vector m(op.Height());
    m = 0.0;
    real_t t = 0.0, dt = 0.4;
    solver.Step(m, t, dt);
    Vector stepped(prob->Displacement());
    op.InvalidateDisplacement();
    Check(op.SolveElastic(m, t) ? 0.0 : 1.0, 0.0, "an unrelaxed solve");
    Vector d(prob->Displacement());
    d -= stepped;
    const double err = std::sqrt(InnerProduct(MPI_COMM_WORLD, d, d) /
                                 InnerProduct(MPI_COMM_WORLD, stepped, stepped));
    Check(err, 1e-9, c.label + ": the elimination in a step is exact");
  }
  if (tetrahedra) {
    Run(c, TwoStage(), 0, {2}, false);
    Run(c, TwoStage(), 3, {0, 1, 2}, false);
    Run(c, TwoStage(), 3, {}, true);
    c.continuous = false;
    for (const Scheme& scheme : OtherSchemes()) {
      Run(c, scheme, 3, {2}, true);
    }
    return;
  }
  Run(c, TwoStage(), 0, {2}, false);
  Run(c, TwoStage(), 3, {2}, false);
  Run(c, TwoStage(), 1, {2}, true);
  Run(c, TwoStage(), 2, {0, 1, 2}, false);
  Run(c, TwoStage(), 2, {}, true);
  c.continuous = false;
  for (const Scheme& scheme : OtherSchemes()) {
    Run(c, scheme, 2, {2}, true);
  }
}

// --- the gravitating ball
// -----------------------------------------------------

// On the ball of tetrahedra (order 2): assembled, and nothing assembled.
// On the cubed sphere of hexahedra (order 3): nothing assembled, on the
// rule of excess 1, the internal variables at its points.
void GravitatingBall(bool hexahedra) {
  const int dim = 3, order = hexahedra ? 3 : 2;
  Mesh smesh((hexahedra ? HexMeshFile() : MeshFile(dim)).c_str(), 1, 1);
  ParMesh pmesh(MPI_COMM_WORLD, smesh);
  ParSubMesh body(ParSubMesh::CreateFromDomain(pmesh, BodyMarker(pmesh)));
  H1_FECollection fec(order, dim);
  ParFiniteElementSpace fes_u(&body, &fec, dim);
  ParFiniteElementSpace fes_phi(&pmesh, &fec);
  ConstantCoefficient kappa(kKappa);
  FunctionCoefficient rho(
      [](const Vector& x) { return 1.6 - 0.8 * x.Norml2(); });
  FunctionCoefficient mu(
      [](const Vector& x) { return 0.8 - 0.4 * x.Norml2(); });
  FunctionCoefficient eta([](const Vector& x) {
    return (0.8 - 0.4 * x.Norml2()) *
           std::pow(10.0, -0.5 + 1.5 * (1.0 - x.Norml2()) + 0.5 * x[0]);
  });
  FunctionCoefficient chi([](const Vector& x) {
    const double dx = x[0] - 0.3, dy = x[1] - 0.35, dz = x[2] - 0.4;
    return std::exp(-(dx * dx + dy * dy + dz * dz) / 0.05);
  });
  FunctionCoefficient sigma(SurfaceLoad);
  ConstantCoefficient no_load(0.0);
  Array<int> surface = SurfaceMarker(body);
  // The observation: the radial displacement under a cap of the surface.
  VectorFunctionCoefficient cap(3, [](const Vector& x, Vector& v) {
    Vector n(3);
    n[0] = 0.3;
    n[1] = 0.5;
    n[2] = 0.81;
    n /= n.Norml2();
    Vector d(x);
    d /= x.Norml2();
    d -= n;
    v = x;
    v *= std::exp(-(d * d) / 0.08) / x.Norml2();
  });
  ParLinearForm g(&fes_u);
  g.AddBoundaryIntegrator(new VectorBoundaryLFIntegrator(cap), surface);
  g.Assemble();
  g.HostRead();

  Case c;
  c.label = hexahedra ? "gravitating cubed sphere" : "gravitating ball";
  // 0: assembled; 2: nothing assembled.
  c.make = [&](const Calidore::Rheology& rheology, bool loaded, int route) {
    MixedProblemConstruction construction;
    construction.matrix_free = (route == 2);
    construction.multigrid.coarse_order = 1;
    construction.multigrid.quadrature_excess = hexahedra ? 1 : -1;
    auto p = std::make_unique<LinearQuasiStaticMixedSelfGravitatingProblem>(
        &fes_u, &fes_phi, rheology, rho, kG, kDtNDegree, nullptr,
        std::vector<FluidRegion>(), construction);
    p->SetSurfaceLoad(loaded ? static_cast<Coefficient&>(sigma)
                             : static_cast<Coefficient&>(no_load),
                      surface);
    p->SetRelTol(1e-11);
    return std::unique_ptr<LinearQuasiStaticProblem>(std::move(p));
  };
  // The load's direction: a cap of the surface, as a field of the load
  // duals' space.
  FunctionCoefficient load_shape([](const Vector& x) {
    // The field is projected on the body, and the cubed sphere has a node
    // at the centre.
    if (x.Norml2() == 0.0) return 0.0;
    Vector n(3);
    n[0] = -0.4;
    n[1] = 0.6;
    n[2] = 0.3;
    n /= n.Norml2();
    Vector d(x);
    d /= x.Norml2();
    d -= n;
    return std::exp(-(d * d) / 0.3);
  });
  c.make_load = [&](const Calidore::Rheology& rheology, int route,
                    Coefficient* load) {
    MixedProblemConstruction construction;
    construction.matrix_free = (route == 2);
    construction.multigrid.coarse_order = 1;
    construction.multigrid.quadrature_excess = hexahedra ? 1 : -1;
    auto p = std::make_unique<LinearQuasiStaticMixedSelfGravitatingProblem>(
        &fes_u, &fes_phi, rheology, rho, kG, kDtNDegree, nullptr,
        std::vector<FluidRegion>(), construction);
    p->SetSurfaceLoad(*load, surface);
    p->SetRelTol(1e-11);
    return std::unique_ptr<LinearQuasiStaticProblem>(std::move(p));
  };
  c.load_shape = &load_shape;
  c.surface = &surface;
  c.kappa = &kappa;
  c.mu = &mu;
  c.eta = &eta;
  c.chi = &chi;
  c.steps = {0.4, 0.8};
  c.g = &g;
  // The derivative is 2e-5 of two objectives solved to 1e-11: the
  // differences move between 2e-7 and 1.4e-5 from run to run and device
  // to device, the tangent not at all.
  c.fd_tol = 1e-4;
  if (hexahedra) {
    {
      RatioCoefficient tau(eta, mu);
      auto rheology = IsotropicMaxwellRheology::Maxwell(dim, kappa, mu, tau);
      auto prob = c.make(rheology, true, 2);
      VO op(*prob);
      Check(op.Collocated() && op.RefreshesModuliAtPoints() ? 0.0 : 1.0, 0.0,
            c.label + ": collocated, the moduli at the points");
    }
    Run(c, TwoStage(), 2, {2}, true);
    return;
  }
  Run(c, TwoStage(), 0, {}, false);
  Run(c, TwoStage(), 2, {2}, true);
}

}  // namespace

int main(int argc, char* argv[]) {
  Mpi::Init(argc, argv);
  Hypre::Init();
  const char* name = std::getenv("CALIDORE_TEST_DEVICE");
  Device device(name ? name : "cpu");
  const std::string only = argc > 1 ? argv[1] : "";
  if (only.empty() || only == "hexahedra") CurvedElements(false);
  if (only.empty() || only == "tetrahedra") CurvedElements(true);
  if (only.empty() || only == "ball") GravitatingBall(false);
  if (only.empty() || only == "cubed") GravitatingBall(true);
  if (Mpi::Root()) {
    std::cout << num_checks - num_fails << " of " << num_checks
              << " checks passed\n";
  }
  return num_fails == 0 ? 0 : 1;
}
