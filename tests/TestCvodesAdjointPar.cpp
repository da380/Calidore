/*
  Parallel test of the continuous adjoint through SUNDIALS' CVODES
  (cvodes_adjoint.hpp), and a measurement of the discrete adjoints against
  it. Built only where mfem has SUNDIALS. Run with 1 and 2 ranks; a
  standalone MPI program that fails if any check does.

  A free body of curved hexahedra under traction, a Maxwell body whose
  rigidity and relaxation time vary (relaxation times from 0.1 to 10), to
  time 1.6, with the stiffness held with no matrix on a named rule and the
  internal variables collocated; an observation at the end and one
  continuous in time; kernels of kappa, of the branch's mu and of its eta.

  - The gate: the kernels of the end observation, paired with a nodal
    direction, against central differences of the objective of CVODE's own
    forward run.
  - The measurement: the kernels of the discrete adjoints (the exponential
    trapezoid, and mfem's backward Euler, SDIRK23(2) and SDIRK33 by
    stages) at 4, 8 and 16 equal steps against the CVODES kernels, as the
    norm of the difference over the norm; printed, with the numbers of
    solves, and checked to fall with the step.

  The device is CALIDORE_TEST_DEVICE (cpu if unset).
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
#include "mfem.hpp"

#ifdef MFEM_USE_SUNDIALS
#include "Calidore/cvodes_adjoint.hpp"

using namespace mfem;
using namespace Calidore;

namespace {

using VO = ViscoelasticOperator;
using P = DiscreteAdjointSolver::Parameter;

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

double Pair(const Vector& g, const GridFunction& u) {
  auto* fes = static_cast<ParFiniteElementSpace*>(
      const_cast<FiniteElementSpace*>(u.FESpace()));
  Vector gt(fes->GetTrueVSize()), ut(fes->GetTrueVSize());
  fes->GetProlongationMatrix()->MultTranspose(g, gt);
  u.GetTrueDofs(ut);
  return InnerProduct(fes->GetComm(), gt, ut);
}

// The internal space is discontinuous: local dots, summed.
double Dot(const Vector& a, const Vector& b) {
  double local = a * b, global = 0.0;
  MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  return global;
}

const double kPi = std::numbers::pi;

void Jiggle(const Vector& x, Vector& y) {
  y = x;
  const double s = 0.06;
  y[0] += s * std::sin(kPi * x[0]) * std::sin(kPi * x[1]);
  y[1] += s * std::cos(0.5 * kPi * x[0]) * std::sin(kPi * x[1]);
  y[2] += s * std::sin(kPi * x[2]) * std::cos(kPi * x[0]);
}

void Pull(const Vector& x, Vector& t) {
  t = 0.0;
  if (std::abs(x[0] - 0.5) > 0.4) {
    t[0] = 2.0 * x[0] - 1.0;
  }
}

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

struct StageScheme {
  std::string name;
  std::function<std::unique_ptr<ODESolver>()> solver;
  DirkTableau tableau;
};

void Body() {
  const int dim = 3, order = 3;
  const real_t t_end = 1.6;
  auto smesh = Mesh::MakeCartesian3D(3, 3, 3, Element::HEXAHEDRON);
  smesh.SetCurvature(2);
  smesh.Transform(Jiggle);
  ParMesh pmesh(MPI_COMM_WORLD, smesh);
  H1_FECollection fec(order, 3);
  ParFiniteElementSpace fes(&pmesh, &fec, 3);
  ConstantCoefficient kappa(2.0);
  FunctionCoefficient mu([](const Vector& x) { return 1.0 + 0.5 * x[2]; });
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

  auto make = [&](const Calidore::Rheology& rheology, bool loaded) {
    auto p = std::make_unique<LinearQuasiStaticTractionProblem>(
        &fes, rheology,
        loaded ? static_cast<VectorCoefficient&>(pull)
               : static_cast<VectorCoefficient&>(none),
        all);
    MatrixFreePMultigrid::Options options;
    options.quadrature_excess = 1;
    p->SetMatrixFree(true, options);
    p->SetRelTol(1e-12);
    return std::unique_ptr<LinearQuasiStaticProblem>(std::move(p));
  };
  RatioCoefficient tau0(eta, mu);
  auto rheology0 = IsotropicMaxwellRheology::Maxwell(dim, kappa, mu, tau0);

  CvodesAdjoint::Options options;
  options.rel_tol = 1e-10;
  options.abs_tol = 1e-14;
  options.rel_tol_dual = 1e-10;
  options.abs_tol_dual = 1e-14;
  options.rel_tol_kernel = 1e-9;
  options.abs_tol_kernel = 1e-15;

  AdjointForce force_end, force_cont;
  force_end.AddObservation(t_end, g);
  force_cont.AddContinuous([&](real_t t, Vector& f) { f.Add(t / t_end, g); });
  const AdjointForce* forces[] = {&force_end, &force_cont};
  const char* fnames[] = {"end", "continuous"};
  const char* names[] = {"kappa", "mu", "eta"};

  // --- the CVODES kernels
  auto prob = make(rheology0, true);
  VO op(*prob);
  Check(op.Collocated() && op.RefreshesModuliAtPoints() ? 0.0 : 1.0, 0.0,
        "collocated, the moduli at the points");
  auto twin = make(rheology0, false);
  DiscreteAdjointSolver kernels(*twin, op);
  const int ik[] = {kernels.AddKernel(P::Kappa), kernels.AddKernel(P::Mu, 0),
                    kernels.AddKernel(P::Eta, 0)};
  CvodesAdjoint cvodes(op, kernels, options);
  std::vector<std::vector<Vector>> reference(2, std::vector<Vector>(3));
  for (int f = 0; f < 2; f++) {
    Check(cvodes.Run(t_end, *forces[f]) ? 0.0 : 1.0, 0.0,
          std::string("the CVODES run, ") + fnames[f]);
    for (int p = 0; p < 3; p++) {
      reference[f][p] = kernels.Dual(ik[p]);
      reference[f][p].HostRead();
    }
    const auto& n = cvodes.Solves();
    if (Mpi::Root()) {
      std::cout << "CVODES, " << fnames[f] << ": forward " << n.forward_steps
                << " steps, " << n.forward_rate << " rates, "
                << n.forward_newton << " corrections; dual " << n.dual_rate
                << " rates, " << n.dual_newton << " corrections, "
                << n.dual_forward << " forward solves for the kernels\n";
    }
  }

  // --- the gate: differences of CVODE's own forward objective
  {
    FiniteElementSpace& sfes = kernels.Operator().InternalScalarSpace();
    const real_t eps = 1e-3;
    auto objective = [&](int p, real_t s) {
      auto kp = Bump(kappa, chi, p == 0 ? s : 0.0);
      auto mp = Bump(mu, chi, p == 1 ? s : 0.0);
      auto ep = Bump(eta, chi, p == 2 ? s : 0.0);
      RatioCoefficient tau(*ep.value, *mp.value);
      auto rheology =
          IsotropicMaxwellRheology::Maxwell(dim, *kp.value, *mp.value, tau);
      auto bumped = make(rheology, true);
      auto bumped_twin = make(rheology, false);
      VO bumped_op(*bumped);
      DiscreteAdjointSolver corrections(*bumped_twin, bumped_op);
      CvodesAdjoint run(bumped_op, corrections, options);
      Vector m;
      Check(run.Forward(t_end, m) ? 0.0 : 1.0, 0.0, "a forward run");
      return Pair(g, bumped->Displacement());
    };
    for (int p = 0; p < 3; p++) {
      ProductCoefficient d(p == 0   ? static_cast<Coefficient&>(kappa)
                           : p == 1 ? static_cast<Coefficient&>(mu)
                                    : static_cast<Coefficient&>(eta),
                           chi);
      GridFunction nodal(&sfes);
      nodal.ProjectCoefficient(d);
      nodal.HostRead();
      const real_t paired = Dot(reference[0][p], nodal);
      const real_t fd = (objective(p, eps) - objective(p, -eps)) / (2.0 * eps);
      const double err = std::abs(paired / fd - 1.0);
      if (Mpi::Root()) {
        std::cout << "CVODES kernel, " << names[p] << ": paired " << paired
                  << " differences " << fd << " | ratio - 1 = " << err << "\n";
      }
      Check(err, 1e-4,
            std::string("the CVODES kernel against differences, ") + names[p]);
    }
  }

  // --- the measurement: the discrete adjoints against it
  auto errors = [&](DiscreteAdjointSolver& discrete, int f,
                    std::vector<double>& err) {
    err.resize(3);
    for (int p = 0; p < 3; p++) {
      Vector diff(discrete.Dual(p));
      diff.HostReadWrite();
      const real_t* r = reference[f][p].HostRead();
      for (int j = 0; j < diff.Size(); j++) diff[j] -= r[j];
      err[p] =
          std::sqrt(Dot(diff, diff) / Dot(reference[f][p], reference[f][p]));
    }
  };
  // CVODES itself at looser tolerances, against the tight run.
  for (const real_t tol : {1e-4, 1e-6}) {
    CvodesAdjoint::Options loose;
    loose.rel_tol = loose.rel_tol_dual = loose.rel_tol_kernel = tol;
    loose.abs_tol = loose.abs_tol_dual = 1e-4 * tol;
    loose.abs_tol_kernel = 1e-6 * tol;
    auto loose_twin = make(rheology0, false);
    DiscreteAdjointSolver loose_kernels(*loose_twin, op);
    loose_kernels.AddKernel(P::Kappa);
    loose_kernels.AddKernel(P::Mu, 0);
    loose_kernels.AddKernel(P::Eta, 0);
    CvodesAdjoint run(op, loose_kernels, loose);
    Check(run.Run(t_end, force_end) ? 0.0 : 1.0, 0.0, "a looser CVODES run");
    std::vector<double> err;
    errors(loose_kernels, 0, err);
    const auto& n = run.Solves();
    if (Mpi::Root()) {
      std::cout << "CVODES at " << tol << ", end: kappa " << err[0] << " mu "
                << err[1] << " eta " << err[2] << "; forward "
                << n.forward_steps << " steps, "
                << n.forward_rate + n.forward_newton << " solves; dual "
                << n.dual_rate + n.dual_newton + n.dual_forward << " solves\n";
    }
    for (int p = 0; p < 3; p++) {
      Check(err[p], 100.0 * tol,
            std::string("CVODES at a looser tolerance, ") + names[p]);
    }
  }
  auto report = [&](const std::string& name, int n, int solves, int f,
                    const std::vector<double>& err) {
    if (Mpi::Root()) {
      std::cout << name << ", " << n << " steps (" << solves
                << " solves forward), " << fnames[f] << ": kappa " << err[0]
                << " mu " << err[1] << " eta " << err[2] << "\n";
    }
  };
  const std::vector<StageScheme> schemes = {
      {"backward Euler", [] { return std::make_unique<BackwardEulerSolver>(); },
       DirkTableau::BackwardEuler()},
      {"SDIRK23(2)", [] { return std::make_unique<SDIRK23Solver>(2); },
       DirkTableau::SDIRK23(2)},
      {"SDIRK33", [] { return std::make_unique<SDIRK33Solver>(); },
       DirkTableau::SDIRK33()},
  };
  const int counts[] = {4, 8, 16};
  // The exponential trapezoid.
  {
    std::vector<std::vector<double>> last(2);
    for (const int n : counts) {
      ForwardTrajectory trajectory(op, true);
      ExponentialTrapezoidSolver ode;
      ode.Init(op);
      Vector m(op.Height());
      m = 0.0;
      real_t t = 0.0;
      op.InvalidateDisplacement();
      trajectory.Record(m, t);
      for (int i = 0; i < n; i++) {
        real_t dt = t_end / n;
        ode.Step(m, t, dt);
        t = (i + 1) * t_end / n;
        trajectory.Record(m, t);
      }
      auto dual_twin = make(rheology0, false);
      auto source_twin = make(rheology0, false);
      DiscreteAdjointSolver discrete(*dual_twin, *source_twin, trajectory);
      discrete.AddKernel(P::Kappa);
      discrete.AddKernel(P::Mu, 0);
      discrete.AddKernel(P::Eta, 0);
      for (int f = 0; f < 2; f++) {
        discrete.SetForce(*forces[f]);
        Check(discrete.Run() ? 0.0 : 1.0, 0.0, "a discrete run");
        discrete.AssembleKernels();
        std::vector<double> err;
        errors(discrete, f, err);
        report("exponential trapezoid", n, n + 1, f, err);
        if (!last[f].empty()) {
          for (int p = 0; p < 3; p++) {
            Check(err[p], 0.7 * last[f][p],
                  std::string("the exponential trapezoid's kernel nears "
                              "the CVODES one, ") +
                      names[p] + ", " + fnames[f]);
          }
        }
        last[f] = err;
      }
    }
  }
  for (const StageScheme& scheme : schemes) {
    std::vector<std::vector<double>> last(2);
    for (const int n : counts) {
      StageTrajectory trajectory(op, scheme.tableau);
      auto solver = scheme.solver();
      solver->Init(op);
      Vector m(op.Height());
      m = 0.0;
      real_t t = 0.0;
      trajectory.Record(m, t);
      for (int i = 0; i < n; i++) {
        real_t dt = t_end / n;
        solver->Step(m, t, dt);
        t = (i + 1) * t_end / n;
        trajectory.Record(m, t);
      }
      auto dual_twin = make(rheology0, false);
      auto source_twin = make(rheology0, false);
      DiscreteAdjointSolver discrete(*dual_twin, *source_twin, trajectory,
                                     scheme.tableau);
      discrete.AddKernel(P::Kappa);
      discrete.AddKernel(P::Mu, 0);
      discrete.AddKernel(P::Eta, 0);
      for (int f = 0; f < 2; f++) {
        discrete.SetForce(*forces[f]);
        Check(discrete.Run() ? 0.0 : 1.0, 0.0, "a discrete run");
        discrete.AssembleKernels();
        std::vector<double> err;
        errors(discrete, f, err);
        report(scheme.name, n, n * scheme.tableau.Stages(), f, err);
        if (!last[f].empty()) {
          for (int p = 0; p < 3; p++) {
            Check(err[p], 0.7 * last[f][p],
                  scheme.name + ": the kernel nears the CVODES one, " +
                      names[p] + ", " + fnames[f]);
          }
        }
        last[f] = err;
      }
    }
  }
}

}  // namespace

int main(int argc, char* argv[]) {
  Mpi::Init(argc, argv);
  Hypre::Init();
  const char* name = std::getenv("CALIDORE_TEST_DEVICE");
  Device device(name ? name : "cpu");
  Body();
  if (Mpi::Root()) {
    std::cout << num_checks - num_fails << " of " << num_checks
              << " checks passed\n";
  }
  return num_fails == 0 ? 0 : 1;
}

#else

int main() {
  std::cout << "mfem has no SUNDIALS: nothing to test\n";
  return 0;
}

#endif
