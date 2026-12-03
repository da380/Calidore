/*
  Parallel tests of the tangent and the discrete adjoint of the
  exponential trapezoid under a problem that holds its stiffness with no
  matrix (SetMatrixFree), the forms on the integrators' own rules. Run
  with 1, 2 and 4 ranks; a standalone MPI program that fails if any check
  does.

  - A free body of curved hexahedra under traction, a Maxwell body whose
    rigidity and relaxation time vary, through four steps of two sizes;
    an observation at the end and one continuous in time; directions in
    kappa, in the branch's mu and in its eta.
  - The self-gravitating mixed problem on the ball of tetrahedra, with
    the displacement block held with no matrix and with nothing
    assembled; an observation of the displacement at the end.

  Of each: the tangent's derivative against central differences of the
  forward run; the discrete adjoint's against the tangent's (the adjoint
  is the tangent's transpose); both against the assembled route's; and
  the kernels as dual vectors, paired with a nodal direction, against the
  adjoint's derivative along it.

  The hexahedra also with a rule named (quadrature_excess), the internal
  variables collocated with its points and the moduli written there:
  another discretisation, so the assembled route's derivatives are met to
  the accuracy of the rules only, and the differences are the gate.

  The device is CALIDORE_TEST_DEVICE (cpu if unset; cuda, ceed-cpu, ...).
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

// What a case supplies: a problem of the route for given moduli (loaded
// or a zero-load twin), and the steps.
struct Case {
  std::string label;
  // (kappa, mu, tau, loaded, route) -> a problem; route 0 is assembled.
  std::function<std::unique_ptr<LinearQuasiStaticProblem>(
      const Calidore::Rheology&, bool, int)>
      make;
  Coefficient *kappa, *mu, *eta, *chi;
  std::vector<real_t> steps;
  const Vector* g;            // the observation's dual, displacement rows
  std::vector<int> routes;    // beside the assembled one
  std::vector<int> fd_dirs;   // directions checked by differences
  bool continuous = false;    // a second, continuous observation
  int collocated_route = -1;  // the route with the moduli at the points
  real_t fd_tol = 1e-5;
};

void Forward(VO& op, const std::vector<real_t>& steps,
             ForwardTrajectory* trajectory) {
  ExponentialTrapezoidSolver ode;
  ode.Init(op);
  Vector m(op.Height());
  m = 0.0;
  real_t t = 0.0;
  if (trajectory) trajectory->Record(m, t);
  for (real_t dt : steps) {
    ode.Step(m, t, dt);
    if (trajectory) trajectory->Record(m, t);
  }
  if (!trajectory) {
    Check(op.SolveElastic(m, t) ? 0.0 : 1.0, 0.0, "a forward solve");
  }
}

void Run(const Case& c) {
  const int dim = 3;
  const real_t eps = 1e-3;
  const char* names[] = {"kappa", "mu", "eta"};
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
  // J at the end for bumped moduli, by the route.
  auto objective = [&](int route, int p, real_t s) {
    auto kp = Bump(*c.kappa, *c.chi, p == 0 ? s : 0.0);
    auto mp = Bump(*c.mu, *c.chi, p == 1 ? s : 0.0);
    auto ep = Bump(*c.eta, *c.chi, p == 2 ? s : 0.0);
    RatioCoefficient tau(*ep.value, *mp.value);
    auto rheology =
        IsotropicMaxwellRheology::Maxwell(dim, *kp.value, *mp.value, tau);
    auto prob = c.make(rheology, true, route);
    // The assembled route as the reference of the routes with no matrix:
    // on the integrators' own rules, its stiffness (the case's make)
    // and the operator's forms.
    VO op(*prob, -1, VO::StrainMap::Galerkin, VO::Coupling::Auto,
          route == 0 ? VO::kOwnRules : VO::kProblemRule);
    Forward(op, c.steps, nullptr);
    return Pair(*c.g, prob->Displacement());
  };

  RatioCoefficient tau0(*c.eta, *c.mu);
  auto rheology0 =
      IsotropicMaxwellRheology::Maxwell(dim, *c.kappa, *c.mu, tau0);
  const int nf = c.continuous ? 2 : 1;
  std::vector<int> routes = {0};
  routes.insert(routes.end(), c.routes.begin(), c.routes.end());
  std::vector<std::vector<real_t>> reference;  // [dir][force], assembled
  for (const int route : routes) {
    const std::string label = c.label + ", route " + std::to_string(route);
    auto prob = c.make(rheology0, true, route);
    // The assembled route as the reference of the routes with no matrix:
    // on the integrators' own rules, its stiffness (the case's make)
    // and the operator's forms.
    VO op(*prob, -1, VO::StrainMap::Galerkin, VO::Coupling::Auto,
          route == 0 ? VO::kOwnRules : VO::kProblemRule);
    const bool collocated = route == c.collocated_route;
    Check(op.Collocated() == collocated &&
                  op.RefreshesModuliAtPoints() == collocated
              ? 0.0
              : 1.0,
          0.0, label + ": collocated, the moduli at the points, or neither");
    auto* base = dynamic_cast<LinearQuasiStaticProblemBase*>(prob.get());
    Check(base && base->MatrixFree() == (route != 0) ? 0.0 : 1.0, 0.0,
          label + ": the stiffness held as the route says");
    Check(op.MatrixFreeCoupling() == (route != 0) ? 0.0 : 1.0, 0.0,
          label + ": B held as the route says");
    ForwardTrajectory trajectory(op, true);
    Forward(op, c.steps, &trajectory);

    AdjointForce force_end, force_cont;
    force_end.AddObservation(t_end, *c.g);
    force_cont.AddContinuous(
        [&](real_t t, Vector& f) { f.Add(t / t_end, *c.g); });
    const AdjointForce* forces[] = {&force_end, &force_cont};
    const char* fnames[] = {"end", "continuous"};

    std::vector<std::vector<real_t>> tangent_dJ(3, std::vector<real_t>(nf));
    for (int p = 0; p < 3; p++) {
      ProductCoefficient d(p == 0 ? *c.kappa : p == 1 ? *c.mu : *c.eta, *c.chi);
      auto twin = c.make(rheology0, false, route);
      TangentLinearSolver tangent(*twin, trajectory);
      tangent.SetDirection(direction(p, d));
      Check(tangent.Run() ? 0.0 : 1.0, 0.0, label + ": the tangent's run");
      for (int f = 0; f < nf; f++) {
        tangent_dJ[p][f] = tangent.Pair(*forces[f]);
      }
    }
    if (route == 0) {
      reference = tangent_dJ;
    } else {
      for (int p = 0; p < 3; p++) {
        for (int f = 0; f < nf; f++) {
          const double err = std::abs(tangent_dJ[p][f] / reference[p][f] - 1.0);
          if (verbose && Mpi::Root()) {
            std::cout << label << ", " << names[p] << ", " << fnames[f]
                      << ": tangent/assembled - 1 = " << err << "\n";
          }
          Check(err, collocated ? 2e-2 : 1e-6,
                label + ": the tangent against the assembled route's, " +
                    names[p] + ", " + fnames[f]);
        }
      }
      for (const int p : c.fd_dirs) {
        const real_t fd =
            (objective(route, p, eps) - objective(route, p, -eps)) /
            (2.0 * eps);
        const double err = std::abs(tangent_dJ[p][0] / fd - 1.0);
        if (verbose && Mpi::Root()) {
          std::cout << label << ", " << names[p] << ": tangent "
                    << tangent_dJ[p][0] << " differences " << fd
                    << " | ratio - 1 = " << err << "\n";
        }
        Check(err, c.fd_tol,
              label + ": the tangent against differences, " + names[p]);
      }
    }

    auto twin = c.make(rheology0, false, route);
    auto source_twin = c.make(rheology0, false, route);
    DiscreteAdjointSolver discrete(*twin, *source_twin, trajectory);
    for (int f = 0; f < nf; f++) {
      discrete.SetForce(*forces[f]);
      Check(discrete.Run() ? 0.0 : 1.0, 0.0, label + ": the adjoint's run");
      for (int p = 0; p < 3; p++) {
        ProductCoefficient d(p == 0   ? *c.kappa
                             : p == 1 ? *c.mu
                                      : *c.eta,
                             *c.chi);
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
    // The kernels as dual vectors (of the last force), against the
    // derivative along a nodal direction read back as a coefficient.
    {
      using P = DiscreteAdjointSolver::Parameter;
      const int ik[] = {discrete.AddKernel(P::Kappa),
                        discrete.AddKernel(P::Mu, 0),
                        discrete.AddKernel(P::Eta, 0)};
      discrete.AssembleKernels();
      FiniteElementSpace& sfes = discrete.Operator().InternalScalarSpace();
      for (int p = 0; p < 3; p++) {
        // Both sides are to see one function: the direction is the nodal
        // field itself.
        ProductCoefficient d(p == 0   ? *c.kappa
                             : p == 1 ? *c.mu
                                      : *c.eta,
                             *c.chi);
        GridFunction nodal(&sfes);
        nodal.ProjectCoefficient(d);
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
          std::cout << label << ", " << names[p] << ": kernel dual " << paired
                    << " adjoint " << dJ << " | ratio - 1 = " << err << "\n";
        }
        Check(err, 1e-8, label + ": the kernel dual, " + names[p]);
      }
    }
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

void CurvedHexahedra() {
  const int order = 3;
  auto smesh = Mesh::MakeCartesian3D(3, 3, 3, Element::HEXAHEDRON);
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
  c.label = "curved hexahedra";
  c.make = [&](const Calidore::Rheology& rheology, bool loaded, int route) {
    auto p = std::make_unique<LinearQuasiStaticTractionProblem>(
        &fes, rheology,
        loaded ? static_cast<VectorCoefficient&>(pull)
               : static_cast<VectorCoefficient&>(none),
        all);
    // 1: the integrators' own rules; 2: the rules of order 2 p + 1.
    MatrixFreePMultigrid::Options options;
    options.quadrature_excess = route == 2 ? 1 : -1;
    if (route != 0) p->SetMatrixFree(true, options);
    // The assembled reference on the integrators' own rules, as the
    // routes with no matrix it is compared with.
    if (route == 0) p->SetStiffnessQuadrature(-1);
    p->SetRelTol(1e-12);
    return std::unique_ptr<LinearQuasiStaticProblem>(std::move(p));
  };
  c.kappa = &kappa;
  c.mu = &mu;
  c.eta = &eta;
  c.chi = &chi;
  c.steps = {0.4, 0.4, 0.8, 0.8};
  c.g = &g;
  c.routes = {1, 2};
  c.collocated_route = 2;
  c.fd_dirs = {0, 1, 2};
  c.continuous = true;
  Run(c);
}

// --- the gravitating ball
// -----------------------------------------------------

void GravitatingBall() {
  const int dim = 3, order = 2;
  Mesh smesh(MeshFile(dim).c_str(), 1, 1);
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
  c.label = "gravitating ball";
  // 1: the displacement block with no matrix; 2: nothing assembled.
  c.make = [&](const Calidore::Rheology& rheology, bool loaded, int route) {
    MixedProblemConstruction construction;
    construction.matrix_free = (route == 2);
    construction.multigrid.coarse_order = 1;  // the space's order is 2
    auto p = std::make_unique<LinearQuasiStaticMixedSelfGravitatingProblem>(
        &fes_u, &fes_phi, rheology, rho, kG, kDtNDegree, nullptr,
        std::vector<FluidRegion>(), construction);
    p->SetSurfaceLoad(loaded ? static_cast<Coefficient&>(sigma)
                             : static_cast<Coefficient&>(no_load),
                      surface);
    p->SetRelTol(1e-11);
    if (route == 1) p->SetMatrixFree(true, construction.multigrid);
    if (route == 0) p->SetStiffnessQuadrature(-1);  // as above
    return std::unique_ptr<LinearQuasiStaticProblem>(std::move(p));
  };
  c.kappa = &kappa;
  c.mu = &mu;
  c.eta = &eta;
  c.chi = &chi;
  c.steps = {0.4, 0.4, 0.8};
  c.g = &g;
  c.routes = {1, 2};
  c.fd_dirs = {2};
  Run(c);
}

}  // namespace

int main(int argc, char* argv[]) {
  Mpi::Init(argc, argv);
  Hypre::Init();
  const char* name = std::getenv("CALIDORE_TEST_DEVICE");
  Device device(name ? name : "cpu");
  // An argument picks one case: "hexahedra" or "ball".
  const std::string only = argc > 1 ? argv[1] : "";
  if (only.empty() || only == "hexahedra") CurvedHexahedra();
  if (only.empty() || only == "ball") GravitatingBall();
  if (Mpi::Root()) {
    std::cout << num_checks - num_fails << " of " << num_checks
              << " checks passed\n";
  }
  return num_fails == 0 ? 0 : 1;
}
