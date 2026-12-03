/*
  Parallel tests of viscoelastic stepping under a problem that holds its
  stiffness with no matrix (SetMatrixFree). Run with 1, 2 and 4 ranks; a
  standalone MPI program that fails if any check does.

  - The self-gravitating mixed problem on the two-layer ball of
    tetrahedra at order 3, a Maxwell body whose density and rigidity rise
    with depth and whose relaxation time varies by three decades, through
    a history that changes the operator in every way a history does
    (two step sizes, a return to the unrelaxed operator, a second
    scheme): the histories of the default route, with the displacement
    block held with no matrix and with nothing assembled; and the
    default problem with the operator's coupling B applied with no
    matrix.
  - A free body of curved hexahedra under traction, with a rule named
    (quadrature_excess): the internal variables are collocated with the
    rule's points, and a change of the effective modulus is
    written into the operator's data there, the operator made once; the
    elimination of the new internal variables is then
    exact (the displacement a step leaves is the one the unrelaxed
    operator gives for the new state); B by kernels and B assembled on
    the rule agree to rounding; the history is the default route's to the
    accuracy of the rules.
  - The same body in two regions, one elastic and one a Maxwell body (a
    CompositeRheology): the history of the default route.

  The device is CALIDORE_TEST_DEVICE (cpu if unset; cuda, ceed-cpu, ...).
*/

#include <mpi.h>

#include <cmath>
#include <cstdlib>
#include <iostream>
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

double Worst(const std::vector<double>& a, const std::vector<double>& b) {
  double worst = a.size() == b.size() ? 0.0 : 1.0;
  for (std::size_t i = 0; i < a.size() && i < b.size(); i++) {
    worst = std::max(worst, std::abs(a[i] - b[i]) / std::abs(b[i]));
  }
  return worst;
}

double GlobalNorm(const Vector& v) {
  return std::sqrt(InnerProduct(MPI_COMM_WORLD, v, v));
}

// --- the gravitating ball ----------------------------------------------------

double BallDensity(const Vector& x) { return 1.6 - 0.8 * x.Norml2(); }
double BallRigidity(const Vector& x) { return 0.8 - 0.4 * x.Norml2(); }
double BallTime(const Vector& x) {
  return std::pow(10.0, -1.0 + 3.0 * (1.0 - x.Norml2()) + 0.5 * x[0]);
}

void GravitatingBall() {
  const std::string label = "gravitating ball";
  const int dim = 3, order = 3;
  Mesh smesh(MeshFile(dim).c_str(), 1, 1);
  ParMesh pmesh(MPI_COMM_WORLD, smesh);
  ParSubMesh body(ParSubMesh::CreateFromDomain(pmesh, BodyMarker(pmesh)));
  H1_FECollection fec(order, dim);
  ParFiniteElementSpace fes_u(&body, &fec, dim);
  ParFiniteElementSpace fes_phi(&pmesh, &fec);
  ConstantCoefficient kappa(kKappa);
  FunctionCoefficient mu(BallRigidity), rho(BallDensity), tau(BallTime);
  FunctionCoefficient sigma(SurfaceLoad);
  Array<int> surface = SurfaceMarker(body);
  using Problem = LinearQuasiStaticMixedSelfGravitatingProblem;

  // 0: the default; 1: the default problem, B with no matrix; 2: the
  // displacement block with no matrix; 3: nothing assembled.
  std::vector<double> history[4];
  for (const int route : {0, 1, 2, 3}) {
    auto maxwell = IsotropicMaxwellRheology::Maxwell(dim, kappa, mu, tau);
    MixedProblemConstruction construction;
    construction.matrix_free = (route == 3);
    Problem p(&fes_u, &fes_phi, maxwell, rho, kG, kDtNDegree, nullptr, {},
              construction);
    p.SetSurfaceLoad(sigma, surface);
    p.SetRelTol(1e-10);
    if (route == 2) {
      p.SetMatrixFree(true);
    }
    // The integrators' own rules on every route (by default an assembled
    // stiffness is on a named rule and the operator holds the internal
    // variables at its points, which is another discretisation from that
    // of the routes with no matrix on their own rules).
    if (route < 2) {
      p.SetStiffnessQuadrature(-1);
    }
    VO op(p, -1, VO::StrainMap::Galerkin,
          route == 1 ? VO::Coupling::MatrixFree : VO::Coupling::Auto,
          VO::kOwnRules);
    Check(op.MatrixFreeCoupling() == (route != 0) ? 0.0 : 1.0, 0.0,
          label + ": B held as expected, route " + std::to_string(route));
    Check(op.Collocated() ? 1.0 : 0.0, 0.0, label + ": not collocated");
    ExponentialTrapezoidSolver trapezoid;
    trapezoid.Init(op);
    ExponentialEulerSolver euler;
    euler.Init(op);
    BackwardEulerSolver backward;
    backward.Init(op);
    Vector m(op.Height());
    m = 0.0;
    double t = 0.0;
    auto& h = history[route];
    const auto record = [&]() {
      Check(op.SolveElastic(m, t) ? 0.0 : 1.0, 0.0,
            label + ": a solve, route " + std::to_string(route));
      h.push_back(L2Norm(p.Displacement()));
      h.push_back(L2Norm(p.Potential()));
      h.push_back(GlobalNorm(m));
    };
    double dt = 0.5;
    trapezoid.Step(m, t, dt);
    trapezoid.Step(m, t, dt);
    record();
    dt = 1.5;
    trapezoid.Step(m, t, dt);
    record();
    dt = 0.2;
    euler.Step(m, t, dt);
    record();
    dt = 1.5;
    trapezoid.Step(m, t, dt);
    record();
    dt = 1.0;
    op.SetTime(t);
    backward.Step(m, t, dt);
    record();
  }
  // The two runs' solves agree to the solver's tolerance, not to rounding
  // (the default problem's AMG on a device with two ranks; B itself is
  // held to rounding in TestStrainCouplingOperator and below).
  Check(Worst(history[1], history[0]), 1e-6,
        label + ": the history, B with no matrix");
  Check(Worst(history[2], history[0]), 1e-6,
        label + ": the history, the displacement block with no matrix");
  Check(Worst(history[3], history[0]), 1e-6,
        label + ": the history, nothing assembled");
  if (Mpi::Root()) {
    std::cout << label << ": histories differ from the default's by "
              << Worst(history[1], history[0]) << " (B with no matrix), "
              << Worst(history[2], history[0]) << " (displacement block), "
              << Worst(history[3], history[0]) << " (nothing assembled)\n";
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

// A traction on the faces near x = 0 and x = 1 with no net force or moment.
void Pull(const Vector& x, Vector& t) {
  t = 0.0;
  if (std::abs(x[0] - 0.5) > 0.4) {
    t[0] = 2.0 * x[0] - 1.0;
  }
}

double BodyTime(const Vector& x) {
  return std::pow(10.0, -1.5 + 3.0 * x[2] + x[0]);
}
double BodyRigidity(const Vector& x) { return 1.0 + 0.5 * x[2]; }

struct BodyRun {
  std::vector<double> history;
  double misfit = 0.0;  // of the elimination, the worst over the steps
  bool collocated = false;
  bool matrix_free_coupling = false;
  bool moduli_at_points = false;
  int assemblies = 0;  // of the problem's operator
  int refreshes = 0;   // of its moduli at the points
};

// Four trapezoid steps; after each, the displacement the step left against
// the unrelaxed operator's for the new state.
BodyRun RunBody(ParFiniteElementSpace& fes, const Calidore::Rheology& rheology,
                int excess, bool matrix_free, int internal_order,
                VO::Coupling coupling, const std::string& label,
                int op_rule = VO::kProblemRule) {
  VectorFunctionCoefficient pull(3, Pull);
  Array<int> all(fes.GetMesh()->bdr_attributes.Max());
  all = 1;
  LinearQuasiStaticTractionProblem p(&fes, rheology, pull, all);
  if (matrix_free) {
    MatrixFreePMultigrid::Options options;
    options.quadrature_excess = excess;
    p.SetMatrixFree(true, options);
  }
  if (!matrix_free && op_rule == VO::kOwnRules) {
    p.SetStiffnessQuadrature(-1);  // the stiffness as the operator's forms
  }
  p.SetRelTol(1e-12);
  VO op(p, internal_order, VO::StrainMap::Galerkin, coupling, op_rule);
  BodyRun run;
  run.collocated = op.Collocated();
  run.matrix_free_coupling = op.MatrixFreeCoupling();
  ExponentialTrapezoidSolver trapezoid;
  trapezoid.Init(op);
  Vector m(op.Height());
  m = 0.0;
  double t = 0.0, dt = 0.4;
  Vector zero(3);
  zero = 0.0;
  VectorConstantCoefficient z(zero);
  for (int step = 0; step < 4; step++) {
    trapezoid.Step(m, t, dt);
    ParGridFunction left(&fes), du(&fes);
    left = p.Displacement();
    // The solve starts from the step's displacement and stops at once
    // if that already satisfies the unrelaxed equation to the tolerance.
    op.InvalidateDisplacement();
    Check(op.SolveElastic(m, t) ? 0.0 : 1.0, 0.0, label + ": a solve");
    du = p.Displacement();
    const double norm = du.ComputeL2Error(z);
    du -= left;
    run.history.push_back(norm);
    run.misfit = std::max(run.misfit, du.ComputeL2Error(z) / norm);
  }
  run.moduli_at_points = op.RefreshesModuliAtPoints();
  run.assemblies = p.NumAssemblies();
  run.refreshes = p.NumModuliRefreshes();
  // The history is of the displacement alone: the norm of the state's
  // vector depends on the internal space, which the runs do not share.
  return run;
}

void CurvedHexahedra() {
  const std::string label = "curved hexahedra";
  const int order = 3;
  auto smesh = Mesh::MakeCartesian3D(3, 3, 3, Element::HEXAHEDRON);
  // Two regions for the composite body: attribute 2 above z = 1/2.
  for (int e = 0; e < smesh.GetNE(); e++) {
    Vector centre;
    smesh.GetElementCenter(e, centre);
    smesh.SetAttribute(e, centre[2] > 0.5 ? 2 : 1);
  }
  smesh.SetAttributes();
  smesh.SetCurvature(2);
  smesh.Transform(Jiggle);
  ParMesh pmesh(MPI_COMM_WORLD, smesh);
  H1_FECollection fec(order, 3);
  ParFiniteElementSpace fes(&pmesh, &fec, 3);
  ConstantCoefficient kappa(2.0);
  FunctionCoefficient mu(BodyRigidity), tau(BodyTime);
  auto maxwell = IsotropicMaxwellRheology::Maxwell(3, kappa, mu, tau);

  // Assembled: on the integrators' own rules (the reference of the
  // routes with no matrix on theirs), and as the operator makes it when
  // left to itself, on a named rule with the internal variables at its
  // points.
  const auto assembled = RunBody(fes, maxwell, -1, false, -1,
                                 VO::Coupling::Auto, label, VO::kOwnRules);
  const auto assembled_default =
      RunBody(fes, maxwell, -1, false, -1, VO::Coupling::Auto, label);
  const auto own_rules =
      RunBody(fes, maxwell, -1, true, -1, VO::Coupling::Auto, label);
  const auto collocated =
      RunBody(fes, maxwell, 1, true, -1, VO::Coupling::Auto, label);
  const auto collocated_b =
      RunBody(fes, maxwell, 1, true, -1, VO::Coupling::Assembled, label);
  const auto order_given =
      RunBody(fes, maxwell, 1, true, order, VO::Coupling::Auto, label);
  const auto wider =
      RunBody(fes, maxwell, 3, true, -1, VO::Coupling::Auto, label);

  Check(assembled.collocated || own_rules.collocated ? 1.0 : 0.0, 0.0,
        label + ": not collocated on the integrators' own rules");
  Check(own_rules.matrix_free_coupling ? 0.0 : 1.0, 0.0,
        label + ": B with no matrix under SetMatrixFree");
  Check(Worst(own_rules.history, assembled.history), 1e-8,
        label + ": the history with no matrix, the integrators' own rules");

  Check(collocated.collocated && wider.collocated ? 0.0 : 1.0, 0.0,
        label + ": collocated with a named rule");
  Check(assembled_default.collocated && !assembled_default.moduli_at_points
            ? 0.0
            : 1.0,
        0.0, label + ": assembled, collocated by default");
  Check(assembled_default.misfit, 1e-9,
        label + ": the elimination, assembled and collocated");
  Check(Worst(assembled_default.history, assembled.history), 2e-3,
        label + ": the history, assembled and collocated");
  Check(order_given.collocated ? 1.0 : 0.0, 0.0,
        label + ": not collocated with the order given");
  // The effective modulus and the returns to the unrelaxed one (the
  // check of the elimination makes one after every step) are written at
  // the points: the operator is made once.
  Check(collocated.moduli_at_points && wider.moduli_at_points ? 0.0 : 1.0, 0.0,
        label + ": collocated, the moduli go to the points");
  Check(own_rules.moduli_at_points || order_given.moduli_at_points ? 1.0 : 0.0,
        0.0, label + ": not collocated, the operator is made again");
  Check(collocated.assemblies, 1, label + ": collocated, one assembly");
  Check(collocated.refreshes >= 8 ? 0.0 : 1.0, 0.0,
        label + ": collocated, the refreshes counted");
  Check(own_rules.assemblies > 1 && own_rules.refreshes == 0 ? 0.0 : 1.0, 0.0,
        label + ": not collocated, assemblies and no refresh");
  Check(collocated.misfit, 1e-9, label + ": the elimination, collocated");
  Check(wider.misfit, 1e-9,
        label + ": the elimination, collocated, rules of order 2 p + 3");
  Check(collocated_b.matrix_free_coupling ? 1.0 : 0.0, 0.0,
        label + ": B assembled when asked");
  Check(Worst(collocated.history, collocated_b.history), 1e-10,
        label + ": B by kernels and B assembled on the rule");
  // Other rules, and the strain at the points: another discretisation of
  // the same problem.
  Check(Worst(collocated.history, assembled.history), 2e-3,
        label + ": the history, collocated");
  Check(Worst(wider.history, assembled.history), 2e-3,
        label + ": the history, collocated, rules of order 2 p + 3");
  if (Mpi::Root()) {
    std::cout << label << ": elimination misfit " << assembled.misfit
              << " by default, " << order_given.misfit
              << " with the rule named and the order given, "
              << collocated.misfit << " collocated; the collocated history "
              << "differs from the default's by "
              << Worst(collocated.history, assembled.history) << "\n";
  }

  // The composite body: elastic below, Maxwell above.
  IsotropicElasticRheology elastic(3, kappa, mu);
  std::vector<RheologyRegion> regions(2);
  regions[0].marker.SetSize(2);
  regions[0].marker[0] = 1;
  regions[0].marker[1] = 0;
  regions[0].rheology = &elastic;
  regions[1].marker.SetSize(2);
  regions[1].marker[0] = 0;
  regions[1].marker[1] = 1;
  regions[1].rheology = &maxwell;
  CompositeRheology composite(3, regions);
  const std::string two = label + ", two regions";
  const auto composite_assembled = RunBody(
      fes, composite, -1, false, -1, VO::Coupling::Auto, two, VO::kOwnRules);
  const auto composite_default =
      RunBody(fes, composite, -1, false, -1, VO::Coupling::Auto, two);
  Check(composite_default.collocated ? 0.0 : 1.0, 0.0,
        two + ": assembled, collocated by default");
  Check(composite_default.misfit, 1e-9,
        two + ": the elimination, assembled and collocated");
  const auto composite_own =
      RunBody(fes, composite, -1, true, -1, VO::Coupling::Auto, two);
  const auto composite_collocated =
      RunBody(fes, composite, 1, true, -1, VO::Coupling::Auto, two);
  Check(Worst(composite_own.history, composite_assembled.history), 1e-8,
        two + ": the history with no matrix");
  Check(composite_collocated.collocated ? 0.0 : 1.0, 0.0, two + ": collocated");
  Check(composite_collocated.misfit, 1e-9, two + ": the elimination");
  Check(Worst(composite_collocated.history, composite_assembled.history), 2e-3,
        two + ": the history, collocated");
}

}  // namespace

int main(int argc, char* argv[]) {
  Mpi::Init(argc, argv);
  Hypre::Init();
  const char* name = std::getenv("CALIDORE_TEST_DEVICE");
  Device device(name ? name : "cpu");
  GravitatingBall();
  CurvedHexahedra();
  if (Mpi::Root()) {
    std::cout << num_checks - num_fails << " of " << num_checks
              << " checks passed\n";
  }
  return num_fails == 0 ? 0 : 1;
}
