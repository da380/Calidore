/*
  Parallel tests for the nonlinear class with a fluid region given by
  its pressure profile (QuasiStaticSelfGravitatingProblem::SetProfileFluid),
  on the disc with a fluid core of TestNonlinearProfileFluid.cpp. Run
  with 1, 2 and 4 ranks; a standalone MPI program that fails if any
  check does.

  Every rank also builds the serial problem on the whole mesh; the
  parallel and serial solutions are compared through quantities that do
  not depend on the partition: the L2 norms of the displacement and of
  the potential's change, the core's level shift and mass, and the
  corrections of each iteration of Newton's method proper. In parallel
  as well: the reference as a solution without load, and the core's
  mass kept at the solution. On more than one rank, again with one rank
  holding the buffer and none of the body or the core. And with the
  core stably stratified, its change of the Bernoulli function a
  polynomial in the label; and each with the linear solves eliminating
  the fluid's border in place of the fields.

  And on the disc with an inner core (a fluid shell between two solids,
  the continuation from both its walls, the inner core's rotation
  removed), under a load with a part of degree one, which moves the
  inner core within the fluid: the same comparisons, with a rank that
  holds the buffer alone, and with the border eliminated.
*/

#include <mpi.h>

#include <cmath>
#include <iostream>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include "Calidore.hpp"
#include "EquilibriumPotentialTestCommon.hpp"
#include "MixedProblemTestCommon.hpp"
#include "NonlinearTestCommon.hpp"
#include "RadialNonlinearReference.hpp"
#include "mfem.hpp"

using namespace mfem;
using namespace Calidore;
using namespace equilibrium_potential_test;

namespace {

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

double RelErr(double a, double b) { return std::abs(a - b) / std::abs(b); }

constexpr real_t kLambda = 5.0, kMu = 5.0;
constexpr int kDim = 2;

double Load(const Vector& x) {
  const double c = x[1] / x.Norml2();
  return 0.02 * (1.0 + 0.5 * (3.0 * c * c - 1.0));
}

double L2Norm(const GridFunction& u) {
  const int vdim = u.FESpace()->GetVDim();
  if (vdim == 1) {
    ConstantCoefficient z(0.0);
    return u.ComputeL2Error(z);
  }
  Vector zero(vdim);
  zero = 0.0;
  VectorConstantCoefficient z(zero);
  return u.ComputeL2Error(z);  // global for a ParGridFunction
}

double GlobalMax(const Vector& v) {
  double local = v.Size() > 0 ? v.Normlinf() : 0.0, global = 0.0;
  MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  return global;
}

// The model and the mantle's law about the hydrostatic stress of the
// radial reference, whose datum the profile carries.
struct Model {
  Radial model{equilibrium_potential_test::Model(kDim)};
  TabulatedProfile profile{ModelProfile(model)};
  radial_reference::RadialNonlinearReference reference{
      kDim, kRc, kR, kG, kRhoM, kLambda, kMu, &profile, profile.LowestLevel()};
  ConstantCoefficient lambda{kLambda}, mu{kMu};
  IsotropicElasticTensorCoefficient Xi{kDim, lambda, mu};
  MatrixFunctionCoefficient T0{kDim, [this](const Vector& x, DenseMatrix& S) {
                                 S.SetSize(kDim);
                                 S = 0.0;
                                 const real_t p =
                                     reference.ShellPressure(x.Norml2());
                                 S(0, 0) = S(1, 1) = -p;
                               }};
  QuadraticMaterialLaw law{kDim, Xi, &T0};
  // The law with a part that has no energy, its tangent not symmetric
  // (taken with `skewed`).
  nonlinear_test::SkewedLaw without_energy{law, 1.5};
  bool skewed = false;
  MaterialLaw& Law() {
    return skewed ? static_cast<MaterialLaw&>(without_energy) : law;
  }
  PWConstCoefficient rho{MantleDensity()};
  Array<int> core{1};
  int degree = 0;
  // The mesh and its parts, and what the solve takes from the model.
  Array<int> body_attr{2}, complement_attr{1, 3}, inner;
  int buffer_attribute = 3;
  real_t wall = kRc, inner_wall = 0.0, outer = OuterRadius(kDim), start = 2.0;
  double (*load)(const Vector&) = Load;
  std::string MeshFile() const { return CoreMeshFile(kDim); }

  // With an excess of the Bullen parameter the core is stratified, and
  // its region has the degree.
  explicit Model(real_t excess = 0.0, int degree_ = 0) : degree(degree_) {
    profile.SetBullenExcess(excess);
    reference.Prepare(profile);
  }
  ProfileRegion Region() { return ProfileRegion{core, &profile, degree}; }
};

// The disc with an inner core: a dense inner core, a neutral fluid shell
// whose density falls outwards, a uniform mantle; the solids about the
// hydrostatic stress of the radial model, with its moduli those of
// small motions (RadialHydrostaticBackground).
double InnerCoreLoad(const Vector& x) {
  const double r = x.Norml2(), c = x[1] / r;
  return 0.02 * (1.0 + 0.4 * x[0] / r + 0.5 * (2.0 * c * c - 1.0));
}

struct InnerCoreModel {
  static constexpr double kInner = 1230.0 / 6371.0, kOuterWall = 3483.0 / 6371.0;
  static double FluidDensity(double r) {
    const double t = (r * r - kInner * kInner) /
                     (kOuterWall * kOuterWall - kInner * kInner);
    return 2.4 - 0.6 * t;
  }
  static double Density(double r) {
    return r < kInner ? 3.0 : r < kOuterWall ? FluidDensity(r) : 1.0;
  }
  static PWConstCoefficient SolidDensity() {
    Vector values(4);
    values = 0.0;
    values(0) = 3.0;
    values(2) = 1.0;
    return PWConstCoefficient(values);
  }
  static double Outer() {
    Mesh mesh(self_grav_test::ThreeLayerMeshFile(kDim).c_str(), 1, 1);
    Vector lo, hi;
    mesh.GetBoundingBox(lo, hi);
    return hi.Normlinf();
  }
  // The fluid's density against the model's level, which vanishes on the
  // outer circle.
  static TabulatedProfile Profile(const RadialHydrostaticBackground& bg,
                                  double outer) {
    auto level = [&](double r) {
      const int n = 400;
      double sum = 0.0;
      for (int i = 0; i < n; i++) {
        const double a = r + (1.0 - r) * i / n, b = r + (1.0 - r) * (i + 1) / n;
        sum += (b - a) *
               (bg.GravityAt(a) + 4.0 * bg.GravityAt(0.5 * (a + b)) +
                bg.GravityAt(b)) /
               6.0;
      }
      return -bg.GravityAt(1.0) * std::log(outer) - sum;
    };
    std::vector<real_t> levels, densities;
    const int table = 400;
    for (int i = 0; i <= table; i++) {
      const double r = std::sqrt(
          kInner * kInner +
          (kOuterWall * kOuterWall - kInner * kInner) * i / table);
      levels.push_back(level(r));
      densities.push_back(FluidDensity(r));
    }
    return TabulatedProfile(levels, densities);
  }

  real_t outer = Outer();
  RadialHydrostaticBackground bg{
      kDim, Density, [](double) { return 25.0 / 3.0; },
      [](double r) { return r < kInner || r > kOuterWall ? 5.0 : 0.0; }, kG,
      1.0};
  QuadraticMaterialLaw law{kDim, bg.ElasticTensor(), &bg.EquilibriumStress()};
  MaterialLaw& Law() { return law; }
  PWConstCoefficient rho{SolidDensity()};
  TabulatedProfile profile{Profile(bg, outer)};
  Array<int> core{2}, body_attr{1, 3}, complement_attr{2, 4}, inner{1};
  int buffer_attribute = 4;
  real_t wall = kOuterWall, inner_wall = kInner, start = 2.1;
  double (*load)(const Vector&) = InnerCoreLoad;

  InnerCoreModel() {
    profile.SetDatum(bg.PressureAt(kOuterWall) -
                     profile.Pressure0(profile.HighestLevel()));
  }
  ProfileRegion Region() { return ProfileRegion{core, &profile}; }
  std::string MeshFile() const {
    return self_grav_test::ThreeLayerMeshFile(kDim);
  }
};

struct Result {
  double u = 0.0, zeta = 0.0, shift = 0.0, mass = 0.0, third = 0.0;
  std::vector<double> steps;
};

// The solve under the load on the given spaces; with `checks`, the
// reference as a solution without load and the mass kept.
template <class Space, class M>
Result Solve(M& m, Space& fes_u, Space& fes_zeta, Space& fes_c,
             const std::string& label, bool checks,
             bool eliminate_border = false) {
  EquilibriumPotential potential(fes_zeta, m.rho, {{m.core, &m.profile}}, kG,
                                 DtNDegree(kDim));
  Vector start(1);
  start = m.start;
  potential.SetStartFromDensities(start);
  Check(potential.Solve() ? 0.0 : 1.0, 0.0, label + " equilibrium potential");
  RadialContinuationOptions continuation;
  continuation.inner_wall_radius = m.inner_wall;
  auto E = NewRadialContinuation(fes_u, fes_c, m.core, m.wall, kR, m.outer,
                                 continuation);
  Mesh& body = *fes_u.GetMesh();
  Array<int> surface(body.bdr_attributes.Max());
  surface = 0;
  surface[body.bdr_attributes.Max() - 1] = 1;
  FunctionCoefficient sigma(m.load);

  if (checks) {
    QuasiStaticSelfGravitatingProblem at_rest(
        &fes_u, &fes_zeta, &fes_c, *E, m.Law(), m.rho, kG, DtNDegree(kDim));
    at_rest.SetProfileFluid({m.Region()}, potential.Potential());
    if (m.inner.Size() > 0) {
      at_rest.AddRegionRotations(m.inner);
    }
    Vector r_u, r_zeta, r_gamma;
    at_rest.Residual(r_u, r_zeta, r_gamma);
    Check(GlobalMax(r_u), 1e-10, label + " the reference's residual, u");
    Check(GlobalMax(r_zeta), 1e-10, label + " the reference's residual, zeta");
    Check(r_gamma.Normlinf(), 1e-12,
          label + " the reference's residual, the mass");
  }

  QuasiStaticSelfGravitatingProblem problem(
      &fes_u, &fes_zeta, &fes_c, *E, m.Law(), m.rho, kG, DtNDegree(kDim));
  problem.SetProfileFluid({m.Region()}, potential.Potential());
  if (m.inner.Size() > 0) {
    problem.AddRegionRotations(m.inner);
  }
  problem.SetSurfaceLoad(sigma, surface);
  problem.Options().refresh_contraction = 0.0;
  problem.Options().eliminate_fluid_border = eliminate_border;
  Check(problem.Solve() ? 0.0 : 1.0, 0.0, label + " solve");
  Result r;
  r.u = L2Norm(problem.Displacement());
  if constexpr (std::is_same_v<Space, ParFiniteElementSpace>) {
    Check(problem.IsParallel() ? 0.0 : 1.0, 0.0, label + " parallel spaces");
    ParGridFunction dz(static_cast<ParGridFunction&>(problem.Potential()));
    dz -= problem.ReferencePotential();
    r.zeta = L2Norm(dz);
  } else {
    GridFunction dz(problem.Potential());
    dz -= problem.ReferencePotential();
    r.zeta = L2Norm(dz);
  }
  r.shift = problem.LevelShifts().Norml2();
  r.mass = problem.FluidMasses().Norml2();
  r.steps = problem.Corrections();
  {
    // The tangent's derivative along the state on the state, paired
    // with the state (the third variation on rows that no partition
    // changes): by the terms' own third variations, which with a
    // neutral core is the whole of it, and by differences of the
    // tangent. The two are held together loosely here: a table's
    // density is a cubic with one derivative, its second derivative
    // jumps at the table's levels by a part in the number of them, and
    // differences that reach across levels do not have the value the
    // third variation has at the points (the inner core's table, of
    // 400 levels, shows it at 2e-5; TestStaticSecondOrder holds them
    // together on a smooth profile).
    QuasiStaticSelfGravitatingProblem::StateRows state, third;
    problem.GetState(state);
    ThirdVariationOptions how;
    how.method = ThirdVariationOptions::Method::Exact;
    problem.TangentDerivative(state, state, third, how);
    r.third = problem.Pair(third, state);
    how.method = ThirdVariationOptions::Method::Differences;
    problem.TangentDerivative(state, state, third, how);
    Check(RelErr(r.third, problem.Pair(third, state)), 1e-3,
          label + " the tangent's derivative: the terms' own third "
                  "variations against differences of the tangent");
  }
  if (checks) {
    Vector r_u, r_zeta, r_gamma;
    problem.Residual(r_u, r_zeta, r_gamma);
    Check(r_gamma.Normlinf() / r.mass, 1e-10, label + " the mass is kept");
    // Newton's method proper: the last corrections fall quadratically.
    const auto n = r.steps.size();
    Check(n >= 3 ? 0.0 : 1.0, 0.0, label + " at least three iterations");
    if (n >= 3) {
      Check(r.steps[2] / r.steps[1], 0.05, label + " quadratic convergence");
    }
  }
  return r;
}

// With `buffer_rank` the last rank holds the buffer and no element of the
// body or the core, which the others share. With an excess the core is
// stratified, its region of the degree. With `eliminate_border` the
// parallel problem's linear solves eliminate the fluid's border in place
// of the fields (the serial one's do not: the two routes are compared
// as well).
template <class M>
void RunModel(M& m, int order, const std::string& label, bool buffer_rank,
              bool eliminate_border) {
  Mesh smesh(m.MeshFile().c_str(), 1, 1);
  const Array<int>& body_attr = m.body_attr;
  const Array<int>& complement_attr = m.complement_attr;
  H1_FECollection fec(order, kDim);

  Result serial;
  {
    SubMesh body(SubMesh::CreateFromDomain(smesh, body_attr));
    SubMesh complement(SubMesh::CreateFromDomain(smesh, complement_attr));
    FiniteElementSpace fes_u(&body, &fec, kDim), fes_zeta(&smesh, &fec);
    FiniteElementSpace fes_c(&complement, &fec, kDim);
    serial = Solve(m, fes_u, fes_zeta, fes_c, label + " serial", false);
  }

  Array<int> partitioning;
  if (buffer_rank) {
    const int ranks = Mpi::WorldSize();
    partitioning.SetSize(smesh.GetNE());
    int next = 0;
    for (int e = 0; e < smesh.GetNE(); e++) {
      partitioning[e] = smesh.GetAttribute(e) == m.buffer_attribute
                            ? ranks - 1
                            : (next++ * (ranks - 1)) / smesh.GetNE();
    }
  }
  ParMesh pmesh(MPI_COMM_WORLD, smesh,
                buffer_rank ? partitioning.GetData() : nullptr);
  ParSubMesh body(ParSubMesh::CreateFromDomain(pmesh, body_attr));
  ParSubMesh complement(ParSubMesh::CreateFromDomain(pmesh, complement_attr));
  ParFiniteElementSpace fes_u(&body, &fec, kDim), fes_zeta(&pmesh, &fec);
  ParFiniteElementSpace fes_c(&complement, &fec, kDim);
  if (buffer_rank && Mpi::WorldRank() == Mpi::WorldSize() - 1) {
    Check(body.GetNE(), 0.0, label + " the last rank holds no body element");
  }
  const Result par =
      Solve(m, fes_u, fes_zeta, fes_c, label, true, eliminate_border);
  Check(RelErr(par.u, serial.u), 1e-7, label + " |u|");
  Check(RelErr(par.zeta, serial.zeta), 1e-7, label + " |zeta - zeta0|");
  Check(RelErr(par.shift, serial.shift), 1e-7, label + " the level shift");
  Check(RelErr(par.mass, serial.mass), 1e-9, label + " the core's mass");
  Check(RelErr(par.third, serial.third), 1e-7,
        label + " the tangent's derivative on the state");
  Check(par.steps.size() == serial.steps.size() ? 0.0 : 1.0, 0.0,
        label + " iterations");
  for (auto k = 0u; k < par.steps.size() && k < serial.steps.size(); k++) {
    if (serial.steps[k] > 1e-8 * serial.u) {
      Check(RelErr(par.steps[k], serial.steps[k]), 1e-4,
            label + " correction " + std::to_string(k + 1));
    }
  }
  if (Mpi::Root()) {
    std::cout << label << ": |u| " << par.u << " (serial " << serial.u
              << "), shift " << par.shift << " (" << serial.shift << "), "
              << par.steps.size() << " iterations\n";
  }
}

// Backtracking (NewtonOptions::backtracking) under a load taken off the
// body that whole corrections do not reach from the reference: the
// lengths taken and the state, against the serial problem's.
void RunBacktracking(const std::string& label) {
  Model m;
  Mesh smesh(m.MeshFile().c_str(), 1, 1);
  H1_FECollection fec(2, kDim);
  FunctionCoefficient sigma([](const Vector& x) { return -10.0 * Load(x); });
  struct Found {
    bool solved = false;
    double u = 0.0, shift = 0.0;
    std::vector<real_t> lengths;
  };
  auto solve = [&](auto& fes_u, auto& fes_zeta, auto& fes_c) {
    Found found;
    EquilibriumPotential potential(fes_zeta, m.rho, {{m.core, &m.profile}}, kG,
                                   DtNDegree(kDim));
    Vector start(1);
    start = m.start;
    potential.SetStartFromDensities(start);
    if (!potential.Solve()) {
      return found;
    }
    auto E = NewRadialContinuation(fes_u, fes_c, m.core, m.wall, kR, m.outer);
    Mesh& body = *fes_u.GetMesh();
    Array<int> surface(body.bdr_attributes.Max());
    surface = 0;
    surface[body.bdr_attributes.Max() - 1] = 1;
    QuasiStaticSelfGravitatingProblem problem(
        &fes_u, &fes_zeta, &fes_c, *E, m.law, m.rho, kG, DtNDegree(kDim));
    problem.SetProfileFluid({m.Region()}, potential.Potential());
    problem.SetSurfaceLoad(sigma, surface);
    problem.Options().refresh_contraction = 0.0;
    problem.Options().backtracking = 8;
    found.solved = problem.Solve();
    found.u = L2Norm(problem.Displacement());
    found.shift = problem.LevelShifts()(0);
    found.lengths = problem.StepLengths();
    return found;
  };
  Found serial, par;
  {
    SubMesh body(SubMesh::CreateFromDomain(smesh, m.body_attr));
    SubMesh complement(SubMesh::CreateFromDomain(smesh, m.complement_attr));
    FiniteElementSpace fes_u(&body, &fec, kDim), fes_zeta(&smesh, &fec);
    FiniteElementSpace fes_c(&complement, &fec, kDim);
    serial = solve(fes_u, fes_zeta, fes_c);
  }
  {
    ParMesh pmesh(MPI_COMM_WORLD, smesh);
    ParSubMesh body(ParSubMesh::CreateFromDomain(pmesh, m.body_attr));
    ParSubMesh complement(
        ParSubMesh::CreateFromDomain(pmesh, m.complement_attr));
    ParFiniteElementSpace fes_u(&body, &fec, kDim), fes_zeta(&pmesh, &fec);
    ParFiniteElementSpace fes_c(&complement, &fec, kDim);
    par = solve(fes_u, fes_zeta, fes_c);
  }
  Check(serial.solved && par.solved ? 0.0 : 1.0, 0.0, label + " solves");
  Check(RelErr(par.u, serial.u), 1e-7, label + " |u|");
  Check(RelErr(par.shift, serial.shift), 1e-7, label + " the level shift");
  Check(par.lengths.size() == serial.lengths.size() ? 0.0 : 1.0, 0.0,
        label + " iterations");
  for (auto k = 0u; k < par.lengths.size() && k < serial.lengths.size(); k++) {
    Check(std::abs(par.lengths[k] - serial.lengths[k]), 0.0,
          label + " the length of correction " + std::to_string(k + 1));
  }
  Check(!par.lengths.empty() && par.lengths.front() < 1.0 ? 0.0 : 1.0, 0.0,
        label + " the first correction is shortened");
  if (Mpi::Root()) {
    std::cout << label << ": |u| " << par.u << " (serial " << serial.u
              << "), shift " << par.shift << " (" << serial.shift << "), "
              << par.lengths.size() << " iterations, the first correction "
              << "taken by " << (par.lengths.empty() ? 0.0 : par.lengths[0])
              << "\n";
  }
}

// A mantle whose law holds a history, in time (InternalVariableEvolution):
// the Maxwell law about the reference's hydrostatic stress, a branch in
// shear, with or without a power law; under a surface mass that grows
// with the time, two steps of backward Euler from the reference. The
// displacement, the fluid's shift and the size of the state (summed
// over the ranks) against the serial problem's.
void RunHistory(bool power_law, const std::string& label) {
  Model m;
  Mesh smesh(m.MeshFile().c_str(), 1, 1);
  H1_FECollection fec(2, kDim);
  ConstantCoefficient lambda_long(16.0), mu_long(8.0), mu1(4.0), tau1(0.8);
  ConstantCoefficient gamma(1.0), power(3.0), mu0(0.1);
  IsotropicElasticTensorCoefficient C_long(kDim, lambda_long, mu_long);
  PowerLawMaxwellLaw law(kDim, C_long, &m.T0);
  law.AddShearBranch(mu1, tau1);
  if (power_law) {
    law.SetPowerLaw(0, gamma, power, mu0);
  }
  FunctionCoefficient sigma(
      [](const Vector& x, real_t t) { return t * Load(x); });
  struct Found {
    double u = 0.0, shift = 0.0, state = 0.0;
    int solves = 0, failures = 0;
  };
  auto run = [&](auto& fes_u, auto& fes_zeta, auto& fes_c) {
    Found found;
    EquilibriumPotential potential(fes_zeta, m.rho, {{m.core, &m.profile}}, kG,
                                   DtNDegree(kDim));
    Vector start(1);
    start = m.start;
    potential.SetStartFromDensities(start);
    if (!potential.Solve()) {
      found.failures = 1;
      return found;
    }
    auto E = NewRadialContinuation(fes_u, fes_c, m.core, m.wall, kR, m.outer);
    Mesh& body = *fes_u.GetMesh();
    Array<int> surface(body.bdr_attributes.Max());
    surface = 0;
    surface[body.bdr_attributes.Max() - 1] = 1;
    StageLaw stage(law);
    QuasiStaticSelfGravitatingProblem problem(
        &fes_u, &fes_zeta, &fes_c, *E, stage, m.rho, kG, DtNDegree(kDim));
    problem.SetProfileFluid({m.Region()}, potential.Potential());
    problem.SetSurfaceLoad(sigma, surface);
    problem.Options().refresh_contraction = 0.0;
    InternalVariableEvolution evolution(problem, stage);
    evolution.SetAbortOnSolveFailure(false);
    Vector alpha;
    evolution.ReferenceState(alpha);
    BackwardEulerSolver solver;
    solver.Init(evolution);
    real_t t = 0.0, dt = 0.5;
    for (int k = 0; k < 2; k++) {
      solver.Step(alpha, t, dt);
    }
    found.u = L2Norm(problem.Displacement());
    found.shift = problem.LevelShifts()(0);
    found.solves = evolution.NumSolves();
    found.failures = evolution.SolveFailures();
    auto& space = evolution.Space();
    int offset = 0;
    for (int e = 0; e < body.GetNE(); e++) {
      auto* T = body.GetElementTransformation(e);
      const auto& rule = space.GetIntRule(e);
      for (int q = 0; q < rule.GetNPoints(); q++) {
        const auto& ip = rule.IntPoint(q);
        T->SetIntPoint(&ip);
        for (int c = 0; c < law.NumInternal(); c++, offset++) {
          found.state +=
              ip.weight * T->Weight() * alpha[offset] * alpha[offset];
        }
      }
    }
    return found;
  };
  Found serial, par;
  {
    SubMesh body(SubMesh::CreateFromDomain(smesh, m.body_attr));
    SubMesh complement(SubMesh::CreateFromDomain(smesh, m.complement_attr));
    FiniteElementSpace fes_u(&body, &fec, kDim), fes_zeta(&smesh, &fec);
    FiniteElementSpace fes_c(&complement, &fec, kDim);
    serial = run(fes_u, fes_zeta, fes_c);
  }
  {
    ParMesh pmesh(MPI_COMM_WORLD, smesh);
    ParSubMesh body(ParSubMesh::CreateFromDomain(pmesh, m.body_attr));
    ParSubMesh complement(
        ParSubMesh::CreateFromDomain(pmesh, m.complement_attr));
    ParFiniteElementSpace fes_u(&body, &fec, kDim), fes_zeta(&pmesh, &fec);
    ParFiniteElementSpace fes_c(&complement, &fec, kDim);
    par = run(fes_u, fes_zeta, fes_c);
    MPI_Allreduce(MPI_IN_PLACE, &par.state, 1, MPI_DOUBLE, MPI_SUM,
                  MPI_COMM_WORLD);
  }
  Check(serial.failures + par.failures, 0.0, label + " no failed solve");
  Check(serial.u > 1e-3 && serial.state > 1e-10 ? 0.0 : 1.0, 0.0,
        label + " a displacement and a state");
  Check(RelErr(par.u, serial.u), 1e-7, label + " |u|");
  Check(RelErr(par.shift, serial.shift), 1e-7, label + " the level shift");
  Check(RelErr(par.state, serial.state), 1e-7, label + " the state's size");
  Check(par.solves == serial.solves ? 0.0 : 1.0, 0.0,
        label + " static solves");
  if (Mpi::Root()) {
    std::cout << label << ": |u| " << par.u << " (serial " << serial.u
              << "), shift " << par.shift << " (" << serial.shift
              << "), the state's size " << std::sqrt(par.state) << " ("
              << std::sqrt(serial.state) << ")\n";
  }
}

void RunCase(int order, const std::string& label, bool buffer_rank = false,
             real_t excess = 0.0, int degree = 0,
             bool eliminate_border = false, bool skewed = false) {
  Model m(excess, degree);
  m.skewed = skewed;
  RunModel(m, order, label, buffer_rank, eliminate_border);
}

void RunInnerCore(const std::string& label, bool buffer_rank = false,
                  bool eliminate_border = false) {
  InnerCoreModel m;
  RunModel(m, 2, label, buffer_rank, eliminate_border);
}

}  // namespace

int main(int argc, char* argv[]) {
  Mpi::Init(argc, argv);
  Hypre::Init();
  RunCase(2, "order 2");
  if (Mpi::WorldSize() > 1) {
    RunCase(2, "order 2, a rank with the buffer alone", true);
  }
  RunCase(2, "order 2, the border eliminated", false, 0.0, 0, true);
  RunCase(2, "order 2, a stratified core", false, 0.3, 3);
  RunCase(2, "order 2, a stratified core, the border eliminated", false, 0.3,
          3, true);
  if (Mpi::WorldSize() > 1) {
    RunCase(2, "order 2, a stratified core, a rank with the buffer alone", true,
            0.3, 3);
  }
  RunCase(2, "order 2, a law whose tangent is not symmetric", false, 0.0, 0,
          false, true);
  RunCase(2,
          "order 2, a law whose tangent is not symmetric, the border "
          "eliminated",
          false, 0.0, 0, true, true);
  RunBacktracking("order 2, backtracking");
  RunHistory(false, "order 2, the Maxwell law in time");
  RunHistory(true, "order 2, the Maxwell law with a power law in time");
  RunInnerCore("an inner core");
  RunInnerCore("an inner core, the border eliminated", false, true);
  if (Mpi::WorldSize() > 1) {
    RunInnerCore("an inner core, a rank with the buffer alone", true);
  }
  if (Mpi::Root()) {
    std::cout << num_checks - num_fails << " of " << num_checks
              << " checks passed\n";
  }
  return num_fails == 0 ? 0 : 1;
}
