/*
  Parallel tests for the nonlinear class with a fluid region given by
  its pressure profile (NonlinearSelfGravitatingProblem::SetProfileFluid),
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
  PWConstCoefficient rho{MantleDensity()};
  Array<int> core{1};
  int degree = 0;

  // With an excess of the Bullen parameter the core is stratified, and
  // its region has the degree.
  explicit Model(real_t excess = 0.0, int degree_ = 0) : degree(degree_) {
    profile.SetBullenExcess(excess);
    reference.Prepare(profile);
  }
  ProfileRegion Region() { return ProfileRegion{core, &profile, degree}; }
};

struct Result {
  double u = 0.0, zeta = 0.0, shift = 0.0, mass = 0.0;
  std::vector<double> steps;
};

// The solve under the load on the given spaces; with `checks`, the
// reference as a solution without load and the mass kept.
template <class Space>
Result Solve(Model& m, Space& fes_u, Space& fes_zeta, Space& fes_c,
             const std::string& label, bool checks,
             bool eliminate_border = false) {
  EquilibriumPotential potential(fes_zeta, m.rho, {{m.core, &m.profile}}, kG,
                                 DtNDegree(kDim));
  Vector start(1);
  start = 2.0;
  potential.SetStartFromDensities(start);
  Check(potential.Solve() ? 0.0 : 1.0, 0.0, label + " equilibrium potential");
  auto E = NewRadialContinuation(fes_u, fes_c, m.core, kRc, kR,
                                 OuterRadius(kDim));
  Mesh& body = *fes_u.GetMesh();
  Array<int> surface(body.bdr_attributes.Max());
  surface = 0;
  surface[body.bdr_attributes.Max() - 1] = 1;
  FunctionCoefficient sigma(Load);

  if (checks) {
    NonlinearSelfGravitatingProblem at_rest(&fes_u, &fes_zeta, &fes_c, *E,
                                            m.law, m.rho, kG, DtNDegree(kDim));
    at_rest.SetProfileFluid({m.Region()}, potential.Potential());
    Vector r_u, r_zeta, r_gamma;
    at_rest.Residual(r_u, r_zeta, r_gamma);
    Check(GlobalMax(r_u), 1e-10, label + " the reference's residual, u");
    Check(GlobalMax(r_zeta), 1e-10, label + " the reference's residual, zeta");
    Check(r_gamma.Normlinf(), 1e-12,
          label + " the reference's residual, the mass");
  }

  NonlinearSelfGravitatingProblem problem(&fes_u, &fes_zeta, &fes_c, *E, m.law,
                                          m.rho, kG, DtNDegree(kDim));
  problem.SetProfileFluid({m.Region()}, potential.Potential());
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
void RunCase(int order, const std::string& label, bool buffer_rank = false,
             real_t excess = 0.0, int degree = 0,
             bool eliminate_border = false) {
  Mesh smesh(CoreMeshFile(kDim).c_str(), 1, 1);
  Array<int> body_attr({2}), complement_attr({1, 3});
  H1_FECollection fec(order, kDim);
  Model m(excess, degree);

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
      partitioning[e] = smesh.GetAttribute(e) == 3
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
  if (Mpi::Root()) {
    std::cout << num_checks - num_fails << " of " << num_checks
              << " checks passed\n";
  }
  return num_fails == 0 ? 0 : 1;
}
