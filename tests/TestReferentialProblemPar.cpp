/*
  Parallel tests for LinearQuasiStaticReferentialSelfGravitatingProblem with the
  prescribed vacuum extension (see TestReferentialProblem.cpp for the
  serial suite and the model), for the slip class
  LinearQuasiStaticReferentialSelfGravitatingSlipProblem (single-valued
  and broken zeta), for NewHarmonicExtensionMapping and for the
  equilibrium-stress generators. Run with 1, 2 and 4 ranks; a standalone
  MPI program returning 0 if every check passes, 1 otherwise.

  Every rank also solves the serial problem on the full mesh: serial and
  parallel build the same discrete system (the parallel extension's trace
  rows come from the cross-rank dof pairing and its interior rows from the
  same interpolation), so global L2 norms of the fields are compared
  directly.
*/

#include <mpi.h>

#include <cmath>
#include <iostream>
#include <memory>
#include <numbers>
#include <string>

#include "mfem.hpp"
#include "Calidore.hpp"

using namespace mfem;
using namespace Calidore;

namespace {

constexpr double kG = 0.05;
constexpr double kRho = 1.0;
constexpr double kKappa = 1.0;
constexpr double kMu = 0.5;
constexpr int kDtNDegree = 12;
constexpr double kPi = std::numbers::pi;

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

double Pressure(const Vector& x) {
  const double r2 = x * x;
  const double p = x.Size() == 2
                       ? kPi * kG * kRho * kRho * (1.0 - r2)
                       : 2.0 * kPi * kG * kRho * kRho * (1.0 - r2) / 3.0;
  return std::max(0.0, p);
}

double SurfaceLoad(const Vector& x) {
  const double r = x.Norml2();
  const double c = (x.Size() == 2 ? x[1] : x[2]) / r;
  return 0.02 * (1.0 + 3.0 * c * c);
}

CallableDiffeomorphism IdentityMap(int dim) {
  return CallableDiffeomorphism(
      dim, [](const Vector& x, Vector& y) { y = x; },
      [](const Vector&, DenseMatrix& F) {
        F = 0.0;
        for (int i = 0; i < F.Height(); i++) {
          F(i, i) = 1.0;
        }
      });
}

double L2Norm(const GridFunction& u) {
  const int vdim = u.FESpace()->GetVDim();
  if (vdim == 1) {
    ConstantCoefficient z(0.0);
    return const_cast<GridFunction&>(u).ComputeL2Error(z);
  }
  Vector zero(vdim);
  zero = 0.0;
  VectorConstantCoefficient z(zero);
  return const_cast<GridFunction&>(u).ComputeL2Error(z);
}

// The solve repeated from zero with the block diagonal alone, built on
// the folded displacement block, in place of the default preconditioner
// (SetEulerianPotentialPreconditioner, SetPreconditionerOnFold): the same
// displacement and potential, in no fewer iterations.
void CheckPreconditioners(
    LinearQuasiStaticReferentialSelfGravitatingProblem& problem,
    const std::string& label) {
  Check(problem.EulerianPotentialPreconditioner() ? 0.0 : 1.0, 0.0,
        label + " the Eulerian-potential preconditioner is the default");
  const double u_ref = L2Norm(problem.Displacement());
  const double z_ref = L2Norm(problem.Potential());
  const int its = problem.LastOuterIterations();
  problem.SetEulerianPotentialPreconditioner(false);
  problem.SetPreconditionerOnFold(true);
  problem.ResetSolution();
  Check(problem.Solve() ? 0.0 : 1.0, 0.0, label + " block-diagonal solve");
  Check(RelErr(L2Norm(problem.Displacement()), u_ref), 1e-7,
        label + " displacement under either preconditioner");
  Check(RelErr(L2Norm(problem.Potential()), z_ref), 1e-7,
        label + " potential under either preconditioner");
  const int its_block = problem.LastOuterIterations();
  if (Mpi::Root()) {
    std::cout << label << ": " << its << " iterations, " << its_block
              << " with the block diagonal\n";
  }
  Check(its <= its_block ? 0.0 : 1.0, 0.0,
        label + " no more iterations than the block diagonal");
}

// The potential's column applied by itself (ApplyPotentialColumn) is the
// block operator applied to a potential with no displacement.
void CheckPotentialColumn(
    LinearQuasiStaticReferentialSelfGravitatingProblem& problem,
    const std::string& label) {
  Vector z;
  problem.Potential().GetTrueDofs(z);
  Vector none(problem.Displacement().FESpace()->GetTrueVSize());
  none = 0.0;
  Vector c_block, a_block, c_column, a_column;
  problem.ApplyBlockOperator(none, z, c_block, a_block);
  problem.ApplyPotentialColumn(z, c_column, a_column);
  // A serial problem's vectors are whole on every rank.
  const bool parallel = problem.IsParallel();
  const auto norm = [parallel](const Vector& v) {
    double local = v * v, global = local;
    if (parallel) {
      MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    }
    return std::sqrt(global);
  };
  const double nc = norm(c_block), na = norm(a_block);
  c_column -= c_block;
  a_column -= a_block;
  Check(nc > 0.0 && na > 0.0 ? 0.0 : 1.0, 0.0, label + " column is not zero");
  Check(norm(c_column) / nc, 1e-13, label + " coupling of the column");
  Check(norm(a_column) / na, 1e-13, label + " potential row of the column");
}

void RunCase(int order, const std::string& label) {
  const char* mesh_file = "../data/disc_buffer_2d.msh";
  Mesh smesh(mesh_file, 1, 1);
  const int dim = smesh.Dimension();
  Array<int> body_attr({1}), buffer_attr({2});

  Vector bb_min, bb_max;
  smesh.GetBoundingBox(bb_min, bb_max);
  const double r_out = bb_max.Normlinf();

  auto phi = IdentityMap(dim);
  ConstantCoefficient kappa(kKappa), mu(kMu), rho(kRho);
  FunctionCoefficient p0(Pressure);
  auto C_eff =
      IsotropicElasticTensorCoefficient::FromBulkModulus(dim, kappa, mu);
  BareElasticTensorCoefficient C(dim, C_eff, p0);
  MatrixFunctionCoefficient S(dim, [](const Vector& x, DenseMatrix& S) {
    S.SetSize(x.Size());
    S = 0.0;
    const double p = Pressure(x);
    for (int i = 0; i < x.Size(); i++) {
      S(i, i) = -p;
    }
  });
  ReferentialElasticRheology rheology(dim, C, S, phi);
  FunctionCoefficient sigma(SurfaceLoad);

  // Serial reference on every rank.
  double u_ref = 0.0, z_ref = 0.0;
  {
    SubMesh body(SubMesh::CreateFromDomain(smesh, body_attr));
    SubMesh buffer(SubMesh::CreateFromDomain(smesh, buffer_attr));
    H1_FECollection fec(order, dim);
    FiniteElementSpace fes_u(&body, &fec, dim), fes_zeta(&smesh, &fec);
    FiniteElementSpace fes_buffer(&buffer, &fec, dim);
    LinearQuasiStaticReferentialSelfGravitatingProblem problem(&fes_u, &fes_zeta, rheology,
                                                rho, kG, kDtNDegree);
    auto E = NewRadialVacuumExtension(fes_u, fes_buffer, 1.0, r_out);
    problem.SetPrescribedVacuumExtension(fes_buffer, *E);
    Array<int> surface(body.bdr_attributes.Max());
    surface = 0;
    surface[body.bdr_attributes.Max() - 1] = 1;
    problem.SetSurfaceLoad(sigma, surface);
    problem.SetRelTol(1e-11);
    problem.AssembleForce(0.0);
    Check(problem.Solve() ? 0.0 : 1.0, 0.0, label + " serial solve");
    CheckPotentialColumn(problem, label + " serial");
    u_ref = L2Norm(problem.Displacement());
    z_ref = L2Norm(problem.Potential());
  }

  // Parallel problem.
  ParMesh pmesh(MPI_COMM_WORLD, smesh);
  ParSubMesh body(ParSubMesh::CreateFromDomain(pmesh, body_attr));
  ParSubMesh buffer(ParSubMesh::CreateFromDomain(pmesh, buffer_attr));
  H1_FECollection fec(order, dim);
  ParFiniteElementSpace fes_u(&body, &fec, dim), fes_zeta(&pmesh, &fec);
  ParFiniteElementSpace fes_buffer(&buffer, &fec, dim);
  LinearQuasiStaticReferentialSelfGravitatingProblem problem(&fes_u, &fes_zeta, rheology,
                                              rho, kG, kDtNDegree);
  auto E = NewRadialVacuumExtension(fes_u, fes_buffer, 1.0, r_out);
  problem.SetPrescribedVacuumExtension(fes_buffer, *E);
  Array<int> surface(body.bdr_attributes.Max());
  surface = 0;
  surface[body.bdr_attributes.Max() - 1] = 1;
  FunctionCoefficient sigma2(SurfaceLoad);
  problem.SetSurfaceLoad(sigma2, surface);
  problem.SetRelTol(1e-11);
  problem.AssembleForce(0.0);
  Check(problem.Solve() ? 0.0 : 1.0, 0.0, label + " parallel solve");
  CheckPotentialColumn(problem, label + " parallel");
  CheckPreconditioners(problem, label);
  Check(RelErr(L2Norm(problem.Displacement()), u_ref), 1e-5,
        label + " displacement norm");
  Check(RelErr(L2Norm(problem.Potential()), z_ref), 1e-5,
        label + " potential norm");

  // With the p-multigrid on the displacement block (it acts above order
  // 2; below, the default stands).
  LinearQuasiStaticReferentialSelfGravitatingProblem with_pmg(
      &fes_u, &fes_zeta, rheology, rho, kG, kDtNDegree);
  with_pmg.SetPrescribedVacuumExtension(fes_buffer, *E);
  FunctionCoefficient sigma3(SurfaceLoad);
  with_pmg.SetSurfaceLoad(sigma3, surface);
  with_pmg.SetPreconditionerPMultigrid(true);
  with_pmg.SetRelTol(1e-11);
  with_pmg.AssembleForce(0.0);
  Check(with_pmg.Solve() ? 0.0 : 1.0, 0.0, label + " p-multigrid solve");
  Check(RelErr(L2Norm(with_pmg.Displacement()), u_ref), 1e-5,
        label + " displacement norm with the p-multigrid");
  Check(RelErr(L2Norm(with_pmg.Potential()), z_ref), 1e-5,
        label + " potential norm with the p-multigrid");
  if (Mpi::Root()) {
    std::cout << label << ": " << with_pmg.LastOuterIterations()
              << " iterations with the p-multigrid\n";
  }
}

// Eliminated fluid regions, the construction step of the referential
// closure: geometry and the background potential, serial and parallel.
// At phi_e = id the referential background problem is the mixed class's,
// so the parallel zeta0 equals the parallel Phi0 directly (same space),
// and its global norm equals the serial one.
double FluidCoreDensity(const Vector& x) { return 1.2 - 0.1 * x.Norml2(); }

void RunFluidCoreBackgroundCase(int dim, const std::string& label) {
  Mesh smesh(dim == 2 ? "../data/earth_fluidcore_2d.msh"
                      : "../data/earth_fluidcore_3d.msh",
             1, 1);
  const int order = dim == 2 ? 2 : 1;
  Array<int> solid_attr({2});

  auto phi = IdentityMap(dim);
  ConstantCoefficient kappa(kKappa), mu(kMu), rho(kRho);
  FunctionCoefficient rho_f(FluidCoreDensity);
  auto C =
      IsotropicElasticTensorCoefficient::FromBulkModulus(dim, kappa, mu);
  MatrixFunctionCoefficient S(dim, [](const Vector& x, DenseMatrix& S) {
    S.SetSize(x.Size());
    S = 0.0;
  });
  ReferentialElasticRheology rheology(dim, C, S, phi);
  IsotropicElasticRheology e_rheology(dim, kappa, mu);
  auto make_core = [&](Mesh& solid) {
    FluidRegion core;
    core.attributes = Array<int>({1});
    core.density = &rho_f;
    core.interface_marker.SetSize(solid.bdr_attributes.Max());
    core.interface_marker = 0;
    core.interface_marker[0] = 1;  // the CMB
    return core;
  };

  // Serial reference on every rank.
  double z_ref = 0.0;
  {
    SubMesh body(SubMesh::CreateFromDomain(smesh, solid_attr));
    H1_FECollection fec(order, dim);
    FiniteElementSpace fes_u(&body, &fec, dim), fes_zeta(&smesh, &fec);
    std::vector<FluidRegion> fluids{make_core(body)};
    LinearQuasiStaticReferentialSelfGravitatingProblem problem(
        &fes_u, &fes_zeta, rheology, rho, kG, kDtNDegree, nullptr, fluids);
    z_ref = L2Norm(problem.BackgroundPotential());
  }

  // Parallel problems: the referential zeta0 against the mixed Phi0.
  ParMesh pmesh(MPI_COMM_WORLD, smesh);
  ParSubMesh body(ParSubMesh::CreateFromDomain(pmesh, solid_attr));
  H1_FECollection fec(order, dim);
  ParFiniteElementSpace fes_u(&body, &fec, dim), fes_zeta(&pmesh, &fec);
  std::vector<FluidRegion> fluids{make_core(body)};
  LinearQuasiStaticReferentialSelfGravitatingProblem referential(
      &fes_u, &fes_zeta, rheology, rho, kG, kDtNDegree, nullptr, fluids);
  LinearQuasiStaticMixedSelfGravitatingProblem mixed(
      &fes_u, &fes_zeta, e_rheology, rho, kG, kDtNDegree, nullptr, fluids);
  // ParGridFunction copies: a plain GridFunction copy would slice the
  // parallel type and make the norms rank-local.
  ParGridFunction d(&fes_zeta);
  d = referential.BackgroundPotential();
  d -= mixed.BackgroundPotential();
  const double z_par = L2Norm(referential.BackgroundPotential());
  // The two assemblies differ at their common quadrature (different
  // default rules on curved elements; the serial suite checks the
  // order convergence): 2e-6 at 2-D order 2, 2e-4 at 3-D order 1.
  Check(L2Norm(d) / z_par, dim == 2 ? 1e-5 : 1e-3, label + " zeta0 == Phi0");
  Check(RelErr(z_par, z_ref), 1e-8, label + " zeta0 norm serial == parallel");

  // Without the region the core's mass is missing.
  LinearQuasiStaticReferentialSelfGravitatingProblem solid_only(
      &fes_u, &fes_zeta, rheology, rho, kG, kDtNDegree);
  ParGridFunction d2(&fes_zeta);
  d2 = referential.BackgroundPotential();
  d2 -= solid_only.BackgroundPotential();
  Check(L2Norm(d2) / z_par > 0.1 ? 0.0 : 1.0, 0.0,
        label + " fluid mass present");
}

// The eliminated-fluid glue (SetFluidPotentialGlue), parallel leg: on
// the two-layer fluid-core disc the parallel glue (hypre folds, the
// true-dof nodal glue matrix) builds the same discrete system as the
// serial one, so the global field norms agree; and the parallel
// referential solution cross-checks against the parallel mixed class
// as in the serial suite (u direct, at the discretisation level).
void RunFluidCoreGlueCase(int order, const std::string& label) {
  const char* mesh_file = "../data/earth_fluidcore_2d.msh";
  Mesh smesh(mesh_file, 1, 1);
  const int dim = smesh.Dimension();
  const double r_cmb = 3483.0 / 6371.0;
  const double r_icb = 1221.5 / 6371.0;
  Array<int> fluid_attr({1}), solid_attr({2}), buffer_attr({3});
  Vector bb_min, bb_max;
  smesh.GetBoundingBox(bb_min, bb_max);
  const double r_out = bb_max.Normlinf();

  RadialHydrostaticBackground bg(
      dim,
      [r_cmb, r_icb](double r) {
        return r < r_cmb ? 1.2 - 0.1 * (r - r_icb) / (r_cmb - r_icb) : kRho;
      },
      [](double) { return kKappa; },
      [r_cmb](double r) { return r < r_cmb ? 0.0 : kMu; }, kG, 1.0);
  FunctionCoefficient rho_f([r_cmb, r_icb](const Vector& x) {
    const double r = x.Norml2();
    return 1.2 - 0.1 * (r - r_icb) / (r_cmb - r_icb);
  });
  FunctionCoefficient sigma(SurfaceLoad);
  auto make_core = [&](Mesh& solid) {
    FluidRegion core;
    core.attributes = Array<int>({1});
    core.density = &rho_f;
    core.interface_marker.SetSize(solid.bdr_attributes.Max());
    core.interface_marker = 0;
    core.interface_marker[0] = 1;  // the CMB
    return core;
  };
  auto surface_marker = [](Mesh& solid) {
    Array<int> m(solid.bdr_attributes.Max());
    m = 0;
    m[solid.bdr_attributes.Max() - 1] = 1;
    return m;
  };

  // Serial reference on every rank.
  double u_ref = 0.0, z_ref = 0.0;
  {
    SubMesh body(SubMesh::CreateFromDomain(smesh, solid_attr));
    SubMesh fluid(SubMesh::CreateFromDomain(smesh, fluid_attr));
    SubMesh buffer(SubMesh::CreateFromDomain(smesh, buffer_attr));
    H1_FECollection fec(order, dim);
    FiniteElementSpace fes_u(&body, &fec, dim), fes_zeta(&smesh, &fec);
    FiniteElementSpace fes_fluid(&fluid, &fec, dim);
    FiniteElementSpace fes_buffer(&buffer, &fec, dim);
    std::vector<FluidRegion> fluids{make_core(body)};
    LinearQuasiStaticReferentialSelfGravitatingProblem problem(
        &fes_u, &fes_zeta, bg.Rheology(), bg.Density(), kG, kDtNDegree,
        nullptr, fluids);
    auto Ev = NewRadialVacuumExtension(fes_u, fes_buffer, 1.0, r_out);
    problem.SetPrescribedVacuumExtension(fes_buffer, *Ev);
    auto Ef = NewRadialFluidExtension(fes_u, fes_fluid, r_cmb);
    problem.SetFluidPotentialGlue(fes_fluid, *Ef, bg.Pressure());
    auto surface = surface_marker(body);
    problem.SetSurfaceLoad(sigma, surface);
    problem.SetRelTol(1e-11);
    problem.AssembleForce(0.0);
    Check(problem.Solve() ? 0.0 : 1.0, 0.0, label + " serial glue solve");
    u_ref = L2Norm(problem.Displacement());
    z_ref = L2Norm(problem.Potential());
  }

  // Parallel problem.
  ParMesh pmesh(MPI_COMM_WORLD, smesh);
  ParSubMesh body(ParSubMesh::CreateFromDomain(pmesh, solid_attr));
  ParSubMesh fluid(ParSubMesh::CreateFromDomain(pmesh, fluid_attr));
  ParSubMesh buffer(ParSubMesh::CreateFromDomain(pmesh, buffer_attr));
  H1_FECollection fec(order, dim);
  ParFiniteElementSpace fes_u(&body, &fec, dim), fes_zeta(&pmesh, &fec);
  ParFiniteElementSpace fes_fluid(&fluid, &fec, dim);
  ParFiniteElementSpace fes_buffer(&buffer, &fec, dim);
  std::vector<FluidRegion> fluids{make_core(body)};
  LinearQuasiStaticReferentialSelfGravitatingProblem problem(
      &fes_u, &fes_zeta, bg.Rheology(), bg.Density(), kG, kDtNDegree, nullptr,
      fluids);
  auto Ev = NewRadialVacuumExtension(fes_u, fes_buffer, 1.0, r_out);
  problem.SetPrescribedVacuumExtension(fes_buffer, *Ev);
  auto Ef = NewRadialFluidExtension(fes_u, fes_fluid, r_cmb);
  problem.SetFluidPotentialGlue(fes_fluid, *Ef, bg.Pressure());
  Check(problem.WallTractionResidual(), 1e-12, label + " wall traction");
  auto surface = surface_marker(body);
  FunctionCoefficient sigma2(SurfaceLoad);
  problem.SetSurfaceLoad(sigma2, surface);
  problem.SetRelTol(1e-11);
  problem.AssembleForce(0.0);
  Check(problem.Solve() ? 0.0 : 1.0, 0.0, label + " parallel glue solve");
  CheckPreconditioners(problem, label);
  Check(RelErr(L2Norm(problem.Displacement()), u_ref), 1e-5,
        label + " glue displacement norm");
  Check(RelErr(L2Norm(problem.Potential()), z_ref), 1e-5,
        label + " glue potential norm");
}

// The level border on the referential class, parallel leg: the glue's
// conjugated border columns and the shared builder give the same
// discrete system serial and parallel, so the global field norms agree.
// 3-D (the border's degree-0 physics), order 1, uniform load.
void RunLevelBorderCase(const std::string& label) {
  Mesh smesh("../data/earth_fluidcore_3d.msh", 1, 1);
  const int dim = 3, order = 1;
  const double r_cmb = 3483.0 / 6371.0;
  const double r_icb = 1221.5 / 6371.0;
  Array<int> fluid_attr({1}), solid_attr({2}), buffer_attr({3});
  Vector bb_min, bb_max;
  smesh.GetBoundingBox(bb_min, bb_max);
  const double r_out = bb_max.Normlinf();

  RadialHydrostaticBackground bg(
      dim,
      [r_cmb, r_icb](double r) {
        return r < r_cmb ? 1.2 - 0.1 * (r - r_icb) / (r_cmb - r_icb) : kRho;
      },
      [](double) { return kKappa; },
      [r_cmb](double r) { return r < r_cmb ? 0.0 : kMu; }, kG, 1.0);
  FunctionCoefficient rho_f([r_cmb, r_icb](const Vector& x) {
    const double r = x.Norml2();
    return 1.2 - 0.1 * (r - r_icb) / (r_cmb - r_icb);
  });
  ConstantCoefficient kappa_f(kKappa);
  ConstantCoefficient sigma(0.02);
  auto make_core = [&](Mesh& solid) {
    FluidRegion core;
    core.attributes = Array<int>({1});
    core.density = &rho_f;
    core.interface_marker.SetSize(solid.bdr_attributes.Max());
    core.interface_marker = 0;
    core.interface_marker[0] = 1;  // the CMB
    core.bulk_modulus = &kappa_f;
    return core;
  };
  auto surface_marker = [](Mesh& solid) {
    Array<int> m(solid.bdr_attributes.Max());
    m = 0;
    m[solid.bdr_attributes.Max() - 1] = 1;
    return m;
  };

  // Serial reference on every rank.
  double u_ref = 0.0, z_ref = 0.0;
  {
    SubMesh body(SubMesh::CreateFromDomain(smesh, solid_attr));
    SubMesh fluid(SubMesh::CreateFromDomain(smesh, fluid_attr));
    SubMesh buffer(SubMesh::CreateFromDomain(smesh, buffer_attr));
    H1_FECollection fec(order, dim);
    FiniteElementSpace fes_u(&body, &fec, dim), fes_zeta(&smesh, &fec);
    FiniteElementSpace fes_fluid(&fluid, &fec, dim);
    FiniteElementSpace fes_buffer(&buffer, &fec, dim);
    std::vector<FluidRegion> fluids{make_core(body)};
    LinearQuasiStaticReferentialSelfGravitatingProblem problem(
        &fes_u, &fes_zeta, bg.Rheology(), bg.Density(), kG, kDtNDegree,
        nullptr, fluids);
    auto Ev = NewRadialVacuumExtension(fes_u, fes_buffer, 1.0, r_out);
    problem.SetPrescribedVacuumExtension(fes_buffer, *Ev);
    auto Ef = NewRadialFluidExtension(fes_u, fes_fluid, r_cmb);
    problem.SetFluidPotentialGlue(fes_fluid, *Ef, bg.Pressure());
    problem.SetLevelBorder(12);
    auto surface = surface_marker(body);
    problem.SetSurfaceLoad(sigma, surface);
    problem.SetRelTol(1e-11);
    problem.AssembleForce(0.0);
    Check(problem.Solve() ? 0.0 : 1.0, 0.0, label + " serial solve");
    u_ref = L2Norm(problem.Displacement());
    z_ref = L2Norm(problem.Potential());
  }

  // Parallel problem.
  ParMesh pmesh(MPI_COMM_WORLD, smesh);
  ParSubMesh body(ParSubMesh::CreateFromDomain(pmesh, solid_attr));
  ParSubMesh fluid(ParSubMesh::CreateFromDomain(pmesh, fluid_attr));
  ParSubMesh buffer(ParSubMesh::CreateFromDomain(pmesh, buffer_attr));
  H1_FECollection fec(order, dim);
  ParFiniteElementSpace fes_u(&body, &fec, dim), fes_zeta(&pmesh, &fec);
  ParFiniteElementSpace fes_fluid(&fluid, &fec, dim);
  ParFiniteElementSpace fes_buffer(&buffer, &fec, dim);
  std::vector<FluidRegion> fluids{make_core(body)};
  LinearQuasiStaticReferentialSelfGravitatingProblem problem(
      &fes_u, &fes_zeta, bg.Rheology(), bg.Density(), kG, kDtNDegree, nullptr,
      fluids);
  auto Ev = NewRadialVacuumExtension(fes_u, fes_buffer, 1.0, r_out);
  problem.SetPrescribedVacuumExtension(fes_buffer, *Ev);
  auto Ef = NewRadialFluidExtension(fes_u, fes_fluid, r_cmb);
  problem.SetFluidPotentialGlue(fes_fluid, *Ef, bg.Pressure());
  problem.SetLevelBorder(12);
  auto surface = surface_marker(body);
  ConstantCoefficient sigma2(0.02);
  problem.SetSurfaceLoad(sigma2, surface);
  problem.SetRelTol(1e-11);
  problem.AssembleForce(0.0);
  Check(problem.Solve() ? 0.0 : 1.0, 0.0, label + " parallel solve");
  CheckPreconditioners(problem, label);
  Check(RelErr(L2Norm(problem.Displacement()), u_ref), 1e-5,
        label + " displacement norm");
  Check(RelErr(L2Norm(problem.Potential()), z_ref), 1e-5,
        label + " potential norm");
}

// Serial-vs-parallel agreement of the three-block slip solver on the
// two-layer disc (fluid core, solid mantle): the parallel pairing,
// fluid extension, B_Sigma blocks and mismatch folds build the same
// discrete system as the serial path, so the global L2 norms of the
// solid displacement, the fluid displacement and the potential are
// compared directly (the fluid displacement carries the fluid gauge, but
// the eps penalty fixes it in the discrete system).
void RunSlipCase(int order, const std::string& label) {
  const char* mesh_file = "../data/earth_fluidcore_2d.msh";
  Mesh smesh(mesh_file, 1, 1);
  const int dim = smesh.Dimension();
  const double r_cmb = 3483.0 / 6371.0;
  Array<int> fluid_attr({1}), solid_attr({2}), buffer_attr({3});

  Vector bb_min, bb_max;
  smesh.GetBoundingBox(bb_min, bb_max);
  const double r_out = bb_max.Normlinf();

  RadialHydrostaticBackground bg(
      dim, [](double) { return kRho; }, [](double) { return kKappa; },
      [r_cmb](double r) { return r < r_cmb ? 0.0 : kMu; }, kG, 1.0);
  FunctionCoefficient sigma(SurfaceLoad);
  ConstantCoefficient mu_gauge(kKappa);

  auto interface_marker = [r_cmb](Mesh& solid) {
    Array<int> marker(solid.bdr_attributes.Max());
    marker = 0;
    for (int i = 0; i < solid.GetNBE(); i++) {
      auto* tr = solid.GetBdrElementTransformation(i);
      Vector c(solid.Dimension());
      tr->Transform(Geometries.GetCenter(solid.GetBdrElementGeometry(i)), c);
      const double r = c.Norml2();
      if (r > 0.9 * r_cmb && r < 1.1 * r_cmb) {
        marker[solid.GetBdrAttribute(i) - 1] = 1;
      }
    }
    return marker;
  };
  auto surface_marker = [](Mesh& solid) {
    Array<int> marker(solid.bdr_attributes.Max());
    marker = 0;
    for (int i = 0; i < solid.GetNBE(); i++) {
      auto* tr = solid.GetBdrElementTransformation(i);
      Vector c(solid.Dimension());
      tr->Transform(Geometries.GetCenter(solid.GetBdrElementGeometry(i)), c);
      if (c.Norml2() > 0.9) {
        marker[solid.GetBdrAttribute(i) - 1] = 1;
      }
    }
    return marker;
  };

  // Serial reference on every rank.
  double us_ref = 0.0, uf_ref = 0.0, z_ref = 0.0;
  {
    SubMesh solid(SubMesh::CreateFromDomain(smesh, solid_attr));
    SubMesh fluid(SubMesh::CreateFromDomain(smesh, fluid_attr));
    SubMesh buffer(SubMesh::CreateFromDomain(smesh, buffer_attr));
    H1_FECollection fec(order, dim);
    FiniteElementSpace fes_s(&solid, &fec, dim), fes_f(&fluid, &fec, dim);
    FiniteElementSpace fes_buffer(&buffer, &fec, dim), fes_zeta(&smesh, &fec);
    auto marker = interface_marker(solid);
    LinearQuasiStaticReferentialSelfGravitatingSlipProblem problem(
        &fes_s, &fes_f, &fes_zeta, bg.Rheology(), bg.Density(), bg.Pressure(),
        marker, kG, kDtNDegree);
    auto Evac = NewRadialVacuumExtension(fes_s, fes_buffer, 1.0, r_out);
    problem.SetPrescribedVacuumExtension(fes_buffer, *Evac);
    auto Ef = NewRadialFluidExtension(fes_s, fes_f, r_cmb);
    problem.SetFluidExtension(*Ef);
    problem.SetFluidGauge(mu_gauge, 1e-2);
    problem.SetConstraint(1e2, 6);
    auto surface = surface_marker(solid);
    problem.SetSurfaceLoad(sigma, surface);
    problem.SetRelTol(1e-11);
    problem.AssembleForce(0.0);
    Check(problem.Solve() ? 0.0 : 1.0, 0.0, label + " serial slip solve");
    us_ref = L2Norm(problem.Displacement());
    uf_ref = L2Norm(problem.FluidDisplacement());
    z_ref = L2Norm(problem.Potential());
  }

  // Parallel problem.
  ParMesh pmesh(MPI_COMM_WORLD, smesh);
  ParSubMesh solid(ParSubMesh::CreateFromDomain(pmesh, solid_attr));
  ParSubMesh fluid(ParSubMesh::CreateFromDomain(pmesh, fluid_attr));
  ParSubMesh buffer(ParSubMesh::CreateFromDomain(pmesh, buffer_attr));
  H1_FECollection fec(order, dim);
  ParFiniteElementSpace fes_s(&solid, &fec, dim), fes_f(&fluid, &fec, dim);
  ParFiniteElementSpace fes_buffer(&buffer, &fec, dim), fes_zeta(&pmesh, &fec);
  auto marker = interface_marker(solid);
  LinearQuasiStaticReferentialSelfGravitatingSlipProblem problem(
      &fes_s, &fes_f, &fes_zeta, bg.Rheology(), bg.Density(), bg.Pressure(),
      marker, kG, kDtNDegree);
  auto Evac = NewRadialVacuumExtension(fes_s, fes_buffer, 1.0, r_out);
  problem.SetPrescribedVacuumExtension(fes_buffer, *Evac);
  auto Ef = NewRadialFluidExtension(fes_s, fes_f, r_cmb);
  problem.SetFluidExtension(*Ef);
  problem.SetFluidGauge(mu_gauge, 1e-2);
  problem.SetConstraint(1e2, 6);
  auto surface = surface_marker(solid);
  FunctionCoefficient sigma2(SurfaceLoad);
  problem.SetSurfaceLoad(sigma2, surface);
  problem.SetRelTol(1e-11);
  problem.AssembleForce(0.0);
  Check(problem.Solve() ? 0.0 : 1.0, 0.0, label + " parallel slip solve");
  Check(RelErr(L2Norm(problem.Displacement()), us_ref), 1e-5,
        label + " slip solid displacement norm");
  Check(RelErr(L2Norm(problem.FluidDisplacement()), uf_ref), 1e-4,
        label + " slip fluid displacement norm");
  Check(RelErr(L2Norm(problem.Potential()), z_ref), 1e-5,
        label + " slip potential norm");
}

// Serial-vs-parallel agreement of the broken-zeta slip solver: the
// four-block system with per-region potentials, the G_Sigma blocks and
// both interface constraints (no fluid extension anywhere) must build
// the same discrete system on 1 and N ranks.
void RunBrokenSlipCase(int order, const std::string& label) {
  const char* mesh_file = "../data/earth_fluidcore_2d.msh";
  Mesh smesh(mesh_file, 1, 1);
  const int dim = smesh.Dimension();
  const double r_cmb = 3483.0 / 6371.0;
  Array<int> fluid_attr({1}), solid_attr({2}), buffer_attr({3}),
      outer_attr({2, 3});

  Vector bb_min, bb_max;
  smesh.GetBoundingBox(bb_min, bb_max);
  const double r_out = bb_max.Normlinf();

  RadialHydrostaticBackground bg(
      dim, [](double) { return kRho; }, [](double) { return kKappa; },
      [r_cmb](double r) { return r < r_cmb ? 0.0 : kMu; }, kG, 1.0);
  FunctionCoefficient sigma(SurfaceLoad);
  ConstantCoefficient mu_gauge(kKappa);

  auto interface_marker = [r_cmb](Mesh& solid) {
    Array<int> marker(solid.bdr_attributes.Max());
    marker = 0;
    for (int i = 0; i < solid.GetNBE(); i++) {
      auto* tr = solid.GetBdrElementTransformation(i);
      Vector c(solid.Dimension());
      tr->Transform(Geometries.GetCenter(solid.GetBdrElementGeometry(i)), c);
      const double r = c.Norml2();
      if (r > 0.9 * r_cmb && r < 1.1 * r_cmb) {
        marker[solid.GetBdrAttribute(i) - 1] = 1;
      }
    }
    return marker;
  };
  auto surface_marker = [](Mesh& solid) {
    Array<int> marker(solid.bdr_attributes.Max());
    marker = 0;
    for (int i = 0; i < solid.GetNBE(); i++) {
      auto* tr = solid.GetBdrElementTransformation(i);
      Vector c(solid.Dimension());
      tr->Transform(Geometries.GetCenter(solid.GetBdrElementGeometry(i)), c);
      if (c.Norml2() > 0.9) {
        marker[solid.GetBdrAttribute(i) - 1] = 1;
      }
    }
    return marker;
  };

  // Serial reference on every rank.
  double us_ref = 0.0, uf_ref = 0.0, z_ref = 0.0;
  {
    SubMesh solid(SubMesh::CreateFromDomain(smesh, solid_attr));
    SubMesh fluid(SubMesh::CreateFromDomain(smesh, fluid_attr));
    SubMesh buffer(SubMesh::CreateFromDomain(smesh, buffer_attr));
    SubMesh outer(SubMesh::CreateFromDomain(smesh, outer_attr));
    H1_FECollection fec(order, dim);
    FiniteElementSpace fes_s(&solid, &fec, dim), fes_f(&fluid, &fec, dim);
    FiniteElementSpace fes_buffer(&buffer, &fec, dim), fes_zeta(&smesh, &fec);
    auto marker = interface_marker(solid);
    LinearQuasiStaticReferentialSelfGravitatingSlipProblem problem(
        &fes_s, &fes_f, &fes_zeta, bg.Rheology(), bg.Density(), bg.Pressure(),
        marker, kG, kDtNDegree);
    auto Evac = NewRadialVacuumExtension(fes_s, fes_buffer, 1.0, r_out);
    problem.SetPrescribedVacuumExtension(fes_buffer, *Evac);
    problem.SetFluidGauge(mu_gauge, 1e-2);
    problem.SetConstraint(1e2, 6);
    auto fes_zo = SubMeshDofInjection::MakeShadowSpace(fes_zeta, outer);
    problem.EnableBrokenZeta(fes_zo.get(), 1e2);
    auto surface = surface_marker(solid);
    problem.SetSurfaceLoad(sigma, surface);
    problem.SetRelTol(1e-11);
    problem.AssembleForce(0.0);
    Check(problem.Solve() ? 0.0 : 1.0, 0.0,
          label + " serial broken-zeta solve");
    us_ref = L2Norm(problem.Displacement());
    uf_ref = L2Norm(problem.FluidDisplacement());
    z_ref = L2Norm(problem.Potential());
  }

  // Parallel problem.
  ParMesh pmesh(MPI_COMM_WORLD, smesh);
  ParSubMesh solid(ParSubMesh::CreateFromDomain(pmesh, solid_attr));
  ParSubMesh fluid(ParSubMesh::CreateFromDomain(pmesh, fluid_attr));
  ParSubMesh buffer(ParSubMesh::CreateFromDomain(pmesh, buffer_attr));
  ParSubMesh outer(ParSubMesh::CreateFromDomain(pmesh, outer_attr));
  H1_FECollection fec(order, dim);
  ParFiniteElementSpace fes_s(&solid, &fec, dim), fes_f(&fluid, &fec, dim);
  ParFiniteElementSpace fes_buffer(&buffer, &fec, dim), fes_zeta(&pmesh, &fec);
  auto marker = interface_marker(solid);
  LinearQuasiStaticReferentialSelfGravitatingSlipProblem problem(
      &fes_s, &fes_f, &fes_zeta, bg.Rheology(), bg.Density(), bg.Pressure(),
      marker, kG, kDtNDegree);
  auto Evac = NewRadialVacuumExtension(fes_s, fes_buffer, 1.0, r_out);
  problem.SetPrescribedVacuumExtension(fes_buffer, *Evac);
  problem.SetFluidGauge(mu_gauge, 1e-2);
  problem.SetConstraint(1e2, 6);
  auto fes_zo = SubMeshDofInjection::MakeShadowSpace(fes_zeta, outer);
  problem.EnableBrokenZeta(fes_zo.get(), 1e2);
  auto surface = surface_marker(solid);
  FunctionCoefficient sigma2(SurfaceLoad);
  problem.SetSurfaceLoad(sigma2, surface);
  problem.SetRelTol(1e-11);
  problem.AssembleForce(0.0);
  Check(problem.Solve() ? 0.0 : 1.0, 0.0,
        label + " parallel broken-zeta solve");
  Check(RelErr(L2Norm(problem.Displacement()), us_ref), 1e-5,
        label + " broken-zeta solid displacement norm");
  Check(RelErr(L2Norm(problem.FluidDisplacement()), uf_ref), 1e-4,
        label + " broken-zeta fluid displacement norm");
  Check(RelErr(L2Norm(problem.Potential()), z_ref), 1e-5,
        label + " broken-zeta potential norm");
}

// Serial-vs-parallel agreement of the harmonic buffer extension of a
// mapping that is non-trivial on the physical surface.
void RunHarmonicExtensionCase() {
  const char* mesh_file = "../data/disc_buffer_2d.msh";
  Mesh smesh(mesh_file, 1, 1);
  const int dim = smesh.Dimension();

  const double c = 0.05;
  auto q = [](double r) { return 1.0 - r * r / 1.44; };
  auto f = [c, q](double r) { return 1.0 + c * q(r) * q(r); };
  auto df = [c, q](double r) {
    return c * 2.0 * q(r) * (-2.0 * r / 1.44);
  };
  Array<int> body_attr({1}), buffer_attr({2});

  double ref = 0.0;
  {
    RadialDiffeomorphism xi(dim, f, df);
    auto phi =
        NewHarmonicExtensionMapping(smesh, 2, xi, body_attr, buffer_attr);
    ref = L2Norm(phi.Displacement());
  }

  ParMesh pmesh(MPI_COMM_WORLD, smesh);
  RadialDiffeomorphism xi(dim, f, df);
  auto phi = NewHarmonicExtensionMapping(pmesh, 2, xi, body_attr, buffer_attr);
  Check(RelErr(L2Norm(phi.Displacement()), ref), 1e-8,
        "harmonic extension displacement norm");
}

// Serial-vs-parallel agreement of the equilibrium-stress generators of
// Al-Attar & Woodhouse (2010) (the auxiliary fields are rigid-projected, so they compare
// directly).
void RunEquilibriumStressCase() {
  Mesh smesh("../data/disc_buffer_2d.msh", 1, 1);
  const int dim = smesh.Dimension();
  Array<int> body_attr({1});
  VectorFunctionCoefficient f(dim, [](const Vector& x, Vector& v) {
    v = x;
    v *= 2.0 * kPi * kG * kRho * kRho;
  });

  double u_ref = 0.0, p_ref = 0.0;
  {
    SubMesh body(SubMesh::CreateFromDomain(smesh, body_attr));
    H1_FECollection fec2(2, dim), fec1(1, dim);
    FiniteElementSpace fes_u(&body, &fec2, dim), fes_p(&body, &fec1);
    MinimumNormEquilibriumStress T1(fes_u, f);
    MinimumDeviatoricEquilibriumStress T2(fes_u, fes_p, f);
    u_ref = L2Norm(T1.Auxiliary());
    p_ref = L2Norm(T2.Pressure());
  }

  ParMesh pmesh(MPI_COMM_WORLD, smesh);
  ParSubMesh body(ParSubMesh::CreateFromDomain(pmesh, body_attr));
  H1_FECollection fec2(2, dim), fec1(1, dim);
  ParFiniteElementSpace fes_u(&body, &fec2, dim), fes_p(&body, &fec1);
  MinimumNormEquilibriumStress T1(fes_u, f);
  MinimumDeviatoricEquilibriumStress T2(fes_u, fes_p, f);
  Check(RelErr(L2Norm(T1.Auxiliary()), u_ref), 1e-6,
        "minimum-norm auxiliary field norm");
  Check(RelErr(L2Norm(T2.Pressure()), p_ref), 1e-6,
        "minimum-deviatoric pressure norm");
}

}  // namespace

int main(int argc, char* argv[]) {
  Mpi::Init(argc, argv);
  Hypre::Init();

  RunCase(1, "o1");
  RunCase(2, "o2");
  RunCase(3, "o3");
  RunFluidCoreBackgroundCase(2, "fluid bg 2d");
  RunFluidCoreBackgroundCase(3, "fluid bg 3d");
  RunFluidCoreGlueCase(1, "glue o1");
  RunFluidCoreGlueCase(2, "glue o2");
  RunLevelBorderCase("level border 3d");
  RunSlipCase(1, "slip o1");
  RunSlipCase(2, "slip o2");
  RunBrokenSlipCase(1, "broken o1");
  RunBrokenSlipCase(2, "broken o2");
  RunHarmonicExtensionCase();
  RunEquilibriumStressCase();

  if (Mpi::Root()) {
    if (num_fails == 0) {
      std::cout << "All " << num_checks << " checks passed on "
                << Mpi::WorldSize() << " ranks.\n";
    } else {
      std::cout << num_fails << " of " << num_checks << " checks failed on "
                << Mpi::WorldSize() << " ranks.\n";
    }
  }
  return num_fails == 0 ? 0 : 1;  // an exit status is taken modulo 256
}
