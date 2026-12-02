/*
  Parallel tests of the coupled water load (SetWaterLoad). Run with 1, 2
  and 4 ranks; a standalone MPI program that exits with status 1 if any
  check fails.

  Mirrors the serial gates on the 3-D two-layer mesh, all-ocean:
  the spectral identity s = -T/(1 + rho_w T) against the plain-solve
  response, the mass-conservation certificate, the inert uniform term
  for a zero-mean load, and SchurCG == BlockMINRES through the
  Sherman-Morrison border.
*/

#include <mpi.h>

#include <cmath>
#include <iostream>
#include <memory>
#include <numbers>
#include <string>

#include "MixedProblemTestCommon.hpp"
#include "mfem.hpp"
#include "Calidore.hpp"

using namespace mfem;
using namespace Calidore;
using namespace self_grav_test;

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

constexpr double kRhoW = 0.02;

double Degree2(const Vector& x) {
  const double r = x.Norml2();
  return (x[0] * x[0] - x[1] * x[1]) / (r * r);
}

double GlobalSum(double v) {
  double g = 0.0;
  MPI_Allreduce(&v, &g, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  return g;
}

void RunCase(int order, const std::string& label) {
  Mesh smesh(MeshFile(3).c_str(), 1, 1);
  int nxyz[3] = {Mpi::WorldSize(), 1, 1};
  int* partitioning = smesh.CartesianPartitioning(nxyz);
  ParMesh pmesh(MPI_COMM_WORLD, smesh, partitioning);
  delete[] partitioning;
  ParSubMesh body(ParSubMesh::CreateFromDomain(pmesh, BodyMarker(pmesh)));
  H1_FECollection fec(order, 3);
  ParFiniteElementSpace fes_u(&body, &fec, 3), fes_phi(&pmesh, &fec);
  ConstantCoefficient kappa(kKappa), mu(kMu), rho(kRho);
  IsotropicElasticRheology rheology(3, kappa, mu);
  const Array<int> surface = SurfaceMarker(body);
  const double g0 = 4.0 * std::numbers::pi * kG * kRho / 3.0;
  VectorFunctionCoefficient grad_phi0(3, [g0](const Vector& x, Vector& v) {
    v = x;
    v *= g0;
  });
  FunctionCoefficient sigma_data(Degree2);
  ConstantCoefficient w(kRhoW / g0);

  auto surface_integral = [&](Coefficient& f) {
    H1_FECollection sfec(order, 3);
    ParFiniteElementSpace sfes(&body, &sfec);
    ParLinearForm lf(&sfes);
    lf.AddBoundaryIntegrator(new BoundaryLFIntegrator(f),
                             const_cast<Array<int>&>(surface));
    lf.Assemble();
    return GlobalSum(lf.Sum());
  };

  auto make_problem = [&] {
    auto p = std::make_unique<LinearQuasiStaticMixedSelfGravitatingProblem>(
        &fes_u, &fes_phi, rheology, rho, kG, kDtNDegree);
    p->SetRelTol(1e-12);
    return p;
  };

  auto amplitude = [&](SeaLevelOperator& sea) {
    FunctionCoefficient pat(Degree2);
    ParGridFunction pg(
        static_cast<ParFiniteElementSpace*>(&sea.SurfaceSpace()));
    pg.ProjectCoefficient(pat);
    GridFunctionCoefficient fc(&sea.SeaLevelChangeField()), pc(&pg);
    ProductCoefficient fp(fc, pc), pp(pc, pc);
    return sea.SurfaceIntegral(fp) / sea.SurfaceIntegral(pp);
  };

  // Plain response T.
  auto pt = make_problem();
  pt->SetSurfaceLoad(sigma_data, surface);
  pt->AssembleForce(0.0);
  Check(pt->Solve() ? 0.0 : 1.0, 0.0, label + ": plain solve");
  SeaLevelOperator sea_t(fes_u, surface);
  sea_t.SeaLevelChangeFrom(pt->Displacement(), grad_phi0, pt->Potential(),
                           0.0);
  const double T = -amplitude(sea_t);

  // Monolithic.
  auto p = make_problem();
  p->SetWaterLoad(w, sigma_data, surface);
  p->AssembleForce(0.0);
  Check(p->Solve() ? 0.0 : 1.0, 0.0, label + ": coupled solve");
  SeaLevelOperator sea(fes_u, surface);
  sea.SeaLevelChangeFrom(p->Displacement(), grad_phi0, p->Potential(),
                         p->UniformPotentialTerm());
  const double s = amplitude(sea);
  // 3-D order-1 route grade (the faceted-sphere hierarchy of the
  // serial suite).
  Check(std::abs(s + T / (1.0 + kRhoW * T)), 2e-3 * std::abs(T),
        label + ": spectral identity");
  Check(std::abs(p->UniformPotentialTerm()), 2e-3,
        label + ": inert uniform term");

  // Mass certificate (route grade).
  {
    VectorGridFunctionCoefficient uc(&p->Displacement());
    InnerProductCoefficient ug(uc, grad_phi0);
    GridFunctionCoefficient pc(
        const_cast<GridFunction*>(&p->PotentialOnBody()));
    SumCoefficient tau(ug, pc);
    ProductCoefficient wtau(w, tau);
    ConstantCoefficient one(1.0);
    ProductCoefficient wone(w, one);
    const double total = surface_integral(sigma_data) -
                         surface_integral(wtau) +
                         p->UniformPotentialTerm() * surface_integral(wone);
    Check(std::abs(total), 5e-5, label + ": mass certificate");
  }

  // Solver-type agreement.
  auto b = make_problem();
  b->SetWaterLoad(w, sigma_data, surface);
  b->SetSolverType(
      LinearQuasiStaticMixedSelfGravitatingProblem::SolverType::BlockMINRES);
  b->AssembleForce(0.0);
  Check(b->Solve() ? 0.0 : 1.0, 0.0, label + ": block solve");
  Check(std::abs(b->UniformPotentialTerm() - p->UniformPotentialTerm()),
        1e-8, label + ": solver-type uniform term");
}

}  // namespace

// The three-border composition (water + rotation + level border) on the
// three-layer fluid-shell model: serial and parallel build the same
// bordered system, so Phi_g and omega_3 match the serial values.
void LevelBorderComposedCase(const std::string& label) {
  Mesh smesh(ThreeLayerMeshFile(3).c_str(), 1, 1);
  const int order = 1;
  Array<int> solid_attr({1, 3});
  ConstantCoefficient kappa(kKappa), mu(kMu), kappa_f(kKappa);
  FunctionCoefficient rho_s(SolidDensity), rho_f(FluidDensity);
  IsotropicElasticRheology rheology(3, kappa, mu);
  FunctionCoefficient sigma_data(Degree2);
  ConstantCoefficient w(0.05);
  Array<int> inner_core({1});
  Vector moments(3);
  moments[0] = 1.5262;
  moments[1] = 1.5262;
  moments[2] = 1.5312;
  double phi_g = 0.0, w3 = 0.0;
  auto run = [&](FiniteElementSpace& fes_u, FiniteElementSpace& fes_phi,
                 Mesh& solid) {
    std::vector<FluidRegion> fluids;
    fluids.push_back(OuterCore(solid, rho_f));
    fluids.back().bulk_modulus = &kappa_f;
    Array<int> surface(solid.bdr_attributes.Max());
    surface = 0;
    surface[solid.bdr_attributes.Max() - 1] = 1;
    auto p = std::make_unique<LinearQuasiStaticMixedSelfGravitatingProblem>(
        &fes_u, &fes_phi, rheology, rho_s, kG, kDtNDegree, nullptr, fluids);
    p->AddRegionRotations(inner_core);
    p->SetRelTol(1e-12);
    p->SetLevelBorder(12);
    p->SetRotation(0.1, moments);
    p->SetWaterLoad(w, sigma_data, surface);
    p->AssembleForce(0.0);
    Check(p->Solve() ? 0.0 : 1.0, 0.0, label + ": solve");
    phi_g = p->UniformPotentialTerm();
    w3 = p->AngularVelocity()[2];
  };
  double phi_g_ref = 0.0, w3_ref = 0.0;
  {
    SubMesh solid(SubMesh::CreateFromDomain(smesh, solid_attr));
    H1_FECollection fec(order, 3);
    FiniteElementSpace fes_u(&solid, &fec, 3), fes_phi(&smesh, &fec);
    run(fes_u, fes_phi, solid);
    phi_g_ref = phi_g;
    w3_ref = w3;
  }
  ParMesh pmesh(MPI_COMM_WORLD, smesh);
  ParSubMesh solid(ParSubMesh::CreateFromDomain(pmesh, solid_attr));
  H1_FECollection fec(order, 3);
  ParFiniteElementSpace fes_u(&solid, &fec, 3), fes_phi(&pmesh, &fec);
  run(fes_u, fes_phi, solid);
  Check(std::abs(phi_g - phi_g_ref) / std::abs(phi_g_ref), 1e-6,
        label + ": Phi_g serial == parallel");
  Check(std::abs(w3 - w3_ref) / std::abs(w3_ref), 1e-6,
        label + ": omega_3 serial == parallel");
}

int main(int argc, char* argv[]) {
  Mpi::Init(argc, argv);
  Hypre::Init();

  // Order 1 alone: the parallel twin exercises the plumbing; the order
  // axis lives in the serial suite.
  RunCase(1, "p=1");

    LevelBorderComposedCase("composed");

  if (Mpi::Root()) {
    if (num_fails == 0) {
      std::cout << "All " << num_checks << " checks passed on "
                << Mpi::WorldSize() << " ranks.\n";
    } else {
      std::cout << num_fails << " of " << num_checks << " checks FAILED on "
                << Mpi::WorldSize() << " ranks.\n";
    }
  }
  return num_fails == 0 ? 0 : 1;
}
