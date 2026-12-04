/*
  Parallel tests of the equilibrium state of a rotating body (an applied
  potential in the fluid's level and in the loads of the reference
  state). Run with 1, 2 and 4 ranks; a standalone MPI program that exits
  with status 1 if any check fails.

  Mirrors the serial gates of TestRotatingReferenceState: the rotating
  disc against the radial equation (the potential, the core's mass, the
  mantle's pressure, the pressure datum), and the rotating ball's stress
  norm at three rates; each against the serial problem's.
*/

#include <mpi.h>

#include <array>
#include <cmath>
#include <iostream>
#include <memory>
#include <string>

#include "EquilibriumPotentialTestCommon.hpp"
#include "mfem.hpp"
#include "Calidore.hpp"

using namespace mfem;
using namespace Calidore;
using namespace equilibrium_potential_test;

namespace {

int num_checks = 0;
int num_failures = 0;

void Check(double value, double bound, const std::string& label) {
  num_checks++;
  const bool ok = std::abs(value) <= bound;
  if (!ok) {
    num_failures++;
  }
  if (Mpi::Root()) {
    std::cout << (ok ? "  ok  " : "  FAIL") << "  " << label << ": |"
              << value << "| <= " << bound << "\n";
  }
}

struct Numbers {
  double potential = 0.0, mass = 0.0, pressure = 0.0, datum = 0.0;
  double norm = 0.0, flux_scale = 0.0, flux = 0.0;
};

// m = Omega^2 R / g(R) of the model at rest. In two dimensions the
// errors against the radial equation are filled.
template <typename MeshT, typename SubMeshT, typename SpaceT>
Numbers Run(MeshT& parent, int dim, real_t m) {
  Array<int> body_attr({2}), complement_attr({1, 3}), core({1});
  SubMeshT body = SubMeshT::CreateFromDomain(parent, body_attr);
  SubMeshT complement = SubMeshT::CreateFromDomain(parent, complement_attr);
  H1_FECollection fec(2, dim), fec_p(1, dim);
  SpaceT fes_zeta(&parent, &fec), fes_u(&body, &fec, dim),
      fes_c(&complement, &fec, dim), fes_p(&body, &fec_p);
  const Radial still = Model(dim);
  const TabulatedProfile profile = ModelProfile(still);
  const real_t Omega2 = m * still.Gravity(2 * still.n) / kR;
  const real_t Omega = std::sqrt(Omega2);
  CentrifugalPotential psi(dim, Omega);
  CentrifugalPotentialGradient grad_psi(dim, Omega);
  Vector w(dim == 2 ? 1 : 3);
  w = 0.0;
  w(w.Size() - 1) = 0.5 * Omega;
  psi.SetAmplitudes(w);
  grad_psi.SetAmplitudes(w);
  auto rho = MantleDensity();
  ConstantCoefficient rho_body(kRhoM);

  EquilibriumPotential potential(fes_zeta, rho, {{core, &profile}}, kG,
                               DtNDegree(dim));
  if (m != 0.0) {
    potential.SetAppliedPotential(psi);
  }
  Vector start(1);
  start = 2.0;
  potential.SetStartFromDensities(start);
  const bool ok = potential.Solve();
  MFEM_VERIFY(ok, "the reference potential");
  auto E = NewRadialContinuation(fes_u, fes_c, core, kRc, kR,
                              OuterRadius(dim));
  AppliedPotential applied{&psi, &grad_psi, &rho_body};
  auto load = AssembleReferenceLoad(fes_u, fes_c, *E, potential.Potential(),
                                    kG, {{core, &profile}}, nullptr,
                                    m != 0.0 ? &applied : nullptr);
  ReferenceEquilibriumStress stress(fes_u, fes_p, load);
  Numbers n;
  n.norm = stress.StressNorm();
  n.datum = stress.OptimalData()(0);
  n.flux = stress.Fluxes()(0);
  n.flux_scale = stress.DatumHessian()(0, 0) * std::abs(n.datum);
  n.mass = potential.Report().regions[0].mass;
  if (dim == 2) {
    Radial model{2,
                 [&](real_t r, real_t phi) {
                   return profile.Density(phi - 0.5 * Omega2 * r * r);
                 },
                 kRhoM};
    model.Solve(still.phi[0]);
    n.potential = PotentialError(potential.Potential(), model);
    n.mass = n.mass / model.CoreMass() - 1.0;
    auto pressure = [&](real_t r) {
      const int top = 2 * model.n;
      real_t p = 0.0;
      for (int i = top; i > model.n; i--) {
        const real_t a = model.Node(i - 1), b = model.Node(i);
        if (b <= r) {
          break;
        }
        const real_t lo = std::max(a, r);
        const real_t ga = model.Gravity(i - 1), gb = model.Gravity(i);
        const real_t glo = ga + (gb - ga) * (lo - a) / (b - a);
        p += kRhoM * 0.5 * (glo + gb) * (b - lo);
      }
      return p - 0.5 * kRhoM * Omega2 * (kR * kR - r * r);
    };
    FunctionCoefficient hydrostatic(
        [&](const Vector& x) { return pressure(x.Norml2()); });
    ConstantCoefficient zero(0.0);
    auto p_exact = Calidore::detail::MakeGridFunction(&fes_p);
    p_exact->ProjectCoefficient(hydrostatic);
    n.pressure = stress.Pressure().ComputeL2Error(hydrostatic) /
                 p_exact->ComputeL2Error(zero);
    const real_t wall_level =
        model.Potential(kRc) - 0.5 * Omega2 * kRc * kRc;
    n.datum = (profile.Pressure0(wall_level) + n.datum) / pressure(kRc) - 1.0;
  }
  return n;
}

// The rotating disc with its core's mass given (SolveAtFixedMass): the
// shift found and the mass's error; with no mass given, the mass of the
// disc at rest by level.
template <typename MeshT, typename SpaceT>
std::pair<double, double> AtMass(MeshT& parent, real_t omega2, real_t mass) {
  const int dim = 2;
  Array<int> core({1});
  H1_FECollection fec(2, dim);
  SpaceT fes_zeta(&parent, &fec);
  const Radial still = Model(dim);
  const TabulatedProfile base = ModelProfile(still);
  ShiftedProfile profile(base);
  FunctionCoefficient psi([omega2](const Vector& x) {
    return -0.5 * omega2 * (x(0) * x(0) + x(1) * x(1));
  });
  auto rho = MantleDensity();
  EquilibriumPotential potential(fes_zeta, rho, {{core, &profile}}, kG,
                                 DtNDegree(dim));
  if (mass > 0.0) {
    potential.SetAppliedPotential(psi);
  }
  Vector start(1);
  start = 2.0;
  potential.SetStartFromDensities(start);
  if (mass <= 0.0) {
    const bool ok = potential.Solve();
    MFEM_VERIFY(ok, "the potential at rest");
    return {0.0, potential.Report().regions[0].mass};
  }
  Vector masses(1);
  masses = mass;
  const FixedMassReport report =
      SolveAtFixedMass(potential, {&profile}, masses, 1e-10);
  MFEM_VERIFY(report.converged, "the potential at a given mass");
  return {report.shifts(0), report.mass_errors(0)};
}

// The rotating disc with its core given by its inventory
// (SolveAtFixedInventory): iterations, the mass's error, and the size
// of the potential.
template <typename MeshT, typename SpaceT>
std::array<double, 3> ByInventory(MeshT& parent, real_t omega2) {
  const int dim = 2;
  Array<int> core({1});
  H1_FECollection fec(2, dim);
  SpaceT fes_zeta(&parent, &fec);
  InventoryProfile profile =
      InventoryProfile::OfRadialDensity(dim, kRc, CoreDensity);
  FunctionCoefficient psi([omega2](const Vector& x) {
    return -0.5 * omega2 * (x(0) * x(0) + x(1) * x(1));
  });
  auto rho = MantleDensity();
  EquilibriumPotential potential(fes_zeta, rho, {{core, &profile}}, kG,
                                 DtNDegree(dim));
  potential.SetAppliedPotential(psi);
  Vector start(1);
  start = 2.0;
  potential.SetStartFromDensities(start);
  const FixedInventoryReport report =
      SolveAtFixedInventory(potential, {&profile});
  MFEM_VERIFY(report.converged, "the potential at a given inventory");
  Vector t;
  potential.Potential().GetTrueDofs(t);
  return {static_cast<double>(report.iterations), report.mass_errors(0),
          std::sqrt(potential.Dot(t, t))};
}

}  // namespace

int main(int argc, char* argv[]) {
  Mpi::Init(argc, argv);
  Hypre::Init();
  {
    Mesh smesh(CoreMeshFile(2).c_str(), 1, 1);
    ParMesh pmesh(MPI_COMM_WORLD, smesh);
    const auto par = ByInventory<ParMesh, ParFiniteElementSpace>(pmesh, 0.4);
    const auto ser = ByInventory<Mesh, FiniteElementSpace>(smesh, 0.4);
    Check(par[1], 1e-4, "rotating disc by its inventory: the mass's error");
    Check(par[2] / ser[2] - 1.0, 1e-8,
          "rotating disc by its inventory: the potential's size against "
          "the serial problem's");
    Check(par[0] - ser[0], 2.5,
          "rotating disc by its inventory: the iterations against the "
          "serial problem's");
  }
  {
    Mesh smesh(CoreMeshFile(2).c_str(), 1, 1);
    ParMesh pmesh(MPI_COMM_WORLD, smesh);
    const double mass =
        AtMass<ParMesh, ParFiniteElementSpace>(pmesh, 0.4, 0.0).second;
    const auto par = AtMass<ParMesh, ParFiniteElementSpace>(pmesh, 0.4, mass);
    const auto ser = AtMass<Mesh, FiniteElementSpace>(smesh, 0.4, mass);
    Check(par.second, 1e-10,
          "rotating disc at the mass at rest: the mass's error");
    Check(par.first / ser.first - 1.0, 1e-7,
          "rotating disc at the mass at rest: the shift against the serial "
          "problem's");
  }
  {
    Mesh smesh(CoreMeshFile(2).c_str(), 1, 1);
    ParMesh pmesh(MPI_COMM_WORLD, smesh);
    const Numbers par =
        Run<ParMesh, ParSubMesh, ParFiniteElementSpace>(pmesh, 2, 0.1);
    const Numbers ser = Run<Mesh, SubMesh, FiniteElementSpace>(smesh, 2, 0.1);
    Check(par.potential, 1e-4,
          "rotating disc: the potential against the radial equation");
    Check(par.mass, 1e-4, "rotating disc: the core's mass");
    Check(par.pressure, 2e-3,
          "rotating disc: the mantle's pressure, its weight less the "
          "centrifugal force");
    Check(par.datum, 1e-4, "rotating disc: the fluid's pressure at the wall");
    Check(par.flux, 1e-9 * par.flux_scale,
          "rotating disc: no flux at the datum");
    Check(par.potential / ser.potential - 1.0, 1e-6,
          "rotating disc: the potential's error against the serial "
          "problem's");
    Check(par.norm / ser.norm - 1.0, 1e-4,
          "rotating disc: the stress norm against the serial problem's");
  }
  {
    Mesh smesh(CoreMeshFile(3).c_str(), 1, 1);
    ParMesh pmesh(MPI_COMM_WORLD, smesh);
    double norm[3];
    const double rates[3] = {0.0, 0.1, 0.2};
    for (int k = 0; k < 3; k++) {
      norm[k] =
          Run<ParMesh, ParSubMesh, ParFiniteElementSpace>(pmesh, 3, rates[k])
              .norm;
    }
    const Numbers ser = Run<Mesh, SubMesh, FiniteElementSpace>(smesh, 3, 0.1);
    Check(norm[0] / norm[1], 0.1,
          "rotating ball: the stress norm at rest against m = 0.1");
    Check((norm[2] - norm[0]) / (norm[1] - norm[0]) - 4.0, 0.8,
          "rotating ball: the stress norm grows as Omega^4");
    Check(norm[1] / ser.norm - 1.0, 1e-6,
          "rotating ball: the stress norm against the serial problem's");
  }
  if (Mpi::Root()) {
    std::cout << num_checks << " checks, " << num_failures << " failures\n";
  }
  return num_failures == 0 ? 0 : 1;
}
