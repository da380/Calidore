/*
  Parallel tests of the equilibrium potential of a body with a
  hydrostatic fluid region given by profile (EquilibriumPotential). Run
  with 1, 2 and 4 ranks; a standalone MPI program that exits with status
  1 if any check fails.

  Mirrors the serial gates of TestEquilibriumPotential on the canned ball
  with a fluid core, in two and three dimensions: the derivatives by
  differences, the model recovered from its own profile, the same
  profile under another mantle against the radial integration, the
  empty region found from a zero start and refused, and a mapping of the
  ball onto itself. Each parallel solve is set against the serial
  problem's on the same mesh: the residual's load, the tangent, the
  functional of the outer circle and the examination of the regions are
  sums over the ranks, which is what these runs exercise.
*/

#include <mpi.h>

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

void CheckTrue(bool value, const std::string& label) {
  Check(value ? 0.0 : 1.0, 0.5, label);
}

Vector OneDensity(real_t rho) {
  Vector v(1);
  v = rho;
  return v;
}

real_t GlobalDot(const Vector& a, const Vector& b) {
  return InnerProduct(MPI_COMM_WORLD, a, b);
}

// The energy's difference against the residual and the residual's
// against the tangent, at the potential held.
void CheckDerivatives(EquilibriumPotential& problem, ParFiniteElementSpace& fes,
                      const std::string& label) {
  FunctionCoefficient wf(
      [](const Vector& x) { return std::exp(0.7 * x(0) + 0.3 * x(1)); });
  FunctionCoefficient vf([](const Vector& x) {
    return 1.0 + 0.5 * x(0) + std::cos(x(0) - 2.0 * x(1) + 0.3);
  });
  ParGridFunction z0(&fes), w(&fes), v(&fes), z(&fes);
  z0 = problem.Potential();
  w.ProjectCoefficient(wf);
  v.ProjectCoefficient(vf);
  Vector wt, vt, r, rp, rm, jv;
  w.GetTrueDofs(wt);
  v.GetTrueDofs(vt);
  problem.Residual(r, false);
  problem.TangentMult(vt, jv);
  const real_t rw = GlobalDot(r, wt), wjv = GlobalDot(wt, jv);
  const real_t eps = 1e-4;
  add(z0, eps, w, z);
  problem.SetStart(z);
  const real_t ep = problem.Energy();
  add(z0, -eps, w, z);
  problem.SetStart(z);
  const real_t em = problem.Energy();
  add(z0, eps, v, z);
  problem.SetStart(z);
  problem.Residual(rp, false);
  add(z0, -eps, v, z);
  problem.SetStart(z);
  problem.Residual(rm, false);
  rp -= rm;
  Check((ep - em) / (2 * eps) / rw - 1.0, 1e-7,
        label + ": the energy's difference against the residual");
  Check(GlobalDot(rp, wt) / (2 * eps) / wjv - 1.0, 1e-7,
        label + ": the residual's difference against the tangent");
  problem.SetStart(z0);
}

void RunCase(int dim) {
  const std::string label = std::to_string(dim) + "-D";
  Mesh smesh(CoreMeshFile(dim).c_str(), 1, 1);
  ParMesh pmesh(MPI_COMM_WORLD, smesh);
  H1_FECollection fec(2, dim);
  ParFiniteElementSpace fes(&pmesh, &fec);
  FiniteElementSpace sfes(&smesh, &fec);
  const Radial model = Model(dim);
  const TabulatedProfile profile = ModelProfile(model);
  auto rho = MantleDensity();
  Array<int> core({1});
  const real_t error_bound = dim == 2 ? 1e-4 : 1e-3;
  const real_t mass_bound = dim == 2 ? 1e-4 : 2e-3;

  // The model from its own profile, and the serial problem's.
  real_t serial_mass = 0.0, serial_energy = 0.0;
  {
    EquilibriumPotential serial(sfes, rho, {{core, &profile}}, kG,
                              DtNDegree(dim));
    serial.SetStartFromDensities(OneDensity(2.0));
    const bool ok = serial.Solve();
    CheckTrue(ok, label + ": the serial solve");
    serial_mass = serial.Report().regions[0].mass;
    serial_energy = serial.Energy();
  }
  {
    EquilibriumPotential problem(fes, rho, {{core, &profile}}, kG,
                               DtNDegree(dim));
    FunctionCoefficient away([&model](const Vector& x) {
      return model.Potential(x.Norml2()) +
             0.05 * std::cos(3.0 * x(0) + 0.4) * std::exp(-x.Norml2()) +
             0.02 * x(1);
    });
    problem.SetStart(away);
    CheckDerivatives(problem, fes, label);

    problem.SetStartFromDensities(OneDensity(2.0));
    const bool ok = problem.Solve();
    const auto& report = problem.Report();
    const real_t error = PotentialError(problem.Potential(), model);
    const real_t energy = problem.Energy();
    const real_t total = problem.TotalMass();
    CheckTrue(ok && report.converged && report.filled,
              label + ": own profile, converged and filled");
    Check(static_cast<double>(report.corrections.size()), 6.0,
          label + ": own profile, Newton steps");
    Check(error, error_bound, label + ": own profile, the potential");
    Check(report.regions[0].mass / model.CoreMass() - 1.0, mass_bound,
          label + ": own profile, the core's mass");
    Check(report.regions[0].mass / serial_mass - 1.0, 1e-9,
          label + ": the core's mass against the serial problem's");
    Check(energy / serial_energy - 1.0, 1e-9,
          label + ": the energy against the serial problem's");
    Check(report.regions[0].empty_volume, 0.0, label + ": no empty volume");
    Check(total - report.regions[0].mass -
              kRhoM * (dim == 2 ? M_PI * (kR * kR - kRc * kRc)
                                : 4.0 / 3.0 * M_PI * (1.0 - kRc * kRc * kRc)),
          2e-3, label + ": the whole mass");
  }

  // Under a denser mantle, against the radial integration.
  {
    const real_t rho_other = 1.5;
    Radial other{dim, [&](real_t, real_t c) { return profile.Density(c); },
                 rho_other};
    other.Solve(model.phi[0]);
    auto rho_o = MantleDensity(rho_other);
    EquilibriumPotential problem(fes, rho_o, {{core, &profile}}, kG,
                               DtNDegree(dim));
    problem.SetStartFromDensities(OneDensity(2.0));
    const bool ok = problem.Solve();
    const real_t error = PotentialError(problem.Potential(), other);
    CheckTrue(ok, label + ": other mantle, converged and filled");
    Check(error, error_bound, label + ": other mantle, the potential");
    Check(problem.Report().regions[0].mass / other.CoreMass() - 1.0,
          mass_bound, label + ": other mantle, the core's mass");
    CheckTrue(problem.Report().regions[0].lowest_level <
                  profile.LowestLevel(),
              label + ": other mantle, levels below the table");
  }

  // A mapping of the ball onto itself.
  {
    auto relabel = RelabelMap(dim, 0.05);
    JacobianCoefficient J(relabel);
    ProductCoefficient rho_ref(J, rho);
    EquilibriumPotential problem(fes, rho_ref, {{core, &profile}}, kG,
                               DtNDegree(dim), &relabel);
    problem.SetStartFromDensities(OneDensity(2.0));
    const bool ok = problem.Solve();
    const real_t error = PotentialError(problem.Potential(), model, &relabel);
    CheckTrue(ok, label + ": relabelled, converged and filled");
    Check(error, dim == 2 ? 1e-3 : 5e-3, label + ": relabelled, the potential");
    Check(problem.Report().regions[0].mass / model.CoreMass() - 1.0,
          dim == 2 ? 1e-3 : 5e-3, label + ": relabelled, the core's mass");
  }

  // The empty region.
  if (dim == 3) {
    TabulatedProfile stiff = profile;
    stiff.SetContinuation(profile.ContinuationLower(), 6.0);
    const real_t mantle_alone =
        -2.0 * M_PI * kG * kRhoM * (kR * kR - kRc * kRc);
    EquilibriumPotential problem(fes, rho, {{core, &stiff}}, kG, DtNDegree(dim));
    ConstantCoefficient zero(0.0);
    problem.SetStart(zero);
    const bool refused = !problem.Solve();
    const auto empty = problem.Report();
    CheckTrue(refused && empty.converged && !empty.filled,
              label + ": the empty region is found from zero and refused");
    Check(empty.regions[0].mass, 0.0, label + ": the empty region's mass");
    Check(empty.regions[0].empty_volume / empty.regions[0].volume - 1.0,
          1e-14, label + ": the empty region's volume");
    Check(empty.regions[0].highest_level - mantle_alone, 1e-2,
          label + ": the empty region's level");
    problem.SetStartFromDensities(OneDensity(2.0));
    const bool ok = problem.Solve();
    CheckTrue(ok && problem.Report().filled,
              label + ": filled from a start with the fluid in place");
    Check(problem.Report().regions[0].mass / serial_mass - 1.0, 1e-9,
          label + ": and its mass");
  }
}

}  // namespace

int main(int argc, char* argv[]) {
  Mpi::Init(argc, argv);
  Hypre::Init();
  RunCase(2);
  RunCase(3);
  if (Mpi::Root()) {
    std::cout << num_checks << " checks, " << num_failures << " failures\n";
  }
  return num_failures == 0 ? 0 : 1;
}
