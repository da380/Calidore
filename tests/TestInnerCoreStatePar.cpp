/*
  Parallel tests of the equilibrium state of a body with an inner core
  (a fluid shell between two solids; HarmonicContinuation,
  ReferenceEquilibriumStress with the solid's components). Run with 1, 2
  and 4 ranks; a standalone MPI program that exits with status 1 if any
  check fails.

  Mirrors the serial gates of TestInnerCoreState in two and three
  dimensions: the fluid's pressure at the outer wall against the
  mantle's weight, no flux at the datum, the net force on the centred
  inner core, and the datum, its second derivative and the stress norm
  at a given datum against the serial problem's; and in two dimensions
  the force on an inner core moved off the centre against the serial
  problem's. Each component's rigid motions in the Stokes kernel, and
  its net force, are sums over the ranks of fields that live on part of
  the solid, which is what these runs exercise.
*/

#include <mpi.h>

#include <cmath>
#include <iostream>
#include <memory>
#include <string>

#include "InnerCoreTestCommon.hpp"
#include "mfem.hpp"
#include "Calidore.hpp"
#include "Calidore/detail/fem_factory.hpp"

using namespace mfem;
using namespace Calidore;
using namespace inner_core_test;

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
  double datum = 0.0, hessian = 0.0, flux = 0.0, given_norm = 0.0;
  double inner_load = 0.0, load_norm = 0.0, force = 0.0, imbalance = 0.0;
};

// The equilibrium state on serial or parallel classes; `comm` is the
// communicator of the inner products made here.
template <typename MeshT, typename SubMeshT, typename SpaceT>
Numbers Run(MeshT& parent, int dim, bool with_stress, MPI_Comm comm) {
  Array<int> body_attr({1, 3}), complement_attr({2, 4}), shell({2});
  std::vector<Array<int>> components{Array<int>({1}), Array<int>({3})};
  SubMeshT body = SubMeshT::CreateFromDomain(parent, body_attr);
  SubMeshT complement = SubMeshT::CreateFromDomain(parent, complement_attr);
  H1_FECollection fec(2, dim), fec_p(1, dim);
  SpaceT fes_zeta(&parent, &fec), fes_u(&body, &fec, dim),
      fes_c(&complement, &fec, dim), fes_p(&body, &fec_p);
  const Radial model(dim, 3.0);
  const TabulatedProfile profile = ShellProfile(model);
  SolidDensity rho_solid(3.0);
  EquilibriumPotential potential(fes_zeta, rho_solid, {{shell, &profile}}, kG,
                               dim == 2 ? 16 : 8);
  Vector start(1);
  start = 2.2;
  potential.SetStartFromDensities(start);
  const bool ok = potential.Solve();
  MFEM_VERIFY(ok, "the reference potential");
  HarmonicContinuation E(fes_u, fes_c);
  auto load = AssembleReferenceLoad(fes_u, fes_c, E, potential.Potential(), kG,
                                    {{shell, &profile}});
  Numbers n;
  n.load_norm = std::sqrt(InnerProduct(comm, load.load, load.load));

  // The load's pairing with the inner core's translation along x.
  {
    auto field = Calidore::detail::MakeGridFunction(&fes_u);
    VectorFunctionCoefficient mode(dim, RigidMode(dim, 0));
    field->ProjectCoefficient(mode);
    std::vector<char> mine(fes_u.GetVSize(), 0);
    Array<int> vdofs;
    for (int e = 0; e < body.GetNE(); e++) {
      if (body.GetAttribute(e) == 1) {
        fes_u.GetElementVDofs(e, vdofs);
        for (const int v : vdofs) {
          mine[v >= 0 ? v : -1 - v] = 1;
        }
      }
    }
    for (int v = 0; v < field->Size(); v++) {
      if (!mine[v]) {
        (*field)(v) = 0.0;
      }
    }
    Vector t;
    field->GetTrueDofs(t);
    n.force = InnerProduct(comm, load.load, t);
  }
  if (!with_stress) {
    return n;
  }
  ReferenceEquilibriumStress stress(fes_u, fes_p, load, nullptr, nullptr,
                                    false, &components);
  n.datum = stress.OptimalData()(0);
  n.hessian = stress.DatumHessian()(0, 0);
  n.flux = stress.Fluxes()(0);
  for (int m = 0; m < (dim == 2 ? 3 : 6); m++) {
    n.inner_load = std::max(n.inner_load, std::abs(stress.RigidLoad()(m)));
  }
  n.imbalance = stress.RigidImbalance()(0);
  Vector data(1);
  data(0) = n.datum + 0.3;
  ReferenceEquilibriumStress given(fes_u, fes_p, load, &data, nullptr, false,
                                   &components);
  n.given_norm = given.StressNorm();
  return n;
}

void RunCase(int dim) {
  const std::string label = std::to_string(dim) + "-D";
  const Radial model(dim, 3.0);
  const TabulatedProfile profile = ShellProfile(model);
  Mesh smesh = LoadMesh(dim, 0, 0.0);
  ParMesh pmesh(MPI_COMM_WORLD, smesh);
  const Numbers par = Run<ParMesh, ParSubMesh, ParFiniteElementSpace>(
      pmesh, dim, true, MPI_COMM_WORLD);
  const Numbers ser =
      Run<Mesh, SubMesh, FiniteElementSpace>(smesh, dim, true, MPI_COMM_SELF);

  Check((profile.Pressure0(model.Potential(kRc)) + par.datum) /
                model.Pressure(kRc) -
            1.0,
        dim == 2 ? 2e-3 : 2e-2,
        label + ": the fluid's pressure at the outer wall against the "
                "mantle's weight");
  Check(par.flux, 1e-9 * par.hessian * std::abs(par.datum),
        label + ": no flux through the walls at the datum");
  Check(par.inner_load / par.load_norm, 1e-3,
        label + ": the centred inner core floats");
  Check(par.imbalance / ser.imbalance - 1.0, 1e-6,
        label + ": the inner core's imbalance against the serial problem's");
  Check(par.datum / ser.datum - 1.0, 1e-7,
        label + ": the datum against the serial problem's");
  Check(par.hessian / ser.hessian - 1.0, 1e-7,
        label + ": its second derivative against the serial problem's");
  Check(par.given_norm / ser.given_norm - 1.0, 1e-6,
        label + ": the stress norm at a given datum against the serial "
                "problem's");

  if (dim == 2) {
    Mesh moved = LoadMesh(2, 0, 0.02);
    ParMesh pmoved(MPI_COMM_WORLD, moved);
    const Numbers p2 = Run<ParMesh, ParSubMesh, ParFiniteElementSpace>(
        pmoved, 2, false, MPI_COMM_WORLD);
    const Numbers s2 =
        Run<Mesh, SubMesh, FiniteElementSpace>(moved, 2, false, MPI_COMM_SELF);
    Check(p2.force > 0.0 ? 0.0 : 1.0, 0.5,
          label + ": an inner core off the centre is restored");
    Check(p2.force / s2.force - 1.0, 1e-7,
          label + ": the restoring force against the serial problem's");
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
