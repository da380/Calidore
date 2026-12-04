/*
  Parallel tests of the harmonic continuation (HarmonicContinuation).
  Run with 1, 2 and 4 ranks; a standalone MPI program that exits with
  status 1 if any check fails.

  Mirrors the serial gates of TestHarmonicContinuation on the canned
  balls with a fluid core and a buffer, spherical and with the shape in
  the mesh, in two and three dimensions: the transpose, an affine field
  through the cavity, the continuation of a smooth field against the
  serial operator's; and on the aspherical disc the pressure datum and
  the stress norm of the equilibrium stress against the serial
  problem's. The trace is a pairing across the ranks and each action a
  parallel Laplace solve, which is what these runs exercise.
*/

#include <mpi.h>

#include <cmath>
#include <iostream>
#include <memory>
#include <string>

#include "NonlinearTestCommon.hpp"
#include "EquilibriumPotentialTestCommon.hpp"
#include "mfem.hpp"
#include "Calidore.hpp"

using namespace mfem;
using namespace Calidore;
using namespace equilibrium_potential_test;
using nonlinear_test::SmoothField;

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

std::string MeshName(int dim, bool aspherical) {
  return std::string("../data/") + (aspherical ? "aspherical" : "spherical") +
         "_fluid_core_buffer_" + std::to_string(dim) + "d.mesh";
}

void AffineField(const Vector& x, Vector& u) {
  const int dim = x.Size();
  u.SetSize(dim);
  u(0) = 0.3 - 0.2 * x(1) + 0.1 * x(0);
  u(1) = -0.1 + 0.2 * x(0) + 0.05 * x(1);
  if (dim == 3) {
    u(2) = 0.05 + 0.1 * x(0) - 0.07 * x(2);
    u(0) -= 0.1 * x(2);
  }
}

struct Numbers {
  double norm = 0.0, adjoint = 0.0, affine = 0.0, datum = 0.0, J = 0.0;
};

template <typename MeshT, typename SubMeshT, typename SpaceT>
Numbers Run(MeshT& parent, int dim, bool with_stress) {
  Array<int> body_attr({2}), complement_attr({1, 3}), core({1});
  SubMeshT body = SubMeshT::CreateFromDomain(parent, body_attr);
  SubMeshT complement = SubMeshT::CreateFromDomain(parent, complement_attr);
  H1_FECollection fec(2, dim), fec_p(1, dim);
  SpaceT fes_zeta(&parent, &fec), fes_u(&body, &fec, dim),
      fes_c(&complement, &fec, dim), fes_p(&body, &fec_p);
  HarmonicContinuation E(fes_u, fes_c);
  const MPI_Comm comm = MPI_COMM_WORLD;
  Numbers n;

  VectorFunctionCoefficient smooth(
      dim, [](const Vector& x, Vector& v) { SmoothField(x, v, 1.0, 0.3); });
  VectorFunctionCoefficient other(
      dim, [](const Vector& x, Vector& v) { SmoothField(x, v, 1.0, 1.7); });
  VectorFunctionCoefficient affine(dim, AffineField);
  auto u = Calidore::detail::MakeGridFunction(&fes_u);
  auto w = Calidore::detail::MakeGridFunction(&fes_c);
  auto U = Calidore::detail::MakeGridFunction(&fes_c);
  Vector ut, wt, Ut, Etw;
  u->ProjectCoefficient(smooth);
  w->ProjectCoefficient(other);
  u->GetTrueDofs(ut);
  w->GetTrueDofs(wt);
  E.Mult(ut, Ut);
  E.MultTranspose(wt, Etw);
  n.norm = std::sqrt(InnerProduct(comm, Ut, Ut));
  n.adjoint = InnerProduct(comm, wt, Ut) / InnerProduct(comm, Etw, ut) - 1.0;

  // An affine field through the cavity: at the nodes of the core's
  // elements.
  u->ProjectCoefficient(affine);
  u->GetTrueDofs(ut);
  E.Mult(ut, Ut);
  U->SetFromTrueDofs(Ut);
  w->ProjectCoefficient(affine);
  double worst = 0.0;
  Array<int> vdofs;
  for (int e = 0; e < complement.GetNE(); e++) {
    if (complement.GetAttribute(e) != 1) {
      continue;
    }
    fes_c.GetElementVDofs(e, vdofs);
    for (const int v : vdofs) {
      worst = std::max(worst, std::abs((*U)(v) - (*w)(v)));
    }
  }
  MPI_Allreduce(MPI_IN_PLACE, &worst, 1, MPI_DOUBLE, MPI_MAX, comm);
  n.affine = worst;

  if (with_stress) {
    const Radial model = Model(dim);
    const TabulatedProfile profile = ModelProfile(model);
    auto rho = MantleDensity();
    EquilibriumPotential potential(fes_zeta, rho, {{core, &profile}}, kG,
                                 DtNDegree(dim));
    Vector start(1);
    start = 2.0;
    potential.SetStartFromDensities(start);
    const bool ok = potential.Solve();
    MFEM_VERIFY(ok, "the reference potential");
    auto load = AssembleReferenceLoad(fes_u, fes_c, E, potential.Potential(),
                                      kG, {{core, &profile}});
    ReferenceEquilibriumStress stress(fes_u, fes_p, load);
    n.datum = stress.OptimalData()(0);
    n.J = stress.StressNorm();
  }
  return n;
}

void RunCase(int dim, bool aspherical) {
  const std::string label = std::to_string(dim) + "-D " +
                            (aspherical ? "aspherical" : "spherical");
  const bool with_stress = dim == 2 && aspherical;
  Mesh smesh(MeshName(dim, aspherical).c_str(), 1, 1);
  ParMesh pmesh(MPI_COMM_WORLD, smesh);
  const Numbers par =
      Run<ParMesh, ParSubMesh, ParFiniteElementSpace>(pmesh, dim, with_stress);
  // The serial operator on every rank: its inner products are local.
  Numbers ser;
  {
    Array<int> body_attr({2}), complement_attr({1, 3});
    SubMesh body = SubMesh::CreateFromDomain(smesh, body_attr);
    SubMesh complement = SubMesh::CreateFromDomain(smesh, complement_attr);
    H1_FECollection fec(2, dim);
    FiniteElementSpace fes_u(&body, &fec, dim), fes_c(&complement, &fec, dim);
    HarmonicContinuation E(fes_u, fes_c);
    VectorFunctionCoefficient smooth(
        dim, [](const Vector& x, Vector& v) { SmoothField(x, v, 1.0, 0.3); });
    GridFunction u(&fes_u), U(&fes_c);
    u.ProjectCoefficient(smooth);
    E.Mult(u, U);
    ser.norm = U.Norml2();
  }
  Check(par.adjoint, 1e-9, label + ": the transpose");
  Check(par.affine, dim == 2 ? 1e-9 : 1e-5,
        label + ": an affine field through the cavity");
  Check(par.norm / ser.norm - 1.0, 1e-9,
        label + ": a smooth field's continuation against the serial "
                "operator's");
  if (with_stress) {
    // The serial problem's equilibrium stress, by the same routine on
    // serial classes (its sums are then every rank's own).
    Numbers s2;
    {
      // Inner products in Run are on MPI_COMM_WORLD: only the datum and
      // the norm, which the classes reduce themselves, are read.
      s2 = Run<Mesh, SubMesh, FiniteElementSpace>(smesh, dim, true);
    }
    Check(par.datum / s2.datum - 1.0, 1e-7,
          label + ": the pressure datum against the serial problem's");
    Check(par.J / s2.J - 1.0, 1e-6,
          label + ": the stress norm against the serial problem's");
  }
}

}  // namespace

int main(int argc, char* argv[]) {
  Mpi::Init(argc, argv);
  Hypre::Init();
  RunCase(2, false);
  RunCase(2, true);
  RunCase(3, false);
  RunCase(3, true);
  if (Mpi::Root()) {
    std::cout << num_checks << " checks, " << num_failures << " failures\n";
  }
  return num_failures == 0 ? 0 : 1;
}
