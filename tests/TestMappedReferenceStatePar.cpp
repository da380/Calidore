/*
  Parallel tests of the equilibrium state of a body whose shape is a
  mapping of the mesh (AssembleReferenceLoad and
  ReferenceEquilibriumStress with a Diffeomorphism). Run with 1, 2 and 4
  ranks; a standalone MPI program that exits with status 1 if any check
  fails.

  Mirrors the serial gates of TestMappedReferenceState: the canned
  spherical ball with a fluid core and a buffer as the reference, a
  shape of five per cent by a formula, given once as the formula's
  nodal interpolant (the mapping) and once in the nodes of a copy of
  the mesh. In two and three dimensions the datum, its second
  derivative and the stress norm of the mapped description against the
  moved mesh's, both in parallel, and against the serial mapped
  problem's; in two dimensions the same for a rotating body.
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

std::string MeshName(int dim) {
  return "../data/spherical_fluid_core_buffer_" + std::to_string(dim) +
         "d.mesh";
}

// The shape: xi = x (1 + eps t(r) q(x)), q a harmonic quadratic, t one in
// the body and falling to zero across the buffer.
constexpr real_t kEps = 0.05;

void Shape(const Vector& x, Vector& xi) {
  const int dim = x.Size();
  const real_t r = x.Norml2();
  real_t q = x(0) * x(0) - x(1) * x(1);
  if (dim == 3) {
    q = 0.5 * q + 0.5 * (2.0 * x(2) * x(2) - x(0) * x(0) - x(1) * x(1));
  }
  const real_t outer = OuterRadius(dim);
  const real_t s = (outer - r) / (outer - 1.0);
  const real_t t = r <= 1.0 ? 1.0 : (r >= outer ? 0.0 : s * s);
  xi = x;
  xi *= 1.0 + kEps * t * q;
}

void Shift(const Vector& x, Vector& h) {
  Shape(x, h);
  h -= x;
}

struct Numbers {
  double datum = 0.0, hessian = 0.0, norm = 0.0, flux = 0.0;
};

// The equilibrium state on a mesh: the body is the mesh's image under
// the shape (`mapped`) or the mesh as it is. The continuation is the
// harmonic one of `moved`, the mesh with the shape in its nodes, for
// both: a continuation is a linear map of the degrees of freedom, which
// the two meshes share, and with one continuation the two descriptions
// are one discrete problem. (Each with its own mesh's harmonic
// continuation, they differ by the discretisation's error, the
// continuation being a gauge only in the continuum: 1e-6 in the datum
// and 3e-5 in the stress norm on the disc, 2e-5 and 1e-3 on the ball.)
template <typename MeshT, typename SubMeshT, typename SpaceT>
Numbers Run(MeshT& parent, MeshT& moved, int dim, bool mapped, real_t omega2) {
  Array<int> body_attr({2}), complement_attr({1, 3}), core({1});
  SubMeshT body = SubMeshT::CreateFromDomain(parent, body_attr);
  SubMeshT complement = SubMeshT::CreateFromDomain(parent, complement_attr);
  H1_FECollection fec(2, dim), fec_p(1, dim);
  SpaceT fes_zeta(&parent, &fec), fes_u(&body, &fec, dim),
      fes_c(&complement, &fec, dim), fes_p(&body, &fec_p),
      fes_x(&parent, &fec, dim);
  SubMeshT moved_body = SubMeshT::CreateFromDomain(moved, body_attr);
  SubMeshT moved_complement =
      SubMeshT::CreateFromDomain(moved, complement_attr);
  SpaceT moved_u(&moved_body, &fec, dim), moved_c(&moved_complement, &fec, dim);
  HarmonicContinuation E(moved_u, moved_c);

  // The mapping: the shape's nodal interpolant on each mesh.
  VectorFunctionCoefficient shift(dim, Shift);
  auto h_parent = Calidore::detail::MakeGridFunction(&fes_x);
  auto h_body = Calidore::detail::MakeGridFunction(&fes_u);
  auto h_complement = Calidore::detail::MakeGridFunction(&fes_c);
  h_parent->ProjectCoefficient(shift);
  h_body->ProjectCoefficient(shift);
  h_complement->ProjectCoefficient(shift);
  IdentityDiffeomorphism identity(dim);
  DisplacedDiffeomorphism displaced(identity);
  displaced.AddField(*h_parent);
  displaced.AddField(*h_body);
  displaced.AddField(*h_complement);
  Diffeomorphism* map = mapped ? &displaced : nullptr;

  const Radial model = Model(dim);
  const TabulatedProfile profile = ModelProfile(model);
  auto rho_physical = MantleDensity();
  JacobianCoefficient jacobian(displaced);
  ProductCoefficient rho_mesh(jacobian, rho_physical);
  Coefficient& rho =
      mapped ? static_cast<Coefficient&>(rho_mesh) : rho_physical;

  auto psi_at = [omega2](const Vector& x) {
    return -0.5 * omega2 * (x(0) * x(0) + x(1) * x(1));
  };
  auto grad_at = [omega2, dim](const Vector& x, Vector& g) {
    g.SetSize(dim);
    g = 0.0;
    g(0) = -omega2 * x(0);
    g(1) = -omega2 * x(1);
  };
  FunctionCoefficient psi_plain(psi_at);
  VectorFunctionCoefficient grad_plain(dim, grad_at);
  TransformedFunctionCoefficient psi_mapped(displaced, psi_at);
  TransformedVectorFunctionCoefficient grad_mapped(displaced, grad_at);
  Coefficient& psi = mapped ? static_cast<Coefficient&>(psi_mapped) : psi_plain;
  VectorCoefficient& grad =
      mapped ? static_cast<VectorCoefficient&>(grad_mapped) : grad_plain;

  EquilibriumPotential potential(fes_zeta, rho, {{core, &profile}}, kG,
                                 DtNDegree(dim), map);
  if (omega2 > 0.0) {
    potential.SetAppliedPotential(psi);
  }
  Vector start(1);
  start = 2.0;
  potential.SetStartFromDensities(start);
  const bool ok = potential.Solve();
  MFEM_VERIFY(ok, "the equilibrium potential");
  AppliedPotential applied{&psi, &grad, &rho};
  auto load = AssembleReferenceLoad(fes_u, fes_c, E, potential.Potential(), kG,
                                    {{core, &profile}}, nullptr,
                                    omega2 > 0.0 ? &applied : nullptr, map);
  RigidBalanceOptions quiet;
  quiet.warn = 1.0;
  ReferenceEquilibriumStress stress(fes_u, fes_p, load, nullptr, nullptr, false,
                                    nullptr, quiet, map);
  Numbers n;
  n.datum = stress.OptimalData()(0);
  n.hessian = stress.DatumHessian()(0, 0);
  n.norm = stress.StressNorm();
  n.flux = stress.Fluxes()(0);
  return n;
}

void RunCase(int dim, real_t omega2) {
  const std::string label = std::to_string(dim) + "-D" +
                            (omega2 > 0.0 ? ", rotating" : "");
  Mesh reference(MeshName(dim).c_str(), 1, 1);
  Mesh moved(reference);
  moved.Transform(Shape);
  // One partition for both: the moved mesh has the reference's elements.
  int* partitioning = reference.GeneratePartitioning(Mpi::WorldSize());
  ParMesh preference(MPI_COMM_WORLD, reference, partitioning);
  ParMesh pmoved(MPI_COMM_WORLD, moved, partitioning);
  delete[] partitioning;

  const Numbers par =
      Run<ParMesh, ParSubMesh, ParFiniteElementSpace>(preference, pmoved, dim,
                                                      true, omega2);
  const Numbers other =
      Run<ParMesh, ParSubMesh, ParFiniteElementSpace>(pmoved, pmoved, dim,
                                                      false, omega2);
  // The serial mapped problem on every rank: only what the classes
  // reduce themselves is read.
  const Numbers ser =
      Run<Mesh, SubMesh, FiniteElementSpace>(reference, moved, dim, true,
                                             omega2);

  Check(par.flux, 1e-9 * par.hessian * std::abs(par.datum),
        label + ": no flux through the wall at the datum");
  Check(par.datum / other.datum - 1.0, 1e-9,
        label + ": the datum against the moved mesh's");
  Check(par.hessian / other.hessian - 1.0, 1e-9,
        label + ": its second derivative against the moved mesh's");
  Check(par.norm / other.norm - 1.0, 1e-8,
        label + ": the stress norm against the moved mesh's");
  Check(par.datum / ser.datum - 1.0, 1e-7,
        label + ": the datum against the serial problem's");
  Check(par.hessian / ser.hessian - 1.0, 1e-7,
        label + ": its second derivative against the serial problem's");
  Check(par.norm / ser.norm - 1.0, 1e-6,
        label + ": the stress norm against the serial problem's");
}

}  // namespace

int main(int argc, char* argv[]) {
  Mpi::Init(argc, argv);
  Hypre::Init();
  RunCase(2, 0.0);
  RunCase(2, 0.3);
  RunCase(3, 0.0);
  if (Mpi::Root()) {
    std::cout << num_checks << " checks, " << num_failures << " failures\n";
  }
  return num_failures == 0 ? 0 : 1;
}
