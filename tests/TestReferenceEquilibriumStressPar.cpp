/*
  Parallel tests of the equilibrium stress of the solid about a
  hydrostatic fluid region given by profile
  (ReferenceEquilibriumStress, AssembleReferenceLoad). Run with 1, 2 and
  4 ranks; a standalone MPI program that exits with status 1 if any
  check fails.

  Mirrors the serial gates of TestReferenceEquilibriumStress on the
  canned ball with a fluid core, in two and three dimensions: the
  optimal datum against the weight of the mantle and against the serial
  problem's, no flux through the wall, the Stokes pressure against the
  mantle's hydrostatic pressure, and at a given datum the flux and the
  stress norm against the serial problem's; and a self-equilibrated
  stress made from a field that is not. The loads are folded through
  the parallel continuation and the datum's quadratic is made of sums
  over the ranks, which is what these runs exercise.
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

// The pressure of the model's mantle, zero at the surface.
real_t MantlePressure(const Radial& model, real_t r) {
  const int m = 2 * model.n;
  real_t p = 0.0;
  for (int i = m; i > model.n; i--) {
    const real_t a = model.Node(i - 1), b = model.Node(i);
    if (b <= r) {
      break;
    }
    const real_t lo = std::max(a, r);
    const real_t ga = model.Gravity(i - 1), gb = model.Gravity(i);
    const real_t glo = ga + (gb - ga) * (lo - a) / (b - a);
    p += model.rho_mantle * 0.5 * (glo + gb) * (b - lo);
  }
  return p;
}

struct Numbers {
  real_t datum, hessian, flux, pressure_error, given_flux, given_norm;
  real_t self_pairing, self_pressure;
};

// A smooth symmetric tensor field in balance with nothing in particular.
void SmoothStress(const Vector& x, DenseMatrix& S) {
  const int dim = x.Size();
  S.SetSize(dim);
  for (int i = 0; i < dim; i++) {
    for (int k = i; k < dim; k++) {
      S(i, k) = S(k, i) = std::sin(2.3 * x(0) + 1.1 * (i + k) + 0.3) *
                          std::cos(1.7 * x(1) - 0.4 * i * k + 0.15);
    }
  }
}

// The same computation on serial or parallel classes.
template <typename MeshT, typename SubMeshT, typename SpaceT>
Numbers Run(MeshT& parent, int dim, const Radial& model,
            const TabulatedProfile& profile) {
  Array<int> body_attr({2}), complement_attr({1, 3}), core({1});
  SubMeshT body = SubMeshT::CreateFromDomain(parent, body_attr);
  SubMeshT complement = SubMeshT::CreateFromDomain(parent, complement_attr);
  H1_FECollection fec(2, dim), fec_p(1, dim);
  SpaceT fes_zeta(&parent, &fec), fes_u(&body, &fec, dim),
      fes_c(&complement, &fec, dim), fes_p(&body, &fec_p);
  auto rho = MantleDensity();
  EquilibriumPotential potential(fes_zeta, rho, {{core, &profile}}, kG,
                               DtNDegree(dim));
  Vector start(1);
  start = 2.0;
  potential.SetStartFromDensities(start);
  const bool ok = potential.Solve();
  MFEM_VERIFY(ok, "the reference potential");
  auto E = NewRadialContinuation(fes_u, fes_c, core, kRc, kR,
                              OuterRadius(dim));
  auto load = AssembleReferenceLoad(fes_u, fes_c, *E, potential.Potential(),
                                    kG, {{core, &profile}});
  ReferenceEquilibriumStress stress(fes_u, fes_p, load);
  Numbers n;
  n.datum = stress.OptimalData()(0);
  n.hessian = stress.DatumHessian()(0, 0);
  n.flux = stress.Fluxes()(0);
  FunctionCoefficient hydrostatic(
      [&](const Vector& x) { return MantlePressure(model, x.Norml2()); });
  ConstantCoefficient zero(0.0);
  auto p_exact = Calidore::detail::MakeGridFunction(&fes_p);
  p_exact->ProjectCoefficient(hydrostatic);
  n.pressure_error = stress.Pressure().ComputeL2Error(hydrostatic) /
                     p_exact->ComputeL2Error(zero);
  Vector data(1);
  data(0) = n.datum + 0.3;
  ReferenceEquilibriumStress given(fes_u, fes_p, load, &data);
  n.given_flux = given.Fluxes()(0);
  n.given_norm = given.StressNorm();

  // A self-equilibrated stress from a field that is not: its pairing
  // with the displacements against the field's own, and the pressure of
  // the part taken away.
  MatrixFunctionCoefficient S(dim, SmoothStress);
  SelfEquilibratedStress T0(fes_u, fes_p, S, nullptr, &stress.Solver());
  const IntegrationRule* rule =
      &IntRules.Get(body.GetNE() > 0 ? body.GetElementBaseGeometry(0)
                                     : (dim == 2 ? Geometry::TRIANGLE
                                                 : Geometry::TETRAHEDRON),
                    6);
  auto pairing = [&](MatrixCoefficient& M) {
    auto form = Calidore::detail::MakeLinearForm(&fes_u);
    form->AddDomainIntegrator(
        new DomainLFDeformationGradientIntegrator(M, rule));
    form->Assemble();
    Vector t(fes_u.GetTrueVSize());
    if (const Operator* P = fes_u.GetProlongationMatrix()) {
      P->MultTranspose(*form, t);
    } else {
      t = *form;
    }
    return std::sqrt(InnerProduct(MPI_COMM_WORLD, t, t));
  };
  n.self_pairing = pairing(T0) / pairing(S);
  n.self_pressure = T0.Pressure().ComputeL2Error(zero);
  return n;
}

void RunCase(int dim) {
  const std::string label = std::to_string(dim) + "-D";
  const Radial model = Model(dim);
  const TabulatedProfile profile = ModelProfile(model);
  Mesh smesh(CoreMeshFile(dim).c_str(), 1, 1);
  ParMesh pmesh(MPI_COMM_WORLD, smesh);
  const Numbers par =
      Run<ParMesh, ParSubMesh, ParFiniteElementSpace>(pmesh, dim, model,
                                                      profile);
  const Numbers ser =
      Run<Mesh, SubMesh, FiniteElementSpace>(smesh, dim, model, profile);

  const real_t wall = MantlePressure(model, kRc);
  Check((profile.Pressure0(model.Potential(kRc)) + par.datum) / wall - 1.0,
        dim == 2 ? 1e-5 : 2e-2,
        label + ": the core's pressure at the wall against the mantle's "
                "weight");
  Check(par.flux, 1e-9 * par.hessian * std::abs(par.datum),
        label + ": no flux through the wall at the optimal datum");
  Check(par.pressure_error, dim == 2 ? 2e-3 : 2e-2,
        label + ": the Stokes pressure against the hydrostatic");
  Check(par.datum / ser.datum - 1.0, 1e-7,
        label + ": the optimal datum against the serial problem's");
  Check(par.hessian / ser.hessian - 1.0, 1e-7,
        label + ": the datum's second derivative against the serial "
                "problem's");
  Check(par.given_flux / ser.given_flux - 1.0, 1e-6,
        label + ": the flux at a given datum against the serial problem's");
  Check(par.given_norm / ser.given_norm - 1.0, 1e-6,
        label + ": the stress norm at a given datum against the serial "
                "problem's");
  Check(par.self_pairing, 1e-6,
        label + ": a self-equilibrated stress pairs with no displacement");
  Check(par.self_pressure / ser.self_pressure - 1.0, 1e-6,
        label + ": the part taken from the field against the serial "
                "problem's");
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
