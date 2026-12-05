/*
  Parallel tests of the profile fluid of the linear referential class
  (SetProfileFluid). Run with 1, 2 and 4 ranks; a standalone MPI program
  that exits with status 1 if any check fails.

  On the canned two-layer meshes with a buffer, a neutral fluid core by
  its pressure profile under a uniform mantle and a surface load, in two
  and three dimensions at order 1: the parallel problem against the
  serial one (the norms of the displacement and the potential, and the
  shift of the fluid's levels), and the border's row, the linearised
  conservation of the fluid's mass. The fluid's forms are folded through
  the parallel continuation and its border is made of sums over the
  ranks, which is what these runs exercise. In two dimensions the
  potential's constant and the shift are one null direction together,
  which the class's projection of the potential's constant fixes. And
  the same with a stably stratified core, whose border has a dense block
  of several coefficients.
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
#include "Calidore/detail/fem_factory.hpp"

using namespace mfem;
using namespace Calidore;
using namespace self_grav_test;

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

constexpr double kRhoC = 1.2;
constexpr double kDrop = 0.1;

double CoreDensityAt(double r) {
  return kRhoC - kDrop * r * r / (kMeshRCmb * kMeshRCmb);
}

struct Numbers {
  double u = 0.0, zeta = 0.0, gamma = 0.0, conservation = 0.0;
  bool converged = false;
};

// `delta` the excess of the core's Bullen parameter over one, `degree`
// that of the polynomial its gamma is.
template <typename MeshT, typename SubMeshT, typename SpaceT>
Numbers Run(MeshT& parent, int dim, double r_out, double delta = 0.0,
            int degree = 0, bool eliminate_border = false) {
  Array<int> solid_attr({2}), complement_attr({1, 3}), core({1});
  SubMeshT body = SubMeshT::CreateFromDomain(parent, solid_attr);
  SubMeshT complement = SubMeshT::CreateFromDomain(parent, complement_attr);
  H1_FECollection fec(1, dim);
  SpaceT fes_u(&body, &fec, dim), fes_zeta(&parent, &fec),
      fes_c(&complement, &fec, dim);
  RadialHydrostaticBackground bg(
      dim, [](double r) { return r < kMeshRCmb ? CoreDensityAt(r) : kRho; },
      [](double) { return kKappa; },
      [](double r) { return r < kMeshRCmb ? 0.0 : kMu; }, kG, 1.0);

  // The model's potential: zero at infinity in three dimensions, zero on
  // the outer circle in two.
  const double surface_level =
      dim == 3 ? -bg.GravityAt(1.0) : bg.GravityAt(1.0) * std::log(1.0 / r_out);
  auto potential = [&](double r) {
    const int n = 400;
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
      const double a = r + (1.0 - r) * i / n, b = r + (1.0 - r) * (i + 1) / n;
      sum += (b - a) *
             (bg.GravityAt(a) + 4.0 * bg.GravityAt(0.5 * (a + b)) +
              bg.GravityAt(b)) /
             6.0;
    }
    return surface_level - sum;
  };
  std::vector<real_t> levels, densities;
  const int table = 400;
  for (int i = 0; i <= table; i++) {
    const double r = kMeshRCmb * std::sqrt(static_cast<double>(i) / table);
    levels.push_back(potential(r));
    densities.push_back(CoreDensityAt(r));
  }
  TabulatedProfile profile(levels, densities);
  if (delta > 0.0) {
    profile.SetBullenExcess(delta);
  }
  profile.SetDatum(bg.PressureAt(kMeshRCmb) -
                   profile.Pressure0(levels.back()));

  Vector mantle(parent.attributes.Max());
  mantle = 0.0;
  mantle(1) = kRho;
  PWConstCoefficient rho_solid(mantle);
  EquilibriumPotential reference(fes_zeta, rho_solid, {{core, &profile}}, kG,
                               kDtNDegree);
  Vector start(1);
  start = 1.15;
  reference.SetStartFromDensities(start);
  Numbers n;
  n.converged = reference.Solve();
  auto zeta0 = Calidore::detail::MakeGridFunction(&fes_zeta);
  static_cast<Vector&>(*zeta0) = reference.Potential();
  GridFunctionCoefficient zeta0_c(zeta0.get());

  LinearQuasiStaticReferentialSelfGravitatingProblem problem(
      &fes_u, &fes_zeta, bg.Rheology(), bg.Density(), kG, kDtNDegree,
      &zeta0_c);
  auto E = NewRadialContinuation(fes_u, fes_c, core, kMeshRCmb, 1.0, r_out);
  problem.SetProfileFluid(fes_c, *E, {ProfileRegion{core, &profile, degree}});
  problem.SetProfileFluidCondensation(eliminate_border);
  Array<int> surface(body.bdr_attributes.Max());
  surface = 0;
  surface[body.bdr_attributes.Max() - 1] = 1;
  FunctionCoefficient sigma([](const Vector& x) {
    const double c = x[x.Size() - 1] / x.Norml2();
    return 0.02 * (1.0 + 0.5 * (3.0 * c * c - 1.0));
  });
  problem.SetSurfaceLoad(sigma, surface);
  problem.SetRelTol(1e-11);
  problem.AssembleForce(0.0);
  n.converged = problem.Solve() && n.converged;
  n.u = L2Norm(problem.Displacement());
  n.zeta = L2Norm(problem.Potential());
  const Vector& gamma = problem.ProfileFluidShifts();
  n.gamma = gamma.Norml2();
  Vector ut, zt;
  problem.Displacement().GetTrueDofs(ut);
  problem.Potential().GetTrueDofs(zt);
  // The border's rows combined by the coefficients of the constant in
  // the basis: the linearised conservation of the fluid's mass.
  const Vector& constant = problem.ProfileFluidConstant();
  double row = 0.0, scale = 0.0;
  for (int k = 0; k < gamma.Size(); k++) {
    if (constant(k) == 0.0) {
      continue;
    }
    row += constant(k) *
           (InnerProduct(MPI_COMM_WORLD, problem.ProfileFluidColumnU(k), ut) +
            InnerProduct(MPI_COMM_WORLD, problem.ProfileFluidColumnZeta(k), zt));
    for (int l = 0; l < gamma.Size(); l++) {
      row += constant(k) * problem.ProfileFluidBlock()(k, l) * gamma(l);
      scale +=
          std::abs(constant(k) * problem.ProfileFluidBlock()(k, l) * gamma(l));
    }
  }
  n.conservation = row / (scale + 1e-300);
  return n;
}

// With `eliminate_border` the parallel problem eliminates the fluid's
// border in place of the fields; the serial one does not.
void RunCase(int dim, double delta = 0.0, int degree = 0,
             bool eliminate_border = false) {
  const std::string label =
      std::to_string(dim) + "-D" + (delta > 0.0 ? " stratified" : "") +
      (eliminate_border ? ", the border eliminated" : "");
  Mesh smesh(TwoLayerMeshFile(dim).c_str(), 1, 1);
  Vector lo, hi;
  smesh.GetBoundingBox(lo, hi);
  const double r_out = hi.Normlinf();
  ParMesh pmesh(MPI_COMM_WORLD, smesh);
  const Numbers par =
      Run<ParMesh, ParSubMesh, ParFiniteElementSpace>(pmesh, dim, r_out, delta,
                                                      degree, eliminate_border);
  // The serial problem, on every rank: its norms are local sums.
  Numbers ser;
  {
    ser = Run<Mesh, SubMesh, FiniteElementSpace>(smesh, dim, r_out, delta,
                                                 degree);
  }
  Check(par.converged && ser.converged ? 0.0 : 1.0, 0.5,
        label + ": the solves converged");
  Check(par.conservation, 1e-8,
        label + ": the fluid's mass is kept (the border's row)");
  Check(par.gamma / ser.gamma - 1.0, 1e-6,
        label + ": the shift of the levels against the serial problem's");
  Check(par.u / ser.u - 1.0, 1e-6,
        label + ": the displacement's norm against the serial problem's");
  Check(par.zeta / ser.zeta - 1.0, 1e-6,
        label + ": the potential's norm against the serial problem's");
}

}  // namespace

int main(int argc, char* argv[]) {
  Mpi::Init(argc, argv);
  Hypre::Init();
  RunCase(2);
  RunCase(3);
  // A stratified core, gamma a quartic in the level.
  RunCase(2, 0.5, 4);
  RunCase(3, 0.5, 4);
  // The border eliminated in place of the fields.
  RunCase(2, 0.0, 0, true);
  RunCase(3, 0.0, 0, true);
  RunCase(2, 0.5, 4, true);
  RunCase(3, 0.5, 4, true);
  if (Mpi::Root()) {
    std::cout << num_checks << " checks, " << num_failures << " failures\n";
  }
  return num_failures == 0 ? 0 : 1;
}
