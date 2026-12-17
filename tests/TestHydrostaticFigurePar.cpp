/*
  Parallel tests of the hydrostatic figure by level matching
  (HydrostaticFigure). Run with 1, 2 and 4 ranks; a standalone MPI
  program that exits with status 1 if any check fails.

  Mirrors TestHydrostaticFigure in two dimensions: the uniform disc in a
  quadrupole potential against the exact ellipse, and the disc with a
  core of falling density under a uniform mantle; each against the
  serial problem's shape, coefficient by coefficient. The projections
  are sums over the ranks' elements and each sweep a parallel solve of
  the potential on the mapped body, which is what these runs exercise.

  And in three dimensions, the figure a rotating body has: the ball with
  a core of falling density under a uniform mantle, turning about the
  last axis, its shape in the zonal harmonics of degrees two and four,
  against the serial problem's.
*/

#include <mpi.h>

#include <cmath>
#include <iostream>
#include <numbers>
#include <string>

#include "EquilibriumPotentialTestCommon.hpp"
#include "mfem.hpp"
#include "Calidore.hpp"

using namespace mfem;
using namespace Calidore;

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

struct Result {
  DenseMatrix shape;
  int iterations = 0;
  double misfit = 0.0, along_x = 0.0, along_y = 0.0;
};

// layered: the canned disc with a core, its density falling with the
// radius, under a uniform mantle; otherwise the uniform disc.
template <typename MeshT, typename SpaceT>
Result Run(MeshT& mesh, bool layered, double eps) {
  using namespace equilibrium_potential_test;
  H1_FECollection fec(2, 2);
  SpaceT fes(&mesh, &fec);
  FunctionCoefficient falling(
      [](const Vector& x) { return CoreDensity(x.Norml2()); });
  ConstantCoefficient uniform(1.3), mantle(kRhoM), none(0.0);
  Array<int> attributes;
  Array<Coefficient*> pieces;
  Array<int> layer_of_attribute;
  std::vector<real_t> boundaries;
  HydrostaticFigureOptions options;
  options.max_degree = 8;
  options.harmonics = {3, 7, 11, 15};
  options.dtn_degree = 16;
  if (layered) {
    attributes = Array<int>({1, 2, 3});
    pieces.Append(&falling);
    pieces.Append(&mantle);
    pieces.Append(&none);
    layer_of_attribute = Array<int>({0, 1, -1});
    boundaries = {0.0, kRc, 1.0};
    options.uniform_layers = {0, 1};
  } else {
    attributes = Array<int>({1, 2});
    pieces.Append(&uniform);
    pieces.Append(&none);
    layer_of_attribute = Array<int>({0, -1});
    boundaries = {0.0, 1.0};
    options.uniform_layers = {1};
  }
  PWCoefficient rho0(attributes, pieces);
  HydrostaticFigure figure(fes, rho0, boundaries, layer_of_attribute, 1.2, 1.0,
                           options);
  figure.SetAppliedPotential(
      [eps](const Vector& x) { return eps * (x(0) * x(0) - x(1) * x(1)); });
  const bool ok = figure.Solve();
  MFEM_VERIFY(ok, "the figure");
  Result r;
  r.shape = figure.Mapping().Coefficients();
  r.iterations = figure.Report().iterations;
  r.misfit = figure.Report().misfits.back();
  Vector ex(2), ey(2);
  ex = 0.0;
  ey = 0.0;
  ex(0) = 1.0;
  ey(1) = 1.0;
  r.along_x = 1.0 + figure.Mapping().Shift(1.0, ex);
  r.along_y = 1.0 + figure.Mapping().Shift(1.0, ey);
  return r;
}

void RunCase(bool layered) {
  const std::string label = layered ? "layered disc" : "uniform disc";
  const double eps = layered ? 0.15 : 0.25;
  Mesh smesh(layered ? "../data/spherical_fluid_core_buffer_2d.mesh"
                     : "../data/disc_buffer_2d.msh",
             1, 1);
  ParMesh pmesh(MPI_COMM_WORLD, smesh);
  const Result par = Run<ParMesh, ParFiniteElementSpace>(pmesh, layered, eps);
  const Result ser = Run<Mesh, FiniteElementSpace>(smesh, layered, eps);
  DenseMatrix difference(par.shape);
  difference -= ser.shape;
  Check(difference.MaxMaxNorm() / ser.shape.MaxMaxNorm(), 1e-7,
        label + ": the shape against the serial problem's");
  Check(par.misfit, 1e-8, label + ": the level misfit at the end");
  Check(par.iterations - ser.iterations, 2.5,
        label + ": the iterations against the serial problem's");
  if (!layered) {
    // The exact ellipse of area pi: (k b + eps) a^2 = (k a - eps) b^2,
    // k = 2 pi G rho / (a + b).
    double lo = 0.2, hi = 5.0;
    const auto residual = [&](double ratio) {
      const double a = std::sqrt(ratio), b = 1.0 / a;
      const double k = 2.0 * std::numbers::pi * 1.3 / (a + b);
      return (k * b + eps) * a * a - (k * a - eps) * b * b;
    };
    for (int it = 0; it < 200; it++) {
      const double mid = 0.5 * (lo + hi);
      (residual(lo) * residual(mid) <= 0.0 ? hi : lo) = mid;
    }
    const double a = std::sqrt(0.5 * (lo + hi));
    Check(par.along_x - a, 2e-4, label + ": the ellipse's axis along x");
    Check(par.along_y - 1.0 / a, 2e-4, label + ": the ellipse's axis along y");
  }
}

// The ball with a core, turning: the centrifugal potential of a rate
// whose square is a twentieth of G times the mantle's density.
template <typename MeshT, typename SpaceT>
Result RunTurning(MeshT& mesh, real_t r_outer) {
  using namespace equilibrium_potential_test;
  const int dim = 3, max_degree = 4;
  const real_t omega2 = 0.05;
  H1_FECollection fec(2, dim);
  SpaceT fes(&mesh, &fec);
  FunctionCoefficient falling(
      [](const Vector& x) { return CoreDensity(x.Norml2()); });
  ConstantCoefficient mantle(kRhoM), none(0.0);
  Array<int> attributes({1, 2, 3});
  Array<Coefficient*> pieces;
  pieces.Append(&falling);
  pieces.Append(&mantle);
  pieces.Append(&none);
  PWCoefficient rho0(attributes, pieces);
  HydrostaticFigureOptions options;
  options.max_degree = max_degree;
  SurfaceHarmonics harmonics(dim, max_degree);
  for (int l = 2; l <= max_degree; l += 2) {
    options.harmonics.push_back(harmonics.Index(l, 0));
  }
  options.radial_degree = 3;
  options.uniform_layers = {0, 1};
  HydrostaticFigure figure(fes, rho0, {0.0, kRc, 1.0},
                           Array<int>({0, 1, -1}), r_outer, 1.0, options);
  figure.SetAppliedPotential([omega2](const Vector& x) {
    return -0.5 * omega2 * (x(0) * x(0) + x(1) * x(1));
  });
  const bool ok = figure.Solve();
  MFEM_VERIFY(ok, "the figure");
  Result r;
  r.shape = figure.Mapping().Coefficients();
  r.iterations = figure.Report().iterations;
  r.misfit = figure.Report().misfits.back();
  Vector ex(3), ez(3);
  ex = 0.0;
  ez = 0.0;
  ex(0) = 1.0;
  ez(2) = 1.0;
  r.along_x = 1.0 + figure.Mapping().Shift(1.0, ex);
  r.along_y = 1.0 + figure.Mapping().Shift(1.0, ez);
  return r;
}

void RunTurningCase() {
  const std::string label = "turning ball";
  Mesh smesh("../data/spherical_fluid_core_buffer_3d.mesh", 1, 1);
  Vector lo, hi;
  smesh.GetBoundingBox(lo, hi);
  const real_t r_outer = hi.Normlinf();
  ParMesh pmesh(MPI_COMM_WORLD, smesh);
  const Result par =
      RunTurning<ParMesh, ParFiniteElementSpace>(pmesh, r_outer);
  const Result ser = RunTurning<Mesh, FiniteElementSpace>(smesh, r_outer);
  DenseMatrix difference(par.shape);
  difference -= ser.shape;
  Check(difference.MaxMaxNorm() / ser.shape.MaxMaxNorm(), 1e-7,
        label + ": the shape against the serial problem's");
  Check(par.misfit, 1e-8, label + ": the level misfit at the end");
  Check(par.iterations - ser.iterations, 2.5,
        label + ": the iterations against the serial problem's");
  // Flattened at the poles, by an amount of the rate's order.
  const double flattening = 1.0 - par.along_y / par.along_x;
  Check(flattening > 5e-3 && flattening < 5e-2 ? 0.0 : 1.0, 0.0,
        label + ": flattened at the poles (" + std::to_string(flattening) +
            ")");
}

}  // namespace

int main(int argc, char* argv[]) {
  Mpi::Init(argc, argv);
  Hypre::Init();
  RunCase(false);
  RunCase(true);
  RunTurningCase();
  if (Mpi::Root()) {
    std::cout << num_checks << " checks, " << num_failures << " failures\n";
  }
  return num_failures == 0 ? 0 : 1;
}
