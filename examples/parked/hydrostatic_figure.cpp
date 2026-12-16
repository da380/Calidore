/******************************************************************************
## The hydrostatic figure of a rotating Earth-like body

A body treated as a fluid throughout, rotating steadily: the shape in
which every surface of constant density is a level surface of the
geopotential. The reference is a ball whose density is a function of
the radius, the body its image under a radial mapping, and the mapping
is found by level matching (HydrostaticFigure): a solve of the
gravitational potential on the mapped body, each point moved along the
radius to its sphere's mean level, each sphere's volume restored, and
again, accelerated.

The model. The cores have PREM's polynomials: an inner core
13.0885 - 8.8381 x^2 and an outer core 12.5815 - 1.2638 x - 3.6426 x^2
- 5.5281 x^3 (x the radius over the Earth's, densities in g/cm^3; G = 1
and unit radius, so only ratios matter). The mesh has no interfaces in
the mantle, so the mantle is not PREM's, with its jumps, but a density
linear in the radius whose two coefficients give the whole body PREM's
mass and PREM's moment of inertia: what the figure responds to, to
first order.

The rate is given as m = Omega^2 R^3 / G M, the ratio of the centrifugal
acceleration at the equator to gravity: 1/288.9 for the Earth.

What is printed: the flattening f = 1 - c / a of the surface, of the
core's boundary and of the inner core's, and for comparison the
Darwin-Radau estimate of the surface's from the model's moment of
inertia, f = (5 m / 2) / (1 + (25 / 4) (1 - (3 / 2) C / M R^2)^2),
which is good to a part in a few hundred for the Earth. The flattening
grows as the rate at first; -m0 with a larger value shows the departure.

One source serves the serial and the parallel build.

---
### Output

  hydrostatic_figure.csv   at each radial node of the shape: the
      reference radius, the density, the level, the gravity, the
      flattening, and the shape's coefficients (zonal, of even degree).

---
### Command-Line Options

Options (defaults in brackets):
  -m    mesh [../data/earth_innercore_3d.msh]: a ball in three
        dimensions with a buffer; four attributes (inner core, outer
        core, mantle, buffer) or three (core, mantle, buffer).
  -o    polynomial order of the potential [3: on the canned mesh order 2
        leaves the surface's flattening 1 per cent off].
  -r    uniform refinements [0].
  -ri, -rc   radii of the inner core and of the core [1230/6371,
        3483/6371].
  -m0   the rate, as m [1/288.9].
  -lmax the highest degree of the shape's harmonics, even [4].
  -q    the degree of the shape's polynomials in the radius on each
        layer [4].
  -ic   match the levels inside the inner core as well [off: its
        density changes by 3 per cent across it and the canned mesh has
        two elements there, so only its boundary is matched].
******************************************************************************/

#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>

#include "mfem.hpp"
#include "Calidore.hpp"

using namespace std;
using namespace mfem;
using namespace Calidore;

namespace {

#ifdef MFEM_USE_MPI
using MeshType = ParMesh;
using SpaceType = ParFiniteElementSpace;
bool Root() { return Mpi::Root(); }
#else
using MeshType = Mesh;
using SpaceType = FiniteElementSpace;
bool Root() { return true; }
#endif

const real_t kEarth = 6371.0;

// PREM's density, g/cm^3, at the radius x (over the Earth's): the
// polynomial of each of its thirteen layers.
real_t PremDensity(real_t x) {
  struct Layer {
    real_t top;  // km
    real_t c[4];
  };
  static const Layer layers[] = {
      {1221.5, {13.0885, 0.0, -8.8381, 0.0}},
      {3480.0, {12.5815, -1.2638, -3.6426, -5.5281}},
      {5701.0, {7.9565, -6.4761, 5.5283, -3.0807}},
      {5771.0, {5.3197, -1.4836, 0.0, 0.0}},
      {5971.0, {11.2494, -8.0298, 0.0, 0.0}},
      {6151.0, {7.1089, -3.8045, 0.0, 0.0}},
      {6346.6, {2.6910, 0.6924, 0.0, 0.0}},
      {6356.0, {2.900, 0.0, 0.0, 0.0}},
      {6368.0, {2.600, 0.0, 0.0, 0.0}},
      {6371.0, {1.020, 0.0, 0.0, 0.0}}};
  for (const auto& layer : layers) {
    if (x * kEarth <= layer.top) {
      return layer.c[0] + x * (layer.c[1] + x * (layer.c[2] + x * layer.c[3]));
    }
  }
  return 0.0;
}

// int_lo^hi f(x) x^power dx, by Simpson's rule on many intervals (the
// integrands have jumps: the intervals are fine, not the rule high).
template <typename F>
real_t Moment(F&& f, real_t lo, real_t hi, int power) {
  const int n = 20000;
  real_t sum = 0.0;
  const real_t h = (hi - lo) / n;
  for (int i = 0; i < n; i++) {
    const real_t a = lo + i * h, m = a + 0.5 * h, b = a + h;
    sum += h / 6.0 *
           (f(a) * pow(a, power) + 4.0 * f(m) * pow(m, power) +
            f(b) * pow(b, power));
  }
  return sum;
}

}  // namespace

int main(int argc, char* argv[]) {
#ifdef MFEM_USE_MPI
  Mpi::Init(argc, argv);
  Hypre::Init();
#endif
  const char* mesh_file = "../data/earth_innercore_3d.msh";
  int order = 3, refinements = 0, lmax = 4, radial_degree = 4;
  real_t r_inner = 1230.0 / kEarth, r_core = 3483.0 / kEarth;
  real_t m0 = 1.0 / 288.9;
  bool match_inner_core = false;
  OptionsParser args(argc, argv);
  args.AddOption(&mesh_file, "-m", "--mesh", "Mesh file.");
  args.AddOption(&order, "-o", "--order", "Order of the potential.");
  args.AddOption(&refinements, "-r", "--refine", "Uniform refinements.");
  args.AddOption(&r_inner, "-ri", "--inner-core", "Radius of the inner core.");
  args.AddOption(&r_core, "-rc", "--core", "Radius of the core.");
  args.AddOption(&m0, "-m0", "--rate", "Omega^2 R^3 / G M.");
  args.AddOption(&lmax, "-lmax", "--max-degree", "Degree of the shape.");
  args.AddOption(&radial_degree, "-q", "--radial-degree",
                 "Degree of the shape in the radius on each layer.");
  args.AddOption(&match_inner_core, "-ic", "--match-inner-core", "-no-ic",
                 "--no-match-inner-core",
                 "Match the levels inside the inner core.");
  args.Parse();
  if (!args.Good()) {
    if (Root()) {
      args.PrintUsage(cout);
    }
    return 1;
  }

  Mesh serial(mesh_file, 1, 1);
  MFEM_VERIFY(serial.SpaceDimension() == 3,
              "The figure of a rotating body wants three dimensions: a "
              "rotating disc stays round.");
  for (int l = 0; l < refinements; l++) {
    serial.UniformRefinement();
  }
  const int attributes = serial.attributes.Max();
  MFEM_VERIFY(attributes == 3 || attributes == 4,
              "A mesh of three or four attributes.");
  const bool inner_core = attributes == 4;
  Vector lo, hi;
  serial.GetBoundingBox(lo, hi);
  const real_t r_outer = hi.Normlinf();
#ifdef MFEM_USE_MPI
  MeshType mesh(MPI_COMM_WORLD, serial);
#else
  MeshType& mesh = serial;
#endif

  // The mantle: linear in the radius, with the coefficients that give
  // the body PREM's mass and moment of inertia, the cores as they are
  // here. With moments I_n = int rho x^n dx over the mantle,
  // a (1 - c^3)/3 + b (1 - c^4)/4 = I_2 and a (1 - c^5)/5 + b (1 - c^6)/6
  // = I_4.
  const auto core_density = [&](real_t x) {
    return inner_core && x <= r_inner
               ? 13.0885 - 8.8381 * x * x
               : 12.5815 + x * (-1.2638 + x * (-3.6426 - 5.5281 * x));
  };
  const real_t prem_2 = Moment(PremDensity, 0.0, 1.0, 2),
               prem_4 = Moment(PremDensity, 0.0, 1.0, 4);
  const real_t want_2 = prem_2 - Moment(core_density, 0.0, r_core, 2),
               want_4 = prem_4 - Moment(core_density, 0.0, r_core, 4);
  const real_t c = r_core;
  const real_t a11 = (1 - pow(c, 3)) / 3, a12 = (1 - pow(c, 4)) / 4,
               a21 = (1 - pow(c, 5)) / 5, a22 = (1 - pow(c, 6)) / 6;
  const real_t det = a11 * a22 - a12 * a21;
  const real_t mantle_a = (want_2 * a22 - a12 * want_4) / det,
               mantle_b = (a11 * want_4 - a21 * want_2) / det;
  const auto density = [&](real_t x) {
    return x <= r_core ? core_density(x) : mantle_a + mantle_b * x;
  };
  // Mass 4 pi I_2, moment of inertia (8 pi / 3) I_4, unit radius.
  const real_t mass = 4.0 * M_PI * prem_2;
  const real_t inertia = 8.0 * M_PI / 3.0 * prem_4 / mass;
  const real_t G = 1.0, omega2 = m0 * G * mass;
  const real_t radau = 2.5 * m0 / (1.0 + 6.25 * pow(1.0 - 1.5 * inertia, 2));

  // The density on the reference, by attribute.
  FunctionCoefficient body([&](const Vector& x) {
    return core_density(x.Norml2());
  });
  FunctionCoefficient mantle([&](const Vector& x) {
    return mantle_a + mantle_b * x.Norml2();
  });
  ConstantCoefficient none(0.0);
  Array<int> attribute_list(attributes);
  Array<Coefficient*> pieces(attributes);
  Array<int> layer_of_attribute(attributes);
  for (int i = 0; i < attributes; i++) {
    attribute_list[i] = i + 1;
    pieces[i] = i + 1 == attributes ? static_cast<Coefficient*>(&none)
                                    : (i + 2 == attributes ? &mantle : &body);
    layer_of_attribute[i] = i + 1 == attributes ? -1 : i;
  }
  PWCoefficient rho0(attribute_list, pieces);
  std::vector<real_t> boundaries{0.0};
  if (inner_core) {
    boundaries.push_back(r_inner);
  }
  boundaries.push_back(r_core);
  boundaries.push_back(1.0);

  H1_FECollection fec(order, 3);
  SpaceType fes(&mesh, &fec);
  HydrostaticFigureOptions options;
  options.max_degree = lmax;
  SurfaceHarmonics harmonics(3, lmax);
  for (int l = 2; l <= lmax; l += 2) {
    options.harmonics.push_back(harmonics.Index(l, 0));
  }
  options.radial_degree = radial_degree;
  if (inner_core && !match_inner_core) {
    options.uniform_layers = {1, 0, 0};
  }
  options.print_level = 1;
  HydrostaticFigure figure(fes, rho0, boundaries, layer_of_attribute, r_outer,
                           G, options);
  figure.SetAppliedPotential([omega2](const Vector& x) {
    return -0.5 * omega2 * (x(0) * x(0) + x(1) * x(1));
  });
  if (Root()) {
    cout << "The model: mean density " << 3.0 * prem_2
         << " g/cm^3, C / M R^2 = " << inertia << "; the mantle "
         << mantle_a << " + " << mantle_b << " x; m = " << m0
         << " (1/" << 1.0 / m0 << ")\n";
  }
  const bool converged = figure.Solve();

  // The flattening of each reference sphere's image.
  RadialHarmonicMapping& map = figure.Mapping();
  Vector pole(3), equator(3);
  pole = 0.0;
  equator = 0.0;
  pole(2) = 1.0;
  equator(0) = 1.0;
  const auto flattening = [&](real_t r) {
    const real_t polar = r + map.Shift(r, pole),
                 equatorial = r + map.Shift(r, equator);
    return 1.0 - polar / equatorial;
  };
  if (Root()) {
    const auto& report = figure.Report();
    cout << (converged ? "Converged" : "NOT converged") << " in "
         << report.iterations << " iterations; the level misfit "
         << report.misfits.front() << " at first, " << report.misfits.back()
         << " at the end (as a height over the radius).\n\n"
         << "Flattening 1 - c / a:\n"
         << "  the surface           1/" << 1.0 / flattening(1.0) << "\n"
         << "  the core's boundary   1/" << 1.0 / flattening(r_core) << "\n";
    if (inner_core) {
      cout << "  the inner core's      1/" << 1.0 / flattening(r_inner)
           << "\n";
    }
    cout << "  Darwin-Radau, surface 1/" << 1.0 / radau << "\n"
         << "  the surface's over m  " << flattening(1.0) / m0 << "\n";

    ofstream csv("hydrostatic_figure.csv");
    csv << setprecision(12) << "radius,density,level,gravity,flattening";
    const auto& active = map.Active();
    for (size_t a = 1; a < active.size(); a++) {
      csv << ",c_degree_" << map.Harmonics().Degree(active[a]);
    }
    csv << "\n";
    const auto& nodes = map.Nodes();
    for (size_t j = 0; j < nodes.size(); j++) {
      const real_t r = nodes[j];
      csv << r << "," << density(r) << "," << figure.Levels()(j) << ","
          << figure.Gravity()(j) << "," << (j == 0 ? 0.0 : flattening(r));
      for (size_t a = 1; a < active.size(); a++) {
        csv << "," << map.Coefficients()(static_cast<int>(j),
                                         static_cast<int>(a));
      }
      csv << "\n";
    }
    cout << "\nWrote hydrostatic_figure.csv\n";
  }
  return converged ? 0 : 1;
}
