/******************************************************************************
## The reference state of a rotating Earth-like body

What a deformation problem starts from, made whole: the figure of an
Earth-like body turning at the Earth's rate, its potential, and the
stress that holds its mantle.

The body (earth_like_model.hpp) has two layers in closed form: a fluid
core to the centre with PREM's density of the outer core, and a mantle
whose density is linear in the radius and gives the body the Earth's
mean density and moment of inertia. The units are the Earth's radius, a
density of 5000 kg/m^3 and the time that makes G one.

The steps (earth_like_reference.hpp), each handing its result to the
next:

1. The figure of hydrostatic equilibrium, the body taken as a fluid
   throughout (HydrostaticFigure): a mapping of the spherical mesh.
2. On the figure, the potential of the mantle as a solid and the core as
   a fluid given by its profile, the density against the level it lies
   on (EquilibriumPotential). It is the figure's potential again.
3. The continuation of a displacement over the core and the buffer, the
   load of the reference on the mantle, and the mantle's equilibrium
   stress (ReferenceEquilibriumStress). On a hydrostatic figure the
   stress is a pressure, to the mesh's error.
4. The general class of deformation set up on these, with the rate of
   rotation an unknown (QuasiStaticSelfGravitatingProblem, SetRotation):
   its measure of how far the reference is from equilibrium, and of how
   far its axis is from a principal axis of its inertia.

The program checks itself and returns 1 if a check fails:

- the flattening of the surface and of the core's boundary against
  Clairaut's equation, the theory to first order in the rate, which the
  figure should meet to about a thousandth (the second order) on a fine
  mesh;
- the potential of step 2 against the figure's;
- the deviator of the mantle's stress on the figure, over its pressure;
- the reference's imbalance and its axis.

One source serves the serial and the parallel build.

---
### Command-Line Options

Options (defaults in brackets):
  -m    mesh [../data/earth_fluidcore_3d.msh]: a ball in three dimensions
        with three attributes, the core, the mantle and a buffer.
  -o    polynomial order [2].
  -r    uniform refinements [0].
  -lmax the highest degree of the figure's harmonics, even [4].
  -q    the degree of the figure's polynomials in the radius on each
        layer [4].
******************************************************************************/

#include <cmath>
#include <iostream>

#include "Calidore.hpp"
#include "earth_like_reference.hpp"
#include "mfem.hpp"

using namespace std;
using namespace mfem;
using namespace Calidore;

int main(int argc, char* argv[]) {
#ifdef MFEM_USE_MPI
  Mpi::Init(argc, argv);
  Hypre::Init();
#endif
  const char* mesh_file = "../data/earth_fluidcore_3d.msh";
  earth_like::ReferenceOptions options;
  OptionsParser args(argc, argv);
  args.AddOption(&mesh_file, "-m", "--mesh", "Mesh file.");
  args.AddOption(&options.order, "-o", "--order", "Polynomial order.");
  args.AddOption(&options.refinements, "-r", "--refine",
                 "Uniform refinements.");
  args.AddOption(&options.max_degree, "-lmax", "--max-degree",
                 "Degree of the figure's harmonics.");
  args.AddOption(&options.radial_degree, "-q", "--radial-degree",
                 "Degree of the figure in the radius on each layer.");
  args.Parse();
  const bool root = earth_like::Root();
  if (!args.Good()) {
    if (root) {
      args.PrintUsage(cout);
    }
    return 1;
  }

  earth_like::Reference reference(mesh_file, options);
  const earth_like::Model& model = reference.model;
  const real_t rc = model.core_radius;

  int failures = 0;
  const auto check = [&](bool ok, const char* what) {
    if (!ok) {
      failures++;
      if (root) {
        cout << "  FAILED: " << what << "\n";
      }
    }
  };

  if (root) {
    cout << "The body: mean density "
         << 3.0 * model.Mass() / (4.0 * M_PI) * model.units.density
         << " kg/m^3; the mantle " << model.mantle_a << " + " << model.mantle_b
         << " x; Omega^2 = " << model.Omega2() << ", m = 1/"
         << 1.0 / model.RotationNumber() << "\nThe mesh: "
         << reference.elements << " elements, "
         << reference.mantle_elements << " of them the mantle's; order "
         << options.order << "; unknowns of the potential "
         << reference.potential_unknowns << ", of the displacement "
         << reference.displacement_unknowns << "\n\n";
  }

  // 1. The figure.
  const auto clairaut = model.ClairautFlattening({1.0, rc});
  const real_t f_surface = reference.Flattening(1.0),
               f_core = reference.Flattening(rc);
  if (root) {
    const auto& report = reference.figure->Report();
    cout << "1. The figure: " << report.iterations << " sweeps, "
         << reference.figure_seconds << " s; the levels' misfit "
         << report.misfits.front() << " at first, " << report.misfits.back()
         << " at the end (a height over the radius)\n"
         << "   flattening of the surface         1/" << 1.0 / f_surface
         << "   (Clairaut's 1/" << 1.0 / clairaut[0] << ", off by "
         << f_surface / clairaut[0] - 1.0 << ")\n"
         << "   flattening of the core's boundary 1/" << 1.0 / f_core
         << "   (Clairaut's 1/" << 1.0 / clairaut[1] << ", off by "
         << f_core / clairaut[1] - 1.0 << ")\n";
  }
  check(reference.figure_found, "the figure was not found");
  check(abs(f_surface / clairaut[0] - 1.0) < 2e-2,
        "the surface's flattening against Clairaut's");
  check(abs(f_core / clairaut[1] - 1.0) < 3e-2,
        "the core's flattening against Clairaut's");

  // 2. The potential.
  const real_t apart = reference.PotentialAgainstTheFigures();
  if (root) {
    cout << "2. The potential of the solid mantle and the profile's core: "
         << reference.potential_seconds << " s; against the figure's " << apart
         << "\n";
  }
  check(reference.potential_found, "the potential was not found");
  check(apart < 1e-4, "the potential against the figure's");

  // 3. The stress.
  real_t pressure, deviator;
  reference.StressOnTheFigure(pressure, deviator);
  if (root) {
    cout << "3. The mantle's stress: " << reference.stress_seconds
         << " s; on the figure its pressure (rms) " << pressure << " ("
         << pressure * model.units.Pressure() / 1e9
         << " GPa), its deviator over the pressure " << deviator / pressure
         << "; the pressure at the centre "
         << reference.stress->OptimalData()(0) * model.units.Pressure() / 1e9
         << " GPa\n";
  }
  check(deviator < 2e-2 * pressure, "the deviator of the mantle's stress");

  // 4. The general class on the reference, the rate an unknown.
  FunctionCoefficient lambda(
      [&](const Vector& x) { return model.Lambda(x.Norml2()); });
  FunctionCoefficient mu([&](const Vector& x) { return model.Mu(x.Norml2()); });
  IsotropicElasticTensorCoefficient moduli(reference.dim, lambda, mu);
  QuadraticMaterialLaw law(reference.dim, moduli, reference.cauchy.get());
  const double begun = earth_like::Seconds();
  QuasiStaticSelfGravitatingProblem problem(
      reference.fes_u.get(), reference.fes_zeta.get(), reference.fes_c.get(),
      *reference.continuation, law, *reference.mantle_mesh, reference.G,
      options.dtn_degree, &reference.Map());
  problem.SetRotation(reference.omega);
  problem.SetProfileFluid({{reference.core, reference.profile.get()}},
                          reference.potential->Potential());
  const real_t imbalance = problem.ReferenceImbalance();
  const real_t tilt = problem.ReferenceAxisTilt();
  const real_t polar =
      problem.AngularMomentum() / (reference.omega(2) * model.Mass());
  if (root) {
    cout << "4. The general class on it: " << earth_like::Seconds() - begun
         << " s; the reference's imbalance " << imbalance
         << "; its axis off a principal one by " << tilt
         << " rad; C / M R^2 = " << polar << " (the model's as a sphere "
         << model.inertia << ")\n";
  }
  check(imbalance < 1e-4, "the reference's imbalance");
  check(tilt < 1e-3, "the reference's axis");
  check(polar > model.inertia && polar < 1.01 * model.inertia,
        "the polar moment of inertia");
  if (root) {
    cout << (failures == 0 ? "\nAll checks passed.\n" : "\nChecks FAILED.\n");
  }
  return failures == 0 ? 0 : 1;
}
