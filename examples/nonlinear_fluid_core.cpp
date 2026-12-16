/******************************************************************************
## A body with a fluid core at finite amplitude

A mantle around a fluid core given by its pressure profile, loaded by a
mass on its surface that is not small: the static problem of
QuasiStaticSelfGravitatingProblem with SetProfileFluid, about the
equilibrium state of fluid_core_response.

1.  **The equilibrium state**, as in fluid_reference_state: the
    potential (EquilibriumPotential), the loads of the reference state
    (AssembleReferenceLoad), the mantle's minimum-deviatoric equilibrium
    stress and the datum of the fluid's pressure
    (ReferenceEquilibriumStress).

2.  **The mantle's law** is the quadratic one about that stress
    (QuadraticMaterialLaw): the geometry of finite deformation is exact,
    the material is given by the stress and the elastic tensor alone.

3.  **The fluid** has no displacement of its own. It enters by its
    pressure and density as functions of the level, on the cavity as
    the mantle's continued displacement deforms it. By default it is
    neutral: one material, whose adiabat is its pressure profile, with
    one number for the core, the shift of its levels, by which its mass
    is kept. With -ex it is stably stratified: its bulk modulus is
    above the one its density profile implies, each level is a material
    of its own, and the unknown is the change of the core's Bernoulli
    function, a polynomial in the label (-deg), by which the core's
    inventory is kept. With -top as well it is a stack of two layers,
    neutral below a level and stratified above it, as a core with a
    stratified layer under its wall: the change is then one constant on
    the neutral layer and the polynomial on the other. The equation of
    state is the one the profile and the bulk modulus give
    (HomotheticEquationOfState). The fluid's
    unknowns are unknowns of the Newton iteration, with the mantle's
    displacement and the potential.

For a ladder of loads of both signs the program tabulates the mean
radial displacement of the surface and of the core's wall in the linear
problem and in the nonlinear one, their difference over the load
squared (which tends to a constant: what is not linear is of second
order), the shift of the core's levels (for a stratified core, the
change of its Bernoulli function at its lowest label), the core's mass
or inventory against the reference's, and the Newton iterations and
tangents.

The load is a mass per unit reference area carried by the surface,
uniform plus a part of degree two about the last axis (-a2: the
harmonic of the dimension, 3 c^2 - 1 or, on a disc, 2 c^2 - 1). The
uniform load is a radial problem, which
tests/RadialNonlinearReference.hpp solves independently for a core
given by a profile.

One source serves the serial and the parallel build.

---
### Output

  nonlinear_fluid_core.csv   against the load: the surface's and the
      wall's mean radial displacement, linear and nonlinear, and the
      shift of the core's levels.

---
### Command-Line Options

Options (defaults in brackets):
  -m    mesh [../data/spherical_fluid_core_buffer_2d.mesh]: attribute 1
        the core, 2 the mantle, 3 the buffer; spherical, the mantle's
        surface of unit radius.
  -o    polynomial order [2].
  -r    uniform refinements [0].
  -rc   radius of the core [3483/6371].
  -rm, -mu, -la   the mantle's density [1] and Lame moduli [5, 5] (G = 1).
  -rw, -cw, -kw, -bw   the fluid, as in fluid_reference_state.
  -ex   the excess of the core's Bullen parameter over one [0: neutral].
  -deg  for a stratified core, the degree of the polynomial in the label
        that the change of its Bernoulli function is [5].
  -top  with -ex: the core is stratified only above the level this
        fraction of the way up its levels, and neutral below [0: all of
        it stratified].
  -l    the largest load [0.04].
  -n    the number of loads on each side of zero, each half the one
        after it [4].
  -a2   the degree-two part of the load over its uniform part [0].
  -nc   the contraction above which a kept tangent is given up for one
        made at every iteration [0.1]; 0 makes it at every iteration.
  -p / -no-p   print each Newton iteration [off].

---
### Sample runs (with mpiexec -np N in front in a parallel build)

    ./nonlinear_fluid_core
    ./nonlinear_fluid_core -a2 0.5
    ./nonlinear_fluid_core -ex 1
    ./nonlinear_fluid_core -ex 1 -top 0.7
    ./nonlinear_fluid_core -m ../data/spherical_fluid_core_buffer_3d.mesh -n 2
******************************************************************************/

#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <vector>

#include "mfem.hpp"
#include "Calidore.hpp"
#include "visualisation.hpp"

using namespace std;
using namespace mfem;
using namespace Calidore;

namespace {

#ifdef MFEM_USE_MPI
using SubMeshType = ParSubMesh;
using SpaceType = ParFiniteElementSpace;
using FormType = ParLinearForm;
using FieldType = ParGridFunction;
bool Root() { return Mpi::Root(); }
#else
using SubMeshType = SubMesh;
using SpaceType = FiniteElementSpace;
using FormType = LinearForm;
using FieldType = GridFunction;
bool Root() { return true; }
#endif

// A neutral fluid whose bulk modulus is linear in the pressure, through
// the density rho_w at the level c_w (fluid_reference_state has the
// formulae).
class AdiabatProfile : public PressureProfile {
 public:
  AdiabatProfile(real_t rho_w, real_t c_w, real_t kappa_w, real_t b)
      : rho_(rho_w), c_(c_w), kappa_(kappa_w), b_(b) {}
  // The fluid's own bulk modulus: (1 + excess) times the one its density
  // profile implies. Zero is a neutral fluid; above it the fluid is
  // stably stratified, its Bullen parameter 1 + excess. With `above`,
  // at the levels above that one only.
  void SetBullenExcess(real_t excess, real_t above = -1e300) {
    excess_ = excess;
    above_ = above;
  }
  real_t BulkModulus(real_t c) const override {
    return (c > above_ ? 1.0 + excess_ : 1.0) *
           PressureProfile::BulkModulus(c);
  }
  real_t Pressure0(real_t c) const override {
    const real_t y = Y(c);
    return y <= 0.0 ? -kappa_ / b_
                    : (kappa_ / b_) * (pow(y, b_ / (b_ - 1.0)) - 1.0);
  }
  real_t Density(real_t c) const override {
    const real_t y = Y(c);
    return y <= 0.0 ? 0.0 : rho_ * pow(y, 1.0 / (b_ - 1.0));
  }
  real_t DensityDerivative(real_t c) const override {
    const real_t y = Y(c);
    return y <= 0.0 ? 0.0
                    : -rho_ * rho_ / kappa_ * pow(y, (2.0 - b_) / (b_ - 1.0));
  }

 private:
  real_t Y(real_t c) const {
    return 1.0 - (b_ - 1.0) * rho_ * (c - c_) / kappa_;
  }
  real_t rho_, c_, kappa_, b_, excess_ = 0.0, above_ = -1e300;
};

// The harmonic of degree two about the last axis, with c the cosine
// from it: 3 c^2 - 1 on a sphere and 2 c^2 - 1 on a circle (where
// 3 c^2 - 1 has a mean of one half, and is not a harmonic).
real_t Degree2(const Vector& x) {
  const real_t c = x[x.Size() - 1] / x.Norml2();
  return x.Size() == 2 ? 2.0 * c * c - 1.0 : 3.0 * c * c - 1.0;
}

}  // namespace

int main(int argc, char* argv[]) {
#ifdef MFEM_USE_MPI
  Mpi::Init(argc, argv);
  Hypre::Init();
#endif

  const char* mesh_file = "../data/spherical_fluid_core_buffer_2d.mesh";
  int order = 2, refinements = 0, n_loads = 4;
  real_t r_core = 3483.0 / 6371.0, rho_mantle = 1.0, mu_value = 5.0,
         lambda_value = 5.0;
  real_t rho_w = 2.0, c_w = 0.0, kappa_w = 12.0, b_w = 3.5;
  real_t largest_load = 0.04, degree_two = 0.0, refresh = 0.1;
  real_t excess = 0.0, top = 0.0;
  int gamma_degree = 5;
  bool print = false;

  OptionsParser args(argc, argv);
  args.AddOption(&mesh_file, "-m", "--mesh", "Mesh file.");
  args.AddOption(&order, "-o", "--order", "Polynomial order.");
  args.AddOption(&refinements, "-r", "--refine", "Uniform refinements.");
  args.AddOption(&r_core, "-rc", "--core-radius", "Radius of the core.");
  args.AddOption(&rho_mantle, "-rm", "--mantle-density", "Mantle's density.");
  args.AddOption(&mu_value, "-mu", "--mu", "Mantle's shear modulus.");
  args.AddOption(&lambda_value, "-la", "--lambda",
                 "Mantle's first Lame modulus.");
  args.AddOption(&rho_w, "-rw", "--fluid-density",
                 "The fluid's density at the level -cw.");
  args.AddOption(&c_w, "-cw", "--fluid-level",
                 "The level of -rw and -kw (0: -7.2 in 3-D, -5.2 in 2-D).");
  args.AddOption(&kappa_w, "-kw", "--fluid-modulus",
                 "The fluid's bulk modulus at the level -cw.");
  args.AddOption(&b_w, "-bw", "--fluid-modulus-derivative",
                 "The pressure derivative of the fluid's bulk modulus.");
  args.AddOption(&excess, "-ex", "--bullen-excess",
                 "Excess of the core's Bullen parameter over one (0: a "
                 "neutral core).");
  args.AddOption(&gamma_degree, "-deg", "--gamma-degree",
                 "Degree of the polynomial in the label that the change of "
                 "a stratified core's Bernoulli function is.");
  args.AddOption(&top, "-top", "--stratified-above",
                 "With -ex: the fraction of the way up the core's levels "
                 "above which it is stratified (0: all of it).");
  args.AddOption(&largest_load, "-l", "--load", "The largest load.");
  args.AddOption(&n_loads, "-n", "--loads",
                 "Loads on each side of zero, each half the one after it.");
  args.AddOption(&degree_two, "-a2", "--degree-two",
                 "The degree-two part of the load over its uniform part.");
  args.AddOption(&refresh, "-nc", "--refresh-contraction",
                 "Contraction above which a kept tangent is given up; 0 "
                 "makes the tangent at every iteration.");
  args.AddOption(&print, "-p", "--print", "-no-p", "--no-print",
                 "Print each Newton iteration.");
  args.Parse();
  if (!args.Good()) {
    if (Root()) {
      args.PrintUsage(cout);
    }
    return 1;
  }
  if (Root()) {
    args.PrintOptions(cout);
  }

  Mesh serial_mesh(mesh_file, 1, 1);
  const int dim = serial_mesh.Dimension();
  MFEM_VERIFY(serial_mesh.attributes.Max() == 3,
              "nonlinear_fluid_core: attribute 1 the core, 2 the mantle, 3 "
              "the buffer.");
  for (int l = 0; l < refinements; l++) {
    serial_mesh.UniformRefinement();
  }
  Vector lo, hi;
  serial_mesh.GetBoundingBox(lo, hi);
  const real_t r_outer = hi.Normlinf(), G = 1.0;
  if (c_w == 0.0) {
    c_w = dim == 3 ? -7.2 : -5.2;
  }
#ifdef MFEM_USE_MPI
  auto mesh = ParMesh(MPI_COMM_WORLD, serial_mesh);
  serial_mesh.Clear();
#else
  auto& mesh = serial_mesh;
#endif
  Array<int> core({1}), mantle({2}), complement_attr({1, 3});
  auto body = SubMeshType::CreateFromDomain(mesh, mantle);
  auto complement = SubMeshType::CreateFromDomain(mesh, complement_attr);
  H1_FECollection fec(order, dim), fec_p(order - 1, dim);
  SpaceType fes_zeta(&mesh, &fec), fes_u(&body, &fec, dim),
      fes_c(&complement, &fec, dim), fes_p(&body, &fec_p);
  const int dtn_degree = dim == 2 ? 16 : 8;

  // ---- 1. The equilibrium state.
  Vector density_values(mesh.attributes.Max());
  density_values = 0.0;
  density_values(1) = rho_mantle;
  PWConstCoefficient rho_solid(density_values);
  AdiabatProfile profile(rho_w, c_w, kappa_w, b_w);
  EquilibriumPotential potential(fes_zeta, rho_solid, {{core, &profile}}, G,
                                 dtn_degree);
  Vector start(1);
  start = rho_w;
  potential.SetStartFromDensities(start);
  const bool found = potential.Solve();
  MFEM_VERIFY(found, "The equilibrium potential was not found.");
  // The equilibrium state does not read the stratification; the
  // deformation does. With -top the core is neutral below a level and
  // stratified above it: a break of the region at that level.
  ProfileRegion core_region{core, &profile, excess > 0.0 ? gamma_degree : 0};
  if (excess > 0.0 && top > 0.0) {
    const auto& levels = potential.Report().regions[0];
    const real_t level = levels.lowest_level +
                         top * (levels.highest_level - levels.lowest_level);
    profile.SetBullenExcess(excess, level);
    core_region.breaks = {level};
    if (Root()) {
      cout << "\nThe core is neutral below the level " << level
           << " and stratified above it.\n";
    }
  } else {
    profile.SetBullenExcess(excess);
  }
  auto E = NewRadialContinuation(fes_u, fes_c, core, r_core, 1.0, r_outer);
  auto reference_load = AssembleReferenceLoad(
      fes_u, fes_c, *E, potential.Potential(), G, {{core, &profile}});
  ReferenceEquilibriumStress T_star(fes_u, fes_p, reference_load);
  // From here the fluid's pressure is its profile's with the datum.
  profile.SetDatum(T_star.OptimalData()(0));
  if (Root()) {
    cout << scientific << setprecision(6)
         << "\nThe equilibrium state: the core's mass "
         << potential.Report().regions[0].mass << ", the pressure datum "
         << T_star.OptimalData()(0) << ", the mantle's stress norm "
         << T_star.StressNorm() << ".\n";
  }

  // ---- 2. The mantle's law: quadratic about the equilibrium stress.
  ConstantCoefficient lambda(lambda_value), mu(mu_value), rho_body(rho_mantle);
  IsotropicElasticTensorCoefficient Xi(dim, lambda, mu);
  QuadraticMaterialLaw law(dim, Xi, &T_star);

  // The body's boundary: attribute 1 the wall, 2 the surface. The mean
  // radial displacement of each is its flux over the flux of the unit
  // radial field (the wall's outward normal points into the core).
  Array<int> surface(body.bdr_attributes.Max()), wall(body.bdr_attributes.Max());
  surface = 0;
  wall = 0;
  surface[1] = 1;
  wall[0] = 1;
  ConstantCoefficient one(1.0);
  FormType flux_surface(&fes_u), flux_wall(&fes_u);
  flux_surface.AddBoundaryIntegrator(new VectorBoundaryFluxLFIntegrator(one),
                                     surface);
  flux_wall.AddBoundaryIntegrator(new VectorBoundaryFluxLFIntegrator(one),
                                  wall);
  flux_surface.Assemble();
  flux_wall.Assemble();
  FieldType radial(&fes_u);
  VectorFunctionCoefficient radial_c(dim, [](const Vector& x, Vector& v) {
    v = x;
    v /= x.Norml2();
  });
  radial.ProjectCoefficient(radial_c);
  const real_t area_surface = flux_surface(radial),
               area_wall = flux_wall(radial);
  auto mean_surface = [&](GridFunction& u) {
    return flux_surface(static_cast<FieldType&>(u)) / area_surface;
  };
  auto mean_wall = [&](GridFunction& u) {
    return flux_wall(static_cast<FieldType&>(u)) / area_wall;
  };

  // ---- 3. The loads.
  auto make = [&](Coefficient& sigma) {
    auto p = make_unique<QuasiStaticSelfGravitatingProblem>(
        &fes_u, &fes_zeta, &fes_c, *E, law, rho_body, G, dtn_degree);
    p->SetProfileFluid({core_region}, potential.Potential());
    p->SetSurfaceLoad(sigma, surface);
    return p;
  };

  examples::CsvTable table(
      "nonlinear_fluid_core.csv",
      {"load", "surface_linear", "surface_nonlinear", "wall_linear",
       "wall_nonlinear", "level_shift"});
  table.Meta("title", string("A body with a fluid core under a surface mass "
                             "at finite amplitude (") +
                          (dim == 2 ? "disc" : "ball") + ")")
      .Meta("x", "load")
      .Meta("xlabel", "surface mass per unit reference area")
      .Meta("y", "surface_linear,surface_nonlinear,wall_linear,wall_nonlinear")
      .Meta("ylabel", "mean radial displacement");

  if (Root()) {
    cout << "\n       load   surface: linear    nonlinear  diff / load^2"
            "   wall: linear    nonlinear   level shift  kept to"
            "  iterations  tangents\n";
  }
  for (int i = -n_loads; i <= n_loads; i++) {
    if (i == 0) {
      continue;
    }
    const int k = n_loads - abs(i);
    const real_t load = (i < 0 ? -1.0 : 1.0) * largest_load / (1 << k);
    FunctionCoefficient sigma([load, degree_two](const Vector& x) {
      return load * (1.0 + degree_two * Degree2(x));
    });

    // One iteration from the reference is the linear problem.
    auto linear = make(sigma);
    linear->Options().max_iterations = 1;
    linear->Solve();

    auto problem = make(sigma);
    problem->Options().refresh_contraction = refresh;
    problem->Options().print = print;
    const bool converged = problem->Solve();

    const real_t s_linear = mean_surface(linear->Displacement()),
                 s = mean_surface(problem->Displacement()),
                 w_linear = mean_wall(linear->Displacement()),
                 w = mean_wall(problem->Displacement());
    const real_t shift = problem->LevelShifts()(0);
    // The core's mass at the solution against the reference's.
    Vector r_u, r_zeta, r_gamma;
    problem->Residual(r_u, r_zeta, r_gamma);
    const real_t mass_error =
        r_gamma.Normlinf() / problem->FluidMasses().Normlinf();
    table.Row({load, s_linear, s, w_linear, w, shift});
    if (Root()) {
      cout << scientific << setprecision(4) << setw(11) << load << setw(18)
           << s_linear << setw(13) << s << setw(15)
           << (s - s_linear) / (load * load) << setw(15) << w_linear
           << setw(13) << w << setw(14) << shift << setw(10) << setprecision(1)
           << mass_error << setw(12) << problem->Iterations() << setw(10)
           << problem->TangentAssemblies()
           << (converged ? "" : "   not converged") << "\n";
    }
  }
  return 0;
}
