/******************************************************************************
## The response to a load of a body with a fluid core, about its equilibrium

A mantle around a fluid core given by its pressure profile, taken from
its density and shape to the response to a surface load:

1.  **The equilibrium state**, as in fluid_reference_state: the
    potential (EquilibriumPotential), the loads of the reference state
    (AssembleReferenceLoad) with the mantle's displacement continued
    through the core and the buffer (NewRadialContinuation), the
    mantle's minimum-deviatoric equilibrium stress and the datum of the
    fluid's pressure (ReferenceEquilibriumStress).

2.  **The linear response** (LinearQuasiStaticReferentialSelfGravitatingProblem
    with SetProfileFluid). The fluid has no displacement of its own. It
    enters through its pressure and density as functions of the level,
    with the mantle's displacement continued into it, and one number
    for the core: the shift of its levels by which its mass is kept.
    The pressure's follower load on the wall, the wall's buoyancy and
    the fluid's source of gravity are not coded: they are the second
    derivatives of one term of the energy.

3.  **The equilibrium stress is not unique.** A self-equilibrated stress
    (SelfEquilibratedStress), here made from a lateral compression of a
    lid under the surface, is added in a range of amplitudes, and the
    response tabulated against it: the same density, shape and fluid,
    another stress in the mantle.

One source serves the serial and the parallel build.

---
### Output

  fluid_core_response.csv   against the amplitude of the
      self-equilibrated stress, relative to the response with the
      minimum-deviatoric stress alone: the mean and the degree-2 part of
      the radial displacement of the surface and of the core's wall, and
      the shift of the core's levels.
  fluid_core_response_map.csv   (two dimensions) the body with its
      displacement under the load, for plot_field_map.py --exaggerate.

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
  -lid  thickness of the lid of the self-equilibrated stress [0.25].
  -amax, -na   its largest amplitude, as its largest deviatoric stress
        [1], and the number of amplitudes on each side of zero [4].
  -s    size of the load [0.02].
  -ns   the number of stratifications of the core, from an excess of the
        Bullen parameter of 1e-3 to 1, at which the response is tabulated
        (fluid_core_response_stratification.csv) [0: none].
  -deg  the degree of the polynomial in the level that the change of a
        stratified core's Bernoulli function is [5].
******************************************************************************/

#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <vector>

#include "mfem.hpp"
#include "Calidore.hpp"
#include "field_map.hpp"
#include "visualisation.hpp"

using namespace std;
using namespace mfem;
using namespace Calidore;

namespace {

#ifdef MFEM_USE_MPI
using MeshType = ParMesh;
using SubMeshType = ParSubMesh;
using SpaceType = ParFiniteElementSpace;
using FormType = ParLinearForm;
using FieldType = ParGridFunction;
bool Root() { return Mpi::Root(); }
#else
using MeshType = Mesh;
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
  // stably stratified, its Bullen parameter 1 + excess.
  void SetBullenExcess(real_t excess) { excess_ = excess; }
  real_t BulkModulus(real_t c) const override {
    return (1.0 + excess_) * PressureProfile::BulkModulus(c);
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
  real_t rho_, c_, kappa_, b_, excess_ = 0.0;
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
  int order = 2, refinements = 0, amplitudes = 4;
  real_t r_core = 3483.0 / 6371.0, rho_mantle = 1.0, mu_value = 5.0,
         lambda_value = 5.0;
  real_t rho_w = 2.0, c_w = 0.0, kappa_w = 12.0, b_w = 3.5;
  real_t lid = 0.25, alpha_max = 1.0, load_size = 0.02;
  int stratifications = 0, gamma_degree = 5;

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
  args.AddOption(&lid, "-lid", "--lid", "Thickness of the lid.");
  args.AddOption(&alpha_max, "-amax", "--largest-amplitude",
                 "Largest amplitude of the self-equilibrated stress.");
  args.AddOption(&amplitudes, "-na", "--amplitudes",
                 "Amplitudes on each side of zero.");
  args.AddOption(&load_size, "-s", "--load", "Size of the load.");
  args.AddOption(&stratifications, "-ns", "--stratifications",
                 "Stratifications of the core to tabulate the response "
                 "against (0: none).");
  args.AddOption(&gamma_degree, "-deg", "--gamma-degree",
                 "Degree of the polynomial in the level that the change of "
                 "a stratified core's Bernoulli function is.");
  args.Parse();
  if (!args.Good()) {
    if (Root()) {
      args.PrintUsage(cout);
    }
    return 1;
  }
  if (Root()) {
    args.PrintOptions(cout);
    cout << setprecision(6) << scientific;
  }

  Mesh serial_mesh(mesh_file, 1, 1);
  const int dim = serial_mesh.Dimension();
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
  MFEM_VERIFY(found, "The reference potential was not found.");
  auto E = NewRadialContinuation(fes_u, fes_c, core, r_core, 1.0, r_outer);
  auto load = AssembleReferenceLoad(fes_u, fes_c, *E, potential.Potential(), G,
                                    {{core, &profile}});
  ReferenceEquilibriumStress T_star(fes_u, fes_p, load);
  // From here the fluid's pressure is its profile's with the datum.
  profile.SetDatum(T_star.OptimalData()(0));
  if (Root()) {
    cout << "\nThe equilibrium state: the core's mass "
         << potential.Report().regions[0].mass << ", the pressure datum "
         << T_star.OptimalData()(0) << ", the mantle's stress norm "
         << T_star.StressNorm() << ".\n";
  }

  // ---- 3 (made first). A self-equilibrated stress from a compressed lid.
  MatrixFunctionCoefficient lid_stress(
      dim, [&](const Vector& x, DenseMatrix& S) {
        const real_t r = x.Norml2();
        const real_t t = (r - (1.0 - lid)) / lid;
        const real_t w = t > 0.0 ? t * t * (3.0 - 2.0 * t) : 0.0;
        S.SetSize(dim);
        for (int i = 0; i < dim; i++) {
          for (int k = 0; k < dim; k++) {
            S(i, k) = -w * ((i == k ? 1.0 : 0.0) - x(i) * x(k) / (r * r));
          }
        }
      });
  SelfEquilibratedStress T0(fes_u, fes_p, lid_stress, nullptr,
                            &T_star.Solver());
  real_t largest = 0.0;
  {
    DenseMatrix T;
    for (int e = 0; e < body.GetNE(); e++) {
      auto* Tr = body.GetElementTransformation(e);
      const auto& rule = IntRules.Get(Tr->GetGeometryType(), 4);
      for (int q = 0; q < rule.GetNPoints(); q++) {
        const auto& ip = rule.IntPoint(q);
        Tr->SetIntPoint(&ip);
        T0.Eval(T, *Tr, ip);
        const real_t mean = T.Trace() / dim;
        real_t dev2 = 0.0;
        for (int i = 0; i < dim; i++) {
          for (int k = 0; k < dim; k++) {
            const real_t d = T(i, k) - (i == k ? mean : 0.0);
            dev2 += d * d;
          }
        }
        largest = max(largest, sqrt(dev2));
      }
    }
#ifdef MFEM_USE_MPI
    MPI_Allreduce(MPI_IN_PLACE, &largest, 1, MPITypeMap<real_t>::mpi_type,
                  MPI_MAX, MPI_COMM_WORLD);
#endif
  }

  // ---- 2. The linear response, for each amplitude.
  ConstantCoefficient lambda(lambda_value), mu(mu_value), rho_body(rho_mantle);
  IsotropicElasticTensorCoefficient Xi(dim, lambda, mu);
  IdentityDiffeomorphism identity(dim);
  GridFunctionCoefficient zeta0_c(&potential.Potential());
  FunctionCoefficient sigma([&](const Vector& x) {
    return load_size * (1.0 + 0.5 * Degree2(x));
  });
  // The body's boundary: attribute 1 the wall, 2 the surface.
  Array<int> surface(body.bdr_attributes.Max()), wall(body.bdr_attributes.Max());
  surface = 0;
  wall = 0;
  surface[1] = 1;
  wall[0] = 1;
  ConstantCoefficient one(1.0), minus_one(-1.0);
  FunctionCoefficient Y(Degree2);
  ProductCoefficient minus_Y(-1.0, Y);
  // The radial displacement of the wall is against the body's outward
  // normal there, which points into the core.
  FormType forms[4] = {FormType(&fes_u), FormType(&fes_u), FormType(&fes_u),
                       FormType(&fes_u)};
  forms[0].AddBoundaryIntegrator(new VectorBoundaryFluxLFIntegrator(one),
                                 surface);
  forms[1].AddBoundaryIntegrator(new VectorBoundaryFluxLFIntegrator(Y),
                                 surface);
  forms[2].AddBoundaryIntegrator(new VectorBoundaryFluxLFIntegrator(minus_one),
                                 wall);
  forms[3].AddBoundaryIntegrator(new VectorBoundaryFluxLFIntegrator(minus_Y),
                                 wall);
  for (auto& form : forms) {
    form.Assemble();
  }

  int core_degree = 0;
  auto respond = [&](real_t alpha, real_t out[5], FieldType* keep = nullptr) {
    MatrixSumCoefficient T(T_star, T0, 1.0, alpha / largest);
    ReferentialElasticRheology rheology(dim, Xi, T, identity);
    LinearQuasiStaticReferentialSelfGravitatingProblem problem(
        &fes_u, &fes_zeta, rheology, rho_body, G, dtn_degree, &zeta0_c);
    problem.SetProfileFluid(fes_c, *E,
                            {ProfileRegion{core, &profile, core_degree}});
    problem.SetSurfaceLoad(sigma, surface);
    problem.SetRelTol(1e-10);
    problem.AssembleForce(0.0);
    const bool ok = problem.Solve();
    if (!ok && Root()) {
      cout << "  (the solve at alpha = " << alpha << " did not converge)\n";
    }
    const auto& u = static_cast<const FieldType&>(problem.Displacement());
    for (int k = 0; k < 4; k++) {
      out[k] = forms[k](u);
    }
    out[4] = problem.ProfileFluidShifts()(0);
    if (keep) {
      *keep = u;
    }
  };

  real_t reference[5];
  FieldType u_reference(&fes_u);
  respond(0.0, reference, &u_reference);
  if (Root()) {
    cout << "\nThe response with the minimum-deviatoric stress: surface "
         << "mean " << reference[0] << ", degree 2 " << reference[1]
         << "; wall mean " << reference[2] << ", degree 2 " << reference[3]
         << "; shift of the core's levels " << reference[4] << ".\n";
  }
  // A picture of the response (two dimensions): the mantle with its
  // displacement, and the core with the continuation of it, which is
  // the shape of the cavity the fluid fills.
  if (dim == 2) {
    FieldType U(&fes_c);
    {
      Vector u_true, U_true(fes_c.GetTrueVSize());
      u_reference.GetTrueDofs(u_true);
      E->Mult(u_true, U_true);
      U.SetFromTrueDofs(U_true);
    }
    auto density_c = potential.DensityCoefficient();
    examples::FieldMap map("fluid_core_response_map.csv",
                           {"radial_displacement", "density"});
    Vector x(dim), d(dim);
    Array<int> all;
    map.Add(
        body, all,
        [&](ElementTransformation& T, const IntegrationPoint& ip, Vector& v) {
          T.Transform(ip, x);
          u_reference.GetVectorValue(T, ip, d);
          v(0) = (d * x) / x.Norml2();
          v(1) = rho_mantle;
        },
        [&](ElementTransformation& T, const IntegrationPoint& ip, Vector& u) {
          u_reference.GetVectorValue(T, ip, u);
        });
    // The core's density is read from the ball's potential at the same
    // point: by the profile at the level of the complement's own copy.
    FieldType zeta_c(&fes_zeta);
    static_cast<Vector&>(zeta_c) = potential.Potential();
    H1_FECollection& scalar_fec = fec;
    SpaceType fes_cs(&complement, &scalar_fec);
    FieldType zeta_on_c(&fes_cs);
    SubMeshType::Transfer(zeta_c, zeta_on_c);
    map.Add(
        complement, core,
        [&](ElementTransformation& T, const IntegrationPoint& ip, Vector& v) {
          v(1) = profile.Density(zeta_on_c.GetValue(T, ip));
        },
        [&](ElementTransformation& T, const IntegrationPoint& ip, Vector& u) {
          U.GetVectorValue(T, ip, u);
        });
  }

  examples::CsvTable table(
      "fluid_core_response.csv",
      {"alpha", "surface_mean", "surface_degree2", "wall_mean", "wall_degree2",
       "level_shift"});
  table.Meta("title", string("Response of a body with a fluid core against "
                             "a self-equilibrated stress in its mantle (") +
                          (dim == 2 ? "disc" : "ball") + ")")
      .Meta("x", "alpha")
      .Meta("xlabel", "largest deviatoric stress of the self-equilibrated "
                      "part (shear modulus " +
                          to_string(static_cast<int>(mu_value)) + ")")
      .Meta("y", "surface_degree2,wall_degree2|surface_mean,wall_mean,"
                 "level_shift")
      .Meta("ylabel", "degree-2 radial displacement, relative|degree 0, "
                      "relative")
      .Meta("note", "relative to the response with the minimum-deviatoric "
                    "stress alone; positive alpha is a compressed lid");
  if (Root()) {
    cout << "\n      alpha     surface: mean, degree 2      wall: mean, "
         << "degree 2     level shift   (all relative)\n";
  }
  for (int i = -amplitudes; i <= amplitudes; i++) {
    const real_t alpha = amplitudes > 0 ? alpha_max * i / amplitudes : 0.0;
    real_t out[5];
    if (i == 0) {
      copy(reference, reference + 5, out);
    } else {
      respond(alpha, out);
    }
    vector<double> row{alpha};
    for (int k = 0; k < 5; k++) {
      row.push_back(out[k] / reference[k]);
    }
    table.Row(row);
    if (Root()) {
      cout << "  " << alpha;
      for (int k = 1; k <= 5; k++) {
        cout << "  " << row[k];
      }
      cout << "\n";
    }
  }

  // The response against the core's stratification, with the
  // minimum-deviatoric stress: the same density everywhere, the fluid's
  // bulk modulus raised above the one its density profile implies. A
  // neutral core gives way to the wall by moving along its one adiabat;
  // a stratified one must also lift denser fluid, and resists. On a
  // spherical body that is a matter of the mean alone: at the degrees
  // above zero a fluid at rest answers a change of the potential by
  // moving along its level surfaces, whatever its bulk modulus, and the
  // degree-2 response does not change with the stratification.
  if (stratifications > 0) {
    examples::CsvTable strat(
        "fluid_core_response_stratification.csv",
        {"bullen_excess", "surface_mean", "surface_degree2", "wall_mean",
         "wall_degree2"});
    strat.Meta("title", string("Response of a body with a fluid core against "
                               "the core's stratification (") +
                            (dim == 2 ? "disc" : "ball") + ")")
        .Meta("x", "bullen_excess")
        .Meta("xlabel", "excess of the core's Bullen parameter over one")
        .Meta("logx", "true")
        .Meta("y", "surface_degree2,wall_degree2|surface_mean,wall_mean")
        .Meta("ylabel", "degree-2 radial displacement, relative|mean radial "
                        "displacement, relative")
        .Meta("note", "relative to the neutral core's response");
    if (Root()) {
      cout << "\n  Bullen excess   surface: mean, degree 2      wall: mean, "
           << "degree 2   (relative to the neutral core)\n";
    }
    core_degree = gamma_degree;
    for (int i = 0; i < stratifications; i++) {
      // From 1e-3 to 1, evenly in the logarithm.
      const real_t excess =
          stratifications == 1
              ? 0.1
              : pow(10.0, -3.0 + 3.0 * i / (stratifications - 1));
      profile.SetBullenExcess(excess);
      real_t out[5];
      respond(0.0, out);
      vector<double> row{excess};
      for (int k = 0; k < 4; k++) {
        row.push_back(out[k] / reference[k]);
      }
      strat.Row(row);
      if (Root()) {
        cout << "  " << excess;
        for (int k = 1; k <= 4; k++) {
          cout << "  " << row[k];
        }
        cout << "\n";
      }
    }
  }
  return 0;
}
