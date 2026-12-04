/******************************************************************************
## The reference state of a body with a hydrostatic fluid core

A body in which a fluid is at rest is not free to have any density: in the
fluid the density and the pressure are constant on the level surfaces of
the potential. This example builds the equilibrium state of a mantle
around a fluid core in the order in which it is determined.

1.  **The potential** (EquilibriumPotential). The fluid is given by its
    pressure profile, the pressure and density as functions of the level
    (PressureProfile), here a neutral fluid whose bulk modulus is linear
    in the pressure. The potential then solves a semilinear Poisson
    problem, by Newton's method, and the core's mass is a result.

    The problem has a second solution in which the core is empty, and
    Newton's method finds it from a zero start. The example shows both:
    the solve from zero, which the class refuses, and the solve from the
    potential of a uniform core.

2.  **The loads** (AssembleReferenceLoad). The weight of the mantle and
    the pressure of the fluid on its wall, as the discrete forms the
    deformation problem's residual is made of, with the mantle's
    displacement continued through the core and the buffer
    (NewRadialContinuation).

3.  **The stress** (ReferenceEquilibriumStress). The equilibrium stress
    of the mantle with the smallest deviatoric part, by a Stokes problem,
    and the constant of the fluid's pressure, which nothing in the
    fluid's own equilibrium fixes: by default the one at which the Stokes
    flow has no flux through the wall. For this spherical model the
    stress is the mantle's hydrostatic pressure and the fluid's pressure
    at the wall the weight of the mantle above it; with -lat the mantle
    is heavier on one side and has a deviatoric stress that no datum
    removes.

One source serves the serial and the parallel build.

---
### Output

  fluid_reference_state.csv        the fields averaged over spheres,
      against the radius: the potential and the density of the two
      solutions, the pressure (the fluid's in the core, minus the mean
      normal stress in the mantle) and the size of the stress's deviator.
  fluid_reference_state_datum.csv  the stress norm and the flux through
      the wall against the pressure datum.
  fluid_reference_state_map.csv    (two dimensions) the fields over the
      ball, with the pressure and the deviator of the mantle's stress,
      for plot_field_map.py.

---
### Command-Line Options

Options (defaults in brackets):
  -m    mesh [../data/spherical_fluid_core_buffer_2d.mesh]: attribute 1
        the core, 2 the mantle, 3 the buffer; spherical, the mantle's
        surface of unit radius.
  -o    polynomial order of the potential and the displacement [2]; the
        Stokes pressure is one order lower.
  -r    uniform refinements [0].
        A mesh with four attributes (../data/earth_innercore_2d.msh) has
        an inner core as attribute 1, the fluid 2, the mantle 3, the
        buffer 4: the fluid is then a shell between two solids, and the
        continuation is the harmonic one.
  -ri   density of the inner core [3], on a mesh that has one.
  -rc   radius of the core [3483/6371].
  -rm   density of the mantle [1].
  -rw, -cw, -kw, -bw   the fluid: its density [2] and bulk modulus [12]
        at the level -cw [-7.2 in 3-D, -5.2 in 2-D], and the pressure
        derivative of the bulk modulus [3.5].
  -lat  a lateral variation of the mantle's density, rho (1 + lat x y /
        r^2) [0].
  -harm / -rad   the continuation of the mantle's displacement through
        the core and the buffer [-rad]: harmonic, which any walls take,
        or along the radius, for walls that are spheres. With -harm the
        mesh may have its shape in its nodes
        (../data/aspherical_fluid_core_buffer_2d.mesh): the body is then
        not hydrostatic, and the stress shows what no equilibrium of it
        can avoid.
  -om2  the square of the rate of rotation [0], about the third axis
        (out of the plane in two dimensions). The fluid then lies on the
        level surfaces of the geopotential, and a mantle that is not
        shaped to them is not hydrostatic. In three dimensions, on one
        rank, a meridional section is written
        (fluid_reference_state_section.csv, for plot_field_map.py).
  -nd   points of the datum's sweep [7]; 0 skips it.
  -nb   radial bins of the first table [60].
******************************************************************************/

#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <vector>

#include "mfem.hpp"
#include "Calidore.hpp"
#include "field_map.hpp"
#include "radial_means.hpp"
#include "visualisation.hpp"

using namespace std;
using namespace mfem;
using namespace Calidore;

namespace {

#ifdef MFEM_USE_MPI
using MeshType = ParMesh;
using SubMeshType = ParSubMesh;
using SpaceType = ParFiniteElementSpace;
bool Root() { return Mpi::Root(); }
#else
using MeshType = Mesh;
using SubMeshType = SubMesh;
using SpaceType = FiniteElementSpace;
bool Root() { return true; }
#endif

// A neutral fluid whose bulk modulus is linear in the pressure,
// kappa = kappa_w + b p, through the density rho_w at the level c_w
// (where the pressure is taken as zero: the datum is found later):
//   rho^ = rho_w y^(1/(b-1)),  Pi = (kappa_w / b) (y^(b/(b-1)) - 1),
//   y = 1 - (b - 1) rho_w (c - c_w) / kappa_w,
// and no fluid where y <= 0, above its free surface.
class AdiabatProfile : public PressureProfile {
 public:
  AdiabatProfile(real_t rho_w, real_t c_w, real_t kappa_w, real_t b)
      : rho_(rho_w), c_(c_w), kappa_(kappa_w), b_(b) {}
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
  real_t SurfaceLevel() const { return c_ + kappa_ / ((b_ - 1.0) * rho_); }

 private:
  real_t Y(real_t c) const {
    return 1.0 - (b_ - 1.0) * rho_ * (c - c_) / kappa_;
  }
  real_t rho_, c_, kappa_, b_;
};

// rho (1 + lat x y / r^2) on the mantle's elements, nothing elsewhere.
// and the inner core's density on its, if there is one.
class MantleDensity : public Coefficient {
 public:
  MantleDensity(real_t rho, real_t lateral, int mantle, int inner = 0,
                real_t rho_inner = 0.0)
      : rho_(rho), lateral_(lateral), rho_inner_(rho_inner), mantle_(mantle),
        inner_(inner) {}
  real_t Eval(ElementTransformation& T, const IntegrationPoint& ip) override {
    if (T.Attribute == inner_) {
      return rho_inner_;
    }
    if (T.Attribute != mantle_) {
      return 0.0;
    }
    T.Transform(ip, x_);
    return rho_ * (1.0 + lateral_ * x_(0) * x_(1) / (x_ * x_));
  }

 private:
  real_t rho_, lateral_, rho_inner_;
  int mantle_, inner_;
  Vector x_;
};

}  // namespace

int main(int argc, char* argv[]) {
#ifdef MFEM_USE_MPI
  Mpi::Init(argc, argv);
  Hypre::Init();
#endif

  const char* mesh_file = "../data/spherical_fluid_core_buffer_2d.mesh";
  int order = 2, refinements = 0, datum_points = 7, bins = 60;
  real_t r_core = 3483.0 / 6371.0, rho_mantle = 1.0, lateral = 0.0;
  real_t rho_inner = 3.0;
  real_t rho_w = 2.0, c_w = 0.0, kappa_w = 12.0, b_w = 3.5;
  bool harmonic = false;
  real_t omega2 = 0.0;

  OptionsParser args(argc, argv);
  args.AddOption(&mesh_file, "-m", "--mesh", "Mesh file.");
  args.AddOption(&order, "-o", "--order", "Polynomial order.");
  args.AddOption(&refinements, "-r", "--refine", "Uniform refinements.");
  args.AddOption(&r_core, "-rc", "--core-radius", "Radius of the core.");
  args.AddOption(&rho_inner, "-ri", "--inner-core-density",
                 "Density of the inner core, on a mesh that has one.");
  args.AddOption(&rho_mantle, "-rm", "--mantle-density", "Mantle's density.");
  args.AddOption(&rho_w, "-rw", "--fluid-density",
                 "The fluid's density at the level -cw.");
  args.AddOption(&c_w, "-cw", "--fluid-level",
                 "The level of -rw and -kw (0: -7.2 in 3-D, -5.2 in 2-D).");
  args.AddOption(&kappa_w, "-kw", "--fluid-modulus",
                 "The fluid's bulk modulus at the level -cw.");
  args.AddOption(&b_w, "-bw", "--fluid-modulus-derivative",
                 "The pressure derivative of the fluid's bulk modulus.");
  args.AddOption(&lateral, "-lat", "--lateral",
                 "Lateral variation of the mantle's density.");
  args.AddOption(&harmonic, "-harm", "--harmonic", "-rad", "--radial",
                 "The harmonic continuation (any walls), or the radial one "
                 "(spherical walls).");
  args.AddOption(&omega2, "-om2", "--rotation",
                 "The square of the rate of rotation, about the third axis "
                 "(out of the plane in two dimensions).");
  args.AddOption(&datum_points, "-nd", "--datum-points",
                 "Points of the datum's sweep.");
  args.AddOption(&bins, "-nb", "--bins", "Radial bins of the table.");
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

  // The body is the mantle; everything else, the core and the buffer, is
  // its complement, over which the mantle's displacement is continued.
  // A mesh with four attributes has an inner core: 1 the inner core, 2
  // the fluid, 3 the mantle, 4 the buffer. The solid then has two
  // components, and the fluid two walls, which the harmonic continuation
  // takes and the radial one does not.
  const bool inner_core = mesh.attributes.Max() == 4;
  const int fluid_attr = inner_core ? 2 : 1, mantle_attr = inner_core ? 3 : 2;
  const int buffer_attr = inner_core ? 4 : 3;
  harmonic = harmonic || inner_core;
  Array<int> core({fluid_attr}), mantle, complement_attr({fluid_attr, buffer_attr});
  std::vector<Array<int>> components;
  if (inner_core) {
    mantle = Array<int>({1, mantle_attr});
    components = {Array<int>({1}), Array<int>({mantle_attr})};
  } else {
    mantle = Array<int>({mantle_attr});
  }
  auto body = SubMeshType::CreateFromDomain(mesh, mantle);
  auto complement = SubMeshType::CreateFromDomain(mesh, complement_attr);
  H1_FECollection fec(order, dim), fec_p(order - 1, dim);
  SpaceType fes_zeta(&mesh, &fec), fes_u(&body, &fec, dim),
      fes_c(&complement, &fec, dim), fes_p(&body, &fec_p);

  // The mantle's density, by the mesh's attribute (so that a mantle
  // whose shape is in the mesh is given like any other).
  MantleDensity rho_solid(rho_mantle, lateral, mantle_attr, inner_core ? 1 : 0,
                          rho_inner);
  AdiabatProfile profile(rho_w, c_w, kappa_w, b_w);
  const int dtn_degree = dim == 2 ? 16 : 8;

  // A rotating body: the centrifugal potential -Omega^2 s^2 / 2 is added
  // to the gravitational one in the fluid's level and in the loads.
  const real_t omega = sqrt(omega2);
  CentrifugalPotential psi(dim, omega);
  CentrifugalPotentialGradient grad_psi(dim, omega);
  {
    Vector amplitudes(dim == 2 ? 1 : 3);
    amplitudes = 0.0;
    amplitudes(amplitudes.Size() - 1) = 0.5 * omega;
    psi.SetAmplitudes(amplitudes);
    grad_psi.SetAmplitudes(amplitudes);
  }
  const bool rotating = omega2 > 0.0;

  // ---- 1. The potential.
  EquilibriumPotential potential(fes_zeta, rho_solid, {{core, &profile}}, G,
                               dtn_degree);
  if (rotating) {
    potential.SetAppliedPotential(psi);
  }
  auto report = [&](const char* name) {
    const auto& r = potential.Report();
    if (Root()) {
      cout << name << ": Newton steps " << r.corrections.size()
           << ", corrections";
      for (const real_t c : r.corrections) {
        cout << " " << c;
      }
      const auto& region = r.regions[0];
      cout << "\n  the core: mass " << region.mass << ", levels "
           << region.lowest_level << " to " << region.highest_level
           << " (the fluid's surface is at " << profile.SurfaceLevel()
           << "), empty volume " << region.empty_volume << " of "
           << region.volume << "\n";
    }
  };
  // From nothing: the potential of the mantle alone, with every level of
  // the cavity above the fluid's surface, is a solution too.
  ConstantCoefficient zero(0.0);
  potential.SetStart(zero);
  if (Root()) {
    cout << "\nFrom a zero start:\n";
  }
  const bool from_zero = potential.Solve();
  report("  from zero");
  if (Root()) {
    cout << "  accepted: " << (from_zero ? "yes" : "no") << "\n";
  }
  GridFunction zeta_empty(potential.Potential());
  const bool was_empty = !potential.Report().filled;
  auto density_empty_c = potential.DensityCoefficient();
  // (The coefficient reads the problem's potential as it then is: bin it
  // now.)
  examples::RadialMeans means(bins, 6, r_outer);
  Array<int> ball;
  for (int a = 1; a <= mesh.attributes.Max(); a++) {
    ball.Append(a);
  }
  GridFunctionCoefficient zeta_empty_c(&zeta_empty);
  means.Add(mesh, ball, {1, 3},
            [&](ElementTransformation& T, const IntegrationPoint& ip,
                Vector& out) {
              out(0) = zeta_empty_c.Eval(T, ip);
              out(1) = density_empty_c->Eval(T, ip);
            });

  // From the potential of a uniform core.
  Vector start(1);
  start = rho_w;
  potential.SetStartFromDensities(start);
  if (Root()) {
    cout << "\nFrom the potential of a uniform core of density " << rho_w
         << ":\n";
  }
  const bool ok = potential.Solve();
  report("  from a uniform core");
  MFEM_VERIFY(ok, "The reference potential was not found.");

  // ---- 2. The loads.
  // The continuation of the mantle's displacement: along the radius,
  // tapered, for walls that are spheres; harmonic for any walls.
  std::unique_ptr<Operator> E;
  if (harmonic) {
    E = std::make_unique<HarmonicContinuation>(fes_u, fes_c);
  } else {
    E = NewRadialContinuation(fes_u, fes_c, core, r_core, 1.0, r_outer);
  }
  AppliedPotential applied{&psi, &grad_psi, &rho_solid};
  auto load = AssembleReferenceLoad(fes_u, fes_c, *E, potential.Potential(), G,
                                    {{core, &profile}}, nullptr,
                                    rotating ? &applied : nullptr);

  // ---- 3. The stress and the datum.
  ReferenceEquilibriumStress stress(fes_u, fes_p, load, nullptr, nullptr, false,
                                    inner_core ? &components : nullptr);
  const real_t datum = stress.OptimalData()(0);
  if (Root()) {
    cout << "\nThe equilibrium stress of the mantle:\n  optimal pressure "
         << "datum " << datum << " (flux through the wall "
         << stress.Fluxes()(0) << ", second derivative of the norm "
         << stress.DatumHessian()(0, 0) << ")\n  stress norm "
         << stress.StressNorm() << "\n  net force and torque of the "
         << "discrete reference:";
    for (int m = 0; m < stress.RigidLoad().Size(); m++) {
      cout << " " << stress.RigidLoad()(m);
    }
    cout << "\n";
  }

  // The fields against the radius.
  auto density_c = potential.DensityCoefficient();
  GridFunctionCoefficient zeta_c(&potential.Potential());
  means.Add(mesh, ball, {0, 2},
            [&](ElementTransformation& T, const IntegrationPoint& ip,
                Vector& out) {
              out(0) = zeta_c.Eval(T, ip);
              out(1) = density_c->Eval(T, ip);
            });
  // The pressure: the fluid's in the core, minus the mean normal stress
  // in the mantle; and the deviator's size there.
  means.Add(mesh, core, {4},
            [&](ElementTransformation& T, const IntegrationPoint& ip,
                Vector& out) {
              real_t level = zeta_c.Eval(T, ip);
              if (rotating) {
                level += psi.Eval(T, ip);
              }
              out(0) = profile.Pressure0(level) + datum;
            });
  DenseMatrix T0;
  Array<int> body_all(mantle);
  means.Add(body, body_all, {4, 5},
            [&](ElementTransformation& T, const IntegrationPoint& ip,
                Vector& out) {
              stress.Eval(T0, T, ip);
              const real_t mean = T0.Trace() / dim;
              real_t dev2 = 0.0;
              for (int i = 0; i < dim; i++) {
                for (int k = 0; k < dim; k++) {
                  const real_t d = T0(i, k) - (i == k ? mean : 0.0);
                  dev2 += d * d;
                }
              }
              out(0) = -mean;
              out(1) = sqrt(dev2);
            });
  means.Reduce();
  {
    examples::CsvTable table(
        "fluid_reference_state.csv",
        {"r", "potential", "potential_empty", "density", "density_empty",
         "pressure", "deviator"});
    table.Meta("title", string("Reference state of a mantle around a fluid "
                               "core (") +
                            (dim == 2 ? "disc" : "ball") + ")")
        .Meta("x", "r")
        .Meta("xlabel", "radius")
        .Meta("y", "potential,potential_empty|density,density_empty|"
                   "pressure|deviator")
        .Meta("ylabel", "potential|density|pressure|deviatoric stress")
        .Meta("note",
              was_empty ? "the _empty curves: the second solution, found "
                          "from a zero start, with no fluid in the core"
                        : "the zero start found the same solution");
    for (int b = 0; b < bins; b++) {
      if (!(means.weight[b * 6] > 0.0)) {
        continue;
      }
      const real_t nan = numeric_limits<real_t>::quiet_NaN();
      const real_t r = (b + 0.5) * r_outer / bins;
      table.Row({r, means.Mean(b, 0), means.Mean(b, 1), means.Mean(b, 2),
                 means.Mean(b, 3),
                 means.weight[b * 6 + 4] > 0.0 ? means.Mean(b, 4) : nan,
                 means.weight[b * 6 + 5] > 0.0 ? means.Mean(b, 5) : nan});
    }
  }

  // A picture of the state (two dimensions): the fields over the ball,
  // the pressure and the deviator from the fluid in the core and from
  // the stress in the mantle.
  if (dim == 2) {
    examples::FieldMap map("fluid_reference_state_map.csv",
                           {"density", "potential", "pressure",
                            "deviatoric_stress", "density_empty",
                            "potential_empty"});
    map.Add(mesh, ball,
            [&](ElementTransformation& T, const IntegrationPoint& ip,
                Vector& v) {
              v(0) = T.Attribute == buffer_attr ? 0.0 : density_c->Eval(T, ip);
              v(1) = zeta_c.Eval(T, ip);
              v(5) = zeta_empty_c.Eval(T, ip);
              // The empty solution's density: the mantle's alone.
              v(4) = T.Attribute == fluid_attr ? 0.0 : v(0);
              if (T.Attribute == fluid_attr) {
                v(2) = profile.Pressure0(
                           v(1) + (rotating ? psi.Eval(T, ip) : 0.0)) +
                       datum;
                v(3) = 0.0;
              } else if (T.Attribute == buffer_attr) {
                v(2) = 0.0;
                v(3) = 0.0;
              }
            });
    // Over the mantle the pressure and the deviator are the stress's,
    // which lives on the body's mesh: its triangles carry those two
    // fields alone.
    map.Add(body, body_all,
            [&](ElementTransformation& T, const IntegrationPoint& ip,
                Vector& v) {
                     stress.Eval(T0, T, ip);
                     const real_t mean = T0.Trace() / dim;
                     real_t dev2 = 0.0;
                     for (int i = 0; i < dim; i++) {
                       for (int k = 0; k < dim; k++) {
                         const real_t d = T0(i, k) - (i == k ? mean : 0.0);
                         dev2 += d * d;
                       }
                     }
                     v(2) = -mean;
                     v(3) = sqrt(dev2);
            });
  }

  // A meridional section (three dimensions, one rank): the fields
  // sampled on a polar grid of the plane y = 0. The density is shown as
  // its departure from the mean over the sphere of each radius, which is
  // what the rotation does to the core.
  bool one_rank = true;
#ifdef MFEM_USE_MPI
  one_rank = Mpi::WorldSize() == 1;
#endif
  if (dim == 3 && one_rank) {
    const int nr = 60, nt = 180;
    const int np = (nr + 1) * nt;
    DenseMatrix points(3, np);
    for (int i = 0; i <= nr; i++) {
      for (int j = 0; j < nt; j++) {
        const real_t r = max(1e-3, 0.999 * i / nr);
        const real_t t = 2.0 * M_PI * j / nt;
        points(0, i * nt + j) = r * sin(t);
        points(1, i * nt + j) = 0.0;
        points(2, i * nt + j) = r * cos(t);
      }
    }
    Array<int> in_ball, in_body;
    Array<IntegrationPoint> ip_ball, ip_body;
    LocatePoints(mesh, points, in_ball, ip_ball);
    LocatePoints(body, points, in_body, ip_body);
    const real_t nan = numeric_limits<real_t>::quiet_NaN();
    vector<Vector> values(np, Vector(4));
    for (int k = 0; k < np; k++) {
      values[k] = nan;
      if (in_ball[k] < 0) {
        continue;
      }
      auto* T = mesh.GetElementTransformation(in_ball[k]);
      T->SetIntPoint(&ip_ball[k]);
      values[k](0) = density_c->Eval(*T, ip_ball[k]);
      T->SetIntPoint(&ip_ball[k]);
      real_t level = zeta_c.Eval(*T, ip_ball[k]);
      T->SetIntPoint(&ip_ball[k]);
      if (rotating) {
        level += psi.Eval(*T, ip_ball[k]);
      }
      values[k](1) = level;
      if (T->Attribute == fluid_attr) {
        values[k](2) = profile.Pressure0(level) + datum;
        values[k](3) = 0.0;
      } else if (in_body[k] >= 0) {
        auto* Tb = body.GetElementTransformation(in_body[k]);
        Tb->SetIntPoint(&ip_body[k]);
        stress.Eval(T0, *Tb, ip_body[k]);
        const real_t mean = T0.Trace() / dim;
        real_t dev2 = 0.0;
        for (int a = 0; a < dim; a++) {
          for (int b = 0; b < dim; b++) {
            const real_t d = T0(a, b) - (a == b ? mean : 0.0);
            dev2 += d * d;
          }
        }
        values[k](2) = -mean;
        values[k](3) = sqrt(dev2);
      }
    }
    // The density less its mean around each circle of the section.
    for (int i = 0; i <= nr; i++) {
      real_t sum = 0.0;
      int count = 0;
      for (int j = 0; j < nt; j++) {
        if (!isnan(values[i * nt + j](0))) {
          sum += values[i * nt + j](0);
          count++;
        }
      }
      for (int j = 0; j < nt; j++) {
        values[i * nt + j](0) -= count ? sum / count : 0.0;
      }
    }
    examples::FieldMap section("fluid_reference_state_section.csv",
                               {"density_anomaly", "level", "pressure",
                                "deviatoric_stress"});
    auto corner = [&](int k) {
      Vector c(2);
      c(0) = points(0, k);
      c(1) = points(2, k);
      return c;
    };
    for (int i = 0; i < nr; i++) {
      for (int j = 0; j < nt; j++) {
        const int a = i * nt + j, b = i * nt + (j + 1) % nt;
        const int c = a + nt, d = b + nt;
        const Vector x1[3] = {corner(a), corner(b), corner(d)};
        const Vector v1[3] = {values[a], values[b], values[d]};
        section.AddTriangle(x1, v1);
        const Vector x2[3] = {corner(a), corner(d), corner(c)};
        const Vector v2[3] = {values[a], values[d], values[c]};
        section.AddTriangle(x2, v2);
      }
    }
  }

  // The norm and the flux against the datum: a parabola with its minimum
  // where the flux vanishes.
  if (datum_points > 0) {
    examples::CsvTable table("fluid_reference_state_datum.csv",
                             {"datum", "norm", "flux"});
    table.Meta("title", "Stress norm and wall flux against the pressure datum")
        .Meta("x", "datum")
        .Meta("xlabel", "pressure datum")
        .Meta("y", "norm|flux")
        .Meta("ylabel", "stress norm J|flux through the wall")
        .Meta("note", "the optimal datum is where the flux vanishes");
    const real_t width = 0.5 * abs(datum) + 0.5;
    if (Root()) {
      cout << "\n     datum          norm          flux\n";
    }
    for (int i = 0; i < datum_points; i++) {
      Vector data(1);
      data(0) = datum_points == 1
                    ? datum
                    : datum + width * (2.0 * i / (datum_points - 1) - 1.0);
      ReferenceEquilibriumStress given(fes_u, fes_p, load, &data, nullptr,
                                       false,
                                       inner_core ? &components : nullptr);
      table.Row({data(0), given.StressNorm(), given.Fluxes()(0)});
      if (Root()) {
        cout << "  " << data(0) << "  " << given.StressNorm() << "  "
             << given.Fluxes()(0) << "\n";
      }
    }
  }
  return 0;
}
