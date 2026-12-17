/******************************************************************************
## An ice sheet melts into the ocean of a rotating Earth-like body

The whole of the static physics in one solve: an elastic mantle at finite
strain about its equilibrium stress, a fluid core, self-gravitation, the
rotation as an unknown, an ocean whose shores move, and ice.

The body and its reference state are those of rotating_reference_state
(earth_like_model.hpp, earth_like_reference.hpp): two layers in closed
form, turning at the Earth's rate, in its hydrostatic figure. The
geography (analytic_geography.hpp) is closed forms too: an ocean of 4 km,
a polar plateau under an ice dome, a low-latitude continent, and a wide
southern continent under 50 m high with an ice sheet at its centre, 45
degrees south. In the reference the sheet is there. In the state sought
it has melted into the ocean, wholly or in part.

One solve of the general class (QuasiStaticSelfGravitatingProblem) finds
the state:

- SetRotation: the rate of rotation and the point its axis passes through
  are unknowns, and the angular momentum is the reference's;
- SetProfileFluid: the core, a fluid whose density is a function of the
  level it lies on;
- SetOcean: a thin ocean on the surface, the sea surface a level of the
  geopotential, the water where that level is above the solid, its mass
  kept. The reference's own column of water is not a part of the
  reference body (the thin ocean's approximation): its change is the
  load;
- SetIce: ice that rests on the land or the sea floor, or floats, by its
  weight against the water's; what it loses the ocean gains.

Newton's method stops when a correction is a millionth of the
displacement, the class's default. In these units the corrections stop
falling at a part in 1e14 or so of the radius, the floor of rounding,
and a displacement of metres is a part in 1e7 of it: the default is met
with a margin. Under a much smaller load (a sheet of centimetres) the
floor is above the tolerance, and the solve stops at the floor
(NewtonOptions::floor_tol, set here to a thousandth) and says so.

What is printed: the change of the sea surface's level, of the ocean's
area, of the length of the day and of the axis (against the mantle, by
MoveToFrame), the rows of the residual at the state, and Newton's
iterations. The program checks itself and returns 1 if a check fails:
the water's mass, the angular momentum and the core's mass are kept;
the axis moves in the meridian of the sheet, about which the geography
is symmetric; the day lengthens as water goes from 45 degrees south to
the ocean at large; a further solve from the state found changes
nothing.

One source serves the serial and the parallel build.

---
### Output

With -out, files <prefix>.<rank>.csv of the fields at points of the
surface, the state in the mantle's frame (the direction, the sea floor's
depth, the ice before and now, the radial and tangential displacement,
the sea surface's rise against the solid's, all in metres) and
<prefix>.flattening.csv (the figure's flattening and Clairaut's by the
radius).

---
### Command-Line Options

Options (defaults in brackets):
  -m     mesh [../data/earth_fluidcore_3d.msh]: a ball with three
         attributes, the core, the mantle and a buffer.
         ../data/earth_fluidcore_shore_3d.msh is refined at the shore
         and over the sheet (meshes/earth_analytic_shore.py, which lists
         finer ones with what they cost: to three million unknowns in
         twenty minutes on 32 ranks at order 3).
  -o     polynomial order [2]. Order 3 on the default mesh agrees with
         order 2 on that mesh refined once to a part in a thousand, in a
         quarter of the time.
  -r     uniform refinements [0].
  -ice   height of the southern sheet at its centre, m [2500: 30 m of
         sea level].
  -melt  the fraction of it melted [1].
  -floor Newton's floor of rounding, NewtonOptions::floor_tol [1e-3].
  -elim  eliminate the fluid's, the rate's and the water's borders in a
         small block [on].
  -again a further solve from the state found, as a check [on].
  -print Newton's iterations [on].
  -out   prefix of the surface's files [none].
******************************************************************************/

#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

#include "Calidore.hpp"
#include "analytic_geography.hpp"
#include "earth_like_reference.hpp"
#include "mfem.hpp"

using namespace std;
using namespace mfem;
using namespace Calidore;

namespace {

// The norm of a dual vector on true dofs, over the ranks.
real_t Norm(const Vector& v) {
#ifdef MFEM_USE_MPI
  return sqrt(InnerProduct(MPI_COMM_WORLD, v, v));
#else
  return v.Norml2();
#endif
}

real_t MaxOverRanks(real_t value) {
#ifdef MFEM_USE_MPI
  MPI_Allreduce(MPI_IN_PLACE, &value, 1, MPITypeMap<real_t>::mpi_type, MPI_MAX,
                MPI_COMM_WORLD);
#endif
  return value;
}

int Rank() {
#ifdef MFEM_USE_MPI
  return Mpi::WorldRank();
#else
  return 0;
#endif
}

int Ranks() {
#ifdef MFEM_USE_MPI
  return Mpi::WorldSize();
#else
  return 1;
#endif
}

}  // namespace

int main(int argc, char* argv[]) {
#ifdef MFEM_USE_MPI
  Mpi::Init(argc, argv);
  Hypre::Init();
#endif
  const char* mesh_file = "../data/earth_fluidcore_3d.msh";
  const char* output = "";
  earth_like::ReferenceOptions options;
  real_t ice_height = 2500.0, melt = 1.0, floor_tol = 1e-3;
  bool eliminate = true, again = true, print = true;
  OptionsParser args(argc, argv);
  args.AddOption(&mesh_file, "-m", "--mesh", "Mesh file.");
  args.AddOption(&options.order, "-o", "--order", "Polynomial order.");
  args.AddOption(&options.refinements, "-r", "--refine",
                 "Uniform refinements.");
  args.AddOption(&ice_height, "-ice", "--ice-height",
                 "Height of the southern sheet at its centre, m.");
  args.AddOption(&melt, "-melt", "--melted", "Fraction of the sheet melted.");
  args.AddOption(&floor_tol, "-floor", "--floor-tol",
                 "Newton's floor of rounding (NewtonOptions::floor_tol).");
  args.AddOption(&eliminate, "-elim", "--eliminate", "-no-elim",
                 "--no-eliminate", "Eliminate the borders in a small block.");
  args.AddOption(&again, "-again", "--again", "-no-again", "--no-again",
                 "A further solve from the state found.");
  args.AddOption(&print, "-print", "--print", "-no-print", "--no-print",
                 "Print Newton's iterations.");
  args.AddOption(&output, "-out", "--output",
                 "Prefix of the surface's files (none if empty).");
  args.Parse();
  const bool root = earth_like::Root();
  if (!args.Good()) {
    if (root) {
      args.PrintUsage(cout);
    }
    return 1;
  }

  int failures = 0;
  const auto check = [&](bool ok, const char* what) {
    if (!ok) {
      failures++;
      if (root) {
        cout << "  FAILED: " << what << "\n";
      }
    }
  };

  // The reference state.
  double begun = earth_like::Seconds();
  earth_like::Reference reference(mesh_file, options);
  const earth_like::Model& model = reference.model;
  const real_t R = model.units.length;
  if (root) {
    cout << setprecision(8) << "The mesh: " << reference.elements
         << " elements, order " << options.order << ", " << Ranks()
         << " ranks; unknowns of the displacement "
         << reference.displacement_unknowns << ", of the potential "
         << reference.potential_unknowns << "\nThe reference state: "
         << earth_like::Seconds() - begun << " s; the surface's flattening 1/"
         << 1.0 / reference.Flattening(1.0) << "\n";
  }
  check(reference.figure_found && reference.potential_found,
        "the reference state was not found");

  // The geography in the units: lengths over the radius, the ice as a
  // mass on a unit of area.
  FunctionCoefficient depth([R](const Vector& x) {
    Vector n(x);
    n /= n.Norml2();
    return analytic_geography::SeaFloorDepth(n.GetData()) / R;
  });
  const real_t rho_ice = model.ice;
  const auto ice_mass = [=](const Vector& x, real_t sheet) {
    Vector n(x);
    n /= n.Norml2();
    return rho_ice *
           (analytic_geography::PolarIce(n.GetData()) +
            analytic_geography::SouthernIce(n.GetData(), sheet)) /
           R;
  };
  FunctionCoefficient ice_before(
      [=](const Vector& x) { return ice_mass(x, ice_height); });
  FunctionCoefficient ice_now(
      [=](const Vector& x) { return ice_mass(x, (1.0 - melt) * ice_height); });
  // The reference's gravity at the surface with its centrifugal part, to
  // first order in the flattening f and in m = Omega^2 R^3 / G M:
  // g_e (1 + (5 m / 2 - f) sin^2(latitude)), g_e = (G M / R^2)
  // (1 + f / 3 - 3 m / 2).
  const real_t f = reference.Flattening(1.0), m = model.RotationNumber();
  const real_t g_mean = model.Mass() * (1.0 - 2.0 * m / 3.0);
  const real_t g_equator = model.Mass() * (1.0 + f / 3.0 - 1.5 * m);
  FunctionCoefficient gravity([=](const Vector& x) {
    const real_t s = x(2) / x.Norml2();
    return g_equator * (1.0 + (2.5 * m - f) * s * s);
  });

  // The mantle's law: quadratic in the strain about the reference's
  // stress, with the moduli of the model.
  FunctionCoefficient lambda(
      [&](const Vector& x) { return model.Lambda(x.Norml2()); });
  FunctionCoefficient mu([&](const Vector& x) { return model.Mu(x.Norml2()); });
  IsotropicElasticTensorCoefficient moduli(reference.dim, lambda, mu);
  QuadraticMaterialLaw law(reference.dim, moduli, reference.cauchy.get());

  QuasiStaticSelfGravitatingProblem problem(
      reference.fes_u.get(), reference.fes_zeta.get(), reference.fes_c.get(),
      *reference.continuation, law, *reference.mantle_mesh, reference.G,
      options.dtn_degree, &reference.Map());
  Array<int> surface(reference.body->bdr_attributes.Max());
  surface = 0;
  surface[reference.body->bdr_attributes.Max() - 1] = 1;
  problem.SetRotation(reference.omega);
  problem.SetProfileFluid({{reference.core, reference.profile.get()}},
                          reference.potential->Potential());
  problem.SetOcean(depth, gravity, model.water, surface);
  problem.SetIce(ice_before, ice_now);
  problem.Options().refresh_contraction = 0.0;
  problem.Options().eliminate_fluid_border = eliminate;
  problem.Options().floor_tol = floor_tol;
  problem.Options().print = print;

  // The load, as the residual at the reference has it.
  const Vector omega0(problem.AngularVelocity());
  const real_t area0 = problem.OceanArea();
  const real_t h0 = problem.AngularMomentum();
  const real_t fluid_mass = problem.FluidMasses()(0);
  Vector r_u, r_zeta, r_gamma, r_omega;
  problem.Residual(r_u, r_zeta, r_gamma, r_omega);
  const real_t load_u = Norm(r_u), load_zeta = Norm(r_zeta);
  const real_t water_to_come = problem.SeaResidual();
  const real_t eustatic = water_to_come / (model.water * area0) * R;
  if (root) {
    cout << setprecision(8) << "\nThe load: a sheet of " << ice_height
         << " m, " << melt << " of it melted; the water to come is "
         << eustatic << " m over the ocean, which is " << area0 / (4.0 * M_PI)
         << " of the sphere\n\n";
  }

  begun = earth_like::Seconds();
  const bool solved = problem.Solve();
  const real_t solve_seconds = earth_like::Seconds() - begun;
  const int iterations = problem.Iterations();
  const bool at_floor = problem.StoppedAtFloor();
  problem.Residual(r_u, r_zeta, r_gamma, r_omega);
  const real_t left_u = Norm(r_u), left_zeta = Norm(r_zeta);
  const real_t sea = problem.SeaLevel(), area = problem.OceanArea();
  const real_t water = problem.SeaResidual();
  const Vector omega(problem.AngularVelocity());
  const real_t h = problem.AngularMomentum();
  const real_t rate_change = omega.Norml2() / omega0.Norml2() - 1.0;
  if (root) {
    cout << setprecision(8) << (solved ? "\nSolved" : "\nNOT solved") << " in "
         << iterations << " iterations"
         << (at_floor ? " (stopped at the floor of rounding), " : ", ")
         << solve_seconds << " s; the corrections, over the radius:";
    for (const real_t c : problem.Corrections()) {
      cout << " " << c;
    }
    cout << "\n\nThe residual at the state found:\n"
         << "  the water's row, over the water to come       "
         << water / water_to_come << "\n"
         << "  the rate's rows, over the angular momentum    "
         << r_omega.Norml2() / h << "\n"
         << "  the core's row, over its mass                 "
         << r_gamma(0) / fluid_mass << "\n"
         << "  the potential's row, over the load's          "
         << left_zeta / load_zeta << "\n"
         << "  the displacement's row, over the load's       "
         << left_u / load_u
         << "   (along the rigid motions, which the solves project out: "
            "the mesh's error in the balance of the ice's weight and its "
            "attraction)\n";
  }
  check(solved, "the solve");
  check(abs(water) < 1e-9 * abs(water_to_come), "the water's mass");
  check(r_omega.Norml2() < 1e-9 * h, "the angular momentum");
  check(abs(r_gamma(0)) < 1e-9 * fluid_mass, "the core's mass");
  check(abs(h / h0 - 1.0) < 1e-9, "the angular momentum's value");

  // The state in the mantle's frame: the mantle's displacement then has
  // no net rotation or translation, and the axis's movement is against
  // the mantle. (The solve leaves the displacement without a rigid part
  // as a vector of its unknowns, which on a mesh that is finer in one
  // place than another is not the mantle's frame: here a shift of
  // metres. What no frame touches, the sea against the solid among it,
  // is the same in both.)
  Vector theta, shift;
  Array<int> mantle({2});
  problem.MoveToFrame(mantle, &theta, &shift);
  const Vector in_mantle(problem.AngularVelocity());
  const Vector centre_in_mantle(problem.RotationCentre());

  // The surface's fields in that frame, for figures: at points of every
  // triangle of the surface, one file for each rank. Heights in metres.
  earth_like::SpaceType fes_s(reference.body.get(), reference.fec.get());
  earth_like::FieldType zeta_b(&fes_s), zeta0_b(&fes_s);
  earth_like::SubMeshType::Transfer(
      static_cast<earth_like::FieldType&>(problem.Potential()), zeta_b);
  earth_like::SubMeshType::Transfer(
      static_cast<const earth_like::FieldType&>(problem.ReferencePotential()),
      zeta0_b);
  CentrifugalSpatialPotential psi_state(3, in_mantle), psi_before(3, omega0);
  psi_state.SetCentre(centre_in_mantle);
  real_t greatest[3] = {0.0, 0.0, 0.0};  // displacement, sea level up, down
  {
    const bool write = output[0] != '\0';
    ofstream file;
    if (write) {
      file.open(string(output) + "." + to_string(Rank()) + ".csv");
      file << setprecision(10)
           << "x,y,z,depth,ice_before,ice_now,u_radial,u_tangential,"
              "sea_level,potential_height\n";
    }
    auto* body = reference.body.get();
    Vector X, n(3), u(3), xi(3), at(3);
    for (int be = 0; be < body->GetNBE(); be++) {
      if (!surface[body->GetBdrAttribute(be) - 1]) {
        continue;
      }
      auto* T = body->GetBdrElementTransformation(be);
      RefinedGeometry* refined =
          GlobGeometryRefiner.Refine(T->GetGeometryType(), 3);
      for (int q = 0; q < refined->RefPts.GetNPoints(); q++) {
        const IntegrationPoint& ip = refined->RefPts.IntPoint(q);
        T->SetIntPoint(&ip);
        T->Transform(ip, X);
        n = X;
        n /= n.Norml2();
        problem.Displacement().GetVectorValue(*T, ip, u);
        // The particle's place on the figure and at the state, and the
        // change of the geopotential at it: the sea surface rises
        // against the solid by the change of its level less that, over
        // gravity.
        xi = n;
        xi *= 1.0 + reference.Map().Shift(1.0, n);
        at = xi;
        at += u;
        T->SetIntPoint(&ip);
        const real_t change = zeta_b.GetValue(*T, ip) -
                              zeta0_b.GetValue(*T, ip) + psi_state.Value(at) -
                              psi_before.Value(xi);
        T->SetIntPoint(&ip);
        const real_t g = gravity.Eval(*T, ip);
        const real_t rise = (sea - change) / g * R;
        const real_t radial = u * n;
        Vector tangential(u);
        tangential.Add(-radial, n);
        greatest[0] = max(greatest[0], u.Norml2() * R);
        greatest[1] = max(greatest[1], rise);
        greatest[2] = max(greatest[2], -rise);
        if (write) {
          file << n(0) << "," << n(1) << "," << n(2) << ","
               << analytic_geography::SeaFloorDepth(n.GetData()) << ","
               << analytic_geography::PolarIce(n.GetData()) +
                      analytic_geography::SouthernIce(n.GetData(), ice_height)
               << ","
               << analytic_geography::PolarIce(n.GetData()) +
                      analytic_geography::SouthernIce(
                          n.GetData(), (1.0 - melt) * ice_height)
               << "," << radial * R << "," << tangential.Norml2() * R << ","
               << rise << "," << -change / g * R << "\n";
        }
      }
    }
    for (real_t& value : greatest) {
      value = MaxOverRanks(value);
    }
    if (write && root) {
      ofstream shape(string(output) + ".flattening.csv");
      shape << setprecision(10) << "radius,figure,clairaut\n";
      vector<double> radii;
      for (int i = 1; i <= 100; i++) {
        radii.push_back(0.01 * i);
      }
      const auto first_order = model.ClairautFlattening(radii);
      for (size_t i = 0; i < radii.size(); i++) {
        shape << radii[i] << "," << reference.Flattening(radii[i]) << ","
              << first_order[i] << "\n";
      }
    }
  }

  const real_t tilt =
      sqrt(in_mantle(0) * in_mantle(0) + in_mantle(1) * in_mantle(1)) /
      in_mantle.Norml2();
  const real_t towards = atan2(in_mantle(1), in_mantle(0)) * 180.0 / M_PI;
  const real_t day = 86164.1;
  if (root) {
    cout << setprecision(6) << "\nThe state:\n"
         << "  the sea surface's level rises by              "
         << sea / g_mean * R << " m (the water to come " << eustatic << " m)\n"
         << "  the sea against the solid, at the surface     from "
         << -greatest[2] << " to " << greatest[1] << " m\n"
         << "  the greatest displacement at the surface      " << greatest[0]
         << " m\n"
         << "  the ocean, of the sphere                      "
         << area0 / (4.0 * M_PI) << " -> " << area / (4.0 * M_PI) << "\n"
         << "  the day is longer by                          "
         << -rate_change * day * 1e3 << " ms\n"
         << "  the axis moves against the mantle by          "
         << tilt * 180.0 / M_PI * 3600.0 << " arc seconds (" << tilt * R / 1e3
         << " km at the pole), towards longitude " << towards << " degrees\n"
         << "  the point the axis passes through moves by    "
         << centre_in_mantle.Norml2() * R << " m\n"
         << "  (the move to the mantle's frame: a turn of " << theta.Norml2()
         << " rad and a shift of " << shift.Norml2() * R << " m)\n";
  }
  // The geography is symmetric about the meridian of the sheet
  // (longitudes 90 and 270 degrees): the axis moves in it.
  check(abs(abs(towards) - 90.0) < 0.5, "the axis's meridian");
  if (melt > 0.0 && ice_height > 0.0) {
    check(rate_change < 0.0, "the day lengthens");
    check(sea > 0.0, "the sea surface's level rises");
    check(area > area0, "the ocean grows");
  }

  if (again) {
    begun = earth_like::Seconds();
    const bool solved_again = problem.Solve();
    const real_t moved = problem.SeaLevel() / sea - 1.0;
    if (root) {
      cout << setprecision(6) << "\nA further solve, from the state in the "
           << "mantle's frame: " << problem.Iterations() << " iterations, "
           << earth_like::Seconds() - begun << " s; the sea level's change "
           << moved << "\n";
    }
    // (The moved state is a solution to the mesh's error in the rigid
    // motion times the move, which on a graded mesh is a good part of
    // the displacement: the sea level then changes by a part in a
    // million, and by 1e-8 where the move is centimetres.)
    check(solved_again && problem.Iterations() <= 3 && abs(moved) < 1e-4,
          "a further solve changes nothing");
  }
  if (root) {
    cout << (failures == 0 ? "\nAll checks passed.\n" : "\nChecks FAILED.\n");
  }
  return failures == 0 ? 0 : 1;
}
