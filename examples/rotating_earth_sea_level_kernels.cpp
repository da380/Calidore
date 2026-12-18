/******************************************************************************
## The kernels of a sea level on a rotating Earth-like body

What a measurement of the sea is sensitive to: one adjoint solve, and
from it the measurement's derivative in the ice at every place on the
land and in the mantle's shear modulus at every point of the mantle.

The body, its reference state and the geography are those of
rotating_earth_melting_ice: the southern ice sheet has melted into the
ocean, the rate of rotation and its axis are unknowns, the shores are
free. The measurement is the sea surface's rise against the solid's, a
mean over a patch of open ocean at 45 degrees north on the sheet's
meridian (QuasiStaticSelfGravitatingProblem::SeaRise()): what a tide
gauge there would read.

The adjoint state is one solve with the tangent made at the state found,
the measurement's derivative in the state as its load on every row
(SolveTangent()). The tangent is symmetric, so this is the forward
problem's linear solve again, and costs a fraction of the forward solve.
From it:

- the kernel of the ice (IceKernel()): metres at the patch for a metre
  of ice over a unit of area, on the land. On the sea it is nothing: ice
  put there floats;
- the kernel of the mantle's shear modulus at fixed bulk modulus
  (LawKernel()), which asks the law for nothing but its stress with the
  modulus moved: metres at the patch for the modulus greater by its own
  size over a unit of volume.

Then the second order: the measurement's second derivative along a
change of the two together (that cap 200 m thick, the shear modulus two
per cent greater), a Hessian on a vector. It is two solves more with
the same tangent: the state's derivative along the change
(IceLoad(), LawLoad()), and the adjoint state's, whose load has the
measurement's second derivative in the state
(SeaRiseSecondDerivative()), the tangent's derivative along the state's
on the adjoint state (TangentDerivative(): the third variation of the
functional itself, every term's own, for which no tangent is made) and
along the coefficients' (IceTangentLoad(), LawTangentLoad()); then the
first order's kernels with the adjoint state's derivative, and their
own derivatives along the state's (IceKernelDerivative(),
LawKernelDerivative()).

The program checks itself and returns 1 if a check fails:

- each kernel against differences of the residual at the state held,
  for a cap of ice on the low-latitude continent and for the shear
  modulus scaled everywhere (a kernel is minus the adjoint state on the
  residual's derivative);
- a Taylor test: the state found again with that change and with half
  of it, and the measurement's change against the kernels' first order,
  and against the first and the second.

The second order does not take the whole of the remainder here, and
what is left falls as the square of the change, not as its cube. The
second derivative is with the ocean's function the state's: the body
has shores and grounding lines, they move with the change, and that is
of the second order too (on a body with an ocean and no shore the
remainder after the second order falls as the cube: the library's
tests have it). The program prints how much is left.

One source serves the serial and the parallel build.

---
### Output

With -out, for figures: <prefix>.surface.<rank>.csv, the ice's kernel at
points of the surface (the direction, the sea floor's depth, the kernel,
the patch's weight, and the kernel's change along the second order's
change: the Hessian on that vector, as a kernel); <prefix>.section.<rank>.csv,
the shear modulus's kernel and its change at the law's points within a
slab about the meridian plane of the sheet and the patch.

---
### Command-Line Options

Options (defaults in brackets):
  -m      mesh [../data/earth_fluidcore_3d.msh]; see
          rotating_earth_melting_ice for finer ones.
  -o      polynomial order [2].
  -r      uniform refinements [0].
  -taylor the Taylor test, which solves again [on].
  -out    prefix of the files for figures [none].
  -slab   half-width of the section's slab, in radii [0.04].
******************************************************************************/

#include <cmath>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>

#include "Calidore.hpp"
#include "analytic_geography.hpp"
#include "earth_like_reference.hpp"
#include "mfem.hpp"

using namespace std;
using namespace mfem;
using namespace Calidore;

namespace {

using Rows = QuasiStaticSelfGravitatingProblem::StateRows;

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

// to + a rows, row by row.
void AddTo(Rows& to, real_t a, const Rows& rows) {
  to.u.Add(a, rows.u);
  to.zeta.Add(a, rows.zeta);
  if (to.gamma.Size() > 0) {
    to.gamma.Add(a, rows.gamma);
  }
  if (to.omega.Size() > 0) {
    to.omega.Add(a, rows.omega);
  }
  to.sea += a * rows.sea;
}

// a - b, row by row.
Rows Difference(const Rows& a, const Rows& b) {
  Rows d = a;
  d.u -= b.u;
  d.zeta -= b.zeta;
  d.gamma -= b.gamma;
  d.omega -= b.omega;
  d.sea -= b.sea;
  return d;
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
  real_t slab = 0.04;
  bool taylor = true;
  OptionsParser args(argc, argv);
  args.AddOption(&mesh_file, "-m", "--mesh", "Mesh file.");
  args.AddOption(&options.order, "-o", "--order", "Polynomial order.");
  args.AddOption(&options.refinements, "-r", "--refine",
                 "Uniform refinements.");
  args.AddOption(&taylor, "-taylor", "--taylor", "-no-taylor", "--no-taylor",
                 "The Taylor test, which solves again.");
  args.AddOption(&output, "-out", "--output",
                 "Prefix of the files for figures (none if empty).");
  args.AddOption(&slab, "-slab", "--slab", "Half-width of the section's slab.");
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

  double begun = earth_like::Seconds();
  earth_like::Reference reference(mesh_file, options);
  const earth_like::Model& model = reference.model;
  const real_t R = model.units.length;
  const int dim = 3;

  // The geography; the ice before with the southern sheet and now
  // without it, and with a cap on the low-latitude continent whose
  // height is one of the two coefficients moved here.
  FunctionCoefficient depth([R](const Vector& x) {
    Vector n(x);
    n /= n.Norml2();
    return analytic_geography::SeaFloorDepth(n.GetData()) / R;
  });
  const real_t rho_ice = model.ice;
  const auto cap_shape = [](const Vector& x) {
    Vector n(x);
    n /= n.Norml2();
    return analytic_geography::Bump(n.GetData(), 0.5 * M_PI, 0.5 * M_PI, 0.15,
                                    2.0, 1.0);
  };
  real_t cap_height = 0.0;  // metres
  FunctionCoefficient ice_before([=](const Vector& x) {
    Vector n(x);
    n /= n.Norml2();
    return rho_ice *
           (analytic_geography::PolarIce(n.GetData()) +
            analytic_geography::SouthernIce(n.GetData(), 2500.0)) /
           R;
  });
  FunctionCoefficient ice_now([&](const Vector& x) {
    Vector n(x);
    n /= n.Norml2();
    return rho_ice *
           (analytic_geography::PolarIce(n.GetData()) +
            cap_height * cap_shape(x)) /
           R;
  });
  // The cap as a change of the ice for a metre of its height.
  FunctionCoefficient cap_change(
      [&](const Vector& x) { return rho_ice * cap_shape(x) / R; });
  const real_t f = reference.Flattening(1.0), m = model.RotationNumber();
  const real_t g_equator = model.Mass() * (1.0 + f / 3.0 - 1.5 * m);
  FunctionCoefficient gravity([=](const Vector& x) {
    const real_t s = x(2) / x.Norml2();
    return g_equator * (1.0 + (2.5 * m - f) * s * s);
  });
  // The mantle's shear modulus: the model's times a factor, plus a
  // uniform shift (the move the law's kernel asks for); the bulk modulus
  // held.
  real_t shear_factor = 1.0, shear_shift = 0.0;
  const auto shear_at = [&](real_t r) {
    return shear_factor * model.Mu(r) + shear_shift;
  };
  FunctionCoefficient mu([&](const Vector& x) { return shear_at(x.Norml2()); });
  FunctionCoefficient lambda([&](const Vector& x) {
    const real_t r = x.Norml2();
    return model.Kappa(r) - 2.0 * shear_at(r) / 3.0;
  });
  FunctionCoefficient model_mu(
      [&](const Vector& x) { return model.Mu(x.Norml2()); });
  IsotropicElasticTensorCoefficient moduli(dim, lambda, mu);
  QuadraticMaterialLaw law(dim, moduli, reference.cauchy.get());
  Array<int> surface(reference.body->bdr_attributes.Max());
  surface = 0;
  surface[reference.body->bdr_attributes.Max() - 1] = 1;
  // A problem with the coefficients as they stand when it is made.
  const auto make = [&] {
    auto p = make_unique<QuasiStaticSelfGravitatingProblem>(
        reference.fes_u.get(), reference.fes_zeta.get(), reference.fes_c.get(),
        *reference.continuation, law, *reference.mantle_mesh, reference.G,
        options.dtn_degree, &reference.Map());
    p->SetRotation(reference.omega);
    p->SetProfileFluid({{reference.core, reference.profile.get()}},
                       reference.potential->Potential());
    p->SetOcean(depth, gravity, model.water, surface);
    p->SetIce(ice_before, ice_now);
    p->Options().refresh_contraction = 0.0;
    p->Options().eliminate_fluid_border = true;
    p->Options().rel_tol = 1e-9;
    p->Options().floor_tol = 1e-3;
    return p;
  };

  // The measurement: the mean of the sea's rise over a patch at 45
  // degrees north, longitude 270; in metres.
  const auto patch_at = [](const Vector& x) {
    const real_t c = (-x(1) + x(2)) / (sqrt(2.0) * x.Norml2());
    const real_t d = acos(min(1.0, max(-1.0, c)));
    return exp(-0.5 * (d / 0.12) * (d / 0.12));
  };
  real_t patch_weight = 1.0;
  FunctionCoefficient patch(patch_at);
  FunctionCoefficient mean(
      [&](const Vector& x) { return patch_at(x) / patch_weight; });

  auto problem = make();
  const bool solved = problem->Solve();
  const real_t forward_seconds = earth_like::Seconds() - begun;
  patch_weight = problem->SurfaceIntegral(patch);
  const real_t rise = problem->SeaRise(mean) * R;
  Rows state, measured, adjoint;
  problem->GetState(state);
  problem->SeaRiseDerivative(mean, measured);
  begun = earth_like::Seconds();
  const bool adjoint_solved = problem->SolveTangent(measured, adjoint);
  const real_t adjoint_seconds = earth_like::Seconds() - begun;
  const auto defect = problem->LastTangentDefect();
  check(solved, "the forward solve");
  check(adjoint_solved, "the adjoint solve");
  check(problem->TangentIsSymmetric(), "the tangent's symmetry");

  // The kernels, and two whole numbers from them.
  begun = earth_like::Seconds();
  auto ice_kernel = problem->IceKernel(adjoint);
  QuadratureFunction shear_kernel;
  problem->LawKernel(
      adjoint, [&](real_t h) { shear_shift = h; }, 1e-3, shear_kernel);
  ConstantCoefficient one(1.0);
  const real_t ice_everywhere = problem->IceDerivative(adjoint, one) * rho_ice;
  const real_t cap_by_kernel = problem->IceDerivative(adjoint, cap_change) * R;
  const real_t shear_by_kernel =
      problem->LawIntegral(shear_kernel, model_mu) * R;
  const real_t kernel_seconds = earth_like::Seconds() - begun;
  if (root) {
    cout << setprecision(8) << "The mesh: " << reference.elements
         << " elements, order " << options.order << ", " << Ranks()
         << " ranks; unknowns of the displacement "
         << reference.displacement_unknowns << ", of the potential "
         << reference.potential_unknowns
         << "\nThe state (with the reference): " << forward_seconds
         << " s; the sea's rise over the patch " << rise
         << " m\nThe adjoint state: " << adjoint_seconds
         << " s (the tangent on it off the measurement's derivative by "
         << defect.u << " in the displacement's row, " << defect.zeta
         << " in the potential's, " << defect.borders
         << " in the borders')\nThe kernels: " << kernel_seconds << " s\n\n"
         << "At the patch, in metres:\n"
         << "  a metre of ice more on all the land aground      "
         << ice_everywhere << "\n"
         << "  a metre of the cap on the low-latitude continent "
         << cap_by_kernel << "\n"
         << "  the shear modulus greater by its own size        "
         << shear_by_kernel << "\n";
  }

  // The kernels against the residual's differences at the state held.
  // (In ice aground the residual is affine, and one difference is its
  // derivative; the cap is put on from nothing.)
  const auto residual_now = [&] {
    auto q = make();
    q->SetState(state);
    Rows r;
    q->Residual(r);
    return r;
  };
  const Rows held = residual_now();
  cap_height = 1.0;
  const real_t cap_by_residual =
      -problem->Pair(adjoint, Difference(residual_now(), held)) * R;
  cap_height = 0.0;
  const real_t eps = 1e-4;
  shear_factor = 1.0 + eps;
  const Rows stiffer = residual_now();
  shear_factor = 1.0 - eps;
  const real_t shear_by_residual =
      -problem->Pair(adjoint, Difference(stiffer, residual_now())) /
      (2.0 * eps) * R;
  shear_factor = 1.0;
  if (root) {
    cout << "\nBy differences of the residual at the state held: the cap "
         << cap_by_residual << " (apart by "
         << abs(cap_by_kernel / cap_by_residual - 1.0)
         << "), the shear modulus " << shear_by_residual << " (apart by "
         << abs(shear_by_kernel / shear_by_residual - 1.0) << ")\n";
  }
  check(abs(cap_by_kernel - cap_by_residual) < 1e-6 * abs(cap_by_residual),
        "the ice's kernel against the residual's differences");
  check(abs(shear_by_kernel - shear_by_residual) <
            1e-5 * abs(shear_by_residual),
        "the shear modulus's kernel against the residual's differences");

  // The second order: the measurement's second derivative along the
  // cap 200 m thick with the shear modulus two per cent greater. Two
  // solves more with the tangent at the state found: the state's
  // derivative along that change, and the adjoint state's, whose load
  // has the tangent's derivative along the state's (the third
  // variation of the functional, here every term's own: no tangent is
  // made for it) and along the coefficients'.
  const real_t more_ice = 200.0, stiffening = 0.02;
  FunctionCoefficient ice_direction([&](const Vector& x) {
    return more_ice * rho_ice * cap_shape(x) / R;
  });
  FunctionCoefficient shear_direction(
      [&](const Vector& x) { return stiffening * model.Mu(x.Norml2()); });
  const function<void(real_t)> move_shear = [&](real_t h) { shear_shift = h; };
  const real_t first_order =
      more_ice * cap_by_kernel + stiffening * shear_by_kernel;
  real_t second_order = 0.0;
  // (Kept for the figures: the kernels' change along the change.)
  Rows state_change, adjoint_change;
  QuadratureFunction with_change, along_state;
  {
    begun = earth_like::Seconds();
    Rows load, part, adjoint_load;
    problem->IceLoad(ice_direction, load);
    problem->LawLoad(move_shear, 1e-3, shear_direction, part);
    AddTo(load, 1.0, part);
    AddTo(load, -2.0, Rows(load));
    const bool state_solved = problem->SolveTangent(load, state_change);
    const real_t state_seconds = earth_like::Seconds() - begun;
    begun = earth_like::Seconds();
    ThirdVariationOptions itself;
    itself.method = ThirdVariationOptions::Method::Exact;
    problem->SeaRiseSecondDerivative(mean, state_change, adjoint_load);
    problem->TangentDerivative(state_change, adjoint, part, itself);
    AddTo(adjoint_load, -1.0, part);
    const real_t third_seconds = earth_like::Seconds() - begun;
    problem->IceTangentLoad(adjoint, ice_direction, part);
    AddTo(adjoint_load, -1.0, part);
    problem->LawTangentLoad(adjoint, move_shear, 1e-3, shear_direction, part);
    AddTo(adjoint_load, -1.0, part);
    begun = earth_like::Seconds();
    const bool adjoint_solved_again =
        problem->SolveTangent(adjoint_load, adjoint_change);
    const real_t second_seconds = earth_like::Seconds() - begun;
    const auto second_defect = problem->LastTangentDefect();
    // The first order's kernels with the adjoint state's derivative,
    // and their own derivatives along the state's. (Neither kernel
    // changes with its own coefficient: the residual is affine in ice
    // aground and in the modulus.)
    problem->LawKernel(adjoint_change, move_shear, 1e-3, with_change);
    problem->LawKernelDerivative(adjoint, state_change, move_shear, 1e-3,
                                 along_state);
    auto ice_along_state = problem->IceKernelDerivative(adjoint, state_change);
    ProductCoefficient ice_along(*ice_along_state, ice_direction);
    const real_t parts[4] = {
        problem->IceDerivative(adjoint_change, ice_direction) * R,
        problem->SurfaceIntegral(ice_along) * R,
        problem->LawIntegral(with_change, shear_direction) * R,
        problem->LawIntegral(along_state, shear_direction) * R};
    second_order = parts[0] + parts[1] + parts[2] + parts[3];
    if (root) {
      cout << "\nThe second order along the cap " << more_ice
           << " m thick with the shear modulus " << stiffening
           << " greater: the state's derivative " << state_seconds
           << " s, the tangent's derivative on the adjoint state "
           << third_seconds << " s ("
           << (problem->ThirdVariationIsWhole()
                   ? "the third variation itself, no tangent made"
                   : "a part of it by differences of the tangent")
           << "), the adjoint state's derivative " << second_seconds
           << " s (off its load by " << second_defect.zeta
           << " in the potential's row, " << second_defect.borders
           << " in the borders')\n  the first derivative " << first_order
           << " m, the second " << second_order
           << " m (with the adjoint state's derivative: the ice "
           << parts[0] << ", the modulus " << parts[2]
           << "; the kernels' own along the state's: " << parts[1] << ", "
           << parts[3] << ")\n";
    }
    check(state_solved, "the state's derivative");
    check(adjoint_solved_again, "the adjoint state's derivative");
  }

  if (taylor) {
    // The state found again with the whole change and with half of it:
    // the measurement's change less its first order, and less its
    // first and second.
    real_t after_first[2], after_second[2], seconds[2];
    bool solved_again = true;
    for (int k = 0; k < 2; k++) {
      const real_t t = k == 0 ? 1.0 : 0.5;
      cap_height = t * more_ice;
      shear_factor = 1.0 + t * stiffening;
      begun = earth_like::Seconds();
      auto again = make();
      solved_again = again->Solve() && solved_again;
      seconds[k] = earth_like::Seconds() - begun;
      const real_t change = again->SeaRise(mean) * R - rise;
      after_first[k] = change - t * first_order;
      after_second[k] = after_first[k] - 0.5 * t * t * second_order;
      if (root) {
        cout << (k == 0 ? "\nThe state found again with the change ("
                        : "With half of it (")
             << seconds[k] << " s): the sea at the patch changes by " << change
             << " m; less the first order " << after_first[k]
             << " m; less the second as well " << after_second[k] << " m\n";
      }
    }
    cap_height = 0.0;
    shear_factor = 1.0;
    if (root) {
      cout << "  as the change is halved the remainder falls by "
           << abs(after_first[0] / after_first[1])
           << " after the first order and by "
           << abs(after_second[0] / after_second[1])
           << " after the second: the second order takes "
           << 1.0 - abs(after_second[1] / after_first[1])
           << " of it, and what is left is of the second order still, the "
              "shores' and the grounding lines' moving, which this second "
              "derivative, with the ocean's function the state's, has not\n";
    }
    check(solved_again, "the solves with the coefficients moved");
    check(abs(after_first[0]) < 2e-2 * abs(first_order), "the Taylor test");
    // (The measurement is no twice differentiable function of the
    // coefficients where a shore moves; the second order is to take a
    // good part of the remainder, and with the right sign.)
    check(abs(after_second[0]) < 0.7 * abs(after_first[0]) &&
              abs(after_second[1]) < 0.7 * abs(after_first[1]) &&
              after_second[1] * after_first[1] > 0.0,
          "the Taylor test with the second order");
  }

  // The kernels at points, for figures.
  if (output[0] != '\0') {
    {
      ofstream file(string(output) + ".surface." +
                         to_string(Rank()) + ".csv");
      file << setprecision(10)
           << "x,y,z,depth,ice_kernel,patch,ice_kernel_change\n";
      // The ice's kernel's change along the change: the kernel with the
      // adjoint state's derivative, and its own along the state's.
      auto second_with = problem->IceKernel(adjoint_change);
      auto second_along = problem->IceKernelDerivative(adjoint, state_change);
      auto* body = reference.body.get();
      Vector X, n(3);
      for (int be = 0; be < body->GetNBE(); be++) {
        if (!surface[body->GetBdrAttribute(be) - 1]) {
          continue;
        }
        auto* T = body->GetBdrElementTransformation(be);
        // (Inside each element: the kernel is of the element's rule, with
        // the shore where the rule has it.)
        const IntegrationRule& rule = IntRules.Get(T->GetGeometryType(), 4);
        for (int q = 0; q < rule.GetNPoints(); q++) {
          const IntegrationPoint& ip = rule.IntPoint(q);
          T->SetIntPoint(&ip);
          T->Transform(ip, X);
          n = X;
          n /= n.Norml2();
          T->SetIntPoint(&ip);
          const real_t value = ice_kernel->Eval(*T, ip);
          T->SetIntPoint(&ip);
          real_t change = second_with->Eval(*T, ip);
          T->SetIntPoint(&ip);
          change += second_along->Eval(*T, ip);
          file << n(0) << "," << n(1) << "," << n(2) << ","
               << analytic_geography::SeaFloorDepth(n.GetData()) << ","
               << rho_ice * value << "," << patch_at(n) << ","
               << rho_ice * change << "\n";
        }
      }
    }
    // The shear modulus's kernel at the law's points near the plane x = 0.
    {
      ofstream file(string(output) + ".section." +
                         to_string(Rank()) + ".csv");
      file << setprecision(10) << "x,y,z,shear_kernel,shear_kernel_change\n";
      auto& space = problem->LawSpace();
      auto* body = reference.body.get();
      Vector X;
      int point = 0;
      for (int e = 0; e < body->GetNE(); e++) {
        auto* T = body->GetElementTransformation(e);
        const IntegrationRule& rule = space.GetIntRule(e);
        for (int q = 0; q < rule.GetNPoints(); q++, point++) {
          const IntegrationPoint& ip = rule.IntPoint(q);
          T->SetIntPoint(&ip);
          T->Transform(ip, X);
          if (abs(X(0)) < slab) {
            // By the relative change: mu K, in metres.
            file << X(0) << "," << X(1) << "," << X(2) << ","
                 << model.Mu(X.Norml2()) * shear_kernel(point) * R << ","
                 << model.Mu(X.Norml2()) *
                        (with_change(point) + along_state(point)) * R
                 << "\n";
          }
        }
      }
    }
  }
  if (root) {
    cout << (failures == 0 ? "\nAll checks passed.\n" : "\nChecks FAILED.\n");
  }
  return failures == 0 ? 0 : 1;
}
