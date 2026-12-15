/*
  The rigid motions of an inner core as soft modes of the preconditioner
  (AddSoftRegionMotions), in parallel: the same body solved on the ranks
  of the world and by each rank alone, and the two compared.

  The body is the canned disc with an inner core (attributes 1 the inner
  core, 2 the fluid shell, 3 the mantle, 4 the buffer), the inner core
  and the fluid's outer wall elliptical by different amounts along one
  axis, as a mapping of the mesh. On such a body the inner core's
  rotation is no symmetry: it is held in orientation by its figure
  against the mantle's, weakly, and in place by the fluid's buoyancy.
  Its equilibrium potential and stress are solved for.

  The linear referential class with a profile fluid, under a load
  without a symmetry: solved with the inner core's motions left to the
  Krylov method, and with them given to the preconditioner. The two
  solutions are one, the second in fewer iterations, on the world's
  ranks as on one; and the solution, the fluid's shift and the soft
  modes' stiffness are those of one rank. On more than two ranks some
  hold nothing of the inner core.

  The gain is smaller here than on serial spaces
  (TestMappedProfileFluid, where the same solve takes a sixth of the
  iterations with the soft modes): the parallel spaces' preconditioner
  leaves less to the Krylov method to begin with.
*/

#include <functional>
#include <iostream>
#include <string>

#include "EquilibriumPotentialTestCommon.hpp"
#include "MixedProblemTestCommon.hpp"

using namespace mfem;
using namespace Calidore;
using equilibrium_potential_test::DtNDegree;
using equilibrium_potential_test::kG;
using equilibrium_potential_test::kR;

namespace {

int num_checks = 0;
int num_fails = 0;

void Check(double err, double tol, const std::string& what) {
  num_checks++;
  const bool ok = err <= tol;
  if (!ok) {
    num_fails++;
  }
  if (Mpi::Root()) {
    std::cout << (ok ? "  ok    " : "  FAIL  ") << what << ": " << err
              << " (tolerance " << tol << ")\n";
  }
}

double RelErr(double a, double b) { return std::abs(a - b) / std::abs(b); }

constexpr real_t kShape = 0.05;
constexpr real_t kInner = 1230.0 / 6371.0, kWall = 3483.0 / 6371.0;
constexpr real_t kRhoInner = 3.0, kRhoMantle = 1.0;
constexpr real_t kRhoFluidInner = 2.4, kRhoFluidOuter = 1.8;

// The inner core and the fluid's outer wall elliptical along one axis,
// by different amounts, the change of one into the other across the
// shell, and nothing at the surface.
void Shape(const Vector& x, Vector& xi) {
  const real_t r = x.Norml2();
  const real_t q0 = x(0) * x(0) - x(1) * x(1);
  const real_t q1 = 0.6 * q0;
  real_t change = 0.0;
  if (r <= kInner) {
    change = q0 / (kInner * kInner);
  } else if (r <= kWall) {
    const real_t t = (r - kInner) / (kWall - kInner);
    change = ((1.0 - t) * q0 + t * q1) / (r * r);
  } else if (r < kR) {
    const real_t t = (kR - r) / (kR - kWall);
    change = t * t * q1 / (r * r);
  }
  xi = x;
  xi *= 1.0 + kShape * change;
}

void Shift(const Vector& x, Vector& h) {
  Shape(x, h);
  h -= x;
}

// The radial model the body is near: the fluid's density linear in the
// square of the radius, and gravity from the mass within.
real_t FluidDensity(real_t r) {
  const real_t t = (r * r - kInner * kInner) / (kWall * kWall - kInner * kInner);
  return kRhoFluidInner + (kRhoFluidOuter - kRhoFluidInner) * t;
}

real_t Gravity(real_t r) {
  const int dim = 2;
  auto power = [](real_t x, int n) { return std::pow(x, n) / n; };
  const real_t slope =
      (kRhoFluidOuter - kRhoFluidInner) / (kWall * kWall - kInner * kInner);
  const real_t level = kRhoFluidInner - slope * kInner * kInner;
  real_t m = kRhoInner * power(std::min(r, kInner), dim);
  if (r > kInner) {
    const real_t x = std::min(r, kWall);
    m += level * (power(x, dim) - power(kInner, dim)) +
         slope * (power(x, dim + 2) - power(kInner, dim + 2));
  }
  if (r > kWall) {
    m += kRhoMantle * (power(r, dim) - power(kWall, dim));
  }
  return r > 0.0 ? 4.0 * M_PI * kG * m / r : 0.0;
}

// The fluid's density against the model's level (zero on the outer
// circle).
TabulatedProfile Profile(real_t outer) {
  auto level = [&](real_t r) {
    const int n = 400;
    real_t sum = 0.0;
    for (int i = 0; i < n; i++) {
      const real_t a = r + (kR - r) * i / n, b = r + (kR - r) * (i + 1) / n;
      sum += (b - a) * (Gravity(a) + 4.0 * Gravity(0.5 * (a + b)) + Gravity(b)) /
             6.0;
    }
    return -Gravity(kR) * std::log(outer) - sum;
  };
  std::vector<real_t> levels, densities;
  const int table = 800;
  for (int i = 0; i <= table; i++) {
    const real_t r = std::sqrt(kInner * kInner +
                               (kWall * kWall - kInner * kInner) * i / table);
    levels.push_back(level(r));
    densities.push_back(FluidDensity(r));
  }
  return TabulatedProfile(levels, densities);
}

real_t Load(const Vector& x) {
  const real_t r = x.Norml2();
  const real_t c = (std::cos(1.1) * x(0) + std::sin(1.1) * x(1)) / r;
  return 0.02 * (1.0 + 0.4 * x(0) / r + 0.5 * (2.0 * c * c - 1.0));
}

struct Found {
  bool solved = false, soft_solved = false, deflated = false;
  real_t u = 0.0, shift = 0.0, soft_against_free = 0.0;
  int iterations = 0, soft_iterations = 0;
  DenseMatrix stiffness;
};

Found Run(MPI_Comm comm) {
  const int dim = 2, order = 2;
  Found found;
  const std::string name = self_grav_test::ThreeLayerMeshFile(dim);
  Mesh serial(name.c_str(), 1, 1);
  Vector lo, hi;
  serial.GetBoundingBox(lo, hi);
  const real_t outer = hi.Normlinf();
  ParMesh parent(comm, serial);
  serial.Clear();
  Array<int> body_attr({1, 3}), complement_attr({2, 4}), core({2}), inner({1});
  ParSubMesh body = ParSubMesh::CreateFromDomain(parent, body_attr);
  ParSubMesh complement =
      ParSubMesh::CreateFromDomain(parent, complement_attr);
  H1_FECollection fec(order, dim), fec_p(order - 1, dim);
  ParFiniteElementSpace fes_u(&body, &fec, dim), fes_zeta(&parent, &fec),
      fes_c(&complement, &fec, dim), fes_p(&body, &fec_p),
      fes_x(&parent, &fec, dim);

  IdentityDiffeomorphism identity(dim);
  DisplacedDiffeomorphism map(identity);
  ParGridFunction h_parent(&fes_x), h_body(&fes_u), h_complement(&fes_c);
  VectorFunctionCoefficient shift(dim, Shift);
  h_parent.ProjectCoefficient(shift);
  h_body.ProjectCoefficient(shift);
  h_complement.ProjectCoefficient(shift);
  map.AddField(h_parent);
  map.AddField(h_body);
  map.AddField(h_complement);

  TabulatedProfile profile = Profile(outer);
  Vector densities(4);
  densities = 0.0;
  densities(0) = kRhoInner;
  densities(2) = kRhoMantle;
  PWConstCoefficient rho_physical(densities);
  JacobianCoefficient jacobian(map);
  ProductCoefficient rho(jacobian, rho_physical);

  EquilibriumPotential potential(fes_zeta, rho, {{core, &profile}}, kG,
                                 DtNDegree(dim), &map);
  Vector start(1);
  start = 2.1;
  potential.SetStartFromDensities(start);
  if (!potential.Solve()) {
    return found;
  }
  RadialContinuationOptions continuation;
  continuation.inner_wall_radius = kInner;
  auto E = NewRadialContinuation(fes_u, fes_c, core, kWall, kR, outer,
                                 continuation);
  auto load = AssembleReferenceLoad(fes_u, fes_c, *E, potential.Potential(), kG,
                                    {{core, &profile}}, nullptr, nullptr, &map);
  RigidBalanceOptions quiet;
  quiet.warn = 1.0;
  const std::vector<Array<int>> components{Array<int>({1}), Array<int>({3})};
  ReferenceEquilibriumStress stress(fes_u, fes_p, load, nullptr, nullptr, false,
                                    &components, quiet, &map);
  profile.SetDatum(stress.OptimalData()(0));

  ConstantCoefficient lambda(12.0), mu(12.0);
  IsotropicElasticTensorCoefficient Xi(dim, lambda, mu);
  RelabelledElasticTensorCoefficient relabelled(dim, Xi, map);
  ReferentialElasticRheology rheology(dim, relabelled, stress, map);
  GridFunctionCoefficient zeta0(&potential.Potential());
  Array<int> surface(body.bdr_attributes.Max());
  surface = 0;
  surface[body.bdr_attributes.Max() - 1] = 1;
  FunctionCoefficient sigma(Load);
  VectorConstantCoefficient zero(Vector({0.0, 0.0}));

  // The inner core's motions left to the Krylov method (`soft` false),
  // or given to the preconditioner.
  ParGridFunction free_u(&fes_u);
  for (const bool soft : {false, true}) {
    LinearQuasiStaticReferentialSelfGravitatingProblem problem(
        &fes_u, &fes_zeta, rheology, rho, kG, DtNDegree(dim), &zeta0);
    problem.SetProfileFluid(fes_c, *E, {ProfileRegion{core, &profile}});
    if (soft) {
      problem.AddSoftRegionMotions(inner);
    }
    problem.SetSurfaceLoad(sigma, surface);
    problem.SetRelTol(1e-12);
    problem.AssembleForce(0.0);
    const bool solved = problem.Solve();
    if (!soft) {
      found.solved = solved;
      free_u = problem.Displacement();
      found.u = free_u.ComputeL2Error(zero);
      found.shift = problem.ProfileFluidShifts()(0);
      found.iterations = problem.LastOuterIterations();
    } else {
      found.soft_solved = solved;
      ParGridFunction difference(&fes_u);
      difference = problem.Displacement();
      difference -= free_u;
      found.soft_against_free = difference.ComputeL2Error(zero) / found.u;
      found.soft_iterations = problem.LastOuterIterations();
      found.stiffness = problem.SoftModeStiffness();
      found.deflated = problem.SoftModesDeflated();
    }
  }
  return found;
}

}  // namespace

int main(int argc, char* argv[]) {
  Mpi::Init(argc, argv);
  Hypre::Init();

  const Found alone = Run(MPI_COMM_SELF);
  const Found together = Run(MPI_COMM_WORLD);

  Check(alone.solved && together.solved && alone.soft_solved &&
                together.soft_solved
            ? 0.0
            : 1.0,
        0.0, "the linear class, an inner core that is no circle: solves");
  Check(RelErr(together.u, alone.u), 1e-8, "the inner core free: |u|");
  Check(RelErr(together.shift, alone.shift), 1e-8,
        "the inner core free: the fluid's shift");
  Check(alone.deflated && together.deflated ? 0.0 : 1.0, 0.0,
        "the soft modes: their stiffness is positive definite, and the "
        "preconditioner corrected");
  Check(together.soft_against_free, 1e-7,
        "the soft modes: u against the free solve");
  Check(alone.soft_against_free, 1e-7,
        "the soft modes, one rank: u against the free solve");
  Check(together.soft_iterations, 0.9 * together.iterations,
        "the soft modes: iterations, against nine tenths of the free "
        "solve's");
  Check(alone.soft_iterations, 0.9 * alone.iterations,
        "the soft modes, one rank: iterations, against nine tenths of the "
        "free solve's");
  // The soft modes' stiffness W^T K W. The motions are made independent
  // in the order they are given and of unit size in the dof vector's
  // measure, which does not depend on the ranks.
  DenseMatrix difference(together.stiffness);
  difference -= alone.stiffness;
  Check(difference.FNorm() / alone.stiffness.FNorm(), 1e-6,
        "the soft modes: their stiffness");

  if (Mpi::Root()) {
    std::cout << "iterations: the inner core free " << together.iterations
              << " (one rank " << alone.iterations << "), with the soft modes "
              << together.soft_iterations << " (one rank "
              << alone.soft_iterations << "); their stiffness W^T K W:\n";
    together.stiffness.Print(std::cout, 6);
    std::cout << num_checks - num_fails << " of " << num_checks
              << " checks passed.\n";
  }
  return num_fails == 0 ? 0 : 1;
}
