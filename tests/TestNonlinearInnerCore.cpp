#include <numbers>

#include "MixedProblemTestCommon.hpp"
#include "NonlinearTestCommon.hpp"
#include "TestCommon.hpp"

/*
  Gates for a body with an inner core in the deformation classes with a
  profile fluid: a fluid shell between two solids, the displacement
  continued through it from both walls
  (RadialContinuationOptions::inner_wall_radius), and the inner core's
  rotations, which cost nothing, removed (AddRegionRotations).

  The canned disc with an inner core (ThreeLayerMeshFile: attributes 1
  the inner core, 2 the fluid shell, 3 the mantle, 4 the buffer). The
  model is radial: a dense inner core, a neutral fluid whose density
  falls outwards, a uniform mantle; the solids have the hydrostatic
  stress of the model (RadialHydrostaticBackground) and the quadratic
  law about it; the fluid's profile is the model's density against the
  model's level, with the datum that makes its pressure the model's at
  the outer wall.

  - The reference is a solution without load.
  - Away from the reference the residual is the derivative of the
    energy and the tangent the derivative of the residual.
  - The first Newton step is the linear class's solution.
  - Under a load the solve converges, the fluid's mass is kept, and the
    two linear solves (the fields eliminated, the border eliminated)
    give one state.

  The linear class on a body of this kind is held to an independent
  radial solver by the Love-number benchmark (the model inner_core with
  -profile-fluid), in three dimensions. There is no independent
  calculation at finite amplitude with an inner core yet.
*/

namespace {

using namespace self_grav_test;
using nonlinear_test::SmoothField;

constexpr double kGravity = 1.0;
constexpr double kRhoInner = 3.0, kRhoMantle = 1.0;
constexpr double kRhoFluidInner = 2.4, kRhoFluidOuter = 1.8;
constexpr double kBulk = 25.0 / 3.0, kShear = 5.0;
constexpr int kDegree = 16;

double FluidDensityAt(double r) {
  const double t = (r * r - kRIcb * kRIcb) / (kRCmb * kRCmb - kRIcb * kRIcb);
  return kRhoFluidInner + (kRhoFluidOuter - kRhoFluidInner) * t;
}

double ModelDensityAt(double r) {
  return r < kRIcb ? kRhoInner : r < kRCmb ? FluidDensityAt(r) : kRhoMantle;
}

struct InnerCoreBody {
  int dim;
  Mesh parent;
  Array<int> body_attr{1, 3}, complement_attr{2, 4}, core{2}, inner{1};
  SubMesh body, complement;
  H1_FECollection fec;
  FiniteElementSpace fes_u, fes_zeta, fes_c;
  double r_out;
  RadialHydrostaticBackground bg;
  QuadraticMaterialLaw law;
  PWConstCoefficient rho_solid;
  std::unique_ptr<TabulatedProfile> profile;
  std::unique_ptr<EquilibriumPotential> potential;
  std::unique_ptr<SparseMatrix> E;
  Array<int> surface;

  static double OuterRadius(Mesh& mesh) {
    Vector lo, hi;
    mesh.GetBoundingBox(lo, hi);
    return hi.Normlinf();
  }
  static PWConstCoefficient SolidDensity() {
    Vector values(4);
    values = 0.0;
    values(0) = kRhoInner;
    values(2) = kRhoMantle;
    return PWConstCoefficient(values);
  }

  InnerCoreBody(int dim_, int order)
      : dim(dim_),
        parent(ThreeLayerMeshFile(dim_).c_str(), 1, 1),
        body(SubMesh::CreateFromDomain(parent, body_attr)),
        complement(SubMesh::CreateFromDomain(parent, complement_attr)),
        fec(order, dim_),
        fes_u(&body, &fec, dim_),
        fes_zeta(&parent, &fec),
        fes_c(&complement, &fec, dim_),
        r_out(OuterRadius(parent)),
        bg(dim_, ModelDensityAt, [](double) { return kBulk; },
           [](double r) { return r < kRIcb || r > kRCmb ? kShear : 0.0; },
           kGravity, 1.0),
        law(dim_, bg.ElasticTensor(), &bg.EquilibriumStress()),
        rho_solid(SolidDensity()) {
    // The model's level at a radius: by quadrature of its gravity, from
    // the surface inwards. Outside the body the potential is -G M / r in
    // three dimensions; in two, g(1) log(r / r_out), zero on the outer
    // circle.
    auto level = [this](double r) {
      const int n = 400;
      double sum = 0.0;
      for (int i = 0; i < n; i++) {
        const double a = r + (1.0 - r) * i / n, b = r + (1.0 - r) * (i + 1) / n;
        sum += (b - a) *
               (bg.GravityAt(a) + 4.0 * bg.GravityAt(0.5 * (a + b)) +
                bg.GravityAt(b)) /
               6.0;
      }
      return (dim == 3 ? -bg.GravityAt(1.0)
                       : -bg.GravityAt(1.0) * std::log(r_out)) - sum;
    };
    std::vector<real_t> levels, densities;
    const int table = 400;
    for (int i = 0; i <= table; i++) {
      const double r2 = kRIcb * kRIcb +
                        (kRCmb * kRCmb - kRIcb * kRIcb) * i / table;
      const double r = std::sqrt(r2);
      levels.push_back(level(r));
      densities.push_back(FluidDensityAt(r));
    }
    profile = std::make_unique<TabulatedProfile>(levels, densities);
    profile->SetDatum(bg.PressureAt(kRCmb) -
                      profile->Pressure0(profile->HighestLevel()));
    potential = std::make_unique<EquilibriumPotential>(
        fes_zeta, rho_solid, std::vector<ProfileRegion>{{core, profile.get()}},
        kGravity, kDegree);
    Vector start(1);
    start = 0.5 * (kRhoFluidInner + kRhoFluidOuter);
    potential->SetStartFromDensities(start);
    EXPECT_TRUE(potential->Solve());
    RadialContinuationOptions options;
    options.inner_wall_radius = kRIcb;
    E = NewRadialContinuation(fes_u, fes_c, core, kRCmb, 1.0, r_out, options);
    surface = SurfaceMarker(body);
  }

  std::unique_ptr<NonlinearSelfGravitatingProblem> Problem(
      Coefficient* sigma = nullptr) {
    auto p = std::make_unique<NonlinearSelfGravitatingProblem>(
        &fes_u, &fes_zeta, &fes_c, *E, law, bg.Density(), kGravity, kDegree);
    p->SetProfileFluid({{core, profile.get()}}, potential->Potential());
    p->AddRegionRotations(inner);
    if (sigma) {
      p->SetSurfaceLoad(*sigma, surface);
    }
    return p;
  }
};

double RelDiff(const Vector& a, const Vector& b) {
  Vector d(a);
  d -= b;
  return d.Norml2() / b.Norml2();
}

double Load(const Vector& x) {
  const double c = x[x.Size() - 1] / x.Norml2();
  return 0.02 * (1.0 + 0.5 * (2.0 * c * c - 1.0));
}

}  // namespace

TEST(NonlinearInnerCore, TheReferenceIsASolutionWithoutLoad) {
  InnerCoreBody b(2, 2);
  auto p = b.Problem();
  Vector r_u, r_zeta, r_gamma;
  p->Residual(r_u, r_zeta, r_gamma);
  EXPECT_LT(r_u.Normlinf(), 1e-10);
  EXPECT_LT(r_zeta.Normlinf(), 1e-10);
  ASSERT_EQ(r_gamma.Size(), 1);
  EXPECT_LT(std::abs(r_gamma(0)), 1e-12);
  // The shell's mass on the mesh against the model's.
  double mass = 0.0;
  const int n = 2000;
  for (int i = 0; i < n; i++) {
    const double r = kRIcb + (kRCmb - kRIcb) * (i + 0.5) / n;
    mass += 2.0 * std::numbers::pi * r * FluidDensityAt(r) * (kRCmb - kRIcb) / n;
  }
  EXPECT_NEAR(p->FluidMasses()(0) / mass, 1.0, 2e-3);
}

TEST(NonlinearInnerCore, ResidualAndTangentByDifferences) {
  const int dim = 2;
  InnerCoreBody b(dim, 2);
  FunctionCoefficient sigma(Load);
  auto p = b.Problem(&sigma);
  VectorFunctionCoefficient u_c(
      dim, [](const Vector& x, Vector& u) { SmoothField(x, u, 0.02, 0.3); });
  VectorFunctionCoefficient v_c(
      dim, [](const Vector& x, Vector& u) { SmoothField(x, u, 1.0, 1.1); });
  VectorFunctionCoefficient w_c(
      dim, [](const Vector& x, Vector& u) { SmoothField(x, u, 1.0, 2.7); });
  FunctionCoefficient z_c([](const Vector& x) {
    return 0.05 * std::sin(1.7 * x[0] + 0.4) * std::cos(1.1 * x[1] - 0.2);
  });
  FunctionCoefficient chi_c([](const Vector& x) {
    return std::cos(1.3 * x[0] - 0.6) * std::sin(0.9 * x[1] + 0.5);
  });
  FunctionCoefficient psi_c(
      [](const Vector& x) { return std::sin(0.8 * x[0] + 1.9 * x[1]); });
  GridFunction u0(&b.fes_u), v(&b.fes_u), w(&b.fes_u);
  GridFunction z0(&b.fes_zeta), chi(&b.fes_zeta), psi(&b.fes_zeta);
  u0.ProjectCoefficient(u_c);
  v.ProjectCoefficient(v_c);
  w.ProjectCoefficient(w_c);
  z0.ProjectCoefficient(z_c);
  z0 += p->ReferencePotential();
  chi.ProjectCoefficient(chi_c);
  psi.ProjectCoefficient(psi_c);
  const double gamma0 = 0.03, v_gamma = 0.7, w_gamma = -1.3;
  auto set = [&](double step, const GridFunction& du, const GridFunction& dz,
                 double dgamma) {
    p->Displacement() = u0;
    p->Displacement().Add(step, du);
    p->Potential() = z0;
    p->Potential().Add(step, dz);
    p->LevelShifts()(0) = gamma0 + step * dgamma;
  };
  const double h = 1e-4;
  auto derivative = [&](const GridFunction& du, const GridFunction& dz,
                        double dgamma, auto&& value) {
    auto at = [&](double step) {
      set(step, du, dz, dgamma);
      return value();
    };
    return (8.0 * (at(h) - at(-h)) - (at(2.0 * h) - at(-2.0 * h))) /
           (12.0 * h);
  };
  set(0.0, v, chi, v_gamma);
  Vector r_u, r_zeta, r_gamma;
  p->Residual(r_u, r_zeta, r_gamma);
  const double pairing = r_u * v + r_zeta * chi + r_gamma(0) * v_gamma;
  const double dE = derivative(v, chi, v_gamma, [&] { return p->Energy(); });
  EXPECT_NEAR(dE, pairing, 1e-6 * std::abs(pairing));

  set(0.0, v, chi, v_gamma);
  auto& tangent = p->Tangent();
  Vector k_u, k_zeta;
  tangent.ApplyBlockOperator(w, psi, k_u, k_zeta);
  k_u.Add(w_gamma, tangent.ProfileFluidColumnU(0));
  k_zeta.Add(w_gamma, tangent.ProfileFluidColumnZeta(0));
  const double k_gamma = tangent.ProfileFluidColumnU(0) * w +
                         tangent.ProfileFluidColumnZeta(0) * psi +
                         tangent.ProfileFluidBlock()(0, 0) * w_gamma;
  const double vKw = k_u * v + k_zeta * chi + k_gamma * v_gamma;
  const double dr = derivative(w, psi, w_gamma, [&] {
    Vector a_u, a_zeta, a_gamma;
    p->Residual(a_u, a_zeta, a_gamma);
    return a_u * v + a_zeta * chi + a_gamma(0) * v_gamma;
  });
  EXPECT_NEAR(dr, vKw, 1e-6 * std::abs(vKw));
  std::cout << "dE " << dE << " against " << pairing << "; v K w " << vKw
            << " against " << dr << "\n";
}

TEST(NonlinearInnerCore, TheFirstStepIsTheLinearProblem) {
  const int dim = 2;
  InnerCoreBody b(dim, 2);
  FunctionCoefficient sigma(Load);
  auto p = b.Problem(&sigma);
  p->Options().max_iterations = 1;
  (void)p->Solve();

  GridFunctionCoefficient zeta0(&b.potential->Potential());
  LinearQuasiStaticReferentialSelfGravitatingProblem linear(
      &b.fes_u, &b.fes_zeta, b.bg.Rheology(), b.bg.Density(), kGravity,
      kDegree, &zeta0);
  linear.SetProfileFluid(b.fes_c, *b.E,
                         {ProfileRegion{b.core, b.profile.get()}});
  linear.AddRegionRotations(b.inner);
  linear.SetSurfaceLoad(sigma, b.surface);
  linear.SetRelTol(1e-12);
  linear.AssembleForce(0.0);
  ASSERT_TRUE(linear.Solve());
  GridFunction change(p->Potential());
  change -= p->ReferencePotential();
  const double du = RelDiff(p->Displacement(), linear.Displacement());
  const double dz = RelDiff(change, linear.Potential());
  std::cout << "one step against the linear class: displacement " << du
            << ", potential " << dz << "\n";
  EXPECT_LT(du, 1e-3);
  EXPECT_LT(dz, 1e-3);
}

TEST(NonlinearInnerCore, TheSolveUnderALoad) {
  const int dim = 2;
  InnerCoreBody b(dim, 2);
  FunctionCoefficient sigma(Load);
  auto fields = b.Problem(&sigma);
  fields->Options().refresh_contraction = 0.0;
  ASSERT_TRUE(fields->Solve());
  Vector r_u, r_zeta, r_gamma;
  fields->Residual(r_u, r_zeta, r_gamma);
  EXPECT_LT(std::abs(r_gamma(0)) / fields->FluidMasses()(0), 1e-10);
  // Newton's method proper: the corrections fall quadratically.
  const auto& steps = fields->Corrections();
  ASSERT_GE(steps.size(), 3u);
  EXPECT_LT(steps[2] / steps[1], 0.05);

  auto border = b.Problem(&sigma);
  border->Options().refresh_contraction = 0.0;
  border->Options().eliminate_fluid_border = true;
  ASSERT_TRUE(border->Solve());
  EXPECT_LT(RelDiff(border->Displacement(), fields->Displacement()), 1e-8);
  EXPECT_NEAR(border->LevelShifts()(0) / fields->LevelShifts()(0), 1.0, 1e-8);
  std::cout << fields->Iterations() << " iterations; the shift "
            << fields->LevelShifts()(0) << "; the largest displacement "
            << fields->Displacement().Normlinf() << "\n";
}
