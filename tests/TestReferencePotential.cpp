#include "ReferencePotentialTestCommon.hpp"
#include "TestCommon.hpp"

/*
  Gates for the pressure profile (PressureProfile) and the equilibrium
  potential of a body with a hydrostatic fluid region given by profile
  (ReferencePotential), on the canned ball with a fluid core in two and
  three dimensions.

  The model is a core of density rho_c (1 - a r^2) under a uniform
  mantle, integrated radially; the core's profile is the model's density
  tabulated against the model's level.

  - The profile: its pressure, density and derivative are derivatives of
    one another within the table and in both continuations.
  - The energy, the residual and the tangent are derivatives of one
    another (differences), with and without a mapping.
  - With the model's own profile the solve returns the model.
  - Under a mantle of another density the levels of the core leave the
    table; the solve agrees with the radial equation integrated with the
    same profile.
  - A uniform core is a linear problem.
  - The empty region: from a zero start the solve finds the potential of
    the mantle alone with no fluid, which is a solution, and refuses it.
  - A mapping of the ball onto itself returns the model at the image
    point; and with the mapping interpolated on the mesh's nodes the
    problem is the one on the moved mesh.
*/

namespace {

using namespace reference_potential_test;

struct CoreBall {
  int dim;
  Mesh mesh;
  H1_FECollection fec;
  FiniteElementSpace fes;
  Radial model;
  TabulatedProfile profile;
  PWConstCoefficient rho;
  Array<int> core;

  explicit CoreBall(int dim_, int order = 2, real_t rho_mantle = kRhoM)
      : dim(dim_),
        mesh(CoreMeshFile(dim_).c_str(), 1, 1),
        fec(order, dim_),
        fes(&mesh, &fec),
        model(Model(dim_)),
        profile(ModelProfile(model)),
        rho(MantleDensity(rho_mantle)),
        core({1}) {}

  std::vector<ProfileRegion> Regions(const PressureProfile& p) const {
    return {{core, &p}};
  }
};

Vector OneDensity(real_t rho) {
  Vector v(1);
  v = rho;
  return v;
}

// The energy's difference against the residual and the residual's
// against the tangent, at the potential held, in directions that are
// not symmetric.
void CheckDerivatives(ReferencePotential& problem, FiniteElementSpace& fes,
                      real_t tol) {
  FunctionCoefficient wf(
      [](const Vector& x) { return std::exp(0.7 * x(0) + 0.3 * x(1)); });
  FunctionCoefficient vf([](const Vector& x) {
    return 1.0 + 0.5 * x(0) + std::cos(x(0) - 2.0 * x(1) + 0.3);
  });
  GridFunction z0(&fes), w(&fes), v(&fes), z(&fes);
  z0 = problem.Potential();
  w.ProjectCoefficient(wf);
  v.ProjectCoefficient(vf);
  Vector r, rp, rm, jv;
  problem.Residual(r, false);
  problem.TangentMult(v, jv);
  const real_t rw = r * w, wjv = w * jv;
  const real_t eps = 1e-4;
  add(z0, eps, w, z);
  problem.SetStart(z);
  const real_t ep = problem.Energy();
  add(z0, -eps, w, z);
  problem.SetStart(z);
  const real_t em = problem.Energy();
  add(z0, eps, v, z);
  problem.SetStart(z);
  problem.Residual(rp, false);
  add(z0, -eps, v, z);
  problem.SetStart(z);
  problem.Residual(rm, false);
  rp -= rm;
  EXPECT_NEAR((ep - em) / (2 * eps) / rw, 1.0, tol);
  EXPECT_NEAR((rp * w) / (2 * eps) / wjv, 1.0, tol);
  problem.SetStart(z0);
}

// The model's potential with a bump: a state that is not the solution.
FunctionCoefficient AwayFrom(const Radial& model) {
  return FunctionCoefficient([&model](const Vector& x) {
    return model.Potential(x.Norml2()) +
           0.05 * std::cos(3.0 * x(0) + 0.4) * std::exp(-x.Norml2()) +
           0.02 * x(1);
  });
}

}  // namespace

TEST(PressureProfile, TabulatedIsConsistent) {
  const Radial model = Model(3);
  const TabulatedProfile profile = ModelProfile(model);

  // The table gives the model back between its nodes.
  for (const real_t r : {0.1, 0.3, 0.5}) {
    EXPECT_NEAR(profile.Density(model.Potential(r)), CoreDensity(r), 1e-8);
  }

  // The three are derivatives of one another: within the table, below it
  // and above it.
  const real_t lo = profile.LowestLevel(), hi = profile.HighestLevel();
  const real_t surface = profile.SurfaceLevel();
  ASSERT_TRUE(std::isfinite(surface));
  ASSERT_GT(surface, hi);
  const real_t span = hi - lo;
  for (const real_t c : {lo + 0.2 * span, lo + 0.7 * span, lo - 0.3 * span,
                         lo - 2.0 * span, hi + 0.3 * (surface - hi),
                         hi + 0.8 * (surface - hi)}) {
    const real_t h = 1e-5 * span;
    const real_t dp = (profile.Pressure0(c + h) - profile.Pressure0(c - h)) /
                      (2 * h);
    const real_t dr = (profile.Density(c + h) - profile.Density(c - h)) /
                      (2 * h);
    EXPECT_NEAR(-dp / profile.Density(c), 1.0, 1e-8) << "level " << c;
    EXPECT_NEAR(dr / profile.DensityDerivative(c), 1.0, 1e-7) << "level " << c;
    EXPECT_GT(profile.Density(c), 0.0);
    EXPECT_LT(profile.DensityDerivative(c), 0.0);
  }

  // Continuous, with its derivative, across the ends of the table.
  for (const real_t c : {lo, hi}) {
    const real_t h = 1e-9 * span;
    EXPECT_NEAR(profile.Pressure0(c + h), profile.Pressure0(c - h), 1e-7);
    EXPECT_NEAR(profile.Density(c + h), profile.Density(c - h), 1e-7);
    EXPECT_NEAR(profile.DensityDerivative(c + h),
                profile.DensityDerivative(c - h), 1e-6);
  }

  // The free surface of the continuation: no density at or above it, the
  // pressure constant there and continuous across it.
  EXPECT_EQ(profile.Density(surface + 1e-9), 0.0);
  EXPECT_EQ(profile.Density(surface + 10.0), 0.0);
  EXPECT_EQ(profile.DensityDerivative(surface + 1.0), 0.0);
  EXPECT_GT(profile.Density(surface - 1e-6), 0.0);
  EXPECT_NEAR(profile.Pressure0(surface - 1e-9), profile.Pressure0(surface + 1.0),
              1e-9);

  // A stiffer continuation ends sooner.
  TabulatedProfile stiff = profile;
  stiff.SetContinuation(profile.ContinuationLower(), 6.0);
  EXPECT_NEAR((stiff.SurfaceLevel() - hi) * (6.0 - 1.0),
              (surface - hi) * (profile.ContinuationUpper() - 1.0), 1e-10);
}

TEST(PressureProfile, UniformAndDatum) {
  UniformDensityProfile profile(2.0, -1.0);
  EXPECT_EQ(profile.Density(0.3), 2.0);
  EXPECT_EQ(profile.DensityDerivative(0.3), 0.0);
  EXPECT_NEAR(profile.Pressure0(0.3), -2.0 * 1.3, 1e-14);
  profile.SetDatum(5.0);
  EXPECT_NEAR(profile.Pressure(0.3), 5.0 - 2.0 * 1.3, 1e-14);
  EXPECT_NEAR(profile.Pressure0(0.3), -2.0 * 1.3, 1e-14);
}

class ReferencePotentialDim : public ::testing::TestWithParam<int> {};

TEST_P(ReferencePotentialDim, DerivativesAgree) {
  CoreBall s(GetParam());
  ReferencePotential problem(s.fes, s.rho, s.Regions(s.profile), kG,
                             DtNDegree(s.dim));
  auto away = AwayFrom(s.model);
  problem.SetStart(away);
  CheckDerivatives(problem, s.fes, 1e-7);
}

TEST_P(ReferencePotentialDim, RecoversModel) {
  CoreBall s(GetParam());
  const int dim = s.dim;
  ReferencePotential problem(s.fes, s.rho, s.Regions(s.profile), kG,
                             DtNDegree(dim));
  // From the potential of a uniform core of roughly the mean density.
  problem.SetStartFromDensities(OneDensity(2.0));
  ASSERT_TRUE(problem.Solve());
  const auto& report = problem.Report();
  EXPECT_TRUE(report.converged);
  EXPECT_TRUE(report.filled);
  EXPECT_LE(report.corrections.size(), 6u);
  EXPECT_LT(report.residuals.back(), 1e-9 * report.residuals.front());
  // Discretisation error of the canned meshes at order 2.
  EXPECT_LT(PotentialError(problem.Potential(), s.model),
            dim == 2 ? 1e-4 : 1e-3);
  ASSERT_EQ(report.regions.size(), 1u);
  const auto& core = report.regions[0];
  EXPECT_NEAR(core.mass / s.model.CoreMass(), 1.0, dim == 2 ? 1e-4 : 2e-3);
  EXPECT_EQ(core.empty_volume, 0.0);
  // The levels met are those of the quadrature points: within the
  // model's range, and near its ends.
  EXPECT_GT(core.lowest_level, s.model.phi[0] - 1e-3);
  EXPECT_LT(core.lowest_level, s.model.phi[0] + 2e-2);
  EXPECT_LT(core.highest_level, s.model.Potential(kRc) + 1e-3);
  EXPECT_GT(core.highest_level, s.model.Potential(kRc) - 1e-1);
  EXPECT_NEAR(problem.TotalMass(),
              core.mass + kRhoM * (dim == 2 ? M_PI * (kR * kR - kRc * kRc)
                                            : 4.0 / 3.0 * M_PI *
                                                  (1.0 - kRc * kRc * kRc)),
              2e-3);
  if (dim == 2) {
    // The level's origin: zero mean on the outer circle.
    ConstantCoefficient one(1.0);
    LinearForm l(&s.fes);
    auto marker = ExternalBoundaryMarker(&s.mesh);
    l.AddBoundaryIntegrator(new BoundaryLFIntegrator(one), marker);
    l.Assemble();
    EXPECT_NEAR(l * problem.Potential(), 0.0, 1e-10);
  }

  // From the model's potential: the start a model would give.
  const real_t mass = core.mass;
  FunctionCoefficient exact(
      [&](const Vector& x) { return s.model.Potential(x.Norml2()); });
  problem.SetStart(exact);
  ASSERT_TRUE(problem.Solve());
  EXPECT_LE(problem.Report().corrections.size(), 4u);
  EXPECT_NEAR(problem.Report().regions[0].mass / mass, 1.0, 1e-10);
}

TEST_P(ReferencePotentialDim, OtherMantle) {
  // The same profile under a denser mantle: the core is pressed to
  // levels below the table.
  const real_t rho_other = 1.5;
  CoreBall s(GetParam(), 2, rho_other);
  const int dim = s.dim;
  Radial other{dim, [&](real_t, real_t c) { return s.profile.Density(c); },
               rho_other};
  other.Solve(s.model.phi[0]);
  ASSERT_LT(other.phi[0], s.profile.LowestLevel());

  ReferencePotential problem(s.fes, s.rho, s.Regions(s.profile), kG,
                             DtNDegree(dim));
  problem.SetStartFromDensities(OneDensity(2.0));
  ASSERT_TRUE(problem.Solve());
  EXPECT_LT(PotentialError(problem.Potential(), other),
            dim == 2 ? 1e-4 : 1e-3);
  const auto& core = problem.Report().regions[0];
  EXPECT_NEAR(core.mass / other.CoreMass(), 1.0, dim == 2 ? 1e-4 : 2e-3);
  EXPECT_LT(core.lowest_level, s.profile.LowestLevel());
}

TEST_P(ReferencePotentialDim, UniformCoreIsLinear) {
  CoreBall s(GetParam());
  const int dim = s.dim;
  UniformDensityProfile uniform(2.0);
  Radial flat{dim, [](real_t, real_t) { return 2.0; }, kRhoM};
  flat.Solve(-1.0);
  ReferencePotential problem(s.fes, s.rho, s.Regions(uniform), kG,
                             DtNDegree(dim));
  ConstantCoefficient zero(0.0);
  problem.SetStart(zero);
  ASSERT_TRUE(problem.Solve());
  // One step, and a second that changes nothing.
  ASSERT_EQ(problem.Report().corrections.size(), 2u);
  EXPECT_LT(problem.Report().corrections[1], 1e-11);
  EXPECT_LT(PotentialError(problem.Potential(), flat), dim == 2 ? 1e-4 : 1e-3);

  // The start by density is then the solution.
  problem.SetStartFromDensities(OneDensity(2.0));
  ASSERT_TRUE(problem.Solve());
  EXPECT_EQ(problem.Report().corrections.size(), 1u);
}

TEST_P(ReferencePotentialDim, Relabelled) {
  CoreBall s(GetParam());
  const int dim = s.dim;
  auto relabel = RelabelMap(dim, 0.05);
  JacobianCoefficient J(relabel);
  ProductCoefficient rho_ref(J, s.rho);
  ReferencePotential problem(s.fes, rho_ref, s.Regions(s.profile), kG,
                             DtNDegree(dim), &relabel);
  auto away = AwayFrom(s.model);
  problem.SetStart(away);
  CheckDerivatives(problem, s.fes, 1e-7);

  problem.SetStartFromDensities(OneDensity(2.0));
  ASSERT_TRUE(problem.Solve());
  EXPECT_LT(PotentialError(problem.Potential(), s.model, &relabel),
            dim == 2 ? 1e-3 : 5e-3);
  EXPECT_NEAR(problem.Report().regions[0].mass / s.model.CoreMass(), 1.0,
              dim == 2 ? 1e-3 : 5e-3);
  // The mapping keeps the core's sphere: the region's volume is the
  // core's.
  const real_t volume = dim == 2 ? M_PI * kRc * kRc
                                 : 4.0 / 3.0 * M_PI * kRc * kRc * kRc;
  EXPECT_NEAR(problem.Report().regions[0].volume / volume, 1.0, 2e-3);
}

INSTANTIATE_TEST_SUITE_P(Dims, ReferencePotentialDim, ::testing::Values(2, 3));

TEST(ReferencePotential, EmptyRegionIsRefused) {
  // With a continuation that ends below the level the mantle alone
  // gives the cavity, the mantle's potential with no fluid is a second
  // solution, and it is what a zero start finds.
  CoreBall s(3);
  TabulatedProfile profile = s.profile;
  profile.SetContinuation(profile.ContinuationLower(), 6.0);
  const real_t mantle_alone = -2.0 * M_PI * kG * kRhoM * (kR * kR - kRc * kRc);
  ASSERT_LT(profile.SurfaceLevel(), mantle_alone);

  ReferencePotential problem(s.fes, s.rho, s.Regions(profile), kG,
                             DtNDegree(3));
  ConstantCoefficient zero(0.0);
  problem.SetStart(zero);
  EXPECT_FALSE(problem.Solve());
  {
    const auto& report = problem.Report();
    EXPECT_TRUE(report.converged);
    EXPECT_FALSE(report.filled);
    const auto& core = report.regions[0];
    EXPECT_EQ(core.mass, 0.0);
    EXPECT_EQ(core.empty_volume, core.volume);
    EXPECT_NEAR(core.lowest_level, mantle_alone, 1e-2);
    EXPECT_NEAR(core.highest_level, mantle_alone, 1e-2);
  }

  // Asked for, it is returned.
  problem.Options().allow_unfilled = true;
  problem.SetStart(zero);
  EXPECT_TRUE(problem.Solve());
  EXPECT_FALSE(problem.Report().filled);
  problem.Options().allow_unfilled = false;

  // From a start with the fluid in place the full solution is found: the
  // model's, the continuation not being met.
  problem.SetStartFromDensities(OneDensity(2.0));
  ASSERT_TRUE(problem.Solve());
  EXPECT_TRUE(problem.Report().filled);
  EXPECT_LT(PotentialError(problem.Potential(), s.model), 1e-3);
  EXPECT_NEAR(problem.Report().regions[0].mass / s.model.CoreMass(), 1.0,
              2e-3);
}

TEST(ReferencePotential, MovedMeshIsInterpolatedMapping) {
  // The mapping interpolated on the mesh's nodes, against the mesh with
  // its nodes moved: one discrete problem, every form being on one rule.
  CoreBall s(2);
  auto relabel = RelabelMap(2, 0.05);

  Mesh moved(s.mesh);
  moved.Transform(relabel);
  FiniteElementSpace fes_moved(&moved, &s.fec);
  ReferencePotential built(fes_moved, s.rho, s.Regions(s.profile), kG,
                           DtNDegree(2));
  built.SetStartFromDensities(OneDensity(2.0));
  ASSERT_TRUE(built.Solve());

  const int geometry_order = s.mesh.GetNodalFESpace()->GetMaxElementOrder();
  H1_FECollection fec_nodes(geometry_order, 2);
  FiniteElementSpace fes_h(&s.mesh, &fec_nodes, 2);
  GridFunction h(&fes_h);
  VectorFunctionCoefficient hf(2, [](const Vector& x, Vector& out) {
    Vector g(2);
    out.SetSize(2);
    out.Set(Relabel(x, g, 0.05) - 1.0, x);
  });
  h.ProjectCoefficient(hf);
  GridFunctionDiffeomorphism nodal(h);
  JacobianCoefficient J(nodal);
  ProductCoefficient rho_ref(J, s.rho);
  ReferencePotential mapped(s.fes, rho_ref, s.Regions(s.profile), kG,
                            DtNDegree(2), &nodal);
  mapped.SetStartFromDensities(OneDensity(2.0));
  ASSERT_TRUE(mapped.Solve());

  Vector d(built.Potential());
  d -= mapped.Potential();
  EXPECT_LT(d.Norml2() / built.Potential().Norml2(), 1e-11);
  EXPECT_NEAR(built.Report().regions[0].mass / mapped.Report().regions[0].mass,
              1.0, 1e-11);
}
