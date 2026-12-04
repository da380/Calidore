#include "EquilibriumPotentialTestCommon.hpp"
#include "NonlinearTestCommon.hpp"
#include "RadialStratifiedReference.hpp"
#include "TestCommon.hpp"

/*
  Gates for the nonlinear class with a stably stratified fluid region
  (NonlinearSelfGravitatingProblem::SetProfileFluid with a region of
  degree above zero; note IV, stage S4).

  The model of TestNonlinearProfileFluid.cpp with the core's bulk
  modulus above the neutral one of its density profile: a Bullen
  parameter of one plus an excess. The core's equation of state is the
  one its profile and bulk modulus give (HomotheticEquationOfState),
  continued beyond the reference's pressures as the table continues
  itself.

  - The reference is a solution without load.
  - G1, away from the reference: the residual is the derivative of the
    energy and the tangent (the linear class with the border made from
    the stratified profile's derivatives) the derivative of the
    residual, in the displacement, the potential and the coefficients.
  - G5: the first Newton step from the reference is the linear class
    with the stratified profile fluid of the linear theory.
  - G7: the moments of the core's inventory are kept.
  - G6: a uniform surface mass at finite amplitude against the
    independent radial calculation (RadialStratifiedReference), which
    has no level, no Bernoulli function and no maximisation.
  - Weak stratification: the same Newton iterations down to an excess
    of 1e-6, and the neutral class's response in the limit.
*/

namespace {

using namespace equilibrium_potential_test;
using nonlinear_test::SmoothField;

constexpr real_t kLambda = 5.0, kMu = 5.0;

struct StratifiedBody {
  int dim, degree;
  Mesh parent;
  Array<int> body_attr{2}, complement_attr{1, 3}, core{1};
  SubMesh body, complement;
  H1_FECollection fec;
  FiniteElementSpace fes_u, fes_zeta, fes_c;
  Radial model;
  TabulatedProfile profile;
  radial_reference::RadialStratifiedReference reference;
  ConstantCoefficient lambda{kLambda}, mu{kMu};
  IsotropicElasticTensorCoefficient Xi;
  MatrixFunctionCoefficient T0;
  QuadraticMaterialLaw law;
  PWConstCoefficient rho;
  std::unique_ptr<EquilibriumPotential> potential;
  std::unique_ptr<SparseMatrix> E;
  Array<int> surface;
  // An equation of state given to the problem, with labels beyond the
  // reference's levels on both sides (see Region()).
  std::unique_ptr<HomotheticEquationOfState> wide;

  static Mesh Load(int dim, int refinements) {
    Mesh mesh(CoreMeshFile(dim).c_str(), 1, 1);
    for (int l = 0; l < refinements; l++) {
      mesh.UniformRefinement();
    }
    return mesh;
  }
  static TabulatedProfile Stratified(const Radial& model, real_t excess) {
    TabulatedProfile profile = ModelProfile(model);
    profile.SetBullenExcess(excess);
    return profile;
  }

  StratifiedBody(int dim_, int order, real_t excess, int degree_,
                 int refinements = 0, bool wide_labels = false)
      : dim(dim_),
        degree(degree_),
        parent(Load(dim_, refinements)),
        body(SubMesh::CreateFromDomain(parent, body_attr)),
        complement(SubMesh::CreateFromDomain(parent, complement_attr)),
        fec(order, dim_),
        fes_u(&body, &fec, dim_),
        fes_zeta(&parent, &fec),
        fes_c(&complement, &fec, dim_),
        model(Model(dim_)),
        profile(Stratified(model, excess)),
        reference{{dim_, kRc, kR, kG, kRhoM, kLambda, kMu, &profile,
                   profile.LowestLevel()}},
        Xi(dim_, lambda, mu),
        T0(dim_,
           [this](const Vector& x, DenseMatrix& S) {
             S.SetSize(x.Size());
             S = 0.0;
             const real_t p = reference.base.ShellPressure(x.Norml2());
             for (int i = 0; i < x.Size(); i++) {
               S(i, i) = -p;
             }
           }),
        law(dim_, Xi, &T0),
        rho(MantleDensity()) {
    // Beyond the reference's pressures: as the table continues itself,
    // in the reference and in the problem.
    reference.b_high = profile.ContinuationLower();
    reference.b_low = profile.ContinuationUpper();
    reference.Prepare(profile);
    potential = std::make_unique<EquilibriumPotential>(
        fes_zeta, rho, std::vector<ProfileRegion>{{core, &profile}}, kG,
        DtNDegree(dim));
    Vector start(1);
    start = 2.0;
    potential->SetStartFromDensities(start);
    EXPECT_TRUE(potential->Solve());
    E = NewRadialContinuation(fes_u, fes_c, core, kRc, kR, OuterRadius(dim));
    surface.SetSize(body.bdr_attributes.Max());
    surface = 0;
    surface[body.bdr_attributes.Max() - 1] = 1;
    if (wide_labels) {
      const real_t range = profile.HighestLevel() - profile.LowestLevel();
      wide = std::make_unique<HomotheticEquationOfState>(
          profile, profile.LowestLevel() - 0.1 * range,
          profile.HighestLevel() + 0.1 * range);
    }
  }

  // The region as the problem takes it. By default the problem makes
  // the equation of state, with the labels the levels of its reference
  // state. With `wide` it is given one whose labels go beyond them: no
  // label is then at an end of its interval near the reference, and the
  // fluid's terms are twice differentiable there. (With the labels the
  // levels, the extreme fluid spreads beyond its reference levels under
  // any change, which is right, and the pressure is once differentiable
  // where it does: a difference of the residual then errs by its step.)
  ProfileRegion Region() {
    ProfileRegion region{core, &profile, degree};
    region.continuation_high_pressure = profile.ContinuationLower();
    region.continuation_low_pressure = profile.ContinuationUpper();
    region.equation_of_state = wide.get();
    return region;
  }

  std::unique_ptr<NonlinearSelfGravitatingProblem> Problem(
      Coefficient* sigma = nullptr) {
    auto p = std::make_unique<NonlinearSelfGravitatingProblem>(
        &fes_u, &fes_zeta, &fes_c, *E, law, rho, kG, DtNDegree(dim));
    p->SetProfileFluid({Region()}, potential->Potential());
    if (sigma) {
      p->SetSurfaceLoad(*sigma, surface);
    }
    return p;
  }

  // The mean radial displacement over a sphere of the body.
  real_t MeanRadial(const GridFunction& u, real_t radius) {
    real_t sum = 0.0, area = 0.0;
    Vector x(dim), value;
    for (int be = 0; be < body.GetNBE(); be++) {
      auto* T = body.GetBdrElementTransformation(be);
      const IntegrationRule& rule = IntRules.Get(T->GetGeometryType(), 6);
      for (int q = 0; q < rule.GetNPoints(); q++) {
        const IntegrationPoint& ip = rule.IntPoint(q);
        T->SetIntPoint(&ip);
        T->Transform(ip, x);
        if (std::abs(x.Norml2() - radius) > 1e-3) {
          break;
        }
        u.GetVectorValue(*T, ip, value);
        const real_t w = ip.weight * T->Weight();
        sum += w * (value * x) / x.Norml2();
        area += w;
      }
    }
    EXPECT_GT(area, 0.0);
    return sum / area;
  }
};

real_t RelDiff(const Vector& a, const Vector& b) {
  Vector d(a);
  d -= b;
  return d.Norml2() / b.Norml2();
}

real_t Degree2Load(const Vector& x) {
  const real_t c = x[x.Size() - 1] / x.Norml2();
  return 3.0 * c * c - 1.0;
}

}  // namespace

TEST(NonlinearStratifiedFluid, TheReferenceIsASolutionWithoutLoad) {
  StratifiedBody b(2, 2, 0.3, 4);
  auto p = b.Problem();
  Vector r_u, r_zeta, r_gamma;
  p->Residual(r_u, r_zeta, r_gamma);
  EXPECT_LT(r_u.Normlinf(), 1e-10);
  EXPECT_LT(r_zeta.Normlinf(), 1e-10);
  ASSERT_EQ(r_gamma.Size(), 5);
  EXPECT_LT(r_gamma.Normlinf(), 1e-12);
  // The first two moments are the two end functions', which sum to
  // one: together the core's mass.
  const Vector& moments = p->FluidMasses();
  EXPECT_NEAR((moments[0] + moments[1]) / b.model.CoreMass(), 1.0, 1e-4);
}

// G1. A state away from the reference whose change of the Bernoulli
// function is as a solution's: a constant, and a part that varies with
// the label of the stratification's size.
class StratifiedDerivatives : public testing::TestWithParam<int> {};

TEST_P(StratifiedDerivatives, ResidualAndTangentByDifferences) {
  const int order = GetParam();
  const int dim = 2, degree = 3;
  const real_t excess = 0.3;
  StratifiedBody b(dim, order, excess, degree, 0, true);
  FunctionCoefficient sigma([](const Vector& x) {
    return 0.03 * (1.0 + 0.5 * Degree2Load(x));
  });
  auto p = b.Problem(&sigma);
  const int n = degree + 1;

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
  // The coefficients: the two end functions, then the interior modes.
  Vector gamma0(n), v_gamma(n), w_gamma(n);
  gamma0[0] = 0.03;
  gamma0[1] = 0.03 + 0.02 * excess;
  v_gamma[0] = 0.7;
  v_gamma[1] = 0.7 + 0.5 * excess;
  w_gamma[0] = -1.3;
  w_gamma[1] = -1.3 + 0.4 * excess;
  for (int k = 2; k < n; k++) {
    gamma0[k] = 1e-3 * excess / (k * k);
    v_gamma[k] = 0.05 * excess / (k * k) * (k % 2 ? 1.0 : -1.0);
    w_gamma[k] = 0.04 * excess / (k * k);
  }

  auto set = [&](real_t step, const GridFunction& du, const GridFunction& dz,
                 const Vector& dgamma) {
    p->Displacement() = u0;
    p->Displacement().Add(step, du);
    p->Potential() = z0;
    p->Potential().Add(step, dz);
    p->LevelShifts() = gamma0;
    p->LevelShifts().Add(step, dgamma);
  };
  const real_t h = 1e-4;
  auto derivative = [&](const GridFunction& du, const GridFunction& dz,
                        const Vector& dgamma, auto&& value) {
    auto at = [&](real_t step) {
      set(step, du, dz, dgamma);
      return value();
    };
    return (8.0 * (at(h) - at(-h)) - (at(2.0 * h) - at(-2.0 * h))) /
           (12.0 * h);
  };
  GridFunction no_u(&b.fes_u), no_z(&b.fes_zeta);
  no_u = 0.0;
  no_z = 0.0;
  Vector no_gamma(n);
  no_gamma = 0.0;

  // The residual is the derivative of the energy, in all and in each.
  set(0.0, v, chi, v_gamma);
  Vector r_u, r_zeta, r_gamma;
  p->Residual(r_u, r_zeta, r_gamma);
  const real_t pairing = r_u * v + r_zeta * chi + r_gamma * v_gamma;
  const real_t dE = derivative(v, chi, v_gamma, [&] { return p->Energy(); });
  EXPECT_NEAR(dE, pairing, 1e-6 * std::abs(pairing));
  const real_t dE_u =
      derivative(v, no_z, no_gamma, [&] { return p->Energy(); });
  const real_t dE_z =
      derivative(no_u, chi, no_gamma, [&] { return p->Energy(); });
  const real_t dE_g =
      derivative(no_u, no_z, v_gamma, [&] { return p->Energy(); });
  EXPECT_NEAR(dE_u, r_u * v, 1e-6 * std::abs(r_u * v));
  EXPECT_NEAR(dE_z, r_zeta * chi, 1e-6 * std::abs(r_zeta * chi));
  EXPECT_NEAR(dE_g, r_gamma * v_gamma, 1e-6 * r_gamma.Norml2());

  // The tangent, with its border, is the derivative of the residual.
  set(0.0, v, chi, v_gamma);
  auto& tangent = p->Tangent();
  Vector k_u, k_zeta, k_gamma(n);
  tangent.ApplyBlockOperator(w, psi, k_u, k_zeta);
  for (int k = 0; k < n; k++) {
    k_u.Add(w_gamma[k], tangent.ProfileFluidColumnU(k));
    k_zeta.Add(w_gamma[k], tangent.ProfileFluidColumnZeta(k));
    k_gamma[k] = tangent.ProfileFluidColumnU(k) * w +
                 tangent.ProfileFluidColumnZeta(k) * psi;
    for (int l = 0; l < n; l++) {
      k_gamma[k] += tangent.ProfileFluidBlock()(k, l) * w_gamma[l];
    }
  }
  const real_t vKw = k_u * v + k_zeta * chi + k_gamma * v_gamma;
  const real_t dr = derivative(w, psi, w_gamma, [&] {
    Vector a_u, a_zeta, a_gamma;
    p->Residual(a_u, a_zeta, a_gamma);
    return a_u * v + a_zeta * chi + a_gamma * v_gamma;
  });
  EXPECT_NEAR(dr, vKw, 1e-6 * std::abs(vKw));
  // The border's rows, each by itself.
  for (int k = 0; k < n; k++) {
    const real_t row = derivative(w, psi, w_gamma, [&] {
      Vector a_u, a_zeta, a_gamma;
      p->Residual(a_u, a_zeta, a_gamma);
      return a_gamma[k];
    });
    EXPECT_NEAR(row, k_gamma[k], 1e-6 * k_gamma.Normlinf()) << "row " << k;
  }
  std::cout << "order " << order << ": dE " << dE << " against " << pairing
            << "; v K w " << vKw << " against " << dr << "\n";
}

INSTANTIATE_TEST_SUITE_P(Orders, StratifiedDerivatives, testing::Values(1, 2));

// G5: one step of Newton's method from the reference is the linear
// class with the stratified profile fluid of the linear theory, the
// same degree.
TEST(NonlinearStratifiedFluid, TheFirstStepIsTheLinearProblem) {
  const int dim = 2, degree = 4;
  StratifiedBody b(dim, 2, 0.3, degree);
  FunctionCoefficient sigma([](const Vector& x) {
    return 0.02 * (1.0 + 0.5 * Degree2Load(x));
  });
  auto p = b.Problem(&sigma);
  p->Options().max_iterations = 1;
  (void)p->Solve();

  IdentityDiffeomorphism identity(dim);
  ReferentialElasticRheology rheology(dim, b.Xi, b.T0, identity);
  GridFunctionCoefficient zeta0(&b.potential->Potential());
  LinearQuasiStaticReferentialSelfGravitatingProblem linear(
      &b.fes_u, &b.fes_zeta, rheology, b.rho, kG, DtNDegree(dim), &zeta0);
  linear.SetProfileFluid(b.fes_c, *b.E,
                         {ProfileRegion{b.core, &b.profile, degree}});
  linear.SetSurfaceLoad(sigma, b.surface);
  linear.SetRelTol(1e-12);
  linear.AssembleForce(0.0);
  ASSERT_TRUE(linear.Solve());

  GridFunction change(p->Potential());
  change -= p->ReferencePotential();
  const real_t du = RelDiff(p->Displacement(), linear.Displacement());
  const real_t dz = RelDiff(change, linear.Potential());
  std::cout << "one step against the linear class: displacement " << du
            << ", potential " << dz << "\n";
  EXPECT_LT(du, 1e-6);
  EXPECT_LT(dz, 1e-6);
}

// G6 and G7: a uniform surface mass at finite amplitude against the
// independent radial calculation, and the inventory kept.
class StratifiedRadialBenchmark
    : public testing::TestWithParam<std::tuple<int, real_t>> {};

TEST_P(StratifiedRadialBenchmark, AUniformLoadAgainstTheIndependentCalculation) {
  const auto [dim, excess] = GetParam();
  const real_t sigma_value = dim == 2 ? 0.02 : 0.04;
  StratifiedBody b(dim, 2, excess, 5);
  ConstantCoefficient sigma(sigma_value);
  auto p = b.Problem(&sigma);
  ASSERT_TRUE(p->Solve());
  const auto reference = b.reference.Solve(sigma_value);
  const auto neutral = b.reference.base.Solve(sigma_value);
  const real_t surface = b.MeanRadial(p->Displacement(), kR);
  const real_t wall = b.MeanRadial(p->Displacement(), kRc);
  const real_t surface_error =
      std::abs(surface / reference.surface_displacement - 1.0);
  const real_t wall_error = std::abs(wall / reference.wall_displacement - 1.0);
  // What the stratification does to the wall's displacement, for scale.
  const real_t effect =
      std::abs(neutral.wall_displacement / reference.wall_displacement - 1.0);
  Vector r_u, r_zeta, r_gamma;
  p->Residual(r_u, r_zeta, r_gamma);
  const real_t kept = r_gamma.Normlinf() / p->FluidMasses().Normlinf();
  std::cout << dim << "-D, excess " << excess << ": surface " << surface
            << " against " << reference.surface_displacement << " (error "
            << surface_error << "); wall " << wall << " against "
            << reference.wall_displacement << " (error " << wall_error
            << "); the stratification's effect on the wall " << effect << "; "
            << p->Iterations() << " iterations, " << p->TangentAssemblies()
            << " tangents; the inventory's residual " << kept << "\n";
  EXPECT_LT(surface_error, dim == 2 ? 1e-4 : 1e-2);
  EXPECT_LT(wall_error, dim == 2 ? 1e-4 : 1e-2);
  EXPECT_GT(effect, 20.0 * wall_error);
  EXPECT_LT(kept, 1e-10);
}

INSTANTIATE_TEST_SUITE_P(
    Cases, StratifiedRadialBenchmark,
    testing::Values(std::make_tuple(2, 0.1), std::make_tuple(2, 1.0),
                    std::make_tuple(3, 0.1)));

// Weak stratification is a regular perturbation of neutrality: the same
// Newton iterations from an excess of 0.1 down to 1e-6, and the neutral
// class's response in the limit.
TEST(NonlinearStratifiedFluid, WeakStratificationTendsToTheNeutralFluid) {
  const int dim = 2;
  const real_t sigma_value = 0.02;
  ConstantCoefficient sigma(sigma_value);
  // The neutral class, the same table and continuation.
  real_t neutral_surface = 0.0, neutral_wall = 0.0;
  {
    StratifiedBody b(dim, 2, 0.0, 0);
    auto p = b.Problem(&sigma);
    p->Options().refresh_contraction = 0.0;
    ASSERT_TRUE(p->Solve());
    neutral_surface = b.MeanRadial(p->Displacement(), kR);
    neutral_wall = b.MeanRadial(p->Displacement(), kRc);
  }
  int iterations_first = 0;
  real_t last = 1.0;
  for (const real_t excess : {1e-1, 1e-2, 1e-4, 1e-6}) {
    StratifiedBody b(dim, 2, excess, 3);
    auto p = b.Problem(&sigma);
    p->Options().refresh_contraction = 0.0;
    ASSERT_TRUE(p->Solve()) << "excess " << excess;
    const real_t wall = b.MeanRadial(p->Displacement(), kRc);
    const real_t difference = std::abs(wall / neutral_wall - 1.0);
    std::cout << "excess " << excess << ": " << p->Iterations()
              << " iterations; the wall against the neutral core's "
              << difference << ", the surface "
              << std::abs(b.MeanRadial(p->Displacement(), kR) /
                              neutral_surface -
                          1.0)
              << "\n";
    if (iterations_first == 0) {
      iterations_first = p->Iterations();
    }
    EXPECT_LE(std::abs(p->Iterations() - iterations_first), 1);
    EXPECT_LT(difference, last);
    last = difference;
  }
  EXPECT_LT(last, 1e-5);
}
