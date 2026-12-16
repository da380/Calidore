#include "EquilibriumPotentialTestCommon.hpp"
#include "NonlinearTestCommon.hpp"
#include "RadialNonlinearReference.hpp"
#include "TestCommon.hpp"

/*
  Gates for a body in a frame that turns steadily at a given rate: the
  centrifugal potential as a potential given in space
  (CentrifugalSpatialPotential, SetAppliedPotential), acting on the
  solid, on a profile fluid through its level and on a surface mass, in
  the nonlinear class and in the linear referential class.

  The canned ball with a fluid core and a buffer, a neutral core by its
  profile, a mantle with the quadratic law.

  - Away from the reference the residual is the derivative of the
    energy and the tangent (the linear class at the state, with its
    border) the derivative of the residual, in two dimensions and in
    three (there about an axis that is none of the coordinates'), under
    a surface load: every term the potential adds is in these.
  - The first Newton step is the linear class with the applied
    potential.
  - In two dimensions a disc turning in its plane keeps the circle's
    symmetry, and an independent radial calculation has the rotation
    exactly (RadialNonlinearReference, omega2): a uniform surface mass
    at finite amplitude against it, and the linear class at a small
    load. The rotation is a strong one, the centrifugal acceleration an
    eighth of gravity at the surface, and it changes the response by
    several per cent, far above the agreement.
  - With a stably stratified core: the fluid's labels are then levels of
    the geopotential, and its border has the applied potential's terms
    in every coefficient. The derivatives again, in two dimensions.
  - With a thin ocean and ice (SetOcean, SetIce), in three dimensions:
    the sea surface is a level of the geopotential at the surface
    particle's place. The derivatives, the water's border and the
    column's weight among them; and under an ice cap the state is that
    of the same turning body with no ocean under the ice and the
    water's change given as a load, the change read from the state by
    the test with the applied potential at the particle's place in it.
*/

namespace {

using namespace equilibrium_potential_test;
using nonlinear_test::SmoothField;

constexpr real_t kLambda = 5.0, kMu = 5.0;

struct RotatingBody {
  int dim;
  Mesh parent;
  Array<int> body_attr{2}, complement_attr{1, 3}, core{1};
  SubMesh body, complement;
  H1_FECollection fec;
  FiniteElementSpace fes_u, fes_zeta, fes_c;
  CentrifugalSpatialPotential psi;
  SpatialPotentialCoefficient psi_c;
  Radial model;
  TabulatedProfile profile;
  radial_reference::RadialNonlinearReference reference;
  ConstantCoefficient lambda{kLambda}, mu{kMu};
  IsotropicElasticTensorCoefficient Xi;
  MatrixFunctionCoefficient T0;
  QuadraticMaterialLaw law;
  PWConstCoefficient rho;
  std::unique_ptr<EquilibriumPotential> potential;
  std::unique_ptr<SparseMatrix> E;
  Array<int> surface;
  // With an excess of its Bullen parameter the core is stably
  // stratified, of this degree, with an equation of state whose labels
  // go beyond the reference's levels (so that the fluid's terms are
  // twice differentiable near the reference, for the gates by
  // differences).
  int degree = 0;
  std::unique_ptr<HomotheticEquationOfState> wide;

  ProfileRegion Region() {
    ProfileRegion region{core, &profile, degree};
    region.equation_of_state = wide.get();
    return region;
  }

  static Mesh Load(int dim, int refinements) {
    Mesh mesh(CoreMeshFile(dim).c_str(), 1, 1);
    for (int l = 0; l < refinements; l++) {
      mesh.UniformRefinement();
    }
    return mesh;
  }
  // In two dimensions the rate; in three the angular velocity, about an
  // axis that is none of the coordinates'.
  static Vector Omega(int dim, real_t omega2) {
    const real_t rate = std::sqrt(omega2);
    if (dim == 2) {
      return Vector({rate});
    }
    Vector axis({0.3, 0.2, 1.0});
    axis *= rate / axis.Norml2();
    return axis;
  }
  // The core's density against the level its fluid lies on: the
  // geopotential's. In two dimensions that is a function of the radius;
  // in three the table is the sphere's and the fluid finds its own
  // figure, which is enough for the gates run there.
  static TabulatedProfile Profile(const Radial& model, int dim,
                                  real_t omega2) {
    std::vector<real_t> levels, densities;
    const int table = 2000;
    for (int i = 0; i <= table; i++) {
      const real_t r = kRc * std::sqrt(static_cast<real_t>(i) / table);
      levels.push_back(model.Potential(r) -
                       (dim == 2 ? 0.5 * omega2 * r * r : 0.0));
      densities.push_back(CoreDensity(r));
    }
    return TabulatedProfile(levels, densities);
  }

  RotatingBody(int dim_, int order, real_t omega2, int refinements = 0,
               real_t excess = 0.0, int degree_ = 0)
      : dim(dim_),
        parent(Load(dim_, refinements)),
        body(SubMesh::CreateFromDomain(parent, body_attr)),
        complement(SubMesh::CreateFromDomain(parent, complement_attr)),
        fec(order, dim_),
        fes_u(&body, &fec, dim_),
        fes_zeta(&parent, &fec),
        fes_c(&complement, &fec, dim_),
        psi(dim_, Omega(dim_, omega2)),
        psi_c(psi, nullptr),
        model(Model(dim_)),
        profile(Profile(model, dim_, omega2)),
        reference{dim_, kRc, kR, kG, kRhoM, kLambda, kMu, &profile,
                  profile.LowestLevel()},
        Xi(dim_, lambda, mu),
        T0(dim_,
           [this](const Vector& x, DenseMatrix& S) {
             S.SetSize(x.Size());
             S = 0.0;
             const real_t p = reference.ShellPressure(x.Norml2());
             for (int i = 0; i < x.Size(); i++) {
               S(i, i) = -p;
             }
           }),
        law(dim_, Xi, &T0),
        rho(MantleDensity()) {
    reference.omega2 = dim == 2 ? omega2 : 0.0;
    reference.Prepare(profile);
    if (excess > 0.0) {
      degree = degree_;
      profile.SetBullenExcess(excess);
      const real_t range = profile.HighestLevel() - profile.LowestLevel();
      wide = std::make_unique<HomotheticEquationOfState>(
          profile, profile.LowestLevel() - 0.1 * range,
          profile.HighestLevel() + 0.1 * range);
    }
    potential = std::make_unique<EquilibriumPotential>(
        fes_zeta, rho, std::vector<ProfileRegion>{{core, &profile}}, kG,
        DtNDegree(dim));
    if (omega2 > 0.0) {
      potential->SetAppliedPotential(psi_c);
    }
    Vector start(1);
    start = 2.0;
    potential->SetStartFromDensities(start);
    EXPECT_TRUE(potential->Solve());
    E = NewRadialContinuation(fes_u, fes_c, core, kRc, kR, OuterRadius(dim));
    surface.SetSize(body.bdr_attributes.Max());
    surface = 0;
    surface[body.bdr_attributes.Max() - 1] = 1;
  }

  std::unique_ptr<QuasiStaticSelfGravitatingProblem> Problem(
      Coefficient* sigma = nullptr) {
    auto p = std::make_unique<QuasiStaticSelfGravitatingProblem>(
        &fes_u, &fes_zeta, &fes_c, *E, law, rho, kG, DtNDegree(dim));
    p->SetAppliedPotential(psi);
    p->SetProfileFluid({Region()}, potential->Potential());
    if (sigma) {
      p->SetSurfaceLoad(*sigma, surface);
    }
    return p;
  }

  // The linear class about the reference, under a load. With
  // `load_stiffness` the operator has the second variation of the
  // load's own energy in the applied potential as well, which is of
  // second order in the load and Newton's tangent's, not the linear
  // theory's.
  struct Linear {
    IdentityDiffeomorphism identity;
    ReferentialElasticRheology rheology;
    GridFunctionCoefficient zeta0;
    LinearQuasiStaticReferentialSelfGravitatingProblem problem;
    Linear(RotatingBody& b, Coefficient& sigma, bool load_stiffness = false)
        : identity(b.dim),
          rheology(b.dim, b.Xi, b.T0, identity),
          zeta0(&b.potential->Potential()),
          problem(&b.fes_u, &b.fes_zeta, rheology, b.rho, kG, DtNDegree(b.dim),
                  &zeta0) {
      problem.SetAppliedPotential(b.psi);
      problem.SetProfileFluid(b.fes_c, *b.E,
                              {ProfileRegion{b.core, &b.profile}});
      problem.SetSurfaceLoad(sigma, b.surface);
      if (load_stiffness) {
        problem.SetAppliedPotentialSurfaceMass(sigma, b.surface);
      }
      problem.SetRelTol(1e-12);
      problem.AssembleForce(0.0);
      EXPECT_TRUE(problem.Solve());
    }
  };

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

real_t Load(const Vector& x) {
  const real_t r = x.Norml2();
  const real_t c = x(x.Size() - 1) / r;
  return 0.02 * (1.0 + 0.3 * x(0) / r + 0.5 * (2.0 * c * c - 1.0));
}

class RotatingDim : public testing::TestWithParam<int> {};

}  // namespace

TEST_P(RotatingDim, ResidualAndTangentByDifferences) {
  const int dim = GetParam();
  RotatingBody b(dim, 2, 1.0);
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
  FunctionCoefficient eta_c(
      [](const Vector& x) { return std::sin(0.8 * x[0] + 1.9 * x[1]); });
  GridFunction u0(&b.fes_u), v(&b.fes_u), w(&b.fes_u);
  GridFunction z0(&b.fes_zeta), chi(&b.fes_zeta), eta(&b.fes_zeta);
  u0.ProjectCoefficient(u_c);
  v.ProjectCoefficient(v_c);
  w.ProjectCoefficient(w_c);
  z0.ProjectCoefficient(z_c);
  z0 += p->ReferencePotential();
  chi.ProjectCoefficient(chi_c);
  eta.ProjectCoefficient(eta_c);
  const real_t gamma0 = 0.03, v_gamma = 0.7, w_gamma = -1.3;
  auto set = [&](real_t step, const GridFunction& du, const GridFunction& dz,
                 real_t dgamma) {
    p->Displacement() = u0;
    p->Displacement().Add(step, du);
    p->Potential() = z0;
    p->Potential().Add(step, dz);
    p->LevelShifts()(0) = gamma0 + step * dgamma;
  };
  const real_t h = 1e-4;
  auto derivative = [&](const GridFunction& du, const GridFunction& dz,
                        real_t dgamma, auto&& value) {
    auto at = [&](real_t step) {
      set(step, du, dz, dgamma);
      return value();
    };
    return (8.0 * (at(h) - at(-h)) - (at(2.0 * h) - at(-2.0 * h))) /
           (12.0 * h);
  };
  set(0.0, v, chi, v_gamma);
  Vector r_u, r_zeta, r_gamma;
  p->Residual(r_u, r_zeta, r_gamma);
  const real_t pairing = r_u * v + r_zeta * chi + r_gamma(0) * v_gamma;
  const real_t dE = derivative(v, chi, v_gamma, [&] { return p->Energy(); });
  EXPECT_NEAR(dE, pairing, 1e-6 * std::abs(pairing));

  set(0.0, v, chi, v_gamma);
  auto& tangent = p->Tangent();
  Vector k_u, k_zeta;
  tangent.ApplyBlockOperator(w, eta, k_u, k_zeta);
  k_u.Add(w_gamma, tangent.ProfileFluidColumnU(0));
  k_zeta.Add(w_gamma, tangent.ProfileFluidColumnZeta(0));
  const real_t k_gamma = tangent.ProfileFluidColumnU(0) * w +
                         tangent.ProfileFluidColumnZeta(0) * eta +
                         tangent.ProfileFluidBlock()(0, 0) * w_gamma;
  const real_t vKw = k_u * v + k_zeta * chi + k_gamma * v_gamma;
  const real_t dr = derivative(w, eta, w_gamma, [&] {
    Vector a_u, a_zeta, a_gamma;
    p->Residual(a_u, a_zeta, a_gamma);
    return a_u * v + a_zeta * chi + a_gamma(0) * v_gamma;
  });
  EXPECT_NEAR(dr, vKw, 1e-6 * std::abs(vKw));

  // The load's own part: the problem's numbers less those of the same
  // body without the load, at the same states. The load's energy in the
  // applied potential, its force and its part of the tangent are
  // integrated on one rule, so the three agree as the differences
  // allow, on the load's part alone.
  auto bare = b.Problem();
  auto set_bare = [&](real_t step, const GridFunction& du,
                      const GridFunction& dz, real_t dgamma) {
    bare->Displacement() = u0;
    bare->Displacement().Add(step, du);
    bare->Potential() = z0;
    bare->Potential().Add(step, dz);
    bare->LevelShifts()(0) = gamma0 + step * dgamma;
  };
  auto derivative_of_load = [&](const GridFunction& du, const GridFunction& dz,
                                real_t dgamma, auto&& value) {
    auto at = [&](real_t step) {
      set(step, du, dz, dgamma);
      set_bare(step, du, dz, dgamma);
      return value(*p) - value(*bare);
    };
    return (8.0 * (at(h) - at(-h)) - (at(2.0 * h) - at(-2.0 * h))) /
           (12.0 * h);
  };
  auto row = [&](QuasiStaticSelfGravitatingProblem& problem) {
    Vector a_u, a_zeta, a_gamma;
    problem.Residual(a_u, a_zeta, a_gamma);
    return a_u * v + a_zeta * chi + a_gamma(0) * v_gamma;
  };
  set(0.0, v, chi, v_gamma);
  set_bare(0.0, v, chi, v_gamma);
  const real_t load_pairing = row(*p) - row(*bare);
  auto& bare_tangent = bare->Tangent();
  Vector b_u, b_zeta;
  bare_tangent.ApplyBlockOperator(w, eta, b_u, b_zeta);
  b_u.Add(w_gamma, bare_tangent.ProfileFluidColumnU(0));
  b_zeta.Add(w_gamma, bare_tangent.ProfileFluidColumnZeta(0));
  const real_t load_vKw =
      vKw - (b_u * v + b_zeta * chi +
             (bare_tangent.ProfileFluidColumnU(0) * w +
              bare_tangent.ProfileFluidColumnZeta(0) * eta +
              bare_tangent.ProfileFluidBlock()(0, 0) * w_gamma) *
                 v_gamma);
  const real_t load_dE = derivative_of_load(
      v, chi, v_gamma, [](QuasiStaticSelfGravitatingProblem& problem) {
        return problem.Energy();
      });
  const real_t load_dr = derivative_of_load(w, eta, w_gamma, row);
  std::cout << dim << "-D, the load's part: dE " << load_dE << " against "
            << load_pairing << " (" << load_dE / load_pairing - 1.0
            << "); v K w " << load_vKw << " against " << load_dr << " ("
            << load_vKw / load_dr - 1.0 << ")\n";
  EXPECT_NEAR(load_dE, load_pairing, 1e-7 * std::abs(load_pairing));
  EXPECT_NEAR(load_dr, load_vKw, 1e-7 * std::abs(load_vKw));

  // What the rotation adds is in what was compared: without it the same
  // numbers are others.
  RotatingBody still(dim, 2, 0.0);
  auto q = still.Problem(&sigma);
  q->Displacement() = u0;
  q->Potential() = z0;
  q->Potential() -= p->ReferencePotential();
  q->Potential() += q->ReferencePotential();
  q->LevelShifts()(0) = gamma0;
  Vector s_u, s_zeta, s_gamma;
  q->Residual(s_u, s_zeta, s_gamma);
  const real_t without = s_u * v + s_zeta * chi + s_gamma(0) * v_gamma;
  std::cout << dim << "-D: dE " << dE << " against " << pairing << "; v K w "
            << vKw << " against " << dr << "; the pairing without rotation "
            << without << "\n";
  EXPECT_GT(std::abs(without - pairing), 1e-3 * std::abs(pairing));
}

INSTANTIATE_TEST_SUITE_P(Dims, RotatingDim, testing::Values(2, 3));

TEST(RotatingProfileFluid, TheFirstStepIsTheLinearProblem) {
  const int dim = 2;
  RotatingBody b(dim, 2, 1.0);
  FunctionCoefficient sigma(Load);
  auto p = b.Problem(&sigma);
  p->Options().max_iterations = 1;
  (void)p->Solve();
  // Newton's tangent at the reference is the linear class's operator
  // with one term more, the second variation of the load's energy in
  // the applied potential (the load is a mass, and where it is carried
  // the centrifugal force on it changes): of the load's order beside
  // the rest, so the first step is the linear theory to that order
  // only, and is the linear class with that term to rounding.
  RotatingBody::Linear with_term(b, sigma, true);
  RotatingBody::Linear linear(b, sigma);
  GridFunction change(p->Potential());
  change -= p->ReferencePotential();
  const real_t du =
      RelDiff(p->Displacement(), with_term.problem.Displacement());
  const real_t dz = RelDiff(change, with_term.problem.Potential());
  const real_t theory =
      RelDiff(p->Displacement(), linear.problem.Displacement());
  std::cout << "one step against the linear class with the load's term: "
               "displacement "
            << du << ", potential " << dz
            << "; against the linear theory: displacement " << theory << "\n";
  EXPECT_LT(du, 1e-4);
  EXPECT_LT(dz, 1e-4);
  EXPECT_LT(theory, 2e-2);
}

// A disc turning in its plane under a uniform surface mass, against the
// independent radial calculation with the rotation.
TEST(RotatingProfileFluid, AUniformLoadAgainstTheIndependentCalculation) {
  const int dim = 2;
  const real_t omega2 = 1.0, sigma_value = 0.02, small = 1e-6;
  std::vector<real_t> errors;
  for (int refinements = 0; refinements < 2; refinements++) {
    RotatingBody b(dim, 2, omega2, refinements);
    ConstantCoefficient sigma(sigma_value);
    auto p = b.Problem(&sigma);
    p->Options().refresh_contraction = 0.0;
    ASSERT_TRUE(p->Solve());
    const auto at = b.reference.Solve(sigma_value);
    const real_t surface = b.MeanRadial(p->Displacement(), kR);
    const real_t wall = b.MeanRadial(p->Displacement(), kRc);

    ConstantCoefficient small_sigma(small);
    RotatingBody::Linear linear(b, small_sigma);
    const auto at_small = b.reference.Solve(small);
    const real_t linear_surface =
        b.MeanRadial(linear.problem.Displacement(), kR);
    const real_t linear_wall = b.MeanRadial(linear.problem.Displacement(), kRc);

    // The same without rotation, for what the rotation does.
    auto still = b.reference;
    still.omega2 = 0.0;
    TabulatedProfile still_profile =
        RotatingBody::Profile(b.model, dim, 0.0);
    still.profile = &still_profile;
    still.centre_level = still_profile.LowestLevel();
    still.Prepare(still_profile);
    const auto at_rest = still.Solve(sigma_value);

    errors.push_back(std::abs(surface / at.surface_displacement - 1.0));
    const real_t wall_error = std::abs(wall / at.wall_displacement - 1.0);
    const real_t linear_error =
        std::abs(linear_surface / at_small.surface_displacement - 1.0);
    const real_t linear_wall_error =
        std::abs(linear_wall / at_small.wall_displacement - 1.0);
    const real_t rotation =
        std::abs(at.surface_displacement / at_rest.surface_displacement - 1.0);
    std::cout << "refinements " << refinements << ": surface " << surface
              << " against " << at.surface_displacement << " (error "
              << errors.back() << "); wall " << wall << " against "
              << at.wall_displacement << " (error " << wall_error
              << "); the linear class at a small load: surface "
              << linear_error << ", wall " << linear_wall_error
              << "; the rotation changes the surface's displacement by "
              << rotation << "; " << p->Iterations() << " iterations\n";
    EXPECT_LT(errors.back(), 1e-4);
    EXPECT_LT(wall_error, 1e-4);
    EXPECT_LT(linear_error, 1e-4);
    EXPECT_LT(linear_wall_error, 1e-4);
    EXPECT_GT(rotation, 100.0 * errors.back());
  }
  EXPECT_LT(errors[1], errors[0]);
}

// A stably stratified core in the turning frame: the residual and the
// tangent with the border's several coefficients.
TEST(RotatingProfileFluid, AStratifiedCoreByDifferences) {
  const int dim = 2;
  const real_t excess = 0.3;
  RotatingBody b(dim, 2, 1.0, 0, excess, 3);
  FunctionCoefficient sigma(Load);
  auto p = b.Problem(&sigma);
  const int n = p->LevelShifts().Size();
  ASSERT_EQ(n, 4);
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
  FunctionCoefficient eta_c(
      [](const Vector& x) { return std::sin(0.8 * x[0] + 1.9 * x[1]); });
  GridFunction u0(&b.fes_u), v(&b.fes_u), w(&b.fes_u);
  GridFunction z0(&b.fes_zeta), chi(&b.fes_zeta), eta(&b.fes_zeta);
  u0.ProjectCoefficient(u_c);
  v.ProjectCoefficient(v_c);
  w.ProjectCoefficient(w_c);
  z0.ProjectCoefficient(z_c);
  z0 += p->ReferencePotential();
  chi.ProjectCoefficient(chi_c);
  eta.ProjectCoefficient(eta_c);
  // The change of the Bernoulli function and its variations, of the
  // stratification's size (the maximum over the labels is then not
  // degenerate).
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
  set(0.0, v, chi, v_gamma);
  Vector r_u, r_zeta, r_gamma;
  p->Residual(r_u, r_zeta, r_gamma);
  const real_t pairing = r_u * v + r_zeta * chi + r_gamma * v_gamma;
  const real_t dE = derivative(v, chi, v_gamma, [&] { return p->Energy(); });
  EXPECT_NEAR(dE, pairing, 1e-5 * std::abs(pairing));

  set(0.0, v, chi, v_gamma);
  auto& tangent = p->Tangent();
  Vector k_u, k_zeta, k_gamma(n);
  tangent.ApplyBlockOperator(w, eta, k_u, k_zeta);
  for (int k = 0; k < n; k++) {
    k_u.Add(w_gamma[k], tangent.ProfileFluidColumnU(k));
    k_zeta.Add(w_gamma[k], tangent.ProfileFluidColumnZeta(k));
    k_gamma[k] = tangent.ProfileFluidColumnU(k) * w +
                 tangent.ProfileFluidColumnZeta(k) * eta;
    for (int l = 0; l < n; l++) {
      k_gamma[k] += tangent.ProfileFluidBlock()(k, l) * w_gamma[l];
    }
  }
  const real_t vKw = k_u * v + k_zeta * chi + k_gamma * v_gamma;
  const real_t dr = derivative(w, eta, w_gamma, [&] {
    Vector a_u, a_zeta, a_gamma;
    p->Residual(a_u, a_zeta, a_gamma);
    return a_u * v + a_zeta * chi + a_gamma * v_gamma;
  });
  // The border's rows by themselves, where the applied potential's part
  // of a stratified fluid's columns is.
  GridFunction zero_z(&b.fes_zeta);
  zero_z = 0.0;
  Vector no_gamma(n);
  no_gamma = 0.0;
  const real_t rows = derivative(w, zero_z, no_gamma, [&] {
    Vector a_u, a_zeta, a_gamma;
    p->Residual(a_u, a_zeta, a_gamma);
    return a_gamma * v_gamma;
  });
  set(0.0, v, chi, v_gamma);
  real_t rows_tangent = 0.0;
  for (int k = 0; k < n; k++) {
    rows_tangent += v_gamma[k] * (tangent.ProfileFluidColumnU(k) * w);
  }
  std::cout << "stratified: dE " << dE << " against " << pairing << "; v K w "
            << vKw << " against " << dr << "; the border's rows in the "
            << "displacement " << rows_tangent << " against " << rows << "\n";
  EXPECT_NEAR(dr, vKw, 1e-5 * std::abs(vKw));
  EXPECT_NEAR(rows, rows_tangent, 1e-5 * std::abs(rows_tangent));
}

namespace {

// The depth of the sea floor below the reference's sea level: a slope
// from the south (deep) to the north (land), with a part in longitude.
real_t Depth(const Vector& x) {
  const real_t r = x.Norml2();
  return 0.03 * (-x[2] / r + 0.3 * x[0] * x[1] / (r * r));
}

real_t SurfaceGravity(const RotatingBody& b) {
  return b.model.q.back() / (kR * kR);
}

// The water's change of mass per unit area read from a state by the
// test: rho_w [(b + s)_+ - b_+] with
//   s = (the sea level's change - the potential's change
//        - [psi(X + u) - psi(X)]) / g
// on the body's boundary. With `turning` false the applied potential's
// part is left out.
class TurningWaterChange : public Coefficient {
 public:
  TurningWaterChange(const GridFunction& change, const GridFunction& u,
                     const SpatialPotential& psi, real_t sea, real_t g,
                     real_t rho_w, bool turning = true)
      : change_(change),
        u_(u),
        psi_(psi),
        sea_(sea),
        g_(g),
        rho_w_(rho_w),
        turning_(turning) {}
  real_t Eval(ElementTransformation& T, const IntegrationPoint& ip) override {
    Vector x(3), value;
    T.SetIntPoint(&ip);
    T.Transform(ip, x);
    const real_t b = Depth(x);
    real_t s = sea_ - change_.GetValue(T, ip);
    if (turning_) {
      u_.GetVectorValue(T, ip, value);
      const real_t at_rest = psi_.Value(x);
      x += value;
      s -= psi_.Value(x) - at_rest;
    }
    s /= g_;
    T.SetIntPoint(&ip);
    return rho_w_ * (std::max(b + s, real_t(0)) - std::max(b, real_t(0)));
  }

 private:
  const GridFunction& change_;
  const GridFunction& u_;
  const SpatialPotential& psi_;
  real_t sea_, g_, rho_w_;
  bool turning_;
};

real_t SurfaceIntegral(RotatingBody& b, Coefficient& c) {
  real_t sum = 0.0;
  for (int be = 0; be < b.body.GetNBE(); be++) {
    if (!b.surface[b.body.GetBdrAttribute(be) - 1]) {
      continue;
    }
    auto* T = b.body.GetBdrElementTransformation(be);
    const IntegrationRule& rule = IntRules.Get(T->GetGeometryType(), 12);
    for (int q = 0; q < rule.GetNPoints(); q++) {
      const IntegrationPoint& ip = rule.IntPoint(q);
      T->SetIntPoint(&ip);
      const real_t value = c.Eval(*T, ip);
      T->SetIntPoint(&ip);
      sum += ip.weight * T->Weight() * value;
    }
  }
  return sum;
}

}  // namespace

// The thin ocean in the turning frame, with ice that has a grounding
// line and under a surface load: the residual with the water's row is
// the derivative of the energy, and the tangent, with the water's
// border, the derivative of the residual. The steps are small, for the
// kinks of the shoreline and of the grounding line.
TEST(RotatingOcean, ResidualAndTangentByDifferences) {
  const int dim = 3;
  RotatingBody b(dim, 1, 1.0);
  const real_t g = SurfaceGravity(b);
  FunctionCoefficient sigma(Load);
  FunctionCoefficient depth(Depth);
  ConstantCoefficient gravity(g);
  auto sheet = [](const Vector& x) {
    return 0.4 * 0.5 * (1.0 + std::tanh(4.0 * x[2] / x.Norml2()));
  };
  FunctionCoefficient ice_before(
      [sheet](const Vector& x) { return 0.006 * sheet(x); });
  FunctionCoefficient ice_now(
      [sheet](const Vector& x) { return 0.012 * sheet(x); });
  auto p = b.Problem(&sigma);
  p->SetOcean(depth, gravity, 0.4, b.surface);
  p->SetIce(ice_before, ice_now);

  VectorFunctionCoefficient u_c(
      dim, [](const Vector& x, Vector& u) { SmoothField(x, u, 0.02, 0.3); });
  VectorFunctionCoefficient v_c(
      dim, [](const Vector& x, Vector& u) { SmoothField(x, u, 1.0, 1.1); });
  VectorFunctionCoefficient w_c(
      dim, [](const Vector& x, Vector& u) { SmoothField(x, u, 1.0, 2.7); });
  FunctionCoefficient z_c([g](const Vector& x) {
    return 0.02 * g * std::sin(1.7 * x[0] + 0.4) * std::cos(1.1 * x[1] - 0.2) *
           std::cos(0.8 * x[2]);
  });
  FunctionCoefficient chi_c([](const Vector& x) {
    return std::cos(1.3 * x[0] - 0.6) * std::sin(0.9 * x[1] + 0.5 + x[2]);
  });
  FunctionCoefficient eta_c([](const Vector& x) {
    return std::sin(0.8 * x[0] + 1.9 * x[1] - 0.7 * x[2]);
  });
  GridFunction u0(&b.fes_u), v(&b.fes_u), w(&b.fes_u);
  GridFunction z0(&b.fes_zeta), chi(&b.fes_zeta), eta(&b.fes_zeta);
  u0.ProjectCoefficient(u_c);
  v.ProjectCoefficient(v_c);
  w.ProjectCoefficient(w_c);
  z0.ProjectCoefficient(z_c);
  z0 += p->ReferencePotential();
  chi.ProjectCoefficient(chi_c);
  eta.ProjectCoefficient(eta_c);
  GridFunction no_u(&b.fes_u), no_z(&b.fes_zeta);
  no_u = 0.0;
  no_z = 0.0;
  const real_t gamma0 = 0.03, v_gamma = 0.7, w_gamma = -1.3;
  const real_t sea0 = 0.004 * g, v_sea = 0.9, w_sea = 1.4;
  auto set = [&](real_t step, const GridFunction& du, const GridFunction& dz,
                 real_t dgamma, real_t dsea) {
    p->Displacement() = u0;
    p->Displacement().Add(step, du);
    p->Potential() = z0;
    p->Potential().Add(step, dz);
    p->LevelShifts()(0) = gamma0 + step * dgamma;
    p->SeaLevel() = sea0 + step * dsea;
  };
  const real_t h = 2e-6;
  auto derivative = [&](const GridFunction& du, const GridFunction& dz,
                        real_t dgamma, real_t dsea, auto&& value) {
    auto at = [&](real_t step) {
      set(step, du, dz, dgamma, dsea);
      return value();
    };
    return (at(h) - at(-h)) / (2.0 * h);
  };
  auto pair = [&] {
    Vector a_u, a_zeta, a_gamma;
    p->Residual(a_u, a_zeta, a_gamma);
    return a_u * v + a_zeta * chi + a_gamma(0) * v_gamma +
           p->SeaResidual() * v_sea;
  };

  set(0.0, v, chi, v_gamma, v_sea);
  const real_t pairing = pair();
  const real_t dE =
      derivative(v, chi, v_gamma, v_sea, [&] { return p->Energy(); });
  EXPECT_NEAR(dE, pairing, 2e-6 * std::abs(pairing));
  // The displacement by itself, where the column's weight is; and the
  // sea level by itself.
  set(0.0, v, chi, v_gamma, v_sea);
  Vector r_u, r_zeta, r_gamma;
  p->Residual(r_u, r_zeta, r_gamma);
  const real_t r_sea = p->SeaResidual();
  const real_t dE_u =
      derivative(v, no_z, 0.0, 0.0, [&] { return p->Energy(); });
  const real_t dE_s =
      derivative(no_u, no_z, 0.0, v_sea, [&] { return p->Energy(); });
  EXPECT_NEAR(dE_u, r_u * v, 2e-6 * std::abs(r_u * v));
  EXPECT_NEAR(dE_s, r_sea * v_sea, 2e-6 * std::abs(r_sea * v_sea));

  set(0.0, v, chi, v_gamma, v_sea);
  auto& tangent = p->Tangent();
  Vector k_u, k_zeta;
  tangent.ApplyBlockOperator(w, eta, k_u, k_zeta);
  k_u.Add(w_gamma, tangent.ProfileFluidColumnU(0));
  k_zeta.Add(w_gamma, tangent.ProfileFluidColumnZeta(0));
  k_u.Add(w_sea, tangent.WaterColumnU());
  k_zeta.Add(w_sea, tangent.WaterColumnZeta());
  const real_t k_gamma = tangent.ProfileFluidColumnU(0) * w +
                         tangent.ProfileFluidColumnZeta(0) * eta +
                         tangent.ProfileFluidBlock()(0, 0) * w_gamma;
  const real_t k_sea = tangent.WaterColumnU() * w +
                       tangent.WaterColumnZeta() * eta +
                       tangent.WaterBlock() * w_sea;
  const real_t vKw =
      k_u * v + k_zeta * chi + k_gamma * v_gamma + k_sea * v_sea;
  const real_t dr = derivative(w, eta, w_gamma, w_sea, pair);
  EXPECT_NEAR(dr, vKw, 2e-6 * std::abs(vKw));
  // The water's row; and its column on the displacement, which is there
  // because the body turns.
  const real_t d_sea_row = derivative(w, eta, w_gamma, w_sea,
                                      [&] {
                                        Vector a_u, a_zeta, a_gamma;
                                        p->Residual(a_u, a_zeta, a_gamma);
                                        return p->SeaResidual();
                                      });
  EXPECT_NEAR(d_sea_row, k_sea, 2e-6 * std::abs(k_sea));
  const real_t column_u = tangent.WaterColumnU() * v;
  const real_t d_column_u = derivative(no_u, no_z, 0.0, 1.0, [&] {
    Vector a_u, a_zeta, a_gamma;
    p->Residual(a_u, a_zeta, a_gamma);
    return a_u * v;
  });
  EXPECT_NEAR(d_column_u, column_u, 2e-6 * std::abs(column_u));
  // The displacement's block and its coupling to the potential, the
  // water's parts of them among the rest: by the displacement's row
  // against the displacement and against the potential.
  Vector ku_u, ku_z, kz_u, kz_z;
  tangent.ApplyBlockOperator(w, no_z, ku_u, ku_z);
  tangent.ApplyBlockOperator(no_u, eta, kz_u, kz_z);
  const real_t d_uu = derivative(w, no_z, 0.0, 0.0, [&] {
    Vector a_u, a_zeta, a_gamma;
    p->Residual(a_u, a_zeta, a_gamma);
    return a_u * v;
  });
  const real_t d_uz = derivative(no_u, eta, 0.0, 0.0, [&] {
    Vector a_u, a_zeta, a_gamma;
    p->Residual(a_u, a_zeta, a_gamma);
    return a_u * v;
  });
  EXPECT_NEAR(d_uu, ku_u * v, 2e-6 * std::abs(ku_u * v));
  EXPECT_NEAR(d_uz, kz_u * v, 2e-6 * std::abs(kz_u * v));
  std::cout << "the ocean in the turning frame: dE " << dE << " against "
            << pairing << " (the displacement " << dE_u << " against "
            << r_u * v << ", the sea level " << dE_s << " against "
            << r_sea * v_sea << "); v K w " << vKw << " against " << dr
            << "; the water's row " << k_sea << " against " << d_sea_row
            << "; its column on the displacement " << column_u << " against "
            << d_column_u << " (on the potential "
            << tangent.WaterColumnZeta() * chi
            << "); the displacement's row against the displacement "
            << ku_u * v << " against " << d_uu << ", against the potential "
            << kz_u * v << " against " << d_uz << "\n";
  // The column on the displacement is no small part.
  EXPECT_GT(std::abs(column_u),
            1e-2 * std::abs(tangent.WaterColumnZeta() * chi));
}

// Under an ice cap, as a load, in the turning frame: the state is that
// of the same turning body with no ocean, under the ice and the water's
// change as a load. The test reads the change from the state with the
// applied potential at the particle's place in the sea surface's rise;
// read without it the change is another, by far more than the
// agreement.
TEST(RotatingOcean, TheWaterIsALoadInTheTurningFrame) {
  const int dim = 3;
  const real_t rho_w = 0.4;
  RotatingBody b(dim, 2, 1.0);
  const real_t g = SurfaceGravity(b);
  FunctionCoefficient ice([](const Vector& x) {
    return 0.012 * std::exp(-8.0 * (1.0 - x[2] / x.Norml2()));
  });
  FunctionCoefficient depth(Depth);
  ConstantCoefficient gravity(g);
  auto p = b.Problem(&ice);
  p->SetOcean(depth, gravity, rho_w, b.surface);
  p->Options().eliminate_fluid_border = true;
  p->Options().refresh_contraction = 0.0;
  ASSERT_TRUE(p->Solve());
  const real_t ice_mass = SurfaceIntegral(b, ice);

  FiniteElementSpace fes_zb(&b.body, &b.fec);
  GridFunction change(p->Potential()), change_body(&fes_zb);
  change -= p->ReferencePotential();
  SubMesh::Transfer(change, change_body);
  TurningWaterChange water(change_body, p->Displacement(), b.psi,
                           p->SeaLevel(), g, rho_w);
  TurningWaterChange at_rest(change_body, p->Displacement(), b.psi,
                             p->SeaLevel(), g, rho_w, false);
  const real_t water_mass = SurfaceIntegral(b, water);
  SumCoefficient difference(water, at_rest, 1.0, -1.0);
  ProductCoefficient squared(difference, difference);
  ProductCoefficient water_squared(water, water);
  const real_t without = std::sqrt(SurfaceIntegral(b, squared) /
                                   SurfaceIntegral(b, water_squared));

  SumCoefficient load(ice, water);
  auto dry = b.Problem(&load);
  dry->Options().eliminate_fluid_border = true;
  dry->Options().refresh_contraction = 0.0;
  ASSERT_TRUE(dry->Solve());
  GridFunction dry_change(dry->Potential());
  dry_change -= dry->ReferencePotential();
  const real_t du = RelDiff(p->Displacement(), dry->Displacement());
  const real_t dz = RelDiff(change, dry_change);
  std::cout << "the ocean under an ice cap in the turning frame: "
            << p->Iterations() << " iterations; the sea surface's change "
            << "over g " << p->SeaLevel() / g << "; the water's residual "
            << "over the ice's mass " << p->SeaResidual() / ice_mass
            << "; the water's change " << water_mass
            << " against the ice's mass " << ice_mass
            << "; against the turning body with the water as a load: "
            << "displacement " << du << ", potential " << dz
            << "; the water's change read without the applied potential "
            << "differs by " << without << " of it\n";
  EXPECT_LT(std::abs(p->SeaResidual()), 1e-9 * ice_mass);
  EXPECT_NEAR(water_mass, -ice_mass, 2e-3 * ice_mass);
  EXPECT_LT(du, 5e-3);
  EXPECT_LT(dz, 5e-3);
  EXPECT_GT(without, 10.0 * std::max(du, dz));
}
