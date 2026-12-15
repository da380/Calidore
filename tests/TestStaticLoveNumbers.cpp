#include "EquilibriumPotentialTestCommon.hpp"
#include "RadialLoveReference.hpp"
#include "RadialNonlinearReference.hpp"
#include "TestCommon.hpp"

/*
  The static response of a body with a fluid core to a surface mass of
  one harmonic degree, at degrees one and above, against an independent
  radial calculation: the load Love numbers of the linear referential
  class with a profile fluid.

  The canned ball with a fluid core and a buffer, in three dimensions;
  the tests' radial model, its core's profile; a mantle with the
  quadratic law about the hydrostatic stress of the radial reference.
  The radial calculation (RadialLoveReference) is the linear theory's
  six equations in the mantle and the potential's equation in the fluid,
  in the usual variables: the perturbation of the potential at a place,
  and the moduli of small motions about the hydrostatic stress, which
  are the law's with the pressure added to the first and taken from the
  second. The class's potential is the change at the particle, and that
  is what is compared.

  - The radial calculation itself, against the closed form of a
    homogeneous incompressible sphere; and at degree one, where the
    surface's conditions are dependent, what is left of the one a choice
    of frame replaces.
  - The class at degrees one to four: the radial and the tangential
    displacement of the surface and the potential there, by their
    harmonic coefficients. At degree one the class's frame and the
    radial calculation's are not the same, and what is compared does not
    depend on the frame: the radial displacement less the tangential,
    and the potential at the particle. The canned mesh is coarse: at
    order two the two agree to half a per cent at degree two and to two
    per cent at degree four, and at order three (degrees one and two
    here) to twenty times better.
*/

namespace {

using namespace equilibrium_potential_test;
using radial_reference::RadialLoveReference;

constexpr real_t kLambda = 5.0, kMu = 5.0;

// The derivative of the Legendre polynomial of degree l.
real_t LegendreSlope(int l, real_t x) {
  real_t slope = 0.0;
  for (int n = 1; n <= l; n++) {
    slope = n * std::legendre(n - 1, x) + x * slope;
  }
  return slope;
}

struct LoveBody {
  static constexpr int dim = 3;
  Mesh parent;
  Array<int> body_attr{2}, complement_attr{1, 3}, core{1};
  SubMesh body, complement;
  H1_FECollection fec;
  FiniteElementSpace fes_u, fes_zeta, fes_c, fes_surface;
  Radial model;
  TabulatedProfile profile;
  radial_reference::RadialNonlinearReference reference;
  ConstantCoefficient lambda{kLambda}, mu{kMu};
  IsotropicElasticTensorCoefficient Xi;
  MatrixFunctionCoefficient T0;
  PWConstCoefficient rho;
  std::unique_ptr<EquilibriumPotential> potential;
  std::unique_ptr<SparseMatrix> E;
  Array<int> surface;

  explicit LoveBody(int order)
      : parent(CoreMeshFile(dim).c_str(), 1, 1),
        body(SubMesh::CreateFromDomain(parent, body_attr)),
        complement(SubMesh::CreateFromDomain(parent, complement_attr)),
        fec(order, dim),
        fes_u(&body, &fec, dim),
        fes_zeta(&parent, &fec),
        fes_c(&complement, &fec, dim),
        fes_surface(&body, &fec),
        model(Model(dim)),
        profile(ModelProfile(model)),
        reference{dim, kRc, kR, kG, kRhoM, kLambda, kMu, &profile,
                  profile.LowestLevel()},
        Xi(dim, lambda, mu),
        T0(dim,
           [this](const Vector& x, DenseMatrix& S) {
             S.SetSize(dim);
             S = 0.0;
             const real_t p = reference.ShellPressure(x.Norml2());
             for (int i = 0; i < dim; i++) {
               S(i, i) = -p;
             }
           }),
        rho(MantleDensity()) {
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
  }

  // The radial calculation of the same model.
  RadialLoveReference RadialCalculation() const {
    return RadialLoveReference{
        kRc,
        kR,
        kG,
        [](real_t r) { return CoreDensity(r); },
        [](real_t r) { return -2.0 * kRhoC * kA * r; },
        kRhoM,
        [this](real_t r) { return kLambda + reference.ShellPressure(r); },
        [this](real_t r) { return kMu - reference.ShellPressure(r); }};
  }

  struct Coefficients {
    real_t u, v, zeta;
  };

  // The coefficients of a displacement and of a scalar on the surface
  // against the harmonic of degree l about the last axis: of the radial
  // part against P_l, of the tangential part against its surface
  // gradient, of the scalar against P_l.
  Coefficients Analyse(int l, const GridFunction& u,
                       const GridFunction& zeta_on_ball) {
    GridFunction zeta(&fes_surface);
    SubMesh::Transfer(zeta_on_ball, zeta);
    real_t su = 0.0, sv = 0.0, sz = 0.0, norm = 0.0, norm_slope = 0.0;
    Vector x(dim), value, t(dim);
    for (int be = 0; be < body.GetNBE(); be++) {
      if (!surface[body.GetBdrAttribute(be) - 1]) {
        continue;
      }
      auto* T = body.GetBdrElementTransformation(be);
      const IntegrationRule& rule = IntRules.Get(T->GetGeometryType(), 10);
      for (int q = 0; q < rule.GetNPoints(); q++) {
        const IntegrationPoint& ip = rule.IntPoint(q);
        T->SetIntPoint(&ip);
        T->Transform(ip, x);
        const real_t w = ip.weight * T->Weight();
        x /= x.Norml2();
        const real_t c = x(dim - 1);
        const real_t P = std::legendre(l, c), slope = LegendreSlope(l, c);
        // The surface gradient of P_l on the unit sphere.
        t = x;
        t *= -c * slope;
        t(dim - 1) += slope;
        u.GetVectorValue(*T, ip, value);
        const real_t scalar = zeta.GetValue(*T, ip);
        su += w * (value * x) * P;
        sv += w * (value * t);
        sz += w * scalar * P;
        norm += w * P * P;
        norm_slope += w * (t * t);
      }
    }
    return {su / norm, sv / norm_slope, sz / norm};
  }
};

}  // namespace

// The radial calculation against Kelvin's sphere: homogeneous and
// incompressible, where the load Love numbers are in closed form,
//   k'_l = -1 / (1 + m_l),  h'_l = (2 l + 1) k'_l / 3,
//   m_l = (2 l^2 + 4 l + 3) mu / (l rho g b).
// The calculation has a fluid core: a small one of the body's density,
// whose effect falls as the cube of its radius at degree two and faster
// above. At degree one the three numbers are minus one in the frame of
// the centre of mass of the body and its load, and the condition that
// frame replaced is met.
TEST(RadialLoveReference, AHomogeneousIncompressibleSphere) {
  const real_t mu = 0.3, rho = 1.0, b = 1.0, G = 1.0;
  RadialLoveReference radial{0.02,
                             b,
                             G,
                             [=](real_t) { return rho; },
                             [](real_t) { return 0.0; },
                             rho,
                             [](real_t) { return 1e8; },
                             [=](real_t) { return mu; }};
  for (int l = 1; l <= 6; l++) {
    const auto found = radial.Solve(l);
    const real_t g = found.gravity;
    const real_t unit = 4.0 * M_PI * G * b / (2 * l + 1);
    const real_t h = found.u * g / unit, k = -found.phi / unit - 1.0;
    if (l == 1) {
      EXPECT_NEAR(h, -1.0, 1e-6);
      EXPECT_NEAR(k, -1.0, 1e-6);
      EXPECT_NEAR(found.v * g / unit, -1.0, 1e-6);
      EXPECT_LT(std::abs(found.dependent), 1e-9);
      continue;
    }
    const real_t m = (2.0 * l * l + 4.0 * l + 3.0) / l * mu / (rho * g * b);
    const real_t tolerance = l == 2 ? 5e-5 : 1e-6;
    EXPECT_NEAR(k, -1.0 / (1.0 + m), tolerance);
    EXPECT_NEAR(h, -(2 * l + 1) / 3.0 / (1.0 + m), tolerance);
  }
}

// The model's pressure at the wall is three quarters of the law's shear
// modulus, so the moduli of small motions are far from the law's: the
// agreement is of the linear theory about a stress, not of an unstressed
// body.
class StaticLoveNumbers : public testing::TestWithParam<int> {};

TEST_P(StaticLoveNumbers, AgainstTheRadialCalculation) {
  const int order = GetParam();
  LoveBody b(order);
  const RadialLoveReference radial = b.RadialCalculation();
  IdentityDiffeomorphism identity(b.dim);
  ReferentialElasticRheology rheology(b.dim, b.Xi, b.T0, identity);
  GridFunctionCoefficient zeta0(&b.potential->Potential());
  for (int l = 1; l <= (order == 2 ? 4 : 2); l++) {
    FunctionCoefficient sigma([l](const Vector& x) {
      return std::legendre(l, x(x.Size() - 1) / x.Norml2());
    });
    LinearQuasiStaticReferentialSelfGravitatingProblem linear(
        &b.fes_u, &b.fes_zeta, rheology, b.rho, kG, DtNDegree(b.dim), &zeta0);
    linear.SetProfileFluid(b.fes_c, *b.E, {ProfileRegion{b.core, &b.profile}});
    linear.SetSurfaceLoad(sigma, b.surface);
    linear.SetRelTol(1e-10);
    linear.AssembleForce(0.0);
    ASSERT_TRUE(linear.Solve());
    const auto found =
        b.Analyse(l, linear.Displacement(), linear.Potential());
    const auto expected = radial.Solve(l);
    const real_t g = expected.gravity;
    const real_t unit = 4.0 * M_PI * kG * kR / (2 * l + 1);
    // Against the radial displacement's size.
    const real_t scale = std::abs(expected.u);
    const real_t e_u = std::abs(found.u - expected.u) / scale;
    const real_t e_v = std::abs(found.v - expected.v) / scale;
    const real_t e_frame =
        std::abs((found.u - found.v) - (expected.u - expected.v)) / scale;
    const real_t e_zeta = std::abs(found.zeta / expected.at_particle - 1.0);
    std::cout << "order " << order << ", degree " << l << ": u " << found.u
              << " against " << expected.u << ", v " << found.v << " against "
              << expected.v << ", the potential at the particle " << found.zeta
              << " against " << expected.at_particle << "; errors: u " << e_u
              << ", v " << e_v << ", u - v " << e_frame << ", the potential "
              << e_zeta << "; h' " << expected.u * g / unit << ", l' "
              << expected.v * g / unit << ", k' "
              << -expected.phi / unit - 1.0 << " (the radial calculation's); "
              << "the fluid's shift " << linear.ProfileFluidShifts()(0) << "; "
              << linear.LastOuterIterations() << " iterations\n";
    // The mesh's error, which grows with the degree and falls with the
    // order.
    const real_t tolerance = 3e-3 * l * l * (order == 2 ? 1.0 : 0.1);
    if (l == 1) {
      EXPECT_LT(e_frame, tolerance);
    } else {
      EXPECT_LT(e_u, tolerance);
      EXPECT_LT(e_v, tolerance);
    }
    EXPECT_LT(e_zeta, tolerance);
    // The load has no part of degree zero, and the fluid's levels do not
    // shift.
    EXPECT_LT(std::abs(linear.ProfileFluidShifts()(0)), 1e-3);
  }
}

INSTANTIATE_TEST_SUITE_P(Orders, StaticLoveNumbers, testing::Values(2, 3));
