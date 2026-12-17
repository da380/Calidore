#include "NonlinearTestCommon.hpp"
#include "TestCommon.hpp"

/*
  Gates for the forms of a profile fluid (fluid_forms.hpp): the fluid's
  term of the functional,

      E(U, zeta, gamma) = -int Pi(zeta - gamma) J(U) dX + gamma m_0,

  its first derivatives and its second, each against differences of the
  one before, in all three arguments at once. The state is not a
  reference: the displacement, the potential's departure from a constant
  and the shift are all of order a tenth, the potential's levels pass
  both ends of the profile's table, and the mesh is a perturbed
  Cartesian one (each element mapped). On triangles, quadrilaterals,
  tetrahedra and hexahedra.

  Also: the geometric form is symmetric, and all its diagonal blocks
  (one displacement component against itself) vanish.
*/

namespace {

using namespace nonlinear_test;

// rho^(c) = 1.5 - 0.6 c + 0.1 c^2 on -2 <= c <= 0, tabulated.
TabulatedProfile MakeProfile() {
  std::vector<real_t> levels, densities;
  const int n = 400;
  for (int i = 0; i <= n; i++) {
    const real_t c = -2.0 + 2.0 * i / n;
    levels.push_back(c);
    densities.push_back(1.5 - 0.6 * c + 0.1 * c * c);
  }
  return TabulatedProfile(levels, densities);
}

struct Fluid {
  Mesh mesh;
  int dim;
  H1_FECollection fec;
  FiniteElementSpace fes_u, fes_z;
  GridFunction U, zeta;
  real_t gamma = 0.03;
  const real_t m0 = 1.7;
  TabulatedProfile profile;
  GridFunctionDiffeomorphism map;
  ProfileFluidState state;
  const IntegrationRule* rule;

  static Mesh Make(int dim, int type) {
    Mesh mesh = dim == 2
        ? Mesh::MakeCartesian2D(3, 3, type == 0 ? Element::TRIANGLE
                                                : Element::QUADRILATERAL)
        : Mesh::MakeCartesian3D(2, 2, 2, type == 0 ? Element::TETRAHEDRON
                                                   : Element::HEXAHEDRON);
    mesh.SetCurvature(2);
    VectorFunctionCoefficient bend(dim, [](const Vector& x, Vector& y) {
      y = x;
      y(0) += 0.05 * std::sin(2.0 * x(1) + 0.3);
      y(1) += 0.04 * x(0) * x(0);
    });
    mesh.Transform(bend);
    return mesh;
  }

  Fluid(int dim_, int type)
      : mesh(Make(dim_, type)),
        dim(dim_),
        fec(2, dim_),
        fes_u(&mesh, &fec, dim_),
        fes_z(&mesh, &fec),
        U(&fes_u),
        zeta(&fes_z),
        profile(MakeProfile()),
        map(U) {
    VectorFunctionCoefficient u_c(
        dim, [](const Vector& x, Vector& u) { SmoothField(x, u, 0.03, 0.3); });
    // Levels from -2.2 to 0.3: both continuations are met.
    FunctionCoefficient z_c([](const Vector& x) {
      return -1.2 + 1.5 * std::sin(2.6 * x(0) - 0.7) * std::cos(1.9 * x(1));
    });
    U.ProjectCoefficient(u_c);
    zeta.ProjectCoefficient(z_c);
    state.profile = &profile;
    state.potential = &zeta;
    state.gamma = &gamma;
    state.map = &map;
    rule = &IntRules.Get(mesh.GetElementGeometry(0), 8);
  }

  real_t Integral(ProfileFluidCoefficient::Kind kind) {
    ProfileFluidCoefficient c(state, kind);
    LinearForm l(&fes_z);
    auto* integrator = new DomainLFIntegrator(c);
    integrator->SetIntRule(rule);
    l.AddDomainIntegrator(integrator);
    l.Assemble();
    return l.Sum();
  }

  real_t Energy() {
    return Integral(ProfileFluidCoefficient::Kind::Energy) + gamma * m0;
  }

  // The residual paired with a direction (v, eta, g).
  real_t Residual(const GridFunction& v, const GridFunction& eta, real_t g) {
    ProfileFluidStressCoefficient stress(
        dim, state, ProfileFluidStressCoefficient::Kind::Pressure);
    LinearForm r_u(&fes_u);
    r_u.AddDomainIntegrator(
        new DomainLFDeformationGradientIntegrator(stress, rule));
    r_u.Assemble();
    ProfileFluidCoefficient mass(state, ProfileFluidCoefficient::Kind::Mass);
    LinearForm r_z(&fes_z);
    auto* integrator = new DomainLFIntegrator(mass);
    integrator->SetIntRule(rule);
    r_z.AddDomainIntegrator(integrator);
    r_z.Assemble();
    const real_t r_g = m0 - Integral(ProfileFluidCoefficient::Kind::Mass);
    return r_u * v + r_z * eta + r_g * g;
  }

  // (v1, eta1, g1) K (v2, eta2, g2).
  real_t Tangent(const GridFunction& v1, const GridFunction& eta1, real_t g1,
                 const GridFunction& v2, const GridFunction& eta2, real_t g2) {
    BilinearForm k_uu(&fes_u);
    k_uu.AddDomainIntegrator(new ProfileFluidGeometricIntegrator(state, rule));
    k_uu.Assemble();
    MixedBilinearForm k_zu(&fes_u, &fes_z);
    k_zu.AddDomainIntegrator(new ProfileFluidCouplingIntegrator(state, rule));
    k_zu.Assemble();
    ProfileFluidCoefficient dmass(
        state, ProfileFluidCoefficient::Kind::MassDerivative);
    BilinearForm k_zz(&fes_z);
    auto* mass = new MassIntegrator(dmass);
    mass->SetIntRule(rule);
    k_zz.AddDomainIntegrator(mass);
    k_zz.Assemble();
    ProfileFluidStressCoefficient density(
        dim, state, ProfileFluidStressCoefficient::Kind::Density);
    LinearForm k_ug(&fes_u), k_zg(&fes_z);
    k_ug.AddDomainIntegrator(
        new DomainLFDeformationGradientIntegrator(density, rule));
    k_ug.Assemble();
    k_ug *= -1.0;
    auto* integrator = new DomainLFIntegrator(dmass);
    integrator->SetIntRule(rule);
    k_zg.AddDomainIntegrator(integrator);
    k_zg.Assemble();
    k_zg *= -1.0;
    const real_t k_gg =
        Integral(ProfileFluidCoefficient::Kind::MassDerivative);

    Vector a(fes_u.GetVSize()), b(fes_z.GetVSize());
    k_uu.Mult(v2, a);
    real_t value = v1 * a;
    k_zu.Mult(v2, b);
    value += eta1 * b;
    k_zu.Mult(v1, b);
    value += eta2 * b;
    k_zz.Mult(eta2, b);
    value += eta1 * b;
    value += g2 * (k_ug * v1) + g1 * (k_ug * v2);
    value += g2 * (k_zg * eta1) + g1 * (k_zg * eta2);
    value += g1 * k_gg * g2;
    return value;
  }
};

}  // namespace

// (dim, element type: 0 simplices, 1 tensor-product elements)
class FluidForms : public testing::TestWithParam<std::pair<int, int>> {};

TEST_P(FluidForms, DerivativesAgree) {
  const auto [dim, type] = GetParam();
  Fluid f(dim, type);
  VectorFunctionCoefficient v_c(
      dim, [](const Vector& x, Vector& u) { SmoothField(x, u, 0.3, 1.1); });
  VectorFunctionCoefficient w_c(
      dim, [](const Vector& x, Vector& u) { SmoothField(x, u, 0.3, 2.7); });
  FunctionCoefficient chi_c([](const Vector& x) {
    return std::cos(1.3 * x[0] - 0.6) * std::sin(0.9 * x[1] + 0.5);
  });
  FunctionCoefficient psi_c(
      [](const Vector& x) { return std::sin(0.8 * x[0] + 1.9 * x[1]); });
  GridFunction v(&f.fes_u), w(&f.fes_u), chi(&f.fes_z), psi(&f.fes_z);
  v.ProjectCoefficient(v_c);
  w.ProjectCoefficient(w_c);
  chi.ProjectCoefficient(chi_c);
  psi.ProjectCoefficient(psi_c);
  const real_t g1 = 0.7, g2 = -0.4;

  const GridFunction U0(f.U), z0(f.zeta);
  const real_t gamma0 = f.gamma;
  auto set = [&](real_t step, const GridFunction& du, const GridFunction& dz,
                 real_t dg) {
    f.U = U0;
    f.U.Add(step, du);
    f.zeta = z0;
    f.zeta.Add(step, dz);
    f.gamma = gamma0 + step * dg;
  };
  const real_t h = 1e-4;
  auto derivative = [&](const GridFunction& du, const GridFunction& dz,
                        real_t dg, auto&& value) {
    auto at = [&](real_t step) {
      set(step, du, dz, dg);
      return value();
    };
    return (8.0 * (at(h) - at(-h)) - (at(2.0 * h) - at(-2.0 * h))) /
           (12.0 * h);
  };

  // The levels pass both ends of the table.
  EXPECT_LT(f.zeta.Min() - f.gamma, f.profile.LowestLevel());
  EXPECT_GT(f.zeta.Max() - f.gamma, f.profile.HighestLevel());

  set(0.0, v, chi, g1);
  const real_t residual = f.Residual(v, chi, g1);
  const real_t dE = derivative(v, chi, g1, [&] { return f.Energy(); });
  EXPECT_NEAR(dE, residual, 1e-8 * std::abs(residual));

  set(0.0, v, chi, g1);
  const real_t tangent = f.Tangent(v, chi, g1, w, psi, g2);
  const real_t dr =
      derivative(w, psi, g2, [&] { return f.Residual(v, chi, g1); });
  EXPECT_NEAR(dr, tangent, 1e-8 * std::abs(tangent));

  // Each block by itself: the displacement alone, the potential and the
  // shift alone.
  GridFunction no_u(&f.fes_u), no_z(&f.fes_z);
  no_u = 0.0;
  no_z = 0.0;
  set(0.0, v, chi, g1);
  const real_t k_uu = f.Tangent(v, no_z, 0.0, w, no_z, 0.0);
  const real_t d_uu =
      derivative(w, no_z, 0.0, [&] { return f.Residual(v, no_z, 0.0); });
  EXPECT_NEAR(d_uu, k_uu, 1e-8 * std::abs(k_uu));
  set(0.0, v, chi, g1);
  const real_t k_uz = f.Tangent(v, no_z, 0.0, no_u, psi, g2);
  const real_t d_uz =
      derivative(no_u, psi, g2, [&] { return f.Residual(v, no_z, 0.0); });
  EXPECT_NEAR(d_uz, k_uz, 1e-8 * std::abs(k_uz));
  set(0.0, v, chi, g1);
  const real_t k_zz = f.Tangent(no_u, chi, g1, no_u, psi, g2);
  const real_t d_zz =
      derivative(no_u, psi, g2, [&] { return f.Residual(no_u, chi, g1); });
  EXPECT_NEAR(d_zz, k_zz, 1e-8 * std::abs(k_zz));
}

TEST_P(FluidForms, GeometricFormIsSymmetric) {
  const auto [dim, type] = GetParam();
  Fluid f(dim, type);
  BilinearForm k(&f.fes_u);
  k.AddDomainIntegrator(new ProfileFluidGeometricIntegrator(f.state, f.rule));
  k.Assemble();
  k.Finalize();
  DenseMatrix K;
  k.SpMat().ToDenseMatrix(K);
  const real_t size = K.MaxMaxNorm();
  ASSERT_GT(size, 0.0);
  DenseMatrix asym(K);
  asym.Transpose();
  asym -= K;
  EXPECT_LT(asym.MaxMaxNorm(), 1e-13 * size);
  // A component against itself: nothing.
  const int n = f.fes_u.GetNDofs();
  real_t diagonal = 0.0;
  for (int d = 0; d < dim; d++) {
    for (int a = 0; a < n; a++) {
      for (int b = 0; b < n; b++) {
        diagonal = std::max(diagonal, std::abs(K(a + d * n, b + d * n)));
      }
    }
  }
  EXPECT_LT(diagonal, 1e-13 * size);
}

INSTANTIATE_TEST_SUITE_P(Elements, FluidForms,
                         testing::Values(std::pair{2, 0}, std::pair{2, 1},
                                         std::pair{3, 0}, std::pair{3, 1}));

namespace {

// What the third variation of a fluid's term and of a potential's asks
// for: a profile's second derivative of its density, and a potential's
// third derivative, each its own where it has one in closed form and by
// differences of the derivative below otherwise.
TEST(FluidThirdDerivatives, AProfilesSecondDerivativeOfItsDensity) {
  // A table of a smooth density, with its continuations beyond.
  std::vector<real_t> levels, density;
  const int n = 400;
  for (int i = 0; i <= n; i++) {
    const real_t c = -2.0 + 1.5 * i / n;
    levels.push_back(c);
    density.push_back(1.0 + 0.5 * std::exp(-0.8 * (c + 2.0)));
  }
  TabulatedProfile table(levels, density);
  ShiftedProfile shifted(table, 0.1013);
  UniformDensityProfile uniform(2.0);
  EXPECT_EQ(uniform.DensitySecondDerivative(0.3), 0.0);
  EXPECT_EQ(uniform.PressureProfile::DensitySecondDerivative(0.3), 0.0);
  real_t worst = 0.0;
  // Within the table (away from its levels, where the cubic's second
  // derivative jumps), below it and above it.
  for (real_t c : {-1.73117, -1.2031, -0.61337, -2.4, -0.3}) {
    for (const PressureProfile* profile :
         {static_cast<const PressureProfile*>(&table),
          static_cast<const PressureProfile*>(&shifted)}) {
      const real_t own = profile->DensitySecondDerivative(c);
      const real_t h = 2e-4;
      const real_t by_differences = (profile->DensityDerivative(c + h) -
                                     profile->DensityDerivative(c - h)) /
                                    (2.0 * h);
      EXPECT_NE(own, 0.0);
      EXPECT_LT(std::abs(own / by_differences - 1.0), 1e-5) << "at " << c;
      worst = std::max(worst, std::abs(own / by_differences - 1.0));
    }
  }
  std::cout << "a profile's own second derivative of its density and the "
               "differences of its first apart by at most "
            << worst << "\n";
  EXPECT_LT(worst, 1e-5);
  // The table's is near the function's it was made from.
  EXPECT_NEAR(table.DensitySecondDerivative(-1.2031),
              0.5 * 0.64 * std::exp(-0.8 * (-1.2031 + 2.0)), 1e-3);
}

TEST(FluidThirdDerivatives, APotentialsThirdDerivative) {
  // A potential with a Hessian that changes with the place, which has
  // no third derivative of its own: the base class's differences.
  class Quartic : public SpatialPotential {
   public:
    real_t Value(const Vector& x) const override {
      return 0.25 * (x * x) * (x * x) + x(0) * x(1) * x(2);
    }
    void Gradient(const Vector& x, Vector& g) const override {
      g = x;
      g *= x * x;
      g(0) += x(1) * x(2);
      g(1) += x(0) * x(2);
      g(2) += x(0) * x(1);
    }
    void Hessian(const Vector& x, DenseMatrix& H) const override {
      H.SetSize(3);
      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
          H(i, j) = 2.0 * x(i) * x(j) + (i == j ? x * x : x(3 - i - j));
        }
      }
    }
  } quartic;
  Vector x(3), a(3), b(3), third;
  x(0) = 0.4;
  x(1) = -0.7;
  x(2) = 0.9;
  a(0) = 1.1;
  a(1) = 0.3;
  a(2) = -0.6;
  b(0) = -0.2;
  b(1) = 0.8;
  b(2) = 0.5;
  EXPECT_TRUE(quartic.HessianDependsOnPlace());
  quartic.ThirdDerivative(x, a, b, third);
  // D^3 of (x.x)^2 / 4 on a, b: 2 (a.b) x + 2 (a.x) b + 2 (b.x) a; of
  // x y z: the products of the other two components.
  Vector expected(3);
  for (int k = 0; k < 3; k++) {
    expected(k) = 2.0 * (a * b) * x(k) + 2.0 * (a * x) * b(k) +
                  2.0 * (b * x) * a(k);
  }
  expected(0) += a(1) * b(2) + a(2) * b(1);
  expected(1) += a(0) * b(2) + a(2) * b(0);
  expected(2) += a(0) * b(1) + a(1) * b(0);
  expected -= third;
  EXPECT_LT(expected.Normlinf(), 1e-8 * third.Normlinf());
  // A quadratic says it has none.
  Vector rate(3);
  rate = 0.0;
  rate(2) = 0.7;
  CentrifugalSpatialPotential centrifugal(3, rate);
  EXPECT_FALSE(centrifugal.HessianDependsOnPlace());
  centrifugal.ThirdDerivative(x, a, b, third);
  EXPECT_EQ(third.Normlinf(), 0.0);
}

}  // namespace
