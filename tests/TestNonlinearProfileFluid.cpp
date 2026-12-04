#include "EquilibriumPotentialTestCommon.hpp"
#include "NonlinearTestCommon.hpp"
#include "RadialNonlinearReference.hpp"
#include "TestCommon.hpp"

/*
  Gates for the nonlinear class with a fluid region given by its
  pressure profile (NonlinearSelfGravitatingProblem::SetProfileFluid;
  note IV, stage S3: a neutral region).

  The canned ball with a fluid core and a buffer; the tests' radial
  model, its core's profile; a mantle with the quadratic law about the
  hydrostatic stress of the radial reference (RadialNonlinearReference),
  whose datum the profile carries.

  - The reference is a solution without load: the three residuals
    vanish there.
  - G1, away from the reference: the residual is the derivative of the
    energy, and the tangent (the linear class at the state, with its
    border) the derivative of the residual, in the displacement, the
    potential and the shift.
  - G5: the first Newton step from the reference is the linear class
    with the profile fluid.
  - G7: the core's mass is kept, to the solver's tolerance, at loads
    that move the surface by up to two per cent.
  - G4: with the rigid rule of the continuation in the cavity the state
    is the same to the discretisation's error.
  - G8: the kept tangent's contraction grows with the load.
  - G6: a uniform surface mass at finite amplitude against the
    independent radial calculation, which has no potential field, no
    pull-back and no shift of levels; and the linear class at a small
    load against the same, with the profile fluid and, in two
    dimensions, with the level border.
*/

namespace {

using namespace equilibrium_potential_test;
using nonlinear_test::SmoothField;

constexpr real_t kLambda = 5.0, kMu = 5.0;

struct CoreBody {
  int dim;
  Mesh parent;
  Array<int> body_attr{2}, complement_attr{1, 3}, core{1};
  SubMesh body, complement;
  H1_FECollection fec;
  FiniteElementSpace fes_u, fes_zeta, fes_c;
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

  static Mesh Load(int dim, int refinements) {
    Mesh mesh(CoreMeshFile(dim).c_str(), 1, 1);
    for (int l = 0; l < refinements; l++) {
      mesh.UniformRefinement();
    }
    return mesh;
  }

  CoreBody(int dim_, int order, int refinements = 0, bool rigid_cavity = false)
      : dim(dim_),
        parent(Load(dim_, refinements)),
        body(SubMesh::CreateFromDomain(parent, body_attr)),
        complement(SubMesh::CreateFromDomain(parent, complement_attr)),
        fec(order, dim_),
        fes_u(&body, &fec, dim_),
        fes_zeta(&parent, &fec),
        fes_c(&complement, &fec, dim_),
        model(Model(dim_)),
        profile(ModelProfile(model)),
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
    // The reference's own core mass and the datum that makes the fluid's
    // pressure the shell's at the wall.
    reference.Prepare(profile);
    potential = std::make_unique<EquilibriumPotential>(
        fes_zeta, rho, std::vector<ProfileRegion>{{core, &profile}}, kG,
        DtNDegree(dim));
    Vector start(1);
    start = 2.0;
    potential->SetStartFromDensities(start);
    EXPECT_TRUE(potential->Solve());
    RadialContinuationOptions options;
    options.rigid_cavity = rigid_cavity;
    E = NewRadialContinuation(fes_u, fes_c, core, kRc, kR, OuterRadius(dim),
                              options);
    surface.SetSize(body.bdr_attributes.Max());
    surface = 0;
    surface[body.bdr_attributes.Max() - 1] = 1;
  }

  std::unique_ptr<NonlinearSelfGravitatingProblem> Problem(
      Coefficient* sigma = nullptr) {
    auto p = std::make_unique<NonlinearSelfGravitatingProblem>(
        &fes_u, &fes_zeta, &fes_c, *E, law, rho, kG, DtNDegree(dim));
    p->SetProfileFluid({{core, &profile}}, potential->Potential());
    if (sigma) {
      p->SetSurfaceLoad(*sigma, surface);
    }
    return p;
  }

  // The mean radial displacement of the nodes on a sphere of the body.
  real_t MeanRadial(const GridFunction& u, real_t radius) {
    // By quadrature over the boundary elements of that sphere.
    real_t sum = 0.0, area = 0.0;
    int count = 0;
    Vector x(dim);
    for (int be = 0; be < body.GetNBE(); be++) {
      auto* T = body.GetBdrElementTransformation(be);
      const IntegrationRule& rule = IntRules.Get(T->GetGeometryType(), 6);
      Vector value;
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
        count++;
      }
    }
    EXPECT_GT(count, 0);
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

TEST(NonlinearProfileFluid, TheReferenceIsASolutionWithoutLoad) {
  CoreBody b(2, 2);
  auto p = b.Problem();
  Vector r_u, r_zeta, r_gamma;
  p->Residual(r_u, r_zeta, r_gamma);
  EXPECT_LT(r_u.Normlinf(), 1e-11);
  EXPECT_LT(r_zeta.Normlinf(), 1e-11);
  ASSERT_EQ(r_gamma.Size(), 1);
  EXPECT_LT(std::abs(r_gamma(0)), 1e-12);
  // The mass is the discrete reference's, the model's to the mesh's
  // accuracy.
  EXPECT_NEAR(p->FluidMasses()(0) / b.model.CoreMass(), 1.0, 1e-4);
  // The residual there is rounding, not zero (the solid class's is zero
  // exactly), and so are the corrections: an absolute tolerance says
  // when to stop.
  p->Options().abs_tol = 1e-12;
  ASSERT_TRUE(p->Solve());
  EXPECT_EQ(p->Iterations(), 1);
  EXPECT_LT(p->Displacement().Normlinf(), 1e-10);
  EXPECT_LT(std::abs(p->LevelShifts()(0)), 1e-10);
}

class FluidDerivatives : public testing::TestWithParam<int> {};

TEST_P(FluidDerivatives, ResidualAndTangentByDifferences) {
  const int order = GetParam();
  const int dim = 2;
  CoreBody b(dim, order);
  FunctionCoefficient sigma([](const Vector& x) {
    return 0.03 * (1.0 + 0.5 * Degree2Load(x));
  });
  auto p = b.Problem(&sigma);

  // A state that is not the reference, and directions of the three
  // unknowns.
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

  // The residual is the derivative of the energy.
  set(0.0, v, chi, v_gamma);
  Vector r_u, r_zeta, r_gamma;
  p->Residual(r_u, r_zeta, r_gamma);
  const real_t pairing = r_u * v + r_zeta * chi + r_gamma(0) * v_gamma;
  const real_t dE =
      derivative(v, chi, v_gamma, [&] { return p->Energy(); });
  EXPECT_NEAR(dE, pairing, 1e-6 * std::abs(pairing));
  // Each unknown by itself, so that no term hides behind another.
  GridFunction no_u(&b.fes_u), no_z(&b.fes_zeta);
  no_u = 0.0;
  no_z = 0.0;
  set(0.0, v, chi, v_gamma);
  const real_t dE_u = derivative(v, no_z, 0.0, [&] { return p->Energy(); });
  const real_t dE_z = derivative(no_u, chi, 0.0, [&] { return p->Energy(); });
  const real_t dE_g =
      derivative(no_u, no_z, v_gamma, [&] { return p->Energy(); });
  EXPECT_NEAR(dE_u, r_u * v, 1e-6 * std::abs(r_u * v));
  EXPECT_NEAR(dE_z, r_zeta * chi, 1e-6 * std::abs(r_zeta * chi));
  EXPECT_NEAR(dE_g, r_gamma(0) * v_gamma, 1e-6 * std::abs(r_gamma(0)));

  // The tangent, with its border, is the derivative of the residual.
  set(0.0, v, chi, v_gamma);
  auto& tangent = p->Tangent();
  Vector k_u, k_zeta;
  tangent.ApplyBlockOperator(w, psi, k_u, k_zeta);
  k_u.Add(w_gamma, tangent.ProfileFluidColumnU(0));
  k_zeta.Add(w_gamma, tangent.ProfileFluidColumnZeta(0));
  const real_t k_gamma = tangent.ProfileFluidColumnU(0) * w +
                         tangent.ProfileFluidColumnZeta(0) * psi +
                         tangent.ProfileFluidBlock()(0, 0) * w_gamma;
  const real_t vKw = k_u * v + k_zeta * chi + k_gamma * v_gamma;
  const real_t dr = derivative(w, psi, w_gamma, [&] {
    Vector a_u, a_zeta, a_gamma;
    p->Residual(a_u, a_zeta, a_gamma);
    return a_u * v + a_zeta * chi + a_gamma(0) * v_gamma;
  });
  EXPECT_NEAR(dr, vKw, 1e-6 * std::abs(vKw));
  // The shift's own row and column.
  const real_t d_gamma_row = derivative(w, psi, w_gamma, [&] {
    Vector a_u, a_zeta, a_gamma;
    p->Residual(a_u, a_zeta, a_gamma);
    return a_gamma(0);
  });
  EXPECT_NEAR(d_gamma_row, k_gamma, 1e-6 * std::abs(k_gamma));
  std::cout << "order " << order << ": dE " << dE << " against " << pairing
            << "; v K w " << vKw << " against " << dr << "; the shift's row "
            << k_gamma << " against " << d_gamma_row << "\n";
}

INSTANTIATE_TEST_SUITE_P(Orders, FluidDerivatives, testing::Values(1, 2));

// G5: one step of Newton's method from the reference is the linear
// class with the profile fluid.
TEST(NonlinearProfileFluid, TheFirstStepIsTheLinearProblem) {
  const int dim = 2;
  CoreBody b(dim, 2);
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
  linear.SetProfileFluid(b.fes_c, *b.E, {ProfileRegion{b.core, &b.profile}});
  linear.SetSurfaceLoad(sigma, b.surface);
  linear.SetRelTol(1e-12);
  linear.AssembleForce(0.0);
  ASSERT_TRUE(linear.Solve());

  GridFunction change(p->Potential());
  change -= p->ReferencePotential();
  const real_t du = RelDiff(p->Displacement(), linear.Displacement());
  const real_t dz = RelDiff(change, linear.Potential());
  const real_t dg =
      p->LevelShifts()(0) / linear.ProfileFluidShifts()(0) - 1.0;
  std::cout << "one step against the linear class: displacement " << du
            << ", potential " << dz << ", shift " << dg << " (the shift "
            << p->LevelShifts()(0) << ")\n";
  // The two differ only in their quadrature of the elastic stiffness
  // and in what the incremental residual removes: the mesh's error in
  // the reference's balance, times the load.
  EXPECT_LT(du, 1e-3);
  EXPECT_LT(dz, 1e-3);
  EXPECT_LT(std::abs(dg), 1e-3);
}

// G7, G8 and the solve: loads that move the surface by a part in a
// thousand and by two per cent.
TEST(NonlinearProfileFluid, TheMassIsKeptAndTheKeptTangentContracts) {
  const int dim = 2;
  CoreBody b(dim, 2);
  std::vector<real_t> contraction;
  for (const real_t amplitude : {0.002, 0.02}) {
    FunctionCoefficient sigma([amplitude](const Vector& x) {
      return amplitude * (1.0 + 0.5 * Degree2Load(x));
    });
    auto p = b.Problem(&sigma);
    p->Options().rel_tol = 1e-11;
    ASSERT_TRUE(p->Solve());
    Vector r_u, r_zeta, r_gamma;
    p->Residual(r_u, r_zeta, r_gamma);
    const auto& corrections = p->Corrections();
    ASSERT_GE(corrections.size(), 3u);
    contraction.push_back(corrections[2] / corrections[1]);
    std::cout << "amplitude " << amplitude << ": " << p->Iterations()
              << " iterations, " << p->TangentAssemblies()
              << " tangents; the largest displacement "
              << p->Displacement().Normlinf() << "; the shift "
              << p->LevelShifts()(0) << "; the mass's residual over the mass "
              << r_gamma(0) / p->FluidMasses()(0) << "; contraction "
              << contraction.back() << "\n";
    // G7: the core holds its mass.
    EXPECT_LT(std::abs(r_gamma(0)) / p->FluidMasses()(0), 1e-10);
  }
  // G8: the kept tangent's contraction grows with the load, roughly in
  // proportion.
  EXPECT_GT(contraction[1], 3.0 * contraction[0]);
  EXPECT_LT(contraction[1], 30.0 * contraction[0]);
}

// G4: the rigid rule in the cavity against the tapered one. Under a load
// with a degree-2 part the wall's motion has no rigid part, and the two
// continuations differ only by what the mesh makes of them.
TEST(NonlinearProfileFluid, TwoContinuationsAgree) {
  const int dim = 2;
  real_t surface[2], shift[2];
  for (int k = 0; k < 2; k++) {
    CoreBody b(dim, 2, 0, k == 1);
    FunctionCoefficient sigma([](const Vector& x) {
      return 0.02 * (1.0 + 0.5 * Degree2Load(x));
    });
    auto p = b.Problem(&sigma);
    ASSERT_TRUE(p->Solve());
    surface[k] = b.MeanRadial(p->Displacement(), kR);
    shift[k] = p->LevelShifts()(0);
  }
  std::cout << "the surface's mean radial displacement " << surface[0]
            << " (tapered), " << surface[1] << " (rigid cavity), difference "
            << surface[1] / surface[0] - 1.0 << "; shifts " << shift[0] << ", "
            << shift[1] << "\n";
  EXPECT_LT(std::abs(surface[1] / surface[0] - 1.0), 1e-5);
  EXPECT_LT(std::abs(shift[1] / shift[0] - 1.0), 1e-5);
}

// G6: a uniform surface mass at finite amplitude against the independent
// radial calculation. The surface moves by nearly a per cent, and what
// is not linear in the load is four per cent of that in two dimensions.
// And the linear class at a small load, against the same calculation:
// in two dimensions this is what found the border's columns wrongly
// balanced (the response was 13 per cent off, whatever the mesh).
class RadialBenchmark : public testing::TestWithParam<int> {};

TEST_P(RadialBenchmark, AUniformLoadAgainstTheIndependentCalculation) {
  const int dim = GetParam();
  const real_t sigma_value = dim == 2 ? 0.02 : 0.04, small = 1e-5;
  std::vector<real_t> errors;
  for (int refinements = 0; refinements < (dim == 2 ? 2 : 1); refinements++) {
    CoreBody b(dim, 2, refinements);
    ConstantCoefficient sigma(sigma_value);
    auto p = b.Problem(&sigma);
    ASSERT_TRUE(p->Solve());
    const auto reference = b.reference.Solve(sigma_value);
    const real_t surface = b.MeanRadial(p->Displacement(), kR);
    const real_t wall = b.MeanRadial(p->Displacement(), kRc);
    // What the linear problem gives at this load, for the size of what
    // is not linear: one step from the reference.
    auto one_step = b.Problem(&sigma);
    one_step->Options().max_iterations = 1;
    (void)one_step->Solve();
    const real_t linear_surface = b.MeanRadial(one_step->Displacement(), kR);
    errors.push_back(std::abs(surface / reference.surface_displacement - 1.0));
    const real_t wall_error =
        std::abs(wall / reference.wall_displacement - 1.0);
    const real_t not_linear =
        std::abs(linear_surface / reference.surface_displacement - 1.0);

    // The linear class at a small load.
    ConstantCoefficient small_sigma(small);
    IdentityDiffeomorphism identity(dim);
    ReferentialElasticRheology rheology(dim, b.Xi, b.T0, identity);
    GridFunctionCoefficient zeta0(&b.potential->Potential());
    LinearQuasiStaticReferentialSelfGravitatingProblem linear(
        &b.fes_u, &b.fes_zeta, rheology, b.rho, kG, DtNDegree(dim), &zeta0);
    linear.SetProfileFluid(b.fes_c, *b.E,
                           {ProfileRegion{b.core, &b.profile}});
    linear.SetSurfaceLoad(small_sigma, b.surface);
    linear.SetRelTol(1e-12);
    linear.AssembleForce(0.0);
    ASSERT_TRUE(linear.Solve());
    const auto small_reference = b.reference.Solve(small);
    const real_t linear_error =
        std::abs(b.MeanRadial(linear.Displacement(), kR) /
                     small_reference.surface_displacement -
                 1.0);
    const real_t linear_wall_error =
        std::abs(b.MeanRadial(linear.Displacement(), kRc) /
                     small_reference.wall_displacement -
                 1.0);

    std::cout << dim << "-D, refinements " << refinements << ": surface "
              << surface << " against " << reference.surface_displacement
              << " (error " << errors.back() << "); wall " << wall
              << " against " << reference.wall_displacement << " (error "
              << wall_error << "); not linear in the load " << not_linear
              << "; " << p->Iterations()
              << " iterations; the linear class at a small load: surface "
              << linear_error << ", wall " << linear_wall_error << "\n";
    // The nonlinear part is there to be seen, well above the error.
    EXPECT_GT(not_linear, 20.0 * errors.back());
    EXPECT_LT(wall_error, dim == 2 ? 1e-4 : 1e-2);
    EXPECT_LT(linear_error, dim == 2 ? 1e-4 : 1e-2);
    EXPECT_LT(linear_wall_error, dim == 2 ? 1e-4 : 1e-2);
  }
  EXPECT_LT(errors[0], dim == 2 ? 1e-4 : 1e-2);
  if (errors.size() > 1) {
    EXPECT_LT(errors[1], 0.5 * errors[0]);
  }
}

INSTANTIATE_TEST_SUITE_P(Dims, RadialBenchmark, testing::Values(2, 3));

// The linear class's other treatment of a fluid, the eliminated fluid's
// potential glue with the level border, under a small uniform load in
// two dimensions against the same calculation. Its border's columns had
// the compatibility gauge of two dimensions, as the profile fluid's
// had, and the response was 13 per cent off at the surface and 19 at
// the wall. Measured now: 2.4e-4 and 1.1e-3 (4e-5 and 2e-4 refined
// once).
TEST(LevelBorder, AUniformLoadInTwoDimensionsAgainstTheIndependentCalculation) {
  const int dim = 2;
  const real_t small = 1e-5;
  CoreBody b(dim, 2);
  Array<int> core_attr({1}), buffer_attr({3});
  SubMesh fluid = SubMesh::CreateFromDomain(b.parent, core_attr);
  SubMesh buffer = SubMesh::CreateFromDomain(b.parent, buffer_attr);
  FiniteElementSpace fes_fluid(&fluid, &b.fec, dim);
  FiniteElementSpace fes_buffer(&buffer, &b.fec, dim);
  // The core's density as a field, its neutral bulk modulus
  // -rho^2 / (d rho / d Phi0) with g / r = 4 pi G rho_c (1 / d - a r^2 /
  // (d + 2)), and the fluid's pressure.
  FunctionCoefficient rho_f(
      [](const Vector& x) { return CoreDensity(x.Norml2()); });
  FunctionCoefficient kappa_f([dim](const Vector& x) {
    const real_t r2 = x * x, density = CoreDensity(std::sqrt(r2));
    const real_t g_over_r =
        4.0 * M_PI * kG * kRhoC * (1.0 / dim - kA * r2 / (dim + 2.0));
    return density * density * g_over_r / (2.0 * kRhoC * kA);
  });
  FunctionCoefficient pressure_f([&b](const Vector& x) {
    return b.profile.Pressure(b.model.Potential(std::min(x.Norml2(), kRc)));
  });
  FluidRegion region;
  region.attributes = Array<int>({1});
  region.density = &rho_f;
  region.interface_marker.SetSize(b.body.bdr_attributes.Max());
  region.interface_marker = 0;
  region.interface_marker[0] = 1;
  region.bulk_modulus = &kappa_f;

  IdentityDiffeomorphism identity(dim);
  ReferentialElasticRheology rheology(dim, b.Xi, b.T0, identity);
  LinearQuasiStaticReferentialSelfGravitatingProblem linear(
      &b.fes_u, &b.fes_zeta, rheology, b.rho, kG, DtNDegree(dim), nullptr,
      std::vector<FluidRegion>{region});
  auto Ev = NewRadialVacuumExtension(b.fes_u, fes_buffer, kR, OuterRadius(dim));
  linear.SetPrescribedVacuumExtension(fes_buffer, *Ev);
  auto Ef = NewRadialFluidExtension(b.fes_u, fes_fluid, kRc);
  linear.SetFluidPotentialGlue(fes_fluid, *Ef, pressure_f);
  linear.SetLevelBorder(12);
  ConstantCoefficient sigma(small);
  linear.SetSurfaceLoad(sigma, b.surface);
  linear.SetRelTol(1e-12);
  linear.AssembleForce(0.0);
  ASSERT_TRUE(linear.Solve());
  const auto reference = b.reference.Solve(small);
  const real_t surface_error =
      std::abs(b.MeanRadial(linear.Displacement(), kR) /
                   reference.surface_displacement -
               1.0);
  const real_t wall_error = std::abs(b.MeanRadial(linear.Displacement(), kRc) /
                                         reference.wall_displacement -
                                     1.0);
  std::cout << "the level border in 2-D: surface " << surface_error
            << ", wall " << wall_error << "\n";
  EXPECT_LT(surface_error, 1e-3);
  EXPECT_LT(wall_error, 4e-3);
}
