#include <numbers>

#include "MixedProblemTestCommon.hpp"
#include "TestCommon.hpp"

/*
  Gates for the profile fluid of the linear referential class
  (SetProfileFluid): a fluid region given by its pressure profile, in
  the dual form of the closure with one border unknown for a neutral
  region.

  The model is the canned two-layer ball with a buffer
  (TwoLayerMeshFile: attributes 1 the core, 2 the mantle, 3 the buffer)
  with a neutral fluid core of density rho_c - a r^2 under a uniform
  mantle. The other treatment of the same class, the eliminated fluid's
  potential glue with the level border (SetFluidPotentialGlue,
  SetLevelBorder), is the primal form of the same closure on a level
  wall, built on the Eulerian forms and a different discretisation of
  the fluid: the two must agree to the accuracy of the mesh.

  For the profile fluid the reference state is made as the theory has
  it: the profile is the model's density against the model's level, the
  background potential is the discrete equilibrium potential of that
  profile (EquilibriumPotential), and the profile's datum makes the
  fluid's pressure at the wall the mantle's.
*/

namespace {

using namespace self_grav_test;

constexpr double kRhoC = 1.2;
constexpr double kDrop = 0.1;  // rho_c - rho at the wall

double CoreA() { return kDrop / (kMeshRCmb * kMeshRCmb); }
double CoreDensityAt(double r) { return kRhoC - CoreA() * r * r; }
double CoreDensity(const Vector& x) { return CoreDensityAt(x.Norml2()); }

// The neutral bulk modulus -rho^2 / (d rho / d Phi0), with
// g = 4 pi G (rho_c r / 3 - a r^3 / 5).
double NeutralModulus(const Vector& x) {
  const double a = CoreA(), rho = CoreDensity(x);
  const double g_over_r =
      4.0 * std::numbers::pi * kG * (kRhoC / 3.0 - a * (x * x) / 5.0);
  return rho * rho * g_over_r / (2.0 * a);
}

double ModelDensity(double r) {
  return r < kMeshRCmb ? CoreDensityAt(r) : kRho;
}

// The displacement and the potential on the body, as their nodal values
// (the potential's space on the body is the problem's own).
struct Solution {
  Vector u, zeta;
  double gamma = 0.0, conservation = 0.0;
  double sea_level = 0.0;  // the water load's uniform potential term
};

struct Case {
  int dim = 3;
  Mesh parent;
  Array<int> fluid_attr{1}, solid_attr{2}, buffer_attr{3}, complement_attr{1, 3};
  SubMesh body, fluid, buffer, complement;
  H1_FECollection fec;
  FiniteElementSpace fes_u, fes_zeta, fes_fluid, fes_buffer, fes_c;
  double r_out;
  RadialHydrostaticBackground bg;
  Array<int> surface;

  explicit Case(int order)
      : parent(TwoLayerMeshFile(3).c_str(), 1, 1),
        body(SubMesh::CreateFromDomain(parent, solid_attr)),
        fluid(SubMesh::CreateFromDomain(parent, fluid_attr)),
        buffer(SubMesh::CreateFromDomain(parent, buffer_attr)),
        complement(SubMesh::CreateFromDomain(parent, complement_attr)),
        fec(order, 3),
        fes_u(&body, &fec, 3),
        fes_zeta(&parent, &fec),
        fes_fluid(&fluid, &fec, 3),
        fes_buffer(&buffer, &fec, 3),
        fes_c(&complement, &fec, 3),
        bg(3, ModelDensity, [](double) { return kKappa; },
           [](double r) { return r < kMeshRCmb ? 0.0 : kMu; }, kG, 1.0) {
    Vector lo, hi;
    parent.GetBoundingBox(lo, hi);
    r_out = hi.Normlinf();
    surface = SurfaceMarker(body);
  }

  // The existing closure: the potential glue and the level border. The
  // core's bulk modulus is (1 + delta) times the neutral one.
  // With `ocean` the load is the water load (SetWaterLoad): `sigma` the
  // data load and `ocean` the ocean's weight, rho_w C / g.
  Solution Glue(Coefficient& sigma, double delta = 0.0,
                Coefficient* ocean = nullptr) {
    FunctionCoefficient rho_f(CoreDensity);
    FunctionCoefficient kappa_f([delta](const Vector& x) {
      return (1.0 + delta) * NeutralModulus(x);
    });
    FluidRegion core;
    core.attributes = Array<int>({1});
    core.density = &rho_f;
    core.interface_marker.SetSize(body.bdr_attributes.Max());
    core.interface_marker = 0;
    core.interface_marker[0] = 1;
    core.bulk_modulus = &kappa_f;
    std::vector<FluidRegion> fluids{core};
    LinearQuasiStaticReferentialSelfGravitatingProblem problem(
        &fes_u, &fes_zeta, bg.Rheology(), bg.Density(), kG, kDtNDegree,
        nullptr, fluids);
    auto Ev = NewRadialVacuumExtension(fes_u, fes_buffer, 1.0, r_out);
    problem.SetPrescribedVacuumExtension(fes_buffer, *Ev);
    auto Ef = NewRadialFluidExtension(fes_u, fes_fluid, kMeshRCmb);
    problem.SetFluidPotentialGlue(fes_fluid, *Ef, bg.Pressure());
    problem.SetLevelBorder(12);
    if (ocean) {
      problem.SetWaterLoad(*ocean, sigma, surface);
    } else {
      problem.SetSurfaceLoad(sigma, surface);
    }
    problem.SetRelTol(1e-11);
    problem.AssembleForce(0.0);
    EXPECT_TRUE(problem.Solve());
    Solution s;
    s.u = problem.Displacement();
    s.zeta = problem.PotentialOnBody();
    s.sea_level = ocean ? problem.UniformPotentialTerm() : 0.0;
    return s;
  }

  // The model's potential, zero at infinity, by quadrature of gravity.
  double Potential(double r) const {
    const int n = 400;
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
      const double a = r + (1.0 - r) * i / n, b = r + (1.0 - r) * (i + 1) / n;
      sum += (b - a) *
             (bg.GravityAt(a) + 4.0 * bg.GravityAt(0.5 * (a + b)) +
              bg.GravityAt(b)) /
             6.0;
    }
    return -bg.GravityAt(1.0) - sum;  // -G M / R with R = 1
  }

  // The model's profile: its density against its level, with no datum.
  TabulatedProfile ModelProfile() const {
    std::vector<real_t> levels, densities;
    const int table = 400;
    for (int i = 0; i <= table; i++) {
      const double r = kMeshRCmb * std::sqrt(static_cast<double>(i) / table);
      levels.push_back(Potential(r));
      densities.push_back(CoreDensityAt(r));
    }
    return TabulatedProfile(levels, densities);
  }

  // The discrete equilibrium potential of the profile.
  GridFunction ReferenceField(const TabulatedProfile& profile) {
    Vector mantle(parent.attributes.Max());
    mantle = 0.0;
    mantle(1) = kRho;
    PWConstCoefficient rho_solid(mantle);
    Array<int> core({1});
    EquilibriumPotential reference(fes_zeta, rho_solid, {{core, &profile}}, kG,
                                 kDtNDegree);
    Vector start(1);
    start = 1.15;
    reference.SetStartFromDensities(start);
    EXPECT_TRUE(reference.Solve());
    return GridFunction(reference.Potential());
  }

  // The profile fluid. The solid's stress is the model's hydrostatic
  // pressure with the datum that makes the fluid's pressure at the wall
  // the mantle's; or, with `computed_stress`, the equilibrium stress of
  // the discrete reference with its own optimal datum.
  // With `delta` the profile is stably stratified, its Bullen parameter
  // that much above one, and gamma a polynomial of `degree` in the level.
  Solution Profile(Coefficient& sigma, bool rigid_cavity = false,
                   bool computed_stress = false, double* datum_error = nullptr,
                   double delta = 0.0, int degree = 0,
                   bool eliminate_border = false, int* iterations = nullptr,
                   Coefficient* ocean = nullptr) {
    TabulatedProfile profile = ModelProfile();
    if (delta > 0.0) {
      profile.SetBullenExcess(delta);
    }
    const double wall_level = profile.HighestLevel();
    GridFunction zeta0 = ReferenceField(profile);
    GridFunctionCoefficient zeta0_c(&zeta0);
    Array<int> core({1});
    RadialContinuationOptions options;
    options.rigid_cavity = rigid_cavity;
    auto E = NewRadialContinuation(fes_u, fes_c, core, kMeshRCmb, 1.0, r_out,
                                   options);

    std::unique_ptr<H1_FECollection> fec_p;
    std::unique_ptr<FiniteElementSpace> fes_p;
    std::unique_ptr<ReferenceEquilibriumStress> stress;
    std::unique_ptr<ReferentialElasticRheology> rheology;
    IdentityDiffeomorphism identity(3);
    if (computed_stress) {
      fec_p = std::make_unique<H1_FECollection>(fec.GetOrder() - 1, 3);
      fes_p = std::make_unique<FiniteElementSpace>(&body, fec_p.get());
      auto load = AssembleReferenceLoad(fes_u, fes_c, *E, zeta0, kG,
                                        {{core, &profile}});
      stress = std::make_unique<ReferenceEquilibriumStress>(fes_u, *fes_p, load);
      profile.SetDatum(stress->OptimalData()(0));
      rheology = std::make_unique<ReferentialElasticRheology>(
          3, bg.Rheology().ElasticTensor(), *stress, identity);
    } else {
      profile.SetDatum(bg.PressureAt(kMeshRCmb) -
                       profile.Pressure0(wall_level));
    }
    if (datum_error) {
      *datum_error =
          profile.Pressure(wall_level) / bg.PressureAt(kMeshRCmb) - 1.0;
    }

    LinearQuasiStaticReferentialSelfGravitatingProblem problem(
        &fes_u, &fes_zeta, computed_stress ? *rheology : bg.Rheology(),
        bg.Density(), kG, kDtNDegree, &zeta0_c);
    problem.SetProfileFluid(fes_c, *E, {ProfileRegion{core, &profile, degree}});
    problem.SetProfileFluidCondensation(eliminate_border);
    if (ocean) {
      problem.SetWaterLoad(*ocean, sigma, surface);
    } else {
      problem.SetSurfaceLoad(sigma, surface);
    }
    problem.SetRelTol(1e-11);
    problem.AssembleForce(0.0);
    EXPECT_TRUE(problem.Solve());
    if (iterations) {
      *iterations = problem.LastOuterIterations();
    }
    Solution s;
    s.u = problem.Displacement();
    s.zeta = problem.PotentialOnBody();
    const Vector& gamma = problem.ProfileFluidShifts();
    s.gamma = gamma(0);
    s.sea_level = ocean ? problem.UniformPotentialTerm() : 0.0;
    // The linearised conservation of the fluid's mass: the border's
    // rows combined by the coefficients of the constant in the basis
    // (the one row of a neutral region).
    const Vector& constant = problem.ProfileFluidConstant();
    double row = 0.0, scale = 0.0;
    for (int k = 0; k < gamma.Size(); k++) {
      if (constant(k) == 0.0) {
        continue;
      }
      row += constant(k) *
             (problem.ProfileFluidColumnU(k) * problem.Displacement() +
              problem.ProfileFluidColumnZeta(k) * problem.Potential());
      for (int l = 0; l < gamma.Size(); l++) {
        row += constant(k) * problem.ProfileFluidBlock()(k, l) * gamma(l);
        scale += std::abs(constant(k) * problem.ProfileFluidBlock()(k, l) *
                          gamma(l));
      }
    }
    s.conservation = row / (scale + 1e-300);
    return s;
  }
  // A tidal load on a body with a profile fluid, the two calls in either
  // order.
  void Tide(bool fluid_first) {
    TabulatedProfile profile = ModelProfile();
    const double wall_level = profile.HighestLevel();
    GridFunction zeta0 = ReferenceField(profile);
    GridFunctionCoefficient zeta0_c(&zeta0);
    Array<int> core({1});
    auto E = NewRadialContinuation(fes_u, fes_c, core, kMeshRCmb, 1.0, r_out,
                                   RadialContinuationOptions{});
    profile.SetDatum(bg.PressureAt(kMeshRCmb) - profile.Pressure0(wall_level));
    LinearQuasiStaticReferentialSelfGravitatingProblem problem(
        &fes_u, &fes_zeta, bg.Rheology(), bg.Density(), kG, kDtNDegree,
        &zeta0_c);
    Vector along(3);
    along = 0.0;
    along(2) = 1.0;
    VectorConstantCoefficient grad_psi(along);
    if (fluid_first) {
      problem.SetProfileFluid(fes_c, *E, {ProfileRegion{core, &profile, 0}});
      problem.SetTidalLoad(grad_psi);
    } else {
      problem.SetTidalLoad(grad_psi);
      problem.SetProfileFluid(fes_c, *E, {ProfileRegion{core, &profile, 0}});
    }
  }
};

double RelDiff(const Vector& a, const Vector& b) {
  Vector d(a);
  d -= b;
  return d.Norml2() / b.Norml2();
}

double Degree2Load(const Vector& x) {
  const double c = x[2] / x.Norml2();
  return 0.02 * (1.0 + 0.5 * (3.0 * c * c - 1.0));
}

}  // namespace

// Under a uniform load, pure degree 0, which is the freedom the border
// closes.
TEST(ReferentialProfileFluid, AgreesWithTheLevelBorder) {
  ConstantCoefficient sigma(0.02);
  std::vector<double> u_diff, z_diff;
  for (int order : {1, 2}) {
    Case c(order);
    const Solution glue = c.Glue(sigma);
    const Solution profile = c.Profile(sigma);
    u_diff.push_back(RelDiff(profile.u, glue.u));
    z_diff.push_back(RelDiff(profile.zeta, glue.zeta));
    EXPECT_LT(std::abs(profile.conservation), 1e-8);
    EXPECT_LT(profile.gamma, 0.0);
  }
  // Measured 3.5e-3 -> 1.3e-3 (u) and 1.1e-4 -> 5.0e-5 (zeta).
  EXPECT_LT(u_diff[1], 4e-3);
  EXPECT_LT(u_diff[1], 0.6 * u_diff[0]);
  EXPECT_LT(z_diff[1], 2e-4);
  EXPECT_LT(z_diff[1], 0.7 * z_diff[0]);
}

// Under a load with a degree-2 part, at order 2: against the level
// border; the rigid rule of the continuation in the cavity against the
// tapered one (a gauge); and the solid's stress computed from the
// discrete reference, with its own pressure datum, against the model's
// hydrostatic pressure.
TEST(ReferentialProfileFluid, ContinuationAndComputedStress) {
  FunctionCoefficient sigma(Degree2Load);
  Case c(2);
  const Solution glue = c.Glue(sigma);
  const Solution tapered = c.Profile(sigma);
  const Solution rigid = c.Profile(sigma, true);
  double datum_error = 1.0;
  const Solution computed = c.Profile(sigma, false, true, &datum_error);
  // Measured: 1.1e-3 against the level border; 7e-8 between the two
  // rules of the continuation (the solution has no rigid part, the class
  // removing it, so that the two rules continue it alike); 5.7e-5 with
  // the computed stress, whose datum is within 4e-4 of the model's.
  EXPECT_LT(RelDiff(tapered.u, glue.u), 4e-3);
  EXPECT_LT(RelDiff(rigid.u, tapered.u), 1e-5);
  EXPECT_LT(RelDiff(rigid.zeta, tapered.zeta), 1e-5);
  EXPECT_LT(RelDiff(computed.u, tapered.u), 1e-3);
  EXPECT_LT(RelDiff(computed.zeta, tapered.zeta), 1e-4);
  EXPECT_LT(std::abs(datum_error), 5e-3);
  EXPECT_LT(std::abs(rigid.conservation), 1e-8);
  EXPECT_LT(std::abs(computed.conservation), 1e-8);
}

// The loads of the reference state (AssembleReferenceLoad) are the
// class's own: its coupling at the reference potential, which is twice
// the first variation of the field energy in the configuration, with
// the continuation's fold.
TEST(ReferentialProfileFluid, ReferenceLoadIsTheClassesResidual) {
  Case c(2);
  const TabulatedProfile profile = c.ModelProfile();
  GridFunction zeta0 = c.ReferenceField(profile);
  GridFunctionCoefficient zeta0_c(&zeta0);
  const IntegrationRule* rule = &IntRules.Get(Geometry::TETRAHEDRON, 6);
  Array<int> core({1});
  auto E = NewRadialContinuation(c.fes_u, c.fes_c, core, kMeshRCmb, 1.0,
                                 c.r_out);
  LinearQuasiStaticReferentialSelfGravitatingProblem problem(
      &c.fes_u, &c.fes_zeta, c.bg.Rheology(), c.bg.Density(), kG, kDtNDegree,
      &zeta0_c, {}, rule);
  problem.SetPrescribedVacuumExtension(c.fes_c, *E);
  Vector r_u, r_zeta;
  problem.ApplyPotentialColumn(zeta0, r_u, r_zeta);
  r_u *= 0.5;
  const auto load =
      AssembleReferenceLoad(c.fes_u, c.fes_c, *E, zeta0, kG, {}, rule);
  r_u -= load.load;
  EXPECT_LT(r_u.Norml2(), 1e-10 * load.load.Norml2());
}

// A stably stratified core, its Bullen parameter 1.5: the change of the
// fluid's Bernoulli function is then a function of the level, a
// polynomial here, where the level border has its own unknowns on a grid
// of levels.
TEST(ReferentialProfileFluid, StratifiedAgreesWithTheLevelBorder) {
  ConstantCoefficient sigma(0.02);
  const double delta = 0.5;
  Case c(2);
  const Solution glue = c.Glue(sigma, delta);
  const Solution neutral = c.Profile(sigma);
  const Solution four = c.Profile(sigma, false, false, nullptr, delta, 4);
  const Solution six = c.Profile(sigma, false, false, nullptr, delta, 6);
  // Measured, order 2: 1.5e-3 and 5.1e-5 against the level border (2.3e-3
  // and 3.9e-4 at order 1; 1.2e-3 and 5.8e-5 under a load with a degree-2
  // part); 3e-7 between the degrees.
  EXPECT_LT(RelDiff(six.u, glue.u), 4e-3);
  EXPECT_LT(RelDiff(six.zeta, glue.zeta), 2e-4);
  EXPECT_LT(RelDiff(four.u, six.u), 1e-5);
  EXPECT_LT(std::abs(six.conservation), 1e-8);
  // The stratification is felt: the same profile taken as neutral is
  // 12 per cent away.
  EXPECT_GT(RelDiff(neutral.u, six.u), 0.05);
}

// The border eliminated in place of the fields
// (SetProfileFluidCondensation): the same solution, in one solve where
// the default has one for each of the border's coefficients and one
// more. (In this model, of weak gravity, a solve takes as many
// iterations either way; where gravity is strong the default's are
// slow, and the one solve takes a third of one of them.)
TEST(ReferentialProfileFluid, EliminatingTheBorderGivesTheSameSolution) {
  FunctionCoefficient sigma(Degree2Load);
  Case c(1);
  for (const auto& [delta, degree] :
       std::vector<std::pair<double, int>>{{0.0, 0}, {0.3, 4}}) {
    int its_fields = 0, its_border = 0;
    const Solution fields =
        c.Profile(sigma, false, false, nullptr, delta, degree, false,
                  &its_fields);
    const Solution border =
        c.Profile(sigma, false, false, nullptr, delta, degree, true,
                  &its_border);
    EXPECT_LT(RelDiff(border.u, fields.u), 1e-8);
    EXPECT_LT(RelDiff(border.zeta, fields.zeta), 1e-8);
    EXPECT_NEAR(border.gamma / fields.gamma, 1.0, 1e-6);
    EXPECT_LT(std::abs(border.conservation), 1e-8);
    EXPECT_LT(its_border, 1.2 * its_fields);
    std::cout << "excess " << delta << ", degree " << degree
              << ": iterations of the last solve " << its_fields
              << " (the fields eliminated), " << its_border
              << " (the border)\n";
  }
}

// A region with no stratification given a degree is neutral all the
// same: a layer whose stratification is within the region's tolerance
// of none has one constant, whatever the degree (a polynomial there
// would have a border with no inverse of the stratification).
TEST(ReferentialProfileFluid, ANeutralRegionWithADegreeIsNeutral) {
  ConstantCoefficient sigma(0.02);
  Case c(1);
  const Solution neutral = c.Profile(sigma);
  const Solution with_degree = c.Profile(sigma, false, false, nullptr, 0.0, 3);
  EXPECT_LT(RelDiff(with_degree.u, neutral.u), 1e-9);
  EXPECT_LT(RelDiff(with_degree.zeta, neutral.zeta), 1e-9);
  EXPECT_NEAR(with_degree.gamma / neutral.gamma, 1.0, 1e-8);
}

// The water load with a profile fluid: the sea-level equation's
// boundary mass on the potential's block beside the fluid's term, and
// its border beside the fluid's in one elimination. An ice cap on the
// north, an ocean over the south, the water's mass conserved. Against
// the same with the fluid by the potential glue and the level border,
// which had the water load before.
TEST(ReferentialProfileFluid, TheWaterLoadAgreesWithTheLevelBorder) {
  Case c(2);
  const double gravity = c.bg.GravityAt(1.0);
  FunctionCoefficient ice([](const Vector& x) {
    return x[2] / x.Norml2() > 0.6 ? 0.02 : 0.0;
  });
  FunctionCoefficient ocean([gravity](const Vector& x) {
    return x[2] / x.Norml2() < 0.3 ? 0.3 / gravity : 0.0;
  });
  const Solution glue = c.Glue(ice, 0.0, &ocean);
  const Solution profile =
      c.Profile(ice, false, false, nullptr, 0.0, 0, false, nullptr, &ocean);
  const Solution dry = c.Profile(ice);
  std::cout << "the water load: u " << RelDiff(profile.u, glue.u) << ", zeta "
            << RelDiff(profile.zeta, glue.zeta)
            << ", the uniform potential term " << profile.sea_level
            << " against " << glue.sea_level << " ("
            << profile.sea_level / glue.sea_level - 1.0
            << "); against the ice alone, u " << RelDiff(profile.u, dry.u)
            << "; the fluid's shift " << profile.gamma << " (without water "
            << dry.gamma << ")\n";
  EXPECT_LT(RelDiff(profile.u, glue.u), 4e-3);
  EXPECT_LT(RelDiff(profile.zeta, glue.zeta), 1e-3);
  EXPECT_NEAR(profile.sea_level / glue.sea_level, 1.0, 2e-3);
  EXPECT_LT(std::abs(profile.conservation), 1e-8);
  // The water is seen.
  EXPECT_GT(RelDiff(profile.u, dry.u), 5e-2);
}

// A tidal load is a load on the solid alone: with a profile fluid the
// potential would also move the fluid's level, and those terms are not
// assembled. Refused, whichever is set first.
TEST(ReferentialProfileFluidDeathTest, ATidalLoadIsRefused) {
  Case c(1);
  EXPECT_DEATH(c.Tide(true), "not with a profile fluid");
  EXPECT_DEATH(c.Tide(false), "not with SetTidalLoad");
}
