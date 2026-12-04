#include "EquilibriumPotentialTestCommon.hpp"
#include "TestCommon.hpp"

/*
  Gates for the equilibrium potential with a fluid's mass given
  (ShiftedProfile, SolveAtFixedMass) in place of the level of its
  profile.

  The canned ball with a fluid core and a buffer and the tests' radial
  model (EquilibriumPotentialTestCommon.hpp).

  - A shifted profile is the base's at the shifted level, with its
    derivatives.
  - A profile put at the wrong level comes back: with the mass that the
    profile gives where it belongs, the shift found undoes the
    displacement and the potential is the first one.
  - The constant of an applied potential changes nothing: with the
    density by level alone a constant added to the centrifugal
    potential changes the core's mass; with the mass given the two
    potentials are one and the shifts differ by the constant.
  - The rotating disc at the mass of the disc at rest, against the
    radial equation with the shift found.
  - Three dimensions; and a mass that the region cannot hold is
    reported, not returned as found.
*/

namespace {

using namespace equilibrium_potential_test;

struct Ball {
  int dim;
  Mesh mesh;
  H1_FECollection fec;
  FiniteElementSpace fes;
  Radial model;
  TabulatedProfile base;
  ShiftedProfile profile;
  PWConstCoefficient rho;
  Array<int> core{1};
  std::unique_ptr<EquilibriumPotential> potential;

  explicit Ball(int dim_, Coefficient* applied = nullptr)
      : dim(dim_),
        mesh(CoreMeshFile(dim_).c_str(), 1, 1),
        fec(2, dim_),
        fes(&mesh, &fec),
        model(Model(dim_)),
        base(ModelProfile(model)),
        profile(base),
        rho(MantleDensity()) {
    potential = std::make_unique<EquilibriumPotential>(
        fes, rho, std::vector<ProfileRegion>{{core, &profile}}, kG,
        DtNDegree(dim));
    if (applied) {
      potential->SetAppliedPotential(*applied);
    }
    Vector start(1);
    start = 2.0;
    potential->SetStartFromDensities(start);
  }

  real_t Mass() const { return potential->Report().regions[0].mass; }
  real_t Range() const {
    return potential->Report().regions[0].highest_level -
           potential->Report().regions[0].lowest_level;
  }
  FixedMassReport AtMass(real_t mass, real_t tol = 1e-10) {
    Vector masses(1);
    masses = mass;
    return SolveAtFixedMass(*potential, {&profile}, masses, tol);
  }
};

real_t RelDiff(const Vector& a, const Vector& b) {
  Vector d(a);
  d -= b;
  return d.Norml2() / b.Norml2();
}

}  // namespace

TEST(FixedMass, AShiftedProfileIsTheBaseAtTheShiftedLevel) {
  const Radial model = Model(3);
  TabulatedProfile base = ModelProfile(model);
  base.SetBullenExcess(0.3);
  const real_t a = 0.11;
  ShiftedProfile shifted(base, a);
  shifted.SetDatum(0.7);
  const real_t lo = base.LowestLevel(), hi = base.HighestLevel();
  for (const real_t t : {0.1, 0.45, 0.8}) {
    const real_t c = lo + t * (hi - lo) + a;
    EXPECT_EQ(shifted.Density(c), base.Density(c - a));
    EXPECT_EQ(shifted.DensityDerivative(c), base.DensityDerivative(c - a));
    EXPECT_EQ(shifted.Pressure(c), base.Pressure0(c - a) + 0.7);
    EXPECT_EQ(shifted.BulkModulus(c), base.BulkModulus(c - a));
    EXPECT_NEAR(shifted.BullenExcess(c), 0.3, 1e-12);
    // The density is minus the pressure's derivative in the level.
    const real_t h = 1e-5 * (hi - lo);
    EXPECT_NEAR(-(shifted.Pressure(c + h) - shifted.Pressure(c - h)) / (2 * h) /
                    shifted.Density(c),
                1.0, 1e-8);
  }
}

TEST(FixedMass, AProfileAtTheWrongLevelComesBack) {
  Ball b(2);
  ASSERT_TRUE(b.potential->Solve());
  const real_t mass = b.Mass();
  const Vector first(b.potential->Potential());
  // Displaced by seven per cent of the range of the core's levels.
  const real_t wrong = 0.07 * b.Range();
  b.profile.SetShift(wrong);
  ASSERT_TRUE(b.potential->Solve());
  EXPECT_GT(std::abs(b.Mass() / mass - 1.0), 1e-2);

  const FixedMassReport report = b.AtMass(mass);
  std::cout << "from a shift of " << wrong << ": " << report.solves
            << " solves, the shift " << report.shifts(0) << ", the mass's error "
            << report.mass_errors(0) << "\n";
  EXPECT_TRUE(report.converged);
  EXPECT_LT(std::abs(report.mass_errors(0)), 1e-10);
  EXPECT_LT(std::abs(report.shifts(0)), 1e-8 * b.Range());
  EXPECT_LT(RelDiff(b.potential->Potential(), first), 1e-8);
  EXPECT_LE(report.solves, 10);
}

TEST(FixedMass, IndifferentToTheConstantOfAnAppliedPotential) {
  const int dim = 2;
  const real_t omega2 = 0.4, constant = 0.37;
  FunctionCoefficient psi([omega2](const Vector& x) {
    return -0.5 * omega2 * (x(0) * x(0) + x(1) * x(1));
  });
  ConstantCoefficient offset(constant);
  SumCoefficient psi_offset(psi, offset);

  Ball rest(dim), plain(dim, &psi), moved(dim, &psi_offset);
  ASSERT_TRUE(rest.potential->Solve());
  const real_t mass = rest.Mass();
  // By level alone the two conventions are two bodies.
  ASSERT_TRUE(plain.potential->Solve());
  ASSERT_TRUE(moved.potential->Solve());
  const real_t by_level = plain.Mass() / moved.Mass() - 1.0;
  EXPECT_GT(std::abs(by_level), 1e-2);

  const FixedMassReport a = plain.AtMass(mass), c = moved.AtMass(mass);
  std::cout << "by level the masses differ by " << by_level
            << "; at one mass the potentials by "
            << RelDiff(plain.potential->Potential(),
                       moved.potential->Potential())
            << ", the shifts by " << c.shifts(0) - a.shifts(0)
            << " (the constant " << constant << "), in " << a.solves << " and "
            << c.solves << " solves\n";
  EXPECT_TRUE(a.converged);
  EXPECT_TRUE(c.converged);
  EXPECT_LT(RelDiff(plain.potential->Potential(), moved.potential->Potential()),
            1e-8);
  EXPECT_NEAR(c.shifts(0) - a.shifts(0), constant, 1e-8);
}

TEST(FixedMass, TheRotatingDiscAtTheMassOfTheDiscAtRest) {
  const int dim = 2;
  const real_t omega2 = 0.4;
  FunctionCoefficient psi([omega2](const Vector& x) {
    return -0.5 * omega2 * (x(0) * x(0) + x(1) * x(1));
  });
  Ball rest(dim), rotating(dim, &psi);
  ASSERT_TRUE(rest.potential->Solve());
  const real_t mass = rest.Mass();
  const FixedMassReport report = rotating.AtMass(mass);
  ASSERT_TRUE(report.converged);
  const real_t shift = report.shifts(0);
  // The radial equation with the level Phi - Omega^2 r^2 / 2 less the
  // shift in the core's density.
  Radial model{dim,
               [&](real_t r, real_t phi) {
                 return rotating.base.Density(phi - 0.5 * omega2 * r * r -
                                              shift);
               },
               kRhoM};
  model.Solve(rest.model.phi[0]);
  std::cout << "the shift " << shift << "; the potential against the radial "
            << PotentialError(rotating.potential->Potential(), model)
            << "; the radial core's mass against the mass at rest "
            << model.CoreMass() / rest.model.CoreMass() - 1.0 << "\n";
  EXPECT_LT(PotentialError(rotating.potential->Potential(), model), 1e-4);
  // The radial model with that shift has the mass of the model at rest,
  // to the mesh's accuracy in the mass (the discrete core at rest holds
  // the model's mass to that).
  EXPECT_NEAR(model.CoreMass() / rest.model.CoreMass(), 1.0, 1e-4);
  // And the rotation is not nothing: by level alone the core is heavier.
  rotating.profile.SetShift(0.0);
  ASSERT_TRUE(rotating.potential->Solve());
  EXPECT_GT(rotating.Mass() / mass - 1.0, 2e-3);
}

TEST(FixedMass, ThreeDimensions) {
  Ball b(3);
  ASSERT_TRUE(b.potential->Solve());
  const real_t mass = b.Mass();
  const FixedMassReport report = b.AtMass(1.03 * mass);
  std::cout << "three per cent more mass: " << report.solves
            << " solves, the shift " << report.shifts(0) << " of a range "
            << b.Range() << "\n";
  EXPECT_TRUE(report.converged);
  EXPECT_NEAR(b.Mass() / (1.03 * mass), 1.0, 1e-10);
  EXPECT_GT(report.shifts(0), 0.0);
}

TEST(FixedMass, AMassThatCannotBeHeldIsNotFound) {
  // No mass: the region would be empty, which the potential refuses.
  Ball b(2);
  ASSERT_TRUE(b.potential->Solve());
  const FixedMassReport report = b.AtMass(1e-6 * b.Mass());
  EXPECT_FALSE(report.converged);
}
