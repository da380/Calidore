#include "EquilibriumPotentialTestCommon.hpp"
#include "TestCommon.hpp"

/*
  Gates for the equilibrium potential with a fluid given by its
  inventory (InventoryProfile, SolveAtFixedInventory): its density
  against the volume of fluid beneath, in place of its density against
  the level.

  The canned ball with a fluid core and a buffer and the tests' radial
  model, whose core has the density rho_c (1 - a r^2): as an inventory,
  that density against the volume of the ball of radius r.

  - The inventory: its mass, its ends, the profile in level it makes.
  - At rest the model is the fixed point: from a uniform start the
    iteration finds the model's potential, to the mesh's accuracy, and
    the core holds the inventory's mass.
  - The rotating disc. Its levels are circles whatever the rate, so the
    volume beneath a level is the disc within it and the density at
    each radius is the model's: the gravitational potential of the
    rotating disc is that of the disc at rest. (By level alone, or with
    the mass given, it is not: there the density at a radius changes
    with the rate.)
  - The rotating ball: the inventory held, against the mass alone held.
    Both conserve the mass; they differ in where it is, at first order
    in the rate.
*/

namespace {

using namespace equilibrium_potential_test;

std::function<real_t(const Vector&)> Centrifugal(real_t omega2) {
  return [omega2](const Vector& x) {
    return -0.5 * omega2 * (x(0) * x(0) + x(1) * x(1));
  };
}

struct Ball {
  int dim;
  Mesh mesh;
  H1_FECollection fec;
  FiniteElementSpace fes;
  InventoryProfile profile;
  PWConstCoefficient rho;
  Array<int> core{1};
  std::unique_ptr<EquilibriumPotential> potential;

  explicit Ball(int dim_, Coefficient* applied = nullptr)
      : dim(dim_),
        mesh(CoreMeshFile(dim_).c_str(), 1, 1),
        fec(2, dim_),
        fes(&mesh, &fec),
        profile(InventoryProfile::OfRadialDensity(dim_, kRc, CoreDensity)),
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

  FixedInventoryReport Solve(int intervals = 200) {
    FixedInventoryOptions options;
    options.intervals = intervals;
    return SolveAtFixedInventory(*potential, {&profile}, options);
  }
};

real_t RelDiff(const Vector& a, const Vector& b) {
  Vector d(a);
  d -= b;
  return d.Norml2() / b.Norml2();
}

// The relative L2 error of the core's density field against the
// model's density at the radius.
real_t DensityError(Ball& b) {
  auto density = b.potential->DensityCoefficient();
  real_t error = 0.0, size = 0.0;
  Vector x;
  for (int e = 0; e < b.mesh.GetNE(); e++) {
    if (b.mesh.GetAttribute(e) != 1) {
      continue;
    }
    auto* T = b.mesh.GetElementTransformation(e);
    const auto& rule = IntRules.Get(T->GetGeometryType(), 6);
    for (int q = 0; q < rule.GetNPoints(); q++) {
      const auto& ip = rule.IntPoint(q);
      T->SetIntPoint(&ip);
      const real_t w = ip.weight * T->Weight();
      T->Transform(ip, x);
      const real_t exact = CoreDensity(x.Norml2());
      const real_t found = density->Eval(*T, ip);
      error += w * (found - exact) * (found - exact);
      size += w * exact * exact;
    }
  }
  return std::sqrt(error / size);
}

}  // namespace

TEST(FixedInventory, TheInventoryOfARadialDensity) {
  for (const int dim : {2, 3}) {
    const InventoryProfile inventory =
        InventoryProfile::OfRadialDensity(dim, kRc, CoreDensity);
    const Radial model = Model(dim);
    EXPECT_NEAR(inventory.Mass() / model.CoreMass(), 1.0, 1e-7);
    EXPECT_EQ(inventory.DensityAtVolume(-1.0), CoreDensity(0.0));
    EXPECT_EQ(inventory.DensityAtVolume(2.0 * inventory.Volume()),
              CoreDensity(kRc));
    // Half the volume: the radius that holds it.
    const real_t r = kRc * std::pow(0.5, 1.0 / dim);
    EXPECT_NEAR(inventory.DensityAtVolume(0.5 * inventory.Volume()),
                CoreDensity(r), 1e-9);
    // Before levels are given: the uniform fluid of the mean density.
    EXPECT_FALSE(inventory.HasLevels());
    EXPECT_NEAR(inventory.Density(0.3), inventory.Mass() / inventory.Volume(),
                1e-14);
    EXPECT_EQ(inventory.DensityDerivative(0.3), 0.0);
  }
}

TEST(FixedInventory, AtRestTheModelIsTheFixedPoint) {
  for (const int dim : {2, 3}) {
    Ball b(dim);
    const FixedInventoryReport report = b.Solve();
    const Radial model = Model(dim);
    std::cout << dim << "-D: " << report.iterations
              << " iterations, the last change " << report.changes.back()
              << ", the first " << report.changes.front()
              << "; the potential against the model "
              << PotentialError(b.potential->Potential(), model)
              << ", the density " << DensityError(b) << ", the mass "
              << report.mass_errors(0)
              << "; the inventory's volume over the region's, less one, "
              << report.volume_ratios(0) - 1.0 << "\n";
    EXPECT_TRUE(report.converged);
    // The region was made to hold its inventory: the two volumes differ
    // by the mesh's error, and that is what the scaling takes up.
    EXPECT_LT(std::abs(report.volume_ratios(0) - 1.0), 1e-2);
    EXPECT_NE(report.volume_ratios(0), 1.0);
    EXPECT_LT(PotentialError(b.potential->Potential(), model),
              dim == 2 ? 1e-4 : 1e-3);
    EXPECT_LT(DensityError(b), dim == 2 ? 1e-3 : 5e-3);
    EXPECT_LT(std::abs(report.mass_errors(0)), dim == 2 ? 1e-4 : 1e-3);
    EXPECT_LE(report.iterations, 20);
  }
}

TEST(FixedInventory, TheRotatingDiscHasTheDensityOfTheDiscAtRest) {
  const real_t omega2 = 0.4;
  FunctionCoefficient psi(Centrifugal(omega2));
  ConstantCoefficient offset(0.37);
  SumCoefficient psi_offset(psi, offset);
  Ball rest(2), rotating(2, &psi), moved(2, &psi_offset);
  const FixedInventoryReport r0 = rest.Solve(), r1 = rotating.Solve(),
                             r2 = moved.Solve();
  ASSERT_TRUE(r0.converged);
  ASSERT_TRUE(r1.converged);
  ASSERT_TRUE(r2.converged);
  const real_t against_rest =
      RelDiff(rotating.potential->Potential(), rest.potential->Potential());
  std::cout << "the rotating disc's gravitational potential against the "
               "disc at rest's "
            << against_rest << "; its density against the model's "
            << DensityError(rotating) << " (at rest " << DensityError(rest)
            << "); with a constant added to the applied potential "
            << RelDiff(moved.potential->Potential(),
                       rotating.potential->Potential())
            << "; iterations " << r0.iterations << ", " << r1.iterations
            << ", " << r2.iterations << "\n";
  // The levels are circles at any rate, so the density at each radius is
  // the model's and the potential that of the disc at rest: to what the
  // table of the hypsometry resolves.
  EXPECT_LT(against_rest, 1e-6);
  EXPECT_LT(DensityError(rotating), 1e-3);
  // And the constant of the applied potential is nothing.
  EXPECT_LT(RelDiff(moved.potential->Potential(),
                    rotating.potential->Potential()),
            1e-8);
}

TEST(FixedInventory, TheTableOfLevelsHardlyMatters) {
  // The rotating disc against the disc at rest, as above, with tables of
  // 50, 100, 200 and 400 intervals: the result does not hang on the
  // table.
  const real_t omega2 = 0.4;
  FunctionCoefficient psi(Centrifugal(omega2));
  for (const int intervals : {50, 100, 200, 400}) {
    Ball rest(2), rotating(2, &psi);
    ASSERT_TRUE(rest.Solve(intervals).converged);
    ASSERT_TRUE(rotating.Solve(intervals).converged);
    const real_t difference = RelDiff(rotating.potential->Potential(),
                                      rest.potential->Potential());
    std::cout << intervals << " intervals: " << difference << ", the density "
              << DensityError(rotating) << "\n";
    EXPECT_LT(difference, 1e-6);
    EXPECT_LT(DensityError(rotating), 1e-3);
  }
}

TEST(FixedInventory, TheRotatingBallAgainstTheMassAloneHeld) {
  // Three dimensions, where the levels are not spheres under rotation.
  const int dim = 3;
  const real_t omega2 = 0.4;
  FunctionCoefficient psi(Centrifugal(omega2));
  Ball by_inventory(dim, &psi), rest(dim);
  const FixedInventoryReport report = by_inventory.Solve();
  ASSERT_TRUE(report.converged);
  ASSERT_TRUE(rest.Solve().converged);
  const real_t mass = by_inventory.potential->Report().regions[0].mass;

  // The same mass by a shift of the profile in level that the ball at
  // rest has.
  const Radial model = Model(dim);
  const TabulatedProfile base = ModelProfile(model);
  ShiftedProfile shifted(base);
  Mesh mesh(CoreMeshFile(dim).c_str(), 1, 1);
  H1_FECollection fec(2, dim);
  FiniteElementSpace fes(&mesh, &fec);
  auto rho = MantleDensity();
  Array<int> core({1});
  EquilibriumPotential by_mass(fes, rho, {{core, &shifted}}, kG,
                               DtNDegree(dim));
  by_mass.SetAppliedPotential(psi);
  Vector start(1), masses(1);
  start = 2.0;
  masses = mass;
  by_mass.SetStartFromDensities(start);
  ASSERT_TRUE(SolveAtFixedMass(by_mass, {&shifted}, masses).converged);

  const real_t between =
      RelDiff(by_inventory.potential->Potential(), by_mass.Potential());
  const real_t rotation =
      RelDiff(by_inventory.potential->Potential(), rest.potential->Potential());
  std::cout << "3-D, " << report.iterations
            << " iterations; the mass against the inventory's "
            << report.mass_errors(0)
            << "; the potential with the inventory held against the mass "
               "alone held "
            << between << "; against the ball at rest " << rotation << "\n";
  EXPECT_LT(std::abs(report.mass_errors(0)), 1e-3);
  // Two closures, two states: they differ, by less than the rotation
  // changes either.
  EXPECT_GT(between, 1e-6);
  EXPECT_LT(between, rotation);
}
