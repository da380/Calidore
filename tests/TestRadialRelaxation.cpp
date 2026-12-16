#include "GravitatingHistoryTestCommon.hpp"
#include "RadialRelaxationReference.hpp"
#include "TestCommon.hpp"

/*
  A body with a fluid core whose mantle relaxes, under a uniform surface
  mass put on at once and held, at finite amplitude: the nonlinear class
  in time (InternalVariableEvolution over
  QuasiStaticSelfGravitatingProblem, backward Euler) against an
  independent radial calculation (RadialRelaxationReference), which
  takes the same steps of backward Euler, so that what is compared is
  the body in space: the displacements of the surface and of the
  fluid's wall at every step.

  - The radial calculation itself: with no step it is the elastic radial
    reference with the unrelaxed moduli; with a step long against the
    relaxation time, the one with the long-term moduli.
  - The class against it, in two dimensions on the canned mesh and once
    refined, and in three dimensions: step by step, and the mesh's error
    falling under refinement.

  A uniform load compresses the body, and the mantle's shear, which is
  what relaxes, is a small part of its response: the surface moves on by
  a part in ten thousand over the steps in two dimensions, the fluid's
  wall by three in a thousand. So the relaxation itself is compared as
  well: the change of each displacement from the first step to the
  last, in which the mesh's error of the whole cancels.
*/

namespace {

using namespace gravitating_history_test;

// The radial calculation of the body's model.
radial_reference::RadialRelaxationReference RadialOf(HistoryBody& b) {
  radial_reference::RadialRelaxationReference radial{
      b.reference,
      kUnrelaxed + 2.0 * kBranch / b.dim,
      kUnrelaxed - kBranch,
      kBranch,
      kTau};
  radial.Prepare(b.profile);
  return radial;
}

class RadialRelaxation : public testing::TestWithParam<int> {};

}  // namespace

TEST_P(RadialRelaxation, TheRadialCalculationsElasticLimits) {
  const int dim = GetParam();
  HistoryBody b(dim, 1);
  const real_t sigma = dim == 2 ? 0.02 : 0.04;
  auto radial = RadialOf(b);
  // At once: the unrelaxed moduli, which are the body's reference's.
  const auto at_once = radial.Stage(sigma, 0.0, false);
  const auto unrelaxed = b.reference.Solve(sigma);
  EXPECT_NEAR(at_once.surface_displacement / unrelaxed.surface_displacement,
              1.0, 1e-6);
  EXPECT_NEAR(at_once.wall_displacement / unrelaxed.wall_displacement, 1.0,
              1e-6);
  // At last: the long-term moduli.
  radial_reference::RadialNonlinearReference long_term{
      dim, kRc, kR, kG, kRhoM, kUnrelaxed + 2.0 * kBranch / dim,
      kUnrelaxed - kBranch, &b.profile, b.profile.LowestLevel()};
  long_term.Prepare(b.profile);
  const auto relaxed = long_term.Solve(sigma);
  const auto at_last = radial.Stage(sigma, 1e9 * kTau, false);
  EXPECT_NEAR(at_last.surface_displacement / relaxed.surface_displacement, 1.0,
              1e-6);
  EXPECT_NEAR(at_last.wall_displacement / relaxed.wall_displacement, 1.0,
              1e-6);
  // The two are apart, at the fluid's wall most.
  EXPECT_GT(
      std::abs(relaxed.wall_displacement / unrelaxed.wall_displacement - 1.0),
      3e-3);
}

TEST_P(RadialRelaxation, AHeldLoadStepByStep) {
  const int dim = GetParam();
  const real_t sigma_value = dim == 2 ? 0.02 : 0.04;
  const real_t dt = 0.4;
  const int steps = 4;
  std::vector<real_t> errors;
  for (int refinements = 0; refinements < (dim == 2 ? 2 : 1); refinements++) {
    HistoryBody b(dim, 2, refinements);
    auto radial = RadialOf(b);
    ConstantCoefficient sigma(sigma_value);
    StageLaw stage(b.maxwell);
    auto p = b.Problem(stage, &sigma);
    InternalVariableEvolution evolution(*p, stage);
    Vector alpha;
    evolution.ReferenceState(alpha);
    BackwardEulerSolver solver;
    solver.Init(evolution);
    real_t t = 0.0, step = dt, worst = 0.0, worst_wall = 0.0;
    // The first step's displacements, and the changes from them to the
    // last's: the class's and the radial calculation's.
    real_t first[4] = {0, 0, 0, 0}, change[4] = {0, 0, 0, 0};
    for (int k = 0; k < steps; k++) {
      solver.Step(alpha, t, step);
      const auto expected = radial.Stage(sigma_value, dt, true);
      const real_t surface = b.MeanRadial(p->Displacement(), kR);
      const real_t wall = b.MeanRadial(p->Displacement(), kRc);
      worst = std::max(
          worst, std::abs(surface / expected.surface_displacement - 1.0));
      worst_wall = std::max(
          worst_wall, std::abs(wall / expected.wall_displacement - 1.0));
      const real_t now[4] = {surface, expected.surface_displacement, wall,
                             expected.wall_displacement};
      for (int i = 0; i < 4; i++) {
        if (k == 0) {
          first[i] = now[i];
        }
        change[i] = now[i] - first[i];
      }
      std::cout << dim << "-D, refinements " << refinements << ", t = " << t
                << ": surface " << surface << " against "
                << expected.surface_displacement << ", wall " << wall
                << " against " << expected.wall_displacement << "\n";
    }
    errors.push_back(worst);
    EXPECT_LT(worst, dim == 2 ? 2e-4 : 1e-2);
    EXPECT_LT(worst_wall, dim == 2 ? 2e-4 : 1e-2);
    // The relaxation between the first step and the last.
    std::cout << "  the surface moves on by " << change[0] << " against "
              << change[1] << ", the wall by " << change[2] << " against "
              << change[3] << "\n";
    EXPECT_NEAR(change[0] / change[1], 1.0, 2e-2);
    EXPECT_NEAR(change[2] / change[3], 1.0, 2e-2);
    EXPECT_GT(std::abs(change[3] / first[3]), 1e-3);
    EXPECT_EQ(evolution.SolveFailures(), 0);
  }
  if (errors.size() > 1) {
    EXPECT_LT(errors[1], 0.5 * errors[0]);
  }
}

INSTANTIATE_TEST_SUITE_P(Dims, RadialRelaxation, testing::Values(2, 3));
