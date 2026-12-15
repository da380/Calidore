#include <numbers>

#include "MixedProblemTestCommon.hpp"
#include "TestCommon.hpp"

/*
  The rate of rotation as an unknown (SetSpin) on a solid body, against
  the library's older generalised door (SetRotation(Omega): the secular
  balance of Maitra & Al-Attar (2024) with the model's own inertia and
  the Tisserand gauge).

  Both are the linear referential class on one body, one rheology, one
  load. The older door linearises about a body that does not turn: the
  rate enters only in the centrifugal loads of its own change and in the
  block of the inertia. The newer one linearises about the body at rest
  in its turning frame: the centrifugal potential is also in the
  operator (the solid's int rho u . grad grad psi v) and in the load's
  weight. So the two differ by what the usual theory leaves out, which
  is of the order of the centrifugal acceleration over gravity, the
  square of the rate. That is what is measured here, at three rates:
  the change of the rate over the rate in one frame (the body's
  Tisserand frame, to which the newer solution is moved), and the
  displacements with their rigid parts taken out, which is the part of
  them that no choice of frame touches.

  Measured (14048 elements, order 2). As the rate goes to nothing the
  two agree: the rate's change to 4e-4, which is the older door's
  discretisation (its rows are made with the nodal interpolant of the
  centrifugal potential; refining the mesh moves the older door's
  numbers onto the newer's, which hardly move). What grows with the
  square of the rate: the rate's change differs by 0.05 of the
  centrifugal acceleration over gravity, and the displacement by 2.2 of
  it. (On this body, which is no Earth: at the Earth's ratio of 1/289
  those would be most of a per cent in the displacements and two parts
  in ten thousand in the polar motion, the order of the known
  corrections for rotation.)

  The body is a ball whose density is less towards its poles, so that
  the axis it turns about is its axis of greatest moment, with a little
  triaxiality. (The traditional border, with the rotational terms left
  out of the balance of forces, has no solution on such a body: there
  is a net torque. The generalised door is the comparison on it.)

  This is also the newer border's first run on a body without a fluid.

  And the usual theory's form of the newer border (SetSpinFromData: a
  model that does not turn, inertia given as data) against the older
  traditional border (SetRotation(Omega, moments)) on a sphere of
  uniform density, where that theory has a meaning: the same theory
  written twice, so the two agree to the discretisation of their rows,
  at any rate.
*/

namespace {

using namespace self_grav_test;

// Oblate in its density, a little triaxial: the moments about the
// coordinate axes are distinct and the last is the greatest.
double OblateRho(const Vector& x) {
  const double r2 = x * x;
  return 1.0 - 0.3 * (3.0 * x[2] * x[2] / r2 - 1.0) +
         0.1 * (x[0] * x[0] - x[1] * x[1]) / r2;
}

// A load that tilts the figure and changes its greatest moment.
double TiltingLoad(const Vector& x) {
  const double r2 = x * x;
  return 0.01 * (1.5 * x[0] * x[2] / r2 + 0.8 * x[1] * x[2] / r2 +
                 0.5 * (3.0 * x[2] * x[2] / r2 - 1.0) + 0.3);
}

struct Body {
  Mesh parent;
  Array<int> body_attr{1};
  SubMesh body;
  H1_FECollection fec;
  FiniteElementSpace fes_u, fes_zeta;
  ConstantCoefficient kappa{kKappa}, mu{kMu};
  IsotropicElasticTensorCoefficient C;
  MatrixFunctionCoefficient S;
  IdentityDiffeomorphism identity;
  ReferentialElasticRheology rheology;
  FunctionCoefficient rho, sigma;
  Array<int> surface;

  static Mesh Load(int refinements) {
    Mesh mesh(MeshFile(3).c_str(), 1, 1);
    for (int l = 0; l < refinements; l++) {
      mesh.UniformRefinement();
    }
    return mesh;
  }

  explicit Body(int refinements = 0, double (*density)(const Vector&) = OblateRho)
      : parent(Load(refinements)),
        body(SubMesh::CreateFromDomain(parent, body_attr)),
        fec(2, 3),
        fes_u(&body, &fec, 3),
        fes_zeta(&parent, &fec),
        C(IsotropicElasticTensorCoefficient::FromBulkModulus(3, kappa, mu)),
        S(3,
          [](const Vector&, DenseMatrix& s) {
            s.SetSize(3);
            s = 0.0;
          }),
        identity(3),
        rheology(3, C, S, identity),
        rho(density),
        sigma(TiltingLoad),
        surface(SurfaceMarker(body)) {}
};

struct Rates {
  Vector older, newer;
  double u_difference = 0.0;  // of the displacements less their rigid parts
};

// A displacement less its rigid motions, in the density's measure.
void RemoveRigid(Body& b, const SparseMatrix& mass, GridFunction& u) {
  std::vector<GridFunction> modes;
  for (int k = 0; k < 3; k++) {
    Vector e(3);
    e = 0.0;
    e(k) = 1.0;
    VectorConstantCoefficient c(e);
    modes.emplace_back(&b.fes_u);
    modes.back().ProjectCoefficient(c);
  }
  for (int k = 0; k < 3; k++) {
    MappedRotation rotation(b.identity, k);
    modes.emplace_back(&b.fes_u);
    modes.back().ProjectCoefficient(rotation);
  }
  for (int k = 0; k < 6; k++) {
    for (int j = 0; j < k; j++) {
      modes[k].Add(-mass.InnerProduct(modes[k], modes[j]) /
                       mass.InnerProduct(modes[j], modes[j]),
                   modes[j]);
    }
    u.Add(-mass.InnerProduct(u, modes[k]) /
              mass.InnerProduct(modes[k], modes[k]),
          modes[k]);
  }
}

Rates Solve(Body& b, double Omega) {
  Rates r;
  LinearQuasiStaticReferentialSelfGravitatingProblem older(
      &b.fes_u, &b.fes_zeta, b.rheology, b.rho, kG, kDtNDegree);
  older.SetRotation(Omega);
  older.SetSurfaceLoad(b.sigma, b.surface);
  older.SetRelTol(1e-12);
  older.AssembleForce(0.0);
  EXPECT_TRUE(older.Solve());
  r.older = older.AngularVelocity();

  LinearQuasiStaticReferentialSelfGravitatingProblem newer(
      &b.fes_u, &b.fes_zeta, b.rheology, b.rho, kG, kDtNDegree);
  CentrifugalSpatialPotential psi(3, Vector({0.0, 0.0, Omega}));
  newer.SetSpin(psi);
  newer.SetSurfaceLoad(b.sigma, b.surface);
  newer.SetRelTol(1e-12);
  newer.AssembleForce(0.0);
  EXPECT_TRUE(newer.Solve());
  newer.SpinSolutionToFrame(b.body_attr);
  r.newer = newer.SpinChange();
  BilinearForm mass(&b.fes_u);
  mass.AddDomainIntegrator(new VectorMassIntegrator(b.rho));
  mass.Assemble();
  mass.Finalize();
  GridFunction u_older(&b.fes_u), u_newer(&b.fes_u);
  u_older = older.Displacement();
  u_newer = newer.Displacement();
  RemoveRigid(b, mass.SpMat(), u_older);
  RemoveRigid(b, mass.SpMat(), u_newer);
  u_newer -= u_older;
  r.u_difference = std::sqrt(mass.SpMat().InnerProduct(u_newer, u_newer) /
                             mass.SpMat().InnerProduct(u_older, u_older));
  return r;
}

double RelDiff(const Vector& a, const Vector& b) {
  Vector d(a);
  d -= b;
  return d.Norml2() / b.Norml2();
}

}  // namespace

TEST(FreeRotationSolid, AgainstTheGeneralisedDoor) {
  Body b(1);
  const double gravity = 4.0 * std::numbers::pi * kG * kRho / 3.0;
  const std::vector<double> rates = {0.02, 0.1, 0.2};
  std::vector<double> in_rate, in_displacement, ratio;
  for (const double Omega : rates) {
    const Rates r = Solve(b, Omega);
    ratio.push_back(Omega * Omega / gravity);
    in_rate.push_back(RelDiff(r.newer, r.older));
    in_displacement.push_back(r.u_difference);
    std::cout << "Omega " << Omega << " (centrifugal over gravity "
              << ratio.back() << "): the rate's change over the rate, the "
              << "older door (" << r.older(0) / Omega << ", "
              << r.older(1) / Omega << ", " << r.older(2) / Omega
              << "), the newer (" << r.newer(0) / Omega << ", "
              << r.newer(1) / Omega << ", " << r.newer(2) / Omega
              << "); they differ by " << in_rate.back()
              << "; the displacements less their rigid parts by "
              << in_displacement.back() << " (" << in_displacement.back() /
                                                       ratio.back()
              << " of the ratio)\n";
  }
  // At a small rate the two are one, to the older door's discretisation.
  EXPECT_LT(in_rate[0], 1e-3);
  EXPECT_LT(in_displacement[0], 1e-2);
  // What is left grows with the square of the rate, and is of the order
  // of the centrifugal acceleration over gravity: in the rate's change a
  // small part of it, in the displacement about twice it.
  EXPECT_NEAR((in_rate[2] - in_rate[0]) / (in_rate[1] - in_rate[0]), 4.0, 1.5);
  EXPECT_LT(in_rate[1], 0.2 * ratio[1]);
  for (int i = 0; i < 2; i++) {
    EXPECT_GT(in_displacement[i], 1.0 * ratio[i]);
    EXPECT_LT(in_displacement[i], 3.5 * ratio[i]);
  }
}

TEST(FreeRotationSolid, TheUsualTheoryOnASphere) {
  Body b(1, [](const Vector&) { return 1.0; });
  Vector moments({1.2, 1.3, 2.0});
  for (const double Omega : {0.05, 0.3}) {
    LinearQuasiStaticReferentialSelfGravitatingProblem older(
        &b.fes_u, &b.fes_zeta, b.rheology, b.rho, kG, kDtNDegree);
    older.SetRotation(Omega, moments);
    older.SetTisserandGauge(true);
    older.SetSurfaceLoad(b.sigma, b.surface);
    older.SetRelTol(1e-12);
    older.AssembleForce(0.0);
    ASSERT_TRUE(older.Solve());

    LinearQuasiStaticReferentialSelfGravitatingProblem newer(
        &b.fes_u, &b.fes_zeta, b.rheology, b.rho, kG, kDtNDegree);
    CentrifugalSpatialPotential psi(3, Vector({0.0, 0.0, Omega}));
    newer.SetSpinFromData(psi, moments);
    newer.SetSurfaceLoad(b.sigma, b.surface);
    newer.SetRelTol(1e-12);
    newer.AssembleForce(0.0);
    ASSERT_TRUE(newer.Solve());
    const double unmoved = RelDiff(newer.SpinChange(), older.AngularVelocity());
    const Vector theta = newer.SpinSolutionToFrame(b.body_attr);
    std::cout << "the rate's change as it comes, against the traditional "
              << "border's: " << unmoved << "; the move's angle "
              << theta.Norml2() << "\n";

    BilinearForm mass(&b.fes_u);
    mass.AddDomainIntegrator(new VectorMassIntegrator(b.rho));
    mass.Assemble();
    mass.Finalize();
    GridFunction u_older(&b.fes_u), u_newer(&b.fes_u);
    u_older = older.Displacement();
    u_newer = newer.Displacement();
    RemoveRigid(b, mass.SpMat(), u_older);
    RemoveRigid(b, mass.SpMat(), u_newer);
    u_newer -= u_older;
    const double in_displacement =
        std::sqrt(mass.SpMat().InnerProduct(u_newer, u_newer) /
                  mass.SpMat().InnerProduct(u_older, u_older));
    const Vector& w_older = older.AngularVelocity();
    const Vector& w_newer = newer.SpinChange();
    std::cout << "Omega " << Omega << ": the rate's change over the rate, the "
              << "traditional border (" << w_older(0) / Omega << ", "
              << w_older(1) / Omega << ", " << w_older(2) / Omega
              << "), the newer in that form (" << w_newer(0) / Omega << ", "
              << w_newer(1) / Omega << ", " << w_newer(2) / Omega
              << "); they differ by " << RelDiff(w_newer, w_older)
              << "; the displacements less their rigid parts by "
              << in_displacement << "\n";
    EXPECT_LT(RelDiff(w_newer, w_older), 1e-3);
    EXPECT_LT(in_displacement, 1e-3);
  }
}

// The usual theory with the water load: the sea surface follows the
// perturbation of the centrifugal potential, and the water moved is in
// the inertia. The newer border in that form (SetSpinFromData) with the
// water load, against the traditional border with it, on a sphere: an
// ice load in the north, an ocean over the south. In this form the
// model does not turn, and the rate's change does not depend on the
// frame the displacement is solved in: in the mantle's frame
// (SetTisserandGauge) and in the class's own it is the same, and a move
// to the mantle's frame afterwards turns the displacement and leaves
// it. (Turned with the frame, as the full theory's is, it would be off
// by a part in a thousand.) And the newer with its borders eliminated,
// where the water's border has its block against the rate's in the one
// small matrix.
TEST(FreeRotationSolid, TheUsualTheoryWithTheWaterLoad) {
  Body b(1, [](const Vector&) { return 1.0; });
  Vector moments({1.2, 1.3, 2.0});
  const double gravity = 4.0 * std::numbers::pi * kG / 3.0;
  FunctionCoefficient ice([](const Vector& x) {
    const double r = x.Norml2();
    return 0.01 * std::exp(-6.0 * (1.0 - (0.8 * x[2] + 0.6 * x[0]) / r));
  });
  // The ocean's weight falls smoothly to nothing in the north: with a
  // step the two differ by what their rules make of it (1e-3).
  FunctionCoefficient ocean([gravity](const Vector& x) {
    return 0.3 / gravity * 0.5 *
           (1.0 - std::tanh(6.0 * (x[2] / x.Norml2() - 0.2)));
  });
  const double Omega = 0.3;
  LinearQuasiStaticReferentialSelfGravitatingProblem older(
      &b.fes_u, &b.fes_zeta, b.rheology, b.rho, kG, kDtNDegree);
  older.SetRotation(Omega, moments);
  older.SetTisserandGauge(true);
  older.SetWaterLoad(ocean, ice, b.surface);
  older.SetRelTol(1e-12);
  older.AssembleForce(0.0);
  ASSERT_TRUE(older.Solve());

  CentrifugalSpatialPotential psi(3, Vector({0.0, 0.0, Omega}));
  auto solve = [&](bool eliminate, bool tisserand) {
    auto newer =
        std::make_unique<LinearQuasiStaticReferentialSelfGravitatingProblem>(
            &b.fes_u, &b.fes_zeta, b.rheology, b.rho, kG, kDtNDegree);
    newer->SetSpinFromData(psi, moments);
    newer->SetProfileFluidCondensation(eliminate);
    newer->SetTisserandGauge(tisserand);
    newer->SetWaterLoad(ocean, ice, b.surface);
    newer->SetRelTol(1e-12);
    newer->AssembleForce(0.0);
    EXPECT_TRUE(newer->Solve());
    return newer;
  };
  auto newer = solve(false, true);
  auto bordered = solve(false, false);
  auto eliminated = solve(true, false);
  const double in_elimination =
      RelDiff(eliminated->SpinChange(), bordered->SpinChange());
  const double level_elimination = eliminated->UniformPotentialTerm() /
                                       bordered->UniformPotentialTerm() -
                                   1.0;
  // The two frames' solutions as they come, before any move.
  const double unmoved = RelDiff(bordered->SpinChange(), newer->SpinChange());
  // Solved in another frame and moved to the mantle's afterwards.
  bordered->SpinSolutionToFrame(b.body_attr);
  const double moved = RelDiff(bordered->SpinChange(), newer->SpinChange());

  // Without the water, for what it does.
  LinearQuasiStaticReferentialSelfGravitatingProblem dry(
      &b.fes_u, &b.fes_zeta, b.rheology, b.rho, kG, kDtNDegree);
  dry.SetSpinFromData(psi, moments);
  dry.SetTisserandGauge(true);
  dry.SetSurfaceLoad(ice, b.surface);
  dry.SetRelTol(1e-12);
  dry.AssembleForce(0.0);
  ASSERT_TRUE(dry.Solve());

  BilinearForm mass(&b.fes_u);
  mass.AddDomainIntegrator(new VectorMassIntegrator(b.rho));
  mass.Assemble();
  mass.Finalize();
  GridFunction u_older(&b.fes_u), u_newer(&b.fes_u);
  u_older = older.Displacement();
  u_newer = newer->Displacement();
  RemoveRigid(b, mass.SpMat(), u_older);
  RemoveRigid(b, mass.SpMat(), u_newer);
  u_newer -= u_older;
  const double in_displacement =
      std::sqrt(mass.SpMat().InnerProduct(u_newer, u_newer) /
                mass.SpMat().InnerProduct(u_older, u_older));
  const Vector& w_older = older.AngularVelocity();
  const Vector& w_newer = newer->SpinChange();
  const double in_level =
      newer->UniformPotentialTerm() / older.UniformPotentialTerm() - 1.0;
  std::cout << "with the water load, Omega " << Omega
            << ": the rate's change over the rate, the traditional border ("
            << w_older(0) / Omega << ", " << w_older(1) / Omega << ", "
            << w_older(2) / Omega << "), the newer in that form ("
            << w_newer(0) / Omega << ", " << w_newer(1) / Omega << ", "
            << w_newer(2) / Omega << "); they differ by "
            << RelDiff(w_newer, w_older) << "; the uniform potential term "
            << newer->UniformPotentialTerm() << " against "
            << older.UniformPotentialTerm() << " (" << in_level
            << "); the displacements less their rigid parts by "
            << in_displacement << "; the water changes the rate's change by "
            << RelDiff(w_newer, dry.SpinChange())
            << "; solved in another frame, the rate's change differs by "
            << unmoved << " as it comes, and moved to the mantle's by "
            << moved
            << "; the borders eliminated: the rate " << in_elimination
            << ", the level " << level_elimination << "\n";
  // Measured 8.6e-5, 6e-6 and 5e-5; without the water the two differ
  // by 4.7e-5 and 1.1e-4 at this rate.
  EXPECT_LT(RelDiff(w_newer, w_older), 3e-4);
  EXPECT_LT(std::abs(in_level), 1e-4);
  EXPECT_LT(in_displacement, 2e-4);
  EXPECT_GT(RelDiff(w_newer, dry.SpinChange()), 3e-2);
  EXPECT_LT(in_elimination, 1e-8);
  EXPECT_LT(std::abs(level_elimination), 1e-8);
  // Measured 1.5e-6, as it comes and moved.
  EXPECT_LT(unmoved, 1e-5);
  EXPECT_LT(moved, 1e-5);
}
