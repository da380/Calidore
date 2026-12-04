#include "EquilibriumPotentialTestCommon.hpp"
#include "TestCommon.hpp"

/*
  Gates for the equilibrium state of a rotating body: an applied
  potential, the centrifugal one, in the fluid's level
  (EquilibriumPotential::SetAppliedPotential) and in the loads of the
  reference state (AppliedPotential).

  The model is that of the reference potential's tests, a fluid core by
  its profile under a uniform mantle, on the canned ball with a fluid
  core, rotating at a rate given by m = Omega^2 R / g(R).

  - In two dimensions the centrifugal potential of a rotation about the
    axis out of the plane is a function of the radius alone: the
    rotating disc stays axisymmetric and hydrostatic, and the radial
    equation with the level Phi - Omega^2 r^2 / 2 is a reference for
    the potential, the fluid's mass, the mantle's pressure (its weight
    less the centrifugal force) and the pressure datum.
  - The energy, the residual and the tangent of the potential's problem
    are derivatives of one another with the applied potential there.
  - In three dimensions the level surfaces in the core are oblate, so
    that at one radius the fluid is denser at the equator than on the
    axis; a spherical mantle is not hydrostatic when it rotates, and its
    deviatoric stress grows as Omega^2 (the stress norm as Omega^4);
    the body is in balance as a whole, its axis through its centre.
*/

namespace {

using namespace equilibrium_potential_test;

// The rotation: psi = -Omega^2 s^2 / 2, s the distance from the axis
// (the third in 3-D, out of the plane in 2-D), as the library's
// centrifugal potential with the amplitude Omega / 2 about that axis.
struct Rotation {
  int dim;
  real_t Omega;
  CentrifugalPotential value;
  CentrifugalPotentialGradient gradient;
  Rotation(int dim_, real_t Omega2)
      : dim(dim_), Omega(std::sqrt(Omega2)), value(dim_, Omega),
        gradient(dim_, Omega) {
    Vector w(dim == 2 ? 1 : 3);
    w = 0.0;
    w(w.Size() - 1) = 0.5 * Omega;
    value.SetAmplitudes(w);
    gradient.SetAmplitudes(w);
  }
};

struct RotatingBody {
  int dim;
  Mesh parent;
  Array<int> body_attr{2}, complement_attr{1, 3}, core{1};
  SubMesh body, complement;
  H1_FECollection fec, fec_p;
  FiniteElementSpace fes_zeta, fes_u, fes_c, fes_p;
  Radial still;  // the model at rest: the profile is its
  TabulatedProfile profile;
  real_t Omega2;
  Rotation rotation;
  PWConstCoefficient rho_ball;
  ConstantCoefficient rho_body{kRhoM};
  std::unique_ptr<EquilibriumPotential> potential;
  std::unique_ptr<SparseMatrix> E;
  ReferenceLoad load;

  static Mesh Load(int dim, int refinements) {
    Mesh mesh(CoreMeshFile(dim).c_str(), 1, 1);
    for (int l = 0; l < refinements; l++) {
      mesh.UniformRefinement();
    }
    return mesh;
  }

  // m = Omega^2 R / g(R) of the model at rest.
  RotatingBody(int dim_, real_t m, int refinements = 0)
      : dim(dim_),
        parent(Load(dim_, refinements)),
        body(SubMesh::CreateFromDomain(parent, body_attr)),
        complement(SubMesh::CreateFromDomain(parent, complement_attr)),
        fec(2, dim_),
        fec_p(1, dim_),
        fes_zeta(&parent, &fec),
        fes_u(&body, &fec, dim_),
        fes_c(&complement, &fec, dim_),
        fes_p(&body, &fec_p),
        still(Model(dim_)),
        profile(ModelProfile(still)),
        Omega2(m * still.Gravity(2 * still.n) / kR),
        rotation(dim_, Omega2),
        rho_ball(MantleDensity()) {
    potential = std::make_unique<EquilibriumPotential>(
        fes_zeta, rho_ball, std::vector<ProfileRegion>{{core, &profile}}, kG,
        DtNDegree(dim));
    if (m != 0.0) {
      potential->SetAppliedPotential(rotation.value);
    }
    Vector start(1);
    start = 2.0;
    potential->SetStartFromDensities(start);
    EXPECT_TRUE(potential->Solve());
    E = NewRadialContinuation(fes_u, fes_c, core, kRc, kR,
                              OuterRadius(dim));
    AppliedPotential applied{&rotation.value, &rotation.gradient, &rho_body};
    load = AssembleReferenceLoad(fes_u, fes_c, *E, potential->Potential(), kG,
                                 {{core, &profile}}, nullptr,
                                 m != 0.0 ? &applied : nullptr);
  }

  // int T0 : grad w + L[w] outside the rigid motions, over the load.
  real_t Imbalance(ReferenceEquilibriumStress& stress) {
    LinearForm internal(&fes_u);
    internal.AddDomainIntegrator(
        new DomainLFDeformationGradientIntegrator(stress));
    internal.Assemble();
    Vector r(internal);
    r += load.load;
    r.Add(stress.Data()(0), load.unit_pressure[0]);
    std::vector<Vector> basis;
    for (int k = 0; k < (dim == 2 ? 3 : 6); k++) {
      VectorFunctionCoefficient mode(dim, RigidMode(dim, k));
      GridFunction field(&fes_u);
      field.ProjectCoefficient(mode);
      Vector b(field);
      for (const auto& other : basis) {
        b.Add(-(b * other), other);
      }
      b /= b.Norml2();
      basis.push_back(b);
    }
    for (const auto& b : basis) {
      r.Add(-(r * b), b);
    }
    return r.Norml2() / load.load.Norml2();
  }
};

}  // namespace

TEST(RotatingReferenceState, DiscAgainstTheRadialEquation) {
  const real_t m = 0.1;
  RotatingBody s(2, m);
  // The radial equation with the level Phi - Omega^2 r^2 / 2 in the
  // core's density.
  Radial model{2,
               [&](real_t r, real_t phi) {
                 return s.profile.Density(phi - 0.5 * s.Omega2 * r * r);
               },
               kRhoM};
  model.Solve(s.still.phi[0]);

  EXPECT_LT(PotentialError(s.potential->Potential(), model), 1e-4);
  const auto& region = s.potential->Report().regions[0];
  EXPECT_TRUE(s.potential->Report().filled);
  EXPECT_NEAR(region.mass / model.CoreMass(), 1.0, 1e-4);
  // The fluid is given by level, and with the centrifugal potential
  // taken as zero on the axis the level is lower at every point off it:
  // the same profile gives a heavier core than at rest. That is the
  // convention's doing (a constant added to the applied potential moves
  // every level), not the rotation's: the mass is a result of the
  // closure, and a comparison of a body at rest and rotating wants the
  // fluid's mass, or its inventory, held.
  EXPECT_GT(model.CoreMass(), s.still.CoreMass() * 1.005);
  // The levels reported are the geopotential's.
  EXPECT_NEAR(region.highest_level,
              model.Potential(kRc) - 0.5 * s.Omega2 * kRc * kRc, 5e-2);

  ReferenceEquilibriumStress stress(s.fes_u, s.fes_p, s.load);
  EXPECT_LT(s.Imbalance(stress), 1e-6);
  EXPECT_LT(std::abs(stress.Fluxes()(0)),
            1e-9 * stress.DatumHessian()(0, 0) *
                std::abs(stress.OptimalData()(0)));

  // The mantle's pressure: its weight less the centrifugal force,
  // p(r) = int_r^R rho (g - Omega^2 r') dr'.
  auto pressure = [&](real_t r) {
    const int top = 2 * model.n;
    real_t p = 0.0;
    for (int i = top; i > model.n; i--) {
      const real_t a = model.Node(i - 1), b = model.Node(i);
      if (b <= r) {
        break;
      }
      const real_t lo = std::max(a, r);
      const real_t ga = model.Gravity(i - 1), gb = model.Gravity(i);
      const real_t glo = ga + (gb - ga) * (lo - a) / (b - a);
      p += kRhoM * 0.5 * (glo + gb) * (b - lo);
    }
    return p - 0.5 * kRhoM * s.Omega2 * (kR * kR - r * r);
  };
  FunctionCoefficient hydrostatic(
      [&](const Vector& x) { return pressure(x.Norml2()); });
  ConstantCoefficient zero(0.0);
  GridFunction p_exact(&s.fes_p);
  p_exact.ProjectCoefficient(hydrostatic);
  EXPECT_LT(stress.Pressure().ComputeL2Error(hydrostatic) /
                p_exact.ComputeL2Error(zero),
            2e-3);
  // The fluid's pressure at the wall, at its level there.
  const real_t wall_level = model.Potential(kRc) - 0.5 * s.Omega2 * kRc * kRc;
  EXPECT_NEAR((s.profile.Pressure0(wall_level) + stress.OptimalData()(0)) /
                  pressure(kRc),
              1.0, 1e-4);
  // And it is not the pressure of the disc at rest.
  EXPECT_GT(std::abs(pressure(kRc) / (pressure(kRc) +
                                      0.5 * kRhoM * s.Omega2 *
                                          (kR * kR - kRc * kRc)) -
                     1.0),
            1e-2);
}

TEST(RotatingReferenceState, DerivativesWithTheAppliedPotential) {
  RotatingBody s(3, 0.1);
  auto rho = MantleDensity();
  EquilibriumPotential problem(s.fes_zeta, rho, {{s.core, &s.profile}}, kG,
                             DtNDegree(3));
  problem.SetAppliedPotential(s.rotation.value);
  FunctionCoefficient away([&](const Vector& x) {
    return s.still.Potential(x.Norml2()) +
           0.05 * std::cos(3.0 * x(0) + 0.4) * std::exp(-x.Norml2()) +
           0.02 * x(1);
  });
  problem.SetStart(away);
  FunctionCoefficient wf(
      [](const Vector& x) { return std::exp(0.7 * x(0) + 0.3 * x(1)); });
  FunctionCoefficient vf([](const Vector& x) {
    return 1.0 + 0.5 * x(0) + std::cos(x(0) - 2.0 * x(1) + 0.3);
  });
  GridFunction z0(&s.fes_zeta), w(&s.fes_zeta), v(&s.fes_zeta),
      z(&s.fes_zeta);
  z0 = problem.Potential();
  w.ProjectCoefficient(wf);
  v.ProjectCoefficient(vf);
  Vector r, rp, rm, jv;
  problem.Residual(r, false);
  problem.TangentMult(v, jv);
  // The residual's pairing with this direction is small against the
  // energy at this state (0.02 against 38), so that the energy's
  // difference is lost to rounding below a step of 1e-3 (3e-7 at 1e-4,
  // 9e-7 at 1e-5); at 1e-3 its own remainder is 2e-6. The tangent's
  // check has no such loss.
  const real_t rw = r * w, wjv = w * jv, eps = 1e-3;
  add(z0, eps, w, z);
  problem.SetStart(z);
  const real_t ep = problem.Energy();
  add(z0, -eps, w, z);
  problem.SetStart(z);
  const real_t em = problem.Energy();
  add(z0, eps, v, z);
  problem.SetStart(z);
  problem.Residual(rp, false);
  add(z0, -eps, v, z);
  problem.SetStart(z);
  problem.Residual(rm, false);
  rp -= rm;
  EXPECT_NEAR((ep - em) / (2 * eps) / rw, 1.0, 1e-5);
  EXPECT_NEAR((rp * w) / (2 * eps) / wjv, 1.0, 1e-5);
}

TEST(RotatingReferenceState, BallIsOblateAndNotHydrostatic) {
  real_t norm[3];
  const real_t rates[3] = {0.0, 0.1, 0.2};
  for (int k = 0; k < 3; k++) {
    RotatingBody s(3, rates[k]);
    ReferenceEquilibriumStress stress(s.fes_u, s.fes_p, s.load);
    norm[k] = stress.StressNorm();
    EXPECT_LT(s.Imbalance(stress), 1e-6);
    EXPECT_LT(stress.RigidLoad().Normlinf(), 1e-3 * s.load.load.Norml2());
    if (k == 1) {
      // The fluid at one radius, on the axis and at the equator.
      DenseMatrix points(3, 2);
      points = 0.0;
      points(2, 0) = 0.4;
      points(0, 1) = 0.4;
      Array<int> elements;
      Array<IntegrationPoint> ips;
      ASSERT_EQ(LocatePoints(s.parent, points, elements, ips), 2);
      real_t density[2];
      for (int i = 0; i < 2; i++) {
        auto* T = s.parent.GetElementTransformation(elements[i]);
        T->SetIntPoint(&ips[i]);
        const real_t level =
            s.potential->Potential().GetValue(*T, ips[i]) +
            s.rotation.value.Eval(*T, ips[i]);
        density[i] = s.profile.Density(level);
      }
      EXPECT_GT(density[1], density[0] * (1.0 + 1e-3));
    }
  }
  // The deviator is the rotation's, of the first order in Omega^2: the
  // norm less the discretisation's grows as its square.
  EXPECT_GT(norm[1], 10.0 * norm[0]);
  EXPECT_NEAR((norm[2] - norm[0]) / (norm[1] - norm[0]), 4.0, 0.8);
}
