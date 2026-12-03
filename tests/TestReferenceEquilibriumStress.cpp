#include "ReferencePotentialTestCommon.hpp"
#include "TestCommon.hpp"

/*
  Gates for the equilibrium stress of the solid about a hydrostatic fluid
  region given by profile (ReferenceEquilibriumStress), loaded by the
  discrete loads of the reference state (AssembleReferenceLoad), on the
  canned ball with a fluid core: the model of the reference potential's
  tests, a core of density rho_c (1 - a r^2) by its profile under a
  uniform mantle.

  - The stress balances the loads it was given: int T0 : grad w + L[w]
    vanishes for the discrete w outside the rigid motions.
  - The model is hydrostatic, so the deviator of the stress is a
    discretisation error: small, and smaller on a finer mesh; the Stokes
    pressure is the mantle's hydrostatic pressure.
  - The pressure datum: at the optimal one the flux through the wall
    vanishes, and the core's pressure at the wall is the weight of the
    mantle above it; at another the flux is the norm's derivative and the
    norm exceeds its minimum by the quadratic of the class, checked
    against the norm integrated from the stress itself.
  - A mantle with a lateral variation of density has a deviatoric stress
    no datum removes; the balance holds as before.
  - Without a fluid: a homogeneous ball against its hydrostatic pressure.
*/

namespace {

using namespace reference_potential_test;

// The pressure of the model's mantle, zero at the surface: the integral
// of rho g outward, from the radial integration.
real_t MantlePressure(const Radial& model, real_t r) {
  const int m = 2 * model.n;
  real_t p = 0.0;
  for (int i = m; i > model.n; i--) {
    const real_t a = model.Node(i - 1), b = model.Node(i);
    if (b <= r) {
      break;
    }
    const real_t lo = std::max(a, r);
    // Gravity is smooth in the mantle: linear between the nodes.
    const real_t ga = model.Gravity(i - 1), gb = model.Gravity(i);
    const real_t glo = ga + (gb - ga) * (lo - a) / (b - a);
    p += model.rho_mantle * 0.5 * (glo + gb) * (b - lo);
  }
  return p;
}

struct Earth {
  int dim;
  Mesh parent;
  Array<int> body_attr{2}, complement_attr{1, 3}, core{1};
  SubMesh body, complement;
  H1_FECollection fec, fec_p;
  FiniteElementSpace fes_zeta, fes_u, fes_c, fes_p;
  Radial model;
  TabulatedProfile profile;
  std::unique_ptr<SparseMatrix> E;
  std::unique_ptr<ReferencePotential> potential;
  ReferenceLoad load;

  static Mesh Load(int dim, int refinements) {
    Mesh mesh(CoreMeshFile(dim).c_str(), 1, 1);
    for (int l = 0; l < refinements; l++) {
      mesh.UniformRefinement();
    }
    return mesh;
  }

  Earth(int dim_, Coefficient& rho_solid, int refinements = 0)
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
        model(Model(dim_)),
        profile(ModelProfile(model)) {
    potential = std::make_unique<ReferencePotential>(
        fes_zeta, rho_solid, std::vector<ProfileRegion>{{core, &profile}}, kG,
        DtNDegree(dim));
    Vector start(1);
    start = 2.0;
    potential->SetStartFromDensities(start);
    EXPECT_TRUE(potential->Solve());
    E = NewRadialContinuation(fes_u, fes_c, core, kRc, kR, kB);
    load = AssembleReferenceLoad(fes_u, fes_c, *E, potential->Potential(), kG,
                                 {{core, &profile}});
  }

  // int T0 : grad w + L[w] as a vector, at the stress's data, less its
  // part along the rigid motions' nodal vectors; relative to the load.
  real_t Imbalance(ReferenceEquilibriumStress& stress) {
    LinearForm internal(&fes_u);
    internal.AddDomainIntegrator(
        new DomainLFDeformationGradientIntegrator(stress));
    internal.Assemble();
    Vector r(internal);
    r += load.load;
    r.Add(stress.Data()(0), load.unit_pressure[0]);
    const int modes = dim == 2 ? 3 : 6;
    std::vector<Vector> basis;
    for (int m = 0; m < modes; m++) {
      VectorFunctionCoefficient mode(dim, RigidMode(dim, m));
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

  // ||dev T0|| / ||T0|| in L2 over the body, and int |dev T0|^2 / 2.
  void Deviator(ReferenceEquilibriumStress& stress, real_t& relative,
                real_t& half_square) {
    real_t dev2 = 0.0, all2 = 0.0;
    DenseMatrix T0;
    for (int e = 0; e < body.GetNE(); e++) {
      auto* T = body.GetElementTransformation(e);
      const auto& rule = IntRules.Get(T->GetGeometryType(), 6);
      for (int q = 0; q < rule.GetNPoints(); q++) {
        const auto& ip = rule.IntPoint(q);
        T->SetIntPoint(&ip);
        const real_t w = ip.weight * T->Weight();
        stress.Eval(T0, *T, ip);
        const real_t mean = T0.Trace() / dim;
        real_t d2 = 0.0, a2 = 0.0;
        for (int i = 0; i < dim; i++) {
          for (int k = 0; k < dim; k++) {
            const real_t d = T0(i, k) - (i == k ? mean : 0.0);
            d2 += d * d;
            a2 += T0(i, k) * T0(i, k);
          }
        }
        dev2 += w * d2;
        all2 += w * a2;
      }
    }
    relative = std::sqrt(dev2 / all2);
    half_square = 0.5 * dev2;
  }
};

}  // namespace

class ReferenceStressDim : public testing::TestWithParam<int> {};

TEST_P(ReferenceStressDim, HydrostaticModel) {
  const int dim = GetParam();
  auto rho = MantleDensity();
  Earth s(dim, rho);
  ReferenceEquilibriumStress stress(s.fes_u, s.fes_p, s.load);

  // In balance with its loads.
  EXPECT_LT(s.Imbalance(stress), 1e-6);
  // The net force and torque of the discrete reference are small
  // against the load.
  EXPECT_LT(stress.RigidLoad().Normlinf(), 1e-3 * s.load.load.Norml2());

  // No flux through the wall at the optimal datum.
  ASSERT_EQ(stress.Data().Size(), 1);
  EXPECT_EQ(stress.Data()(0), stress.OptimalData()(0));
  EXPECT_GT(stress.DatumHessian()(0, 0), 0.0);
  EXPECT_LT(std::abs(stress.Fluxes()(0)),
            1e-9 * stress.DatumHessian()(0, 0) *
                std::abs(stress.OptimalData()(0)));
  EXPECT_EQ(stress.StressNorm(), stress.OptimalStressNorm());

  // The core's pressure at the wall is the weight of the mantle.
  const real_t wall = MantlePressure(s.model, kRc);
  const real_t core_at_wall =
      s.profile.Pressure0(s.model.Potential(kRc)) + stress.OptimalData()(0);
  EXPECT_NEAR(core_at_wall / wall, 1.0, dim == 2 ? 2e-3 : 2e-2);

  // The stress is the mantle's hydrostatic pressure: no deviator but the
  // discretisation's, and the Stokes pressure is that pressure.
  real_t deviator, half_square;
  s.Deviator(stress, deviator, half_square);
  EXPECT_LT(deviator, dim == 2 ? 2e-3 : 3e-2);
  // The class's norm is that of e(v), which the discrete flow's
  // divergence (zero only weakly) puts above the deviator's; here, where
  // both are the discretisation's error, by a third.
  EXPECT_LT(half_square, stress.StressNorm());
  EXPECT_GT(half_square, 0.3 * stress.StressNorm());
  FunctionCoefficient hydrostatic(
      [&](const Vector& x) { return MantlePressure(s.model, x.Norml2()); });
  ConstantCoefficient zero(0.0);
  GridFunction p_exact(&s.fes_p);
  p_exact.ProjectCoefficient(hydrostatic);
  EXPECT_LT(stress.Pressure().ComputeL2Error(hydrostatic) /
                p_exact.ComputeL2Error(zero),
            dim == 2 ? 2e-3 : 2e-2);
}

INSTANTIATE_TEST_SUITE_P(Dims, ReferenceStressDim, testing::Values(2, 3));

TEST(ReferenceStress, DeviatorFallsWithTheMesh) {
  auto rho = MantleDensity();
  real_t deviator[2], datum[2];
  for (int refinements = 0; refinements < 2; refinements++) {
    Earth s(2, rho, refinements);
    ReferenceEquilibriumStress stress(s.fes_u, s.fes_p, s.load);
    real_t half_square;
    s.Deviator(stress, deviator[refinements], half_square);
    datum[refinements] =
        (s.profile.Pressure0(s.model.Potential(kRc)) +
         stress.OptimalData()(0)) /
            MantlePressure(s.model, kRc) -
        1.0;
  }
  EXPECT_LT(deviator[1], 0.5 * deviator[0]);
  // The datum is already at the radial integration's own accuracy.
  EXPECT_LT(std::abs(datum[0]), 1e-5);
  EXPECT_LT(std::abs(datum[1]), 1e-5);
}

TEST(ReferenceStress, AGivenDatum) {
  auto rho = MantleDensity();
  Earth s(2, rho);
  ReferenceEquilibriumStress optimal(s.fes_u, s.fes_p, s.load);
  const real_t H = optimal.DatumHessian()(0, 0);
  Vector data(1);
  const real_t delta = 0.3;
  data(0) = optimal.OptimalData()(0) + delta;
  ReferenceEquilibriumStress given(s.fes_u, s.fes_p, s.load, &data);

  EXPECT_EQ(given.Data()(0), data(0));
  EXPECT_NEAR(given.OptimalData()(0), optimal.OptimalData()(0),
              1e-8 * std::abs(data(0)));
  // The flux is the norm's derivative, and the excess its quadratic.
  EXPECT_NEAR(given.Fluxes()(0), H * delta, 1e-7 * H * delta);
  const real_t excess = given.StressNorm() - given.OptimalStressNorm();
  EXPECT_NEAR(excess, 0.5 * H * delta * delta, 1e-7 * H * delta * delta);
  // The norm integrated from the stress itself, and the flux of the
  // Stokes velocity through the wall, out of the core.
  real_t deviator, half_square;
  s.Deviator(given, deviator, half_square);
  EXPECT_NEAR(half_square / given.StressNorm(), 1.0, 1e-4);
  LinearForm flux(&s.fes_u);
  ConstantCoefficient one(1.0);
  Array<int> wall(s.body.bdr_attributes.Max());
  wall = 0;
  wall[0] = 1;
  flux.AddBoundaryIntegrator(new VectorBoundaryFluxLFIntegrator(one), wall);
  flux.Assemble();
  // The body's outward normal on the wall points into the core.
  EXPECT_NEAR(-flux(given.Velocity()) / given.Fluxes()(0), 1.0, 1e-6);
  // The balance holds at any datum.
  EXPECT_LT(s.Imbalance(given), 1e-6);
}

TEST(ReferenceStress, LateralDensityHasADeviator) {
  // A mantle heavier on one side: no hydrostatic state.
  FunctionCoefficient rho([](const Vector& x) {
    const real_t r = x.Norml2();
    return r > kRc && r < kR ? kRhoM * (1.0 + 0.2 * x(0) * x(1) / (r * r))
                             : 0.0;
  });
  auto uniform = MantleDensity();
  Earth s(2, rho), reference(2, uniform);
  ReferenceEquilibriumStress stress(s.fes_u, s.fes_p, s.load);
  ReferenceEquilibriumStress hydrostatic(reference.fes_u, reference.fes_p,
                                         reference.load);
  EXPECT_LT(s.Imbalance(stress), 1e-6);
  EXPECT_LT(std::abs(stress.Fluxes()(0)),
            1e-9 * stress.DatumHessian()(0, 0) *
                std::abs(stress.OptimalData()(0)));
  real_t deviator, half_square, deviator0;
  s.Deviator(stress, deviator, half_square);
  reference.Deviator(hydrostatic, deviator0, half_square);
  EXPECT_GT(deviator, 20.0 * deviator0);
}

TEST(ReferenceStress, HomogeneousBallWithoutFluid) {
  // The disc in its buffer: p = pi G rho^2 (1 - r^2).
  Mesh parent("../data/disc_buffer_2d.msh", 1, 1);
  Array<int> body_attr({1}), buffer_attr({2});
  SubMesh body = SubMesh::CreateFromDomain(parent, body_attr);
  SubMesh buffer = SubMesh::CreateFromDomain(parent, buffer_attr);
  H1_FECollection fec(2, 2), fec_p(1, 2);
  FiniteElementSpace fes_zeta(&parent, &fec), fes_u(&body, &fec, 2),
      fes_b(&buffer, &fec, 2), fes_p(&body, &fec_p);
  Vector lo, hi;
  parent.GetBoundingBox(lo, hi);
  auto E = NewRadialVacuumExtension(fes_u, fes_b, 1.0, hi.Normlinf());
  Vector values(2);
  values = 0.0;
  values(0) = 1.0;
  PWConstCoefficient rho(values);
  ReferencePotential potential(fes_zeta, rho, {}, kG, 16);
  ConstantCoefficient zero(0.0);
  potential.SetStart(zero);
  ASSERT_TRUE(potential.Solve());
  auto load = AssembleReferenceLoad(fes_u, fes_b, *E, potential.Potential(),
                                    kG, {});
  ReferenceEquilibriumStress stress(fes_u, fes_p, load);
  EXPECT_EQ(stress.Data().Size(), 0);
  FunctionCoefficient hydrostatic(
      [](const Vector& x) { return M_PI * kG * (1.0 - x * x); });
  GridFunction p_exact(&fes_p);
  p_exact.ProjectCoefficient(hydrostatic);
  EXPECT_LT(stress.Pressure().ComputeL2Error(hydrostatic) /
                p_exact.ComputeL2Error(zero),
            2e-3);
}
