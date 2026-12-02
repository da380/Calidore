#include <numbers>

#include "MixedProblemTestCommon.hpp"
#include "TestCommon.hpp"

/*
  Tests of the coupled water load (SetWaterLoad: the condensed water
  system with frozen shoreline) on the canned two-layer meshes, all-ocean
  (C0 = 1) with a small water density.

  1. Monolithic == fixed point: the pyslfp-style iteration — assumed sea
     level -> water load -> solve -> new sea level, with the uniform term
     from mass conservation — on a fresh problem converges to the
     monolithic solution (displacement, potential, uniform term). The
     central gate: the two routes share nothing but the physics.
  2. The spectral identity: with T the measured tau/g amplitude response
     per unit surface mass (one plain solve), the monolithic degree-2
     amplitude satisfies s = -T sigma / (1 + rho_w T) to solver accuracy.
  3. Mass conservation: int sigma_total dS = 0 at the solution, by
     construction of the border - the discrete certificate.
  4. The uniform term: inert for a zero-mean load (Phi_g ~ 0), active for
     a load with mean, with (3) still holding.
  5. Solver-type invariance: SchurCG and BlockMINRES agree through the
     Sherman-Morrison wrap.
*/

namespace {

using namespace self_grav_test;

constexpr double kRhoW = 0.02;

// Degree-2, zero-mean surface pattern (the zonal 3c^2 - 1).
double Degree2(const Vector& x) {
  const double r = x.Norml2();
  const double c = x[2] / r;
  return 3.0 * c * c - 1.0;
}

double G0(int dim) {
  MFEM_VERIFY(dim == 3, "the water load is 3-D only");
  return 4.0 * std::numbers::pi * kG * kRho / 3.0;
}

// The iterated water load of the fixed-point instrument:
// sigma_w = -w (u.grad Phi0 + phi) + w c, evaluated from stored copies
// of the last solution's body fields.
class IteredWaterLoad : public Coefficient {
 public:
  IteredWaterLoad(Coefficient& w, VectorCoefficient& grad_phi0)
      : w_(&w), grad_phi0_(&grad_phi0) {}

  void Update(const GridFunction& u, const GridFunction& phi_body,
              double uniform) {
    u_ = std::make_unique<GridFunction>(u);
    phi_ = std::make_unique<GridFunction>(phi_body);
    c_ = uniform;
  }

  double Eval(ElementTransformation& T, const IntegrationPoint& ip) override {
    if (!u_) {
      return 0.0;
    }
    Vector uv, g;
    u_->GetVectorValue(T, ip, uv);
    grad_phi0_->Eval(g, T, ip);
    const double tau = (uv * g) + phi_->GetValue(T, ip);
    return w_->Eval(T, ip) * (c_ - tau);
  }

 private:
  Coefficient* w_;
  VectorCoefficient* grad_phi0_;
  std::unique_ptr<GridFunction> u_, phi_;
  double c_ = 0.0;
};

struct Case {
  std::unique_ptr<Mesh> parent;
  std::unique_ptr<SubMesh> body;
  std::unique_ptr<H1_FECollection> fec;
  std::unique_ptr<FiniteElementSpace> fes_u, fes_phi;
  ConstantCoefficient kappa{kKappa}, mu{kMu}, rho{kRho};
  std::unique_ptr<IsotropicElasticRheology> rheology;
  Array<int> surface;
  double w0;  // rho_w / g on the unit surface
  std::unique_ptr<ConstantCoefficient> w;

  explicit Case(int dim, int order) {
    parent = std::make_unique<Mesh>(MeshFile(dim).c_str(), 1, 1);
    body = std::make_unique<SubMesh>(
        SubMesh::CreateFromDomain(*parent, BodyMarker(*parent)));
    fec = std::make_unique<H1_FECollection>(order, dim);
    fes_u = std::make_unique<FiniteElementSpace>(body.get(), fec.get(), dim);
    fes_phi = std::make_unique<FiniteElementSpace>(parent.get(), fec.get());
    rheology = std::make_unique<IsotropicElasticRheology>(dim, kappa, mu);
    surface = SurfaceMarker(*body);
    w0 = kRhoW / G0(dim);
    w = std::make_unique<ConstantCoefficient>(w0);
  }

  std::unique_ptr<LinearQuasiStaticMixedSelfGravitatingProblem> Problem() {
    auto p = std::make_unique<LinearQuasiStaticMixedSelfGravitatingProblem>(
        fes_u.get(), fes_phi.get(), *rheology, rho, kG, kDtNDegree);
    p->SetRelTol(1e-12);
    return p;
  }

  VectorFunctionCoefficient GradPhi0(int dim) {
    const double g0 = G0(dim);
    return VectorFunctionCoefficient(dim, [g0](const Vector& x, Vector& v) {
      v = x;
      v *= g0;
    });
  }

  // int f dS over the body surface.
  double SurfaceIntegral(Coefficient& f) {
    H1_FECollection sfec(fes_u->GetMaxElementOrder(),
                         body->Dimension());
    FiniteElementSpace sfes(body.get(), &sfec);
    LinearForm lf(&sfes);
    lf.AddBoundaryIntegrator(new BoundaryLFIntegrator(f), surface);
    lf.Assemble();
    return lf.Sum();
  }
};

// Amplitude of the Degree2 pattern in a surface field of `sea`.
double PatternAmplitude(SeaLevelOperator& sea) {
  FunctionCoefficient pat(Degree2);
  GridFunction p(&sea.SurfaceSpace());
  p.ProjectCoefficient(pat);
  GridFunctionCoefficient fc(&sea.SeaLevelChangeField());
  GridFunctionCoefficient pc(&p);
  ProductCoefficient fp(fc, pc), pp(pc, pc);
  return sea.SurfaceIntegral(fp) / sea.SurfaceIntegral(pp);
}

using Param = std::tuple<int, int>;

class SeaLevelCouplingTest : public testing::TestWithParam<Param> {};

TEST_P(SeaLevelCouplingTest, MonolithicMatchesFixedPoint) {
  const auto [dim, order] = GetParam();
  Case c(dim, order);
  auto grad_phi0 = c.GradPhi0(dim);
  FunctionCoefficient sigma_data(Degree2);

  // Monolithic.
  auto p = c.Problem();
  p->SetWaterLoad(*c.w, sigma_data, c.surface);
  p->AssembleForce(0.0);
  ASSERT_TRUE(p->Solve());
  const double phi_g = p->UniformPotentialTerm();

  // Fixed point on a fresh problem: load sigma_data + the iterated
  // water load; uniform from mass conservation each pass.
  auto q = c.Problem();
  IteredWaterLoad water(*c.w, grad_phi0);
  q->SetSurfaceLoad(sigma_data, c.surface);
  q->SetSurfaceLoad(water, c.surface);
  const double m = [&] {
    ConstantCoefficient one(1.0);
    ProductCoefficient wone(*c.w, one);
    return c.SurfaceIntegral(wone);
  }();
  const double Sd = c.SurfaceIntegral(sigma_data);
  double uniform = 0.0;
  for (int it = 0; it < 20; it++) {
    q->AssembleForce(0.0);
    ASSERT_TRUE(q->Solve());
    // c = (int w tau dS - int sigma_data dS) / m with tau from the
    // current state.
    VectorGridFunctionCoefficient uc(&q->Displacement());
    InnerProductCoefficient ug(uc, grad_phi0);
    GridFunctionCoefficient pc(
        const_cast<GridFunction*>(&q->PotentialOnBody()));
    SumCoefficient tau(ug, pc);
    ProductCoefficient wtau(*c.w, tau);
    uniform = (c.SurfaceIntegral(wtau) - Sd) / m;
    water.Update(q->Displacement(), q->PotentialOnBody(), uniform);
  }
  // The two routes differ by the operator's normal-projected q_g
  // against the instrument's full grad Phi0 in the water load — a
  // curved-geometry discretisation difference, not an algebra one.
  EXPECT_NEAR(uniform, phi_g,
              2e-4 * std::max(1.0, std::abs(phi_g)));
  GridFunction du(p->Displacement());
  du -= q->Displacement();
  EXPECT_LT(L2Norm(du), 1e-3 * (L2Norm(p->Displacement()) + 1e-30));
}

TEST_P(SeaLevelCouplingTest, SpectralIdentityAndMass) {
  const auto [dim, order] = GetParam();
  Case c(dim, order);
  auto grad_phi0 = c.GradPhi0(dim);
  FunctionCoefficient sigma_data(Degree2);

  // T: tau/g amplitude per unit degree-2 surface mass (plain solve).
  auto pt = c.Problem();
  pt->SetSurfaceLoad(sigma_data, c.surface);
  pt->AssembleForce(0.0);
  ASSERT_TRUE(pt->Solve());
  SeaLevelOperator sea_t(*c.fes_u, c.surface);
  sea_t.SeaLevelChangeFrom(pt->Displacement(), grad_phi0,
                           pt->Potential(), 0.0);
  const double T = -PatternAmplitude(sea_t);  // tau/g amplitude per sigma

  // Monolithic degree-2 amplitude.
  auto p = c.Problem();
  p->SetWaterLoad(*c.w, sigma_data, c.surface);
  p->AssembleForce(0.0);
  ASSERT_TRUE(p->Solve());
  SeaLevelOperator sea(*c.fes_u, c.surface);
  sea.SeaLevelChangeFrom(p->Displacement(), grad_phi0, p->Potential(),
                         p->UniformPotentialTerm());
  const double s = PatternAmplitude(sea);
  // s = -T sigma_hat / (1 + rho_w T), sigma_hat = 1, to the
  // geometry-grade difference of the q_g-projected operator route
  // against the full-gradient load route (the exact-identity gate is
  // MonolithicMatchesFixedPoint).
  // Measured route differences: 1.2e-6 at 2-D order 2, ~1e-4 at 2-D
  // order 1, ~1.1e-3 on the coarse faceted 3-D order-1 surface.
  EXPECT_NEAR(s, -T / (1.0 + kRhoW * T), 2e-3 * std::abs(T));
  // Zero-mean load, all ocean: the uniform term carries only the
  // pattern's quadrature-level mean on the curved boundary.
  EXPECT_LT(std::abs(p->UniformPotentialTerm()), 2e-3);

  // Mass conservation of the total load at the solution.
  VectorGridFunctionCoefficient uc(&p->Displacement());
  InnerProductCoefficient ug(uc, grad_phi0);
  GridFunctionCoefficient pc(
      const_cast<GridFunction*>(&p->PotentialOnBody()));
  SumCoefficient tau(ug, pc);
  ProductCoefficient wtau(*c.w, tau);
  const double total = c.SurfaceIntegral(sigma_data) -
                       c.SurfaceIntegral(wtau) +
                       p->UniformPotentialTerm() * [&] {
                         ConstantCoefficient one(1.0);
                         ProductCoefficient wone(*c.w, one);
                         return c.SurfaceIntegral(wone);
                       }();
  // The certificate re-integrates w tau through its own quadrature
  // route; the assembled identity is exact, this one is route-grade
  // (measured: ~1e-5 at 3-D order 1, ~2e-5 at order 2, where the
  // curved-surface quadrature mix dominates).
  EXPECT_LT(std::abs(total), 5e-5);
}

TEST_P(SeaLevelCouplingTest, UniformTermActivatesWithMeanLoad) {
  const auto [dim, order] = GetParam();
  Case c(dim, order);
  auto grad_phi0 = c.GradPhi0(dim);
  // A load with a mean: constant + degree 2.
  FunctionCoefficient sigma_data(
      [](const Vector& x) { return 0.5 + Degree2(x); });

  auto p = c.Problem();
  p->SetWaterLoad(*c.w, sigma_data, c.surface);
  p->AssembleForce(0.0);
  ASSERT_TRUE(p->Solve());
  EXPECT_GT(std::abs(p->UniformPotentialTerm()), 1e-3);

  VectorGridFunctionCoefficient uc(&p->Displacement());
  InnerProductCoefficient ug(uc, grad_phi0);
  GridFunctionCoefficient pc(
      const_cast<GridFunction*>(&p->PotentialOnBody()));
  SumCoefficient tau(ug, pc);
  ProductCoefficient wtau(*c.w, tau);
  ConstantCoefficient one(1.0);
  ProductCoefficient wone(*c.w, one);
  const double total = c.SurfaceIntegral(sigma_data) -
                       c.SurfaceIntegral(wtau) +
                       p->UniformPotentialTerm() * c.SurfaceIntegral(wone);
  // Route-grade re-integration (measured ~2e-5 absolute at 3-D order
  // 2, the curved-surface quadrature mix; order 1 is finer here).
  EXPECT_LT(std::abs(total),
            5e-6 * std::max(1.0, std::abs(c.SurfaceIntegral(sigma_data))));
}

TEST_P(SeaLevelCouplingTest, SolverTypesAgree) {
  const auto [dim, order] = GetParam();
  if (order > 1) {
    GTEST_SKIP() << "the solver axis is covered at order 1";
  }
  Case c(dim, order);
  FunctionCoefficient sigma_data(Degree2);
  auto a = c.Problem();
  a->SetWaterLoad(*c.w, sigma_data, c.surface);
  a->SetSolverType(
      LinearQuasiStaticMixedSelfGravitatingProblem::SolverType::SchurCG);
  a->AssembleForce(0.0);
  ASSERT_TRUE(a->Solve());
  auto b = c.Problem();
  b->SetWaterLoad(*c.w, sigma_data, c.surface);
  b->SetSolverType(
      LinearQuasiStaticMixedSelfGravitatingProblem::SolverType::BlockMINRES);
  b->AssembleForce(0.0);
  ASSERT_TRUE(b->Solve());
  EXPECT_NEAR(a->UniformPotentialTerm(), b->UniformPotentialTerm(), 1e-9);
  GridFunction d(a->Displacement());
  d -= b->Displacement();
  EXPECT_LT(L2Norm(d), 1e-8 * (L2Norm(a->Displacement()) + 1e-30));
}

// A land case: the ocean is the southern half (C0 = indicator), the
// shoreline cutting through boundary elements as coefficient data. No
// closed form; the gate is monolithic == fixed point, land included.
TEST(SeaLevelCouplingLand, MonolithicMatchesFixedPoint) {
  Case c(3, 1);
  auto grad_phi0 = c.GradPhi0(3);
  FunctionCoefficient sigma_data(Degree2);
  const double w0 = c.w0;
  FunctionCoefficient w_land(
      [w0](const Vector& x) { return x[2] < 0.0 ? w0 : 0.0; });

  auto p = c.Problem();
  p->SetWaterLoad(w_land, sigma_data, c.surface);
  p->AssembleForce(0.0);
  ASSERT_TRUE(p->Solve());
  const double phi_g = p->UniformPotentialTerm();

  auto q = c.Problem();
  IteredWaterLoad water(w_land, grad_phi0);
  q->SetSurfaceLoad(sigma_data, c.surface);
  q->SetSurfaceLoad(water, c.surface);
  ConstantCoefficient one(1.0);
  ProductCoefficient wone(w_land, one);
  const double m = c.SurfaceIntegral(wone);
  const double Sd = c.SurfaceIntegral(sigma_data);
  double uniform = 0.0;
  for (int it = 0; it < 20; it++) {
    q->AssembleForce(0.0);
    ASSERT_TRUE(q->Solve());
    VectorGridFunctionCoefficient uc(&q->Displacement());
    InnerProductCoefficient ug(uc, grad_phi0);
    GridFunctionCoefficient pc(
        const_cast<GridFunction*>(&q->PotentialOnBody()));
    SumCoefficient tau(ug, pc);
    ProductCoefficient wtau(w_land, tau);
    uniform = (c.SurfaceIntegral(wtau) - Sd) / m;
    water.Update(q->Displacement(), q->PotentialOnBody(), uniform);
  }
  EXPECT_NEAR(uniform, phi_g, 2e-4 * std::max(1.0, std::abs(phi_g)));
  GridFunction du(p->Displacement());
  du -= q->Displacement();
  EXPECT_LT(L2Norm(du), 1e-3 * (L2Norm(p->Displacement()) + 1e-30));
  // With land the uniform term is genuinely active.
  EXPECT_GT(std::abs(phi_g), 1e-4);
}

// The water load over a Dahlen fluid core: the same monolithic ==
// fixed-point gate on the three-layer model (solid inner core, fluid
// outer core, mantle). The instrument pairs with the class's own
// background gravity, as the operator does; the water boundary blocks,
// the border and the S-M solves must all compose with the fluid-region
// machinery (paper Appendix A: fluid regions leave the form unchanged).
TEST(SeaLevelCouplingFluid, MonolithicMatchesFixedPoint) {
  const int dim = 3, order = 1;
  Mesh parent(ThreeLayerMeshFile(dim).c_str(), 1, 1);
  Array<int> attrs({1, 3});
  SubMesh solid(SubMesh::CreateFromDomain(parent, attrs));
  H1_FECollection fec(order, dim);
  FiniteElementSpace fes_u(&solid, &fec, dim), fes_phi(&parent, &fec);
  ConstantCoefficient kappa(kKappa), mu(kMu);
  FunctionCoefficient rho_s(SolidDensity), rho_f(FluidDensity);
  IsotropicElasticRheology rheology(dim, kappa, mu);
  std::vector<FluidRegion> fluids;
  fluids.push_back(OuterCore(solid, rho_f));
  const Array<int> surface = SurfaceMarker(solid);
  FunctionCoefficient sigma_data(Degree2);
  ConstantCoefficient w(0.05);
  Array<int> inner_core({1});

  auto make = [&] {
    auto p = std::make_unique<LinearQuasiStaticMixedSelfGravitatingProblem>(
        &fes_u, &fes_phi, rheology, rho_s, kG, kDtNDegree, nullptr, fluids);
    p->AddRegionRotations(inner_core);
    p->SetRelTol(1e-12);
    return p;
  };
  auto surface_int = [&](Coefficient& f) {
    H1_FECollection sfec(order, dim);
    FiniteElementSpace sfes(&solid, &sfec);
    LinearForm lf(&sfes);
    lf.AddBoundaryIntegrator(new BoundaryLFIntegrator(f),
                             const_cast<Array<int>&>(surface));
    lf.Assemble();
    return lf.Sum();
  };

  auto p = make();
  p->SetWaterLoad(w, sigma_data, surface);
  p->AssembleForce(0.0);
  ASSERT_TRUE(p->Solve());
  const double phi_g = p->UniformPotentialTerm();

  auto q = make();
  IteredWaterLoad water(w, q->BackgroundGravity());
  q->SetSurfaceLoad(sigma_data, surface);
  q->SetSurfaceLoad(water, surface);
  ConstantCoefficient one(1.0);
  ProductCoefficient wone(w, one);
  const double m = surface_int(wone);
  const double Sd = surface_int(sigma_data);
  double uniform = 0.0;
  for (int it = 0; it < 20; it++) {
    q->AssembleForce(0.0);
    ASSERT_TRUE(q->Solve());
    VectorGridFunctionCoefficient uc(&q->Displacement());
    InnerProductCoefficient ug(uc, q->BackgroundGravity());
    GridFunctionCoefficient pc(
        const_cast<GridFunction*>(&q->PotentialOnBody()));
    SumCoefficient tau(ug, pc);
    ProductCoefficient wtau(w, tau);
    uniform = (surface_int(wtau) - Sd) / m;
    water.Update(q->Displacement(), q->PotentialOnBody(), uniform);
  }
  // Route-grade agreement (the operator's normal-projected q_g against
  // the instrument's full gradient), at the 3-D order-1 faceted-sphere
  // grade of the measured route-grade hierarchy (o1 ~1e-4, o2 ~2e-6, 3-D o1
  // faceted ~1e-3).
  EXPECT_NEAR(uniform, phi_g, 2e-3 * std::max(1.0, std::abs(phi_g)));
  GridFunction du(p->Displacement());
  du -= q->Displacement();
  EXPECT_LT(L2Norm(du), 2e-3 * (L2Norm(p->Displacement()) + 1e-30));
}

INSTANTIATE_TEST_SUITE_P(SeaLevelCoupling, SeaLevelCouplingTest,
                         testing::Values(Param{3, 1}, Param{3, 2}));


// The water border COMPOSED with the level border (and the rotation
// border: all three on one bordered system), on the three-layer model —
// a fluid SHELL, so the closure carries two walls. No new coupling is
// derived: the engine's joint elimination carries the water-core
// interaction through the operator, and the checks are (a) Phi_g — a
// degree-0 observable — shifts finitely when the border closes the
// fluid's degree-0 freedom, mirroring the omega_3 story, and (b) the
// monolithic route agrees with the elimination on the full three-border
// system, fields and scalars alike.
TEST(SeaLevelCouplingFluid, LevelBorderComposesWithWaterAndRotation) {
  const int dim = 3, order = 1;
  Mesh parent(ThreeLayerMeshFile(dim).c_str(), 1, 1);
  Array<int> attrs({1, 3});
  SubMesh solid(SubMesh::CreateFromDomain(parent, attrs));
  H1_FECollection fec(order, dim);
  FiniteElementSpace fes_u(&solid, &fec, dim), fes_phi(&parent, &fec);
  ConstantCoefficient kappa(kKappa), mu(kMu), kappa_f(kKappa);
  FunctionCoefficient rho_s(SolidDensity), rho_f(FluidDensity);
  IsotropicElasticRheology rheology(dim, kappa, mu);
  std::vector<FluidRegion> fluids;
  fluids.push_back(OuterCore(solid, rho_f));
  fluids.back().bulk_modulus = &kappa_f;
  const Array<int> surface = SurfaceMarker(solid);
  FunctionCoefficient sigma_data(Degree2);
  ConstantCoefficient w(0.05);
  Array<int> inner_core({1});
  Vector moments(3);
  moments[0] = 1.5262;
  moments[1] = 1.5262;
  moments[2] = 1.5312;

  auto run = [&](int levels, bool rotate, bool monolithic) {
    auto p = std::make_unique<LinearQuasiStaticMixedSelfGravitatingProblem>(
        &fes_u, &fes_phi, rheology, rho_s, kG, kDtNDegree, nullptr, fluids);
    p->AddRegionRotations(inner_core);
    p->SetSolverType(
        LinearQuasiStaticMixedSelfGravitatingProblem::SolverType::
            BlockMINRES);
    p->SetRelTol(1e-12);
    if (levels > 0) {
      p->SetLevelBorder(levels);
    }
    if (rotate) {
      p->SetRotation(0.1, moments);
    }
    if (monolithic) {
      p->SetMonolithicBorder();
    }
    p->SetWaterLoad(w, sigma_data, surface);
    p->AssembleForce(0.0);
    EXPECT_TRUE(p->Solve());
    return p;
  };

  // (a) Phi_g reads degree 0: the border closes that freedom, so the
  // water constant shifts finitely from the naked reduction's.
  auto p0 = run(0, false, false);
  auto p1 = run(12, false, false);
  const double g0 = p0->UniformPotentialTerm();
  const double g1 = p1->UniformPotentialTerm();
  ASSERT_GT(std::abs(g0), 1e-14);
  const double shift = std::abs(g1 - g0) / std::abs(g0);
  std::cout << "Phi_g: naked " << g0 << ", bordered " << g1
            << " (relative shift " << shift << ")\n";
  EXPECT_GT(shift, 1e-4);
  EXPECT_LT(shift, 10.0);

  // (b) All three borders, both routes.
  auto pe = run(12, true, false);
  auto pm = run(12, true, true);
  {
    GridFunction d(pe->Displacement());
    d -= pm->Displacement();
    EXPECT_LT(d.Norml2() / pe->Displacement().Norml2(), 1e-7);
  }
  EXPECT_NEAR(pm->UniformPotentialTerm(), pe->UniformPotentialTerm(),
              1e-7 * std::abs(pe->UniformPotentialTerm()));
  Vector dw(pm->AngularVelocity());
  dw -= pe->AngularVelocity();
  EXPECT_LT(dw.Norml2() / pe->AngularVelocity().Norml2(), 1e-7);
}

}  // namespace
