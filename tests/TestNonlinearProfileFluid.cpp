#include "EquilibriumPotentialTestCommon.hpp"
#include "NonlinearTestCommon.hpp"
#include "RadialNonlinearReference.hpp"
#include "TestCommon.hpp"

/*
  Gates for the nonlinear class with a fluid region given by its
  pressure profile (QuasiStaticSelfGravitatingProblem::SetProfileFluid;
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

  The thin ocean (SetOcean; note IV, (4.8)), in three dimensions:
  - the residual with the water's row is the derivative of the energy,
    and the tangent, the linear class's water load at the state's ocean
    function with its border, the derivative of the residual, at a
    state whose shoreline is not the reference's;
  - light water on the body, with no other load: the sea surface's
    rise and the area the water covers against the hypsometry's scalar
    equation, solved by hand, the shoreline moving far;
  - under an ice cap whose mass is the ocean's lost: the water's mass
    is kept; the state is that of the same body with no ocean under
    the ice and the water's change given as a load, the change read
    from the state by the test; and with the borders eliminated the
    state is the same.
  Ice as a thin layer that may float (SetIce):
  - grounded ice on land given to the ocean is the surface load it was;
    ice added where it floats, in the state or in the reference too,
    changes nothing;
  - light water and an ice sheet over a sloping floor, part of it
    afloat: the sea level and the grounding line against the
    hypsometry's equation with the flotation criterion, in closed form;
  - the derivatives with a grounding line as well as a shoreline.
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

  // With `other`, that law in the mantle in place of the body's.
  std::unique_ptr<QuasiStaticSelfGravitatingProblem> Problem(
      Coefficient* sigma = nullptr, MaterialLaw* other = nullptr) {
    auto p = std::make_unique<QuasiStaticSelfGravitatingProblem>(
        &fes_u, &fes_zeta, &fes_c, *E, other ? *other : law, rho, kG,
        DtNDegree(dim));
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
  // What the reference leaves of the displacement's rows before it is
  // taken off: the mesh's error, against the stress's term.
  std::cout << "the reference's imbalance " << p->ReferenceImbalance() << "\n";
  EXPECT_GT(p->ReferenceImbalance(), 0.0);
  // The residual there is rounding, not zero (the solid class's is zero
  // exactly), and so are the corrections: an absolute tolerance says
  // when to stop.
  p->Options().abs_tol = 1e-12;
  ASSERT_TRUE(p->Solve());
  EXPECT_EQ(p->Iterations(), 1);
  EXPECT_LT(p->Displacement().Normlinf(), 1e-10);
  EXPECT_LT(std::abs(p->LevelShifts()(0)), 1e-10);
}

// A reference that is no equilibrium: the fluid's pressure datum off by
// a tenth of the pressure at the wall, so that the fluid presses on the
// wall with more than the solid's stress there answers. The class takes
// the reference's rows off the residual, and such a reference is still
// a solution without load; ReferenceImbalance() is where it shows.
TEST(NonlinearProfileFluid, AWrongDatumShowsInTheImbalance) {
  CoreBody b(2, 2);
  const real_t balanced = b.Problem()->ReferenceImbalance();
  const real_t wall = b.reference.ShellPressure(kRc);
  b.profile.SetDatum(b.profile.Datum() + 0.1 * wall);
  auto p = b.Problem();
  Vector r_u, r_zeta, r_gamma;
  p->Residual(r_u, r_zeta, r_gamma);
  EXPECT_LT(r_u.Normlinf(), 1e-11);
  const real_t off = p->ReferenceImbalance();
  std::cout << "the reference's imbalance " << balanced
            << ", with the datum off by a tenth of the wall's pressure ("
            << wall << ") " << off << "\n";
  EXPECT_GT(off, 20.0 * balanced);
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

// A mantle whose law has a part with no energy (SkewedLaw): the
// displacement's block of the tangent is not symmetric, the potential's,
// the coupling and the fluid's border as they were. The tangent with its
// border is the derivative of the residual either way round; the solve
// comes to a state whose residual vanishes and that keeps the fluid's
// mass, the same with the fields eliminated and with the border.
TEST(NonlinearProfileFluid, ALawWithoutAnEnergy) {
  const int dim = 2;
  CoreBody b(dim, 2);
  nonlinear_test::SkewedLaw law(b.law, 1.5);
  FunctionCoefficient sigma([](const Vector& x) {
    return 0.03 * (1.0 + 0.5 * Degree2Load(x));
  });
  auto p = b.Problem(&sigma, &law);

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
  // The derivative, along one direction, of the residual paired with
  // another.
  auto derivative = [&](const GridFunction& du, const GridFunction& dz,
                        real_t dgamma, const GridFunction& with_u,
                        const GridFunction& with_z, real_t with_gamma) {
    auto at = [&](real_t step) {
      set(step, du, dz, dgamma);
      Vector a_u, a_zeta, a_gamma;
      p->Residual(a_u, a_zeta, a_gamma);
      return a_u * with_u + a_zeta * with_z + a_gamma(0) * with_gamma;
    };
    return (8.0 * (at(h) - at(-h)) - (at(2.0 * h) - at(-2.0 * h))) /
           (12.0 * h);
  };
  set(0.0, v, chi, v_gamma);
  auto& tangent = p->Tangent();
  // (first) K (second), with the border.
  auto form = [&](const GridFunction& first_u, const GridFunction& first_z,
                  real_t first_gamma, const GridFunction& second_u,
                  const GridFunction& second_z, real_t second_gamma) {
    Vector k_u, k_zeta;
    tangent.ApplyBlockOperator(second_u, second_z, k_u, k_zeta);
    k_u.Add(second_gamma, tangent.ProfileFluidColumnU(0));
    k_zeta.Add(second_gamma, tangent.ProfileFluidColumnZeta(0));
    const real_t k_gamma = tangent.ProfileFluidColumnU(0) * second_u +
                           tangent.ProfileFluidColumnZeta(0) * second_z +
                           tangent.ProfileFluidBlock()(0, 0) * second_gamma;
    return k_u * first_u + k_zeta * first_z + k_gamma * first_gamma;
  };
  const real_t vKw = form(v, chi, v_gamma, w, psi, w_gamma);
  const real_t wKv = form(w, psi, w_gamma, v, chi, v_gamma);
  const real_t dr = derivative(w, psi, w_gamma, v, chi, v_gamma);
  const real_t dr_transposed = derivative(v, chi, v_gamma, w, psi, w_gamma);
  std::cout << "a law without an energy: v K w " << vKw << " against " << dr
            << ", w K v " << wKv << " against " << dr_transposed << "\n";
  EXPECT_NEAR(dr, vKw, 1e-6 * std::abs(vKw));
  EXPECT_NEAR(dr_transposed, wKv, 1e-6 * std::abs(wKv));
  // The displacement's block is where the symmetry is lost.
  GridFunction no_z(&b.fes_zeta);
  no_z = 0.0;
  const real_t block = form(v, no_z, 0.0, w, no_z, 0.0);
  const real_t block_transposed = form(w, no_z, 0.0, v, no_z, 0.0);
  EXPECT_GT(std::abs(block_transposed - block), 1e-3 * std::abs(block));
  EXPECT_NEAR(wKv - vKw, block_transposed - block,
              1e-9 * std::abs(block));
  // And the differences see it.
  EXPECT_NEAR(dr_transposed - dr, wKv - vKw, 1e-2 * std::abs(wKv - vKw));

  // The solve, by both eliminations. The residual's rows of the
  // displacement are measured against the tangent on the state found,
  // and off the rigid motions: the linear solves remove those from the
  // load, and what the state's residual has along them (the net force
  // and torque the discrete body is left with) no iteration reduces.
  Vector load_u, load_zeta, load_gamma;
  b.Problem(&sigma, &law)->Residual(load_u, load_zeta, load_gamma);
  std::vector<Vector> rigid;
  for (int k = 0; k < 3; k++) {
    VectorFunctionCoefficient motion(dim, [k](const Vector& x, Vector& m) {
      m(0) = k == 0 ? 1.0 : (k == 1 ? 0.0 : -x(1));
      m(1) = k == 0 ? 0.0 : (k == 1 ? 1.0 : x(0));
    });
    GridFunction field(&b.fes_u);
    field.ProjectCoefficient(motion);
    Vector n(field);
    for (const auto& before : rigid) {
      n.Add(-(before * n), before);
    }
    n /= n.Norml2();
    rigid.push_back(n);
  }
  auto off_rigid = [&](const Vector& r) {
    Vector left(r);
    for (const auto& n : rigid) {
      left.Add(-(n * r), n);
    }
    return left.Normlinf();
  };
  real_t shifts[2];
  Vector states[2];
  for (const bool border : {false, true}) {
    auto q = b.Problem(&sigma, &law);
    q->Options().refresh_contraction = 0.0;
    q->Options().eliminate_fluid_border = border;
    ASSERT_TRUE(q->Solve());
    Vector r_u, r_zeta, r_gamma;
    q->Residual(r_u, r_zeta, r_gamma);
    Vector size_u, size_zeta;
    q->Tangent().ApplyBlockOperator(q->Displacement(), no_z, size_u, size_zeta);
    std::cout << (border ? "  the border eliminated: " : "  the fields: ")
              << q->Iterations() << " iterations; the residual left, u "
              << r_u.Normlinf() / size_u.Normlinf() << " (off the rigid motions "
              << off_rigid(r_u) / size_u.Normlinf() << "), zeta "
              << r_zeta.Normlinf() / load_zeta.Normlinf()
              << ", the mass over the mass "
              << r_gamma(0) / q->FluidMasses()(0) << "\n";
    EXPECT_LT(off_rigid(r_u), 1e-8 * size_u.Normlinf());
    EXPECT_LT(r_zeta.Normlinf(), 1e-8 * load_zeta.Normlinf());
    EXPECT_LT(std::abs(r_gamma(0)), 1e-10 * q->FluidMasses()(0));
    states[border] = q->Displacement();
    shifts[border] = q->LevelShifts()(0);
  }
  EXPECT_LT(RelDiff(states[1], states[0]), 1e-8);
  EXPECT_NEAR(shifts[1] / shifts[0], 1.0, 1e-8);
  // The part without an energy is seen.
  auto with_energy = b.Problem(&sigma);
  with_energy->Options().refresh_contraction = 0.0;
  ASSERT_TRUE(with_energy->Solve());
  {
    Vector r_u, r_zeta, r_gamma, size_u, size_zeta;
    with_energy->Residual(r_u, r_zeta, r_gamma);
    with_energy->Tangent().ApplyBlockOperator(with_energy->Displacement(),
                                              no_z, size_u, size_zeta);
    std::cout << "  the law with an energy: " << with_energy->Iterations()
              << " iterations; the residual left, u "
              << r_u.Normlinf() / size_u.Normlinf() << " (off the rigid motions "
              << off_rigid(r_u) / size_u.Normlinf() << ")\n";
  }
  EXPECT_GT(RelDiff(states[0], with_energy->Displacement()), 1e-2);
}

// Backtracking (NewtonOptions::backtracking), on the norm of the
// residual with each kind of row weighted by the size of its unknown.
// A surface taken off the body, ten times the other tests' load: the
// whole first correction from the reference goes to where the next
// linear solve fails; half of it does not, and the iteration converges
// with the rest of its corrections whole. At the other tests' load the
// option changes nothing, and the residual a search read serves the next
// iteration.
TEST(NonlinearProfileFluid, BacktrackingReachesALoadWholeStepsDoNot) {
  const int dim = 2;
  CoreBody b(dim, 2);
  auto solve = [&](real_t amplitude, int halvings) {
    FunctionCoefficient sigma([amplitude](const Vector& x) {
      return amplitude * (1.0 + 0.5 * Degree2Load(x));
    });
    auto p = b.Problem(&sigma);
    p->Options().refresh_contraction = 0.0;
    p->Options().backtracking = halvings;
    const bool solved = p->Solve();
    return std::make_pair(std::move(p), solved);
  };
  auto [whole, whole_solved] = solve(-0.2, 0);
  auto [searched, solved] = solve(-0.2, 8);
  EXPECT_FALSE(whole_solved);
  ASSERT_TRUE(solved);
  const auto& lengths = searched->StepLengths();
  ASSERT_EQ(lengths.size(), searched->Corrections().size());
  EXPECT_LT(lengths.front(), 1.0);
  EXPECT_EQ(lengths.back(), 1.0);
  Vector r_u, r_zeta, r_gamma;
  searched->Residual(r_u, r_zeta, r_gamma);
  std::cout << "backtracking: " << searched->Iterations()
            << " iterations, the first correction taken by " << lengths.front()
            << "; the largest displacement "
            << searched->Displacement().Normlinf() << ", the shift "
            << searched->LevelShifts()(0) << "; the mass's row over the mass "
            << r_gamma(0) / searched->FluidMasses()(0)
            << "; whole corrections: " << whole->Iterations()
            << " taken before the solve failed\n";
  EXPECT_LT(std::abs(r_gamma(0)), 1e-10 * searched->FluidMasses()(0));
  EXPECT_LE(searched->Iterations(), 10);

  auto [plain, plain_solved] = solve(0.02, 0);
  auto [same, same_solved] = solve(0.02, 8);
  ASSERT_TRUE(plain_solved && same_solved);
  for (const auto length : same->StepLengths()) {
    EXPECT_EQ(length, 1.0);
  }
  EXPECT_EQ(same->Iterations(), plain->Iterations());
  EXPECT_LT(RelDiff(same->Displacement(), plain->Displacement()), 1e-9);
  EXPECT_NEAR(same->LevelShifts()(0) / plain->LevelShifts()(0), 1.0, 1e-9);
}

// MINRES is for a symmetric system: with a stiffness that is not, the
// linear class refuses it.
TEST(NonlinearProfileFluidDeathTest, MinresIsRefusedWithoutSymmetry) {
  const int dim = 2;
  CoreBody b(dim, 2);
  IdentityDiffeomorphism identity(dim);
  ReferentialElasticRheology rheology(dim, b.Xi, b.T0, identity, false);
  GridFunctionCoefficient zeta0(&b.potential->Potential());
  ConstantCoefficient sigma(1e-3);
  LinearQuasiStaticReferentialSelfGravitatingProblem linear(
      &b.fes_u, &b.fes_zeta, rheology, b.rho, kG, DtNDegree(dim), &zeta0);
  linear.SetProfileFluid(b.fes_c, *b.E, {ProfileRegion{b.core, &b.profile}});
  linear.SetSurfaceLoad(sigma, b.surface);
  linear.SetBlockGMRES(false);
  linear.AssembleForce(0.0);
  EXPECT_DEATH(linear.Solve(), "MINRES");
}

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

namespace {

// The gravity at the model's surface.
real_t SurfaceGravity(const CoreBody& b) { return b.model.q.back() / (kR * kR); }

// The depth of the sea floor below the reference's sea level: a slope
// from the south (deep) to the north (land), with a part in longitude.
real_t Depth(const Vector& x) {
  const real_t r = x.Norml2();
  return 0.03 * (-x[2] / r + 0.3 * x[0] * x[1] / (r * r));
}

}  // namespace

// The water's change of mass per unit area, read from a state by the
// test: rho_w [(b + s)_+ - b_+], s = (the sea level's change - the
// potential's change at the surface) / g, on the body's boundary.
class WaterChange : public Coefficient {
 public:
  WaterChange(const GridFunction& change, real_t sea, real_t g, real_t rho_w)
      : change_(change), sea_(sea), g_(g), rho_w_(rho_w) {}
  real_t Eval(ElementTransformation& T, const IntegrationPoint& ip) override {
    MFEM_VERIFY(T.mesh == change_.FESpace()->GetMesh(),
                "WaterChange: on the body's mesh.");
    Vector x(3);
    T.SetIntPoint(&ip);
    T.Transform(ip, x);
    const real_t b = Depth(x);
    const real_t s = (sea_ - change_.GetValue(T, ip)) / g_;
    T.SetIntPoint(&ip);
    return rho_w_ * (std::max(b + s, real_t(0)) - std::max(b, real_t(0)));
  }

 private:
  const GridFunction& change_;
  real_t sea_, g_, rho_w_;
};

// The integral of a coefficient over the body's outer surface.
real_t SurfaceIntegral(CoreBody& b, Coefficient& c) {
  real_t sum = 0.0;
  for (int be = 0; be < b.body.GetNBE(); be++) {
    if (!b.surface[b.body.GetBdrAttribute(be) - 1]) {
      continue;
    }
    auto* T = b.body.GetBdrElementTransformation(be);
    const IntegrationRule& rule = IntRules.Get(T->GetGeometryType(), 12);
    for (int q = 0; q < rule.GetNPoints(); q++) {
      const IntegrationPoint& ip = rule.IntPoint(q);
      T->SetIntPoint(&ip);
      const real_t value = c.Eval(*T, ip);
      T->SetIntPoint(&ip);
      sum += ip.weight * T->Weight() * value;
    }
  }
  return sum;
}

// Light water and no other load: the potential hardly changes, and the
// sea surface's rise s solves the hypsometry's equation,
//   rho_w int [(b + s)_+ - b_+] dA = the mass added,
// which for a depth -B cos(colatitude) on the unit sphere is in closed
// form: the water lies south of mu = s / B, and
//   int (b + s)_+ dA = 2 pi [ s (c + 1) - B (c^2 - 1) / 2 ],  c = s / B.
TEST(ThinOcean, LightWaterFollowsTheHypsometry) {
  const int dim = 3;
  const real_t slope = 0.03, rise = 0.01, rho_w = 1e-6;
  auto held = [slope](real_t s) {
    const real_t c = s / slope;
    return 2.0 * M_PI * (s * (c + 1.0) - 0.5 * slope * (c * c - 1.0));
  };
  const real_t added = rho_w * (held(rise) - held(0.0));
  const real_t wet = 2.0 * M_PI * (rise / slope + 1.0);
  std::vector<real_t> errors;
  for (int order : {1, 2}) {
    CoreBody b(dim, order);
    const real_t g = SurfaceGravity(b);
    FunctionCoefficient depth([slope](const Vector& x) {
      return -slope * x[2] / x.Norml2();
    });
    ConstantCoefficient gravity(g);
    auto p = b.Problem();
    p->SetOcean(depth, gravity, rho_w, b.surface, false, added);
    p->Options().eliminate_fluid_border = true;
    // The body hardly moves (1e-9), and its corrections stop at the
    // rounding of a residual of terms of order one.
    p->Options().abs_tol = 1e-13;
    const real_t before = p->OceanArea();
    ASSERT_TRUE(p->Solve());
    const real_t found = p->SeaLevel() / g;
    Vector r_u, r_zeta, r_gamma;
    p->Residual(r_u, r_zeta, r_gamma);
    std::cout << "order " << order << ": the sea surface rises by " << found
              << " (the hypsometry's " << rise << ", " << found / rise - 1.0
              << "); the ocean's area " << before << " -> " << p->OceanArea()
              << " (" << 2.0 * M_PI << " -> " << wet << "); "
              << p->Iterations()
              << " iterations; the water's residual over the mass added "
              << p->SeaResidual() / added << "\n";
    errors.push_back(std::abs(found / rise - 1.0));
    EXPECT_LT(std::abs(p->SeaResidual()), 1e-9 * added);
    EXPECT_NEAR(p->OceanArea(), wet, 1e-3 * wet);
  }
  // Measured 1.0e-5 and 2.5e-5: the mesh's surface and the rule's
  // sampling of the shoreline. (With water a hundred times heavier,
  // 1.6e-4 at both orders: its own pull.)
  EXPECT_LT(errors[0], 2e-4);
  EXPECT_LT(errors[1], 2e-4);
}

// Under an ice cap in the north whose mass is the ocean's lost (a
// quarter of the water there is), with a sea floor that slopes: the
// shoreline moves far.
TEST(ThinOcean, TheWaterIsALoadAndItsMassIsKept) {
  const int dim = 3;
  const real_t rho_w = 0.4;
  FunctionCoefficient ice([](const Vector& x) {
    return 0.012 * std::exp(-8.0 * (1.0 - x[2] / x.Norml2()));
  });
  FunctionCoefficient depth(Depth);

  // With the borders eliminated and not, the same state. (To 1e-8: with
  // the tangent kept the corrections fall by a constant factor and what
  // is left is of the last one's size, so these ask for a tolerance
  // below the default.)
  {
    CoreBody b(dim, 1);
    ConstantCoefficient gravity(SurfaceGravity(b));
    auto bordered = b.Problem(&ice);
    bordered->SetOcean(depth, gravity, rho_w, b.surface);
    bordered->Options().rel_tol = 1e-10;
    ASSERT_TRUE(bordered->Solve());
    auto eliminated = b.Problem(&ice);
    eliminated->SetOcean(depth, gravity, rho_w, b.surface);
    eliminated->Options().eliminate_fluid_border = true;
    eliminated->Options().rel_tol = 1e-10;
    ASSERT_TRUE(eliminated->Solve());
    // And by Newton's method proper, the tangent made at every state:
    // the semismooth method on the shoreline.
    auto newton = b.Problem(&ice);
    newton->SetOcean(depth, gravity, rho_w, b.surface);
    newton->Options().eliminate_fluid_border = true;
    newton->Options().refresh_contraction = 0.0;
    newton->Options().rel_tol = 1e-10;
    ASSERT_TRUE(newton->Solve());
    const real_t du =
        RelDiff(eliminated->Displacement(), bordered->Displacement());
    const real_t ds = eliminated->SeaLevel() / bordered->SeaLevel() - 1.0;
    // Compared by the sea level and the potential at the particles,
    // which a rigid motion of the whole does not change: the two
    // displacements differ by one of second order (4e-7), each tangent
    // removing the rigid motions as it has them; the potential feels
    // it through the mesh alone (2e-8).
    const real_t dn = newton->SeaLevel() / bordered->SeaLevel() - 1.0;
    const real_t dnz = RelDiff(newton->Potential(), bordered->Potential()) *
                       bordered->Potential().Norml2() /
                       [&] {
                         GridFunction change(bordered->Potential());
                         change -= bordered->ReferencePotential();
                         return change.Norml2();
                       }();
    std::cout << "the borders eliminated against not: displacement " << du
              << ", the sea level " << ds << "; " << bordered->Iterations()
              << " and " << eliminated->Iterations()
              << " iterations; Newton's method proper: " << newton->Iterations()
              << " iterations, the sea level " << dn << ", the potential's change "
              << dnz << "\n";
    EXPECT_LT(du, 1e-8);
    EXPECT_LT(std::abs(ds), 1e-8);
    EXPECT_LT(std::abs(dn), 1e-8);
    EXPECT_LT(dnz, 1e-6);
    EXPECT_LT(newton->Iterations(), bordered->Iterations());
  }

  CoreBody b(dim, 2);
  const real_t g = SurfaceGravity(b);
  ConstantCoefficient gravity(g);
  auto p = b.Problem(&ice);
  p->SetOcean(depth, gravity, rho_w, b.surface);
  p->Options().eliminate_fluid_border = true;
  p->Options().rel_tol = 1e-10;
  const real_t before = p->OceanArea();
  ASSERT_TRUE(p->Solve());
  Vector r_u, r_zeta, r_gamma;
  p->Residual(r_u, r_zeta, r_gamma);
  const real_t ice_mass = SurfaceIntegral(b, ice);
  const auto& corrections = p->Corrections();

  // The water's change, read from the state by the test.
  FiniteElementSpace fes_zb(&b.body, &b.fec);
  GridFunction change(p->Potential()), change_body(&fes_zb);
  change -= p->ReferencePotential();
  SubMesh::Transfer(change, change_body);
  WaterChange water(change_body, p->SeaLevel(), g, rho_w);
  const real_t water_mass = SurfaceIntegral(b, water);

  // The same body with no ocean, under the ice and the water's change.
  SumCoefficient load(ice, water);
  auto dry = b.Problem(&load);
  dry->Options().eliminate_fluid_border = true;
  dry->Options().rel_tol = 1e-10;
  ASSERT_TRUE(dry->Solve());
  GridFunction dry_change(dry->Potential());
  dry_change -= dry->ReferencePotential();
  const real_t du = RelDiff(p->Displacement(), dry->Displacement());
  const real_t dz = RelDiff(change, dry_change);
  std::cout << "the ocean under an ice cap: " << p->Iterations()
            << " iterations, corrections";
  for (const real_t c : corrections) {
    std::cout << " " << c;
  }
  std::cout << "; the sea surface's change over g " << p->SeaLevel() / g
            << "; the ocean's area " << before << " -> " << p->OceanArea()
            << "; the largest displacement " << p->Displacement().Normlinf()
            << "; the water's residual over the ice's mass "
            << p->SeaResidual() / ice_mass << "; the water's change "
            << water_mass << " against the ice's mass " << ice_mass
            << "; against the body with the water as a load: displacement "
            << du << ", potential " << dz << "\n";
  // The water's mass is kept: by the class's row, and by the test's
  // own quadrature of the change.
  EXPECT_LT(std::abs(p->SeaResidual()), 1e-9 * ice_mass);
  EXPECT_NEAR(water_mass, -ice_mass, 2e-3 * ice_mass);
  // The shoreline has moved.
  EXPECT_LT(p->OceanArea(), 0.9 * before);
  // The ocean acts as its change of mass on the surface.
  EXPECT_LT(du, 5e-3);
  EXPECT_LT(dz, 5e-3);
}

// With ice: more in the north than in the south, more now than in the
// reference, so that both have a grounding line and not the same one.
// Ice on land, given to the ocean (SetIce) and not as a load, is the
// load it was; and ice added where it floats, in the state alone or in
// the reference as well, changes nothing: its column is the water's of
// the whole depth. The shelf is an eighth of the cap's mass.
TEST(ThinOcean, FloatingIceHasNoPart) {
  const int dim = 3;
  const real_t rho_w = 0.4;
  CoreBody b(dim, 1);
  ConstantCoefficient gravity(SurfaceGravity(b));
  FunctionCoefficient depth(Depth);
  auto cap = [](const Vector& x) {
    const real_t m = std::max(x[2] / x.Norml2() - 0.3, real_t(0));
    return 0.013 * m * m;
  };
  auto shelf = [](const Vector& x) {
    return x[2] / x.Norml2() < -0.6 ? 0.0005 : 0.0;
  };
  FunctionCoefficient none([](const Vector&) { return 0.0; });
  FunctionCoefficient grounded(cap);
  FunctionCoefficient afloat(shelf);
  FunctionCoefficient both(
      [cap, shelf](const Vector& x) { return cap(x) + shelf(x); });

  auto solve = [&](Coefficient* load, Coefficient* before, Coefficient* now) {
    auto p = b.Problem(load);
    p->SetOcean(depth, gravity, rho_w, b.surface);
    if (now) {
      p->SetIce(*before, *now);
    }
    p->Options().eliminate_fluid_border = true;
    p->Options().refresh_contraction = 0.0;
    EXPECT_TRUE(p->Solve());
    return p;
  };
  auto as_load = solve(&grounded, nullptr, nullptr);
  auto as_ice = solve(nullptr, &none, &grounded);
  auto with_shelf = solve(nullptr, &none, &both);
  auto shelf_before = solve(nullptr, &afloat, &both);

  const real_t cap_mass = SurfaceIntegral(b, grounded);
  const real_t shelf_mass = SurfaceIntegral(b, afloat);
  auto against = [&](QuasiStaticSelfGravitatingProblem& a,
                     QuasiStaticSelfGravitatingProblem& c) {
    GridFunction za(a.Potential()), zc(c.Potential());
    za -= a.ReferencePotential();
    zc -= c.ReferencePotential();
    return std::make_pair(a.SeaLevel() / c.SeaLevel() - 1.0, RelDiff(za, zc));
  };
  const auto load_ice = against(*as_ice, *as_load);
  const auto shelf_none = against(*with_shelf, *as_ice);
  const auto before_none = against(*shelf_before, *as_ice);
  std::cout << "ice on land as ice against as a load: the sea level "
            << load_ice.first << ", the potential " << load_ice.second
            << "; with a floating shelf of " << shelf_mass / cap_mass
            << " of the cap's mass: " << shelf_none.first << ", "
            << shelf_none.second << "; the shelf in the reference too: "
            << before_none.first << ", " << before_none.second
            << "; the ocean's area " << as_ice->OceanArea() << " and "
            << with_shelf->OceanArea() << "\n";
  EXPECT_GT(shelf_mass, 0.1 * cap_mass);
  // The two quadratures of a smooth cap.
  EXPECT_LT(std::abs(load_ice.first), 1e-4);
  EXPECT_LT(load_ice.second, 1e-4);
  // To rounding.
  EXPECT_LT(std::abs(shelf_none.first), 1e-9);
  EXPECT_LT(shelf_none.second, 1e-9);
  EXPECT_LT(std::abs(before_none.first), 1e-9);
  EXPECT_LT(before_none.second, 1e-9);
}

// Light water, and an ice sheet of uniform water-equivalent thickness t
// north of a latitude in the ocean, made of the ocean's water, on the
// floor -B cos(colatitude). The ice floats south of the grounding line
// mu_g = (s - t) / B, where the depth B |mu| + s is its draft; north of
// it the ice is grounded, below the sea level at first and then on
// land. The ice's edge is afloat and has no part. The mass:
//   int_{-1}^{mu_g} (s - B mu) dmu + t (1 - mu_g) = B / 2.
TEST(ThinOcean, AGroundingLineAgainstTheHypsometry) {
  const int dim = 3;
  const real_t slope = 0.03, thickness = 0.003, edge = -0.5, rho_w = 1e-6;
  auto balance = [&](real_t s) {
    const real_t g = (s - thickness) / slope;
    return s * (g + 1.0) - 0.5 * slope * (g * g - 1.0) +
           thickness * (1.0 - g) - 0.5 * slope;
  };
  real_t lo = -0.008, hi = 0.0;
  ASSERT_LT(balance(lo) * balance(hi), 0.0);
  for (int it = 0; it < 200; it++) {
    const real_t mid = 0.5 * (lo + hi);
    (balance(lo) * balance(mid) <= 0.0 ? hi : lo) = mid;
  }
  const real_t fall = 0.5 * (lo + hi);
  const real_t grounding = (fall - thickness) / slope;
  ASSERT_GT(grounding, edge);
  const real_t wet = 2.0 * M_PI * (grounding + 1.0);
  for (int order : {1, 2}) {
    CoreBody b(dim, order);
    const real_t g = SurfaceGravity(b);
    FunctionCoefficient depth([slope](const Vector& x) {
      return -slope * x[2] / x.Norml2();
    });
    ConstantCoefficient gravity(g);
    FunctionCoefficient none([](const Vector&) { return 0.0; });
    FunctionCoefficient ice([&](const Vector& x) {
      return x[2] / x.Norml2() > edge ? rho_w * thickness : 0.0;
    });
    auto p = b.Problem();
    p->SetOcean(depth, gravity, rho_w, b.surface);
    p->SetIce(none, ice);
    p->Options().eliminate_fluid_border = true;
    p->Options().refresh_contraction = 0.0;
    p->Options().abs_tol = 1e-13;
    const real_t before = p->OceanArea();
    ASSERT_TRUE(p->Solve());
    const real_t found = p->SeaLevel() / g;
    std::cout << "order " << order << ": the sea surface falls by " << -found
              << " (the closed form's " << -fall << ", " << found / fall - 1.0
              << "); the water's area " << before << " -> " << p->OceanArea()
              << " (" << 2.0 * M_PI << " -> " << wet
              << ", the grounding line at mu = " << grounding << "); "
              << p->Iterations() << " iterations\n";
    // Measured 2.9e-4 and 5.7e-5 in the level, 2.5e-3 and 1.3e-4 in
    // the area.
    EXPECT_NEAR(found, fall, (order == 1 ? 1e-3 : 2e-4) * std::abs(fall));
    EXPECT_NEAR(p->OceanArea(), wet, (order == 1 ? 5e-3 : 5e-4) * wet);
    EXPECT_LT(std::abs(p->SeaResidual()), 1e-9 * rho_w * thickness);
  }
}

class OceanDerivatives
    : public testing::TestWithParam<std::pair<int, bool>> {};

TEST_P(OceanDerivatives, ResidualAndTangentByDifferences) {
  const int order = GetParam().first;
  const bool with_ice = GetParam().second;
  const int dim = 3;
  CoreBody b(dim, order);
  const real_t g = SurfaceGravity(b);
  FunctionCoefficient sigma([](const Vector& x) {
    return 0.03 * (1.0 + 0.5 * Degree2Load(x));
  });
  FunctionCoefficient depth(Depth);
  ConstantCoefficient gravity(g);
  auto p = b.Problem(&sigma);
  p->SetOcean(depth, gravity, 0.4, b.surface);
  auto sheet = [](const Vector& x) {
    return 0.4 * 0.5 * (1.0 + std::tanh(4.0 * x[2] / x.Norml2()));
  };
  FunctionCoefficient ice_before(
      [sheet](const Vector& x) { return 0.006 * sheet(x); });
  FunctionCoefficient ice_now(
      [sheet](const Vector& x) { return 0.012 * sheet(x); });
  if (with_ice) {
    p->SetIce(ice_before, ice_now);
  }

  VectorFunctionCoefficient u_c(
      dim, [](const Vector& x, Vector& u) { SmoothField(x, u, 0.02, 0.3); });
  VectorFunctionCoefficient v_c(
      dim, [](const Vector& x, Vector& u) { SmoothField(x, u, 1.0, 1.1); });
  VectorFunctionCoefficient w_c(
      dim, [](const Vector& x, Vector& u) { SmoothField(x, u, 1.0, 2.7); });
  // The potential's change moves the sea surface against the solid's by
  // as much as the depth's range.
  FunctionCoefficient z_c([g](const Vector& x) {
    return 0.02 * g * std::sin(1.7 * x[0] + 0.4) * std::cos(1.1 * x[1] - 0.2) *
           std::cos(0.8 * x[2]);
  });
  FunctionCoefficient chi_c([](const Vector& x) {
    return std::cos(1.3 * x[0] - 0.6) * std::sin(0.9 * x[1] + 0.5 + x[2]);
  });
  FunctionCoefficient psi_c([](const Vector& x) {
    return std::sin(0.8 * x[0] + 1.9 * x[1] - 0.7 * x[2]);
  });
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
  const real_t sea0 = 0.004 * g, v_sea = 0.9, w_sea = 1.4;

  auto set = [&](real_t step, const GridFunction& du, const GridFunction& dz,
                 real_t dgamma, real_t dsea) {
    p->Displacement() = u0;
    p->Displacement().Add(step, du);
    p->Potential() = z0;
    p->Potential().Add(step, dz);
    p->LevelShifts()(0) = gamma0 + step * dgamma;
    p->SeaLevel() = sea0 + step * dsea;
  };
  // A small step: the integrands have a kink at the shoreline, and the
  // differences are good where no point of the rule crosses it.
  const real_t h = 2e-6;
  auto derivative = [&](const GridFunction& du, const GridFunction& dz,
                        real_t dgamma, real_t dsea, auto&& value) {
    auto at = [&](real_t step) {
      set(step, du, dz, dgamma, dsea);
      return value();
    };
    return (at(h) - at(-h)) / (2.0 * h);
  };
  GridFunction no_u(&b.fes_u), no_z(&b.fes_zeta);
  no_u = 0.0;
  no_z = 0.0;

  // The shoreline at the state is not the reference's.
  set(0.0, v, chi, v_gamma, v_sea);
  const real_t area = p->OceanArea();
  p->Potential() = p->ReferencePotential();
  p->SeaLevel() = 0.0;
  const real_t area0 = p->OceanArea();
  EXPECT_GT(std::abs(area - area0), 0.03 * area0);

  // The residual is the derivative of the energy.
  set(0.0, v, chi, v_gamma, v_sea);
  Vector r_u, r_zeta, r_gamma;
  p->Residual(r_u, r_zeta, r_gamma);
  const real_t r_sea = p->SeaResidual();
  const real_t pairing =
      r_u * v + r_zeta * chi + r_gamma(0) * v_gamma + r_sea * v_sea;
  const real_t dE = derivative(v, chi, v_gamma, v_sea,
                               [&] { return p->Energy(); });
  EXPECT_NEAR(dE, pairing, 2e-6 * std::abs(pairing));
  const real_t dE_z =
      derivative(no_u, chi, 0.0, 0.0, [&] { return p->Energy(); });
  const real_t dE_s =
      derivative(no_u, no_z, 0.0, v_sea, [&] { return p->Energy(); });
  EXPECT_NEAR(dE_z, r_zeta * chi, 2e-6 * std::abs(r_zeta * chi));
  EXPECT_NEAR(dE_s, r_sea * v_sea, 2e-6 * std::abs(r_sea * v_sea));

  // The tangent, with the fluid's border and the water's, is the
  // derivative of the residual.
  set(0.0, v, chi, v_gamma, v_sea);
  auto& tangent = p->Tangent();
  Vector k_u, k_zeta;
  tangent.ApplyBlockOperator(w, psi, k_u, k_zeta);
  k_u.Add(w_gamma, tangent.ProfileFluidColumnU(0));
  k_zeta.Add(w_gamma, tangent.ProfileFluidColumnZeta(0));
  k_zeta.Add(w_sea, tangent.WaterColumnZeta());
  const real_t k_gamma = tangent.ProfileFluidColumnU(0) * w +
                         tangent.ProfileFluidColumnZeta(0) * psi +
                         tangent.ProfileFluidBlock()(0, 0) * w_gamma;
  const real_t k_sea =
      tangent.WaterColumnZeta() * psi + tangent.WaterBlock() * w_sea;
  const real_t vKw =
      k_u * v + k_zeta * chi + k_gamma * v_gamma + k_sea * v_sea;
  const real_t dr = derivative(w, psi, w_gamma, w_sea, [&] {
    Vector a_u, a_zeta, a_gamma;
    p->Residual(a_u, a_zeta, a_gamma);
    return a_u * v + a_zeta * chi + a_gamma(0) * v_gamma +
           p->SeaResidual() * v_sea;
  });
  EXPECT_NEAR(dr, vKw, 2e-6 * std::abs(vKw));
  // The water's own row; and its part of the potential's, by the sea
  // level alone.
  const real_t d_sea_row = derivative(w, psi, w_gamma, w_sea, [&] {
    Vector a_u, a_zeta, a_gamma;
    p->Residual(a_u, a_zeta, a_gamma);
    return p->SeaResidual();
  });
  EXPECT_NEAR(d_sea_row, k_sea, 2e-6 * std::abs(k_sea));
  const real_t d_column = derivative(no_u, no_z, 0.0, 1.0, [&] {
    Vector a_u, a_zeta, a_gamma;
    p->Residual(a_u, a_zeta, a_gamma);
    return a_zeta * chi;
  });
  const real_t column = tangent.WaterColumnZeta() * chi;
  EXPECT_NEAR(d_column, column, 2e-6 * std::abs(column));
  std::cout << "order " << order << (with_ice ? ", with ice" : "")
            << ": the ocean's area " << area
            << " (the reference's " << area0 << "); dE " << dE << " against "
            << pairing << " (the water's row " << dE_s << " against "
            << r_sea * v_sea << "); v K w " << vKw << " against " << dr
            << "; the water's row " << k_sea << " against " << d_sea_row
            << "; its column " << column << " against " << d_column << "\n";
}

INSTANTIATE_TEST_SUITE_P(Orders, OceanDerivatives,
                         testing::Values(std::make_pair(1, false),
                                         std::make_pair(2, false),
                                         std::make_pair(1, true),
                                         std::make_pair(2, true)));

// The iteration stops on every unknown, not on the displacement alone.
// Light water, which hardly loads the body, is added to an ocean while a
// cap of ice sits on the land. The displacement is the cap's and
// settles in a few iterations of the kept tangent; the sea surface,
// whose rise moves the shoreline, is still settling then. The iteration
// goes on until it has stopped too, and the water's row is then met.
TEST(ThinOcean, TheIterationWaitsForTheSeaLevel) {
  const int dim = 3;
  const real_t slope = 0.03, rise = 0.01, rho_w = 1e-6;
  auto held = [slope](real_t s) {
    const real_t c = s / slope;
    return 2.0 * M_PI * (s * (c + 1.0) - 0.5 * slope * (c * c - 1.0));
  };
  const real_t added = rho_w * (held(rise) - held(0.0));
  CoreBody b(dim, 1);
  ConstantCoefficient gravity(SurfaceGravity(b));
  FunctionCoefficient depth(
      [slope](const Vector& x) { return -slope * x[2] / x.Norml2(); });
  FunctionCoefficient cap([](const Vector& x) {
    const real_t m = std::max(x[2] / x.Norml2() - 0.5, real_t(0));
    return 0.02 * m * m;
  });
  auto make = [&]() {
    auto p = b.Problem(&cap);
    p->SetOcean(depth, gravity, rho_w, b.surface, false, added);
    p->Options().eliminate_fluid_border = true;
    return p;
  };
  auto p = make();
  ASSERT_TRUE(p->Solve());
  Vector r_u, r_zeta, r_gamma;
  p->Residual(r_u, r_zeta, r_gamma);
  Vector none(dim);
  none = 0.0;
  VectorConstantCoefficient zero(none);
  const real_t size = p->Displacement().ComputeL2Error(zero);
  int settled = 0;
  for (const real_t correction : p->Corrections()) {
    if (correction <= p->Options().rel_tol * size) {
      settled++;
    }
  }
  // The same stopped where the displacement alone would have stopped it.
  auto early = make();
  early->Options().max_iterations = p->Iterations() - settled + 1;
  (void)early->Solve();
  early->Residual(r_u, r_zeta, r_gamma);
  std::cout << p->Iterations() << " iterations, of which " << settled
            << " with the displacement's correction within the tolerance; "
            << "the water's row over the mass added "
            << p->SeaResidual() / added << ", and stopped on the displacement "
            << early->SeaResidual() / added << "; the sea surface rises by "
            << p->SeaLevel() / SurfaceGravity(b) << ", and stopped on the "
            << "displacement by " << early->SeaLevel() / SurfaceGravity(b)
            << "\n";
  // The displacement alone would have stopped the iteration earlier, with
  // the water's row less well met.
  EXPECT_GE(settled, 2);
  EXPECT_LT(std::abs(p->SeaResidual()), 1e-8 * added);
  EXPECT_GT(std::abs(early->SeaResidual()), 10.0 * std::abs(p->SeaResidual()));
}

// Ice is given as what is there, in the reference and now, and not as a
// change: a negative mass, for which the energy and its derivative part
// company, is refused where it is read.
TEST(ThinOceanDeathTest, NegativeIceIsRefused) {
  const real_t rho_w = 0.4;
  CoreBody b(3, 1);
  ConstantCoefficient gravity(SurfaceGravity(b));
  FunctionCoefficient depth(Depth);
  ConstantCoefficient none(0.0), less(-1e-3);
  auto p = b.Problem();
  p->SetOcean(depth, gravity, rho_w, b.surface);
  p->SetIce(none, less);
  Vector r_u, r_zeta, r_gamma;
  EXPECT_DEATH(p->Residual(r_u, r_zeta, r_gamma), "not negative");
}
