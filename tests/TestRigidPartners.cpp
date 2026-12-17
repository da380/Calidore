#include <cmath>
#include <iostream>
#include <memory>
#include <numbers>
#include <vector>

#include "GravitatingHistoryTestCommon.hpp"
#include "TestCommon.hpp"

/*
  The potential's part of a rigid motion (the referential class's
  PotentialPartner(), RigidMotionPartner(), SetRigidPartners()).

  A rigid motion of the whole is a null vector of the operator as a pair:
  its displacement on the body, and a part in the potential wherever the
  continuation of the displacement does not move rigidly with the body.
  With the vacuum extension that tapers to nothing at the outer sphere
  that is the buffer; with a fluid core, its cavity too. The part is the
  potential's row of the operator solved for the displacement.

  - On a homogeneous body with the tapered extension: the operator on a
    rigid motion with its part against the operator on the displacement
    alone, and its fall as the mesh is refined.
  - The part against the formula (V - z) . grad Phi, V the extension of
    the rigid field z and Phi the body's potential, known in closed form
    outside a homogeneous body: interpolated at the buffer's nodes.
  - Without a prescribed extension a translation has no part.
  - A solve under a load with the pairs projected (SetRigidPartners())
    and with the displacements alone: the two solutions, the iterations,
    and what making the parts costs; the same on a body with a fluid
    core, through the general class.
  - The general class: a state found with the pairs projected is the
    state found without, and the parts of one tangent start the next's.
  - The general class in three dimensions with a fluid core, a thin
    ocean and ice: the same, with what the pairs cost there.
*/

namespace {

using namespace gravitating_history_test;

constexpr real_t kPlainG = 0.3, kPlainRho = 1.0;
constexpr real_t kPlainKappa = 3.0, kPlainMu = 1.0;
constexpr int kPlainDtN = 8;

real_t PlainPressure(const Vector& x) {
  const real_t factor = x.Size() == 3 ? 2.0 / 3.0 : 1.0;
  return std::max(0.0, factor * std::numbers::pi * kPlainG * kPlainRho *
                           kPlainRho * (1.0 - x * x));
}

// The gradient of the potential of the homogeneous body of unit radius,
// outside it.
void PlainGravity(const Vector& x, Vector& g) {
  const real_t r2 = x * x;
  g = x;
  if (x.Size() == 2) {
    g *= 2.0 * std::numbers::pi * kPlainG * kPlainRho / r2;
  } else {
    g *= 4.0 / 3.0 * std::numbers::pi * kPlainG * kPlainRho /
         (r2 * std::sqrt(r2));
  }
}

// A homogeneous body with its buffer, the linear referential class on
// it about its hydrostatic state, and the tapered vacuum extension.
struct Plain {
  Mesh parent;
  int dim;
  Array<int> body_attr{1}, buffer_attr{2};
  SubMesh body, buffer;
  H1_FECollection fec;
  FiniteElementSpace fes_u, fes_zeta, fes_buffer, fes_buffer_scalar;
  IdentityDiffeomorphism identity;
  ConstantCoefficient rho{kPlainRho}, kappa{kPlainKappa}, mu{kPlainMu};
  FunctionCoefficient p0{PlainPressure};
  IsotropicElasticTensorCoefficient C_seismological;
  BareElasticTensorCoefficient C_bare;
  MatrixFunctionCoefficient S_e;
  ReferentialElasticRheology rheology;
  std::unique_ptr<SparseMatrix> extension;
  Array<int> surface;
  FunctionCoefficient sigma;

  static Mesh Load(int dim, int refinements) {
    Mesh mesh(dim == 2 ? "../data/disc_buffer_2d.msh"
                       : "../data/ball_buffer_coarse_3d.msh",
              1, 1);
    for (int l = 0; l < refinements; l++) {
      mesh.UniformRefinement();
    }
    return mesh;
  }

  Plain(int dim_, int order, int refinements = 0)
      : parent(Load(dim_, refinements)),
        dim(dim_),
        body(SubMesh::CreateFromDomain(parent, body_attr)),
        buffer(SubMesh::CreateFromDomain(parent, buffer_attr)),
        fec(order, dim_),
        fes_u(&body, &fec, dim_),
        fes_zeta(&parent, &fec),
        fes_buffer(&buffer, &fec, dim_),
        fes_buffer_scalar(&buffer, &fec),
        identity(dim_),
        C_seismological(IsotropicElasticTensorCoefficient::FromBulkModulus(
            dim_, kappa, mu)),
        C_bare(dim_, C_seismological, p0),
        S_e(dim_,
            [](const Vector& x, DenseMatrix& S) {
              S.SetSize(x.Size());
              S = 0.0;
              for (int i = 0; i < x.Size(); i++) {
                S(i, i) = -PlainPressure(x);
              }
            }),
        rheology(dim_, C_bare, S_e, identity),
        sigma([](const Vector& x) {
          const real_t c = x[x.Size() - 1] / x.Norml2();
          return 0.01 * (1.0 + 3.0 * c * c + 0.5 * x[0] / x.Norml2());
        }) {
    Vector lo, hi;
    parent.GetBoundingBox(lo, hi);
    extension = NewRadialVacuumExtension(fes_u, fes_buffer, 1.0, hi.Normlinf());
    surface.SetSize(body.bdr_attributes.Max());
    surface = 0;
    surface[body.bdr_attributes.Max() - 1] = 1;
  }

  std::unique_ptr<LinearQuasiStaticReferentialSelfGravitatingProblem> Problem(
      bool with_extension = true) {
    auto p =
        std::make_unique<LinearQuasiStaticReferentialSelfGravitatingProblem>(
            &fes_u, &fes_zeta, rheology, rho, kPlainG, kPlainDtN);
    if (with_extension) {
      p->SetPrescribedVacuumExtension(fes_buffer, *extension);
    }
    p->SetRelTol(1e-11);
    return p;
  }

  // The formula's part of the rigid motion whose displacement on the
  // body is `on_body` and whose field is `rigid`: (V - z) . grad Phi at
  // the buffer's nodes, nothing on the body.
  GridFunction Formula(const Vector& on_body, VectorCoefficient& rigid) {
    GridFunction V(&fes_buffer), z(&fes_buffer);
    extension->Mult(on_body, V);
    z.ProjectCoefficient(rigid);
    V -= z;
    VectorGridFunctionCoefficient off(&V);
    VectorFunctionCoefficient gravity(dim, PlainGravity);
    InnerProductCoefficient product(off, gravity);
    GridFunction on_buffer(&fes_buffer_scalar);
    on_buffer.ProjectCoefficient(product);
    GridFunction on_ball(&fes_zeta);
    on_ball = 0.0;
    SubMesh::Transfer(on_buffer, on_ball);
    return on_ball;
  }
};

real_t L2(const GridFunction& f) {
  ConstantCoefficient zero(0.0);
  return f.ComputeL2Error(zero);
}

}  // namespace

// The operator on a rigid motion: with the displacement alone it is not
// small, with the potential's part it is, and smaller as the mesh is
// refined.
TEST(RigidPartners, ThePairsAreNearNullWhereTheDisplacementsAreNot) {
  for (const int dim : {2, 3}) {
    real_t coarse = 0.0;
    for (int refinements = 0; refinements < (dim == 2 ? 2 : 1); refinements++) {
      Plain b(dim, 2, refinements);
      auto p = b.Problem();
      real_t worst_alone = 0.0, least_alone = 1.0, worst_pair = 0.0;
      for (int j = 0; j < p->NumRigidMotions(); j++) {
        real_t alone, pair;
        p->RigidMotionResidual(j, alone, pair);
        worst_alone = std::max(worst_alone, alone);
        least_alone = std::min(least_alone, alone);
        worst_pair = std::max(worst_pair, pair);
      }
      std::cout << dim << "-D, " << refinements
                << " refinements: the operator on the rigid motions alone "
                << least_alone << " to " << worst_alone
                << ", with their parts in the potential at most " << worst_pair
                << "; " << p->RigidPartnerIterations()
                << " iterations of the potential's solves for "
                << p->NumRigidMotions() << " motions\n";
      EXPECT_EQ(p->NumRigidMotions(), dim == 2 ? 3 : 6);
      EXPECT_LT(worst_pair, 0.1 * worst_alone);
      if (refinements == 0) {
        coarse = worst_pair;
      } else {
        EXPECT_LT(worst_pair, 0.6 * coarse);
      }
    }
  }
}

// The part against the formula (V - z) . grad Phi interpolated at the
// buffer's nodes. For a translation the two agree to the mesh's error
// (which here is of the body's shape: the formula's gravity is the unit
// disc's or ball's, and a refinement does not bring the mesh's nearer
// it). For a rotation the formula gives nothing, the radial extension of
// a rotation being across the gravity; the row's solution is small, and
// falls as the mesh is refined.
TEST(RigidPartners, ThePartIsTheFormulas) {
  for (const int dim : {2, 3}) {
    real_t coarse = 0.0;
    for (int refinements = 0; refinements < (dim == 2 ? 2 : 1); refinements++) {
      Plain b(dim, 2, refinements);
      auto p = b.Problem();
      real_t translations = 0.0, rotations = 0.0, size = 0.0;
      // The rigid fields in the order the class makes them: the
      // translations, then the rotations.
      int j = 0;
      auto check = [&](VectorCoefficient& rigid, bool translation) {
        const GridFunction formula = b.Formula(p->RigidMotion(j), rigid);
        GridFunction part(&b.fes_zeta);
        part = p->RigidMotionPartner(j);
        GridFunction apart(part);
        apart -= formula;
        if (translation) {
          ASSERT_GT(L2(formula), 0.1);
          size = std::max(size, L2(formula));
          translations = std::max(translations, L2(apart) / L2(formula));
        } else {
          EXPECT_LT(L2(formula), 1e-12 * size);
          rotations = std::max(rotations, L2(part) / size);
        }
        j++;
      };
      for (int c = 0; c < dim; c++) {
        Vector e(dim);
        e = 0.0;
        e[c] = 1.0;
        VectorConstantCoefficient translation(e);
        check(translation, true);
      }
      for (int c = (dim == 2 ? 2 : 0); c < 3; c++) {
        MappedRotation rotation(b.identity, c);
        check(rotation, false);
      }
      ASSERT_EQ(j, p->NumRigidMotions());
      std::cout << dim << "-D, " << refinements
                << " refinements: the translations' parts differ from the "
                   "formula's by "
                << translations
                << " at most; the rotations' parts, where the formula gives "
                   "none, are "
                << rotations << " of a translation's\n";
      EXPECT_LT(translations, dim == 2 ? 5e-3 : 2e-2);
      EXPECT_LT(rotations, dim == 2 ? 1e-4 : 1e-2);
      if (refinements == 0) {
        coarse = rotations;
      } else {
        EXPECT_LT(rotations, 0.3 * coarse);
      }
    }
  }
}

// Without a prescribed extension a translation is null by itself.
TEST(RigidPartners, NoPartWithoutATaperedExtension) {
  const int dim = 2;
  Plain b(dim, 2);
  auto p = b.Problem(false);
  auto tapered = b.Problem();
  for (int j = 0; j < dim; j++) {
    const real_t part = p->RigidMotionPartner(j).Normlinf();
    const real_t with_taper = tapered->RigidMotionPartner(j).Normlinf();
    std::cout << "translation " << j << ": the part " << part
              << " without an extension, " << with_taper
              << " with the tapered one\n";
    EXPECT_LT(part, 1e-9 * with_taper);
  }
}

// The tolerance of the parts' solves (SetRigidPartnerTolerance()): a
// looser one takes fewer iterations and gives the parts to about that
// tolerance; set tighter afterwards, the parts are made again from those
// there are.
TEST(RigidPartners, TheToleranceOfTheParts) {
  Plain b(2, 2);
  auto tight = b.Problem();
  auto loose = b.Problem();
  EXPECT_EQ(loose->RigidPartnerTolerance(), 1e-11);
  loose->SetRigidPartnerTolerance(1e-5);
  const auto apart = [&] {
    real_t worst = 0.0;
    for (int j = 0; j < tight->NumRigidMotions(); j++) {
      Vector d(loose->RigidMotionPartner(j));
      d -= tight->RigidMotionPartner(j);
      worst = std::max(worst,
                       d.Norml2() / tight->RigidMotionPartner(0).Norml2());
    }
    return worst;
  };
  const real_t at_loose = apart();
  const int tight_iterations = tight->RigidPartnerIterations();
  const int loose_iterations = loose->RigidPartnerIterations();
  loose->SetRigidPartnerTolerance(1e-11);
  const real_t at_tight = apart();
  const int further = loose->RigidPartnerIterations();
  std::cout << "the parts to 1e-11: " << tight_iterations
            << " iterations; to 1e-5: " << loose_iterations
            << ", apart from the others by " << at_loose
            << " of a translation's; then to 1e-11 from those: " << further
            << " more, apart by " << at_tight << "\n";
  EXPECT_LT(loose_iterations, 0.7 * tight_iterations);
  EXPECT_GT(at_loose, 1e-9);
  EXPECT_LT(at_loose, 1e-3);
  EXPECT_LT(further, tight_iterations);
  EXPECT_LT(at_tight, 1e-8);
}

// A solve under a load with the pairs projected and with the
// displacements alone.
TEST(RigidPartners, TheSolveWithThePairsProjected) {
  for (const int dim : {2, 3}) {
    real_t coarse = 0.0;
    for (int refinements = 0; refinements < (dim == 2 ? 2 : 1); refinements++) {
      Plain b(dim, 2, refinements);
      GridFunction u[2] = {GridFunction(&b.fes_u), GridFunction(&b.fes_u)};
      GridFunction zeta[2] = {GridFunction(&b.fes_zeta),
                              GridFunction(&b.fes_zeta)};
      int iterations[2], partner_iterations = 0;
      for (int k = 0; k < 2; k++) {
        auto p = b.Problem();
        p->SetSurfaceLoad(b.sigma, b.surface);
        p->SetRigidPartners(k == 1);
        p->AssembleForce(0.0);
        ASSERT_TRUE(p->Solve());
        u[k] = p->Displacement();
        zeta[k] = p->Potential();
        iterations[k] = p->LastOuterIterations();
        if (k == 1) {
          partner_iterations = p->RigidPartnerIterations();
          // The displacement has no rigid part, as without the pairs.
          for (int j = 0; j < p->NumRigidMotions(); j++) {
            const Vector& z = p->RigidMotion(j);
            EXPECT_LT(std::abs(z * u[k]), 1e-9 * z.Norml2() * u[k].Norml2());
          }
        }
      }
      GridFunction du(u[1]), dzeta(zeta[1]);
      du -= u[0];
      dzeta -= zeta[0];
      const real_t apart_u = du.Norml2() / u[0].Norml2();
      const real_t apart_zeta = dzeta.Norml2() / zeta[0].Norml2();
      std::cout << dim << "-D, " << refinements
                << " refinements: " << iterations[0]
                << " iterations with the displacements "
                << "projected, " << iterations[1] << " with the pairs (and "
                << partner_iterations
                << " of the potential's solves for the parts); the solutions "
                   "apart by "
                << apart_u << " in the displacement and " << apart_zeta
                << " in the potential\n";
      EXPECT_LT(apart_u, 0.05);
      EXPECT_LT(apart_zeta, 0.05);
      EXPECT_LT(iterations[1], 2 * iterations[0]);
      if (refinements == 0) {
        coarse = apart_u;
      } else {
        EXPECT_LT(apart_u, coarse);
      }
    }
  }
}

// The general class with a fluid core: the tangent's rigid motions with
// their parts, the solve with the pairs projected, and the parts of one
// tangent as the start of the next's.
TEST(RigidPartners, TheGeneralClassWithAFluidCore) {
  const int dim = 2;
  HistoryBody b(dim, 2);
  FunctionCoefficient sigma([](const Vector& x) { return Load(x, 0.03); });
  QuadraticMaterialLaw law(dim, b.C_unrelaxed, &b.T0);
  {
    auto p = b.Problem(law, &sigma);
    auto& tangent = p->Tangent();
    for (int j = 0; j < tangent.NumRigidMotions(); j++) {
      real_t alone, pair;
      tangent.RigidMotionResidual(j, alone, pair);
      std::cout << "the body with a fluid core, rigid motion " << j
                << ": the operator on it alone " << alone << ", with its part "
                << pair << "\n";
      EXPECT_LT(pair, 0.5 * alone);
    }
  }
  GridFunction u[2] = {GridFunction(&b.fes_u), GridFunction(&b.fes_u)};
  real_t shift[2], left[2], along_rigid[2];
  int iterations[2];
  for (int k = 0; k < 2; k++) {
    auto p = b.Problem(law, &sigma);
    p->SetRigidPartners(k == 1);
    // (To the tolerance the comparisons below were made at: the two
    // states are held to 1e-3 of each other's small numbers, and the
    // last tangent's parts start from parts made a correction of 1e-10
    // before.)
    p->Options().rel_tol = 1e-10;
    ASSERT_TRUE(p->Solve());
    u[k] = p->Displacement();
    shift[k] = p->LevelShifts()(0);
    iterations[k] = p->Iterations();
    // What is left of the residual at the state found, and of it along
    // the rigid motions: the linear solves take the vectors they project
    // out of the load, so what the state's residual has along them is
    // never reduced.
    Vector r_u, r_zeta, r_gamma;
    p->Residual(r_u, r_zeta, r_gamma);
    left[k] = r_u.Norml2();
    auto& tangent = p->Tangent();
    along_rigid[k] = 0.0;
    for (int j = 0; j < tangent.NumRigidMotions(); j++) {
      const Vector& z = tangent.RigidMotion(j);
      along_rigid[k] = std::max(along_rigid[k], std::abs(z * r_u) / z.Norml2());
    }
    std::cout << (k ? "the pairs projected: " : "the displacements projected: ")
              << iterations[k] << " iterations; the displacement's residual "
              << "at the state found " << left[k]
              << ", along the rigid motions " << along_rigid[k];
    if (k == 1) {
      std::cout << "; the last tangent's parts took "
                << p->RigidPartnerIterations()
                << " iterations of the potential's solves";
      EXPECT_GT(p->RigidPartnerIterations(), 0);
      // (From the tangent's before: fewer than from nothing, which is
      // some hundred a motion on this body.)
      EXPECT_LT(p->RigidPartnerIterations(), 60 * tangent.NumRigidMotions());
    }
    std::cout << "\n";
  }
  // The pairs are nearer null than the displacements, and less is left.
  EXPECT_LT(left[1], 0.5 * left[0]);
  EXPECT_EQ(iterations[0], iterations[1]);
  EXPECT_LT(RelDiff(u[1], u[0]), 1e-3);
  EXPECT_NEAR(shift[1], shift[0], 1e-3 * std::abs(shift[0]));
  std::cout << "the two states apart by " << RelDiff(u[1], u[0])
            << " in the displacement\n";

  // A law whose tangent is not symmetric (a stage of the power law): the
  // same two solves, the pairs the same vectors on either side of the
  // operator, the coupling being symmetric.
  int skew_iterations[2];
  GridFunction skew[2] = {GridFunction(&b.fes_u), GridFunction(&b.fes_u)};
  for (int k = 0; k < 2; k++) {
    StageLaw stage(b.with_power);
    auto p = b.Problem(stage, &sigma);
    QuadratureFunction start(&p->LawSpace(), b.with_power.NumInternal());
    FillByPlace(start, 5e-3, 0.4);
    stage.SetStart(start);
    stage.SetWeight(0.9);
    p->SetRigidPartners(k == 1);
    ASSERT_TRUE(p->Solve());
    skew[k] = p->Displacement();
    skew_iterations[k] = p->Iterations();
  }
  std::cout << "a stage without symmetry: " << skew_iterations[0] << " and "
            << skew_iterations[1] << " iterations, the states apart by "
            << RelDiff(skew[1], skew[0]) << "\n";
  EXPECT_EQ(skew_iterations[0], skew_iterations[1]);
  EXPECT_LT(RelDiff(skew[1], skew[0]), 1e-5);
}

// The general class with a fluid core, a thin ocean and ice, in three
// dimensions: the water's terms are in the potential's row, and the part
// follows them. The tangent's rigid motions with their parts are nearer
// null than alone, and near null in the fluid's and the water's rows
// (whose unknowns have no part in a rigid motion); and the state found
// with the pairs projected is the state found without to the mesh's
// error, the water's mass and the fluid's kept alike.
//
// What the pairs cost here, which two dimensions did not show: the
// solution's displacement is cleared of rigid motions by taking pairs
// out, and a pair is null to the mesh's error only, so Newton's method
// converges at a rate that error sets (six iterations for four here; at
// order 1 on this mesh, where the rotations are null to 1e-3 with or
// without their parts, ten for four and the states 6e-3 apart). And what
// is left of the residual at the state found, which is along the vectors
// projected, has a part in the potential's row where with the
// displacements projected it is in the displacement's alone.
TEST(RigidPartners, TheGeneralClassWithAnOcean) {
  const int dim = 3;
  HistoryBody b(dim, 2);
  const real_t g = b.model.q.back() / (kR * kR);
  FunctionCoefficient depth([](const Vector& x) {
    const real_t r = x.Norml2();
    return 0.03 * (-x[2] / r + 0.3 * x[0] * x[1] / (r * r));
  });
  ConstantCoefficient gravity(g);
  FunctionCoefficient none([](const Vector&) { return 0.0; });
  FunctionCoefficient cap([](const Vector& x) {
    const real_t m =
        std::max((0.8 * x[2] + 0.6 * x[0]) / x.Norml2() - 0.5, real_t(0));
    return 0.02 * m * m;
  });
  QuadraticMaterialLaw law(dim, b.C_unrelaxed, &b.T0);
  const auto make = [&] {
    auto p = b.Problem(law);
    p->SetOcean(depth, gravity, 0.4, b.surface);
    p->SetIce(none, cap);
    return p;
  };
  // The ice's mass, by the surface's rule of the mesh.
  real_t ice_mass = 0.0;
  for (int be = 0; be < b.body.GetNBE(); be++) {
    if (!b.surface[b.body.GetBdrAttribute(be) - 1]) {
      continue;
    }
    auto* T = b.body.GetBdrElementTransformation(be);
    const IntegrationRule& rule = IntRules.Get(T->GetGeometryType(), 8);
    for (int q = 0; q < rule.GetNPoints(); q++) {
      const IntegrationPoint& ip = rule.IntPoint(q);
      T->SetIntPoint(&ip);
      ice_mass += ip.weight * T->Weight() * cap.Eval(*T, ip);
    }
  }

  // The tangent at the reference, with the fluid's border and the
  // water's (the last). The fluid's row on a pair is measured against
  // the same on a stretch of the body of the motion's size, which is no
  // null vector; the water's, which has no column on the displacement,
  // against the same on a uniform potential of the part's greatest
  // value.
  {
    auto p = make();
    auto& tangent = p->Tangent();
    const int borders = tangent.BorderUnknowns().Size();
    ASSERT_EQ(borders, tangent.ProfileFluidShifts().Size() + 1);
    const int water = borders - 1;
    Vector no_border(borders), no_potential(b.fes_zeta.GetTrueVSize());
    Vector no_displacement(b.fes_u.GetTrueVSize());
    Vector uniform(b.fes_zeta.GetTrueVSize());
    no_border = 0.0;
    no_potential = 0.0;
    no_displacement = 0.0;
    uniform = 1.0;
    GridFunction stretch(&b.fes_u);
    VectorFunctionCoefficient radial(dim,
                                     [](const Vector& x, Vector& v) { v = x; });
    stretch.ProjectCoefficient(radial);
    Vector r_u, r_zeta, on_stretch, on_uniform, on_pair;
    tangent.ApplyBorderedOperator(stretch, no_potential, no_border, r_u, r_zeta,
                                  on_stretch);
    tangent.ApplyBorderedOperator(no_displacement, uniform, no_border, r_u,
                                  r_zeta, on_uniform);
    ASSERT_GT(std::abs(on_uniform(water)), 0.0);
    real_t worst_alone = 0.0, worst_pair = 0.0, worst_fluid = 0.0,
           worst_water = 0.0;
    for (int j = 0; j < tangent.NumRigidMotions(); j++) {
      real_t alone, pair;
      tangent.RigidMotionResidual(j, alone, pair);
      worst_alone = std::max(worst_alone, alone);
      worst_pair = std::max(worst_pair, pair);
      EXPECT_LT(pair, 0.5 * alone) << "rigid motion " << j;
      const Vector& z = tangent.RigidMotion(j);
      const Vector& part = tangent.RigidMotionPartner(j);
      tangent.ApplyBorderedOperator(z, part, no_border, r_u, r_zeta, on_pair);
      for (int k = 0; k < water; k++) {
        ASSERT_GT(std::abs(on_stretch(k)), 0.0);
        worst_fluid = std::max(worst_fluid, std::abs(on_pair(k)) *
                                                stretch.Norml2() /
                                                (std::abs(on_stretch(k)) *
                                                 z.Norml2()));
      }
      worst_water =
          std::max(worst_water, std::abs(on_pair(water)) /
                                    (std::abs(on_uniform(water)) *
                                     part.Normlinf()));
    }
    std::cout << "with a fluid core and an ocean, the tangent on its "
              << tangent.NumRigidMotions() << " rigid motions: alone at most "
              << worst_alone << ", with their parts " << worst_pair
              << "; on the pairs, the fluid's row over the same on a stretch "
              << worst_fluid << ", the water's over the same on a uniform "
                                "potential "
              << worst_water << "; " << tangent.RigidPartnerIterations()
              << " iterations of the potential's solves\n";
    EXPECT_EQ(tangent.NumRigidMotions(), 6);
    EXPECT_LT(worst_pair, 0.1 * worst_alone);
    EXPECT_LT(worst_fluid, 1e-2);
    // (The part on the wet surface, where it should be nothing, is the
    // mesh's error in it: a few hundredths of its greatest value in the
    // buffer here, and most of it at order 1.)
    EXPECT_LT(worst_water, 0.1);
  }

  GridFunction u[2] = {GridFunction(&b.fes_u), GridFunction(&b.fes_u)};
  real_t sea[2], area[2], shift[2], left_u[2], left_zeta[2];
  int iterations[2];
  for (int k = 0; k < 2; k++) {
    auto p = make();
    p->SetRigidPartners(k == 1);
    ASSERT_TRUE(p->Solve());
    u[k] = p->Displacement();
    sea[k] = p->SeaLevel();
    area[k] = p->OceanArea();
    shift[k] = p->LevelShifts()(0);
    iterations[k] = p->Iterations();
    Vector r_u, r_zeta, r_gamma;
    p->Residual(r_u, r_zeta, r_gamma);
    left_u[k] = r_u.Norml2();
    left_zeta[k] = r_zeta.Norml2();
    const real_t water = p->SeaResidual() / ice_mass;
    const real_t fluid = r_gamma(0) / p->FluidMasses()(0);
    std::cout << (k ? "the pairs projected: " : "the displacements projected: ")
              << iterations[k] << " iterations; the sea level's change over g "
              << sea[k] / g << ", the ocean's area " << area[k]
              << "; the residual at the state found: displacement "
              << left_u[k] << ", potential " << left_zeta[k]
              << ", the water's row over the ice's mass " << water
              << ", the fluid's over its mass " << fluid;
    if (k == 1) {
      std::cout << "; the last tangent's parts took "
                << p->RigidPartnerIterations()
                << " iterations of the potential's solves";
      EXPECT_GT(p->RigidPartnerIterations(), 0);
    }
    std::cout << "\n";
    EXPECT_LT(std::abs(water), 1e-9);
    EXPECT_LT(std::abs(fluid), 1e-9);
  }
  std::cout << "the two states apart by " << RelDiff(u[1], u[0])
            << " in the displacement, " << sea[1] / sea[0] - 1.0
            << " in the sea level, " << area[1] / area[0] - 1.0
            << " in the ocean's area, " << (shift[1] - shift[0]) / sea[0]
            << " of the sea level's change in the fluid's shift\n";
  EXPECT_LE(iterations[1], iterations[0] + 3);
  EXPECT_LT(RelDiff(u[1], u[0]), 1e-3);
  EXPECT_NEAR(sea[1], sea[0], 2e-3 * std::abs(sea[0]));
  EXPECT_NEAR(area[1], area[0], 1e-3 * area[0]);
  EXPECT_NEAR(shift[1], shift[0], 1e-3 * std::abs(sea[0]));
  // With the displacements projected the potential's row is solved (with
  // the pairs what is left has a part in it, which is printed).
  EXPECT_LT(left_zeta[0], 1e-6 * left_u[0]);
}
