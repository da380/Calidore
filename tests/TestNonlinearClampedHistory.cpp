#include "NonlinearTestCommon.hpp"
#include "TestCommon.hpp"

/*
  NonlinearClampedProblem with a law that holds a history: a stage of a
  law with internal variables (StageLaw), its start a field at the points
  of the problem's rule (LawSpace()).

  The body and its loads are those of TestNonlinearClamped. Two laws: the
  material Maxwell law, whose stage is symmetric, and the law of the
  tests whose rate derives from no potential (SteeredLaw), whose stage is
  not.

  - The history is a stress in the residual. At no displacement, with no
    load, the residual is the form of the stage's stress less the
    reference's, computed here point by point from the law; and with the
    reference state as the start it vanishes, whatever the weight: what
    the residual takes off is the reference law's stress, not the
    stage's.
  - With a history present the tangent is the derivative of the residual,
    symmetric for the Maxwell law and not for the other; the same about
    an equilibrium that is a mapping of the mesh.
  - After a solve, one evaluation of the law with a record set leaves the
    stage's internal variables at every point: they solve the stage at
    the strain of the displacement found, computed here from its
    gradient.
  - Loads in time: after SetTime() the traction and the prescribed
    displacement are read again, and the solve is that of a problem made
    with the loads of that time.
*/

namespace {

using namespace nonlinear_test;

struct Body {
  Mesh mesh;
  H1_FECollection fec;
  FiniteElementSpace fes;
  Array<int> bottom, top;

  Body(int dim, int order, int type, int n)
      : mesh(MakeBody(dim, type, n)),
        fec(order, dim),
        fes(&mesh, &fec, dim),
        bottom(Marker(mesh, 1)),
        top(Marker(mesh, TopAttribute(dim))) {}
};

real_t L2Norm(const GridFunction& u) {
  auto zero = Vector(u.FESpace()->GetVDim());
  zero = 0.0;
  auto z = VectorConstantCoefficient(zero);
  return u.ComputeL2Error(z);
}

// The stage's second Piola-Kirchhoff stress at no strain, less the
// reference state's: computed at a point from the law and the start
// there, with nothing of StageLaw.
class HistoryStress : public MatrixCoefficient {
 public:
  HistoryStress(InternalVariableLaw& law, const QuadratureFunction& start,
                real_t h)
      : MatrixCoefficient(law.SpaceDim()), law_(&law), start_(&start), h_(h) {}
  void Eval(DenseMatrix& S, ElementTransformation& T,
            const IntegrationPoint& ip) override {
    auto a = Vector(), alpha = Vector(), alpha0 = Vector();
    auto stress = Vector(), reference = Vector();
    auto no_strain = Vector(law_->StrainSize());
    no_strain = 0.0;
    start_->GetValues(T.ElementNo, ip.index, a);
    EXPECT_GE(SolveStage(*law_, T, ip, no_strain, a, h_, alpha), 0);
    law_->Energy(T, ip, no_strain, alpha, &stress, nullptr, nullptr, nullptr);
    law_->ReferenceState(T, ip, alpha0);
    law_->Energy(T, ip, no_strain, alpha0, &reference, nullptr, nullptr,
                 nullptr);
    stress -= reference;
    MandelToMatrix(law_->SpaceDim(), stress, S);
  }

 private:
  InternalVariableLaw* law_;
  const QuadratureFunction* start_;
  real_t h_;
};

using Param = std::tuple<int, int, int>;  // dim, order, element type

class ClampedHistoryTest : public testing::TestWithParam<Param> {};

}  // namespace

TEST_P(ClampedHistoryTest, TheHistoryIsAStressInTheResidual) {
  const auto [dim, order, type] = GetParam();
  auto body = Body(dim, order, type, dim == 2 ? 4 : 2);
  auto maxwell = Maxwell(dim);
  auto steered = SteeredLaw(dim);
  auto no_traction = VectorConstantCoefficient(TopTraction(dim, 0.0));
  const auto h = 0.9;
  for (auto* law : {static_cast<InternalVariableLaw*>(&maxwell.law),
                    static_cast<InternalVariableLaw*>(&steered)}) {
    // The stage is made without its start, which is on the space of the
    // problem's rule.
    auto stage = StageLaw(*law);
    auto problem = NonlinearClampedProblem(&body.fes, stage, body.bottom,
                                           no_traction, body.top);
    auto& space = problem.LawSpace();
    auto start = QuadratureFunction(&space, law->NumInternal());
    FillByPlace(start, 0.03, 0.4);
    stage.SetStart(start);
    stage.SetWeight(h);
    auto r = Vector();
    problem.Residual(r);

    // The same form, from the law at the points.
    auto history = HistoryStress(*law, start, h);
    auto form = LinearForm(&body.fes);
    auto* integrator = new DomainLFDeformationGradientIntegrator(history);
    integrator->SetIntRule(&space.GetIntRule(0));
    form.AddDomainIntegrator(integrator);
    form.Assemble();
    EXPECT_GT(form.Normlinf(), 1e-4);
    auto difference = Vector(r);
    difference -= form;
    EXPECT_LT(difference.Normlinf(), 1e-14 * form.Normlinf());

    // The reference state as the start: nothing is left, whatever the
    // weight.
    auto alpha0 = Vector(), values = Vector();
    for (auto e = 0; e < body.mesh.GetNE(); e++) {
      auto* T = body.mesh.GetElementTransformation(e);
      const auto& rule = space.GetIntRule(e);
      for (auto q = 0; q < rule.GetNPoints(); q++) {
        law->ReferenceState(*T, rule.IntPoint(q), alpha0);
        start.GetValues(e, q, values);
        values = alpha0;
      }
    }
    problem.Residual(r);
    EXPECT_LT(r.Normlinf(), 1e-15);
  }
}

TEST_P(ClampedHistoryTest, ResidualAndTangentWithAHistory) {
  const auto [dim, order, type] = GetParam();
  auto body = Body(dim, order, type, dim == 2 ? 4 : 2);
  auto maxwell = Maxwell(dim);
  auto steered = SteeredLaw(dim);
  auto traction = VectorConstantCoefficient(TopTraction(dim, 0.05));
  auto relabelling = InteriorRelabelling(dim, 0.08);
  const auto h = 0.9;
  struct Case {
    InternalVariableLaw* law;
    bool symmetric;
    Diffeomorphism* equilibrium;
  };
  for (const auto& c : {Case{&maxwell.law, true, nullptr},
                        Case{&steered, false, nullptr},
                        Case{&steered, false, &relabelling}}) {
    auto stage = StageLaw(*c.law);
    auto problem =
        NonlinearClampedProblem(&body.fes, stage, body.bottom, traction,
                                body.top, nullptr, c.equilibrium);
    auto start = QuadratureFunction(&problem.LawSpace(), c.law->NumInternal());
    FillByPlace(start, 0.03, 0.4);
    stage.SetStart(start);
    stage.SetWeight(h);

    auto state = VectorFunctionCoefficient(
        dim, [](const Vector& x, Vector& u) { SmoothField(x, u, 0.04, 0.3); });
    auto zero_vector = Vector(dim);
    zero_vector = 0.0;
    auto zero = VectorConstantCoefficient(zero_vector);
    auto u0 = GridFunction(&body.fes);
    u0.ProjectCoefficient(state);
    auto v = GridFunction(&body.fes), w = GridFunction(&body.fes);
    auto v_c = VectorFunctionCoefficient(
        dim, [](const Vector& x, Vector& u) { SmoothField(x, u, 1.0, 1.1); });
    auto w_c = VectorFunctionCoefficient(
        dim, [](const Vector& x, Vector& u) { SmoothField(x, u, 1.0, 2.7); });
    v.ProjectCoefficient(v_c);
    w.ProjectCoefficient(w_c);
    v.ProjectBdrCoefficient(zero, body.bottom);
    w.ProjectBdrCoefficient(zero, body.bottom);

    auto& u = problem.Displacement();
    const auto step = 1e-4;
    auto derivative = [&](const GridFunction& direction,
                          const GridFunction& with) {
      auto at = [&](real_t length) {
        u = u0;
        u.Add(length, direction);
        auto r = Vector();
        problem.Residual(r);
        return r * with;
      };
      return (8.0 * (at(step) - at(-step)) -
              (at(2.0 * step) - at(-2.0 * step))) /
             (12.0 * step);
    };
    u = u0;
    const auto& K = *problem.Tangent().SystemMatrix().As<SparseMatrix>();
    auto Kw = Vector(w.Size()), Kv = Vector(v.Size());
    K.Mult(w, Kw);
    K.Mult(v, Kv);
    const auto vKw = v * Kw, wKv = w * Kv;
    // (The stage is solved at each point to its own tolerance, which the
    // differences see.)
    EXPECT_NEAR(derivative(w, v), vKw, 1e-7 * std::abs(vKw));
    EXPECT_NEAR(derivative(v, w), wKv, 1e-7 * std::abs(wKv));
    if (c.symmetric) {
      EXPECT_NEAR(wKv, vKw, 1e-11 * std::abs(vKw));
    } else {
      EXPECT_GT(std::abs(wKv - vKw), 1e-4 * std::abs(vKw));
    }
  }
}

TEST_P(ClampedHistoryTest, TheStageIsReadOffAfterASolve) {
  const auto [dim, order, type] = GetParam();
  auto body = Body(dim, order, type, dim == 2 ? 4 : 2);
  auto steered = SteeredLaw(dim);
  auto traction = VectorConstantCoefficient(TopTraction(dim, 0.03));
  const auto h = 0.9;
  auto stage = StageLaw(steered);
  auto problem = NonlinearClampedProblem(&body.fes, stage, body.bottom,
                                         traction, body.top);
  auto& space = problem.LawSpace();
  auto start = QuadratureFunction(&space, steered.NumInternal());
  auto record = QuadratureFunction(&space, steered.NumInternal());
  FillByPlace(start, 0.03, 0.4);
  record = std::numeric_limits<real_t>::quiet_NaN();
  stage.SetStart(start);
  stage.SetWeight(h);
  ASSERT_TRUE(problem.Solve());
  EXPECT_GT(L2Norm(problem.Displacement()), 1e-3);
  stage.RecordTo(&record);
  problem.EvaluateLaw();
  stage.RecordTo(nullptr);

  // At every point: the record solves the stage at the strain of the
  // displacement there.
  auto worst = real_t{0}, moved = real_t{0};
  auto grad = DenseMatrix(), F = DenseMatrix(dim);
  auto e = Vector(), a = Vector(), alpha = Vector(), found = Vector();
  for (auto el = 0; el < body.mesh.GetNE(); el++) {
    auto* T = body.mesh.GetElementTransformation(el);
    const auto& rule = space.GetIntRule(el);
    for (auto q = 0; q < rule.GetNPoints(); q++) {
      const auto& ip = rule.IntPoint(q);
      T->SetIntPoint(&ip);
      problem.Displacement().GetVectorGradient(*T, grad);
      F = grad;
      for (auto i = 0; i < dim; i++) {
        F(i, i) += 1.0;
      }
      GreenStrain(F, e);
      start.GetValues(el, q, a);
      ASSERT_GE(SolveStage(steered, *T, ip, e, a, h, alpha), 0);
      record.GetValues(el, q, found);
      ASSERT_FALSE(std::isnan(found[0]));
      found -= alpha;
      worst = std::max(worst, found.Normlinf());
      alpha -= a;
      moved = std::max(moved, alpha.Normlinf());
    }
  }
  EXPECT_LT(worst, 1e-13);
  EXPECT_GT(moved, 1e-3);
}

TEST_P(ClampedHistoryTest, LoadsInTime) {
  const auto [dim, order, type] = GetParam();
  auto body = Body(dim, order, type, dim == 2 ? 4 : 2);
  auto material = Material(dim);
  // A traction and a prescribed displacement of the bottom that grow
  // with the time.
  auto traction = VectorFunctionCoefficient(
      dim, [dim](const Vector&, real_t t, Vector& f) {
        f = TopTraction(dim, 0.05);
        f *= t;
      });
  auto moved = VectorFunctionCoefficient(
      dim, [](const Vector& x, real_t t, Vector& u) {
        u = 0.0;
        u[0] = 0.02 * t * x[0];
      });
  auto problem =
      NonlinearClampedProblem(&body.fes, material.cubic, body.bottom, traction,
                              body.top, &moved);
  real_t norms[2];
  auto k = 0;
  for (const auto t : {0.4, 1.3}) {
    problem.SetTime(t);
    ASSERT_TRUE(problem.Solve());
    // A problem made with the loads of that time.
    auto traction_now = Vector(TopTraction(dim, 0.05));
    traction_now *= t;
    auto fixed_traction = VectorConstantCoefficient(traction_now);
    auto fixed_moved = VectorFunctionCoefficient(
        dim, [t](const Vector& x, Vector& u) {
          u = 0.0;
          u[0] = 0.02 * t * x[0];
        });
    auto fresh = NonlinearClampedProblem(&body.fes, material.cubic,
                                         body.bottom, fixed_traction,
                                         body.top, &fixed_moved);
    ASSERT_TRUE(fresh.Solve());
    auto difference = GridFunction(problem.Displacement());
    difference -= fresh.Displacement();
    norms[k++] = L2Norm(fresh.Displacement());
    EXPECT_LT(L2Norm(difference), 1e-9 * L2Norm(fresh.Displacement()));
  }
  EXPECT_GT(norms[1], 2.0 * norms[0]);
}

INSTANTIATE_TEST_SUITE_P(ClampedHistory, ClampedHistoryTest,
                         testing::Values(Param{2, 2, 0}, Param{2, 1, 1},
                                         Param{3, 1, 1}, Param{3, 2, 0}));

// The internal variables are at the points of one rule, which a mesh of
// two kinds of element does not have.
TEST(ClampedHistoryDeathTest, AMeshOfTwoKindsOfElementIsRefused) {
  // A square of triangles and quadrilaterals.
  auto mesh = Mesh(2, 5, 2, 0, 2);
  const real_t vertices[5][2] = {{0, 0}, {1, 0}, {1, 1}, {0, 1}, {2, 0.5}};
  for (const auto& vertex : vertices) {
    mesh.AddVertex(vertex[0], vertex[1]);
  }
  mesh.AddQuad(0, 1, 2, 3);
  mesh.AddTriangle(1, 4, 2);
  mesh.FinalizeMesh();
  auto fec = H1_FECollection(1, 2);
  auto fes = FiniteElementSpace(&mesh, &fec, 2);
  auto material = Material(2);
  auto all = Array<int>(mesh.bdr_attributes.Max());
  all = 1;
  auto none = Array<int>(mesh.bdr_attributes.Max());
  none = 0;
  auto traction = VectorConstantCoefficient(TopTraction(2, 0.0));
  auto problem =
      NonlinearClampedProblem(&fes, material.quadratic, all, traction, none);
  EXPECT_DEATH(problem.LawSpace(), "one kind of element");
}
