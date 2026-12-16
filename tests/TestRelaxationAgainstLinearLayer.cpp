/*
  The self-gravitating class with the material Maxwell law against the
  linear layer in time, at a small load: relaxation in shear at its full
  size, at every step, against a class that shares nothing with it but
  the mesh.

  The body is homogeneous, with an equilibrium pressure of the size of
  its shear moduli. The linear layer is the mixed class with a Maxwell
  rheology (a long-term shear modulus and a branch) in the seismological
  moduli, its internal variables on its own space; the general class
  has the law with the bare long-term tensor about the hydrostatic
  stress and the same branch, its internal variables at the points of
  its rule. A surface mass of degrees zero and two is put on at once and
  held, and both are stepped by backward Euler with one step, so that
  what differs is the formulation in space: the two agree to the mesh's
  error and no better, and the difference falls as the order is raised.
  The relaxation itself, the change of the surface's displacement of
  degree two from the first step to the last, is a fifth of the
  response; in it the error of the whole largely cancels, and it agrees
  more closely than the fields do.

    - Two dimensions: orders two and three, and at a load a thousand
      times greater a difference that is the load's.
    - Three dimensions (slow): orders two and three on the coarse ball.
*/

#include <gtest/gtest.h>

#include <cmath>
#include <iostream>
#include <memory>
#include <numbers>
#include <vector>

#include "Calidore.hpp"
#include "mfem.hpp"

using namespace mfem;
using namespace Calidore;

namespace {

constexpr real_t kG = 0.3, kRho = 1.0;
constexpr real_t kKappa = 3.0, kMuLong = 0.4, kMuBranch = 0.6, kTau = 1.0;
constexpr int kDtNDegree = 8;
constexpr int kSteps = 4;
constexpr real_t kStep = 0.5;

// The hydrostatic pressure of the homogeneous body of unit radius.
real_t Pressure(const Vector& x) {
  const real_t factor = x.Size() == 3 ? 2.0 / 3.0 : 1.0;
  return std::max(0.0,
                  factor * std::numbers::pi * kG * kRho * kRho * (1.0 - x * x));
}

// The weight of degree two on the surface.
real_t Weight2(const Vector& x) {
  const real_t c = x[x.Size() - 1] / x.Norml2();
  return x.Size() == 2 ? 2.0 * c * c - 1.0 : 0.5 * (3.0 * c * c - 1.0);
}

struct Body {
  Mesh parent;
  int dim;
  Array<int> body_attr{1}, buffer_attr{2};
  SubMesh body, buffer;
  H1_FECollection fec;
  FiniteElementSpace fes_u, fes_zeta, fes_buffer;
  Array<int> surface;

  Body(int dim_, int order)
      : parent(dim_ == 2 ? "../data/disc_buffer_2d.msh"
                         : "../data/ball_buffer_coarse_3d.msh",
               1, 1),
        dim(dim_),
        body(SubMesh::CreateFromDomain(parent, body_attr)),
        buffer(SubMesh::CreateFromDomain(parent, buffer_attr)),
        fec(order, dim_),
        fes_u(&body, &fec, dim_),
        fes_zeta(&parent, &fec),
        fes_buffer(&buffer, &fec, dim_) {
    surface.SetSize(body.bdr_attributes.Max());
    surface = 0;
    surface[body.bdr_attributes.Max() - 1] = 1;
  }

  // The mean over the surface of the radial displacement against the
  // weight of degree two.
  real_t Degree2(const GridFunction& u) {
    real_t sum = 0.0, area = 0.0;
    Vector x(dim), value;
    for (int be = 0; be < body.GetNBE(); be++) {
      if (!surface[body.GetBdrAttribute(be) - 1]) {
        continue;
      }
      auto* T = body.GetBdrElementTransformation(be);
      const IntegrationRule& rule = IntRules.Get(T->GetGeometryType(), 8);
      for (int q = 0; q < rule.GetNPoints(); q++) {
        const IntegrationPoint& ip = rule.IntPoint(q);
        T->SetIntPoint(&ip);
        T->Transform(ip, x);
        u.GetVectorValue(*T, ip, value);
        const real_t w = ip.weight * T->Weight();
        sum += w * Weight2(x) * (value * x) / x.Norml2();
        area += w;
      }
    }
    return sum / area;
  }
};

real_t L2Norm(const GridFunction& u) {
  Vector zero(u.FESpace()->GetVDim());
  zero = 0.0;
  VectorConstantCoefficient z(zero);
  return u.ComputeL2Error(z);
}

// What a run of the two classes gives: the greatest difference of the
// displacements over the steps, and the relaxation of degree two (the
// change from the first step to the last) of each, with the first
// step's response of the linear layer for its scale.
struct Compared {
  real_t fields = 0.0;
  real_t relaxed_linear = 0.0, relaxed_general = 0.0, first = 0.0;
};

Compared Compare(int dim, int order, real_t size) {
  ConstantCoefficient rho(kRho), kappa(kKappa), mu_long(kMuLong);
  ConstantCoefficient mu1(kMuBranch), tau1(kTau);
  FunctionCoefficient sigma([size](const Vector& x) {
    const real_t c = x[x.Size() - 1] / x.Norml2();
    return size * (1.0 + 3.0 * c * c);
  });

  // The linear layer: the seismological moduli.
  Body lb(dim, order);
  auto rheology = IsotropicMaxwellRheology(
      dim, kappa, mu_long, std::vector<MaxwellBranch>{{&mu1, &tau1}});
  LinearQuasiStaticMixedSelfGravitatingProblem linear(
      &lb.fes_u, &lb.fes_zeta, rheology, rho, kG, kDtNDegree);
  linear.SetSurfaceLoad(sigma, lb.surface);
  linear.SetRelTol(1e-12);
  auto visco = ViscoelasticOperator(linear);
  auto linear_solver = BackwardEulerSolver();
  linear_solver.Init(visco);
  Vector m(visco.Height());
  m = 0.0;

  // The general class: the bare long-term tensor about the hydrostatic
  // stress, and the branch.
  Body gb(dim, order);
  Vector lo, hi;
  gb.parent.GetBoundingBox(lo, hi);
  auto extension =
      NewRadialVacuumExtension(gb.fes_u, gb.fes_buffer, 1.0, hi.Normlinf());
  FunctionCoefficient p0(Pressure);
  auto C_seismological =
      IsotropicElasticTensorCoefficient::FromBulkModulus(dim, kappa, mu_long);
  BareElasticTensorCoefficient C_long(dim, C_seismological, p0);
  MatrixFunctionCoefficient T0(dim, [](const Vector& x, DenseMatrix& S) {
    S.SetSize(x.Size());
    S = 0.0;
    for (int i = 0; i < x.Size(); i++) {
      S(i, i) = -Pressure(x);
    }
  });
  MaxwellLaw law(dim, C_long, &T0);
  law.AddShearBranch(mu1, tau1);
  StageLaw stage(law);
  QuasiStaticSelfGravitatingProblem general(&gb.fes_u, &gb.fes_zeta,
                                            &gb.fes_buffer, *extension, stage,
                                            rho, kG, kDtNDegree);
  general.SetSurfaceLoad(sigma, gb.surface);
  general.Options().refresh_contraction = 0.0;
  // A correction stops falling at parts in 1e15 of the radius, which at
  // this load is above the default tolerance.
  general.Options().rel_tol = 1e-8;
  InternalVariableEvolution evolution(general, stage);
  auto general_solver = BackwardEulerSolver();
  Vector alpha;
  evolution.ReferenceState(alpha);
  general_solver.Init(evolution);

  Compared c;
  real_t t_linear = 0.0, t_general = 0.0, first_general = 0.0;
  for (int k = 0; k < kSteps; k++) {
    real_t step = kStep;
    linear_solver.Step(m, t_linear, step);
    EXPECT_TRUE(visco.SolveElastic(m, t_linear));
    EXPECT_EQ(visco.SolveFailures(), 0);
    step = kStep;
    general_solver.Step(alpha, t_general, step);
    EXPECT_EQ(evolution.SolveFailures(), 0);
    GridFunction difference(general.Displacement());
    difference -= linear.Displacement();
    c.fields =
        std::max(c.fields, L2Norm(difference) / L2Norm(linear.Displacement()));
    const real_t of_linear = lb.Degree2(linear.Displacement());
    const real_t of_general = gb.Degree2(general.Displacement());
    if (k == 0) {
      c.first = of_linear;
      first_general = of_general;
    }
    c.relaxed_linear = of_linear - c.first;
    c.relaxed_general = of_general - first_general;
  }
  return c;
}

real_t RelDiff(real_t a, real_t b) { return std::abs(a - b) / std::abs(b); }

void Print(const char* label, const Compared& c) {
  std::cout << label << ": the displacements differ by " << c.fields
            << " at most over the steps; the relaxation of degree two "
            << c.relaxed_linear / c.first
            << " of the first step's response, the two apart by "
            << RelDiff(c.relaxed_general, c.relaxed_linear) << "\n";
}

}  // namespace

TEST(RelaxationAgainstTheLinearLayer, TheDifferenceFallsWithTheOrder) {
  const auto second = Compare(2, 2, 1e-6);
  const auto third = Compare(2, 3, 1e-6);
  const auto loaded = Compare(2, 2, 1e-3);
  Print("the disc, order 2", second);
  Print("the disc, order 3", third);
  Print("the disc, order 2, a load of 1e-3", loaded);
  // The relaxation is at its full size.
  EXPECT_GT(second.relaxed_linear / second.first, 0.15);
  // The two classes agree to the mesh's error.
  EXPECT_LT(second.fields, 5e-4);
  EXPECT_LT(third.fields, 3e-5);
  EXPECT_LT(third.fields, 0.1 * second.fields);
  // The relaxation itself.
  EXPECT_LT(RelDiff(second.relaxed_general, second.relaxed_linear), 1e-4);
  EXPECT_LT(RelDiff(third.relaxed_general, third.relaxed_linear), 5e-5);
  // And a difference that is the load's is seen for what it is.
  EXPECT_GT(loaded.fields, 10.0 * second.fields);
  EXPECT_LT(loaded.fields, 2e-2);
}

TEST(RelaxationAgainstTheLinearLayer, TheDifferenceFallsWithTheOrderIn3D) {
  const auto second = Compare(3, 2, 1e-6);
  const auto third = Compare(3, 3, 1e-6);
  Print("the ball, order 2", second);
  Print("the ball, order 3", third);
  EXPECT_GT(third.relaxed_linear / third.first, 0.15);
  EXPECT_LT(second.fields, 4e-2);
  EXPECT_LT(third.fields, 3e-3);
  EXPECT_LT(third.fields, 0.2 * second.fields);
  EXPECT_LT(RelDiff(second.relaxed_general, second.relaxed_linear), 8e-2);
  EXPECT_LT(RelDiff(third.relaxed_general, third.relaxed_linear), 4e-3);
}
