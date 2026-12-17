#include <cmath>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <vector>

#include "GravitatingHistoryTestCommon.hpp"
#include "NonlinearTestCommon.hpp"
#include "TestCommon.hpp"

/*
  The second order of a derivative on the static nonlinear classes: the
  tangent on a field (ApplyTangent()), the tangent's derivative along a
  direction of the state (TangentDerivative(): the third variation of
  the functional), and with them an objective's second derivative along
  a direction of a coefficient of the law (LawLoad(), LawTangentLoad(),
  LawKernelDerivative(), LawKernelCurvature()).

  The coefficient is the logarithm of the shear modulus about a place,
  so that the law is not linear in it and every term is there; the law
  of the clamped body has terms of third order, so that its tangent
  changes with the strain.

  - The tangent on a field is the residual's derivative along it, at a
    state that is no equilibrium.
  - The tangent's derivative: the exact third variation against
    differences of the tangent, the law's own derivative of its tangent
    against differences of it; the differences down a ladder of steps
    and extrapolated; symmetric in its two fields and in the field it
    is paired with.
  - The law's pieces against differences of the residual and of the
    tangent with the coefficient moved.
  - The second derivative of an objective that is not linear in the
    state: against differences of the first derivative (the clamped
    body) and against the objective's own differences of sixth order on
    states found again (the disc); and a Taylor test of third order,
    the objective at states found again less its first and second order
    falling as the cube of the step.

  On the disc the objective is one that no rigid motion of the whole
  changes at a state of any size (changes of the distances between
  particles). Weights on the state's rows are not that: see Baselines.
*/

namespace {

using namespace gravitating_history_test;
using Rows = QuasiStaticSelfGravitatingProblem::StateRows;
using Method = ThirdVariationOptions::Method;

real_t About(const Vector& x, real_t cx, real_t cy) {
  const real_t dx = x(0) - cx, dy = x(1) - cy;
  return std::exp(-8.0 * (dx * dx + dy * dy));
}

TEST(StaticSecondOrder, TheClampedClass) {
  using nonlinear_test::MakeBody;
  using nonlinear_test::Marker;
  using nonlinear_test::TopAttribute;
  using nonlinear_test::TopTraction;
  const int dim = 2;
  Mesh mesh = MakeBody(dim, 0, 4);
  H1_FECollection fec(2, dim);
  FiniteElementSpace fes(&mesh, &fec, dim);
  // The shear modulus by its logarithm: a uniform shift of it (the move
  // the law's pieces ask for) and a change about a place.
  real_t shift = 0.0, change = 0.0;
  const std::function<void(real_t)> move = [&](real_t h) { shift = h; };
  FunctionCoefficient lambda([](const Vector& x) { return 1.0 + 0.3 * x[0]; });
  FunctionCoefficient mu([&](const Vector& x) {
    return (0.8 + 0.2 * x[1]) *
           std::exp(shift + change * About(x, 0.5, 0.6));
  });
  FunctionCoefficient place([](const Vector& x) { return About(x, 0.5, 0.6); });
  IsotropicElasticTensorCoefficient C(dim, lambda, mu);
  QuadraticMaterialLaw quadratic(dim, C);
  ConstantCoefficient nu1(3.0), nu2(0.8), nu3(-0.5);
  ThirdOrderIsotropicLaw law(quadratic, nu1, nu2, nu3);
  VectorFunctionCoefficient traction(dim, [&](const Vector&, Vector& t) {
    t = TopTraction(dim, 0.05);
  });
  const Array<int> bottom = Marker(mesh, 1), top = Marker(mesh, TopAttribute(dim));
  const auto make = [&] {
    auto q = std::make_unique<QuasiStaticClampedProblem>(&fes, law, bottom,
                                                         traction, top);
    q->Options().rel_tol = 1e-13;
    q->Options().refresh_contraction = 0.0;
    return q;
  };
  // The objective: J = <q, u> + <q, u>^2 / 2 with q a weight on the top.
  VectorFunctionCoefficient weight(dim, [](const Vector& x, Vector& w) {
    w(0) = std::sin(3.0 * x(0));
    w(1) = 1.0 + x(0);
  });
  LinearForm q(&fes);
  q.AddBoundaryIntegrator(new VectorBoundaryLFIntegrator(weight),
                          const_cast<Array<int>&>(top));
  q.Assemble();
  const real_t scale = 20.0;
  const auto objective = [&](const Vector& u) {
    const real_t a = scale * (q * u);
    return a + 0.5 * a * a;
  };

  auto p = make();
  ASSERT_TRUE(p->Solve());
  const Vector u(p->Displacement());

  // Fields that vanish on the clamped part and are otherwise anything.
  const auto field = [&](real_t a, real_t c) {
    VectorFunctionCoefficient f(dim, [=](const Vector& x, Vector& v) {
      v(0) = a * x(1) * std::sin(2.0 * x(0) + c);
      v(1) = a * x(1) * std::cos(1.5 * x(1) - c) * (0.5 + x(0));
    });
    GridFunction g(&fes);
    g.ProjectCoefficient(f);
    return Vector(g);
  };
  const Vector first = field(1.0, 0.3), second = field(0.8, -1.1),
               third = field(1.2, 2.0);

  // At a state that is no equilibrium.
  p->Displacement().Add(0.03, third);
  {
    // The tangent on a field against the residual's differences.
    Vector on_first, plus, minus;
    p->ApplyTangent(first, on_first);
    const Vector held(p->Displacement());
    const real_t h = 1e-5;
    p->Displacement().Add(h, first);
    p->Residual(plus);
    p->Displacement() = held;
    p->Displacement().Add(-h, first);
    p->Residual(minus);
    p->Displacement() = held;
    plus -= minus;
    plus *= 0.5 / h;
    plus -= on_first;
    std::cout << "the tangent on a field and the residual's differences "
                 "apart by "
              << plus.Normlinf() / on_first.Normlinf() << "\n";
    EXPECT_LT(plus.Normlinf(), 1e-8 * on_first.Normlinf());

    // The tangent's derivative: the exact third variation, with the
    // law's own derivative and with its differences, and by differences
    // of the tangent.
    ThirdVariationOptions exact, law_differenced, differenced;
    exact.method = Method::Exact;
    law_differenced.method = Method::Exact;
    law_differenced.law_by_differences = true;
    Vector T_exact, T_law, T_differences, T_other;
    p->TangentDerivative(first, second, T_exact, exact);
    p->TangentDerivative(first, second, T_law, law_differenced);
    p->TangentDerivative(first, second, T_differences, differenced);
    const real_t size = T_exact.Normlinf();
    EXPECT_GT(size, 0.0);
    T_law -= T_exact;
    T_differences -= T_exact;
    std::cout << "the tangent's derivative: the exact one with the law's "
                 "derivative by differences is off by "
              << T_law.Normlinf() / size << ", and differences of the "
              << "tangent by " << T_differences.Normlinf() / size << "\n";
    EXPECT_LT(T_law.Normlinf(), 1e-8 * size);
    EXPECT_LT(T_differences.Normlinf(), 1e-6 * size);
    // Symmetric in the two fields and in the one it is paired with.
    p->TangentDerivative(second, first, T_other, exact);
    const real_t on_third = p->Pair(T_exact, third);
    EXPECT_NEAR(p->Pair(T_other, third), on_third, 1e-12 * std::abs(on_third));
    p->TangentDerivative(first, third, T_other, exact);
    EXPECT_NEAR(p->Pair(T_other, second), on_third,
                1e-12 * std::abs(on_third));
    p->Displacement() = held;
  }
  p->Displacement() = u;

  // The first derivative of the objective along the change about the
  // place, at the solution of a problem; with the second where asked.
  const auto derivatives = [&](QuasiStaticClampedProblem& at, real_t* second_order,
                               const ThirdVariationOptions& how) {
    const Vector state(at.Displacement());
    const real_t a = scale * (q * state);
    Vector in_state(q), adjoint;
    in_state *= scale * (1.0 + a);
    EXPECT_TRUE(at.SolveTangent(in_state, adjoint));
    QuadratureFunction kernel;
    at.LawKernel(adjoint, move, 1e-4, kernel);
    const real_t first_order = at.LawIntegral(kernel, place);
    if (!second_order) {
      return first_order;
    }
    // The state's derivative.
    Vector load, state_change;
    at.LawLoad(move, 1e-4, place, load);
    load *= -1.0;
    EXPECT_TRUE(at.SolveTangent(load, state_change));
    // The adjoint state's: the objective's second derivative in the
    // state on the state's change, less the tangent's derivatives along
    // the state's change and the coefficient's on the adjoint state.
    Vector adjoint_load(q), part, adjoint_change;
    adjoint_load *= scale * scale * (q * state_change);
    at.TangentDerivative(state_change, adjoint, part, how);
    adjoint_load -= part;
    at.LawTangentLoad(adjoint, move, 1e-4, place, part);
    adjoint_load -= part;
    EXPECT_TRUE(at.SolveTangent(adjoint_load, adjoint_change));
    // The kernel with the adjoint state's change, and its own
    // derivatives along the state's change and the coefficient's.
    QuadratureFunction with_change, along_state, curvature;
    at.LawKernel(adjoint_change, move, 1e-4, with_change);
    at.LawKernelDerivative(adjoint, state_change, move, 1e-4, along_state);
    at.LawKernelCurvature(adjoint, move, 1e-3, curvature);
    ProductCoefficient place_squared(place, place);
    const real_t parts[3] = {at.LawIntegral(with_change, place),
                             at.LawIntegral(along_state, place),
                             at.LawIntegral(curvature, place_squared)};
    std::cout << "the second derivative's parts: with the adjoint state's "
                 "change "
              << parts[0] << ", the kernel's along the state's change "
              << parts[1] << ", the kernel's in the coefficient " << parts[2]
              << "\n";
    *second_order = parts[0] + parts[1] + parts[2];
    return first_order;
  };
  ThirdVariationOptions exact, differenced;
  exact.method = Method::Exact;
  real_t H_exact = 0.0, H_differences = 0.0;
  const real_t g = derivatives(*p, &H_exact, exact);
  derivatives(*p, &H_differences, differenced);
  const real_t J0 = objective(u);

  // Against differences of the first derivative.
  const real_t eps = 1e-3;
  real_t slope[2];
  for (int k = 0; k < 2; k++) {
    change = k == 0 ? eps : -eps;
    auto moved = make();
    ASSERT_TRUE(moved->Solve());
    slope[k] = derivatives(*moved, nullptr, exact);
  }
  change = 0.0;
  const real_t H_by_slopes = (slope[0] - slope[1]) / (2.0 * eps);
  std::cout << "the objective " << J0 << ", its first derivative " << g
            << ", its second " << H_exact << " (with the tangent's derivative "
            << "by differences " << H_differences
            << "); by differences of the first, " << H_by_slopes
            << " (apart by " << std::abs(H_exact / H_by_slopes - 1.0) << ")\n";
  EXPECT_NEAR(H_exact, H_by_slopes, 1e-5 * std::abs(H_by_slopes));
  EXPECT_NEAR(H_differences, H_exact, 1e-6 * std::abs(H_exact));

  // The Taylor test of third order.
  const real_t steps[2] = {0.2, 0.1};
  real_t remainder[2], without_second[2];
  for (int k = 0; k < 2; k++) {
    change = steps[k];
    auto moved = make();
    ASSERT_TRUE(moved->Solve());
    const real_t gained = objective(moved->Displacement()) - J0;
    without_second[k] = std::abs(gained - steps[k] * g);
    remainder[k] =
        std::abs(gained - steps[k] * g - 0.5 * steps[k] * steps[k] * H_exact);
  }
  change = 0.0;
  const real_t order = std::log2(remainder[0] / remainder[1]);
  std::cout << "states found again: the remainder after the first order "
            << without_second[1] << ", after the second " << remainder[1]
            << ", its order " << order << "\n";
  EXPECT_GT(order, 2.7);
  EXPECT_LT(order, 3.3);
  EXPECT_LT(remainder[1], 0.2 * without_second[1]);
}

// The general class on the disc with a fluid core.
struct Disc {
  HistoryBody b{2, 2};
  real_t shift = 0.0, change = 0.0;
  real_t mu0, lambda0;
  FunctionCoefficient mu, lambda, sigma, place;
  IsotropicElasticTensorCoefficient C;
  QuadraticMaterialLaw law;
  std::function<void(real_t)> move;

  Disc()
      : mu0(b.mu_unrelaxed.constant),
        lambda0(b.lambda_unrelaxed.constant),
        mu([this](const Vector& x) {
          return mu0 * (1.0 + 0.2 * x(0)) *
                 std::exp(shift + change * About(x, 0.55, 0.5));
        }),
        lambda([this](const Vector& x) { return lambda0 * (1.0 - 0.1 * x(1)); }),
        sigma([](const Vector& x) { return Load(x, 0.03); }),
        place([](const Vector& x) { return About(x, 0.55, 0.5); }),
        C(2, lambda, mu),
        law(2, C, &b.T0),
        move([this](real_t h) { shift = h; }) {}

  std::unique_ptr<QuasiStaticSelfGravitatingProblem> Problem() {
    auto p = b.Problem(law, &sigma);
    p->Options().rel_tol = 1e-12;
    p->Options().linear_rel_tol = 1e-13;
    return p;
  }

  // An objective that no rigid motion of the whole changes, at a state
  // of any size: the changes of the squares of the distances between
  // particles of the body, summed over pairs of them (baselines). It is
  // of second order in the displacement. (Weights on the state's rows,
  // an objective linear in the state, are invariant at the reference
  // only: at a state the rigid motions' parts in the potential are the
  // state's, and such an objective's adjoint derivative is off by the
  // square of the load.)
  struct Baselines {
    FiniteElementSpace* fes;
    std::vector<std::pair<int, int>> pairs;  // nodes
    GridFunction places;

    Baselines(FiniteElementSpace& space, real_t radius) : fes(&space), places(&space) {
      VectorFunctionCoefficient identity(
          2, [](const Vector& x, Vector& y) { y = x; });
      places.ProjectCoefficient(identity);
      const int nodes = space.GetNDofs();
      const auto nearest = [&](real_t r, real_t angle) {
        int best = 0;
        real_t least = std::numeric_limits<real_t>::infinity();
        for (int n = 0; n < nodes; n++) {
          const real_t dx = places(space.DofToVDof(n, 0)) - r * std::cos(angle),
                       dy = places(space.DofToVDof(n, 1)) - r * std::sin(angle);
          if (dx * dx + dy * dy < least) {
            least = dx * dx + dy * dy;
            best = n;
          }
        }
        return best;
      };
      const int a = nearest(radius, 0.3), b = nearest(radius, 1.7),
                c = nearest(radius, 3.3), e = nearest(0.8 * radius, 4.9);
      pairs = {{a, b}, {b, c}, {c, e}, {a, e}, {a, c}};
    }
    // The separation of a pair with a displacement, component by
    // component.
    real_t Apart(const Vector& u, const std::pair<int, int>& pair, int k,
                 bool with_places) const {
      const int i = fes->DofToVDof(pair.first, k),
                j = fes->DofToVDof(pair.second, k);
      return (with_places ? places(i) - places(j) : 0.0) + u(i) - u(j);
    }
    real_t Value(const Vector& u) const {
      real_t sum = 0.0;
      for (const auto& pair : pairs) {
        for (int k = 0; k < 2; k++) {
          const real_t now = Apart(u, pair, k, true),
                       before = places(fes->DofToVDof(pair.first, k)) -
                                places(fes->DofToVDof(pair.second, k));
          sum += now * now - before * before;
        }
      }
      return sum;
    }
    // The derivative at u (with_places), or the second derivative on a
    // change of u (without), on the displacement's dofs.
    void Derivative(const Vector& u, bool with_places, Vector& out) const {
      out.SetSize(u.Size());
      out = 0.0;
      for (const auto& pair : pairs) {
        for (int k = 0; k < 2; k++) {
          const real_t apart = 2.0 * Apart(u, pair, k, with_places);
          out(fes->DofToVDof(pair.first, k)) += apart;
          out(fes->DofToVDof(pair.second, k)) -= apart;
        }
      }
    }
  };

  // Rows of smooth fields.
  Rows Smooth(real_t a, real_t c) {
    Rows rows;
    VectorFunctionCoefficient uc(2, [=](const Vector& x, Vector& v) {
      v(0) = a * std::sin(2.0 * x(0) + c) * (1.0 + x(1));
      v(1) = a * std::cos(1.5 * x(1) - c) * (0.5 + x(0) * x(1));
    });
    FunctionCoefficient zc([=](const Vector& x) {
      return a * std::exp(-(x * x)) * (x(0) + c * x(1));
    });
    GridFunction u(&b.fes_u), z(&b.fes_zeta);
    u.ProjectCoefficient(uc);
    z.ProjectCoefficient(zc);
    rows.u = u;
    rows.zeta = z;
    rows.gamma.SetSize(1);
    rows.gamma = 0.4 * a * std::cos(c);
    return rows;
  }
};

void Add(Rows& to, real_t a, const Rows& rows) {
  to.u.Add(a, rows.u);
  to.zeta.Add(a, rows.zeta);
  to.gamma.Add(a, rows.gamma);
}

TEST(StaticSecondOrder, TheTangentsDerivativeOnADiscWithAFluidCore) {
  Disc d;
  auto p = d.Problem();
  ASSERT_TRUE(p->Solve());
  Rows state;
  p->GetState(state);
  const Rows first = d.Smooth(1.0, 0.3), second = d.Smooth(0.8, -1.1),
             third = d.Smooth(1.2, 2.0);
  // At a state that is no equilibrium.
  Rows off = state;
  Add(off, 0.02, third);
  p->SetState(off);
  {
    // The tangent on rows against the residual's differences.
    Rows on_first, plus, minus, moved;
    p->ApplyTangent(first, on_first);
    const real_t h = 1e-5;
    moved = off;
    Add(moved, h, first);
    p->SetState(moved);
    p->Residual(plus);
    moved = off;
    Add(moved, -h, first);
    p->SetState(moved);
    p->Residual(minus);
    p->SetState(off);
    Add(plus, -1.0, minus);
    const real_t size = std::sqrt(p->Pair(on_first, on_first));
    Rows apart = on_first;
    Add(apart, -0.5 / h, plus);
    const real_t error = std::sqrt(p->Pair(apart, apart));
    std::cout << "the tangent on rows and the residual's differences apart "
                 "by "
              << error / size << "\n";
    EXPECT_LT(error, 1e-7 * size);
  }
  // The tangent's derivative by differences, down a ladder of steps,
  // against the extrapolated one: the error falls as the square of the
  // step until rounding has it.
  ThirdVariationOptions plain, extrapolated, exact;
  extrapolated.step = 1e-4;
  extrapolated.extrapolate = true;
  exact.method = Method::Exact;
  Rows T_fine, T_plain, T_exact, T_other;
  p->TangentDerivative(first, second, T_fine, extrapolated);
  const real_t size = std::sqrt(p->Pair(T_fine, T_fine));
  ASSERT_GT(size, 0.0);
  const auto apart = [&](const Rows& a) {
    Rows difference = a;
    Add(difference, -1.0, T_fine);
    return std::sqrt(p->Pair(difference, difference)) / size;
  };
  {
    std::vector<real_t> errors;
    for (real_t step : {1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7}) {
      ThirdVariationOptions at;
      at.step = step;
      Rows T;
      p->TangentDerivative(first, second, T, at);
      errors.push_back(apart(T));
      std::cout << "the tangent's derivative by differences at a step of "
                << step << ": off the extrapolated one by " << errors.back()
                << " of its size\n";
    }
    EXPECT_LT(errors[1], 0.02 * errors[0]);
    EXPECT_LT(errors[2], 0.02 * errors[1]);
    ThirdVariationOptions coarse;
    coarse.step = 1e-3;
    coarse.extrapolate = true;
    Rows T;
    p->TangentDerivative(first, second, T, coarse);
    std::cout << "extrapolated from a step of 0.001: off by " << apart(T)
              << "\n";
    EXPECT_LT(apart(T), 1e-7);
  }
  // As it is asked for with nothing said; and by the third variation
  // itself, which here is the whole (the elastic terms, gravity and the
  // neutral fluid's): no tangent is made.
  EXPECT_TRUE(p->ThirdVariationIsWhole());
  p->TangentDerivative(first, second, T_plain, plain);
  {
    const int tangents_before = p->TangentAssemblies();
    p->TangentDerivative(first, second, T_exact, exact);
    EXPECT_EQ(p->TangentAssemblies(), tangents_before);
    std::cout << "with nothing said, off by " << apart(T_plain)
              << "; the third variation itself, by " << apart(T_exact) << "\n";
    EXPECT_LT(apart(T_plain), 1e-6);
    EXPECT_LT(apart(T_exact), 1e-7);
  }
  // The law's pieces, with the coefficient moved on problems of their
  // own at this state: the residual's slope in the coefficient, the
  // tangent's on rows, and the kernel's derivatives.
  {
    const auto with_change = [&](real_t size, bool tangent) {
      d.change = size;
      auto q = d.Problem();
      q->SetState(off);
      Rows rows;
      if (tangent) {
        q->ApplyTangent(first, rows);
      } else {
        q->Residual(rows);
      }
      d.change = 0.0;
      return rows;
    };
    const real_t eps = 1e-4;
    const auto distance = [&](const Rows& a, const Rows& b) {
      Rows difference = a;
      Add(difference, -1.0, b);
      return std::sqrt(p->Pair(difference, difference) / p->Pair(b, b));
    };
    Rows load, tangent_load;
    p->LawLoad(d.move, 1e-4, d.place, load);
    p->LawTangentLoad(first, d.move, 1e-4, d.place, tangent_load);
    const Rows r_plus = with_change(eps, false), r_minus = with_change(-eps, false),
               r_held = with_change(0.0, false);
    Rows slope = r_plus;
    Add(slope, -1.0, r_minus);
    slope.u *= 0.5 / eps;
    slope.zeta *= 0.5 / eps;
    slope.gamma *= 0.5 / eps;
    Rows tangent_slope = with_change(eps, true);
    Add(tangent_slope, -1.0, with_change(-eps, true));
    tangent_slope.u *= 0.5 / eps;
    tangent_slope.zeta *= 0.5 / eps;
    tangent_slope.gamma *= 0.5 / eps;
    QuadratureFunction along, curvature;
    p->LawKernelDerivative(second, first, d.move, 1e-4, along);
    p->LawKernelCurvature(second, d.move, 1e-3, curvature);
    ProductCoefficient place_squared(d.place, d.place);
    const real_t along_place = p->LawIntegral(along, d.place),
                 curved = p->LawIntegral(curvature, place_squared);
    Rows bend = r_plus;
    Add(bend, 1.0, r_minus);
    Add(bend, -2.0, r_held);
    const real_t curved_by_residual = -p->Pair(second, bend) / (eps * eps);
    std::cout << "the law's pieces: the residual's slope in the coefficient "
                 "off its differences by "
              << distance(load, slope) << ", the tangent's on rows by "
              << distance(tangent_load, tangent_slope)
              << "; the kernel's derivative along rows " << along_place
              << " against minus the tangent's slope on the adjoint rows "
              << -p->Pair(second, tangent_load)
              << "; the kernel's in the coefficient " << curved
              << " against the residual's second differences "
              << curved_by_residual << "\n";
    EXPECT_LT(distance(load, slope), 1e-6);
    EXPECT_LT(distance(tangent_load, tangent_slope), 1e-6);
    EXPECT_NEAR(along_place, -p->Pair(second, tangent_load),
                1e-9 * std::abs(along_place));
    EXPECT_NEAR(curved, curved_by_residual, 1e-4 * std::abs(curved));
  }
  // The state is as it was.
  Rows after;
  p->GetState(after);
  Add(after, -1.0, off);
  EXPECT_EQ(p->Pair(after, after), 0.0);
  // Symmetric in the two rows and in the rows it is paired with.
  const real_t on_third = p->Pair(T_exact, third);
  p->TangentDerivative(second, first, T_other, exact);
  std::cout << "on a third: " << on_third << "; the two exchanged "
            << p->Pair(T_other, third);
  EXPECT_NEAR(p->Pair(T_other, third), on_third, 1e-6 * std::abs(on_third));
  p->TangentDerivative(first, third, T_other, exact);
  std::cout << "; the second and the third exchanged "
            << p->Pair(T_other, second) << "\n";
  EXPECT_NEAR(p->Pair(T_other, second), on_third, 1e-6 * std::abs(on_third));
}

// An applied potential that is no quadratic, with its third derivative
// in closed form or left to the differences of its second.
class CubicPotential : public SpatialPotential {
 public:
  explicit CubicPotential(bool own) : own_(own) {}
  real_t Value(const Vector& x) const override {
    const real_t X = x(0), Y = x(1);
    return kA * (X * X * X - 3.0 * X * Y * Y) + kB * X * X * Y +
           kC * (X * X + 2.0 * Y * Y);
  }
  void Gradient(const Vector& x, Vector& g) const override {
    const real_t X = x(0), Y = x(1);
    g.SetSize(2);
    g(0) = kA * (3.0 * X * X - 3.0 * Y * Y) + 2.0 * kB * X * Y + 2.0 * kC * X;
    g(1) = -6.0 * kA * X * Y + kB * X * X + 4.0 * kC * Y;
  }
  void Hessian(const Vector& x, DenseMatrix& H) const override {
    const real_t X = x(0), Y = x(1);
    H.SetSize(2);
    H(0, 0) = 6.0 * kA * X + 2.0 * kB * Y + 2.0 * kC;
    H(0, 1) = H(1, 0) = -6.0 * kA * Y + 2.0 * kB * X;
    H(1, 1) = -6.0 * kA * X + 4.0 * kC;
  }
  void ThirdDerivative(const Vector& x, const Vector& a, const Vector& b,
                       Vector& out) const override {
    if (!own_) {
      SpatialPotential::ThirdDerivative(x, a, b, out);
      return;
    }
    // The Hessian's derivative along a, on b.
    out.SetSize(2);
    const real_t H00 = 6.0 * kA * a(0) + 2.0 * kB * a(1),
                 H01 = -6.0 * kA * a(1) + 2.0 * kB * a(0),
                 H11 = -6.0 * kA * a(0);
    out(0) = H00 * b(0) + H01 * b(1);
    out(1) = H01 * b(0) + H11 * b(1);
  }

 private:
  static constexpr real_t kA = 0.04, kB = 0.03, kC = 0.05;
  bool own_;
};

// A fluid whose density is an exponential of the level, so that every
// derivative of it is there; its second derivative of the density in
// closed form or left to the differences of the first.
class ExponentialProfile : public PressureProfile {
 public:
  ExponentialProfile(real_t rho, real_t rate, real_t level, bool own)
      : rho_(rho), rate_(rate), level_(level), own_(own) {}
  real_t Pressure0(real_t c) const override { return Density(c) / rate_; }
  real_t Density(real_t c) const override {
    return rho_ * std::exp(-rate_ * (c - level_));
  }
  real_t DensityDerivative(real_t c) const override {
    return -rate_ * Density(c);
  }
  real_t DensitySecondDerivative(real_t c) const override {
    return own_ ? rate_ * rate_ * Density(c)
                : PressureProfile::DensitySecondDerivative(c);
  }

 private:
  real_t rho_, rate_, level_;
  bool own_;
};

// The disc with a fluid core in an applied potential: the fluid lies on
// the levels of the potential with it, the solid and a surface load
// weigh in it. Every term has its own third variation.
class AppliedSecondOrder : public testing::TestWithParam<int> {};

TEST_P(AppliedSecondOrder, TheWholeThirdVariation) {
  // 0: a centrifugal potential (a quadratic); 1, 2: a cubic, its third
  // derivative by differences of its second, and its own. The fluid's
  // density is an exponential of the level, its second derivative
  // likewise by differences (0, 1) and its own (2).
  const int which = GetParam();
  Disc d;
  Vector rate(1);
  rate = 0.3;
  CentrifugalSpatialPotential centrifugal(2, rate);
  CubicPotential cubic(which == 2);
  const SpatialPotential& psi =
      which == 0 ? static_cast<const SpatialPotential&>(centrifugal) : cubic;
  QuasiStaticSelfGravitatingProblem problem(&d.b.fes_u, &d.b.fes_zeta,
                                            &d.b.fes_c, *d.b.E, d.law, d.b.rho,
                                            kG, DtNDegree(2));
  problem.SetAppliedPotential(psi);
  // (The core's density changes by a half over the levels it has.)
  const GridFunction& zeta0 = d.b.potential->Potential();
  ExponentialProfile profile(2.0, 0.7 / (zeta0.Max() - zeta0.Min()),
                             zeta0.Min(), which == 2);
  problem.SetProfileFluid({{d.b.core, &profile}}, zeta0);
  problem.SetSurfaceLoad(d.sigma, d.b.surface);
  ASSERT_TRUE(problem.ThirdVariationIsWhole());
  // A state off the reference (which is no equilibrium of this
  // potential: nothing here asks for one), and three directions.
  Rows state;
  problem.GetState(state);
  const Rows first = d.Smooth(1.0, 0.3), second = d.Smooth(0.8, -1.1),
             third = d.Smooth(1.2, 2.0);
  Add(state, 0.02, third);
  problem.SetState(state);
  {
    // The tangent is the residual's derivative here too.
    Rows on_first, plus, minus, moved;
    problem.ApplyTangent(first, on_first);
    const real_t h = 1e-5;
    moved = state;
    Add(moved, h, first);
    problem.SetState(moved);
    problem.Residual(plus);
    moved = state;
    Add(moved, -h, first);
    problem.SetState(moved);
    problem.Residual(minus);
    problem.SetState(state);
    Add(plus, -1.0, minus);
    Rows difference = on_first;
    Add(difference, -0.5 / h, plus);
    EXPECT_LT(problem.Pair(difference, difference),
              1e-14 * problem.Pair(on_first, on_first));
  }
  const auto apart = [&](const Rows& a, const Rows& from) {
    Rows difference = a;
    Add(difference, -1.0, from);
    return std::sqrt(problem.Pair(difference, difference) /
                     problem.Pair(from, from));
  };
  ThirdVariationOptions extrapolated, exact;
  extrapolated.step = 1e-4;
  extrapolated.extrapolate = true;
  exact.method = Method::Exact;
  Rows T_reference, T_exact, T_other;
  const int tangents_before = problem.TangentAssemblies();
  problem.TangentDerivative(first, second, T_exact, exact);
  EXPECT_EQ(problem.TangentAssemblies(), tangents_before);
  problem.TangentDerivative(first, second, T_reference, extrapolated);
  std::cout << (which == 0 ? "a centrifugal potential"
                           : which == 1 ? "a cubic potential, its third "
                                          "derivative by differences"
                                        : "a cubic potential, its own third "
                                          "derivative")
            << ": the third variation itself and the extrapolated "
               "differences of the tangent apart by "
            << apart(T_exact, T_reference) << "\n";
  EXPECT_LT(apart(T_exact, T_reference), 1e-7);
  const real_t on_third = problem.Pair(T_exact, third);
  problem.TangentDerivative(second, first, T_other, exact);
  EXPECT_NEAR(problem.Pair(T_other, third), on_third,
              (which == 1 ? 1e-7 : 1e-11) * std::abs(on_third));
  problem.TangentDerivative(first, third, T_other, exact);
  EXPECT_NEAR(problem.Pair(T_other, second), on_third,
              (which == 1 ? 1e-7 : 1e-11) * std::abs(on_third));
}

INSTANTIATE_TEST_SUITE_P(StaticSecondOrder, AppliedSecondOrder,
                         testing::Values(0, 1, 2));

// A solid self-gravitating body in its buffer, with a law of third
// order: every term it has is one whose own third variation is written,
// and the exact route makes no tangent.
struct Solid {
  Mesh parent;
  int dim;
  Array<int> body_attr{1}, buffer_attr{2};
  SubMesh body, buffer;
  H1_FECollection fec;
  FiniteElementSpace fes_u, fes_zeta, fes_buffer;
  std::unique_ptr<SparseMatrix> extension;
  ConstantCoefficient rho{1.0}, lambda{5.0}, mu{5.0};
  IsotropicElasticTensorCoefficient Xi;
  MatrixFunctionCoefficient T0;
  QuadraticMaterialLaw quadratic;
  ConstantCoefficient nu1{30.0}, nu2{6.0}, nu3{-4.0};
  ThirdOrderIsotropicLaw cubic;
  FunctionCoefficient sigma;
  Array<int> surface;

  explicit Solid(int dim_)
      : parent(dim_ == 2 ? "../data/disc_buffer_2d.msh"
                         : "../data/ball_buffer_coarse_3d.msh",
               1, 1),
        dim(dim_),
        body(SubMesh::CreateFromDomain(parent, body_attr)),
        buffer(SubMesh::CreateFromDomain(parent, buffer_attr)),
        fec(2, dim_),
        fes_u(&body, &fec, dim_),
        fes_zeta(&parent, &fec),
        fes_buffer(&buffer, &fec, dim_),
        Xi(dim_, lambda, mu),
        T0(dim_,
           [](const Vector& x, DenseMatrix& S) {
             // The hydrostatic pressure of the homogeneous body.
             const real_t factor = x.Size() == 3 ? 2.0 / 3.0 : 1.0;
             S.SetSize(x.Size());
             S = 0.0;
             for (int i = 0; i < x.Size(); i++) {
               S(i, i) = -factor * M_PI * (1.0 - x * x);
             }
           }),
        quadratic(dim_, Xi, &T0),
        cubic(quadratic, nu1, nu2, nu3),
        sigma([](const Vector& x) {
          const real_t c = x[x.Size() - 1] / x.Norml2();
          return 0.02 * (3.0 * c * c - 1.0);
        }) {
    Vector lo, hi;
    parent.GetBoundingBox(lo, hi);
    extension =
        NewRadialVacuumExtension(fes_u, fes_buffer, 1.0, hi.Normlinf());
    surface.SetSize(body.bdr_attributes.Max());
    surface = 0;
    surface[body.bdr_attributes.Max() - 1] = 1;
  }

  std::unique_ptr<QuasiStaticSelfGravitatingProblem> Problem() {
    auto p = std::make_unique<QuasiStaticSelfGravitatingProblem>(
        &fes_u, &fes_zeta, &fes_buffer, *extension, cubic, rho, 1.0, 8);
    p->SetSurfaceLoad(sigma, surface);
    return p;
  }

  Rows Smooth(real_t a, real_t c) {
    Rows rows;
    const int d = dim;
    VectorFunctionCoefficient uc(d, [=](const Vector& x, Vector& v) {
      v(0) = a * std::sin(2.0 * x(0) + c) * (1.0 + x(1));
      v(1) = a * std::cos(1.5 * x(1) - c) * (0.5 + x(0) * x(d - 1));
      if (d == 3) {
        v(2) = a * std::sin(x(0) - 2.0 * x(2) + c);
      }
    });
    FunctionCoefficient zc([=](const Vector& x) {
      return a * std::exp(-(x * x)) * (x(0) + c * x(d - 1));
    });
    GridFunction u(&fes_u), z(&fes_zeta);
    u.ProjectCoefficient(uc);
    z.ProjectCoefficient(zc);
    rows.u = u;
    rows.zeta = z;
    return rows;
  }
};

class SolidSecondOrder : public testing::TestWithParam<int> {};

TEST_P(SolidSecondOrder, TheWholeThirdVariation) {
  Solid b(GetParam());
  auto p = b.Problem();
  ASSERT_TRUE(p->Solve());
  ASSERT_TRUE(p->ThirdVariationIsWhole());
  Rows state;
  p->GetState(state);
  const Rows first = b.Smooth(1.0, 0.3), second = b.Smooth(0.8, -1.1),
             third = b.Smooth(1.2, 2.0);
  Rows off = state;
  off.u.Add(0.02, third.u);
  off.zeta.Add(0.02, third.zeta);
  p->SetState(off);
  const auto pair = [&](const Rows& a, const Rows& c) { return p->Pair(a, c); };
  const auto apart = [&](const Rows& a, const Rows& from) {
    Rows difference = a;
    difference.u -= from.u;
    difference.zeta -= from.zeta;
    return std::sqrt(pair(difference, difference) / pair(from, from));
  };
  ThirdVariationOptions extrapolated, plain, exact, law_differenced;
  extrapolated.step = 1e-4;
  extrapolated.extrapolate = true;
  exact.method = Method::Exact;
  law_differenced = exact;
  law_differenced.law_by_differences = true;
  Rows T_reference, T_plain, T_exact, T_law, T_other;
  const int tangents_before = p->TangentAssemblies();
  StopWatch clock;
  clock.Start();
  p->TangentDerivative(first, second, T_exact, exact);
  const real_t exact_seconds = clock.RealTime();
  // (No tangent was made.)
  EXPECT_EQ(p->TangentAssemblies(), tangents_before);
  p->TangentDerivative(first, second, T_law, law_differenced);
  p->TangentDerivative(first, second, T_reference, extrapolated);
  clock.Clear();
  clock.Start();
  p->TangentDerivative(first, second, T_plain, plain);
  std::cout << "the third variation itself in " << exact_seconds
            << " s; by differences of the tangent in " << clock.RealTime()
            << " s\n";
  std::cout << "dimension " << b.dim
            << ": the third variation itself and the extrapolated "
               "differences of the tangent apart by "
            << apart(T_exact, T_reference) << " (the plain differences by "
            << apart(T_plain, T_reference)
            << "); with the law's derivative by differences, by "
            << apart(T_law, T_exact) << "\n";
  EXPECT_LT(apart(T_exact, T_reference), 1e-7);
  EXPECT_LT(apart(T_law, T_exact), 1e-8);
  // Symmetric in its three rows, to rounding.
  const real_t on_third = pair(T_exact, third);
  p->TangentDerivative(second, first, T_other, exact);
  EXPECT_NEAR(pair(T_other, third), on_third, 1e-11 * std::abs(on_third));
  p->TangentDerivative(first, third, T_other, exact);
  EXPECT_NEAR(pair(T_other, second), on_third, 1e-11 * std::abs(on_third));
  // The state is as it was.
  Rows after;
  p->GetState(after);
  after.u -= off.u;
  after.zeta -= off.zeta;
  EXPECT_EQ(pair(after, after), 0.0);
}

INSTANTIATE_TEST_SUITE_P(StaticSecondOrder, SolidSecondOrder,
                         testing::Values(2, 3));

TEST(StaticSecondOrder, TheSecondDerivativeOnADiscWithAFluidCore) {
  Disc d;
  const Disc::Baselines baselines(d.b.fes_u, kR);
  const real_t scale = 100.0;
  const auto objective = [&](QuasiStaticSelfGravitatingProblem& at) {
    Rows state;
    at.GetState(state);
    return scale * baselines.Value(state.u);
  };
  const auto derivatives = [&](QuasiStaticSelfGravitatingProblem& at,
                               real_t* second_order,
                               const ThirdVariationOptions& how) {
    Rows state, in_state, adjoint;
    at.GetState(state);
    in_state = state;
    in_state.zeta = 0.0;
    in_state.gamma = 0.0;
    baselines.Derivative(state.u, true, in_state.u);
    in_state.u *= scale;
    EXPECT_TRUE(at.SolveTangent(in_state, adjoint));
    QuadratureFunction kernel;
    at.LawKernel(adjoint, d.move, 1e-4, kernel);
    const real_t first_order = at.LawIntegral(kernel, d.place);
    if (!second_order) {
      return first_order;
    }
    // The state's derivative.
    Rows load, state_change, part, adjoint_change;
    at.LawLoad(d.move, 1e-4, d.place, load);
    load.u *= -1.0;
    EXPECT_TRUE(at.SolveTangent(load, state_change));
    // The adjoint state's: the objective's second derivative in the
    // state on the state's change, less the tangent's derivatives along
    // the state's change and the coefficient's on the adjoint state.
    Rows adjoint_load = in_state;
    baselines.Derivative(state_change.u, false, adjoint_load.u);
    adjoint_load.u *= scale;
    at.TangentDerivative(state_change, adjoint, part, how);
    Add(adjoint_load, -1.0, part);
    at.LawTangentLoad(adjoint, d.move, 1e-4, d.place, part);
    Add(adjoint_load, -1.0, part);
    EXPECT_TRUE(at.SolveTangent(adjoint_load, adjoint_change));
    // The kernel with the adjoint state's change, and its own
    // derivatives along the state's change and the coefficient's.
    QuadratureFunction with_change, along_state, curvature;
    at.LawKernel(adjoint_change, d.move, 1e-4, with_change);
    at.LawKernelDerivative(adjoint, state_change, d.move, 1e-4, along_state);
    at.LawKernelCurvature(adjoint, d.move, 1e-3, curvature);
    ProductCoefficient place_squared(d.place, d.place);
    const real_t parts[3] = {at.LawIntegral(with_change, d.place),
                             at.LawIntegral(along_state, d.place),
                             at.LawIntegral(curvature, place_squared)};
    std::cout << "the second derivative's parts: with the adjoint state's "
                 "change "
              << parts[0] << ", the kernel's along the state's change "
              << parts[1] << ", the kernel's in the coefficient " << parts[2]
              << "\n";
    *second_order = parts[0] + parts[1] + parts[2];
    return first_order;
  };
  auto p = d.Problem();
  ASSERT_TRUE(p->Solve());
  ThirdVariationOptions differenced, exact;
  exact.method = Method::Exact;
  real_t H = 0.0, H_exact = 0.0;
  const real_t g = derivatives(*p, &H, differenced);
  derivatives(*p, &H_exact, exact);
  EXPECT_NEAR(H_exact, H, 1e-7 * std::abs(H));

  // The objective's own differences, of sixth order, on states found
  // again; and with them a Taylor test.
  const real_t e = 0.05;
  real_t J[7];
  J[3] = objective(*p);
  for (int k = -3; k <= 3; k++) {
    if (k == 0) {
      continue;
    }
    d.change = k * e;
    auto moved = d.Problem();
    ASSERT_TRUE(moved->Solve());
    J[k + 3] = objective(*moved);
  }
  d.change = 0.0;
  const real_t g_own =
      (-J[0] + 9.0 * J[1] - 45.0 * J[2] + 45.0 * J[4] - 9.0 * J[5] + J[6]) /
      (60.0 * e);
  const real_t H_own = (2.0 * J[0] - 27.0 * J[1] + 270.0 * J[2] -
                        490.0 * J[3] + 270.0 * J[4] - 27.0 * J[5] + 2.0 * J[6]) /
                       (180.0 * e * e);
  std::cout << "the objective " << J[3] << "; its first derivative " << g
            << ", by its own differences " << g_own << " (apart by "
            << std::abs(g / g_own - 1.0) << "); its second " << H
            << " (with the elastic terms' own third variation " << H_exact
            << "), by its own differences " << H_own << " (apart by "
            << std::abs(H / H_own - 1.0) << ")\n";
  // (The first derivative is a small difference of its parts here, and
  // is off by what the solve's projection leaves of the residual.)
  EXPECT_NEAR(g, g_own, 2e-6 * std::abs(g_own));
  EXPECT_NEAR(H, H_own, 1e-7 * std::abs(H_own));
  real_t remainder[2], without_second[2];
  for (int k = 0; k < 2; k++) {
    const real_t step = (k == 0 ? 2.0 : 1.0) * e;
    const real_t gained = J[k == 0 ? 5 : 4] - J[3];
    without_second[k] = std::abs(gained - step * g);
    remainder[k] = std::abs(gained - step * g - 0.5 * step * step * H);
  }
  const real_t order = std::log2(remainder[0] / remainder[1]);
  std::cout << "states found again: the remainder after the first order "
            << without_second[1] << ", after the second " << remainder[1]
            << ", its order " << order << "\n";
  EXPECT_GT(order, 2.6);
  EXPECT_LT(order, 3.4);
  EXPECT_LT(remainder[1], 0.2 * without_second[1]);
}

}  // namespace
