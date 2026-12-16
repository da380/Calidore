#include <numbers>

#include "MixedProblemTestCommon.hpp"
#include "NonlinearTestCommon.hpp"
#include "RadialNonlinearReference.hpp"
#include "TestCommon.hpp"

/*
  Gates for a body with an inner core in the deformation classes with a
  profile fluid: a fluid shell between two solids, the displacement
  continued through it from both walls
  (RadialContinuationOptions::inner_wall_radius), and the inner core's
  rotations, which cost nothing, removed (AddRegionRotations).

  The canned disc with an inner core (ThreeLayerMeshFile: attributes 1
  the inner core, 2 the fluid shell, 3 the mantle, 4 the buffer). The
  model is radial: a dense inner core, a neutral fluid whose density
  falls outwards, a uniform mantle; the solids have the quadratic law
  about the hydrostatic stress of the radial reference
  (RadialNonlinearReference, with its inner core); the fluid's profile
  is the model's density against the model's level, with the
  reference's datum, which makes its pressure the mantle's at the outer
  wall.

  - The reference is a solution without load.
  - Away from the reference the residual is the derivative of the
    energy and the tangent the derivative of the residual.
  - The first Newton step is the linear class's solution.
  - Under a load the solve converges, the fluid's mass is kept, and the
    two linear solves (the fields eliminated, the border eliminated)
    give one state.

  - Under a load without a symmetry, with a part of degree one that
    moves the inner core within the fluid: the state found is an
    equilibrium of the whole problem, not one held by the gauge (see
    the test), and the fluid's map stays one to one.
  - A uniform surface mass at finite amplitude against the independent
    radial calculation, which has no potential field, no pull-back, no
    continuation and no shift of levels: the displacements of the
    surface and of both the fluid's walls; and the linear class at a
    small load against the same.

  The linear class on a body of this kind is also held to an
  independent radial solver at degrees 0 to 6 by the Love-number
  benchmark (the model inner_core with -profile-fluid), in three
  dimensions.
*/

namespace {

using namespace self_grav_test;
using nonlinear_test::SmoothField;

constexpr double kGravity = 1.0;
// The mesh's radii of the inner core and of the fluid's outer wall
// (kRIcb and kRCmb of the common header are these rounded to four
// figures, which is seen against the radial calculation).
constexpr double kInner = 1230.0 / 6371.0, kWall = 3483.0 / 6371.0;
constexpr double kRhoInner = 3.0, kRhoMantle = 1.0;
constexpr double kRhoFluidInner = 2.4, kRhoFluidOuter = 1.8;
// The moduli of the quadratic law, well above the model's pressure (6 at
// the centre): the shear modulus of small motions about the hydrostatic
// stress is mu less that pressure, and a body with less is unstable.
constexpr double kLambda = 12.0, kMu = 12.0;
constexpr int kDegree = 16;

// The radial model between given radii of the inner core and of the
// fluid's outer wall: the fluid's density, linear in the square of the
// radius, and gravity, from the mass within the radius.
struct RadialModel {
  int dim = 2;
  double inner = kInner, wall = kWall;

  double FluidDensity(double r) const {
    const double t = (r * r - inner * inner) / (wall * wall - inner * inner);
    return kRhoFluidInner + (kRhoFluidOuter - kRhoFluidInner) * t;
  }
  double Gravity(double r) const {
    auto power = [&](double x, int n) { return std::pow(x, n) / n; };
    const double slope = (kRhoFluidOuter - kRhoFluidInner) /
                         (wall * wall - inner * inner);
    const double level = kRhoFluidInner - slope * inner * inner;
    double m = kRhoInner * power(std::min(r, inner), dim);
    if (r > inner) {
      const double x = std::min(r, wall);
      m += level * (power(x, dim) - power(inner, dim)) +
           slope * (power(x, dim + 2) - power(inner, dim + 2));
    }
    if (r > wall) {
      m += kRhoMantle * (power(r, dim) - power(wall, dim));
    }
    return r > 0.0 ? 4.0 * M_PI * kGravity * m / std::pow(r, dim - 1) : 0.0;
  }
};

struct InnerCoreBody {
  int dim;
  Mesh parent;
  Array<int> body_attr{1, 3}, complement_attr{2, 4}, core{2}, inner{1};
  SubMesh body, complement;
  H1_FECollection fec;
  FiniteElementSpace fes_u, fes_zeta, fes_c;
  double r_out;
  // The model, with the radii of the disc (ball) and annulus (shell) of
  // the mesh's own measures: the mesh's curved sides fall a little
  // within the circles its nodes are on (the inner core of the 2-D mesh
  // is 6e-5 short in area, that of the 3-D one 6e-3 in volume), and
  // refinement does not change them.
  RadialModel model;
  radial_reference::RadialNonlinearReference reference{};
  ConstantCoefficient lambda{kLambda}, mu{kMu};
  IsotropicElasticTensorCoefficient Xi;
  MatrixFunctionCoefficient T0;
  QuadraticMaterialLaw law;
  PWConstCoefficient rho_solid;
  std::unique_ptr<TabulatedProfile> profile;
  std::unique_ptr<EquilibriumPotential> potential;
  std::unique_ptr<SparseMatrix> E;
  Array<int> surface;

  static double OuterRadius(Mesh& mesh) {
    Vector lo, hi;
    mesh.GetBoundingBox(lo, hi);
    return hi.Normlinf();
  }
  static PWConstCoefficient SolidDensity() {
    Vector values(4);
    values = 0.0;
    values(0) = kRhoInner;
    values(2) = kRhoMantle;
    return PWConstCoefficient(values);
  }

  static Mesh Load(int dim, int refinements) {
    Mesh mesh(ThreeLayerMeshFile(dim).c_str(), 1, 1);
    for (int l = 0; l < refinements; l++) {
      mesh.UniformRefinement();
    }
    return mesh;
  }

  InnerCoreBody(int dim_, int order, int refinements = 0)
      : dim(dim_),
        parent(Load(dim_, refinements)),
        body(SubMesh::CreateFromDomain(parent, body_attr)),
        complement(SubMesh::CreateFromDomain(parent, complement_attr)),
        fec(order, dim_),
        fes_u(&body, &fec, dim_),
        fes_zeta(&parent, &fec),
        fes_c(&complement, &fec, dim_),
        r_out(OuterRadius(parent)),
        Xi(dim_, lambda, mu),
        T0(dim_,
           [this](const Vector& x, DenseMatrix& S) {
             S.SetSize(x.Size());
             S = 0.0;
             const double r = x.Norml2();
             const double p = r < 0.5 * (kInner + kWall)
                                  ? reference.BallPressure(r)
                                  : reference.ShellPressure(r);
             for (int i = 0; i < x.Size(); i++) {
               S(i, i) = -p;
             }
           }),
        law(dim_, Xi, &T0),
        rho_solid(SolidDensity()) {
    {
      Vector measure(parent.attributes.Max());
      measure = 0.0;
      for (int e = 0; e < parent.GetNE(); e++) {
        measure(parent.GetAttribute(e) - 1) += parent.GetElementVolume(e);
      }
      const double area = dim == 2 ? 2.0 * M_PI : 4.0 * M_PI;
      model.dim = dim;
      model.inner = std::pow(dim * measure(0) / area, 1.0 / dim);
      model.wall = std::pow(dim * (measure(0) + measure(1)) / area, 1.0 / dim);
    }
    // The model's level at a radius: by quadrature of its gravity, from
    // the surface inwards. Outside the body the potential is -G M / r in
    // three dimensions; in two, g(1) log(r / r_out), zero on the outer
    // circle.
    auto level = [this](double r) {
      const int n = 400;
      double sum = 0.0;
      for (int i = 0; i < n; i++) {
        const double a = r + (1.0 - r) * i / n, b = r + (1.0 - r) * (i + 1) / n;
        sum += (b - a) *
               (model.Gravity(a) + 4.0 * model.Gravity(0.5 * (a + b)) +
                model.Gravity(b)) /
               6.0;
      }
      return (dim == 3 ? -model.Gravity(1.0)
                       : -model.Gravity(1.0) * std::log(r_out)) - sum;
    };
    std::vector<real_t> levels, densities;
    const int table = 2000;
    for (int i = 0; i <= table; i++) {
      const double r2 = model.inner * model.inner +
                        (model.wall * model.wall - model.inner * model.inner) *
                            i / table;
      const double r = std::sqrt(r2);
      levels.push_back(level(r));
      densities.push_back(model.FluidDensity(r));
    }
    profile = std::make_unique<TabulatedProfile>(levels, densities);
    // The reference's own fluid mass and pressures, and the datum that
    // makes the fluid's pressure the mantle's at the outer wall.
    reference = {dim,        model.wall, 1.0, kGravity,
                 kRhoMantle, kLambda,    kMu, profile.get(),
                 profile->LowestLevel()};
    reference.inner_radius = model.inner;
    reference.rho_inner = kRhoInner;
    reference.Prepare(*profile);
    potential = std::make_unique<EquilibriumPotential>(
        fes_zeta, rho_solid, std::vector<ProfileRegion>{{core, profile.get()}},
        kGravity, kDegree);
    Vector start(1);
    start = 0.5 * (kRhoFluidInner + kRhoFluidOuter);
    potential->SetStartFromDensities(start);
    EXPECT_TRUE(potential->Solve());
    RadialContinuationOptions options;
    options.inner_wall_radius = kInner;
    E = NewRadialContinuation(fes_u, fes_c, core, kWall, 1.0, r_out, options);
    surface = SurfaceMarker(body);
  }

  std::unique_ptr<QuasiStaticSelfGravitatingProblem> Problem(
      Coefficient* sigma = nullptr) {
    auto p = std::make_unique<QuasiStaticSelfGravitatingProblem>(
        &fes_u, &fes_zeta, &fes_c, *E, law, rho_solid, kGravity, kDegree);
    p->SetProfileFluid({{core, profile.get()}}, potential->Potential());
    p->AddRegionRotations(inner);
    if (sigma) {
      p->SetSurfaceLoad(*sigma, surface);
    }
    return p;
  }

  // The mean radial displacement over a sphere of the body.
  double MeanRadial(const GridFunction& u, double radius) {
    double sum = 0.0, area = 0.0;
    Vector x(dim), value;
    for (int be = 0; be < body.GetNBE(); be++) {
      auto* T = body.GetBdrElementTransformation(be);
      const IntegrationRule& rule = IntRules.Get(T->GetGeometryType(), 6);
      for (int q = 0; q < rule.GetNPoints(); q++) {
        const IntegrationPoint& ip = rule.IntPoint(q);
        T->SetIntPoint(&ip);
        T->Transform(ip, x);
        if (std::abs(x.Norml2() - radius) > 1e-3) {
          break;
        }
        u.GetVectorValue(*T, ip, value);
        const double w = ip.weight * T->Weight();
        sum += w * (value * x) / x.Norml2();
        area += w;
      }
    }
    EXPECT_GT(area, 0.0);
    return sum / area;
  }
};

double RelDiff(const Vector& a, const Vector& b) {
  Vector d(a);
  d -= b;
  return d.Norml2() / b.Norml2();
}

double Load(const Vector& x) {
  const double c = x[x.Size() - 1] / x.Norml2();
  return 0.02 * (1.0 + 0.5 * (2.0 * c * c - 1.0));
}

}  // namespace

TEST(NonlinearInnerCore, TheReferenceIsASolutionWithoutLoad) {
  InnerCoreBody b(2, 2);
  auto p = b.Problem();
  Vector r_u, r_zeta, r_gamma;
  p->Residual(r_u, r_zeta, r_gamma);
  EXPECT_LT(r_u.Normlinf(), 1e-10);
  EXPECT_LT(r_zeta.Normlinf(), 1e-10);
  ASSERT_EQ(r_gamma.Size(), 1);
  EXPECT_LT(std::abs(r_gamma(0)), 1e-12);
  // The shell's mass on the mesh against the model's.
  double mass = 0.0;
  const int n = 2000;
  for (int i = 0; i < n; i++) {
    const double r =
        b.model.inner + (b.model.wall - b.model.inner) * (i + 0.5) / n;
    mass += 2.0 * std::numbers::pi * r * b.model.FluidDensity(r) *
            (b.model.wall - b.model.inner) / n;
  }
  EXPECT_NEAR(p->FluidMasses()(0) / mass, 1.0, 2e-3);
}

TEST(NonlinearInnerCore, ResidualAndTangentByDifferences) {
  const int dim = 2;
  InnerCoreBody b(dim, 2);
  FunctionCoefficient sigma(Load);
  auto p = b.Problem(&sigma);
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
  const double gamma0 = 0.03, v_gamma = 0.7, w_gamma = -1.3;
  auto set = [&](double step, const GridFunction& du, const GridFunction& dz,
                 double dgamma) {
    p->Displacement() = u0;
    p->Displacement().Add(step, du);
    p->Potential() = z0;
    p->Potential().Add(step, dz);
    p->LevelShifts()(0) = gamma0 + step * dgamma;
  };
  const double h = 1e-4;
  auto derivative = [&](const GridFunction& du, const GridFunction& dz,
                        double dgamma, auto&& value) {
    auto at = [&](double step) {
      set(step, du, dz, dgamma);
      return value();
    };
    return (8.0 * (at(h) - at(-h)) - (at(2.0 * h) - at(-2.0 * h))) /
           (12.0 * h);
  };
  set(0.0, v, chi, v_gamma);
  Vector r_u, r_zeta, r_gamma;
  p->Residual(r_u, r_zeta, r_gamma);
  const double pairing = r_u * v + r_zeta * chi + r_gamma(0) * v_gamma;
  const double dE = derivative(v, chi, v_gamma, [&] { return p->Energy(); });
  EXPECT_NEAR(dE, pairing, 1e-6 * std::abs(pairing));

  set(0.0, v, chi, v_gamma);
  auto& tangent = p->Tangent();
  Vector k_u, k_zeta;
  tangent.ApplyBlockOperator(w, psi, k_u, k_zeta);
  k_u.Add(w_gamma, tangent.ProfileFluidColumnU(0));
  k_zeta.Add(w_gamma, tangent.ProfileFluidColumnZeta(0));
  const double k_gamma = tangent.ProfileFluidColumnU(0) * w +
                         tangent.ProfileFluidColumnZeta(0) * psi +
                         tangent.ProfileFluidBlock()(0, 0) * w_gamma;
  const double vKw = k_u * v + k_zeta * chi + k_gamma * v_gamma;
  const double dr = derivative(w, psi, w_gamma, [&] {
    Vector a_u, a_zeta, a_gamma;
    p->Residual(a_u, a_zeta, a_gamma);
    return a_u * v + a_zeta * chi + a_gamma(0) * v_gamma;
  });
  EXPECT_NEAR(dr, vKw, 1e-6 * std::abs(vKw));
  std::cout << "dE " << dE << " against " << pairing << "; v K w " << vKw
            << " against " << dr << "\n";
}

TEST(NonlinearInnerCore, TheFirstStepIsTheLinearProblem) {
  const int dim = 2;
  InnerCoreBody b(dim, 2);
  FunctionCoefficient sigma(Load);
  auto p = b.Problem(&sigma);
  p->Options().max_iterations = 1;
  (void)p->Solve();

  GridFunctionCoefficient zeta0(&b.potential->Potential());
  IdentityDiffeomorphism identity(dim);
  ReferentialElasticRheology rheology(dim, b.Xi, b.T0, identity);
  LinearQuasiStaticReferentialSelfGravitatingProblem linear(
      &b.fes_u, &b.fes_zeta, rheology, b.rho_solid, kGravity, kDegree,
      &zeta0);
  linear.SetProfileFluid(b.fes_c, *b.E,
                         {ProfileRegion{b.core, b.profile.get()}});
  linear.AddRegionRotations(b.inner);
  linear.SetSurfaceLoad(sigma, b.surface);
  linear.SetRelTol(1e-12);
  linear.AssembleForce(0.0);
  ASSERT_TRUE(linear.Solve());
  GridFunction change(p->Potential());
  change -= p->ReferencePotential();
  const double du = RelDiff(p->Displacement(), linear.Displacement());
  const double dz = RelDiff(change, linear.Potential());
  std::cout << "one step against the linear class: displacement " << du
            << ", potential " << dz << "\n";
  EXPECT_LT(du, 1e-3);
  EXPECT_LT(dz, 1e-3);
}

TEST(NonlinearInnerCore, TheSolveUnderALoad) {
  const int dim = 2;
  InnerCoreBody b(dim, 2);
  FunctionCoefficient sigma(Load);
  auto fields = b.Problem(&sigma);
  fields->Options().refresh_contraction = 0.0;
  ASSERT_TRUE(fields->Solve());
  Vector r_u, r_zeta, r_gamma;
  fields->Residual(r_u, r_zeta, r_gamma);
  EXPECT_LT(std::abs(r_gamma(0)) / fields->FluidMasses()(0), 1e-10);
  // Newton's method proper: the corrections fall quadratically.
  const auto& steps = fields->Corrections();
  ASSERT_GE(steps.size(), 3u);
  EXPECT_LT(steps[2] / steps[1], 0.05);

  auto border = b.Problem(&sigma);
  border->Options().refresh_contraction = 0.0;
  border->Options().eliminate_fluid_border = true;
  ASSERT_TRUE(border->Solve());
  EXPECT_LT(RelDiff(border->Displacement(), fields->Displacement()), 1e-8);
  EXPECT_NEAR(border->LevelShifts()(0) / fields->LevelShifts()(0), 1.0, 1e-8);
  std::cout << fields->Iterations() << " iterations; the shift "
            << fields->LevelShifts()(0) << "; the largest displacement "
            << fields->Displacement().Normlinf() << "\n";
}

// The gauge of the inner core's rotation at finite amplitude.
//
// A spherically symmetric, isotropic inner core in a fluid may have its
// particles relabelled by a rotation of the reference ball at no cost,
// whatever the deformation: the generator of that symmetry at a state
// with deformation gradient F is F (w x X), the rotation w x X only at
// the reference. Every linear solve removes the fixed vector w x X (and
// the body's rigid motions about the reference likewise, whose exact
// generators are a + w x (X + u)). That is a gauge, and a sound one
// while the two vectors are not orthogonal: the residual is orthogonal
// to the exact generator, so a state at which the residual has no part
// outside the removed vectors is a state at which it vanishes.
//
// On a mesh none of these is an exact symmetry: the inner core's mesh
// is not round, and the potential's mesh and outer circle stay where
// they are when the body moves. So the residual at convergence keeps
// parts along the removed vectors, and nothing else: the size of the
// mesh's breaking of the symmetries, measured here against the load's
// weight. It is 2e-7 on the canned mesh and falls by twenty-five with
// one refinement, the inner core's rotation no worse than a translation
// of the body.
namespace {

double AsymmetricLoad(const Vector& x) {
  const double t = std::atan2(x[1], x[0]);
  return 0.03 * (1.0 + 0.4 * std::cos(t - 0.3) + 0.5 * std::cos(2.0 * t - 1.1) +
                 0.3 * std::sin(3.0 * t));
}

}  // namespace

TEST(NonlinearInnerCore, AnAsymmetricLoadAndTheGaugeOfTheRotation) {
  const int dim = 2;
  std::vector<double> along_rotation, residuals;
  for (int refinements = 0; refinements < 2; refinements++) {
    InnerCoreBody b(dim, 2, refinements);
    FunctionCoefficient sigma(AsymmetricLoad);
    auto p = b.Problem(&sigma);
    p->Options().refresh_contraction = 0.0;
    // The load's weight as a vector on the displacement's dofs, for the
    // size of things.
    ConstantCoefficient gravity(b.model.Gravity(1.0));
    ProductCoefficient weight(gravity, sigma);
    LinearForm weight_form(&b.fes_u);
    weight_form.AddBoundaryIntegrator(
        new VectorBoundaryFluxLFIntegrator(weight), b.surface);
    weight_form.Assemble();
    const double load = weight_form.Norml2();
    Vector r_u, r_zeta, r_gamma;
    ASSERT_TRUE(p->Solve());
    const auto& steps = p->Corrections();
    ASSERT_GE(steps.size(), 3u);
    EXPECT_LT(steps[2] / steps[1], 0.05);
    p->Residual(r_u, r_zeta, r_gamma);

    // The removed vectors: the inner core's rotation, and the body's
    // rotation and translations.
    Array<int> in_core(b.fes_u.GetVSize());
    in_core = 0;
    Array<int> vdofs;
    for (int e = 0; e < b.body.GetNE(); e++) {
      if (b.body.GetAttribute(e) == 1) {
        b.fes_u.GetElementVDofs(e, vdofs);
        for (const int v : vdofs) {
          in_core[FiniteElementSpace::DecodeDof(v)] = 1;
        }
      }
    }
    VectorFunctionCoefficient rotation(dim, [](const Vector& x, Vector& v) {
      v(0) = -x(1);
      v(1) = x(0);
    });
    GridFunction core_rotation(&b.fes_u), body_rotation(&b.fes_u);
    body_rotation.ProjectCoefficient(rotation);
    core_rotation = body_rotation;
    for (int i = 0; i < in_core.Size(); i++) {
      if (!in_core[i]) {
        core_rotation(i) = 0.0;
      }
    }
    Vector shift(dim);
    shift = 0.0;
    shift(0) = 1.0;
    VectorConstantCoefficient along_x(shift);
    GridFunction translation(&b.fes_u);
    translation.ProjectCoefficient(along_x);
    auto part = [&](const GridFunction& m) {
      return std::abs(r_u * m) / m.Norml2() / load;
    };
    const double total = r_u.Norml2() / load;
    along_rotation.push_back(part(core_rotation));
    residuals.push_back(total);

    // The inner core's mean displacement against the mantle's, here and
    // in the linear problem (one step): the motion of the inner core
    // within the fluid, restored by gravity alone.
    auto relative = [&](const GridFunction& u, Vector& d) {
      Vector sum[2], value;
      double measure[2] = {0.0, 0.0};
      sum[0].SetSize(dim);
      sum[1].SetSize(dim);
      sum[0] = 0.0;
      sum[1] = 0.0;
      for (int e = 0; e < b.body.GetNE(); e++) {
        const int k = b.body.GetAttribute(e) == 1 ? 0 : 1;
        auto* T = b.body.GetElementTransformation(e);
        const IntegrationRule& rule = IntRules.Get(T->GetGeometryType(), 6);
        for (int q = 0; q < rule.GetNPoints(); q++) {
          const IntegrationPoint& ip = rule.IntPoint(q);
          T->SetIntPoint(&ip);
          u.GetVectorValue(*T, ip, value);
          sum[k].Add(ip.weight * T->Weight(), value);
          measure[k] += ip.weight * T->Weight();
        }
      }
      d.SetSize(dim);
      for (int i = 0; i < dim; i++) {
        d(i) = sum[0](i) / measure[0] - sum[1](i) / measure[1];
      }
    };
    Vector moved, moved_linear;
    relative(p->Displacement(), moved);
    auto one_step = b.Problem(&sigma);
    one_step->Options().max_iterations = 1;
    (void)one_step->Solve();
    relative(one_step->Displacement(), moved_linear);
    Vector difference(moved);
    difference -= moved_linear;

    // The fluid's map, the continuation of the walls' displacements: its
    // Jacobian over the shell.
    GridFunction continued(&b.fes_c);
    b.E->Mult(p->Displacement(), continued);
    double least = 1e300, most = 0.0;
    DenseMatrix gradient;
    for (int e = 0; e < b.complement.GetNE(); e++) {
      if (b.complement.GetAttribute(e) != 2) {
        continue;
      }
      auto* T = b.complement.GetElementTransformation(e);
      const IntegrationRule& rule = IntRules.Get(T->GetGeometryType(), 4);
      for (int q = 0; q < rule.GetNPoints(); q++) {
        T->SetIntPoint(&rule.IntPoint(q));
        continued.GetVectorGradient(*T, gradient);
        for (int i = 0; i < dim; i++) {
          gradient(i, i) += 1.0;
        }
        least = std::min(least, gradient.Det());
        most = std::max(most, gradient.Det());
      }
    }

    std::cout << "refinements " << refinements << ", " << p->Iterations()
              << " iterations: the residual at convergence over the load's "
                 "weight "
              << total
              << "; its part along the inner core's rotation "
              << along_rotation.back() << ", the body's rotation "
              << part(body_rotation) << ", a translation "
              << part(translation) << "\n  the inner core against the mantle ("
              << moved(0) << ", " << moved(1) << "), "
              << difference.Norml2() / moved.Norml2()
              << " of it not linear in the load; the largest displacement "
              << p->Displacement().Normlinf()
              << "; the Jacobian of the fluid's map from " << least << " to "
              << most << "\n";
    EXPECT_GT(least, 0.5);
    EXPECT_GT(moved.Norml2(), 1e-3);
    // The residual left is in the removed vectors: its part along one
    // of them is not small beside the whole.
    EXPECT_GT(along_rotation.back(), 0.2 * total);
  }
  EXPECT_LT(residuals[0], 2e-5);
  EXPECT_LT(residuals[1], 0.2 * residuals[0]);
  EXPECT_LT(along_rotation[1], 0.2 * along_rotation[0]);
}

// A uniform surface mass at finite amplitude against the independent
// radial calculation with an inner core, and the linear class at a small
// load against the same: the surface, the fluid's outer wall and the
// inner core's surface.
class InnerCoreRadialBenchmark : public testing::TestWithParam<int> {};

TEST_P(InnerCoreRadialBenchmark, AUniformLoadAgainstTheIndependentCalculation) {
  const int dim = GetParam();
  const double sigma_value = dim == 2 ? 0.05 : 0.1, small = 1e-6;
  const double radii[3] = {1.0, kWall, kInner};
  const char* names[3] = {"surface", "outer wall", "inner wall"};
  std::vector<double> errors[3];
  for (int refinements = 0; refinements < (dim == 2 ? 2 : 1); refinements++) {
    InnerCoreBody b(dim, 2, refinements);
    // Without load the calculation returns its own reference.
    const auto none = b.reference.Solve(0.0);
    EXPECT_LT(std::abs(none.surface_displacement), 1e-9);
    EXPECT_LT(std::abs(none.inner_displacement), 1e-9);

    ConstantCoefficient sigma(sigma_value);
    auto p = b.Problem(&sigma);
    ASSERT_TRUE(p->Solve());
    auto one_step = b.Problem(&sigma);
    one_step->Options().max_iterations = 1;
    (void)one_step->Solve();
    const auto at = b.reference.Solve(sigma_value);
    const double reference[3] = {at.surface_displacement,
                                 at.wall_displacement, at.inner_displacement};

    ConstantCoefficient small_sigma(small);
    IdentityDiffeomorphism identity(dim);
    ReferentialElasticRheology rheology(dim, b.Xi, b.T0, identity);
    GridFunctionCoefficient zeta0(&b.potential->Potential());
    LinearQuasiStaticReferentialSelfGravitatingProblem linear(
        &b.fes_u, &b.fes_zeta, rheology, b.rho_solid, kGravity, kDegree,
        &zeta0);
    linear.SetProfileFluid(b.fes_c, *b.E,
                           {ProfileRegion{b.core, b.profile.get()}});
    linear.AddRegionRotations(b.inner);
    linear.SetSurfaceLoad(small_sigma, b.surface);
    linear.SetRelTol(1e-12);
    linear.AssembleForce(0.0);
    ASSERT_TRUE(linear.Solve());
    const auto at_small = b.reference.Solve(small);
    const double small_reference[3] = {at_small.surface_displacement,
                                       at_small.wall_displacement,
                                       at_small.inner_displacement};

    std::cout << dim << "-D, refinements " << refinements << ", "
              << p->Iterations() << " iterations\n";
    for (int k = 0; k < 3; k++) {
      const double found = b.MeanRadial(p->Displacement(), radii[k]);
      const double error = std::abs(found / reference[k] - 1.0);
      const double not_linear = std::abs(
          b.MeanRadial(one_step->Displacement(), radii[k]) / reference[k] -
          1.0);
      const double linear_error = std::abs(
          b.MeanRadial(linear.Displacement(), radii[k]) / small_reference[k] -
          1.0);
      std::cout << "  " << names[k] << ": " << found << " against "
                << reference[k] << " (error " << error
                << "); not linear in the load " << not_linear
                << "; the linear class at a small load " << linear_error
                << "\n";
      const double bound = dim == 2 ? 2e-5 : 1e-2;
      EXPECT_LT(error, bound);
      EXPECT_LT(linear_error, bound);
      // What is not linear is there to be seen, well above the error.
      EXPECT_GT(not_linear, 20.0 * error);
      errors[k].push_back(error);
    }
  }
  // With the radii of the mesh's own measures the errors fall with
  // refinement (by seven to twelve a level in two dimensions); with the
  // nominal radii the inner wall's stayed at 4e-5, the inner disc's
  // defect of area.
  for (int k = 0; k < 3; k++) {
    if (errors[k].size() > 1) {
      EXPECT_LT(errors[k][1], 0.3 * errors[k][0]);
    }
  }
}

INSTANTIATE_TEST_SUITE_P(Dimensions, InnerCoreRadialBenchmark,
                         testing::Values(2, 3));
