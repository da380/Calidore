#include <numbers>

#include "EquilibriumPotentialTestCommon.hpp"
#include "TestCommon.hpp"

/*
  Gates for the hydrostatic figure of a fluid body by level matching
  (RadialHarmonicMapping, HydrostaticFigure).

  - The mapping: its deformation gradient against differences of the
    mapping itself, in the body, across layers and in the buffer; the
    volume within each sphere kept.
  - A uniform disc in a quadrupole potential eps (x^2 - y^2). The exact
    figure is an ellipse: the potential inside a uniform ellipse of
    semi-axes a, b is 2 pi G rho (b x^2 + a y^2) / (a + b), so its
    boundary is level when
      (2 pi G rho b / (a + b) + eps) a^2 = (2 pi G rho a / (a + b) - eps) b^2,
    with a b the square of the disc's radius. No approximation in the
    amplitude.
  - A uniform rotating ball: Maclaurin's spheroid, of eccentricity e
    with Omega^2 / (pi G rho) = 2 sqrt(1 - e^2) (3 - 2 e^2) asin(e) / e^3
    - 6 (1 - e^2) / e^2, and the volume of the ball.
  - A disc of two layers with a jump of density, in the quadrupole
    potential: the geopotential sampled on the images of the core's
    boundary and of the surface, which the iteration does not sample, is
    constant on each.
*/

namespace {

using namespace mfem;
using namespace Calidore;

constexpr real_t kGravity = 1.0;

// The semi-axes of the uniform ellipse of area pi in the potential
// eps (x^2 - y^2), with G rho given: by bisection on a / b.
std::pair<real_t, real_t> QuadrupoleEllipse(real_t G_rho, real_t eps) {
  const auto residual = [&](real_t ratio) {
    const real_t a = std::sqrt(ratio), b = 1.0 / a;
    const real_t k = 2.0 * std::numbers::pi * G_rho / (a + b);
    return (k * b + eps) * a * a - (k * a - eps) * b * b;
  };
  // eps > 0 raises the level along x: the ellipse is short there.
  real_t lo = 0.2, hi = 5.0;
  for (int it = 0; it < 200; it++) {
    const real_t mid = 0.5 * (lo + hi);
    (residual(lo) * residual(mid) <= 0.0 ? hi : lo) = mid;
  }
  const real_t a = std::sqrt(0.5 * (lo + hi));
  return {a, 1.0 / a};
}

real_t MaclaurinRate2(real_t e, real_t G_rho) {
  const real_t s = std::sqrt(1.0 - e * e);
  return std::numbers::pi * G_rho *
         (2.0 * s * (3.0 - 2.0 * e * e) * std::asin(e) / (e * e * e) -
          6.0 * (1.0 - e * e) / (e * e));
}

Array<int> LayerTable(std::initializer_list<int> layers) {
  Array<int> table;
  for (const int l : layers) {
    table.Append(l);
  }
  return table;
}

}  // namespace

class MappingDim : public testing::TestWithParam<int> {};

TEST_P(MappingDim, TheGradientIsTheMappings) {
  const int dim = GetParam();
  const real_t rc = 0.55, R = 1.0, R_out = 1.3;
  RadialHarmonicMapping map(dim, {0.0, rc, R}, R_out, 4, {}, 6);
  // A shape of a few per cent, different on the two layers.
  DenseMatrix& c = map.Coefficients();
  const auto& nodes = map.Nodes();
  for (int j = 0; j < c.Height(); j++) {
    const real_t r = nodes[j];
    for (int a = 1; a < c.Width(); a++) {
      const real_t bend = r < rc ? r * r : rc * rc + 0.7 * (r - rc);
      c(j, a) = 0.03 * r * std::sin(1.0 + 0.7 * a) + 0.02 * bend / (1 + a % 3);
    }
  }
  // The mapping as a function of the position, from Shift().
  const auto image = [&](const Vector& x, Vector& y) {
    const real_t r = x.Norml2();
    y = x;
    y *= 1.0 + map.Shift(r, x) / r;
  };
  // A one-element mesh gives the transformation its points.
  Mesh mesh = dim == 2 ? Mesh::MakeCartesian2D(1, 1, Element::QUADRILATERAL)
                       : Mesh::MakeCartesian3D(1, 1, 1, Element::HEXAHEDRON);
  // Stretched over [-1.25, 1.25]^d, to reach the body, both layers and
  // the buffer; away from the layers' boundaries a point's layer is its
  // radius's.
  mesh.Transform([](const Vector& p, Vector& q) {
    q = p;
    q *= 2.5;
    q -= 1.25;
  });
  auto* T = mesh.GetElementTransformation(0);
  real_t worst = 0.0;
  int in_core = 0, in_mantle = 0, in_buffer = 0;
  DenseMatrix F;
  Vector x, xp, xm, yp, ym;
  const IntegrationRule& rule = IntRules.Get(T->GetGeometryType(), 21);
  for (int q = 0; q < rule.GetNPoints(); q++) {
    const IntegrationPoint& ip = rule.IntPoint(q);
    T->SetIntPoint(&ip);
    T->Transform(ip, x);
    const real_t r = x.Norml2();
    if (r > R_out - 1e-3 || std::abs(r - rc) < 1e-3 ||
        std::abs(r - R) < 1e-3 || r < 1e-3) {
      continue;
    }
    (r < rc ? in_core : (r < R ? in_mantle : in_buffer))++;
    T->SetIntPoint(&ip);
    map.EvalGradient(F, *T, ip);
    const real_t step = 1e-6;
    for (int b = 0; b < dim; b++) {
      xp = x;
      xm = x;
      xp(b) += step;
      xm(b) -= step;
      image(xp, yp);
      image(xm, ym);
      for (int a = 0; a < dim; a++) {
        worst = std::max(worst,
                         std::abs(F(a, b) - (yp(a) - ym(a)) / (2 * step)));
      }
    }
    // Eval() is the same mapping.
    Vector y, direct;
    T->SetIntPoint(&ip);
    map.Eval(y, *T, ip);
    image(x, direct);
    direct -= y;
    worst = std::max(worst, direct.Normlinf());
  }
  EXPECT_GT(in_core, 0);
  EXPECT_GT(in_mantle, 0);
  EXPECT_GT(in_buffer, 0);
  EXPECT_LT(worst, 1e-8);
}

INSTANTIATE_TEST_SUITE_P(Dims, MappingDim, testing::Values(2, 3));

TEST(HydrostaticFigure, AUniformDiscInAQuadrupolePotentialIsAnEllipse) {
  const real_t rho = 1.3, eps = 0.25;
  Mesh mesh("../data/disc_buffer_2d.msh", 1, 1);
  H1_FECollection fec(2, 2);
  FiniteElementSpace fes(&mesh, &fec);
  Vector values(2);
  values(0) = rho;
  values(1) = 0.0;
  PWConstCoefficient rho0(values);
  HydrostaticFigureOptions options;
  options.max_degree = 8;
  options.harmonics = {3, 7, 11, 15};  // cos 2, 4, 6, 8 theta
  options.uniform_layers = {1};
  options.dtn_degree = 16;
  HydrostaticFigure figure(fes, rho0, {0.0, 1.0}, LayerTable({0, -1}), 1.2, kGravity,
                           options);
  figure.SetAppliedPotential(
      [eps](const Vector& x) { return eps * (x(0) * x(0) - x(1) * x(1)); });
  ASSERT_TRUE(figure.Solve());
  const auto [a, b] = QuadrupoleEllipse(kGravity * rho, eps);
  Vector ex(2), ey(2);
  ex = 0.0;
  ey = 0.0;
  ex(0) = 1.0;
  ey(1) = 1.0;
  const real_t along_x = 1.0 + figure.Mapping().Shift(1.0, ex);
  const real_t along_y = 1.0 + figure.Mapping().Shift(1.0, ey);
  const auto& report = figure.Report();
  std::cout << "ellipse: a = " << a << ", b = " << b << "; found " << along_x
            << ", " << along_y << "; errors " << along_x - a << ", "
            << along_y - b << "; " << report.iterations
            << " iterations, first misfit " << report.misfits.front()
            << ", last " << report.misfits.back() << "\n";
  // Not a small shape: the comparison is of the nonlinear figure.
  EXPECT_GT(std::abs(a - b), 0.05);
  EXPECT_NEAR(along_x, a, 2e-4);
  EXPECT_NEAR(along_y, b, 2e-4);
  EXPECT_LT(report.misfits.back(), 1e-8);
  EXPECT_LE(report.iterations, 30);
}

TEST(HydrostaticFigure, AUniformRotatingBallIsMaclaurinsSpheroid) {
  const real_t rho = 1.0, e = 0.3;
  const real_t omega2 = MaclaurinRate2(e, kGravity * rho);
  // The spheroid of the ball's volume.
  const real_t a = std::pow(1.0 - e * e, -1.0 / 6.0);
  const real_t c = std::pow(1.0 - e * e, 1.0 / 3.0);
  // The coarse ball (221 tetrahedra in the body) and the finer one
  // (2828).
  real_t flattening_error[2];
  int k = 0;
  for (const char* file :
       {"../data/ball_buffer_coarse_3d.msh", "../data/ball_buffer_3d.msh"}) {
    Mesh mesh(file, 1, 1);
    H1_FECollection fec(2, 3);
    FiniteElementSpace fes(&mesh, &fec);
    Vector values(2);
    values(0) = rho;
    values(1) = 0.0;
    PWConstCoefficient rho0(values);
    HydrostaticFigureOptions options;
    options.max_degree = 6;
    options.harmonics = {6, 20, 42};  // zonal, degrees 2, 4, 6
    options.uniform_layers = {1};
    HydrostaticFigure figure(fes, rho0, {0.0, 1.0}, LayerTable({0, -1}), 2.0,
                             kGravity, options);
    figure.SetAppliedPotential([omega2](const Vector& x) {
      return -0.5 * omega2 * (x(0) * x(0) + x(1) * x(1));
    });
    ASSERT_TRUE(figure.Solve());
    Vector pole(3), equator(3);
    pole = 0.0;
    equator = 0.0;
    pole(2) = 1.0;
    equator(0) = 1.0;
    const real_t at_pole = 1.0 + figure.Mapping().Shift(1.0, pole);
    const real_t at_equator = 1.0 + figure.Mapping().Shift(1.0, equator);
    const auto& report = figure.Report();
    flattening_error[k] = (1.0 - at_pole / at_equator) / (1.0 - c / a) - 1.0;
    std::cout << "Maclaurin, e = " << e << " (Omega^2 = " << omega2 << "), "
              << mesh.GetNE() << " elements: a = " << a << ", c = " << c
              << "; found " << at_equator << ", " << at_pole << "; errors "
              << at_equator - a << ", " << at_pole - c << "; flattening "
              << 1.0 - at_pole / at_equator << " against " << 1.0 - c / a
              << "; " << report.iterations << " iterations, last misfit "
              << report.misfits.back() << "\n";
    EXPECT_LE(report.iterations, 20);
    if (k == 1) {
      EXPECT_NEAR(at_equator, a, 2e-4);
      EXPECT_NEAR(at_pole, c, 4e-4);
    }
    k++;
  }
  EXPECT_LT(std::abs(flattening_error[0]), 0.1);
  EXPECT_LT(std::abs(flattening_error[1]), 0.01);
  EXPECT_LT(std::abs(flattening_error[1]), 0.5 * std::abs(flattening_error[0]));
}

// The spread of the geopotential over the image of a circle of the
// reference, sampled on the mesh at points of that circle (by point
// location: the iteration works by projection and does not sample),
// over the gravity there times the radius.
real_t SpreadOnCircle(Mesh& mesh, HydrostaticFigure& figure,
                      const std::function<real_t(const Vector&)>& psi,
                      real_t radius, real_t gravity) {
  const int n = 180;
  DenseMatrix points(2, n);
  for (int i = 0; i < n; i++) {
    const real_t angle = 2.0 * std::numbers::pi * (i + 0.37) / n;
    points(0, i) = radius * std::cos(angle);
    points(1, i) = radius * std::sin(angle);
  }
  Array<int> elements;
  Array<IntegrationPoint> ips;
  mesh.FindPoints(points, elements, ips, false);
  const GridFunction& zeta = figure.Potential();
  real_t low = infinity(), high = -infinity();
  Vector x(2), image(2);
  for (int i = 0; i < n; i++) {
    EXPECT_GE(elements[i], 0);
    x(0) = points(0, i);
    x(1) = points(1, i);
    image = x;
    image *= (radius + figure.Mapping().Shift(radius, x)) / radius;
    auto* T = mesh.GetElementTransformation(elements[i]);
    T->SetIntPoint(&ips[i]);
    const real_t U = zeta.GetValue(*T, ips[i]) + psi(image);
    low = std::min(low, U);
    high = std::max(high, U);
  }
  return (high - low) / (gravity * radius);
}

TEST(HydrostaticFigure, ALayeredDiscHasLevelInterfaces) {
  using namespace equilibrium_potential_test;
  const real_t eps = 0.15;
  const auto psi = [eps](const Vector& x) {
    return eps * (x(0) * x(0) - x(1) * x(1));
  };
  // A core twice as dense as the mantle, each uniform (one jump); and a
  // core whose density falls with the radius, rho_c (1 - a r^2), under
  // the uniform mantle: every circle of that core carries a density.
  FunctionCoefficient falling([](const Vector& x) {
    return CoreDensity(x.Norml2());
  });
  ConstantCoefficient two(2.0), one(kRhoM), none(0.0);
  for (const bool stratified : {false, true}) {
    real_t last_core = 0.0;
    for (int refinements = 0; refinements < 2; refinements++) {
      Mesh mesh(CoreMeshFile(2).c_str(), 1, 1);
      for (int l = 0; l < refinements; l++) {
        mesh.UniformRefinement();
      }
      H1_FECollection fec(2, 2);
      FiniteElementSpace fes(&mesh, &fec);
      Array<int> attributes({1, 2, 3});
      Array<Coefficient*> pieces(3);
      pieces[0] = stratified ? static_cast<Coefficient*>(&falling) : &two;
      pieces[1] = &one;
      pieces[2] = &none;
      PWCoefficient rho0(attributes, pieces);
      HydrostaticFigureOptions options;
      options.max_degree = 8;
      options.harmonics = {3, 7, 11, 15};
      options.uniform_layers = {stratified ? 0 : 1, 1};
      options.dtn_degree = 16;
      HydrostaticFigure figure(fes, rho0, {0.0, kRc, 1.0},
                               LayerTable({0, 1, -1}), 1.2, kGravity, options);
      figure.SetAppliedPotential(psi);
      // The sphere: its potential, by a problem that is not iterated.
      HydrostaticFigureOptions once(options);
      once.max_iterations = 1;
      HydrostaticFigure sphere(fes, rho0, {0.0, kRc, 1.0},
                               LayerTable({0, 1, -1}), 1.2, kGravity, once);
      sphere.SetAppliedPotential(psi);
      (void)sphere.Solve();
      sphere.Mapping().Coefficients() = 0.0;

      ASSERT_TRUE(figure.Solve());
      const Vector& g = figure.Gravity();
      const int q = figure.Mapping().RadialDegree();
      // Just inside each boundary, and well inside the core.
      const real_t r_core = kRc * (1.0 - 1e-6), r_surface = 1.0 - 1e-6;
      const real_t r_inside = figure.Mapping().Nodes()[q / 2];
      const real_t core = SpreadOnCircle(mesh, figure, psi, r_core, g(q)),
                   surface =
                       SpreadOnCircle(mesh, figure, psi, r_surface, g(2 * q)),
                   inside =
                       SpreadOnCircle(mesh, figure, psi, r_inside, g(q / 2));
      const real_t sphere_core =
                       SpreadOnCircle(mesh, sphere, psi, r_core, g(q)),
                   sphere_surface =
                       SpreadOnCircle(mesh, sphere, psi, r_surface, g(2 * q)),
                   sphere_inside =
                       SpreadOnCircle(mesh, sphere, psi, r_inside, g(q / 2));
      Vector ex(2);
      ex = 0.0;
      ex(0) = 1.0;
      std::cout << (stratified ? "a core of falling density" : "two uniform "
                                                                "layers")
                << ", " << mesh.GetNE() << " elements: "
                << figure.Report().iterations
                << " iterations; the geopotential's spread on the core's "
                   "boundary "
                << core << " (on the sphere " << sphere_core
                << "), on the surface " << surface << " (" << sphere_surface
                << "), inside the core at r = " << r_inside << " " << inside
                << " (" << sphere_inside << "); the shifts along x "
                << figure.Mapping().Shift(kRc, ex) << ", "
                << figure.Mapping().Shift(1.0, ex) << "\n";
      EXPECT_GT(sphere_core, 1e-2);
      EXPECT_LT(core, 1e-2 * sphere_core);
      EXPECT_LT(surface, 1e-2 * sphere_surface);
      if (stratified) {
        EXPECT_LT(inside, 1e-2 * sphere_inside);
      }
      EXPECT_LE(figure.Report().iterations, 25);
      if (refinements == 1) {
        EXPECT_LT(core, 0.6 * last_core);
      }
      last_core = core;
    }
  }
}

// The figure handed on. A disc with a core of falling density under a
// uniform mantle, in the quadrupole potential: its figure, then the
// mantle taken as a solid and the core as a fluid by the profile the
// figure gives, on the mapped body (the equilibrium state of the
// classes that take those). The potential is the figure's, and the
// solid carries no deviatoric stress but the discretisation's: nothing
// is left for a flow to relax. On the sphere, with the same profile and
// the same potential applied, the mantle is stressed.
TEST(HydrostaticFigure, TheFigureCarriesNoDeviatoricStress) {
  using namespace equilibrium_potential_test;
  const int dim = 2;
  const real_t eps = 0.15;
  const auto psi = [eps](const Vector& x) {
    return eps * (x(0) * x(0) - x(1) * x(1));
  };
  const auto grad_psi = [eps](const Vector& x, Vector& g) {
    g.SetSize(2);
    g(0) = 2.0 * eps * x(0);
    g(1) = -2.0 * eps * x(1);
  };
  Mesh mesh(CoreMeshFile(dim).c_str(), 1, 1);
  Array<int> body_attr({2}), complement_attr({1, 3}), core({1});
  SubMesh body = SubMesh::CreateFromDomain(mesh, body_attr);
  SubMesh complement = SubMesh::CreateFromDomain(mesh, complement_attr);
  H1_FECollection fec(2, dim), fec_p(1, dim);
  FiniteElementSpace fes(&mesh, &fec), fes_u(&body, &fec, dim),
      fes_c(&complement, &fec, dim), fes_p(&body, &fec_p);

  FunctionCoefficient falling(
      [](const Vector& x) { return CoreDensity(x.Norml2()); });
  ConstantCoefficient mantle(kRhoM), none(0.0);
  Array<int> attributes({1, 2, 3});
  Array<Coefficient*> pieces(3);
  pieces[0] = &falling;
  pieces[1] = &mantle;
  pieces[2] = &none;
  PWCoefficient rho0(attributes, pieces);
  HydrostaticFigureOptions options;
  options.max_degree = 8;
  options.harmonics = {3, 7, 11, 15};
  options.uniform_layers = {0, 1};
  options.dtn_degree = 16;
  HydrostaticFigure figure(fes, rho0, {0.0, kRc, 1.0}, LayerTable({0, 1, -1}),
                           1.2, kGravity, options);
  figure.SetAppliedPotential(psi);
  ASSERT_TRUE(figure.Solve());
  TabulatedProfile profile = figure.Profile(0, CoreDensity);

  // The stress norm of the mantle as a solid about a fluid core of that
  // profile, the body the image of the mesh under `map` or the mesh
  // itself; and the potential found.
  auto state = [&](Diffeomorphism* map, Vector& potential_dofs) {
    IdentityDiffeomorphism identity(dim);
    Diffeomorphism& use = map ? *map : static_cast<Diffeomorphism&>(identity);
    JacobianCoefficient jacobian(use);
    ProductCoefficient mantle_mesh(jacobian, mantle);
    Array<Coefficient*> solid_pieces(3);
    solid_pieces[0] = &none;
    solid_pieces[1] = &mantle_mesh;
    solid_pieces[2] = &none;
    PWCoefficient rho_solid(attributes, solid_pieces);
    TransformedFunctionCoefficient psi_c(use, psi);
    TransformedVectorFunctionCoefficient grad_c(use, grad_psi);
    EquilibriumPotential potential(
        fes, rho_solid, std::vector<ProfileRegion>{{core, &profile}}, kGravity,
        16, map);
    potential.SetAppliedPotential(psi_c);
    potential.SetStart(figure.Potential());
    EXPECT_TRUE(potential.Solve());
    potential_dofs = potential.Potential();
    auto E = NewRadialContinuation(fes_u, fes_c, core, kRc, 1.0, 1.2);
    AppliedPotential applied{&psi_c, &grad_c, &mantle_mesh};
    ReferenceLoad load =
        AssembleReferenceLoad(fes_u, fes_c, *E, potential.Potential(),
                              kGravity, {{core, &profile}}, nullptr, &applied,
                              map);
    RigidBalanceOptions quiet;
    quiet.warn = 1.0;
    ReferenceEquilibriumStress stress(fes_u, fes_p, load, nullptr, nullptr,
                                      false, nullptr, quiet, map);
    return stress.StressNorm();
  };
  Vector on_figure, on_sphere;
  const real_t J_figure = state(&figure.Mapping(), on_figure);
  const real_t J_sphere = state(nullptr, on_sphere);
  Vector difference(on_figure);
  difference -= figure.Potential();
  const real_t potential_difference =
      difference.Norml2() / figure.Potential().Norml2();
  std::cout << "the figure handed on: the potential of the solid mantle and "
               "profile core against the figure's "
            << potential_difference << "; the mantle's stress norm "
            << J_figure << " on the figure, " << J_sphere
            << " on the sphere (ratio " << J_figure / J_sphere << ")\n";
  EXPECT_LT(potential_difference, 1e-4);
  EXPECT_LT(J_figure, 1e-4 * J_sphere);
}
