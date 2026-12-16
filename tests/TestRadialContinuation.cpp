#include <numbers>

#include "NonlinearTestCommon.hpp"
#include "TestCommon.hpp"

/*
  Gates for the continuation of the displacement over everything that is
  not the body (NewRadialContinuation), and for the self-gravitating
  classes on a body with a cavity, which take it as they take a
  continuation over the buffer alone.

  The mesh is the canned ball with a core and a buffer
  (data/spherical_fluid_core_buffer_{2d,3d}.mesh: attributes 1 the core,
  2 the mantle, 3 the buffer; radii r_c, 1 and 1.2, or 1.6 in 3-D). The body is the
  mantle, a shell; the core is an empty cavity, the fluid region with no
  fluid. The shell has no reference stress, and the classes' residual is
  incremental, so that the reference is the solution without load
  although nothing holds the shell's weight.

  - The builder: the trace copied, the two tapers, nothing on the outer
    sphere; with the rigid rule a rigid motion of the wall continued
    rigidly through the cavity.
  - The reference without load; the energy, the residual and the tangent
    by differences at a state that is not the reference.
  - A shell under a uniform surface mass against the radial integration
    of the same problem, linear and at finite strain.
  - Two continuations (two taper powers) agreeing in an observable, the
    closer the finer the mesh.
  - A rigidly translated state with the potential adjusted to first
    order in the buffer is nearly a solution: one correction from it is
    small against the translation and falls with the mesh.
*/

namespace {

using namespace nonlinear_test;

constexpr double kG = 1.0, kRho = 1.0, kLambda = 5.0, kMu = 5.0;
constexpr double kRc = 3483.0 / 6371.0;
// The canned mesh's outer radius: its buffer is 0.2 in 2-D, 0.6 in 3-D.
inline double ROut(int dim) { return dim == 2 ? 1.2 : 1.6; }

struct Shell {
  Mesh parent;
  int dim;
  Array<int> body_attr{2}, complement_attr{1, 3}, cavity_attr{1};
  SubMesh body, complement;
  H1_FECollection fec;
  FiniteElementSpace fes_u, fes_zeta, fes_c;
  std::unique_ptr<SparseMatrix> E;
  ConstantCoefficient rho{kRho}, lambda{kLambda}, mu{kMu};
  IsotropicElasticTensorCoefficient Xi;
  QuadraticMaterialLaw law;
  Array<int> surface, wall;

  static Mesh Load(int dim, int refinements) {
    auto mesh = Mesh(dim == 2 ? "../data/spherical_fluid_core_buffer_2d.mesh"
                              : "../data/spherical_fluid_core_buffer_3d.mesh",
                     1, 1);
    for (auto l = 0; l < refinements; l++) {
      mesh.UniformRefinement();
    }
    return mesh;
  }

  Shell(int dim_, int order, int refinements = 0,
        const RadialContinuationOptions& options = {})
      : parent(Load(dim_, refinements)),
        dim(dim_),
        body(SubMesh::CreateFromDomain(parent, body_attr)),
        complement(SubMesh::CreateFromDomain(parent, complement_attr)),
        fec(order, dim_),
        fes_u(&body, &fec, dim_),
        fes_zeta(&parent, &fec),
        fes_c(&complement, &fec, dim_),
        Xi(dim_, lambda, mu),
        law(dim_, Xi) {
    E = NewRadialContinuation(fes_u, fes_c, cavity_attr, kRc, 1.0, ROut(dim),
                              options);
    // The body's boundary: attribute 1 the wall, 2 the surface.
    surface.SetSize(body.bdr_attributes.Max());
    wall.SetSize(body.bdr_attributes.Max());
    surface = 0;
    wall = 0;
    surface[1] = 1;
    wall[0] = 1;
  }

  std::unique_ptr<QuasiStaticSelfGravitatingProblem> Problem(
      Coefficient* sigma = nullptr) {
    auto p = std::make_unique<QuasiStaticSelfGravitatingProblem>(
        &fes_u, &fes_zeta, &fes_c, *E, law, rho, kG, dim == 2 ? 16 : 8);
    if (sigma) {
      p->SetSurfaceLoad(*sigma, surface);
    }
    return p;
  }

  // The mean of u . n over the marked boundary of the body, n outward
  // from the body (into the cavity on the wall).
  double MeanNormal(const GridFunction& u, Array<int>& marker, double radius) {
    LinearForm flux(&fes_u);
    ConstantCoefficient one(1.0);
    flux.AddBoundaryIntegrator(new VectorBoundaryFluxLFIntegrator(one), marker);
    flux.Assemble();
    const double area = dim == 3 ? 4.0 * std::numbers::pi * radius * radius
                                 : 2.0 * std::numbers::pi * radius;
    return flux(u) / area;
  }
};

double Degree2Load(const Vector& x) {
  const double c = x[x.Size() - 1] / x.Norml2();
  return 3.0 * c * c - 1.0;
}

// The nodes of a vector space and their radii.
struct Nodes {
  GridFunction x;
  explicit Nodes(FiniteElementSpace& fes) : x(&fes) {
    VectorFunctionCoefficient id(fes.GetVDim(),
                                 [](const Vector& p, Vector& o) { o = p; });
    x.ProjectCoefficient(id);
  }
  double Radius(int i) const {
    double r2 = 0.0;
    for (int d = 0; d < x.FESpace()->GetVDim(); d++) {
      const double c = x(x.FESpace()->DofToVDof(i, d));
      r2 += c * c;
    }
    return std::sqrt(r2);
  }
};

void RigidField(const Vector& x, Vector& u) {
  u.SetSize(x.Size());
  u = 0.0;
  u(0) = 0.3 - 0.2 * x(1);
  u(1) = -0.1 + 0.2 * x(0);
  if (x.Size() == 3) {
    u(2) = 0.05 + 0.1 * x(0);
    u(0) -= 0.1 * x(2);
  }
}

}  // namespace

class RadialContinuationDim : public testing::TestWithParam<int> {};

TEST_P(RadialContinuationDim, TraceAndTapers) {
  const int dim = GetParam();
  Shell s(dim, 2);
  Nodes nodes(s.fes_c);

  // A constant field: each node takes its taper of it.
  Vector c(dim);
  c = 0.7;
  c(0) = -0.4;
  VectorConstantCoefficient c_c(c);
  GridFunction u(&s.fes_u), U(&s.fes_c);
  u.ProjectCoefficient(c_c);
  s.E->Mult(u, U);
  double worst = 0.0;
  int in_cavity = 0, in_buffer = 0;
  for (int i = 0; i < s.fes_c.GetNDofs(); i++) {
    const double r = nodes.Radius(i);
    double t = 1.0;
    if (r < kRc * (1.0 - 1e-9)) {
      t = (r / kRc) * (r / kRc);
      in_cavity++;
    } else if (r > 1.0 + 1e-9) {
      // Linear across the buffer; quadratic in the cavity, where it
      // vanishes at the centre.
      t = (ROut(dim) - r) / (ROut(dim) - 1.0);
      in_buffer++;
    }
    for (int d = 0; d < dim; d++) {
      worst = std::max(worst,
                       std::abs(U(s.fes_c.DofToVDof(i, d)) - t * c(d)));
    }
  }
  EXPECT_GT(in_cavity, 0);
  EXPECT_GT(in_buffer, 0);
  EXPECT_LT(worst, 1e-12);

  // A field that is not constant: its trace is copied.
  VectorFunctionCoefficient smooth(
      dim, [](const Vector& x, Vector& v) { SmoothField(x, v, 1.0, 0.3); });
  u.ProjectCoefficient(smooth);
  s.E->Mult(u, U);
  FiniteElementSpace parent_fes(&s.parent, &s.fec, dim);
  SubMeshDofInjection inj_c(s.fes_c, parent_fes), inj_b(s.fes_u, parent_fes);
  auto J = NewSubMeshPairingMatrix(inj_c, inj_b);
  Vector trace(s.fes_c.GetVSize());
  J->Mult(u, trace);
  int paired = 0;
  worst = 0.0;
  for (int i = 0; i < trace.Size(); i++) {
    if (J->RowSize(i) > 0) {
      paired++;
      worst = std::max(worst, std::abs(U(i) - trace(i)));
    }
  }
  EXPECT_GT(paired, 0);
  EXPECT_EQ(worst, 0.0);
}

// A shell between two walls (RadialContinuationOptions::inner_wall_radius):
// the canned ball with an inner core (data/earth_innercore_{2d,3d}.msh:
// attributes 1 the inner core, 2 the fluid shell, 3 the mantle, 4 the
// buffer; radii 1230/6371, 3483/6371, 1, and 1.2 or 1.4 outside). The
// body is the inner core and the mantle together.
TEST_P(RadialContinuationDim, AShellBetweenTwoWalls) {
  const int dim = GetParam();
  const double r_inner = 1230.0 / 6371.0, r_out = dim == 2 ? 1.2 : 1.4;
  Mesh parent(dim == 2 ? "../data/earth_innercore_2d.msh"
                       : "../data/earth_innercore_3d.msh",
              1, 1);
  Array<int> body_attr({1, 3}), complement_attr({2, 4}), cavity_attr({2});
  SubMesh body = SubMesh::CreateFromDomain(parent, body_attr);
  SubMesh complement = SubMesh::CreateFromDomain(parent, complement_attr);
  H1_FECollection fec(2, dim);
  FiniteElementSpace fes_u(&body, &fec, dim), fes_c(&complement, &fec, dim);
  RadialContinuationOptions options;
  options.inner_wall_radius = r_inner;
  auto E = NewRadialContinuation(fes_u, fes_c, cavity_attr, kRc, 1.0, r_out,
                                 options);
  Nodes nodes(fes_c);
  auto in_shell = [&](int i) {
    const double r = nodes.Radius(i);
    return r > r_inner * (1.0 + 1e-9) && r < kRc * (1.0 - 1e-9);
  };
  auto weight = [&](int i) {
    return (nodes.Radius(i) - r_inner) / (kRc - r_inner);
  };
  GridFunction u(&fes_u), U(&fes_c);

  // A constant on the inner core and another on the mantle: a node of
  // the shell takes them by its place between the walls.
  Vector c_inner(dim), c_mantle(dim);
  c_inner = 0.3;
  c_inner(0) = -0.2;
  c_mantle = -0.5;
  c_mantle(0) = 0.7;
  VectorFunctionCoefficient two(dim, [&](const Vector& x, Vector& v) {
    v = x.Norml2() < 0.5 * (r_inner + kRc) ? c_inner : c_mantle;
  });
  u.ProjectCoefficient(two);
  E->Mult(u, U);
  double worst = 0.0;
  int shell_nodes = 0;
  for (int i = 0; i < fes_c.GetNDofs(); i++) {
    if (!in_shell(i)) {
      continue;
    }
    shell_nodes++;
    const double a = weight(i);
    for (int d = 0; d < dim; d++) {
      worst = std::max(worst, std::abs(U(fes_c.DofToVDof(i, d)) -
                                       (a * c_mantle(d) +
                                        (1.0 - a) * c_inner(d))));
    }
  }
  EXPECT_GT(shell_nodes, 0);
  EXPECT_LT(worst, 1e-12);

  // A rigid motion of the two solids together is continued rigidly: a
  // translation exactly, a rotation to the projections' small push into
  // the solids (a part in a thousand of the radius).
  VectorFunctionCoefficient rigid(dim, RigidField);
  GridFunction exact(&fes_c);
  u.ProjectCoefficient(rigid);
  exact.ProjectCoefficient(rigid);
  E->Mult(u, U);
  worst = 0.0;
  for (int i = 0; i < fes_c.GetNDofs(); i++) {
    if (!in_shell(i)) {
      continue;
    }
    for (int d = 0; d < dim; d++) {
      const int v = fes_c.DofToVDof(i, d);
      worst = std::max(worst, std::abs(U(v) - exact(v)));
    }
  }
  EXPECT_LT(worst, 3e-3);

  // The trace is copied on both walls and on the surface.
  VectorFunctionCoefficient smooth(
      dim, [](const Vector& x, Vector& v) { SmoothField(x, v, 1.0, 0.3); });
  u.ProjectCoefficient(smooth);
  E->Mult(u, U);
  FiniteElementSpace parent_fes(&parent, &fec, dim);
  SubMeshDofInjection inj_c(fes_c, parent_fes), inj_b(fes_u, parent_fes);
  auto J = NewSubMeshPairingMatrix(inj_c, inj_b);
  Vector trace(fes_c.GetVSize());
  J->Mult(u, trace);
  int on_inner = 0, on_outer = 0;
  worst = 0.0;
  for (int i = 0; i < fes_c.GetNDofs(); i++) {
    const int v = fes_c.DofToVDof(i, 0);
    if (J->RowSize(v) == 0) {
      continue;
    }
    const double r = nodes.Radius(i);
    on_inner += std::abs(r - r_inner) < 1e-3 ? 1 : 0;
    on_outer += std::abs(r - kRc) < 1e-3 ? 1 : 0;
    for (int d = 0; d < dim; d++) {
      const int w = fes_c.DofToVDof(i, d);
      worst = std::max(worst, std::abs(U(w) - trace(w)));
    }
  }
  EXPECT_GT(on_inner, 0);
  EXPECT_GT(on_outer, 0);
  EXPECT_LT(worst, 1e-14);
}

TEST_P(RadialContinuationDim, RigidRule) {
  const int dim = GetParam();
  RadialContinuationOptions options;
  options.rigid_cavity = true;
  Shell s(dim, 2, 0, options), plain(dim, 2);
  Nodes nodes(s.fes_c);

  // A rigid motion of the body is the same rigid motion in the cavity.
  VectorFunctionCoefficient rigid(dim, RigidField);
  GridFunction u(&s.fes_u), U(&s.fes_c), exact(&s.fes_c);
  u.ProjectCoefficient(rigid);
  exact.ProjectCoefficient(rigid);
  s.E->Mult(u, U);
  double worst = 0.0, tapered = 0.0;
  GridFunction U_plain(&plain.fes_c);
  plain.E->Mult(u, U_plain);
  for (int i = 0; i < s.fes_c.GetNDofs(); i++) {
    if (nodes.Radius(i) > kRc * (1.0 + 1e-9)) {
      continue;
    }
    for (int d = 0; d < dim; d++) {
      const int v = s.fes_c.DofToVDof(i, d);
      worst = std::max(worst, std::abs(U(v) - exact(v)));
      tapered = std::max(tapered, std::abs(U_plain(v) - exact(v)));
    }
  }
  EXPECT_LT(worst, 1e-12);
  EXPECT_GT(tapered, 0.1);  // the tapered rule does not

  // The buffer is the same under either rule.
  VectorFunctionCoefficient smooth(
      dim, [](const Vector& x, Vector& v) { SmoothField(x, v, 1.0, 0.3); });
  u.ProjectCoefficient(smooth);
  s.E->Mult(u, U);
  plain.E->Mult(u, U_plain);
  worst = 0.0;
  for (int i = 0; i < s.fes_c.GetNDofs(); i++) {
    if (nodes.Radius(i) < 1.0 - 1e-9) {
      continue;
    }
    for (int d = 0; d < dim; d++) {
      const int v = s.fes_c.DofToVDof(i, d);
      worst = std::max(worst, std::abs(U(v) - U_plain(v)));
    }
  }
  EXPECT_EQ(worst, 0.0);
}

INSTANTIATE_TEST_SUITE_P(Dims, RadialContinuationDim, testing::Values(2, 3));

TEST(ShellWithCavity, ReferenceWithoutLoad) {
  Shell s(2, 2);
  auto p = s.Problem();
  Vector r_u, r_zeta;
  p->Residual(r_u, r_zeta);
  EXPECT_LT(r_u.Normlinf(), 1e-12);
  EXPECT_LT(r_zeta.Normlinf(), 1e-12);
  ASSERT_TRUE(p->Solve());
  EXPECT_EQ(p->Iterations(), 1);
  EXPECT_LT(p->Displacement().Normlinf(), 1e-12);
}

class ShellDerivatives : public testing::TestWithParam<bool> {};

TEST_P(ShellDerivatives, ResidualAndTangentByDifferences) {
  RadialContinuationOptions options;
  options.rigid_cavity = GetParam();
  Shell s(2, 2, 0, options);
  const int dim = 2;
  FunctionCoefficient sigma([](const Vector& x) {
    return 0.03 * (1.0 + 0.5 * Degree2Load(x));
  });
  auto p = s.Problem(&sigma);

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
  FunctionCoefficient psi_c([](const Vector& x) {
    return std::sin(0.8 * x[0] + 1.9 * x[1]);
  });
  GridFunction u0(&s.fes_u), v(&s.fes_u), w(&s.fes_u);
  GridFunction z0(&s.fes_zeta), chi(&s.fes_zeta), psi(&s.fes_zeta);
  u0.ProjectCoefficient(u_c);
  v.ProjectCoefficient(v_c);
  w.ProjectCoefficient(w_c);
  z0.ProjectCoefficient(z_c);
  z0 += p->ReferencePotential();
  chi.ProjectCoefficient(chi_c);
  psi.ProjectCoefficient(psi_c);

  auto set = [&](double step, const GridFunction& du, const GridFunction& dz) {
    p->Displacement() = u0;
    p->Displacement().Add(step, du);
    p->Potential() = z0;
    p->Potential().Add(step, dz);
  };
  // A smaller step than the solid ball's test takes: the continuation of
  // the directions into the cavity has large gradients, and the
  // difference formula's remainder at 1e-4 is 1e-8.
  const double h = 1e-5;
  auto derivative = [&](const GridFunction& du, const GridFunction& dz,
                        auto&& value) {
    auto at = [&](double step) {
      set(step, du, dz);
      return value();
    };
    return (8.0 * (at(h) - at(-h)) - (at(2.0 * h) - at(-2.0 * h))) /
           (12.0 * h);
  };

  set(0.0, v, chi);
  Vector r_u, r_zeta;
  p->Residual(r_u, r_zeta);
  const double pairing = r_u * v + r_zeta * chi;
  const double dE = derivative(v, chi, [&] { return p->Energy(); });
  EXPECT_NEAR(dE, pairing, 1e-8 * std::abs(pairing));

  set(0.0, v, chi);
  Vector k_u, k_zeta;
  p->Tangent().ApplyBlockOperator(w, psi, k_u, k_zeta);
  const double vKw = k_u * v + k_zeta * chi;
  const double dr = derivative(w, psi, [&] {
    Vector a_u, a_zeta;
    p->Residual(a_u, a_zeta);
    return a_u * v + a_zeta * chi;
  });
  EXPECT_NEAR(dr, vKw, 1e-8 * std::abs(vKw));
}

INSTANTIATE_TEST_SUITE_P(Rules, ShellDerivatives, testing::Values(false, true));

// A homogeneous shell between r_c and 1 under a uniform surface mass
// 0.05, against the radial integration of the same problem (no reference
// stress, the residual incremental; rho = G = 1, lambda = mu = 5): u_r at
// the surface and at the wall are -1.260482e-2 and -1.321388e-2, and
// -1.096533e-2 and -1.141569e-2 in the linear problem. On this mesh at
// order 2 they are 0.4 to 0.7% off, and the nonlinear effect 1.7%.
TEST(ShellWithCavity, UniformLoadAgainstTheRadialSolution) {
  Shell s(3, 2);
  ConstantCoefficient sigma(0.05);
  auto first = s.Problem(&sigma);
  first->Options().max_iterations = 1;
  (void)first->Solve();
  auto p = s.Problem(&sigma);
  ASSERT_TRUE(p->Solve());
  const double la = s.MeanNormal(first->Displacement(), s.surface, 1.0);
  const double lb = -s.MeanNormal(first->Displacement(), s.wall, kRc);
  const double na = s.MeanNormal(p->Displacement(), s.surface, 1.0);
  const double nb = -s.MeanNormal(p->Displacement(), s.wall, kRc);
  EXPECT_NEAR(la, -1.096533221e-2, 1e-2 * 1.096533221e-2);
  EXPECT_NEAR(lb, -1.141568812e-2, 1.5e-2 * 1.141568812e-2);
  EXPECT_NEAR(na, -1.260482445e-2, 1.5e-2 * 1.260482445e-2);
  EXPECT_NEAR(nb, -1.321388458e-2, 1.5e-2 * 1.321388458e-2);
  EXPECT_NEAR(na - la, -1.260482445e-2 + 1.096533221e-2,
              4e-2 * (1.260482445e-2 - 1.096533221e-2));
  EXPECT_NEAR(nb - lb, -1.321388458e-2 + 1.141568812e-2,
              4e-2 * (1.321388458e-2 - 1.141568812e-2));
}

// The continuation is a gauge: the degree-2 part of the surface's
// displacement under a degree-2 load in the linear problem (the first
// iteration from the reference), with the tapers' powers 1 and 2 in the
// buffer and 2 and 3 in the cavity.
TEST(ShellWithCavity, TwoContinuationsAgree) {
  double difference[2];
  for (int refinements = 0; refinements < 2; refinements++) {
    double observable[2];
    for (int k = 0; k < 2; k++) {
      RadialContinuationOptions options;
      options.taper_power = 1.0 + k;
      options.cavity_taper_power = 2.0 + k;
      Shell s(2, 2, refinements, options);
      FunctionCoefficient sigma([](const Vector& x) {
        return 0.05 * (1.0 + 0.5 * Degree2Load(x));
      });
      auto p = s.Problem(&sigma);
      p->Options().max_iterations = 1;
      (void)p->Solve();
      LinearForm degree2(&s.fes_u);
      FunctionCoefficient Y(Degree2Load);
      degree2.AddBoundaryIntegrator(new VectorBoundaryFluxLFIntegrator(Y),
                                    s.surface);
      degree2.Assemble();
      observable[k] = degree2(p->Displacement());
    }
    difference[refinements] =
        std::abs(observable[1] / observable[0] - 1.0);
  }
  EXPECT_LT(difference[0], 1e-2);
  EXPECT_LT(difference[1], 0.5 * difference[0]);
}

// A rigid translation t of the body, with the potential adjusted to
// first order where the continuation does not follow it,
// zeta = zeta_0 + (E t - t) . grad Phi_0 (in the cavity the reference's
// gravity is zero, so that the cavity enters at second order only). One
// correction from that state against the translation.
TEST(ShellWithCavity, RigidTranslationIsNearlyASolution) {
  double ratio[2];
  for (int refinements = 0; refinements < 2; refinements++) {
    Shell s(2, 2, refinements);
    const int dim = 2;
    auto p = s.Problem();
    const GridFunction zeta0(p->ReferencePotential());
    Vector t(dim);
    t(0) = 6e-4;
    t(1) = 8e-4;
    VectorConstantCoefficient t_c(t);
    GridFunction u(&s.fes_u), U(&s.fes_c);
    u.ProjectCoefficient(t_c);
    s.E->Mult(u, U);
    Nodes nodes(s.fes_c);
    const double mass = std::numbers::pi * kRho * (1.0 - kRc * kRc);
    FiniteElementSpace fes_cs(&s.complement, &s.fec);
    GridFunction z1(&fes_cs);
    for (int i = 0; i < fes_cs.GetNDofs(); i++) {
      const double r = nodes.Radius(i);
      double dot = 0.0;
      for (int d = 0; d < dim; d++) {
        const int vd = s.fes_c.DofToVDof(i, d);
        dot += (U(vd) - t(d)) * nodes.x(vd);
      }
      // g_0 = 2 G M / r outside the shell, zero in the cavity.
      z1(i) = r > 0.5 * (kRc + 1.0) ? 2.0 * kG * mass / r * dot / r : 0.0;
    }
    GridFunction z(&s.fes_zeta);
    z = 0.0;
    s.complement.Transfer(z1, z);
    z += zeta0;
    p->Displacement() = u;
    p->Potential() = z;
    p->Options().max_iterations = 1;
    (void)p->Solve();
    GridFunction none(&s.fes_u);
    none = 0.0;
    ratio[refinements] = p->Corrections()[0] / none.ComputeL2Error(t_c);
  }
  EXPECT_LT(ratio[0], 1e-4);
  EXPECT_LT(ratio[1], 0.2 * ratio[0]);
}
