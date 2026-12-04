#include "EquilibriumPotentialTestCommon.hpp"
#include "TestCommon.hpp"

/*
  Gates for the equilibrium state of a body whose shape is a mapping of
  the mesh (AssembleReferenceLoad and ReferenceEquilibriumStress with a
  Diffeomorphism), against the same body with its shape in the mesh's
  nodes.

  One body is given twice. The canned spherical ball with a fluid core
  and a buffer (data/spherical_fluid_core_buffer_{2d,3d}.mesh) is the
  reference; a shape of five per cent, an elliptical part and in three
  dimensions an oblate one, tapered to nothing across the buffer, is
  given by a formula. The mapping is the formula's nodal interpolant on
  the reference mesh; the other description is a copy of the mesh with
  its nodes moved by the same formula. The image of the first is then
  the second element by element, the two are one discrete problem, and
  they agree to the solvers' tolerances:

  - the potential, degree of freedom by degree of freedom;
  - the loads and the unit-pressure loads, as dual vectors (one
    continuation for both, the harmonic one of the moved mesh: a
    continuation is a linear map of the degrees of freedom, and the
    mapped description takes any);
  - the datum, its second derivative, the stress norm, the velocity;
  - the stress: the mapped description returns the pull-back
    J F^{-1} T F^{-T}, compared with the other's T through F.

  And with an applied potential (a rotating body): the same, with the
  potential composed with the mapping.
*/

namespace {

using namespace equilibrium_potential_test;

std::string MeshName(int dim) {
  return "../data/spherical_fluid_core_buffer_" + std::to_string(dim) +
         "d.mesh";
}

// The shape: xi = x (1 + eps t(r) q(x)), q a harmonic quadratic, t one in
// the body and falling to zero across the buffer.
constexpr real_t kEps = 0.05;

void Shape(const Vector& x, Vector& xi) {
  const int dim = x.Size();
  const real_t r = x.Norml2();
  real_t q = x(0) * x(0) - x(1) * x(1);
  if (dim == 3) {
    q = 0.5 * q + 0.5 * (2.0 * x(2) * x(2) - x(0) * x(0) - x(1) * x(1));
  }
  const real_t outer = OuterRadius(dim);
  const real_t s = (outer - r) / (outer - 1.0);
  const real_t t = r <= 1.0 ? 1.0 : (r >= outer ? 0.0 : s * s);
  xi = x;
  xi *= 1.0 + kEps * t * q;
}

void Shift(const Vector& x, Vector& h) {
  Shape(x, h);
  h -= x;
}

struct Body {
  int dim;
  Mesh parent;
  Array<int> body_attr{2}, complement_attr{1, 3}, core{1};
  SubMesh body, complement;
  H1_FECollection fec, fec_p;
  FiniteElementSpace fes_zeta, fes_u, fes_c, fes_p, fes_x;

  static Mesh Load(int dim, bool moved) {
    Mesh mesh(MeshName(dim).c_str(), 1, 1);
    if (moved) {
      mesh.Transform(Shape);
    }
    return mesh;
  }

  Body(int dim_, bool moved)
      : dim(dim_),
        parent(Load(dim_, moved)),
        body(SubMesh::CreateFromDomain(parent, body_attr)),
        complement(SubMesh::CreateFromDomain(parent, complement_attr)),
        fec(2, dim_),
        fec_p(1, dim_),
        fes_zeta(&parent, &fec),
        fes_u(&body, &fec, dim_),
        fes_c(&complement, &fec, dim_),
        fes_p(&body, &fec_p),
        fes_x(&parent, &fec, dim_) {}
};

real_t RelDiff(const Vector& a, const Vector& b) {
  Vector d(a);
  d -= b;
  return d.Norml2() / b.Norml2();
}

struct Numbers {
  Vector potential, load, unit, velocity, pressure, stress;
  real_t datum = 0.0, hessian = 0.0, norm = 0.0, flux = 0.0;
};

// The equilibrium state on `b`, the body its image under `map` (or
// itself). `omega2` is the square of a rotation rate about the last
// axis (the axis out of the plane in two dimensions).
Numbers Solve(Body& b, const Operator& E, Diffeomorphism* map,
              real_t omega2) {
  Numbers n;
  Radial model = Model(b.dim);
  TabulatedProfile profile = ModelProfile(model);
  auto rho_physical = MantleDensity();
  // Per unit volume of the mesh.
  std::unique_ptr<JacobianCoefficient> jacobian;
  std::unique_ptr<ProductCoefficient> rho_mesh;
  Coefficient* rho = &rho_physical;
  if (map) {
    jacobian = std::make_unique<JacobianCoefficient>(*map);
    rho_mesh = std::make_unique<ProductCoefficient>(*jacobian, rho_physical);
    rho = rho_mesh.get();
  }
  // The centrifugal potential and its gradient at a point of space.
  const int dim = b.dim;
  auto psi_at = [omega2, dim](const Vector& x) {
    real_t s2 = x(0) * x(0) + x(1) * x(1);
    (void)dim;
    return -0.5 * omega2 * s2;
  };
  auto grad_at = [omega2, dim](const Vector& x, Vector& g) {
    g.SetSize(dim);
    g = 0.0;
    g(0) = -omega2 * x(0);
    g(1) = -omega2 * x(1);
  };
  FunctionCoefficient psi_plain(psi_at);
  VectorFunctionCoefficient grad_plain(dim, grad_at);
  std::unique_ptr<TransformedFunctionCoefficient> psi_mapped;
  std::unique_ptr<TransformedVectorFunctionCoefficient> grad_mapped;
  Coefficient* psi = &psi_plain;
  VectorCoefficient* grad = &grad_plain;
  if (map) {
    psi_mapped = std::make_unique<TransformedFunctionCoefficient>(*map, psi_at);
    grad_mapped = std::make_unique<TransformedVectorFunctionCoefficient>(
        *map, grad_at);
    psi = psi_mapped.get();
    grad = grad_mapped.get();
  }

  EquilibriumPotential potential(b.fes_zeta, *rho,
                                 std::vector<ProfileRegion>{{b.core, &profile}},
                                 kG, DtNDegree(b.dim), map);
  if (omega2 > 0.0) {
    potential.SetAppliedPotential(*psi);
  }
  Vector start(1);
  start = 2.0;
  potential.SetStartFromDensities(start);
  EXPECT_TRUE(potential.Solve());
  n.potential = potential.Potential();

  AppliedPotential applied{psi, grad, rho};
  ReferenceLoad load = AssembleReferenceLoad(
      b.fes_u, b.fes_c, E, potential.Potential(), kG, {{b.core, &profile}},
      nullptr, omega2 > 0.0 ? &applied : nullptr, map);
  n.load = load.load;
  n.unit = load.unit_pressure[0];

  RigidBalanceOptions quiet;
  quiet.warn = 1.0;
  ReferenceEquilibriumStress stress(b.fes_u, b.fes_p, load, nullptr, nullptr,
                                    false, nullptr, quiet, map);
  n.datum = stress.OptimalData()(0);
  n.hessian = stress.DatumHessian()(0, 0);
  n.norm = stress.StressNorm();
  n.flux = stress.Fluxes()(0);
  n.velocity = stress.Velocity();
  n.pressure = stress.Pressure();

  // The stress in the body at the rule's points: the mapped description
  // returns S = J F^{-1} T F^{-T}, so T = F S F^T / J.
  DenseMatrix S, F, FS, T0;
  std::vector<real_t> samples;
  for (int e = 0; e < b.body.GetNE(); e++) {
    auto* T = b.body.GetElementTransformation(e);
    const auto& rule = IntRules.Get(T->GetGeometryType(), 4);
    for (int q = 0; q < rule.GetNPoints(); q++) {
      const auto& ip = rule.IntPoint(q);
      T->SetIntPoint(&ip);
      stress.Eval(S, *T, ip);
      if (map) {
        T->SetIntPoint(&ip);
        map->EvalGradient(F, *T, ip);
        FS.SetSize(dim);
        Mult(F, S, FS);
        T0.SetSize(dim);
        MultABt(FS, F, T0);
        T0 *= 1.0 / F.Det();
      } else {
        T0 = S;
      }
      for (int i = 0; i < dim; i++) {
        for (int k = 0; k < dim; k++) {
          samples.push_back(T0(i, k));
        }
      }
    }
  }
  n.stress.SetSize(static_cast<int>(samples.size()));
  for (int i = 0; i < n.stress.Size(); i++) {
    n.stress(i) = samples[i];
  }
  return n;
}

struct Pair {
  Body sphere, shaped;
  GridFunction h_parent, h_body, h_complement;
  IdentityDiffeomorphism identity;
  DisplacedDiffeomorphism map;
  HarmonicContinuation E;

  explicit Pair(int dim)
      : sphere(dim, false),
        shaped(dim, true),
        h_parent(&sphere.fes_x),
        h_body(&sphere.fes_u),
        h_complement(&sphere.fes_c),
        identity(dim),
        map(identity),
        E(shaped.fes_u, shaped.fes_c) {
    // The shape's nodal interpolant on each mesh.
    VectorFunctionCoefficient shift(dim, Shift);
    h_parent.ProjectCoefficient(shift);
    h_body.ProjectCoefficient(shift);
    h_complement.ProjectCoefficient(shift);
    map.AddField(h_parent);
    map.AddField(h_body);
    map.AddField(h_complement);
  }
};

void Compare(const Numbers& mapped, const Numbers& moved, real_t tol) {
  EXPECT_LT(RelDiff(mapped.potential, moved.potential), tol);
  EXPECT_LT(RelDiff(mapped.load, moved.load), tol);
  EXPECT_LT(RelDiff(mapped.unit, moved.unit), tol);
  EXPECT_LT(RelDiff(mapped.velocity, moved.velocity), 1e3 * tol);
  EXPECT_NEAR(mapped.datum / moved.datum, 1.0, tol);
  EXPECT_NEAR(mapped.hessian / moved.hessian, 1.0, 1e3 * tol);
  EXPECT_NEAR(mapped.norm / moved.norm, 1.0, 1e3 * tol);
  EXPECT_LT(RelDiff(mapped.pressure, moved.pressure), 1e3 * tol);
  EXPECT_LT(RelDiff(mapped.stress, moved.stress), 1e3 * tol);
  std::cout << "potential " << RelDiff(mapped.potential, moved.potential)
            << ", load " << RelDiff(mapped.load, moved.load) << ", unit "
            << RelDiff(mapped.unit, moved.unit) << ", velocity "
            << RelDiff(mapped.velocity, moved.velocity) << ", pressure "
            << RelDiff(mapped.pressure, moved.pressure) << ", datum "
            << mapped.datum / moved.datum - 1.0 << ", hessian "
            << mapped.hessian / moved.hessian - 1.0 << ", norm "
            << mapped.norm / moved.norm - 1.0 << " (norm " << moved.norm
            << "), stress " << RelDiff(mapped.stress, moved.stress)
            << "\n";
}

class MappedDim : public testing::TestWithParam<int> {};

TEST_P(MappedDim, AgreesWithTheShapeInTheNodes) {
  const int dim = GetParam();
  Pair p(dim);
  // The premise: the mapping's image is the moved mesh, point by point.
  {
    real_t worst = 0.0;
    Vector xi, x;
    for (int e = 0; e < p.sphere.parent.GetNE(); e++) {
      auto* T = p.sphere.parent.GetElementTransformation(e);
      auto* Ts = p.shaped.parent.GetElementTransformation(e);
      const auto& rule = IntRules.Get(T->GetGeometryType(), 4);
      for (int q = 0; q < rule.GetNPoints(); q++) {
        const auto& ip = rule.IntPoint(q);
        T->SetIntPoint(&ip);
        p.map.Eval(xi, *T, ip);
        Ts->Transform(ip, x);
        xi -= x;
        worst = std::max(worst, xi.Normlinf());
      }
    }
    EXPECT_LT(worst, 1e-13);
  }
  const Numbers moved = Solve(p.shaped, p.E, nullptr, 0.0);
  const Numbers mapped = Solve(p.sphere, p.E, &p.map, 0.0);
  // Not a body in hydrostatic balance: the comparison is of a stress
  // that is there.
  EXPECT_GT(moved.norm, 1e-3);
  Compare(mapped, moved, 1e-12);
}

TEST_P(MappedDim, AgreesWhenTheBodyRotates) {
  const int dim = GetParam();
  Pair p(dim);
  const real_t omega2 = 0.3;
  const Numbers moved = Solve(p.shaped, p.E, nullptr, omega2);
  const Numbers mapped = Solve(p.sphere, p.E, &p.map, omega2);
  Compare(mapped, moved, 1e-12);
  // And the rotation is seen.
  const Numbers still = Solve(p.shaped, p.E, nullptr, 0.0);
  EXPECT_GT(std::abs(moved.datum / still.datum - 1.0), 1e-3);
}

TEST_P(MappedDim, TheRadialContinuationServesAMappedBody) {
  // What the mapping is for: the walls are spheres in the mesh though
  // not in space, and the radial continuation, which has no meaning on
  // the moved mesh, serves the mapped body. Against the harmonic
  // continuation the state differs by the discretisation's error, a
  // continuation being a gauge in the continuum.
  const int dim = GetParam();
  Pair p(dim);
  auto radial = NewRadialContinuation(p.sphere.fes_u, p.sphere.fes_c,
                                      p.sphere.core, kRc, kR,
                              OuterRadius(dim));
  const Numbers harmonic = Solve(p.sphere, p.E, &p.map, 0.0);
  const Numbers by_radius = Solve(p.sphere, *radial, &p.map, 0.0);
  std::cout << "radial against harmonic: datum "
            << by_radius.datum / harmonic.datum - 1.0 << ", norm "
            << by_radius.norm / harmonic.norm - 1.0 << ", stress "
            << RelDiff(by_radius.stress, harmonic.stress) << "\n";
  EXPECT_NEAR(by_radius.datum / harmonic.datum, 1.0, dim == 2 ? 1e-4 : 1e-3);
  EXPECT_NEAR(by_radius.norm / harmonic.norm, 1.0, dim == 2 ? 1e-2 : 5e-2);
  EXPECT_LT(RelDiff(by_radius.stress, harmonic.stress), dim == 2 ? 1e-2 : 5e-2);
}

INSTANTIATE_TEST_SUITE_P(Dims, MappedDim, testing::Values(2, 3));

}  // namespace
