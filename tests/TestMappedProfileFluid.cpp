#include "EquilibriumPotentialTestCommon.hpp"
#include "MixedProblemTestCommon.hpp"
#include "TestCommon.hpp"

/*
  Gates for the deformation classes with a profile fluid on a body whose
  shape is a mapping of the mesh: the linear referential class
  (SetProfileFluid with the rheology's equilibrium mapping) and the
  nonlinear class (its `equilibrium` argument), against the same body
  with its shape in the mesh's nodes.

  One body is given twice, as in TestMappedReferenceState. The canned
  spherical ball with a fluid core and a buffer is the reference of
  labels. The shape is a formula: the core and its wall made elliptical
  by five per cent (in three dimensions with an oblate part as well),
  the change falling to nothing across the mantle, so that the wall of
  the fluid is not a sphere and the surface is one. The mapping is the
  formula's nodal interpolant on the reference mesh; the other
  description is a copy of the mesh with its nodes moved by the formula.
  The image of the first is the second element by element, the two are
  one discrete problem, and they agree to the solvers' tolerances.

  The body is not one of a formula's hydrostatic balance: its
  equilibrium potential is solved for, the solid's stress is the
  computed equilibrium stress of that state (ReferenceEquilibriumStress),
  with its own pressure datum, and the response to a surface load
  without a symmetry of the shape's is what is compared: the
  displacement and the potential, degree of freedom by degree of
  freedom, and the shift of the fluid's levels. One continuation serves
  both, the radial one of the reference mesh: a continuation is a
  linear map of the degrees of freedom, and the radial one has a
  meaning only on the sphere.

  That the shape is seen: the response differs from the spherical
  body's by a few per cent. And with the fluid's border eliminated in
  place of the fields the solution is the same; on this body the
  border is in every part of the load, the wall being no level of a
  sphere's symmetry.

  And a body with an inner core, in two dimensions: the inner core and
  the fluid's outer wall elliptical by different amounts, the fluid a
  shell between two walls that are not circles, continued through from
  both. The same agreement of the two descriptions, for both classes.
  On such a body the inner core's rotation is no symmetry: turning it
  against the mantle's figure costs energy, by the square of the
  shapes. It is left free here, and the solve finds it; with it
  removed (AddRegionRotations, which is for a spherical body) the
  solution is another, the body held from turning.
*/

namespace {

using namespace equilibrium_potential_test;

constexpr real_t kLambda = 5.0, kMu = 5.0;
constexpr real_t kEps = 0.05;

std::string MeshName(int dim) {
  return "../data/spherical_fluid_core_buffer_" + std::to_string(dim) +
         "d.mesh";
}

// xi = x (1 + eps t(r) q(x)), q a harmonic quadratic, t one in the core
// and at its wall and falling to zero at the surface.
void Shape(const Vector& x, Vector& xi) {
  const int dim = x.Size();
  const real_t r = x.Norml2();
  real_t q = x(0) * x(0) - x(1) * x(1);
  if (dim == 3) {
    q = 0.5 * q + 0.5 * (2.0 * x(2) * x(2) - x(0) * x(0) - x(1) * x(1));
  }
  const real_t s = (kR - r) / (kR - kRc);
  const real_t t = r <= kRc ? 1.0 : (r >= kR ? 0.0 : s * s);
  xi = x;
  xi *= 1.0 + kEps * t * q;
}

// A body with an inner core (the canned disc, attributes 1 the inner
// core, 2 the fluid shell, 3 the mantle, 4 the buffer): the inner core
// and the fluid's outer wall elliptical along one axis, by different
// amounts, the change of one into the other across the shell, and
// nothing at the surface. One axis for both: an inner core floats in
// balance, and with the ellipses turned from each other the mantle's
// figure would put a torque on it (the equilibrium stress is then
// refused, its load on the inner core not being balanced).
constexpr real_t kInner = 1230.0 / 6371.0, kWall = 3483.0 / 6371.0;

void InnerCoreShape(const Vector& x, Vector& xi) {
  const real_t r = x.Norml2();
  const real_t q0 = x(0) * x(0) - x(1) * x(1);
  const real_t q1 = 0.6 * q0;
  real_t change = 0.0;
  if (r <= kInner) {
    change = q0 / (kInner * kInner);
  } else if (r <= kWall) {
    const real_t t = (r - kInner) / (kWall - kInner);
    change = ((1.0 - t) * q0 + t * q1) / (r * r);
  } else if (r < kR) {
    const real_t t = (kR - r) / (kR - kWall);
    change = t * t * q1 / (r * r);
  }
  xi = x;
  xi *= 1.0 + kEps * change;
}

// The radial model the inner core's body is near: the fluid's density
// linear in the square of the radius, and gravity from the mass within.
struct InnerCoreModel {
  static constexpr real_t kRhoInner = 3.0, kRhoMantle = 1.0;
  static constexpr real_t kRhoFluidInner = 2.4, kRhoFluidOuter = 1.8;
  static real_t FluidDensity(real_t r) {
    const real_t t = (r * r - kInner * kInner) / (kWall * kWall - kInner * kInner);
    return kRhoFluidInner + (kRhoFluidOuter - kRhoFluidInner) * t;
  }
  static real_t Gravity(real_t r) {
    const int dim = 2;
    auto power = [](real_t x, int n) { return std::pow(x, n) / n; };
    const real_t slope = (kRhoFluidOuter - kRhoFluidInner) /
                         (kWall * kWall - kInner * kInner);
    const real_t level = kRhoFluidInner - slope * kInner * kInner;
    real_t m = kRhoInner * power(std::min(r, kInner), dim);
    if (r > kInner) {
      const real_t x = std::min(r, kWall);
      m += level * (power(x, dim) - power(kInner, dim)) +
           slope * (power(x, dim + 2) - power(kInner, dim + 2));
    }
    if (r > kWall) {
      m += kRhoMantle * (power(r, dim) - power(kWall, dim));
    }
    return r > 0.0 ? 4.0 * M_PI * kG * m / r : 0.0;
  }
  // The fluid's density against the model's level (zero on the outer
  // circle).
  static TabulatedProfile Profile(real_t outer) {
    auto level = [&](real_t r) {
      const int n = 400;
      real_t sum = 0.0;
      for (int i = 0; i < n; i++) {
        const real_t a = r + (kR - r) * i / n, b = r + (kR - r) * (i + 1) / n;
        sum += (b - a) *
               (Gravity(a) + 4.0 * Gravity(0.5 * (a + b)) + Gravity(b)) / 6.0;
      }
      return -Gravity(kR) * std::log(outer) - sum;
    };
    std::vector<real_t> levels, densities;
    const int table = 800;
    for (int i = 0; i <= table; i++) {
      const real_t r = std::sqrt(
          kInner * kInner + (kWall * kWall - kInner * kInner) * i / table);
      levels.push_back(level(r));
      densities.push_back(FluidDensity(r));
    }
    return TabulatedProfile(levels, densities);
  }
  static PWConstCoefficient SolidDensity() {
    Vector values(4);
    values = 0.0;
    values(0) = kRhoInner;
    values(2) = kRhoMantle;
    return PWConstCoefficient(values);
  }
};

real_t InnerCoreLoad(const Vector& x) {
  const real_t r = x.Norml2();
  const real_t c = (std::cos(1.1) * x(0) + std::sin(1.1) * x(1)) / r;
  return 0.02 * (1.0 + 0.4 * x(0) / r + 0.5 * (2.0 * c * c - 1.0));
}

// A load with no symmetry of the shape's, on the surface, which the
// shape leaves a sphere.
real_t Load(const Vector& x) {
  const real_t r = x.Norml2();
  const real_t c = (std::cos(0.4) * x(0) + std::sin(0.4) * x(1)) / r;
  return 0.02 * (1.0 + 0.3 * x(x.Size() - 1) / r + 0.5 * (2.0 * c * c - 1.0));
}

// A body's description: its mesh and its parts, its shape, its model,
// its load.
struct Spec {
  std::string mesh;
  Array<int> body_attr, complement_attr, core, inner;
  void (*shape)(const Vector&, Vector&);
  real_t wall, inner_wall, outer;
  real_t lambda, mu, start;
  std::function<TabulatedProfile()> profile;
  std::function<PWConstCoefficient()> density;
  real_t (*load)(const Vector&);
  // The solid's connected components, where it has more than one.
  std::vector<Array<int>> components;
};

Spec CoreSpec(int dim) {
  return Spec{MeshName(dim), Array<int>({2}), Array<int>({1, 3}),
              Array<int>({1}), Array<int>(), Shape, kRc, 0.0,
              OuterRadius(dim), kLambda, kMu, 2.0,
              [dim] { return ModelProfile(Model(dim)); },
              [] { return MantleDensity(); }, Load, {}};
}

Spec InnerCoreSpec() {
  const std::string name = self_grav_test::ThreeLayerMeshFile(2);
  Mesh mesh(name.c_str(), 1, 1);
  Vector lo, hi;
  mesh.GetBoundingBox(lo, hi);
  const real_t outer = hi.Normlinf();
  return Spec{name, Array<int>({1, 3}), Array<int>({2, 4}), Array<int>({2}),
              Array<int>({1}), InnerCoreShape, kWall, kInner, outer, 12.0,
              12.0, 2.1, [outer] { return InnerCoreModel::Profile(outer); },
              [] { return InnerCoreModel::SolidDensity(); }, InnerCoreLoad,
              {Array<int>({1}), Array<int>({3})}};
}

struct Body {
  int dim;
  Mesh parent;
  Array<int> body_attr, complement_attr, core;
  SubMesh body, complement;
  H1_FECollection fec, fec_p;
  FiniteElementSpace fes_zeta, fes_u, fes_c, fes_p, fes_x;
  Array<int> surface;

  static Mesh LoadMesh(const Spec& spec, bool moved) {
    Mesh mesh(spec.mesh.c_str(), 1, 1);
    if (moved) {
      mesh.Transform(spec.shape);
    }
    return mesh;
  }

  Body(int dim_, bool moved, const Spec& spec)
      : dim(dim_),
        parent(LoadMesh(spec, moved)),
        body_attr(spec.body_attr),
        complement_attr(spec.complement_attr),
        core(spec.core),
        body(SubMesh::CreateFromDomain(parent, body_attr)),
        complement(SubMesh::CreateFromDomain(parent, complement_attr)),
        fec(2, dim_),
        fec_p(1, dim_),
        fes_zeta(&parent, &fec),
        fes_u(&body, &fec, dim_),
        fes_c(&complement, &fec, dim_),
        fes_p(&body, &fec_p),
        fes_x(&parent, &fec, dim_),
        surface(body.bdr_attributes.Max()) {
    surface = 0;
    surface[body.bdr_attributes.Max() - 1] = 1;
  }
};

// The sphere, the body with its shape in the nodes, the mapping of the
// first onto the second, and the radial continuation of the sphere.
struct TwoBodies {
  Spec spec;
  Body sphere, shaped;
  GridFunction h_parent, h_body, h_complement;
  IdentityDiffeomorphism identity;
  DisplacedDiffeomorphism map;
  std::unique_ptr<SparseMatrix> E;

  static RadialContinuationOptions Continuation(const Spec& spec) {
    RadialContinuationOptions options;
    options.inner_wall_radius = spec.inner_wall;
    return options;
  }

  explicit TwoBodies(int dim) : TwoBodies(dim, CoreSpec(dim)) {}
  TwoBodies(int dim, const Spec& spec_)
      : spec(spec_),
        sphere(dim, false, spec),
        shaped(dim, true, spec),
        h_parent(&sphere.fes_x),
        h_body(&sphere.fes_u),
        h_complement(&sphere.fes_c),
        identity(dim),
        map(identity),
        E(NewRadialContinuation(sphere.fes_u, sphere.fes_c, sphere.core,
                                spec.wall, kR, spec.outer,
                                Continuation(spec))) {
    VectorFunctionCoefficient shift(
        dim, [this](const Vector& x, Vector& h) {
          spec.shape(x, h);
          h -= x;
        });
    h_parent.ProjectCoefficient(shift);
    h_body.ProjectCoefficient(shift);
    h_complement.ProjectCoefficient(shift);
    map.AddField(h_parent);
    map.AddField(h_body);
    map.AddField(h_complement);
  }
};

real_t RelDiff(const Vector& a, const Vector& b) {
  Vector d(a);
  d -= b;
  return d.Norml2() / b.Norml2();
}

// The stress of the equilibrium about the image of the mesh, at a point
// of the mesh: T = F S F^T / J of the pull-back the mapped description
// of the reference state returns.
class PushedStress : public MatrixCoefficient {
 public:
  PushedStress(int dim, MatrixCoefficient& pulled, Diffeomorphism& map)
      : MatrixCoefficient(dim), pulled_(&pulled), map_(&map) {}
  void Eval(DenseMatrix& K, ElementTransformation& T,
            const IntegrationPoint& ip) override {
    DenseMatrix S, F, FS;
    T.SetIntPoint(&ip);
    pulled_->Eval(S, T, ip);
    T.SetIntPoint(&ip);
    map_->EvalGradient(F, T, ip);
    FS.SetSize(height);
    Mult(F, S, FS);
    K.SetSize(height);
    MultABt(FS, F, K);
    K *= 1.0 / F.Det();
  }

 private:
  MatrixCoefficient* pulled_;
  Diffeomorphism* map_;
};

// The reference state of a body, its image under `map` (or itself):
// the equilibrium potential, the computed stress, the profile with the
// stress's datum, the density per unit volume of the mesh.
struct State {
  TabulatedProfile profile;
  PWConstCoefficient rho_physical;
  std::unique_ptr<JacobianCoefficient> jacobian;
  std::unique_ptr<ProductCoefficient> rho_mesh;
  Coefficient* rho;
  std::unique_ptr<EquilibriumPotential> potential;
  std::unique_ptr<ReferenceEquilibriumStress> stress;
  ConstantCoefficient lambda, mu;
  IsotropicElasticTensorCoefficient Xi;
  std::vector<Array<int>> components;

  State(Body& b, const SparseMatrix& E, Diffeomorphism* map, const Spec& spec)
      : profile(spec.profile()),
        rho_physical(spec.density()),
        rho(&rho_physical),
        lambda(spec.lambda),
        mu(spec.mu),
        Xi(b.dim, lambda, mu) {
    if (map) {
      jacobian = std::make_unique<JacobianCoefficient>(*map);
      rho_mesh = std::make_unique<ProductCoefficient>(*jacobian, rho_physical);
      rho = rho_mesh.get();
    }
    potential = std::make_unique<EquilibriumPotential>(
        b.fes_zeta, *rho, std::vector<ProfileRegion>{{b.core, &profile}}, kG,
        DtNDegree(b.dim), map);
    Vector start(1);
    start = spec.start;
    potential->SetStartFromDensities(start);
    EXPECT_TRUE(potential->Solve());
    ReferenceLoad load = AssembleReferenceLoad(
        b.fes_u, b.fes_c, E, potential->Potential(), kG, {{b.core, &profile}},
        nullptr, nullptr, map);
    RigidBalanceOptions quiet;
    quiet.warn = 1.0;
    components = spec.components;
    stress = std::make_unique<ReferenceEquilibriumStress>(
        b.fes_u, b.fes_p, load, nullptr, nullptr, false,
        components.empty() ? nullptr : &components, quiet, map);
    profile.SetDatum(stress->OptimalData()(0));
  }
};

struct Response {
  Vector u, zeta;
  real_t gamma = 0.0;
  int iterations = 0;
};

// The linear class's response to the load.
// With `hold` the rotations of the spec's inner core are removed.
Response Linear(Body& b, const SparseMatrix& E, Diffeomorphism* map,
                const Spec& spec, bool eliminate_border = false,
                bool hold = false) {
  State s(b, E, map, spec);
  IdentityDiffeomorphism identity(b.dim);
  std::unique_ptr<RelabelledElasticTensorCoefficient> relabelled;
  MatrixCoefficient* C = &s.Xi;
  if (map) {
    relabelled = std::make_unique<RelabelledElasticTensorCoefficient>(
        b.dim, s.Xi, *map);
    C = relabelled.get();
  }
  ReferentialElasticRheology rheology(
      b.dim, *C, *s.stress, map ? *map : static_cast<Diffeomorphism&>(identity));
  GridFunctionCoefficient zeta0(&s.potential->Potential());
  LinearQuasiStaticReferentialSelfGravitatingProblem problem(
      &b.fes_u, &b.fes_zeta, rheology, *s.rho, kG, DtNDegree(b.dim), &zeta0);
  problem.SetProfileFluid(b.fes_c, E, {ProfileRegion{b.core, &s.profile}});
  problem.SetProfileFluidCondensation(eliminate_border);
  if (hold) {
    problem.AddRegionRotations(spec.inner);
  }
  FunctionCoefficient sigma(spec.load);
  problem.SetSurfaceLoad(sigma, b.surface);
  problem.SetRelTol(1e-12);
  problem.AssembleForce(0.0);
  EXPECT_TRUE(problem.Solve());
  Response r;
  r.u = problem.Displacement();
  r.zeta = problem.Potential();
  r.gamma = problem.ProfileFluidShifts()(0);
  r.iterations = problem.LastOuterIterations();
  return r;
}

// The nonlinear class's state under the load.
Response Nonlinear(Body& b, const SparseMatrix& E, Diffeomorphism* map,
                   const Spec& spec, bool eliminate_border = false) {
  State s(b, E, map, spec);
  // The law about the image of the mesh: its stress that of the point's
  // image.
  std::unique_ptr<PushedStress> pushed;
  MatrixCoefficient* T0 = s.stress.get();
  if (map) {
    pushed = std::make_unique<PushedStress>(b.dim, *s.stress, *map);
    T0 = pushed.get();
  }
  QuadraticMaterialLaw law(b.dim, s.Xi, T0);
  NonlinearSelfGravitatingProblem problem(&b.fes_u, &b.fes_zeta, &b.fes_c, E,
                                          law, *s.rho, kG, DtNDegree(b.dim),
                                          map);
  problem.SetProfileFluid({{b.core, &s.profile}}, s.potential->Potential());
  FunctionCoefficient sigma(spec.load);
  problem.SetSurfaceLoad(sigma, b.surface);
  problem.Options().refresh_contraction = 0.0;
  problem.Options().eliminate_fluid_border = eliminate_border;
  EXPECT_TRUE(problem.Solve());
  Response r;
  r.u = problem.Displacement();
  r.zeta = problem.Potential();
  r.zeta -= problem.ReferencePotential();
  r.gamma = problem.LevelShifts()(0);
  r.iterations = problem.Iterations();
  return r;
}

class MappedProfileFluid : public testing::TestWithParam<int> {};

}  // namespace

TEST_P(MappedProfileFluid, TheLinearClassAgreesWithTheShapeInTheNodes) {
  const int dim = GetParam();
  TwoBodies p(dim);
  const Response moved = Linear(p.shaped, *p.E, nullptr, p.spec);
  const Response mapped = Linear(p.sphere, *p.E, &p.map, p.spec);
  const Response sphere = Linear(p.sphere, *p.E, nullptr, p.spec);
  const Response eliminated = Linear(p.sphere, *p.E, &p.map, p.spec, true);
  std::cout << dim << "-D, the linear class: mapped against moved, u "
            << RelDiff(mapped.u, moved.u) << ", zeta "
            << RelDiff(mapped.zeta, moved.zeta) << ", the shift "
            << mapped.gamma / moved.gamma - 1.0 << " (" << moved.gamma
            << "); against the sphere, u " << RelDiff(mapped.u, sphere.u)
            << ", the shift " << mapped.gamma / sphere.gamma - 1.0
            << "; the border eliminated, u " << RelDiff(eliminated.u, mapped.u)
            << "; iterations " << mapped.iterations << " (the fields), "
            << eliminated.iterations << " (the border), " << sphere.iterations
            << " (the sphere, the fields)\n";
  EXPECT_LT(RelDiff(mapped.u, moved.u), 1e-8);
  EXPECT_LT(RelDiff(mapped.zeta, moved.zeta), 1e-8);
  EXPECT_NEAR(mapped.gamma / moved.gamma, 1.0, 1e-8);
  // The shape is seen.
  EXPECT_GT(RelDiff(mapped.u, sphere.u), 5e-3);
  EXPECT_LT(RelDiff(eliminated.u, mapped.u), 1e-8);
  EXPECT_NEAR(eliminated.gamma / mapped.gamma, 1.0, 1e-8);
}

TEST_P(MappedProfileFluid, TheNonlinearClassAgreesWithTheShapeInTheNodes) {
  const int dim = GetParam();
  TwoBodies p(dim);
  const Response moved = Nonlinear(p.shaped, *p.E, nullptr, p.spec);
  const Response mapped = Nonlinear(p.sphere, *p.E, &p.map, p.spec);
  std::cout << dim << "-D, the nonlinear class: mapped against moved, u "
            << RelDiff(mapped.u, moved.u) << ", zeta "
            << RelDiff(mapped.zeta, moved.zeta) << ", the shift "
            << mapped.gamma / moved.gamma - 1.0 << " (" << moved.gamma << "); "
            << mapped.iterations << " and " << moved.iterations
            << " iterations\n";
  EXPECT_LT(RelDiff(mapped.u, moved.u), 1e-7);
  EXPECT_LT(RelDiff(mapped.zeta, moved.zeta), 1e-7);
  EXPECT_NEAR(mapped.gamma / moved.gamma, 1.0, 1e-7);
  EXPECT_EQ(mapped.iterations, moved.iterations);
}

INSTANTIATE_TEST_SUITE_P(Dims, MappedProfileFluid, testing::Values(2, 3));

// An inner core whose shape and the outer wall's are ellipses.
TEST(MappedInnerCore, BothClassesAgreeWithTheShapeInTheNodes) {
  const int dim = 2;
  TwoBodies p(dim, InnerCoreSpec());
  // The inner core free to turn.
  const Response moved = Linear(p.shaped, *p.E, nullptr, p.spec);
  const Response mapped = Linear(p.sphere, *p.E, &p.map, p.spec);
  const Response eliminated = Linear(p.sphere, *p.E, &p.map, p.spec, true);
  // And held.
  const Response moved_held =
      Linear(p.shaped, *p.E, nullptr, p.spec, false, true);
  const Response mapped_held =
      Linear(p.sphere, *p.E, &p.map, p.spec, false, true);
  const Response sphere = Linear(p.sphere, *p.E, nullptr, p.spec, false, true);
  std::cout << "the linear class, the inner core free: mapped against moved, u "
            << RelDiff(mapped.u, moved.u) << ", zeta "
            << RelDiff(mapped.zeta, moved.zeta) << ", the shift "
            << mapped.gamma / moved.gamma - 1.0 << "; the border eliminated, u "
            << RelDiff(eliminated.u, mapped.u) << "; iterations "
            << mapped.iterations << " (the fields), " << eliminated.iterations
            << " (the border)\n  held: mapped against moved, u "
            << RelDiff(mapped_held.u, moved_held.u) << "; " << mapped_held.iterations
            << " iterations; held against free, u "
            << RelDiff(mapped_held.u, mapped.u)
            << "; against the sphere (held, where the rotation is free), u "
            << RelDiff(mapped_held.u, sphere.u) << "\n";
  EXPECT_LT(RelDiff(mapped.u, moved.u), 1e-7);
  EXPECT_LT(RelDiff(mapped.zeta, moved.zeta), 1e-7);
  EXPECT_NEAR(mapped.gamma / moved.gamma, 1.0, 1e-7);
  EXPECT_LT(RelDiff(eliminated.u, mapped.u), 1e-7);
  EXPECT_LT(RelDiff(mapped_held.u, moved_held.u), 1e-8);
  // The shapes are seen.
  EXPECT_GT(RelDiff(mapped_held.u, sphere.u), 5e-3);

  const Response moved_nonlinear = Nonlinear(p.shaped, *p.E, nullptr, p.spec);
  const Response mapped_nonlinear = Nonlinear(p.sphere, *p.E, &p.map, p.spec);
  std::cout << "the nonlinear class, the inner core free: mapped against "
               "moved, u "
            << RelDiff(mapped_nonlinear.u, moved_nonlinear.u) << ", the shift "
            << mapped_nonlinear.gamma / moved_nonlinear.gamma - 1.0 << "; "
            << mapped_nonlinear.iterations << " and "
            << moved_nonlinear.iterations << " iterations\n";
  EXPECT_LT(RelDiff(mapped_nonlinear.u, moved_nonlinear.u), 1e-6);
  EXPECT_NEAR(mapped_nonlinear.gamma / moved_nonlinear.gamma, 1.0, 1e-6);
}
