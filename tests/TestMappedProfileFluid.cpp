#include <chrono>
#include <memory>
#include <functional>

#include "EquilibriumPotentialTestCommon.hpp"
#include "FrameMoveTestCommon.hpp"
#include "MixedProblemTestCommon.hpp"
#include "NonlinearTestCommon.hpp"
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
  // The square of a rate of rotation, about the last axis in three
  // dimensions and the axis out of the plane in two: the body is then
  // one at rest in the frame that turns at it.
  real_t omega2 = 0.0;

  Vector AngularVelocity(int dim) const {
    Vector omega(dim == 3 ? 3 : 1);
    omega = 0.0;
    omega(omega.Size() - 1) = std::sqrt(omega2);
    return omega;
  }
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
  // The centrifugal potential, in space and at the image of the mesh.
  CentrifugalSpatialPotential psi;
  SpatialPotentialCoefficient psi_c;
  SpatialPotentialGradientCoefficient grad_psi_c;
  bool rotating;

  State(Body& b, const SparseMatrix& E, Diffeomorphism* map, const Spec& spec)
      : profile(spec.profile()),
        rho_physical(spec.density()),
        rho(&rho_physical),
        lambda(spec.lambda),
        mu(spec.mu),
        Xi(b.dim, lambda, mu),
        psi(b.dim, spec.AngularVelocity(b.dim)),
        psi_c(psi, map),
        grad_psi_c(b.dim, psi, map),
        rotating(spec.omega2 > 0.0) {
    if (map) {
      jacobian = std::make_unique<JacobianCoefficient>(*map);
      rho_mesh = std::make_unique<ProductCoefficient>(*jacobian, rho_physical);
      rho = rho_mesh.get();
    }
    potential = std::make_unique<EquilibriumPotential>(
        b.fes_zeta, *rho, std::vector<ProfileRegion>{{b.core, &profile}}, kG,
        DtNDegree(b.dim), map);
    if (rotating) {
      potential->SetAppliedPotential(psi_c);
    }
    Vector start(1);
    start = spec.start;
    potential->SetStartFromDensities(start);
    EXPECT_TRUE(potential->Solve());
    AppliedPotential applied{&psi_c, &grad_psi_c, rho};
    ReferenceLoad load = AssembleReferenceLoad(
        b.fes_u, b.fes_c, E, potential->Potential(), kG, {{b.core, &profile}},
        nullptr, rotating ? &applied : nullptr, map);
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
// With `hold` the rotations of the spec's inner core are removed; with
// `soft` its rigid motions are given to the preconditioner as soft
// modes.
Response Linear(Body& b, const SparseMatrix& E, Diffeomorphism* map,
                const Spec& spec, bool eliminate_border = false,
                bool hold = false, bool soft = false,
                DenseMatrix* stiffness = nullptr) {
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
  if (s.rotating) {
    problem.SetAppliedPotential(s.psi);
  }
  problem.SetProfileFluid(b.fes_c, E, {ProfileRegion{b.core, &s.profile}});
  problem.SetProfileFluidCondensation(eliminate_border);
  if (hold) {
    problem.AddRegionRotations(spec.inner);
  }
  if (soft) {
    problem.AddSoftRegionMotions(spec.inner);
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
  if (stiffness) {
    *stiffness = problem.SoftModeStiffness();
    EXPECT_TRUE(problem.SoftModesDeflated());
  }
  return r;
}

// The nonlinear class's state under the load. With `soft` the rigid
// motions of the spec's inner core are soft modes of every linear
// solve. With `skew` the law has a part of that size with no energy
// (SkewedLaw), and its tangent is not symmetric.
Response Nonlinear(Body& b, const SparseMatrix& E, Diffeomorphism* map,
                   const Spec& spec, bool eliminate_border = false,
                   bool soft = false, real_t skew = 0.0) {
  State s(b, E, map, spec);
  // The law about the image of the mesh: its stress that of the point's
  // image.
  std::unique_ptr<PushedStress> pushed;
  MatrixCoefficient* T0 = s.stress.get();
  if (map) {
    pushed = std::make_unique<PushedStress>(b.dim, *s.stress, *map);
    T0 = pushed.get();
  }
  QuadraticMaterialLaw quadratic(b.dim, s.Xi, T0);
  nonlinear_test::SkewedLaw skewed(quadratic, skew);
  MaterialLaw& law =
      skew != 0.0 ? static_cast<MaterialLaw&>(skewed) : quadratic;
  QuasiStaticSelfGravitatingProblem problem(&b.fes_u, &b.fes_zeta, &b.fes_c, E,
                                            law, *s.rho, kG, DtNDegree(b.dim),
                                            map);
  if (s.rotating) {
    problem.SetAppliedPotential(s.psi);
  }
  problem.SetProfileFluid({{b.core, &s.profile}}, s.potential->Potential());
  if (soft) {
    problem.AddSoftRegionMotions(spec.inner);
  }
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

// The same body in a frame that turns: the centrifugal potential in the
// reference state (the equilibrium potential and the equilibrium stress
// solved with it) and in both classes (SetAppliedPotential), read at the
// image of the mesh in the mapped description and at the mesh in the
// other.
TEST_P(MappedProfileFluid, BothClassesAgreeWhenTheBodyRotates) {
  const int dim = GetParam();
  Spec spec = CoreSpec(dim);
  spec.omega2 = 0.5;
  TwoBodies p(dim, spec);
  const Response moved = Linear(p.shaped, *p.E, nullptr, p.spec);
  const Response mapped = Linear(p.sphere, *p.E, &p.map, p.spec);
  Spec still = CoreSpec(dim);
  const Response at_rest = Linear(p.sphere, *p.E, &p.map, still);
  const Response moved_nonlinear = Nonlinear(p.shaped, *p.E, nullptr, p.spec);
  const Response mapped_nonlinear = Nonlinear(p.sphere, *p.E, &p.map, p.spec);
  std::cout << dim << "-D, rotating: the linear class, mapped against moved, u "
            << RelDiff(mapped.u, moved.u) << ", zeta "
            << RelDiff(mapped.zeta, moved.zeta) << ", the shift "
            << mapped.gamma / moved.gamma - 1.0
            << "; against the body at rest, u " << RelDiff(mapped.u, at_rest.u)
            << "; the nonlinear class, u "
            << RelDiff(mapped_nonlinear.u, moved_nonlinear.u) << ", the shift "
            << mapped_nonlinear.gamma / moved_nonlinear.gamma - 1.0 << "; "
            << mapped_nonlinear.iterations << " iterations\n";
  EXPECT_LT(RelDiff(mapped.u, moved.u), 1e-8);
  EXPECT_LT(RelDiff(mapped.zeta, moved.zeta), 1e-8);
  EXPECT_NEAR(mapped.gamma / moved.gamma, 1.0, 1e-8);
  // The rotation is seen.
  EXPECT_GT(RelDiff(mapped.u, at_rest.u), 5e-3);
  EXPECT_LT(RelDiff(mapped_nonlinear.u, moved_nonlinear.u), 1e-7);
  EXPECT_NEAR(mapped_nonlinear.gamma / moved_nonlinear.gamma, 1.0, 1e-7);
}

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
  // Free, with its rigid motions as soft modes of the preconditioner:
  // the same solution in fewer iterations.
  DenseMatrix stiffness;
  const Response soft =
      Linear(p.sphere, *p.E, &p.map, p.spec, false, false, true, &stiffness);
  const Response soft_eliminated =
      Linear(p.sphere, *p.E, &p.map, p.spec, true, false, true);
  std::cout << "soft modes: u against the free solve "
            << RelDiff(soft.u, mapped.u) << "; iterations " << soft.iterations
            << " (the fields), " << soft_eliminated.iterations
            << " (the border); their stiffness W^T K W:\n";
  stiffness.Print(std::cout, 6);
  EXPECT_LT(RelDiff(soft.u, mapped.u), 1e-7);
  EXPECT_LT(RelDiff(soft_eliminated.u, mapped.u), 1e-7);
  EXPECT_LT(soft.iterations, mapped.iterations / 2);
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

  // The nonlinear class with the soft modes in its linear solves: the
  // same state.
  const Response soft_nonlinear =
      Nonlinear(p.sphere, *p.E, &p.map, p.spec, false, true);
  std::cout << "the nonlinear class with the soft modes: u against the "
               "solve without "
            << RelDiff(soft_nonlinear.u, mapped_nonlinear.u) << "; "
            << soft_nonlinear.iterations << " iterations\n";
  EXPECT_LT(RelDiff(soft_nonlinear.u, mapped_nonlinear.u), 1e-6);
  EXPECT_LE(soft_nonlinear.iterations, mapped_nonlinear.iterations);

  // And with a law whose tangent is not symmetric: the soft modes'
  // correction is then by their stiffness as it is, and the state is
  // the one found without them.
  const Response skewed =
      Nonlinear(p.sphere, *p.E, &p.map, p.spec, false, false, 3.0);
  const Response skewed_soft =
      Nonlinear(p.sphere, *p.E, &p.map, p.spec, false, true, 3.0);
  std::cout << "a law whose tangent is not symmetric, with the soft modes: u "
               "against the solve without "
            << RelDiff(skewed_soft.u, skewed.u) << "; against the law with "
            << "an energy " << RelDiff(skewed.u, mapped_nonlinear.u) << "; "
            << skewed_soft.iterations << " and " << skewed.iterations
            << " iterations\n";
  EXPECT_LT(RelDiff(skewed_soft.u, skewed.u), 1e-6);
  EXPECT_GT(RelDiff(skewed.u, mapped_nonlinear.u), 1e-2);
}

// ---------------------------------------------------------------------------
// The body turning freely: the rate of rotation an unknown, the angular
// momentum conserved (SetRotation, SetSpin). Three dimensions.
//
// The body has an oblate core, a little triaxial, flattened along the
// last axis, about which it turns: that axis is then its axis of
// greatest moment, and the reference a steady rotation. It is given as
// a mapping of the spherical mesh; its equilibrium potential and stress
// are solved for in the turning frame.

namespace {

void OblateShape(const Vector& x, Vector& xi) {
  const real_t r = x.Norml2();
  const real_t q = 0.5 * (x(0) * x(0) + x(1) * x(1)) - x(2) * x(2) +
                   0.3 * (x(0) * x(0) - x(1) * x(1));
  const real_t s = (kR - r) / (kR - kRc);
  const real_t t = r <= kRc ? 1.0 : (r >= kR ? 0.0 : s * s);
  xi = x;
  xi *= 1.0 + kEps * t * q;
}

Spec OblateSpec() {
  Spec spec = CoreSpec(3);
  spec.shape = OblateShape;
  spec.omega2 = 0.5;
  return spec;
}

// A load that tilts the figure: with a part in x z, which changes the
// products of inertia, and no symmetry. Its size is such that the axis
// moves by a few per cent of a radian. (At five times the size the
// axis moves by ten degrees and the rate falls by eight per cent, more
// than twice what the linear theory gives; the solve takes six
// iterations and the state conserves the angular momentum as here.)
// And a part of degree one, which moves the centre of mass: the axis
// then goes with it.
real_t TiltingLoad(const Vector& x) {
  const real_t r2 = x * x, r = std::sqrt(r2);
  return 0.004 * (1.0 + 1.5 * x(0) * x(2) / r2 + 0.8 * x(1) * x(2) / r2 +
                  0.5 * (3.0 * x(2) * x(2) / r2 - 1.0) + 0.6 * x(0) / r -
                  0.4 * x(1) / r + 0.3 * x(2) / r);
}

// The nonlinear problem of the mapped body with the rate an unknown.
struct Spinning {
  State s;
  PushedStress pushed;
  QuadraticMaterialLaw law;
  FunctionCoefficient sigma;
  QuasiStaticSelfGravitatingProblem problem;

  Spinning(TwoBodies& p, bool with_load, bool eliminate_border = false)
      : s(p.sphere, *p.E, &p.map, p.spec),
        pushed(3, *s.stress, p.map),
        law(3, s.Xi, &pushed),
        sigma(TiltingLoad),
        problem(&p.sphere.fes_u, &p.sphere.fes_zeta, &p.sphere.fes_c, *p.E,
                law, *s.rho, kG, DtNDegree(3), &p.map) {
    problem.SetRotation(p.spec.AngularVelocity(3));
    problem.SetProfileFluid({{p.sphere.core, &s.profile}},
                            s.potential->Potential());
    if (with_load) {
      problem.SetSurfaceLoad(sigma, p.sphere.surface);
    }
    problem.Options().eliminate_fluid_border = eliminate_border;
  }
};

}  // namespace

// The function E_Omega + h |Omega| and its derivatives: the residual
// with the rate's rows is its first, and the tangent with the rate's
// border (its columns, its block, its block against the fluid's border)
// the residual's.
TEST(FreeRotation, ResidualAndTangentByDifferences) {
  TwoBodies p(3, OblateSpec());
  Spinning spinning(p, true);
  auto& problem = spinning.problem;
  auto& b = p.sphere;
  using nonlinear_test::SmoothField;
  VectorFunctionCoefficient u_c(
      3, [](const Vector& x, Vector& u) { SmoothField(x, u, 0.02, 0.3); });
  VectorFunctionCoefficient v_c(
      3, [](const Vector& x, Vector& u) { SmoothField(x, u, 1.0, 1.1); });
  VectorFunctionCoefficient w_c(
      3, [](const Vector& x, Vector& u) { SmoothField(x, u, 1.0, 2.7); });
  FunctionCoefficient z_c([](const Vector& x) {
    return 0.05 * std::sin(1.7 * x[0] + 0.4) * std::cos(1.1 * x[1] - 0.2);
  });
  FunctionCoefficient chi_c([](const Vector& x) {
    return std::cos(1.3 * x[0] - 0.6) * std::sin(0.9 * x[1] + 0.5 * x[2]);
  });
  FunctionCoefficient eta_c([](const Vector& x) {
    return std::sin(0.8 * x[0] + 1.9 * x[1] - 0.7 * x[2]);
  });
  GridFunction u0(&b.fes_u), v(&b.fes_u), w(&b.fes_u);
  GridFunction z0(&b.fes_zeta), chi(&b.fes_zeta), eta(&b.fes_zeta);
  u0.ProjectCoefficient(u_c);
  v.ProjectCoefficient(v_c);
  w.ProjectCoefficient(w_c);
  z0.ProjectCoefficient(z_c);
  z0 += problem.ReferencePotential();
  chi.ProjectCoefficient(chi_c);
  eta.ProjectCoefficient(eta_c);
  const real_t gamma0 = 0.03, v_gamma = 0.7, w_gamma = -1.3;
  // The rate and the centre: six numbers, the rate's three first.
  Vector omega0(p.spec.AngularVelocity(3));
  omega0.Add(1.0, Vector({0.03, -0.02, 0.04}));
  const Vector centre0({0.01, -0.02, 0.015});
  const Vector v_omega({0.6, -0.9, 0.4, 0.5, 0.2, -0.7}),
      w_omega({-0.5, 0.3, 0.8, -0.4, 0.9, 0.3});
  auto set = [&](real_t step, const GridFunction& du, const GridFunction& dz,
                 real_t dgamma, const Vector& domega) {
    problem.Displacement() = u0;
    problem.Displacement().Add(step, du);
    problem.Potential() = z0;
    problem.Potential().Add(step, dz);
    problem.LevelShifts()(0) = gamma0 + step * dgamma;
    for (int k = 0; k < 3; k++) {
      problem.AngularVelocity()(k) = omega0(k) + step * domega(k);
      problem.RotationCentre()(k) = centre0(k) + step * domega(3 + k);
    }
  };
  const real_t h = 1e-4;
  auto derivative = [&](const GridFunction& du, const GridFunction& dz,
                        real_t dgamma, const Vector& domega, auto&& value) {
    auto at = [&](real_t step) {
      set(step, du, dz, dgamma, domega);
      return value();
    };
    return (8.0 * (at(h) - at(-h)) - (at(2.0 * h) - at(-2.0 * h))) /
           (12.0 * h);
  };
  set(0.0, v, chi, v_gamma, v_omega);
  Vector r_u, r_zeta, r_gamma, r_omega;
  problem.Residual(r_u, r_zeta, r_gamma, r_omega);
  const real_t pairing = r_u * v + r_zeta * chi + r_gamma(0) * v_gamma +
                         r_omega * v_omega;
  const real_t dE = derivative(v, chi, v_gamma, v_omega,
                               [&] { return problem.Energy(); });
  // The rate's rows alone, for their own check.
  const real_t d_omega = derivative(v, chi, 0.0, v_omega, [&] {
    return problem.Energy();
  }) - derivative(v, chi, 0.0, Vector({0.0, 0.0, 0.0, 0.0, 0.0, 0.0}), [&] {
    return problem.Energy();
  });
  set(0.0, v, chi, v_gamma, v_omega);
  EXPECT_NEAR(dE, pairing, 1e-6 * std::abs(pairing));
  EXPECT_NEAR(d_omega, r_omega * v_omega, 1e-5 * std::abs(r_omega * v_omega));

  auto& tangent = problem.Tangent();
  Vector k_u, k_zeta;
  tangent.ApplyBlockOperator(w, eta, k_u, k_zeta);
  k_u.Add(w_gamma, tangent.ProfileFluidColumnU(0));
  k_zeta.Add(w_gamma, tangent.ProfileFluidColumnZeta(0));
  real_t k_gamma = tangent.ProfileFluidColumnU(0) * w +
                   tangent.ProfileFluidColumnZeta(0) * eta +
                   tangent.ProfileFluidBlock()(0, 0) * w_gamma;
  Vector k_omega(6);
  for (int k = 0; k < 6; k++) {
    k_u.Add(w_omega(k), tangent.SpinColumnU(k));
    k_zeta.Add(w_omega(k), tangent.SpinColumnZeta(k));
    k_gamma += tangent.SpinProfileBlock()(k, 0) * w_omega(k);
    k_omega(k) = tangent.SpinColumnU(k) * w + tangent.SpinColumnZeta(k) * eta +
                 tangent.SpinProfileBlock()(k, 0) * w_gamma;
    for (int l = 0; l < 6; l++) {
      k_omega(k) += tangent.SpinBlock()(k, l) * w_omega(l);
    }
  }
  const real_t vKw =
      k_u * v + k_zeta * chi + k_gamma * v_gamma + k_omega * v_omega;
  const real_t dr = derivative(w, eta, w_gamma, w_omega, [&] {
    Vector a_u, a_zeta, a_gamma, a_omega;
    problem.Residual(a_u, a_zeta, a_gamma, a_omega);
    return a_u * v + a_zeta * chi + a_gamma(0) * v_gamma + a_omega * v_omega;
  });
  // The rate's and the centre's part of the tangent by itself: the
  // residual's change with them alone.
  GridFunction zero_u(&b.fes_u), zero_z(&b.fes_zeta);
  zero_u = 0.0;
  zero_z = 0.0;
  const real_t dr_omega = derivative(zero_u, zero_z, 0.0, w_omega, [&] {
    Vector a_u, a_zeta, a_gamma, a_omega;
    problem.Residual(a_u, a_zeta, a_gamma, a_omega);
    return a_u * v + a_zeta * chi + a_gamma(0) * v_gamma + a_omega * v_omega;
  });
  set(0.0, v, chi, v_gamma, v_omega);
  real_t vKw_omega = 0.0;
  for (int k = 0; k < 6; k++) {
    vKw_omega += w_omega(k) * (tangent.SpinColumnU(k) * v +
                               tangent.SpinColumnZeta(k) * chi +
                               tangent.SpinProfileBlock()(k, 0) * v_gamma);
    for (int l = 0; l < 6; l++) {
      vKw_omega += v_omega(k) * tangent.SpinBlock()(k, l) * w_omega(l);
    }
  }
  std::cout << "dL " << dE << " against " << pairing
            << "; in the rate and the centre alone "
            << d_omega << " against " << r_omega * v_omega << "; v K w " << vKw
            << " against " << dr << "; the rate's and the centre's part "
            << vKw_omega
            << " against " << dr_omega << "; h " << problem.AngularMomentum()
            << "\n";
  EXPECT_NEAR(dr, vKw, 1e-6 * std::abs(vKw));
  EXPECT_NEAR(dr_omega, vKw_omega, 1e-6 * std::abs(vKw_omega));
}

// The null vectors. The function does not change when the body-frame
// configuration and the rate are turned together, so at the reference
// (an equilibrium, without load) the pairs (theta x phi, theta x Omega)
// are null vectors of the whole operator, where the rotations alone are
// not of the operator without the rate: a body tilted in a frame that
// keeps its axis is in another state.
//
// To a floor, which the rotation about the axis shows by itself (it is
// null with no change of the rate): a rigid motion is continued into
// the buffer with a taper, where it is not rigid, and the null vector
// has a part in the potential there. Without that part the rate's
// columns bring the equatorial rotations down to the floor, and the
// rate's own rows vanish on the pairs; with it
// (RigidMotionResidual(), the potential's row solved) the operator on
// each rigid motion, the translations with the centre's part among
// them, is well under the floor.
TEST(FreeRotation, TheNullVectorsAreRotationsWithTheRate) {
  TwoBodies p(3, OblateSpec());
  Spinning spinning(p, false);
  auto& problem = spinning.problem;
  auto& b = p.sphere;
  auto& tangent = problem.Tangent();
  const Vector omega0 = p.spec.AngularVelocity(3);
  GridFunction zero(&b.fes_zeta);
  zero = 0.0;
  real_t alone_u[3], pair_u[3];
  for (int j = 0; j < 3; j++) {
    MappedRotation rotation(p.map, j);
    GridFunction n(&b.fes_u);
    n.ProjectCoefficient(rotation);
    // theta x Omega for theta the unit vector of axis j.
    Vector theta(3), turned(3);
    theta = 0.0;
    theta(j) = 1.0;
    theta.cross3D(omega0, turned);
    Vector k_u, k_zeta;
    tangent.ApplyBlockOperator(n, zero, k_u, k_zeta);
    const real_t alone = k_u.Norml2();
    real_t row_alone = 0.0, row_pair = 0.0;
    for (int k = 0; k < 3; k++) {
      k_u.Add(turned(k), tangent.SpinColumnU(k));
      k_zeta.Add(turned(k), tangent.SpinColumnZeta(k));
      real_t row = tangent.SpinColumnU(k) * n;
      row_alone = std::max(row_alone, std::abs(row));
      for (int l = 0; l < 3; l++) {
        row += tangent.SpinBlock()(k, l) * turned(l);
      }
      row_pair = std::max(row_pair, std::abs(row));
    }
    // The size of the operator on a displacement of this size that is
    // not rigid, for scale.
    GridFunction stretch(&b.fes_u);
    VectorFunctionCoefficient radial(3, [](const Vector& x, Vector& u) {
      u = x;
    });
    stretch.ProjectCoefficient(radial);
    Vector s_u, s_zeta;
    tangent.ApplyBlockOperator(stretch, zero, s_u, s_zeta);
    std::cout << "axis " << j << ": K n over K of a stretch " << alone / s_u.Norml2()
              << ", with the rate's column " << k_u.Norml2() / s_u.Norml2()
              << "; the rate's rows alone " << row_alone << ", the pair's "
              << row_pair << "\n";
    alone_u[j] = alone / s_u.Norml2();
    pair_u[j] = k_u.Norml2() / s_u.Norml2();
    EXPECT_LT(pair_u[j], 2e-3);
    if (j < 2) {
      EXPECT_LT(row_pair, 1e-2 * row_alone);
    }
  }
  // The floor is the axial rotation's; the pairs are at it, the
  // equatorial rotations alone well above.
  for (int j = 0; j < 2; j++) {
    EXPECT_LT(pair_u[j], 1.2 * pair_u[2]);
    EXPECT_GT(alone_u[j], 2.5 * pair_u[2]);
  }
  // And the floor is the potential's part left out: with it, by the
  // potential's row solved for the rotation with the rate's change
  // (and for a translation with the centre's), the operator on the
  // whole null vector is well under the floor.
  for (int j = 0; j < tangent.NumRigidMotions(); j++) {
    real_t without, with;
    tangent.RigidMotionResidual(j, without, with);
    std::cout << "rigid motion " << j << " with the rate's and the centre's "
              << "part: the operator on it " << without
              << " without the potential's part, " << with << " with it\n";
    // (The translations by fifty times, the rotations by five, to what
    // this mesh makes of them.)
    EXPECT_LT(with, (j < 3 ? 0.05 : 0.3) * without);
  }
}

namespace {

// The mass of a state of the turning body, its first moment and its
// inertia tensor about a point, integrated here with nothing of the
// class's: the solid's from the displacement, the fluid's from its
// density at its level in the continued configuration, and a layer on
// the surface, if one is given, by its mass per unit area of the
// reference at the particle's place in the state (`surface_mass`, of
// the boundary element's point and that place).
struct Measured {
  DenseMatrix inertia;
  Vector moment;
  real_t mass = 0.0;
};

using SurfaceMass = std::function<real_t(
    ElementTransformation&, const IntegrationPoint&, const Vector&)>;

Measured Measure(TwoBodies& p, Spinning& spinning,
                 const GridFunction& displacement,
                 const GridFunction& potential_on_ball, real_t shift,
                 const Vector& rate, const Vector& about,
                 const SurfaceMass& surface_mass = nullptr) {
  auto& b = p.sphere;
  Measured m;
  m.inertia.SetSize(3);
  m.inertia = 0.0;
  m.moment.SetSize(3);
  m.moment = 0.0;
  Vector x;
  auto add = [&](real_t w) {
    x -= about;
    const real_t r2 = x * x;
    m.mass += w;
    m.moment.Add(w, x);
    for (int i = 0; i < 3; i++) {
      m.inertia(i, i) += w * r2;
      for (int j = 0; j < 3; j++) {
        m.inertia(i, j) -= w * x(i) * x(j);
      }
    }
  };
  GridFunction on_body(&b.fes_u), continued(&b.fes_c);
  on_body = displacement;
  p.E->Mult(on_body, continued);
  DisplacedDiffeomorphism state(static_cast<Diffeomorphism&>(p.map));
  state.AddField(on_body);
  state.AddField(continued);
  for (int e = 0; e < b.body.GetNE(); e++) {
    auto* T = b.body.GetElementTransformation(e);
    const IntegrationRule& rule = IntRules.Get(T->GetGeometryType(), 6);
    for (int q = 0; q < rule.GetNPoints(); q++) {
      const IntegrationPoint& ip = rule.IntPoint(q);
      MappedPosition(&state, *T, ip, x);
      add(ip.weight * T->Weight() * spinning.s.rho->Eval(*T, ip));
    }
  }
  for (int be = 0; be < b.body.GetNBE() && surface_mass; be++) {
    if (!b.surface[b.body.GetBdrAttribute(be) - 1]) {
      continue;
    }
    auto* T = b.body.GetBdrElementTransformation(be);
    const IntegrationRule& rule = IntRules.Get(T->GetGeometryType(), 8);
    for (int q = 0; q < rule.GetNPoints(); q++) {
      const IntegrationPoint& ip = rule.IntPoint(q);
      MappedPosition(&state, *T, ip, x);
      const real_t mass = surface_mass(*T, ip, x);
      T->SetIntPoint(&ip);
      add(ip.weight * T->Weight() * mass);
    }
  }
  FiniteElementSpace fes_level(&b.complement, &b.fec);
  GridFunction potential(&fes_level);
  SubMesh::Transfer(potential_on_ball, potential);
  CentrifugalSpatialPotential psi(3, rate);
  psi.SetCentre(about);
  for (int e = 0; e < b.complement.GetNE(); e++) {
    if (b.complement.GetAttribute(e) != b.core[0]) {
      continue;
    }
    auto* T = b.complement.GetElementTransformation(e);
    const IntegrationRule& rule = IntRules.Get(T->GetGeometryType(), 6);
    for (int q = 0; q < rule.GetNPoints(); q++) {
      const IntegrationPoint& ip = rule.IntPoint(q);
      MappedPosition(&state, *T, ip, x);
      const real_t level = potential.GetValue(*T, ip) + psi.Value(x) - shift;
      const real_t J = state.Jacobian(*T, ip);
      T->SetIntPoint(&ip);
      add(ip.weight * T->Weight() * J * spinning.s.profile.Density(level));
    }
  }
  return m;
}

}  // namespace

// Under a load that tilts the figure: the state found turns about its
// own axis of greatest moment with the reference's angular momentum,
// by an inertia tensor integrated here from the state (the solid's
// from the displacement, the load's, the fluid's from its density at
// its level in the continued configuration), with nothing of the
// class's; and the first Newton step is the linear class with the
// rate's border.
TEST(FreeRotation, TheStateConservesTheAngularMomentum) {
  TwoBodies p(3, OblateSpec());
  auto& b = p.sphere;
  const Vector omega0 = p.spec.AngularVelocity(3);

  Spinning spinning(p, true);
  auto& problem = spinning.problem;
  problem.Options().refresh_contraction = 0.0;
  ASSERT_TRUE(problem.Solve());
  const Vector omega = problem.AngularVelocity();
  const Vector centre = problem.RotationCentre();
  const real_t h = problem.AngularMomentum();

  // The inertia tensor of the state about the point the axis passes
  // through, and the mass and its first moment about that point.
  const SurfaceMass load = [&](ElementTransformation& T,
                               const IntegrationPoint& ip, const Vector&) {
    return spinning.sigma.Eval(T, ip);
  };
  const Measured at_state =
      Measure(p, spinning, problem.Displacement(), problem.Potential(),
              problem.LevelShifts()(0), omega, centre, load);
  // The reference, whose own centre of mass is at the origin to the
  // mesh's error only: the class drops what that leaves.
  GridFunction no_displacement(&b.fes_u);
  no_displacement = 0.0;
  Vector origin(3);
  origin = 0.0;
  const Measured at_reference =
      Measure(p, spinning, no_displacement, problem.ReferencePotential(), 0.0,
              omega0, origin);
  const DenseMatrix& inertia = at_state.inertia;
  const real_t mass = at_state.mass;
  Vector momentum(3), along(omega);
  inertia.Mult(omega, momentum);
  along *= h / omega.Norml2();
  Vector difference(momentum);
  difference -= along;
  Vector change(omega);
  change -= omega0;
  // The centre of mass off the axis: A on the first moment about the
  // centre, which vanishes when the axis is through the centre of mass,
  // less the same of the reference; over M Omega^2, a length.
  CentrifugalSpatialPotential at(3, omega), before(3, omega0);
  Vector across(3), across_reference(3);
  at.Matrix().Mult(at_state.moment, across);
  before.Matrix().Mult(at_reference.moment, across_reference);
  const real_t reference_off =
      across_reference.Norml2() / (mass * (omega0 * omega0));
  across -= across_reference;
  across /= mass * (omega * omega);
  Vector centre_across(centre);
  centre_across.Add(-(centre * omega) / (omega * omega), omega);

  // One step, and the linear class with the rate's border.
  Spinning first(p, true);
  first.problem.Options().max_iterations = 1;
  (void)first.problem.Solve();
  State s(b, *p.E, &p.map, p.spec);
  RelabelledElasticTensorCoefficient C(3, s.Xi, p.map);
  ReferentialElasticRheology rheology(3, C, *s.stress, p.map);
  GridFunctionCoefficient zeta0(&s.potential->Potential());
  LinearQuasiStaticReferentialSelfGravitatingProblem linear(
      &b.fes_u, &b.fes_zeta, rheology, *s.rho, kG, DtNDegree(3), &zeta0);
  linear.SetSpin(s.psi);
  linear.SetProfileFluid(b.fes_c, *p.E, {ProfileRegion{b.core, &s.profile}});
  FunctionCoefficient sigma(TiltingLoad);
  linear.SetSurfaceLoad(sigma, b.surface);
  linear.SetAppliedPotentialSurfaceMass(sigma, b.surface);
  linear.SetRelTol(1e-12);
  linear.AssembleForce(0.0);
  ASSERT_TRUE(linear.Solve());
  Vector first_change(first.problem.AngularVelocity());
  first_change -= omega0;

  std::cout << "the rate (" << omega(0) << ", " << omega(1) << ", " << omega(2)
            << "), its change over the rate (" << change(0) / omega0(2) << ", "
            << change(1) / omega0(2) << ", " << change(2) / omega0(2)
            << "); I Omega against h n: " << difference.Norml2() / h << " (h "
            << h << "); the centre (" << centre(0) << ", " << centre(1) << ", "
            << centre(2) << "), the centre of mass off the axis by "
            << across.Norml2() << " (the reference's own by " << reference_off
            << "), the centre along the axis "
            << (centre * omega) / omega.Norml2() << "; "
            << problem.Iterations()
            << " iterations; one step against the linear class: u "
            << RelDiff(first.problem.Displacement(), linear.Displacement())
            << ", the rate's change "
            << RelDiff(first_change, linear.SpinChange())
            << "; what is not linear in the rate's change "
            << RelDiff(change, linear.SpinChange()) << "\n";
  EXPECT_LT(difference.Norml2() / h, 1e-5);
  // The axis is through the centre of mass, which the load moved.
  EXPECT_GT(centre_across.Norml2(), 1e-4);
  EXPECT_LT(across.Norml2(), 1e-4 * centre_across.Norml2());
  EXPECT_LT(std::abs(centre * omega) / omega.Norml2(),
            1e-3 * centre_across.Norml2());
  // The axis moved and the rate changed: the load was seen. And not as
  // the linear theory has it: the rotation follows the figure.
  EXPECT_GT(std::abs(change(0)) / omega0(2), 1e-3);
  EXPECT_GT(std::abs(change(2)) / omega0(2), 1e-3);
  EXPECT_GT(RelDiff(change, linear.SpinChange()), 1e-2);
  EXPECT_LT(RelDiff(change, linear.SpinChange()), 0.8);

  EXPECT_LT(RelDiff(first.problem.Displacement(), linear.Displacement()), 1e-4);
  EXPECT_LT(RelDiff(first_change, linear.SpinChange()), 1e-4);
  const auto& steps = problem.Corrections();
  ASSERT_GE(steps.size(), 3u);
  EXPECT_LT(steps[2] / steps[1], 0.05);

  // With the borders eliminated in place of the fields (the fluid's, the
  // rate's and the centre's, in one small block): the same state, by
  // one solve to a tangent where the other route has eight.
  {
    Spinning eliminated(p, true, true);
    eliminated.problem.Options().refresh_contraction = 0.0;
    const auto begun = std::chrono::steady_clock::now();
    ASSERT_TRUE(eliminated.problem.Solve());
    const real_t seconds = std::chrono::duration<real_t>(
                               std::chrono::steady_clock::now() - begun)
                               .count();
    Vector rate(eliminated.problem.AngularVelocity());
    rate -= omega;
    Vector axis_point(eliminated.problem.RotationCentre());
    axis_point -= centre;
    std::cout << "the borders eliminated: u against the other route "
              << RelDiff(eliminated.problem.Displacement(),
                         problem.Displacement())
              << ", the rate " << rate.Norml2() / omega.Norml2()
              << ", the centre " << axis_point.Norml2() / centre.Norml2()
              << "; " << eliminated.problem.Iterations() << " iterations, "
              << seconds << " s\n";
    EXPECT_LT(RelDiff(eliminated.problem.Displacement(),
                      problem.Displacement()),
              1e-6);
    EXPECT_LT(rate.Norml2(), 1e-7 * omega.Norml2());
    EXPECT_LT(axis_point.Norml2(), 1e-5 * centre.Norml2());
  }

  // The state in the mantle's frame: the mantle's displacement from the
  // reference then has no net rotation or translation, and what no
  // frame touches is what it was: the size of the rate, and the axis's
  // distance from the centre of mass.
  {
    const real_t rate_before = problem.AngularVelocity().Norml2();
    Vector theta_state, shift_state;
    Vector r_u, r_zeta, r_gamma, r_omega;
    problem.Residual(r_u, r_zeta, r_gamma, r_omega);
    const real_t left_u = r_u.Norml2(), left_zeta = r_zeta.Norml2(),
                 left_omega = r_omega.Norml2();
    problem.MoveToFrame(b.body_attr, &theta_state, &shift_state);
    problem.Residual(r_u, r_zeta, r_gamma, r_omega);
    // The move takes the potential with it (its part of the rigid
    // motion, by the tangent's potential's row): the moved state is a
    // solution as the state was, to the move's second order.
    EXPECT_LT(r_u.Norml2(), 3.0 * left_u + 1e-9);
    EXPECT_LT(r_zeta.Norml2(), 1e-2 * left_u + 1e-9);
    EXPECT_LT(r_omega.Norml2(), 3.0 * left_u + 1e-9);
    std::cout << "the residual before the move and after: displacement "
              << left_u << " -> " << r_u.Norml2() << ", potential "
              << left_zeta << " -> " << r_zeta.Norml2() << ", the rate's rows "
              << left_omega << " -> " << r_omega.Norml2()
              << "; the reference's axis off a principal one by "
              << problem.ReferenceAxisTilt() << "\n";
    Vector spin(3), push(3);
    spin = 0.0;
    push = 0.0;
    real_t size = 0.0, weight = 0.0;
    Vector xe, ue;
    for (int e = 0; e < b.body.GetNE(); e++) {
      auto* T = b.body.GetElementTransformation(e);
      const IntegrationRule& rule = IntRules.Get(T->GetGeometryType(), 6);
      for (int q = 0; q < rule.GetNPoints(); q++) {
        const IntegrationPoint& ip = rule.IntPoint(q);
        MappedPosition(&p.map, *T, ip, xe);
        problem.Displacement().GetVectorValue(*T, ip, ue);
        T->SetIntPoint(&ip);
        const real_t w = ip.weight * T->Weight() * spinning.s.rho->Eval(*T, ip);
        spin(0) += w * (xe(1) * ue(2) - xe(2) * ue(1));
        spin(1) += w * (xe(2) * ue(0) - xe(0) * ue(2));
        spin(2) += w * (xe(0) * ue(1) - xe(1) * ue(0));
        push.Add(w, ue);
        size += w * xe.Norml2() * ue.Norml2();
        weight += w * ue.Norml2();
      }
    }
    std::cout << "the state in the mantle's frame: turned by ("
              << theta_state(0) << ", " << theta_state(1) << ", "
              << theta_state(2) << "), shifted by (" << shift_state(0) << ", "
              << shift_state(1) << ", " << shift_state(2)
              << "); the mantle's net rotation " << spin.Norml2() / size
              << " and translation " << push.Norml2() / weight
              << " of their scales; the rate (" << problem.AngularVelocity()(0)
              << ", " << problem.AngularVelocity()(1) << ", "
              << problem.AngularVelocity()(2) << "), the centre ("
              << problem.RotationCentre()(0) << ", "
              << problem.RotationCentre()(1) << ", "
              << problem.RotationCentre()(2) << ")\n";
    EXPECT_LT(spin.Norml2(), 1e-8 * size);
    EXPECT_LT(push.Norml2(), 1e-8 * weight);
    EXPECT_NEAR(problem.AngularVelocity().Norml2() / rate_before, 1.0, 1e-8);
  }

  // The linear solution in the mantle's Tisserand frame: the mantle's
  // displacement then has no net rotation, the rate's axial change is
  // what it was, and its equatorial change is another (the frame's).
  const Vector in_class_frame(linear.SpinChange());
  const auto as_solved = frame_move_test::StateOf(linear);
  const Vector theta = linear.SpinSolutionToFrame(b.body_attr);
  const auto rows = frame_move_test::RowsOfTheMove(linear, as_solved);
  std::cout << "the linear class's move to the mantle's frame: " << rows
            << "\n";
  // The move is a null vector of the linear system with its borders, to
  // the mesh's error: with its part in the potential the potential's row
  // is nothing, and the displacement's a small part of what it is
  // without; the rate's and the centre's rows likewise small.
  EXPECT_LT(rows.zeta, 1e-10);
  EXPECT_GT(rows.zeta_alone, 1e-4);
  EXPECT_LT(rows.u, 0.1 * rows.u_alone);
  EXPECT_LT(rows.u, 2e-3);
  EXPECT_LT(rows.border, 1e-4);
  Vector relative(3);
  relative = 0.0;
  real_t scale = 0.0;
  Vector xi, u;
  for (int e = 0; e < b.body.GetNE(); e++) {
    auto* T = b.body.GetElementTransformation(e);
    const IntegrationRule& rule = IntRules.Get(T->GetGeometryType(), 6);
    for (int q = 0; q < rule.GetNPoints(); q++) {
      const IntegrationPoint& ip = rule.IntPoint(q);
      MappedPosition(&p.map, *T, ip, xi);
      linear.Displacement().GetVectorValue(*T, ip, u);
      T->SetIntPoint(&ip);
      const real_t w = ip.weight * T->Weight() * s.rho->Eval(*T, ip);
      relative(0) += w * (xi(1) * u(2) - xi(2) * u(1));
      relative(1) += w * (xi(2) * u(0) - xi(0) * u(2));
      relative(2) += w * (xi(0) * u(1) - xi(1) * u(0));
      scale += w * xi.Norml2() * u.Norml2();
    }
  }
  std::cout << "in the mantle's frame: theta (" << theta(0) << ", " << theta(1)
            << ", " << theta(2) << "), the mantle's relative angular momentum "
            << relative.Norml2() / scale << " of its scale; the rate's change ("
            << linear.SpinChange()(0) << ", " << linear.SpinChange()(1) << ", "
            << linear.SpinChange()(2) << ") from (" << in_class_frame(0) << ", "
            << in_class_frame(1) << ", " << in_class_frame(2) << ")\n";
  EXPECT_LT(relative.Norml2(), 1e-6 * scale);
  EXPECT_NEAR(linear.SpinChange()(2), in_class_frame(2),
              1e-10 * std::abs(in_class_frame(2)));
}

// The rate an unknown, with a thin ocean and ice (SetOcean, SetIce):
// the sea surface a level of the geopotential of the frame that turns
// at the state's rate about the state's axis, the column of ice and
// water in the inertia by its whole mass.

namespace {

real_t OceanDepth(const Vector& x) {
  const real_t r = x.Norml2();
  return 0.03 * (-x[2] / r + 0.3 * x[0] * x[1] / (r * r));
}

real_t IceSheet(const Vector& x) {
  return 0.4 * 0.5 * (1.0 + std::tanh(4.0 * x[2] / x.Norml2()));
}

}  // namespace

// The function and its derivatives in every unknown: the displacement,
// the potential, the fluid's shift, the rate, the centre and the sea
// level. The tangent has the water's border with its column on the
// displacement, and its block against the rate's and the centre's.
TEST(FreeRotation, WithAThinOceanByDifferences) {
  TwoBodies p(3, OblateSpec());
  Spinning spinning(p, true);
  auto& problem = spinning.problem;
  auto& b = p.sphere;
  const real_t g = 5.0;
  FunctionCoefficient depth(OceanDepth);
  ConstantCoefficient gravity(g);
  FunctionCoefficient ice_before(
      [](const Vector& x) { return 0.006 * IceSheet(x); });
  FunctionCoefficient ice_now(
      [](const Vector& x) { return 0.012 * IceSheet(x); });
  problem.SetOcean(depth, gravity, 0.4, b.surface);
  problem.SetIce(ice_before, ice_now);

  using nonlinear_test::SmoothField;
  VectorFunctionCoefficient u_c(
      3, [](const Vector& x, Vector& u) { SmoothField(x, u, 0.02, 0.3); });
  VectorFunctionCoefficient v_c(
      3, [](const Vector& x, Vector& u) { SmoothField(x, u, 1.0, 1.1); });
  VectorFunctionCoefficient w_c(
      3, [](const Vector& x, Vector& u) { SmoothField(x, u, 1.0, 2.7); });
  FunctionCoefficient z_c([g](const Vector& x) {
    return 0.02 * g * std::sin(1.7 * x[0] + 0.4) * std::cos(1.1 * x[1] - 0.2) *
           std::cos(0.8 * x[2]);
  });
  FunctionCoefficient chi_c([](const Vector& x) {
    return std::cos(1.3 * x[0] - 0.6) * std::sin(0.9 * x[1] + 0.5 * x[2]);
  });
  FunctionCoefficient eta_c([](const Vector& x) {
    return std::sin(0.8 * x[0] + 1.9 * x[1] - 0.7 * x[2]);
  });
  GridFunction u0(&b.fes_u), v(&b.fes_u), w(&b.fes_u);
  GridFunction z0(&b.fes_zeta), chi(&b.fes_zeta), eta(&b.fes_zeta);
  u0.ProjectCoefficient(u_c);
  v.ProjectCoefficient(v_c);
  w.ProjectCoefficient(w_c);
  z0.ProjectCoefficient(z_c);
  z0 += problem.ReferencePotential();
  chi.ProjectCoefficient(chi_c);
  eta.ProjectCoefficient(eta_c);
  GridFunction zero_u(&b.fes_u), zero_z(&b.fes_zeta);
  zero_u = 0.0;
  zero_z = 0.0;
  const Vector none({0.0, 0.0, 0.0, 0.0, 0.0, 0.0});
  const real_t gamma0 = 0.03, v_gamma = 0.7, w_gamma = -1.3;
  const real_t sea0 = 0.004 * g, v_sea = 0.9, w_sea = 1.4;
  Vector omega0(p.spec.AngularVelocity(3));
  omega0.Add(1.0, Vector({0.03, -0.02, 0.04}));
  const Vector centre0({0.01, -0.02, 0.015});
  const Vector v_omega({0.6, -0.9, 0.4, 0.5, 0.2, -0.7}),
      w_omega({-0.5, 0.3, 0.8, -0.4, 0.9, 0.3});
  auto set = [&](real_t step, const GridFunction& du, const GridFunction& dz,
                 real_t dgamma, const Vector& domega, real_t dsea) {
    problem.Displacement() = u0;
    problem.Displacement().Add(step, du);
    problem.Potential() = z0;
    problem.Potential().Add(step, dz);
    problem.LevelShifts()(0) = gamma0 + step * dgamma;
    for (int k = 0; k < 3; k++) {
      problem.AngularVelocity()(k) = omega0(k) + step * domega(k);
      problem.RotationCentre()(k) = centre0(k) + step * domega(3 + k);
    }
    problem.SeaLevel() = sea0 + step * dsea;
  };
  // Small steps, for the kinks of the shoreline and the grounding line:
  // the differences are good where no point of the rule crosses one
  // within the step.
  real_t h = 2e-6;
  auto derivative = [&](const GridFunction& du, const GridFunction& dz,
                        real_t dgamma, const Vector& domega, real_t dsea,
                        auto&& value) {
    auto at = [&](real_t step) {
      set(step, du, dz, dgamma, domega, dsea);
      return value();
    };
    return (at(h) - at(-h)) / (2.0 * h);
  };
  Vector a_u, a_zeta, a_gamma, a_omega;
  auto pair = [&] {
    problem.Residual(a_u, a_zeta, a_gamma, a_omega);
    return a_u * v + a_zeta * chi + a_gamma(0) * v_gamma + a_omega * v_omega +
           problem.SeaResidual() * v_sea;
  };
  auto energy = [&] { return problem.Energy(); };

  set(0.0, v, chi, v_gamma, v_omega, v_sea);
  const real_t pairing = pair();
  const Vector r_omega(a_omega);
  const real_t r_sea = problem.SeaResidual();
  const real_t dE = derivative(v, chi, v_gamma, v_omega, v_sea, energy);
  const real_t dE_omega =
      derivative(zero_u, zero_z, 0.0, v_omega, 0.0, energy);
  const real_t dE_sea = derivative(zero_u, zero_z, 0.0, none, v_sea, energy);
  EXPECT_NEAR(dE, pairing, 2e-6 * std::abs(pairing));
  EXPECT_NEAR(dE_omega, r_omega * v_omega, 1e-5 * std::abs(r_omega * v_omega));
  EXPECT_NEAR(dE_sea, r_sea * v_sea, 2e-6 * std::abs(r_sea * v_sea));

  set(0.0, v, chi, v_gamma, v_omega, v_sea);
  auto& tangent = problem.Tangent();
  Vector k_u, k_zeta;
  tangent.ApplyBlockOperator(w, eta, k_u, k_zeta);
  k_u.Add(w_gamma, tangent.ProfileFluidColumnU(0));
  k_zeta.Add(w_gamma, tangent.ProfileFluidColumnZeta(0));
  k_u.Add(w_sea, tangent.WaterColumnU());
  k_zeta.Add(w_sea, tangent.WaterColumnZeta());
  real_t k_gamma = tangent.ProfileFluidColumnU(0) * w +
                   tangent.ProfileFluidColumnZeta(0) * eta +
                   tangent.ProfileFluidBlock()(0, 0) * w_gamma;
  real_t k_sea = tangent.WaterColumnU() * w + tangent.WaterColumnZeta() * eta +
                 tangent.WaterBlock() * w_sea;
  Vector k_omega(6);
  for (int k = 0; k < 6; k++) {
    k_u.Add(w_omega(k), tangent.SpinColumnU(k));
    k_zeta.Add(w_omega(k), tangent.SpinColumnZeta(k));
    k_gamma += tangent.SpinProfileBlock()(k, 0) * w_omega(k);
    k_sea += tangent.WaterSpinBlock()(k) * w_omega(k);
    k_omega(k) = tangent.SpinColumnU(k) * w + tangent.SpinColumnZeta(k) * eta +
                 tangent.SpinProfileBlock()(k, 0) * w_gamma +
                 tangent.WaterSpinBlock()(k) * w_sea;
    for (int l = 0; l < 6; l++) {
      k_omega(k) += tangent.SpinBlock()(k, l) * w_omega(l);
    }
  }
  const real_t vKw = k_u * v + k_zeta * chi + k_gamma * v_gamma +
                     k_omega * v_omega + k_sea * v_sea;
  // The parts by themselves: the rate's and the centre's rows, the
  // water's row, and the water's row against the rate and the centre.
  const real_t rows_omega = k_omega * v_omega;
  const real_t water_rate = tangent.WaterSpinBlock() *
                            Vector({w_omega(0), w_omega(1), w_omega(2),
                                    w_omega(3), w_omega(4), w_omega(5)});
  // (For the residual's a smaller step still: at 2e-6 and 5e-7 one
  // point of the rule crosses a kink, and the water's row is off by
  // 6e-5 and 2e-5 of itself, in proportion to the part of the step
  // beyond the kink.)
  h = 2e-7;
  const real_t dr = derivative(w, eta, w_gamma, w_omega, w_sea, pair);
  const real_t d_rows_omega =
      derivative(w, eta, w_gamma, w_omega, w_sea, [&] {
        problem.Residual(a_u, a_zeta, a_gamma, a_omega);
        return a_omega * v_omega;
      });
  const real_t d_sea_row = derivative(w, eta, w_gamma, w_omega, w_sea, [&] {
    problem.Residual(a_u, a_zeta, a_gamma, a_omega);
    return problem.SeaResidual();
  });
  const real_t d_water_rate =
      derivative(zero_u, zero_z, 0.0, w_omega, 0.0, [&] {
        problem.Residual(a_u, a_zeta, a_gamma, a_omega);
        return problem.SeaResidual();
      });
  std::cout << "with an ocean: dL " << dE << " against " << pairing
            << " (in the rate and the centre " << dE_omega << " against "
            << r_omega * v_omega << ", in the sea level " << dE_sea
            << " against " << r_sea * v_sea << "); v K w " << vKw
            << " against " << dr << "; the rate's and the centre's rows "
            << rows_omega << " against " << d_rows_omega
            << "; the water's row " << k_sea << " against " << d_sea_row
            << ", of it against the rate and the centre " << water_rate
            << " against " << d_water_rate << "\n";
  EXPECT_NEAR(dr, vKw, 2e-6 * std::abs(vKw));
  EXPECT_NEAR(d_rows_omega, rows_omega, 1e-5 * std::abs(rows_omega));
  EXPECT_NEAR(d_sea_row, k_sea, 1e-5 * std::abs(k_sea));
  EXPECT_NEAR(d_water_rate, water_rate, 1e-5 * std::abs(water_rate));
}

// The solve: ice put on the body from its ocean, on one side of the
// axis, with the rate, the axis and the sea level free. Newton's method
// proper comes to a state where every border's row vanishes (the
// fluid's mass, the angular momentum and the centre, the water's
// mass), from which a further solve takes one step that changes
// nothing; the axis has moved and the ocean has shrunk. The state turns
// about its axis of greatest moment with the reference's angular
// momentum, by an inertia integrated here with the column of ice and
// water in it: the reference's column for the reference, the state's
// for the state.
TEST(FreeRotation, AnOceanAndIceWithTheRateFree) {
  TwoBodies p(3, OblateSpec());
  Spinning spinning(p, false, true);
  auto& problem = spinning.problem;
  auto& b = p.sphere;
  const real_t g = Model(3).q.back() / (kR * kR);
  FunctionCoefficient depth(OceanDepth);
  ConstantCoefficient gravity(g);
  FunctionCoefficient none([](const Vector&) { return 0.0; });
  FunctionCoefficient cap([](const Vector& x) {
    const real_t m =
        std::max((0.8 * x[2] + 0.6 * x[0]) / x.Norml2() - 0.5, real_t(0));
    return 0.02 * m * m;
  });
  problem.SetOcean(depth, gravity, 0.4, b.surface);
  problem.SetIce(none, cap);
  problem.Options().refresh_contraction = 0.0;
  const Vector omega0(problem.AngularVelocity());
  const real_t before = problem.OceanArea();
  ASSERT_TRUE(problem.Solve());
  const int iterations = problem.Iterations();
  Vector r_u, r_zeta, r_gamma, r_omega;
  problem.Residual(r_u, r_zeta, r_gamma, r_omega);
  const real_t water = problem.SeaResidual();
  const Vector omega(problem.AngularVelocity());
  const Vector centre(problem.RotationCentre());
  const real_t sea = problem.SeaLevel(), area = problem.OceanArea();
  const real_t h = problem.AngularMomentum();
  Vector rate_rows(r_omega.GetData(), 3);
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
  // The angular momentum, by the inertia integrated here with the
  // column of ice and water on the surface: the heavier of the ice and
  // of the water of the whole depth, the depth being the reference's
  // with the rise of the sea surface against the solid's, which is the
  // sea level's change less the geopotential's at the particle, over g.
  FiniteElementSpace fes_surface(&b.body, &b.fec);
  GridFunction zeta(&fes_surface), zeta0(&fes_surface);
  SubMesh::Transfer(problem.Potential(), zeta);
  SubMesh::Transfer(problem.ReferencePotential(), zeta0);
  CentrifugalSpatialPotential psi(3, omega), psi0(3, omega0);
  psi.SetCentre(centre);
  enum class Column { None, Reference, State };
  auto column = [&](Column which) -> SurfaceMass {
    if (which == Column::None) {
      return nullptr;
    }
    return [&, which](ElementTransformation& T, const IntegrationPoint& ip,
                      const Vector& x) {
      T.SetIntPoint(&ip);
      real_t deep = depth.Eval(T, ip);
      real_t ice = 0.0;
      if (which == Column::State) {
        T.SetIntPoint(&ip);
        ice = cap.Eval(T, ip);
        Vector x0;
        MappedPosition(&p.map, T, ip, x0);
        const real_t change = zeta.GetValue(T, ip) - zeta0.GetValue(T, ip) +
                              psi.Value(x) - psi0.Value(x0);
        deep += (sea - change) / g;
      }
      return std::max(ice, 0.4 * std::max(deep, real_t(0)));
    };
  };
  GridFunction no_displacement(&b.fes_u);
  no_displacement = 0.0;
  Vector origin(3);
  origin = 0.0;
  const Measured at_reference =
      Measure(p, spinning, no_displacement, problem.ReferencePotential(), 0.0,
              omega0, origin, column(Column::Reference));
  Vector momentum0(3);
  at_reference.inertia.Mult(omega0, momentum0);
  // How far the state's I Omega is from h along the rate, over h: with
  // the state's column, with the reference's in its place, with none.
  auto off = [&](Column which) {
    const Measured m =
        Measure(p, spinning, problem.Displacement(), problem.Potential(),
                problem.LevelShifts()(0), omega, centre, column(which));
    Vector difference(3);
    m.inertia.Mult(omega, difference);
    difference.Add(-h / omega.Norml2(), omega);
    return difference.Norml2() / h;
  };
  const real_t with_column = off(Column::State);
  const real_t with_reference_column = off(Column::Reference);
  const real_t without_column = off(Column::None);
  std::cout << "the angular momentum with the column of ice and water: the "
               "reference's I Omega along the axis over h, less one "
            << (momentum0 * omega0) / (omega0.Norml2() * h) - 1.0
            << "; the state's I Omega against h n, over h: " << with_column
            << "; with the reference's column in the state's place "
            << with_reference_column << "; with no column " << without_column
            << "\n";
  EXPECT_NEAR((momentum0 * omega0) / (omega0.Norml2() * h), 1.0, 1e-5);
  EXPECT_LT(with_column, 1e-5);
  // The column is seen, and so is its change from the reference's.
  EXPECT_GT(with_reference_column, 100.0 * with_column);
  EXPECT_GT(without_column, 10.0 * with_reference_column);
  ASSERT_TRUE(problem.Solve());
  const real_t tilt =
      std::sqrt(omega(0) * omega(0) + omega(1) * omega(1)) / omega.Norml2();
  std::cout << "an ocean and ice with the rate free: " << iterations
            << " iterations; the sea surface's change over g " << sea / g
            << "; the ocean's area " << before << " -> " << area
            << "; the axis moves by " << tilt << " rad, the rate changes by "
            << omega.Norml2() / omega0.Norml2() - 1.0
            << ", the point the axis passes through by " << centre.Norml2()
            << "; the rows: the water's over the ice's mass "
            << water / ice_mass << ", the rate's over h "
            << rate_rows.Norml2() / h << ", the fluid's over its mass "
            << r_gamma(0) / problem.FluidMasses()(0) << "; a further solve: "
            << problem.Iterations() << " step, the sea level's change "
            << problem.SeaLevel() / sea - 1.0 << "\n";
  EXPECT_LE(iterations, 8);
  EXPECT_LT(std::abs(water), 1e-9 * ice_mass);
  EXPECT_LT(rate_rows.Norml2(), 1e-9 * h);
  EXPECT_LT(std::abs(r_gamma(0)), 1e-9 * problem.FluidMasses()(0));
  EXPECT_LT(area, 0.97 * before);
  EXPECT_GT(tilt, 1e-4);
  EXPECT_EQ(problem.Iterations(), 1);
  EXPECT_NEAR(problem.SeaLevel() / sea, 1.0, 1e-9);
}

// A reference whose rate is not along a principal axis of its inertia
// is not a steady rotation. The part of I Omega off the axis is small
// beside I Omega whatever the axis (the bulge is small), so it is
// measured against the spread of the principal moments: turned from the
// figure's axis by three degrees, the reference is refused.
// The body turning freely with a mantle that holds a history: the
// Maxwell law whose unrelaxed tensor is the elastic problem's, on the
// mapped body. At the reference state of the internal variables the
// state under the load is the elastic problem's; and at every step of
// backward Euler the state found turns about its own axis of greatest
// moment with the reference's angular momentum, by the inertia tensor
// integrated here, while the rate moves on as the mantle relaxes. The
// rate's rows are of the inertia, which the law does not enter; here
// that is run.
namespace {

struct SpinningWithHistory {
  ConstantCoefficient mu1, tau1{0.8}, lambda_long, mu_long;
  IsotropicElasticTensorCoefficient C_long;
  MaxwellLaw law;
  StageLaw stage;
  FunctionCoefficient sigma;
  QuasiStaticSelfGravitatingProblem problem;

  // `plain` gives the reference: its stress, density and profile.
  SpinningWithHistory(TwoBodies& p, Spinning& plain, real_t branch)
      : mu1(branch),
        lambda_long(p.spec.lambda + 2.0 * branch / 3.0),
        mu_long(p.spec.mu - branch),
        C_long(3, lambda_long, mu_long),
        law(3, C_long, &plain.pushed),
        stage((law.AddShearBranch(mu1, tau1), law)),
        sigma(TiltingLoad),
        problem(&p.sphere.fes_u, &p.sphere.fes_zeta, &p.sphere.fes_c, *p.E,
                stage, *plain.s.rho, kG, DtNDegree(3), &p.map) {
    problem.SetRotation(p.spec.AngularVelocity(3));
    problem.SetProfileFluid({{p.sphere.core, &plain.s.profile}},
                            plain.s.potential->Potential());
    problem.SetSurfaceLoad(sigma, p.sphere.surface);
  }
};

}  // namespace

TEST(FreeRotation, WithAHistoryTheAngularMomentumIsKeptAtEveryStep) {
  TwoBodies p(3, OblateSpec());
  // The elastic problem, at a tolerance that the comparison of the
  // rates below does not need tighter; the two take the same iterations.
  Spinning plain(p, true);
  plain.problem.Options().refresh_contraction = 0.0;
  plain.problem.Options().rel_tol = 1e-8;
  ASSERT_TRUE(plain.problem.Solve());

  SpinningWithHistory with(p, plain, 0.4 * p.spec.mu);
  auto& problem = with.problem;
  problem.Options().refresh_contraction = 0.0;
  problem.Options().rel_tol = 1e-8;
  InternalVariableEvolution evolution(problem, with.stage);
  Vector alpha;
  evolution.ReferenceState(alpha);
  ASSERT_TRUE(evolution.SolveAt(alpha));
  const real_t unrelaxed_u =
      RelDiff(problem.Displacement(), plain.problem.Displacement());
  const real_t unrelaxed_rate =
      RelDiff(problem.AngularVelocity(), plain.problem.AngularVelocity());
  std::cout << "at the reference state against the elastic problem: u "
            << unrelaxed_u << ", the rate " << unrelaxed_rate << "\n";
  EXPECT_LT(unrelaxed_u, 1e-9);
  EXPECT_LT(unrelaxed_rate, 1e-10);

  const SurfaceMass load = [&](ElementTransformation& T,
                               const IntegrationPoint& ip, const Vector&) {
    return with.sigma.Eval(T, ip);
  };
  const real_t h = problem.AngularMomentum();
  BackwardEulerSolver solver;
  solver.Init(evolution);
  real_t t = 0.0;
  Vector last(problem.AngularVelocity());
  for (int k = 0; k < 2; k++) {
    real_t dt = 1.0;
    solver.Step(alpha, t, dt);
    ASSERT_EQ(evolution.SolveFailures(), 0);
    const Vector omega = problem.AngularVelocity();
    const Measured at_state = Measure(
        p, plain, problem.Displacement(), problem.Potential(),
        problem.LevelShifts()(0), omega, problem.RotationCentre(), load);
    Vector difference(3), along(omega);
    at_state.inertia.Mult(omega, difference);
    along *= h / omega.Norml2();
    difference -= along;
    Vector moved(omega);
    moved -= last;
    std::cout << "t " << t << ": I Omega against h n "
              << difference.Norml2() / h << ", the rate moved on by "
              << moved.Norml2() / omega.Norml2() << ", " << problem.Iterations()
              << " iterations\n";
    EXPECT_LT(difference.Norml2() / h, 1e-5);
    // The relaxation is seen by the rotation.
    EXPECT_GT(moved.Norml2() / omega.Norml2(), 1e-3);
    last = omega;
  }
}

// Measurements of the state and their derivatives in it, with the rate
// and the centre unknowns, an ocean and ice: the sea surface's rise
// against the solid's over a patch (SeaRise()), the angular velocity as
// the mantle has it (RateAgainstPart()), and coefficients of the
// exterior potential in the centre of mass's frame without the mantle's
// net rotation (ExteriorPotential()). At a state off the
// reference, each derivative against differences of its own value along
// a direction with a part in every row; and against the rigid motions of
// the whole with their parts in the potential, the rate and the centre,
// which change neither (where the rate's own components, which are no
// objective, are turned).
TEST(FreeRotation, MeasurementsAndTheirDerivatives) {
  using Rows = QuasiStaticSelfGravitatingProblem::StateRows;
  using nonlinear_test::SmoothField;
  TwoBodies p(3, OblateSpec());
  Spinning spinning(p, false, true);
  auto& problem = spinning.problem;
  auto& b = p.sphere;
  const real_t g = Model(3).q.back() / (kR * kR);
  FunctionCoefficient depth(OceanDepth);
  ConstantCoefficient gravity(g);
  FunctionCoefficient none([](const Vector&) { return 0.0; });
  FunctionCoefficient cap([](const Vector& x) {
    const real_t m =
        std::max((0.8 * x[2] + 0.6 * x[0]) / x.Norml2() - 0.5, real_t(0));
    return 0.02 * m * m;
  });
  problem.SetOcean(depth, gravity, 0.4, b.surface);
  problem.SetIce(none, cap);

  // A state off the reference, and a direction, with a part in every
  // row.
  const auto rows = [&](real_t size, real_t phase) {
    Rows r;
    problem.GetState(r);
    VectorFunctionCoefficient u_c(3, [=](const Vector& x, Vector& u) {
      SmoothField(x, u, size, phase);
    });
    FunctionCoefficient z_c([=](const Vector& x) {
      return size * std::sin(1.7 * x[0] + phase) * std::cos(1.1 * x[1] - 0.2);
    });
    GridFunction u(&b.fes_u), z(&b.fes_zeta);
    u.ProjectCoefficient(u_c);
    z.ProjectCoefficient(z_c);
    r.u = u;
    r.zeta = z;
    r.gamma = 0.7 * size;
    for (int k = 0; k < r.omega.Size(); k++) {
      r.omega(k) = size * std::cos(phase + 1.3 * k);
    }
    r.sea = -0.4 * size;
    return r;
  };
  Rows reference;
  problem.GetState(reference);
  ASSERT_EQ(reference.omega.Size(), 6);
  const auto add = [](const Rows& a, real_t factor, const Rows& d) {
    Rows r = a;
    r.u.Add(factor, d.u);
    r.zeta.Add(factor, d.zeta);
    r.gamma.Add(factor, d.gamma);
    r.omega.Add(factor, d.omega);
    r.sea += factor * d.sea;
    return r;
  };
  const Rows state = add(reference, 1.0, rows(2e-3, 0.3));
  const Rows direction = rows(1.0, 1.9);

  // The measurements: the sea over a patch about a point of the ocean,
  // and the three components of the rate as the mantle has it.
  FunctionCoefficient patch([](const Vector& x) {
    const real_t c = (-0.8 * x[2] + 0.6 * x[1]) / x.Norml2();
    return std::exp(-6.0 * (1.0 - c));
  });
  struct Measurement {
    std::string name;
    std::function<real_t()> value;
    std::function<void(Rows&)> derivative;
    // What its derivative may have on the rigid motions, of its size.
    real_t on_rigid = 1e-3;
  };
  std::vector<Measurement> measurements;
  measurements.push_back(
      {"the sea's rise over a patch", [&] { return problem.SeaRise(patch); },
       [&](Rows& d) { problem.SeaRiseDerivative(patch, d); }});
  for (int k = 0; k < 3; k++) {
    Vector e(3);
    e = 0.0;
    e(k) = 1.0;
    measurements.push_back(
        {"the rate against the mantle, component " + std::to_string(k),
         [&, k] { return problem.RateAgainstPart(b.body_attr)(k); },
         [&, e](Rows& d) {
           problem.RateAgainstPartDerivative(b.body_attr, e, d);
         }});
  }

  // And coefficients of the exterior potential, in the frame of the
  // centre of mass and of the mantle's no net rotation.
  for (const auto& [l, m] :
       std::vector<std::pair<int, int>>{{2, 1}, {2, -2}, {4, 0}}) {
    measurements.push_back(
        {"the exterior potential's coefficient (" + std::to_string(l) + ", " +
             std::to_string(m) + ")",
         [&, l = l, m = m] {
           return problem.ExteriorPotential(l, m, b.body_attr);
         },
         [&, l = l, m = m](Rows& d) {
           problem.ExteriorPotentialDerivative(l, m, b.body_attr, d);
         }});
  }

  // The rigid motions of the whole as the tangent has them at the
  // reference, with their parts in the potential and in the rate's
  // border.
  problem.SetState(reference);
  std::vector<Rows> rigid;
  {
    auto& tangent = problem.Tangent();
    for (int j = 0; j < tangent.NumRigidMotions(); j++) {
      Rows n;
      n.u = tangent.RigidMotion(j);
      n.zeta = tangent.RigidMotionPartner(j);
      n.gamma.SetSize(reference.gamma.Size());
      n.gamma = 0.0;
      n.omega = tangent.RigidMotionBorder(j);
      n.sea = 0.0;
      rigid.push_back(n);
    }
  }
  ASSERT_EQ(rigid.size(), 6u);

  const real_t eps = 1e-6;
  for (const auto& m : measurements) {
    problem.SetState(state);
    Rows d;
    m.derivative(d);
    const real_t predicted = problem.Pair(d, direction);
    problem.SetState(add(state, eps, direction));
    const real_t plus = m.value();
    problem.SetState(add(state, -eps, direction));
    const real_t minus = m.value();
    const real_t by_differences = (plus - minus) / (2.0 * eps);
    real_t along_rigid = 0.0;
    for (const auto& n : rigid) {
      along_rigid = std::max(along_rigid,
                             std::abs(problem.Pair(d, n)) /
                                 std::sqrt(problem.Pair(d, d) *
                                           problem.Pair(n, n)));
    }
    std::cout << m.name << ": the derivative along the direction " << predicted
              << ", by differences " << by_differences << " (apart by "
              << std::abs(predicted / by_differences - 1.0)
              << "); on the rigid motions of the whole at most " << along_rigid
              << " of its size\n";
    EXPECT_NEAR(predicted, by_differences, 1e-6 * std::abs(by_differences));
    EXPECT_LT(along_rigid, m.on_rigid);
  }
  // The exterior potential's coefficients at the reference, where their
  // frame is exact to first order: on the rigid motions made there,
  // nothing but the mesh's; and the coefficient of degree two and order
  // one without the mantle's turn undone, which a turn of this body
  // changes by its flattening.
  {
    problem.SetState(reference);
    const auto on_rigid = [&](const Rows& d) {
      real_t most = 0.0;
      for (const auto& n : rigid) {
        most = std::max(most, std::abs(problem.Pair(d, n)) /
                                  std::sqrt(problem.Pair(d, d) *
                                            problem.Pair(n, n)));
      }
      return most;
    };
    for (const auto& [l, m] :
         std::vector<std::pair<int, int>>{{2, 1}, {3, 1}}) {
      Rows d;
      problem.ExteriorPotentialDerivative(l, m, b.body_attr, d);
      const real_t with = on_rigid(d);
      d.u = 0.0;
      const real_t without = on_rigid(d);
      std::cout << "at the reference, the coefficient (" << l << ", " << m
                << ") on the rigid motions: " << with
                << " of its size; without the mantle's turn undone " << without
                << "\n";
      EXPECT_LT(with, 2e-4);
      if (l == 2 && m == 1) {
        EXPECT_GT(without, 20.0 * with);
      }
    }
  }
  // The measurements' second derivatives in the state, on rows: against
  // differences of the first at the state moved either way along them.
  // The sea's rise has the applied potential at the particle's place in
  // it; the rate against a part is bilinear in the rate and the
  // displacement; a coefficient of the exterior potential is linear,
  // its derivative the same at any state.
  {
    const real_t h = 1e-4;
    const auto difference = [&](const std::function<void(Rows&)>& derivative) {
      Rows plus, minus;
      problem.SetState(add(state, h, direction));
      derivative(plus);
      problem.SetState(add(state, -h, direction));
      derivative(minus);
      problem.SetState(state);
      Rows slope = add(plus, -1.0, minus);
      for (Vector* row : {&slope.u, &slope.zeta, &slope.gamma, &slope.omega}) {
        *row *= 0.5 / h;
      }
      slope.sea *= 0.5 / h;
      return slope;
    };
    const auto apart = [&](const Rows& a, const Rows& from) {
      const Rows d = add(a, -1.0, from);
      return std::sqrt(problem.Pair(d, d) / problem.Pair(from, from));
    };
    Rows second;
    problem.SetState(state);
    problem.SeaRiseSecondDerivative(patch, direction, second);
    const real_t sea_apart = apart(
        second,
        difference([&](Rows& d) { problem.SeaRiseDerivative(patch, d); }));
    EXPECT_EQ(second.zeta.Normlinf(), 0.0);
    EXPECT_EQ(second.sea, 0.0);
    Vector e(3);
    e(0) = 0.3;
    e(1) = -0.5;
    e(2) = 0.8;
    problem.RateAgainstPartSecondDerivative(b.body_attr, e, direction, second);
    const real_t rate_apart =
        apart(second, difference([&](Rows& d) {
                problem.RateAgainstPartDerivative(b.body_attr, e, d);
              }));
    const Rows none_of = difference([&](Rows& d) {
      problem.ExteriorPotentialDerivative(2, 1, b.body_attr, d);
    });
    std::cout << "the second derivatives in the state against differences of "
                 "the first: the sea's rise apart by "
              << sea_apart << ", the rate against the mantle by " << rate_apart
              << "; a coefficient of the exterior potential has "
              << std::sqrt(problem.Pair(none_of, none_of)) << "\n";
    EXPECT_LT(sea_apart, 1e-7);
    EXPECT_LT(rate_apart, 1e-7);
    EXPECT_LT(std::sqrt(problem.Pair(none_of, none_of)), 1e-8);
    problem.SetState(reference);
  }
  // The rate's own component is turned by a rotation of the whole: no
  // objective.
  {
    Rows d = rows(0.0, 0.0);
    d.u = 0.0;
    d.zeta = 0.0;
    d.omega = 0.0;
    d.omega(0) = 1.0;
    real_t along_rigid = 0.0;
    for (const auto& n : rigid) {
      along_rigid = std::max(along_rigid,
                             std::abs(problem.Pair(d, n)) /
                                 std::sqrt(problem.Pair(d, d) *
                                           problem.Pair(n, n)));
    }
    std::cout << "the rate's own first component on the rigid motions: "
              << along_rigid << "\n";
    EXPECT_GT(along_rigid, 1e-2);
  }
}

// The kernel of the ice (IceKernel(), IceDerivative()), of the mass
// added to ice and water (AddedMassDerivative()) and of a surface load
// (SurfaceLoadKernel()). A kernel is minus the
// rows it is given paired with the residual's derivative in its
// coefficient, whatever the rows and the state: so it is held, with no
// solve, to differences of the residual in the ice and in the mass, on
// problems made with each moved and the state set. The change of the ice
// lies across the shore: over the water it floats and has no part.
TEST(FreeRotation, TheKernelOfTheIceIsTheResidualsDerivative) {
  using Rows = QuasiStaticSelfGravitatingProblem::StateRows;
  using nonlinear_test::SmoothField;
  TwoBodies p(3, OblateSpec());
  Spinning spinning(p, false, true);
  auto& b = p.sphere;
  const real_t g = Model(3).q.back() / (kR * kR);
  FunctionCoefficient depth(OceanDepth);
  ConstantCoefficient gravity(g);
  FunctionCoefficient none([](const Vector&) { return 0.0; });
  const auto change_at = [](const Vector& x) {
    // About a point of the shore.
    const real_t c = (0.1 * x[2] + 0.7 * x[0] + 0.7 * x[1]) / x.Norml2();
    return std::exp(-3.0 * (1.0 - c));
  };
  real_t more_ice = 0.0, added_mass = 0.0;
  FunctionCoefficient ice([&](const Vector& x) {
    const real_t m =
        std::max((0.8 * x[2] + 0.6 * x[0]) / x.Norml2() - 0.5, real_t(0));
    return 0.02 * m * m + (0.004 + more_ice) * change_at(x);
  });
  FunctionCoefficient change(change_at);
  const auto make = [&] {
    auto q = std::make_unique<QuasiStaticSelfGravitatingProblem>(
        &b.fes_u, &b.fes_zeta, &b.fes_c, *p.E, spinning.law, *spinning.s.rho,
        kG, DtNDegree(3), &p.map);
    q->SetRotation(p.spec.AngularVelocity(3));
    q->SetProfileFluid({{b.core, &spinning.s.profile}},
                       spinning.s.potential->Potential());
    q->SetOcean(depth, gravity, 0.4, b.surface, true, added_mass);
    q->SetIce(none, ice);
    return q;
  };
  auto problem = make();
  const auto rows = [&](real_t size, real_t phase) {
    Rows r;
    problem->GetState(r);
    VectorFunctionCoefficient u_c(3, [=](const Vector& x, Vector& u) {
      SmoothField(x, u, size, phase);
    });
    FunctionCoefficient z_c([=](const Vector& x) {
      return size * std::sin(1.7 * x[0] + phase) * std::cos(1.1 * x[1] - 0.2);
    });
    GridFunction u(&b.fes_u), z(&b.fes_zeta);
    u.ProjectCoefficient(u_c);
    z.ProjectCoefficient(z_c);
    r.u = u;
    r.zeta = z;
    r.gamma = 0.7 * size;
    for (int k = 0; k < r.omega.Size(); k++) {
      r.omega(k) = size * std::cos(phase + 1.3 * k);
    }
    r.sea = -0.4 * size;
    return r;
  };
  Rows state;
  problem->GetState(state);
  {
    const Rows off = rows(2e-3, 0.3);
    state.u += off.u;
    state.zeta += off.zeta;
    state.gamma += off.gamma;
    state.omega += off.omega;
    state.sea += off.sea;
  }
  const Rows along = rows(1.0, 1.9);
  problem->SetState(state);

  // The residual's slope in a number, by differences at the state.
  const auto slope_in = [&](real_t& number, real_t eps) {
    Rows plus, minus;
    const real_t held = number;
    number = held + eps;
    {
      auto q = make();
      q->SetState(state);
      q->Residual(plus);
    }
    number = held - eps;
    {
      auto q = make();
      q->SetState(state);
      q->Residual(minus);
    }
    number = held;
    plus.u -= minus.u;
    plus.zeta -= minus.zeta;
    plus.gamma -= minus.gamma;
    plus.omega -= minus.omega;
    plus.sea -= minus.sea;
    for (Vector* row : {&plus.u, &plus.zeta, &plus.gamma, &plus.omega}) {
      *row *= 0.5 / eps;
    }
    plus.sea *= 0.5 / eps;
    return plus;
  };

  const real_t by_kernel = problem->IceDerivative(along, change);
  const real_t by_residual = -problem->Pair(along, slope_in(more_ice, 1e-7));
  // The kernel as a field: its integral against the change again, and
  // where it is and is not.
  auto kernel = problem->IceKernel(along);
  ProductCoefficient weighted(*kernel, change);
  const real_t integrated = problem->SurfaceIntegral(weighted);
  int with = 0, without = 0;
  for (int be = 0; be < b.body.GetNBE(); be++) {
    if (!b.surface[b.body.GetBdrAttribute(be) - 1]) {
      continue;
    }
    auto* T = b.body.GetBdrElementTransformation(be);
    const IntegrationPoint& centre =
        Geometries.GetCenter(T->GetGeometryType());
    T->SetIntPoint(&centre);
    (kernel->Eval(*T, centre) == 0.0 ? without : with)++;
  }
  std::cout << "the ice: the derivative along the rows by the kernel "
            << by_kernel << ", by the residual's differences " << by_residual
            << " (apart by " << std::abs(by_kernel / by_residual - 1.0)
            << "); the kernel on " << with << " of the surface's elements, "
            << "nothing on " << without << " (the sea)\n";
  EXPECT_NEAR(by_kernel, by_residual, 1e-6 * std::abs(by_residual));
  EXPECT_NEAR(integrated, by_kernel, 1e-12 * std::abs(by_kernel));
  EXPECT_GT(with, 20);
  EXPECT_GT(without, 20);

  // The ice at second order. The residual's derivative along the
  // change, row by row; the tangent's on rows, which is the derivative
  // along those rows of the first (differences of it at the state moved
  // either way: no tangent is made); and the kernel's derivative along
  // rows, which is minus other rows on the tangent's.
  {
    Rows load, tangent_load, plus, minus;
    problem->IceLoad(change, load);
    const Rows slope = slope_in(more_ice, 1e-7);
    const auto rows_apart = [](const Vector& x, const Vector& y) {
      Vector d(x);
      d -= y;
      return d.Norml2() / y.Norml2();
    };
    const Rows other = rows(0.8, -0.6);
    problem->IceTangentLoad(along, change, tangent_load);
    const real_t h = 1e-6;
    const auto ice_load_at = [&](real_t distance, Rows& out) {
      Rows moved = state;
      moved.u.Add(distance, along.u);
      moved.zeta.Add(distance, along.zeta);
      moved.gamma.Add(distance, along.gamma);
      moved.omega.Add(distance, along.omega);
      moved.sea += distance * along.sea;
      problem->SetState(moved);
      problem->IceLoad(change, out);
    };
    ice_load_at(h, plus);
    ice_load_at(-h, minus);
    problem->SetState(state);
    plus.u -= minus.u;
    plus.u *= 0.5 / h;
    plus.omega -= minus.omega;
    plus.omega *= 0.5 / h;
    auto along_rows = problem->IceKernelDerivative(other, along);
    ProductCoefficient along_weighted(*along_rows, change);
    const real_t kernel_along = problem->SurfaceIntegral(along_weighted);
    std::cout << "the ice at second order: the residual's derivative along "
                 "the change off its differences by "
              << rows_apart(load.u, slope.u) << " (the displacement's row), "
              << rows_apart(load.zeta, slope.zeta) << " (the potential's), "
              << rows_apart(load.omega, slope.omega) << " (the rate's), "
              << std::abs(load.sea / slope.sea - 1.0)
              << " (the sea's); the tangent's on rows off the differences "
              << "of that along them by " << rows_apart(tangent_load.u, plus.u)
              << " and " << rows_apart(tangent_load.omega, plus.omega)
              << "; the kernel's derivative along rows " << kernel_along
              << " against minus other rows on the tangent's "
              << -problem->Pair(other, tangent_load) << "\n";
    EXPECT_LT(rows_apart(load.u, slope.u), 1e-6);
    EXPECT_LT(rows_apart(load.zeta, slope.zeta), 1e-6);
    EXPECT_LT(rows_apart(load.omega, slope.omega), 1e-6);
    EXPECT_NEAR(load.sea, slope.sea, 1e-6 * std::abs(slope.sea));
    EXPECT_LT(rows_apart(tangent_load.u, plus.u), 1e-6);
    EXPECT_LT(rows_apart(tangent_load.omega, plus.omega), 1e-6);
    EXPECT_EQ(tangent_load.zeta.Normlinf(), 0.0);
    EXPECT_EQ(tangent_load.sea, 0.0);
    EXPECT_NEAR(kernel_along, -problem->Pair(other, tangent_load),
                1e-10 * std::abs(kernel_along));
  }

  const real_t mass_by_kernel = problem->AddedMassDerivative(along);
  const real_t mass_by_residual =
      -problem->Pair(along, slope_in(added_mass, 1e-6));
  std::cout << "the mass added: " << mass_by_kernel << ", by the residual's "
            << "differences " << mass_by_residual << "\n";
  EXPECT_NEAR(mass_by_kernel, mass_by_residual,
              1e-7 * std::abs(mass_by_residual));

  // The same ice as a surface load whose mass the ocean gives
  // (SetSurfaceLoad(), SurfaceLoadKernel()): a mass wherever it is put,
  // over the sea as on the land.
  {
    real_t more_load = 0.0;
    FunctionCoefficient load([&](const Vector& x) {
      const real_t m =
          std::max((0.8 * x[2] + 0.6 * x[0]) / x.Norml2() - 0.5, real_t(0));
      return 0.02 * m * m + (0.004 + more_load) * change_at(x);
    });
    const auto make_loaded = [&] {
      auto q = std::make_unique<QuasiStaticSelfGravitatingProblem>(
          &b.fes_u, &b.fes_zeta, &b.fes_c, *p.E, spinning.law, *spinning.s.rho,
          kG, DtNDegree(3), &p.map);
      q->SetRotation(p.spec.AngularVelocity(3));
      q->SetProfileFluid({{b.core, &spinning.s.profile}},
                         spinning.s.potential->Potential());
      q->SetSurfaceLoad(load, b.surface);
      q->SetOcean(depth, gravity, 0.4, b.surface);
      return q;
    };
    auto loaded = make_loaded();
    loaded->SetState(state);
    const real_t load_by_kernel = loaded->SurfaceLoadDerivative(along, change);
    Rows plus, minus;
    const real_t eps = 1e-7;
    more_load = eps;
    {
      auto q = make_loaded();
      q->SetState(state);
      q->Residual(plus);
    }
    more_load = -eps;
    {
      auto q = make_loaded();
      q->SetState(state);
      q->Residual(minus);
    }
    more_load = 0.0;
    plus.u -= minus.u;
    plus.zeta -= minus.zeta;
    plus.gamma -= minus.gamma;
    plus.omega -= minus.omega;
    plus.sea -= minus.sea;
    const real_t load_by_residual = -loaded->Pair(along, plus) / (2.0 * eps);
    std::cout << "the surface load: by the kernel " << load_by_kernel
              << ", by the residual's differences " << load_by_residual
              << " (apart by "
              << std::abs(load_by_kernel / load_by_residual - 1.0) << ")\n";
    // (To the difference of the two rules the load is integrated on.)
    EXPECT_NEAR(load_by_kernel, load_by_residual,
                2e-3 * std::abs(load_by_residual));
  }
}

// The static adjoint with everything on: the mapped body with a fluid
// core, the rate and the centre unknowns, an ocean whose shore moves and
// an ice cap made of its water. Two measurements, the sea's rise over a
// patch and the rate as the mantle has it across the axis (the axis's
// movement); each one's derivative in the ice's size by its adjoint
// state, against the measurement at states found again with more ice:
// the remainder falls as the square of the step.
// The tangent's derivative along a direction of the state (the third
// variation) on the mapped body with everything on: the rate and the
// centre free, a fluid core, an ocean and ice. By differences of the
// tangent, and by the third variation itself, every term's own (on a
// reference that is the image of the mesh, with the continuation in
// the complement; the fluid's, the solid's, the ocean's and the rate's
// own with the rate and the centre as unknowns), with no tangent made;
// symmetric in its three rows, borders and all. Then without the
// ocean, under a surface load.
TEST(FreeRotation, TheTangentsDerivativeWithEverything) {
  using Rows = QuasiStaticSelfGravitatingProblem::StateRows;
  using nonlinear_test::SmoothField;
  TwoBodies p(3, OblateSpec());
  Spinning spinning(p, false, true);
  auto& b = p.sphere;
  const real_t g = Model(3).q.back() / (kR * kR);
  FunctionCoefficient depth(OceanDepth);
  ConstantCoefficient gravity(g);
  FunctionCoefficient none([](const Vector&) { return 0.0; });
  FunctionCoefficient ice([](const Vector& x) {
    const real_t m =
        std::max((0.8 * x[2] + 0.6 * x[0]) / x.Norml2() - 0.5, real_t(0));
    return 0.02 * m * m;
  });
  QuasiStaticSelfGravitatingProblem problem(
      &b.fes_u, &b.fes_zeta, &b.fes_c, *p.E, spinning.law, *spinning.s.rho, kG,
      DtNDegree(3), &p.map);
  problem.SetRotation(p.spec.AngularVelocity(3));
  problem.SetProfileFluid({{b.core, &spinning.s.profile}},
                          spinning.s.potential->Potential());
  problem.SetOcean(depth, gravity, 0.4, b.surface, true, 0.0);
  problem.SetIce(none, ice);
  // (Every term has its own third variation: the ocean's too.)
  EXPECT_TRUE(problem.ThirdVariationIsWhole());
  Rows reference;
  problem.GetState(reference);
  StopWatch clock;
  const auto rows = [&](real_t size, real_t phase) {
    Rows r = reference;
    VectorFunctionCoefficient u_c(3, [=](const Vector& x, Vector& u) {
      SmoothField(x, u, size, phase);
    });
    FunctionCoefficient z_c([=](const Vector& x) {
      return size * std::sin(1.7 * x[0] + phase) * std::cos(1.1 * x[1] - 0.2);
    });
    GridFunction u(&b.fes_u), z(&b.fes_zeta);
    u.ProjectCoefficient(u_c);
    z.ProjectCoefficient(z_c);
    r.u = u;
    r.zeta = z;
    r.gamma = 0.7 * size;
    for (int k = 0; k < r.omega.Size(); k++) {
      r.omega(k) = size * std::cos(phase + 1.3 * k);
    }
    r.sea = -0.4 * size;
    return r;
  };
  // A state off the reference, and three directions.
  Rows state = reference;
  {
    const Rows off = rows(2e-3, 0.3);
    state.u += off.u;
    state.zeta += off.zeta;
    state.gamma += off.gamma;
    state.omega += off.omega;
    state.sea += off.sea;
  }
  problem.SetState(state);
  const Rows first = rows(1.0, 1.1), second = rows(0.7, -0.4),
             third = rows(1.3, 2.5);
  const auto apart = [&](const Rows& a, const Rows& from) {
    Rows d = a;
    d.u -= from.u;
    d.zeta -= from.zeta;
    d.gamma -= from.gamma;
    d.omega -= from.omega;
    d.sea -= from.sea;
    return std::sqrt(problem.Pair(d, d) / problem.Pair(from, from));
  };
  // (With a shore the differences of the tangent are not to be relied
  // on: a step that takes a point of the surface's rule across the
  // shore differences the ocean's function with the rest, which the
  // tangent's derivative at the state's ocean function has not in it,
  // and whether a point is crossed is the step's luck. Here none is at
  // 1e-6 and at 1e-7, where the differences are the third variation to
  // 4e-10; at the step that is used when nothing is said, 1e-5, one is,
  // and the sea's row comes out fifteen times its size; at 1e-4, a
  // fiftieth of it. On the same body with an ocean that has no shore
  // the two agree at every step.)
  ThirdVariationOptions plain, exact;
  plain.step = 1e-6;
  exact.method = ThirdVariationOptions::Method::Exact;
  Rows T_plain, T_exact, T_other;
  clock.Start();
  problem.TangentDerivative(first, second, T_plain, plain);
  const real_t differences_seconds = clock.RealTime();
  const int tangents_made = problem.TangentAssemblies();
  clock.Clear();
  clock.Start();
  problem.TangentDerivative(first, second, T_exact, exact);
  EXPECT_EQ(problem.TangentAssemblies(), tangents_made);
  const auto rows_apart = [&](const Vector& x, const Vector& y) {
    Vector d(x);
    d -= y;
    return d.Norml2() / y.Norml2();
  };
  std::cout << "the tangent's derivative: the third variation itself ("
            << clock.RealTime() << " s) off the differences of the tangent ("
            << differences_seconds << " s) by " << apart(T_exact, T_plain)
            << "; by rows, the displacement's "
            << rows_apart(T_exact.u, T_plain.u) << ", the potential's "
            << rows_apart(T_exact.zeta, T_plain.zeta) << ", the fluid's "
            << rows_apart(T_exact.gamma, T_plain.gamma)
            << ", the rate's and the centre's "
            << rows_apart(T_exact.omega, T_plain.omega) << ", the sea's "
            << std::abs(T_exact.sea / T_plain.sea - 1.0) << "\n";
  EXPECT_LT(apart(T_exact, T_plain), 1e-6);
  EXPECT_LT(rows_apart(T_exact.zeta, T_plain.zeta), 1e-6);
  EXPECT_LT(rows_apart(T_exact.omega, T_plain.omega), 1e-6);
  EXPECT_LT(std::abs(T_exact.sea / T_plain.sea - 1.0), 1e-6);
  const real_t on_third = problem.Pair(T_exact, third);
  problem.TangentDerivative(first, third, T_other, exact);
  std::cout << "on a third " << on_third
            << "; the second and the third exchanged "
            << problem.Pair(T_other, second) << "\n";
  EXPECT_NEAR(problem.Pair(T_other, second), on_third,
              1e-10 * std::abs(on_third));

  // Without the ocean, under a surface load: every term has its own
  // third variation (the fluid's, the solid's and the load's in the
  // centrifugal potential with the rate and the centre in it, and the
  // rate's own), and no tangent is made.
  Spinning loaded(p, true);
  auto& whole = loaded.problem;
  ASSERT_TRUE(whole.ThirdVariationIsWhole());
  // (The same rows without the sea's level.)
  const auto dry = [](Rows r) {
    r.sea = 0.0;
    return r;
  };
  const Rows a = dry(first), c = dry(second), e = dry(third);
  whole.SetState(dry(state));
  Rows W_plain, W_exact, W_other;
  plain.step = 1e-5;
  clock.Clear();
  clock.Start();
  whole.TangentDerivative(a, c, W_plain, plain);
  const real_t by_differences = clock.RealTime();
  const int tangents_before = whole.TangentAssemblies();
  clock.Clear();
  clock.Start();
  whole.TangentDerivative(a, c, W_exact, exact);
  const real_t by_itself = clock.RealTime();
  EXPECT_EQ(whole.TangentAssemblies(), tangents_before);
  const auto row_apart = [&](const Vector& x, const Vector& y) {
    Vector d(x);
    d -= y;
    return d.Norml2() / y.Norml2();
  };
  std::cout << "without the ocean: the third variation itself (" << by_itself
            << " s) off the differences of the tangent (" << by_differences
            << " s) by " << apart(W_exact, W_plain) << "; by rows, the "
            << "displacement's " << row_apart(W_exact.u, W_plain.u)
            << ", the potential's " << row_apart(W_exact.zeta, W_plain.zeta)
            << ", the fluid's " << row_apart(W_exact.gamma, W_plain.gamma)
            << ", the rate's and the centre's "
            << row_apart(W_exact.omega, W_plain.omega) << "\n";
  EXPECT_LT(apart(W_exact, W_plain), 1e-6);
  EXPECT_LT(row_apart(W_exact.zeta, W_plain.zeta), 1e-6);
  // (The fluid's row has the second derivative of the table's density
  // in it, which jumps at the table's levels: the differences do not
  // have its value at the points.)
  EXPECT_LT(row_apart(W_exact.gamma, W_plain.gamma), 1e-4);
  EXPECT_LT(row_apart(W_exact.omega, W_plain.omega), 1e-6);
  const real_t whole_on_third = whole.Pair(W_exact, e);
  whole.TangentDerivative(c, a, W_other, exact);
  EXPECT_NEAR(whole.Pair(W_other, e), whole_on_third,
              1e-10 * std::abs(whole_on_third));
  whole.TangentDerivative(a, e, W_other, exact);
  EXPECT_NEAR(whole.Pair(W_other, c), whole_on_third,
              1e-10 * std::abs(whole_on_third));
}

// A tensor times one plus a number: the body's stiffness as a
// coefficient of its law.
class ScaledTensor : public MatrixCoefficient {
 public:
  ScaledTensor(MatrixCoefficient& tensor, const real_t& more)
      : MatrixCoefficient(tensor.GetHeight(), tensor.GetWidth()),
        tensor_(&tensor),
        more_(&more) {}
  void Eval(DenseMatrix& K, ElementTransformation& T,
            const IntegrationPoint& ip) override {
    tensor_->Eval(K, T, ip);
    K *= 1.0 + *more_;
  }

 private:
  MatrixCoefficient* tensor_;
  const real_t* more_;
};

// The second order of a derivative with everything in it but a shore:
// the body turning freely with a fluid core, under a surface load, with
// an ocean over the whole of it. The measurement is the sea's rise over
// a patch, the coefficient the body's stiffness. The second derivative
// by two solves more than the adjoint's (the state's derivative and the
// adjoint state's, with the third variation itself, no tangent made),
// against states found again: the remainder after the first order
// falls as the square of the change and after the second as its cube.
// (With a shore it does not: the ocean's function is the state's in
// the second derivative, and what a shore that moves adds is of the
// second order too. The example rotating_earth_sea_level_kernels
// measures it.)
TEST(FreeRotation, TheSecondDerivativeOfTheSeasRiseWithoutAShore) {
  using Rows = QuasiStaticSelfGravitatingProblem::StateRows;
  TwoBodies p(3, OblateSpec());
  Spinning spinning(p, false, true);
  auto& b = p.sphere;
  const real_t g = Model(3).q.back() / (kR * kR);
  FunctionCoefficient depth(
      [](const Vector& x) { return 0.02 + 0.004 * x[0] / x.Norml2(); });
  ConstantCoefficient gravity(g);
  real_t more = 0.0, shift = 0.0;
  real_t stiffer = 0.0;
  const std::function<void(real_t)> move = [&](real_t h) {
    stiffer = more + shift + h;
  };
  ScaledTensor tensor(spinning.s.Xi, stiffer);
  QuadraticMaterialLaw law(3, tensor, &spinning.pushed);
  FunctionCoefficient load(TiltingLoad);
  const auto make = [&] {
    move(0.0);
    auto q = std::make_unique<QuasiStaticSelfGravitatingProblem>(
        &b.fes_u, &b.fes_zeta, &b.fes_c, *p.E, law, *spinning.s.rho, kG,
        DtNDegree(3), &p.map);
    q->SetRotation(p.spec.AngularVelocity(3));
    q->SetProfileFluid({{b.core, &spinning.s.profile}},
                       spinning.s.potential->Potential());
    q->SetSurfaceLoad(load, b.surface);
    q->SetOcean(depth, gravity, 0.4, b.surface);
    q->Options().refresh_contraction = 0.0;
    q->Options().eliminate_fluid_border = true;
    q->Options().rel_tol = 1e-11;
    return q;
  };
  FunctionCoefficient patch([](const Vector& x) {
    const real_t c = (-0.8 * x[2] + 0.6 * x[1]) / x.Norml2();
    return std::exp(-6.0 * (1.0 - c));
  });
  ConstantCoefficient one(1.0);
  const auto add = [](Rows& to, real_t a, const Rows& rows) {
    to.u.Add(a, rows.u);
    to.zeta.Add(a, rows.zeta);
    to.gamma.Add(a, rows.gamma);
    to.omega.Add(a, rows.omega);
    to.sea += a * rows.sea;
  };

  auto problem = make();
  ASSERT_TRUE(problem->Solve());
  ASSERT_TRUE(problem->ThirdVariationIsWhole());
  const real_t J0 = problem->SeaRise(patch);
  // The first order.
  Rows measured, adjoint;
  problem->SeaRiseDerivative(patch, measured);
  ASSERT_TRUE(problem->SolveTangent(measured, adjoint));
  QuadratureFunction kernel;
  problem->LawKernel(adjoint, move, 1e-4, kernel);
  const real_t first = problem->LawIntegral(kernel, one);
  // The second: the state's derivative, the adjoint state's, and the
  // kernel with the one and along the other.
  Rows state_load, state_change, adjoint_load, part, adjoint_change;
  problem->LawLoad(move, 1e-4, one, state_load);
  state_load.u.Neg();
  ASSERT_TRUE(problem->SolveTangent(state_load, state_change));
  ThirdVariationOptions itself;
  itself.method = ThirdVariationOptions::Method::Exact;
  const int tangents_before = problem->TangentAssemblies();
  problem->SeaRiseSecondDerivative(patch, state_change, adjoint_load);
  problem->TangentDerivative(state_change, adjoint, part, itself);
  EXPECT_EQ(problem->TangentAssemblies(), tangents_before);
  add(adjoint_load, -1.0, part);
  problem->LawTangentLoad(adjoint, move, 1e-4, one, part);
  add(adjoint_load, -1.0, part);
  ASSERT_TRUE(problem->SolveTangent(adjoint_load, adjoint_change));
  QuadratureFunction with_change, along_state;
  problem->LawKernel(adjoint_change, move, 1e-4, with_change);
  problem->LawKernelDerivative(adjoint, state_change, move, 1e-4, along_state);
  const real_t second = problem->LawIntegral(with_change, one) +
                        problem->LawIntegral(along_state, one);

  // States found again with the body stiffer by a tenth and by a
  // twentieth.
  const real_t steps[2] = {0.1, 0.05};
  real_t after_first[2], after_second[2];
  for (int k = 0; k < 2; k++) {
    more = steps[k];
    auto moved = make();
    ASSERT_TRUE(moved->Solve());
    const real_t gained = moved->SeaRise(patch) - J0;
    after_first[k] = gained - steps[k] * first;
    after_second[k] = after_first[k] - 0.5 * steps[k] * steps[k] * second;
  }
  more = 0.0;
  move(0.0);
  const real_t order_first = std::log2(std::abs(after_first[0] / after_first[1])),
               order_second =
                   std::log2(std::abs(after_second[0] / after_second[1]));
  std::cout << "the sea's rise over the patch " << J0
            << "; in the body's stiffness, its first derivative " << first
            << " and its second " << second
            << "; states found again: the remainder after the first order "
            << after_first[1] << " (order " << order_first
            << "), after the second " << after_second[1] << " (order "
            << order_second << ")\n";
  EXPECT_GT(order_first, 1.7);
  EXPECT_LT(order_first, 2.3);
  EXPECT_GT(order_second, 2.6);
  EXPECT_LT(order_second, 3.4);
  EXPECT_LT(std::abs(after_second[1]), 0.1 * std::abs(after_first[1]));
}

TEST(FreeRotation, TaylorTestOfTheAdjointWithAnOceanAndIce) {
  using Rows = QuasiStaticSelfGravitatingProblem::StateRows;
  TwoBodies p(3, OblateSpec());
  Spinning spinning(p, false, true);
  auto& b = p.sphere;
  const real_t g = Model(3).q.back() / (kR * kR);
  FunctionCoefficient depth(OceanDepth);
  ConstantCoefficient gravity(g);
  FunctionCoefficient none([](const Vector&) { return 0.0; });
  real_t ice_size = 0.02;
  FunctionCoefficient cap([&ice_size](const Vector& x) {
    const real_t m =
        std::max((0.8 * x[2] + 0.6 * x[0]) / x.Norml2() - 0.5, real_t(0));
    return ice_size * m * m;
  });
  // Problems on the one reference, the ice as it stands when each is
  // made.
  const auto make = [&] {
    auto q = std::make_unique<QuasiStaticSelfGravitatingProblem>(
        &b.fes_u, &b.fes_zeta, &b.fes_c, *p.E, spinning.law, *spinning.s.rho,
        kG, DtNDegree(3), &p.map);
    q->SetRotation(p.spec.AngularVelocity(3));
    q->SetProfileFluid({{b.core, &spinning.s.profile}},
                       spinning.s.potential->Potential());
    q->SetOcean(depth, gravity, 0.4, b.surface);
    q->SetIce(none, cap);
    q->Options().refresh_contraction = 0.0;
    q->Options().eliminate_fluid_border = true;
    q->Options().rel_tol = 1e-11;
    return q;
  };
  FunctionCoefficient patch([](const Vector& x) {
    const real_t c = (-0.8 * x[2] + 0.6 * x[1]) / x.Norml2();
    return std::exp(-6.0 * (1.0 - c));
  });
  Vector across(3);
  across = 0.0;
  across(0) = 1.0;
  const auto measure = [&](QuasiStaticSelfGravitatingProblem& q, int which) {
    return which == 0 ? q.SeaRise(patch) : q.RateAgainstPart(b.body_attr)(0);
  };
  const char* const names[2] = {"the sea's rise over the patch",
                                "the rate across the axis, as the mantle has it"};

  auto problem = make();
  ASSERT_TRUE(problem->Solve());
  ASSERT_TRUE(problem->TangentIsSymmetric());
  Rows state;
  problem->GetState(state);
  // The residual's derivative in the ice's size (by its own size), at
  // the state held.
  Rows slope;
  {
    const real_t eps = 1e-4;
    Rows minus;
    ice_size = 0.02 * (1.0 + eps);
    {
      auto q = make();
      q->SetState(state);
      q->Residual(slope);
    }
    ice_size = 0.02 * (1.0 - eps);
    {
      auto q = make();
      q->SetState(state);
      q->Residual(minus);
    }
    ice_size = 0.02;
    slope.u -= minus.u;
    slope.zeta -= minus.zeta;
    slope.gamma -= minus.gamma;
    slope.omega -= minus.omega;
    slope.sea -= minus.sea;
    for (Vector* row : {&slope.u, &slope.zeta, &slope.gamma, &slope.omega}) {
      *row *= 0.5 / eps;
    }
    slope.sea *= 0.5 / eps;
  }
  real_t value[2], predicted[2];
  for (int which = 0; which < 2; which++) {
    Rows derivative, adjoint;
    value[which] = measure(*problem, which);
    if (which == 0) {
      problem->SeaRiseDerivative(patch, derivative);
    } else {
      problem->RateAgainstPartDerivative(b.body_attr, across, derivative);
    }
    ASSERT_TRUE(problem->SolveTangent(derivative, adjoint));
    predicted[which] = -problem->Pair(adjoint, slope);
    const auto defect = problem->LastTangentDefect();
    std::cout << names[which] << ": " << value[which]
              << "; its derivative in the ice's size by the adjoint "
              << predicted[which] << " (the tangent on the adjoint state off "
              << "the load by " << defect.u << ", " << defect.zeta << ", "
              << defect.borders << ")\n";
  }
  const real_t steps[2] = {0.2, 0.1};
  real_t remainder[2][2], change[2][2];
  for (int k = 0; k < 2; k++) {
    ice_size = 0.02 * (1.0 + steps[k]);
    auto q = make();
    ASSERT_TRUE(q->Solve());
    for (int which = 0; which < 2; which++) {
      change[which][k] = measure(*q, which) - value[which];
      remainder[which][k] =
          std::abs(change[which][k] - steps[k] * predicted[which]);
    }
  }
  ice_size = 0.02;
  for (int which = 0; which < 2; which++) {
    const real_t order = std::log2(remainder[which][0] / remainder[which][1]);
    std::cout << names[which] << ": the change over the step "
              << change[which][0] / steps[0] << ", " << change[which][1] / steps[1]
              << "; the remainder over the change "
              << remainder[which][0] / std::abs(change[which][0]) << ", "
              << remainder[which][1] / std::abs(change[which][1])
              << "; its order " << order << "\n";
    // (Where the measurement is all but linear in the ice the remainder
    // is small beside the change and its order is not well found: the
    // shore moves by points of the rule.)
    EXPECT_TRUE((order > 1.6 && order < 2.6) ||
                remainder[which][1] < 1e-3 * std::abs(change[which][1]));
    EXPECT_LT(remainder[which][1], 5e-2 * std::abs(change[which][1]));
  }
}

TEST(FreeRotationDeathTest, AReferenceThatIsNotSteadyIsRefused) {
  TwoBodies p(3, OblateSpec());
  State s(p.sphere, *p.E, &p.map, p.spec);
  PushedStress pushed(3, *s.stress, p.map);
  QuadraticMaterialLaw law(3, s.Xi, &pushed);
  QuasiStaticSelfGravitatingProblem problem(&p.sphere.fes_u, &p.sphere.fes_zeta,
                                            &p.sphere.fes_c, *p.E, law, *s.rho,
                                            kG, DtNDegree(3), &p.map);
  Vector tilted(p.spec.AngularVelocity(3));
  tilted(0) += 0.05 * tilted.Norml2();
  problem.SetRotation(tilted);
  problem.SetProfileFluid({{p.sphere.core, &s.profile}},
                          s.potential->Potential());
  EXPECT_DEATH(problem.AngularMomentum(), "not along a principal axis");
}
