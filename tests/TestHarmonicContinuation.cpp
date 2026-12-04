#include "NonlinearTestCommon.hpp"
#include "EquilibriumPotentialTestCommon.hpp"
#include "TestCommon.hpp"

/*
  Gates for the harmonic continuation (HarmonicContinuation) and for the
  equilibrium stress it gives on walls that are not spheres.

  The meshes are the canned balls with a fluid core and a buffer, the
  spherical one and the one with the shape built into its nodes
  (data/{spherical,aspherical}_fluid_core_buffer_{2d,3d}.mesh; attributes
  1 the core, 2 the mantle, 3 the buffer). The body is the mantle.

  - The operator: the trace is the solid's, the outer sphere is at rest,
    the transpose is the transpose, and a field that is affine on the
    wall is continued as itself through the cavity (the cavity is
    enclosed by the wall, and an affine field is harmonic): so a rigid
    motion of the wall moves the cavity rigidly, whatever the wall's
    shape.
  - On the spherical model the loads of the reference state folded by
    the harmonic continuation give the equilibrium stress of the radial
    continuation's, to the accuracy of the mesh: the continuation is a
    gauge.
  - On the aspherical body, where the radial continuation has no
    meaning, the stress is in balance with its loads, has no flux
    through the wall at its datum, and has a deviator that is not the
    discretisation's: no equilibrium stress of that body is hydrostatic.
*/

namespace {

using namespace equilibrium_potential_test;
using nonlinear_test::SmoothField;

std::string MeshName(int dim, bool aspherical) {
  return std::string("../data/") + (aspherical ? "aspherical" : "spherical") +
         "_fluid_core_buffer_" + std::to_string(dim) + "d.mesh";
}

struct Body {
  int dim;
  Mesh parent;
  Array<int> body_attr{2}, complement_attr{1, 3}, core{1};
  SubMesh body, complement;
  H1_FECollection fec, fec_p;
  FiniteElementSpace fes_zeta, fes_u, fes_c, fes_p;

  static Mesh Load(int dim, bool aspherical, int refinements) {
    Mesh mesh(MeshName(dim, aspherical).c_str(), 1, 1);
    for (int l = 0; l < refinements; l++) {
      mesh.UniformRefinement();
    }
    return mesh;
  }

  Body(int dim_, bool aspherical, int refinements = 0)
      : dim(dim_),
        parent(Load(dim_, aspherical, refinements)),
        body(SubMesh::CreateFromDomain(parent, body_attr)),
        complement(SubMesh::CreateFromDomain(parent, complement_attr)),
        fec(2, dim_),
        fec_p(1, dim_),
        fes_zeta(&parent, &fec),
        fes_u(&body, &fec, dim_),
        fes_c(&complement, &fec, dim_),
        fes_p(&body, &fec_p) {}

  // The complement's nodes that are in the core: by the attribute of an
  // element that holds them.
  std::vector<char> CoreNodes() {
    std::vector<char> in_core(fes_c.GetNDofs(), 0);
    Array<int> dofs;
    for (int e = 0; e < complement.GetNE(); e++) {
      if (complement.GetAttribute(e) == 1) {
        fes_c.GetElementDofs(e, dofs);
        for (const int d : dofs) {
          in_core[d] = 1;
        }
      }
    }
    return in_core;
  }
};

void AffineField(const Vector& x, Vector& u) {
  const int dim = x.Size();
  u.SetSize(dim);
  u(0) = 0.3 - 0.2 * x(1) + 0.1 * x(0);
  u(1) = -0.1 + 0.2 * x(0) + 0.05 * x(1);
  if (dim == 3) {
    u(2) = 0.05 + 0.1 * x(0) - 0.07 * x(2);
    u(0) -= 0.1 * x(2);
  }
}

// The equilibrium stress of the tests' model on a body, with a given
// continuation.
struct State {
  Radial model;
  TabulatedProfile profile;
  std::unique_ptr<EquilibriumPotential> potential;
  ReferenceLoad load;
  std::unique_ptr<ReferenceEquilibriumStress> stress;

  State(Body& b, const Operator& E)
      : model(Model(b.dim)), profile(ModelProfile(model)) {
    auto rho = MantleDensity();
    potential = std::make_unique<EquilibriumPotential>(
        b.fes_zeta, rho, std::vector<ProfileRegion>{{b.core, &profile}}, kG,
        DtNDegree(b.dim));
    Vector start(1);
    start = 2.0;
    potential->SetStartFromDensities(start);
    EXPECT_TRUE(potential->Solve());
    load = AssembleReferenceLoad(b.fes_u, b.fes_c, E, potential->Potential(),
                                 kG, {{b.core, &profile}});
    stress = std::make_unique<ReferenceEquilibriumStress>(b.fes_u, b.fes_p,
                                                          load);
  }

  // int T0 : grad w + L[w] outside the rigid motions, over the load.
  real_t Imbalance(Body& b) {
    LinearForm internal(&b.fes_u);
    internal.AddDomainIntegrator(
        new DomainLFDeformationGradientIntegrator(*stress));
    internal.Assemble();
    Vector r(internal);
    r += load.load;
    r.Add(stress->Data()(0), load.unit_pressure[0]);
    const int modes = b.dim == 2 ? 3 : 6;
    std::vector<Vector> basis;
    for (int m = 0; m < modes; m++) {
      VectorFunctionCoefficient mode(b.dim, RigidMode(b.dim, m));
      GridFunction field(&b.fes_u);
      field.ProjectCoefficient(mode);
      Vector v(field);
      for (const auto& other : basis) {
        v.Add(-(v * other), other);
      }
      v /= v.Norml2();
      basis.push_back(v);
    }
    for (const auto& v : basis) {
      r.Add(-(r * v), v);
    }
    return r.Norml2() / load.load.Norml2();
  }

  // ||dev T0|| / ||T0|| in L2 over the body.
  real_t Deviator(Body& b) {
    real_t dev2 = 0.0, all2 = 0.0;
    DenseMatrix T0;
    for (int e = 0; e < b.body.GetNE(); e++) {
      auto* T = b.body.GetElementTransformation(e);
      const auto& rule = IntRules.Get(T->GetGeometryType(), 6);
      for (int q = 0; q < rule.GetNPoints(); q++) {
        const auto& ip = rule.IntPoint(q);
        T->SetIntPoint(&ip);
        const real_t w = ip.weight * T->Weight();
        stress->Eval(T0, *T, ip);
        const real_t mean = T0.Trace() / b.dim;
        for (int i = 0; i < b.dim; i++) {
          for (int k = 0; k < b.dim; k++) {
            const real_t d = T0(i, k) - (i == k ? mean : 0.0);
            dev2 += w * d * d;
            all2 += w * T0(i, k) * T0(i, k);
          }
        }
      }
    }
    return std::sqrt(dev2 / all2);
  }
};

}  // namespace

// (dim, aspherical)
class HarmonicContinuationCase
    : public testing::TestWithParam<std::pair<int, bool>> {};

TEST_P(HarmonicContinuationCase, TheOperator) {
  const auto [dim, aspherical] = GetParam();
  Body b(dim, aspherical);
  HarmonicContinuation E(b.fes_u, b.fes_c);

  // The trace is the solid's, and the outer sphere is at rest.
  VectorFunctionCoefficient smooth(
      dim, [](const Vector& x, Vector& v) { SmoothField(x, v, 1.0, 0.3); });
  GridFunction u(&b.fes_u), U(&b.fes_c);
  u.ProjectCoefficient(smooth);
  E.Mult(u, U);
  FiniteElementSpace parent_fes(&b.parent, &b.fec, dim);
  SubMeshDofInjection inj_c(b.fes_c, parent_fes), inj_b(b.fes_u, parent_fes);
  auto J = NewSubMeshPairingMatrix(inj_c, inj_b);
  Vector trace(b.fes_c.GetVSize());
  J->Mult(u, trace);
  Array<int> all(b.complement.bdr_attributes.Max()), boundary;
  all = 1;
  b.fes_c.GetEssentialTrueDofs(all, boundary);
  real_t worst = 0.0;
  int shared = 0, outer = 0;
  for (const int i : boundary) {
    if (J->RowSize(i) > 0) {
      shared++;
      worst = std::max(worst, std::abs(U(i) - trace(i)));
    } else {
      outer++;
      worst = std::max(worst, std::abs(U(i)));
    }
  }
  EXPECT_GT(shared, 0);
  EXPECT_GT(outer, 0);
  EXPECT_LT(worst, 1e-13);

  // The transpose.
  VectorFunctionCoefficient other(
      dim, [](const Vector& x, Vector& v) { SmoothField(x, v, 1.0, 1.7); });
  GridFunction w(&b.fes_c);
  w.ProjectCoefficient(other);
  Vector Etw;
  E.MultTranspose(w, Etw);
  EXPECT_NEAR((w * U) / (Etw * u), 1.0, 1e-9);

  // An affine field through the cavity.
  VectorFunctionCoefficient affine(dim, AffineField);
  GridFunction exact(&b.fes_c);
  u.ProjectCoefficient(affine);
  exact.ProjectCoefficient(affine);
  E.Mult(u, U);
  const auto in_core = b.CoreNodes();
  worst = 0.0;
  for (int i = 0; i < b.fes_c.GetNDofs(); i++) {
    if (!in_core[i]) {
      continue;
    }
    for (int d = 0; d < dim; d++) {
      const int v = b.fes_c.DofToVDof(i, d);
      worst = std::max(worst, std::abs(U(v) - exact(v)));
    }
  }
  // (To the quadrature of the Laplacian on the curved elements: in
  // three dimensions parts in a million.)
  EXPECT_LT(worst, dim == 2 ? 1e-9 : 1e-5);
}

INSTANTIATE_TEST_SUITE_P(Meshes, HarmonicContinuationCase,
                         testing::Values(std::pair{2, false},
                                         std::pair{2, true},
                                         std::pair{3, false},
                                         std::pair{3, true}));

TEST(HarmonicContinuation, TheContinuationIsAGauge) {
  // The spherical model: the equilibrium stress by the harmonic
  // continuation against the radial one's.
  real_t datum_difference[2], pressure_difference[2];
  for (int refinements = 0; refinements < 2; refinements++) {
    Body b(2, false, refinements);
    auto radial = NewRadialContinuation(b.fes_u, b.fes_c, b.core, kRc, kR,
                              OuterRadius(b.dim));
    HarmonicContinuation harmonic(b.fes_u, b.fes_c);
    State a(b, *radial), h(b, harmonic);
    EXPECT_LT(h.Imbalance(b), 1e-6);
    EXPECT_LT(std::abs(h.stress->Fluxes()(0)),
              1e-9 * h.stress->DatumHessian()(0, 0) *
                  std::abs(h.stress->OptimalData()(0)));
    datum_difference[refinements] = std::abs(
        h.stress->OptimalData()(0) / a.stress->OptimalData()(0) - 1.0);
    GridFunction d(h.stress->Pressure());
    d -= a.stress->Pressure();
    pressure_difference[refinements] =
        d.Norml2() / a.stress->Pressure().Norml2();
    // Hydrostatic either way.
    EXPECT_LT(h.Deviator(b), 2e-3);
  }
  EXPECT_LT(datum_difference[0], 1e-4);
  EXPECT_LT(pressure_difference[0], 1e-2);
  EXPECT_LT(pressure_difference[1], 0.6 * pressure_difference[0]);
}

TEST(HarmonicContinuation, AnAsphericalBody) {
  // The same density and profile on the body with the shape in its
  // mesh: in balance, no flux at the datum, and not hydrostatic.
  real_t deviator[2], datum[2];
  for (int refinements = 0; refinements < 2; refinements++) {
    Body b(2, true, refinements);
    HarmonicContinuation harmonic(b.fes_u, b.fes_c);
    State s(b, harmonic);
    EXPECT_TRUE(s.potential->Report().filled);
    EXPECT_LT(s.Imbalance(b), 1e-6);
    EXPECT_LT(std::abs(s.stress->Fluxes()(0)),
              1e-9 * s.stress->DatumHessian()(0, 0) *
                  std::abs(s.stress->OptimalData()(0)));
    deviator[refinements] = s.Deviator(b);
    datum[refinements] = s.stress->OptimalData()(0);
  }
  // The spherical model's deviator is 4e-4 on this mesh; this one is the
  // body's own, and the mesh does not change it.
  EXPECT_GT(deviator[0], 5e-3);
  EXPECT_NEAR(deviator[1] / deviator[0], 1.0, 5e-2);
  EXPECT_NEAR(datum[1] / datum[0], 1.0, 1e-3);
}
