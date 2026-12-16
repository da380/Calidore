#pragma once

/*
  What the tests of a self-gravitating body whose mantle holds a history
  share: the canned ball with a fluid core and a buffer, the tests'
  radial model with its core a profile fluid, and a mantle with the
  material Maxwell law about the hydrostatic stress of the radial
  reference (a long-term tensor and a branch in shear, the unrelaxed
  tensor with both Lame moduli kUnrelaxed), with and without a power law
  on the branch. With a rate of rotation (two dimensions) the body is at
  rest in the frame that turns at it: the reference's pressure and the
  core's levels are the turning disc's, and the problems have the
  centrifugal potential applied.
*/

#include "EquilibriumPotentialTestCommon.hpp"
#include "NonlinearTestCommon.hpp"
#include "RadialNonlinearReference.hpp"
#include "TestCommon.hpp"

namespace gravitating_history_test {

using namespace equilibrium_potential_test;
using nonlinear_test::FillByPlace;
using nonlinear_test::SmoothField;

constexpr real_t kUnrelaxed = 12.0;  // both Lame moduli, unrelaxed
constexpr real_t kBranch = 4.0;      // the branch's shear modulus
constexpr real_t kTau = 0.8;

struct HistoryBody {
  int dim;
  Mesh parent;
  Array<int> body_attr{2}, complement_attr{1, 3}, core{1};
  SubMesh body, complement;
  H1_FECollection fec;
  FiniteElementSpace fes_u, fes_zeta, fes_c;
  real_t omega2;
  CentrifugalSpatialPotential psi;
  SpatialPotentialCoefficient psi_c;
  Radial model;
  TabulatedProfile profile;
  radial_reference::RadialNonlinearReference reference;
  // The long-term tensor, and the unrelaxed one, which is the long-term
  // one with the branch's 2 mu_1 P_dev.
  ConstantCoefficient lambda_long, mu_long{kUnrelaxed - kBranch};
  ConstantCoefficient lambda_unrelaxed{kUnrelaxed}, mu_unrelaxed{kUnrelaxed};
  ConstantCoefficient mu1{kBranch}, tau1{kTau};
  ConstantCoefficient gamma{1.0}, power{3.0}, mu0{0.1};
  IsotropicElasticTensorCoefficient C_long, C_unrelaxed;
  MatrixFunctionCoefficient T0;
  MaxwellLaw maxwell;
  PowerLawMaxwellLaw with_power;
  PWConstCoefficient rho;
  std::unique_ptr<EquilibriumPotential> potential;
  std::unique_ptr<SparseMatrix> E;
  Array<int> surface;

  static Mesh LoadMesh(int dim, int refinements) {
    Mesh mesh(CoreMeshFile(dim).c_str(), 1, 1);
    for (int l = 0; l < refinements; l++) {
      mesh.UniformRefinement();
    }
    return mesh;
  }

  // The core's density against the level its fluid lies on, the
  // geopotential's.
  static TabulatedProfile Profile(const Radial& model, real_t omega2) {
    std::vector<real_t> levels, densities;
    const int table = 2000;
    for (int i = 0; i <= table; i++) {
      const real_t r = kRc * std::sqrt(static_cast<real_t>(i) / table);
      levels.push_back(model.Potential(r) - 0.5 * omega2 * r * r);
      densities.push_back(CoreDensity(r));
    }
    return TabulatedProfile(levels, densities);
  }
  static Vector Rate(int dim, real_t omega2) {
    Vector rate(dim == 2 ? 1 : 3);
    rate = 0.0;
    rate(rate.Size() - 1) = std::sqrt(omega2);
    return rate;
  }

  HistoryBody(int dim_, int order, int refinements = 0, real_t omega2_ = 0.0)
      : dim(dim_),
        parent(LoadMesh(dim_, refinements)),
        body(SubMesh::CreateFromDomain(parent, body_attr)),
        complement(SubMesh::CreateFromDomain(parent, complement_attr)),
        fec(order, dim_),
        fes_u(&body, &fec, dim_),
        fes_zeta(&parent, &fec),
        fes_c(&complement, &fec, dim_),
        omega2(omega2_),
        psi(dim_, Rate(dim_, omega2_)),
        psi_c(psi, nullptr),
        model(Model(dim_)),
        profile(Profile(model, omega2_)),
        reference{dim_, kRc, kR, kG, kRhoM, kUnrelaxed, kUnrelaxed, &profile,
                  profile.LowestLevel()},
        lambda_long(kUnrelaxed + 2.0 * kBranch / dim_),
        C_long(dim_, lambda_long, mu_long),
        C_unrelaxed(dim_, lambda_unrelaxed, mu_unrelaxed),
        T0(dim_,
           [this](const Vector& x, DenseMatrix& S) {
             S.SetSize(x.Size());
             S = 0.0;
             const real_t p = reference.ShellPressure(x.Norml2());
             for (int i = 0; i < x.Size(); i++) {
               S(i, i) = -p;
             }
           }),
        maxwell(dim_, C_long, &T0),
        with_power(dim_, C_long, &T0),
        rho(MantleDensity()) {
    maxwell.AddShearBranch(mu1, tau1);
    with_power.AddShearBranch(mu1, tau1);
    with_power.SetPowerLaw(0, gamma, power, mu0);
    MFEM_VERIFY(omega2 == 0.0 || dim == 2,
                "HistoryBody: a turning body in two dimensions.");
    reference.omega2 = omega2;
    reference.Prepare(profile);
    potential = std::make_unique<EquilibriumPotential>(
        fes_zeta, rho, std::vector<ProfileRegion>{{core, &profile}}, kG,
        DtNDegree(dim));
    if (omega2 > 0.0) {
      potential->SetAppliedPotential(psi_c);
    }
    Vector start(1);
    start = 2.0;
    potential->SetStartFromDensities(start);
    EXPECT_TRUE(potential->Solve());
    E = NewRadialContinuation(fes_u, fes_c, core, kRc, kR, OuterRadius(dim));
    surface.SetSize(body.bdr_attributes.Max());
    surface = 0;
    surface[body.bdr_attributes.Max() - 1] = 1;
  }

  std::unique_ptr<QuasiStaticSelfGravitatingProblem> Problem(
      MaterialLaw& law, Coefficient* sigma = nullptr) {
    auto p = std::make_unique<QuasiStaticSelfGravitatingProblem>(
        &fes_u, &fes_zeta, &fes_c, *E, law, rho, kG, DtNDegree(dim));
    if (omega2 > 0.0) {
      p->SetAppliedPotential(psi);
    }
    p->SetProfileFluid({{core, &profile}}, potential->Potential());
    if (sigma) {
      p->SetSurfaceLoad(*sigma, surface);
    }
    p->Options().refresh_contraction = 0.0;
    return p;
  }

  // The mean radial displacement over a sphere of the body.
  real_t MeanRadial(const GridFunction& u, real_t radius) {
    real_t sum = 0.0, area = 0.0;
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
        const real_t w = ip.weight * T->Weight();
        sum += w * (value * x) / x.Norml2();
        area += w;
      }
    }
    EXPECT_GT(area, 0.0);
    return sum / area;
  }
};

inline real_t RelDiff(const Vector& a, const Vector& b) {
  Vector d(a);
  d -= b;
  return d.Norml2() / b.Norml2();
}

// A surface mass with a part of degree two, of the given size.
inline real_t Load(const Vector& x, real_t size) {
  const real_t c = x[x.Size() - 1] / x.Norml2();
  return size * (1.0 + 0.5 * (3.0 * c * c - 1.0));
}

// The size of a field at the points of a space.
inline real_t PointNorm(QuadratureSpace& space, const Vector& field, int n) {
  auto* mesh = space.GetMesh();
  real_t sum = 0.0;
  int offset = 0;
  for (int e = 0; e < mesh->GetNE(); e++) {
    auto* T = mesh->GetElementTransformation(e);
    const auto& rule = space.GetIntRule(e);
    for (int q = 0; q < rule.GetNPoints(); q++) {
      const auto& ip = rule.IntPoint(q);
      T->SetIntPoint(&ip);
      for (int c = 0; c < n; c++, offset++) {
        sum += ip.weight * T->Weight() * field[offset] * field[offset];
      }
    }
  }
  return std::sqrt(sum);
}

}  // namespace gravitating_history_test
