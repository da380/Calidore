#include "InnerCoreTestCommon.hpp"
#include "TestCommon.hpp"

/*
  Gates for the equilibrium state of a body with an inner core: a fluid
  shell between two solids, the solid not connected.

  The meshes are the canned three-layer balls with a buffer
  (data/earth_innercore_{2d,3d}.msh: attributes 1 the inner core, 2 the
  outer core, 3 the mantle, 4 the buffer; radii r_i, r_c, 1 and 1.2).
  The model, G = 1: a uniform inner core, an outer core of density
  rho_c (1 - a r^2) given by its pressure profile, a uniform mantle. It
  is hydrostatic.

  What is new against a body with a fluid core:
  - the fluid has two walls, and the solid's displacement is continued
    into it from both (HarmonicContinuation; the radial rules are
    one-sided);
  - the solid has two components, each with its own rigid motions in
    the kernel of the Stokes problem, and each must be in balance by
    itself. For the inner core that is the principle of Archimedes: a
    condition on where it is.

  Gates: the potential and the fluid's mass against the radial
  integration; the stress in balance with its loads outside the rigid
  motions of each component, with no flux at its datum and no deviator
  but the discretisation's; the pressure continuous through all three
  layers (the Stokes pressure of each solid against the hydrostatic
  one, the fluid's at the outer wall against the mantle's weight); the
  net force on the centred inner core small; and on an inner core moved
  off the centre a force that restores it if it is denser than the
  fluid about it and expels it if it is lighter, in proportion to the
  displacement.
*/

namespace {

using namespace inner_core_test;

struct Planet {
  int dim;
  real_t rho_inner;
  Mesh parent;
  Array<int> body_attr{1, 3}, complement_attr{2, 4}, shell{2};
  std::vector<Array<int>> components{Array<int>({1}), Array<int>({3})};
  SubMesh body, complement;
  H1_FECollection fec, fec_p;
  FiniteElementSpace fes_zeta, fes_u, fes_c, fes_p;
  Radial model;
  TabulatedProfile profile;
  SolidDensity rho_solid;
  std::unique_ptr<EquilibriumPotential> potential;
  std::unique_ptr<HarmonicContinuation> E;
  ReferenceLoad load;

  Planet(int dim_, real_t rho_inner_ = 3.0, int refinements = 0,
         real_t shift = 0.0)
      : dim(dim_),
        rho_inner(rho_inner_),
        parent(LoadMesh(dim_, refinements, shift)),
        body(SubMesh::CreateFromDomain(parent, body_attr)),
        complement(SubMesh::CreateFromDomain(parent, complement_attr)),
        fec(2, dim_),
        fec_p(1, dim_),
        fes_zeta(&parent, &fec),
        fes_u(&body, &fec, dim_),
        fes_c(&complement, &fec, dim_),
        fes_p(&body, &fec_p),
        model(dim_, rho_inner_),
        profile(ShellProfile(model)),
        rho_solid(rho_inner_) {
    potential = std::make_unique<EquilibriumPotential>(
        fes_zeta, rho_solid, std::vector<ProfileRegion>{{shell, &profile}}, kG,
        dim == 2 ? 16 : 8);
    Vector start(1);
    start = 2.2;
    potential->SetStartFromDensities(start);
    EXPECT_TRUE(potential->Solve());
    E = std::make_unique<HarmonicContinuation>(fes_u, fes_c);
    load = AssembleReferenceLoad(fes_u, fes_c, *E, potential->Potential(), kG,
                                 {{shell, &profile}});
  }

  // A field that is a rigid mode on one component's nodes and nothing
  // on the other's.
  Vector ComponentMode(int component, int mode) {
    GridFunction field(&fes_u);
    VectorFunctionCoefficient c(dim, RigidMode(dim, mode));
    field.ProjectCoefficient(c);
    std::vector<char> mine(fes_u.GetVSize(), 0);
    Array<int> vdofs;
    for (int e = 0; e < body.GetNE(); e++) {
      if (components[component].Find(body.GetAttribute(e)) >= 0) {
        fes_u.GetElementVDofs(e, vdofs);
        for (const int v : vdofs) {
          mine[v] = 1;
        }
      }
    }
    for (int v = 0; v < field.Size(); v++) {
      if (!mine[v]) {
        field(v) = 0.0;
      }
    }
    return Vector(field);
  }

  // int T0 : grad w + L[w], less its part along the rigid motions of
  // each component, over the load.
  real_t Imbalance(ReferenceEquilibriumStress& stress) {
    LinearForm internal(&fes_u);
    internal.AddDomainIntegrator(
        new DomainLFDeformationGradientIntegrator(stress));
    internal.Assemble();
    Vector r(internal);
    r += load.load;
    r.Add(stress.Data()(0), load.unit_pressure[0]);
    std::vector<Vector> basis;
    for (int c = 0; c < 2; c++) {
      for (int m = 0; m < (dim == 2 ? 3 : 6); m++) {
        Vector b = ComponentMode(c, m);
        for (const auto& other : basis) {
          b.Add(-(b * other), other);
        }
        b /= b.Norml2();
        basis.push_back(b);
      }
    }
    for (const auto& b : basis) {
      r.Add(-(r * b), b);
    }
    return r.Norml2() / load.load.Norml2();
  }
};

}  // namespace

class InnerCoreDim : public testing::TestWithParam<int> {};

TEST_P(InnerCoreDim, HydrostaticState) {
  const int dim = GetParam();
  Planet s(dim);

  // The potential and the fluid's mass.
  FunctionCoefficient exact(
      [&](const Vector& x) { return s.model.Potential(x.Norml2()); });
  ConstantCoefficient zero(0.0);
  GridFunction ref(&s.fes_zeta);
  ref.ProjectCoefficient(exact);
  EXPECT_LT(s.potential->Potential().ComputeL2Error(exact) /
                ref.ComputeL2Error(zero),
            dim == 2 ? 2e-4 : 2e-3);
  EXPECT_TRUE(s.potential->Report().filled);
  EXPECT_NEAR(s.potential->Report().regions[0].mass / s.model.FluidMass(), 1.0,
              dim == 2 ? 5e-4 : 5e-3);

  ReferenceEquilibriumStress stress(s.fes_u, s.fes_p, s.load, nullptr, nullptr,
                                    false, &s.components);
  // In balance outside the rigid motions of each component, with no
  // flux through the fluid's walls at the datum.
  EXPECT_LT(s.Imbalance(stress), 1e-6);
  EXPECT_LT(std::abs(stress.Fluxes()(0)),
            1e-9 * stress.DatumHessian()(0, 0) *
                std::abs(stress.OptimalData()(0)));
  // The centred inner core floats: no net force or torque on it but the
  // discretisation's.
  const int modes = dim == 2 ? 3 : 6;
  ASSERT_EQ(stress.RigidLoad().Size(), 2 * modes);
  real_t inner = 0.0;
  for (int m = 0; m < modes; m++) {
    inner = std::max(inner, std::abs(stress.RigidLoad()(m)));
  }
  EXPECT_LT(inner, 1e-3 * s.load.load.Norml2());
  // And by the class's own measure, below where it warns.
  std::cout << "imbalance: " << stress.RigidImbalance()(0) << " "
            << stress.RigidImbalance()(1) << "\n";
  EXPECT_LT(stress.RigidImbalance().Max(), RigidBalanceOptions().warn);

  // The fluid's pressure at the outer wall is the mantle's weight.
  const real_t outer_wall =
      s.profile.Pressure0(s.model.Potential(kRc)) + stress.OptimalData()(0);
  EXPECT_NEAR(outer_wall / s.model.Pressure(kRc), 1.0, dim == 2 ? 2e-3 : 2e-2);

  // The Stokes pressure of both solids is the hydrostatic one: the
  // mantle's from the surface, the inner core's continuing the fluid's.
  FunctionCoefficient hydrostatic(
      [&](const Vector& x) { return s.model.Pressure(x.Norml2()); });
  GridFunction p_exact(&s.fes_p);
  p_exact.ProjectCoefficient(hydrostatic);
  EXPECT_LT(stress.Pressure().ComputeL2Error(hydrostatic) /
                p_exact.ComputeL2Error(zero),
            dim == 2 ? 5e-3 : 5e-2);
}

INSTANTIATE_TEST_SUITE_P(Dims, InnerCoreDim, testing::Values(2, 3));

TEST(InnerCore, ArchimedesOffCentre) {
  // The net force on the inner core along its displacement: the load's
  // pairing with its translation, the rate at which the energy rises if
  // it is moved further.
  auto force = [](real_t rho_inner, real_t shift) {
    Planet s(2, rho_inner, 0, shift);
    return s.load.load * s.ComponentMode(0, 0);
  };
  const real_t delta = 0.01;
  // Denser than the fluid about it (2.44 at the inner wall): restored.
  const real_t f0 = force(3.0, 0.0);
  const real_t f1 = force(3.0, delta), f2 = force(3.0, 2.0 * delta);
  EXPECT_GT(f1, 0.0);
  EXPECT_LT(std::abs(f0), 0.02 * f1);
  EXPECT_NEAR(f2 / f1, 2.0, 0.1);
  // Lighter: expelled.
  const real_t g1 = force(2.0, delta), g2 = force(2.0, 2.0 * delta);
  EXPECT_LT(g1, 0.0);
  EXPECT_NEAR(g2 / g1, 2.0, 0.1);
}

TEST(InnerCore, ImbalanceIsMeasured) {
  // The measure of imbalance: the discretisation's for the inner core
  // where it floats, well above it where it does not, the mantle's
  // unchanged.
  auto imbalance = [](real_t shift) {
    Planet s(2, 3.0, 0, shift);
    RigidBalanceOptions quiet;
    quiet.warn = 1.0;
    ReferenceEquilibriumStress stress(s.fes_u, s.fes_p, s.load, nullptr,
                                      nullptr, false, &s.components, quiet);
    Vector result(stress.RigidImbalance());
    return result;
  };
  const Vector centred = imbalance(0.0), moved = imbalance(0.02);
  std::cout << "imbalance, centred: " << centred(0) << " " << centred(1)
            << "; moved 0.02: " << moved(0) << " " << moved(1) << "\n";
  ASSERT_EQ(centred.Size(), 2);
  EXPECT_LT(centred.Max(), 1e-4);
  EXPECT_GT(moved.Max(), 100.0 * centred.Max());
}

// The state with the inner core off the centre by `shift`: in the nodes
// of the mesh, or (mapped) by a mapping of the centred mesh. One
// continuation for both, the harmonic one of the moved mesh.
struct OffCentre {
  Vector rigid_load, imbalance;
  real_t datum = 0.0, norm = 0.0;

  OffCentre(bool mapped, real_t shift) {
    const int dim = 2;
    Mesh centred = LoadMesh(dim, 0, 0.0), moved = LoadMesh(dim, 0, shift);
    Mesh& parent = mapped ? centred : moved;
    Array<int> body_attr({1, 3}), complement_attr({2, 4}), shell({2});
    std::vector<Array<int>> components{Array<int>({1}), Array<int>({3})};
    SubMesh body = SubMesh::CreateFromDomain(parent, body_attr);
    SubMesh complement = SubMesh::CreateFromDomain(parent, complement_attr);
    SubMesh moved_body = SubMesh::CreateFromDomain(moved, body_attr);
    SubMesh moved_complement =
        SubMesh::CreateFromDomain(moved, complement_attr);
    H1_FECollection fec(2, dim), fec_p(1, dim);
    FiniteElementSpace fes_zeta(&parent, &fec), fes_u(&body, &fec, dim),
        fes_c(&complement, &fec, dim), fes_p(&body, &fec_p),
        fes_x(&parent, &fec, dim), moved_u(&moved_body, &fec, dim),
        moved_c(&moved_complement, &fec, dim);
    HarmonicContinuation E(moved_u, moved_c);

    VectorFunctionCoefficient shift_field(
        dim, [shift](const Vector& x, Vector& h) {
          MoveInnerCore(shift, x, h);
          h -= x;
        });
    GridFunction h_parent(&fes_x), h_body(&fes_u), h_complement(&fes_c);
    h_parent.ProjectCoefficient(shift_field);
    h_body.ProjectCoefficient(shift_field);
    h_complement.ProjectCoefficient(shift_field);
    IdentityDiffeomorphism identity(dim);
    DisplacedDiffeomorphism displaced(identity);
    displaced.AddField(h_parent);
    displaced.AddField(h_body);
    displaced.AddField(h_complement);
    Diffeomorphism* map = mapped ? &displaced : nullptr;

    Radial model(dim, 3.0);
    TabulatedProfile profile = ShellProfile(model);
    SolidDensity rho_physical(3.0);
    JacobianCoefficient jacobian(displaced);
    ProductCoefficient rho_mesh(jacobian, rho_physical);
    Coefficient& rho =
        mapped ? static_cast<Coefficient&>(rho_mesh) : rho_physical;
    EquilibriumPotential potential(
        fes_zeta, rho, std::vector<ProfileRegion>{{shell, &profile}}, kG, 16,
        map);
    Vector start(1);
    start = 2.2;
    potential.SetStartFromDensities(start);
    EXPECT_TRUE(potential.Solve());
    ReferenceLoad load =
        AssembleReferenceLoad(fes_u, fes_c, E, potential.Potential(), kG,
                              {{shell, &profile}}, nullptr, nullptr, map);
    RigidBalanceOptions quiet;
    quiet.warn = 1.0;
    ReferenceEquilibriumStress stress(fes_u, fes_p, load, nullptr, nullptr,
                                      false, &components, quiet, map);
    rigid_load = stress.RigidLoad();
    imbalance = stress.RigidImbalance();
    datum = stress.OptimalData()(0);
    norm = stress.StressNorm();
  }
};

TEST(InnerCore, MovedByAMappingAsInTheNodes) {
  // The inner core off the centre by a mapping of the centred mesh: the
  // rigid motions of each component are then those of its image, and
  // the state is the one with the displacement in the mesh's nodes.
  const OffCentre nodes(false, 0.02), mapped(true, 0.02);
  Vector d(mapped.rigid_load);
  d -= nodes.rigid_load;
  std::cout << "by mapping against nodes: rigid load "
            << d.Norml2() / nodes.rigid_load.Norml2() << ", datum "
            << mapped.datum / nodes.datum - 1.0 << ", norm "
            << mapped.norm / nodes.norm - 1.0 << "\n";
  EXPECT_LT(d.Norml2(), 1e-10 * nodes.rigid_load.Norml2());
  EXPECT_NEAR(mapped.datum / nodes.datum, 1.0, 1e-10);
  EXPECT_NEAR(mapped.norm / nodes.norm, 1.0, 1e-8);
  EXPECT_NEAR(mapped.imbalance(0) / nodes.imbalance(0), 1.0, 1e-8);
  // And it is out of balance: the comparison is of a force that is
  // there.
  EXPECT_GT(nodes.imbalance(0), 1e-2);
}

TEST(InnerCoreDeathTest, AnInnerCoreOutOfBalanceCanBeRefused) {
  Planet s(2, 3.0, 0, 0.02);
  RigidBalanceOptions strict;
  strict.refuse = 1e-4;
  EXPECT_DEATH(ReferenceEquilibriumStress(s.fes_u, s.fes_p, s.load, nullptr,
                                          nullptr, false, &s.components,
                                          strict),
               "only where it floats");
}
