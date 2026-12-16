/*
  Parallel tests of the continuation of the displacement over everything
  that is not the body (NewRadialContinuation) and of the nonlinear
  self-gravitating class on a shell around an empty cavity. Run with 1,
  2 and 4 ranks; a standalone MPI program that exits with status 1 if
  any check fails.

  Mirrors the serial gates of TestRadialContinuation on the canned ball
  with a core and a buffer: the two tapers on a constant field, the
  rigid rule, the continuation of a smooth field against the serial
  operator's, and on the shell a degree-2 load in two dimensions against
  the serial problem and a uniform load in three against the radial
  integration (the linear problem, the first iteration). The operator is
  made of products of pairings across the ranks, and with the rigid rule
  of the wall's columns gathered to every rank, which is what these runs
  exercise.
*/

#include <mpi.h>

#include <cmath>
#include <iostream>
#include <memory>
#include <numbers>
#include <string>

#include "NonlinearTestCommon.hpp"
#include "mfem.hpp"
#include "Calidore.hpp"

using namespace mfem;
using namespace Calidore;
using namespace nonlinear_test;

namespace {

int num_checks = 0;
int num_failures = 0;

void Check(double value, double bound, const std::string& label) {
  num_checks++;
  const bool ok = std::abs(value) <= bound;
  if (!ok) {
    num_failures++;
  }
  if (Mpi::Root()) {
    std::cout << (ok ? "  ok  " : "  FAIL") << "  " << label << ": |"
              << value << "| <= " << bound << "\n";
  }
}

constexpr double kG = 1.0, kRho = 1.0, kLambda = 5.0, kMu = 5.0;
constexpr double kRc = 3483.0 / 6371.0;
// The canned mesh's outer radius: its buffer is 0.2 in 2-D, 0.6 in 3-D.
inline double ROut(int dim) { return dim == 2 ? 1.2 : 1.6; }

std::string MeshFile(int dim) {
  return dim == 2 ? "../data/spherical_fluid_core_buffer_2d.mesh"
                  : "../data/spherical_fluid_core_buffer_3d.mesh";
}

double Degree2Load(const Vector& x) {
  const double c = x[x.Size() - 1] / x.Norml2();
  return 3.0 * c * c - 1.0;
}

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

double GlobalMax(double v) {
  MPI_Allreduce(MPI_IN_PLACE, &v, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  return v;
}

double TrueNorm(const Vector& t) {
  return std::sqrt(InnerProduct(MPI_COMM_WORLD, t, t));
}

struct Shell {
  Mesh smesh;
  ParMesh parent;
  int dim;
  Array<int> body_attr{2}, complement_attr{1, 3}, cavity_attr{1};
  ParSubMesh body, complement;
  H1_FECollection fec;
  ParFiniteElementSpace fes_u, fes_zeta, fes_c;
  std::unique_ptr<HypreParMatrix> E;
  ConstantCoefficient rho{kRho}, lambda{kLambda}, mu{kMu};
  IsotropicElasticTensorCoefficient Xi;
  QuadraticMaterialLaw law;
  Array<int> surface;

  Shell(int dim_, const RadialContinuationOptions& options = {})
      : smesh(MeshFile(dim_).c_str(), 1, 1),
        parent(MPI_COMM_WORLD, smesh),
        dim(dim_),
        body(ParSubMesh::CreateFromDomain(parent, body_attr)),
        complement(ParSubMesh::CreateFromDomain(parent, complement_attr)),
        fec(2, dim_),
        fes_u(&body, &fec, dim_),
        fes_zeta(&parent, &fec),
        fes_c(&complement, &fec, dim_),
        Xi(dim_, lambda, mu),
        law(dim_, Xi) {
    E = NewRadialContinuation(fes_u, fes_c, cavity_attr, kRc, 1.0, ROut(dim),
                              options);
    surface.SetSize(parent.bdr_attributes.Max());
    surface = 0;
    surface[1] = 1;
  }

  // E applied to a field given on the body, as a field of the complement.
  void Continue(VectorCoefficient& field, ParGridFunction& U) {
    ParGridFunction u(&fes_u);
    u.ProjectCoefficient(field);
    Vector ut, Ut(fes_c.GetTrueVSize());
    u.GetTrueDofs(ut);
    E->Mult(ut, Ut);
    U.SetFromTrueDofs(Ut);
  }
};

// The largest difference at the complement's nodes of a continued field
// from what a rule gives there: rule(x, U_expected) returns false where
// the node is not to be looked at.
template <typename Rule>
double WorstAtNodes(Shell& s, const ParGridFunction& U, Rule&& rule) {
  ParGridFunction X(&s.fes_c);
  VectorFunctionCoefficient id(s.dim,
                               [](const Vector& p, Vector& o) { o = p; });
  X.ProjectCoefficient(id);
  double worst = 0.0;
  Vector x(s.dim), expected(s.dim);
  for (int i = 0; i < s.fes_c.GetNDofs(); i++) {
    for (int d = 0; d < s.dim; d++) {
      x(d) = X(s.fes_c.DofToVDof(i, d));
    }
    if (!rule(x, expected)) {
      continue;
    }
    for (int d = 0; d < s.dim; d++) {
      worst = std::max(
          worst, std::abs(U(s.fes_c.DofToVDof(i, d)) - expected(d)));
    }
  }
  return GlobalMax(worst);
}

void RunBuilder(int dim) {
  const std::string label = std::to_string(dim) + "-D";
  Shell s(dim);
  RadialContinuationOptions rigid_options;
  rigid_options.rigid_cavity = true;
  Shell rigid(dim, rigid_options);

  // A constant field: each node takes its taper of it.
  Vector c(dim);
  c = 0.7;
  c(0) = -0.4;
  VectorConstantCoefficient c_c(c);
  ParGridFunction U(&s.fes_c);
  s.Continue(c_c, U);
  Check(WorstAtNodes(s, U,
                     [&](const Vector& x, Vector& expected) {
                       const double r = x.Norml2();
                       double t = 1.0;
                       if (r < kRc * (1.0 - 1e-9)) {
                         t = (r / kRc) * (r / kRc);
                       } else if (r > 1.0 + 1e-9) {
                         t = (ROut(dim) - r) / (ROut(dim) - 1.0);
                       }
                       expected.Set(t, c);
                       return true;
                     }),
        1e-12, label + ": the tapers of a constant field");

  // The rigid rule: a rigid motion through the cavity.
  VectorFunctionCoefficient rigid_c(dim, RigidField);
  ParGridFunction V(&rigid.fes_c);
  rigid.Continue(rigid_c, V);
  Check(WorstAtNodes(rigid, V,
                     [&](const Vector& x, Vector& expected) {
                       RigidField(x, expected);
                       return x.Norml2() < kRc * (1.0 + 1e-9);
                     }),
        1e-12, label + ": a rigid motion through the cavity, rigid rule");

  // A smooth field against the serial operators.
  VectorFunctionCoefficient smooth(
      dim, [](const Vector& x, Vector& v) { SmoothField(x, v, 1.0, 0.3); });
  Mesh smesh(MeshFile(dim).c_str(), 1, 1);
  Array<int> body_attr({2}), complement_attr({1, 3}), cavity_attr({1});
  SubMesh sbody = SubMesh::CreateFromDomain(smesh, body_attr);
  SubMesh scomp = SubMesh::CreateFromDomain(smesh, complement_attr);
  FiniteElementSpace sfes_u(&sbody, &s.fec, dim), sfes_c(&scomp, &s.fec, dim);
  GridFunction su(&sfes_u), sU(&sfes_c);
  su.ProjectCoefficient(smooth);
  int k = 0;
  for (Shell* shell : {&s, &rigid}) {
    auto sE = NewRadialContinuation(sfes_u, sfes_c, cavity_attr, kRc, 1.0,
                                    ROut(dim), k == 0 ? RadialContinuationOptions()
                                                  : rigid_options);
    sE->Mult(su, sU);
    ParGridFunction W(&shell->fes_c);
    shell->Continue(smooth, W);
    Vector Wt;
    W.GetTrueDofs(Wt);
    Check(TrueNorm(Wt) / sU.Norml2() - 1.0, 1e-11,
          label + ": a smooth field's continuation against the serial "
                  "operator's, " +
              (k == 0 ? "tapered" : "rigid"));
    k++;
  }
}

// A shell between two walls, on the canned ball with an inner core: the
// continuation of a smooth field against the serial operator's.
void RunTwoWalls(int dim) {
  const std::string label = std::to_string(dim) + "-D, two walls";
  const double r_inner = 1230.0 / 6371.0, r_out = dim == 2 ? 1.2 : 1.4;
  Mesh smesh(dim == 2 ? "../data/earth_innercore_2d.msh"
                      : "../data/earth_innercore_3d.msh",
             1, 1);
  Array<int> body_attr({1, 3}), complement_attr({2, 4}), cavity_attr({2});
  H1_FECollection fec(2, dim);
  RadialContinuationOptions options;
  options.inner_wall_radius = r_inner;
  VectorFunctionCoefficient smooth(
      dim, [](const Vector& x, Vector& v) { SmoothField(x, v, 1.0, 0.3); });

  SubMesh sbody = SubMesh::CreateFromDomain(smesh, body_attr);
  SubMesh scomp = SubMesh::CreateFromDomain(smesh, complement_attr);
  FiniteElementSpace sfes_u(&sbody, &fec, dim), sfes_c(&scomp, &fec, dim);
  GridFunction su(&sfes_u), sU(&sfes_c);
  su.ProjectCoefficient(smooth);
  auto sE = NewRadialContinuation(sfes_u, sfes_c, cavity_attr, kRc, 1.0, r_out,
                                  options);
  sE->Mult(su, sU);

  ParMesh pmesh(MPI_COMM_WORLD, smesh);
  ParSubMesh body = ParSubMesh::CreateFromDomain(pmesh, body_attr);
  ParSubMesh comp = ParSubMesh::CreateFromDomain(pmesh, complement_attr);
  ParFiniteElementSpace fes_u(&body, &fec, dim), fes_c(&comp, &fec, dim);
  auto E = NewRadialContinuation(fes_u, fes_c, cavity_attr, kRc, 1.0, r_out,
                                 options);
  ParGridFunction u(&fes_u);
  u.ProjectCoefficient(smooth);
  Vector ut, Ut(fes_c.GetTrueVSize());
  u.GetTrueDofs(ut);
  E->Mult(ut, Ut);
  Check(TrueNorm(Ut) / sU.Norml2() - 1.0, 1e-11,
        label + ": a smooth field's continuation against the serial "
                "operator's");
}

void RunShell(int dim) {
  const std::string label = std::to_string(dim) + "-D shell";
  Shell s(dim);
  FunctionCoefficient degree2([](const Vector& x) {
    return 0.05 * (1.0 + 0.5 * Degree2Load(x));
  });
  ConstantCoefficient uniform(0.05);
  Coefficient& sigma = dim == 2 ? static_cast<Coefficient&>(degree2)
                                : static_cast<Coefficient&>(uniform);
  QuasiStaticSelfGravitatingProblem p(&s.fes_u, &s.fes_zeta, &s.fes_c, *s.E,
                                      s.law, s.rho, kG, dim == 2 ? 16 : 8);
  Array<int> body_surface(s.body.bdr_attributes.Max());
  body_surface = 0;
  body_surface[1] = 1;
  p.SetSurfaceLoad(sigma, body_surface);
  // The reference without load is exact; the linear problem is the first
  // iteration.
  p.Options().max_iterations = 1;
  (void)p.Solve();
  FunctionCoefficient Y(Degree2Load);
  ConstantCoefficient one(1.0);
  ParLinearForm observe(&s.fes_u);
  observe.AddBoundaryIntegrator(
      new VectorBoundaryFluxLFIntegrator(dim == 2 ? static_cast<Coefficient&>(Y)
                                                  : static_cast<Coefficient&>(one)),
      body_surface);
  observe.Assemble();
  const double value =
      observe(static_cast<const ParGridFunction&>(p.Displacement()));

  if (dim == 3) {
    // tests/radial_hollow_shell.py: u_r at the surface in the linear
    // problem.
    Check(value / (4.0 * std::numbers::pi) / -1.096533221e-2 - 1.0, 1e-2,
          label + ": uniform load, the surface against the radial solution");
    return;
  }
  // The serial problem.
  Mesh smesh(MeshFile(dim).c_str(), 1, 1);
  Array<int> body_attr({2}), complement_attr({1, 3}), cavity_attr({1});
  SubMesh sbody = SubMesh::CreateFromDomain(smesh, body_attr);
  SubMesh scomp = SubMesh::CreateFromDomain(smesh, complement_attr);
  FiniteElementSpace sfes_u(&sbody, &s.fec, dim), sfes_zeta(&smesh, &s.fec),
      sfes_c(&scomp, &s.fec, dim);
  auto sE = NewRadialContinuation(sfes_u, sfes_c, cavity_attr, kRc, 1.0, ROut(dim));
  QuasiStaticSelfGravitatingProblem sp(&sfes_u, &sfes_zeta, &sfes_c, *sE, s.law,
                                       s.rho, kG, 16);
  sp.SetSurfaceLoad(sigma, body_surface);
  sp.Options().max_iterations = 1;
  (void)sp.Solve();
  LinearForm sobserve(&sfes_u);
  sobserve.AddBoundaryIntegrator(new VectorBoundaryFluxLFIntegrator(Y),
                                 body_surface);
  sobserve.Assemble();
  Check(value / sobserve(sp.Displacement()) - 1.0, 1e-8,
        label + ": degree-2 load, the observable against the serial "
                "problem's");
}

}  // namespace

int main(int argc, char* argv[]) {
  Mpi::Init(argc, argv);
  Hypre::Init();
  RunBuilder(2);
  RunBuilder(3);
  RunTwoWalls(2);
  RunTwoWalls(3);
  RunShell(2);
  RunShell(3);
  if (Mpi::Root()) {
    std::cout << num_checks << " checks, " << num_failures << " failures\n";
  }
  return num_failures == 0 ? 0 : 1;
}
