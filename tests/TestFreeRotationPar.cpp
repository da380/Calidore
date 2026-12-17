/*
  The rate of rotation as an unknown, in parallel: the same body solved
  on the ranks of the world and by each rank alone, and the two compared.

  The body is the canned ball with a fluid core and a buffer, its core
  oblate and a little triaxial (the change of shape falling to nothing at
  the surface) as a mapping of the mesh, turning about its axis of
  greatest moment. Its equilibrium potential and stress are solved for in
  the turning frame.

  - The linear referential class with a profile fluid and the rate's
    border (SetSpin), under a load of degree 2 about an axis that is none
    of the body's: the change of the rate, the displacement and the
    fluid's shift.
  - The nonlinear class with the rate and the point the axis passes
    through as unknowns (SetRotation), a profile fluid and a thin ocean
    whose water an ice cap off the axis has taken: the rate, the centre,
    the sea surface's level and the ocean's area.
  - The static adjoint at that state (SolveTangent()): a measurement of
    the sea over a patch (SeaRise()), its derivative in the ice's size
    by the adjoint state and by the state's derivative, which agree, and
    against the serial problem's.
*/

#include <iostream>
#include <memory>
#include <string>

#include "EquilibriumPotentialTestCommon.hpp"

using namespace mfem;
using namespace Calidore;
using namespace equilibrium_potential_test;

namespace {

int num_checks = 0;
int num_fails = 0;

void Check(double err, double tol, const std::string& what) {
  num_checks++;
  const bool ok = err <= tol;
  if (!ok) {
    num_fails++;
  }
  if (Mpi::Root()) {
    std::cout << (ok ? "  ok    " : "  FAIL  ") << what << ": " << err
              << " (tolerance " << tol << ")\n";
  }
}

double RelErr(double a, double b) { return std::abs(a - b) / std::abs(b); }

double RelErr(const Vector& a, const Vector& b) {
  Vector d(a);
  d -= b;
  return d.Norml2() / b.Norml2();
}

constexpr real_t kShape = 0.05;
constexpr real_t kOmega2 = 0.5;

void Shape(const Vector& x, Vector& xi) {
  const real_t r = x.Norml2();
  const real_t q = 0.5 * (x(0) * x(0) + x(1) * x(1)) - x(2) * x(2) +
                   0.3 * (x(0) * x(0) - x(1) * x(1));
  const real_t s = (kR - r) / (kR - kRc);
  const real_t t = r <= kRc ? 1.0 : (r >= kR ? 0.0 : s * s);
  xi = x;
  xi *= 1.0 + kShape * t * q;
}

void Shift(const Vector& x, Vector& h) {
  Shape(x, h);
  h -= x;
}

// The cosine of the angle from an axis that is none of the body's.
real_t Cosine(const Vector& x) {
  const real_t a[3] = {std::sin(0.5) * std::cos(0.3),
                       std::sin(0.5) * std::sin(0.3), std::cos(0.5)};
  return (a[0] * x(0) + a[1] * x(1) + a[2] * x(2)) / x.Norml2();
}

// The stress of the equilibrium, given on the mesh, as the law about the
// mapped body has it: F S F^T / J.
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

struct Found {
  bool linear_solved = false, nonlinear_solved = false;
  Vector rate_change;
  real_t linear_u = 0.0, linear_shift = 0.0;
  Vector rate, centre;
  real_t sea_level = 0.0, area = 0.0, u = 0.0, sea_residual = 0.0;
  int iterations = 0;
  // The adjoint: a measurement of the sea, its derivative in the ice's
  // size by the adjoint state and by the state's derivative.
  bool adjoint_solved = false, tangent_solved = false;
  real_t sea_rise = 0.0, by_adjoint = 0.0, by_tangent = 0.0;
  real_t third = 0.0;
  bool state_kept = false;
};

Found Run(MPI_Comm comm) {
  const int dim = 3, order = 2;
  Found found;
  Mesh serial("../data/spherical_fluid_core_buffer_3d.mesh", 1, 1);
  ParMesh parent(comm, serial);
  serial.Clear();
  Array<int> body_attr({2}), complement_attr({1, 3}), core({1});
  ParSubMesh body = ParSubMesh::CreateFromDomain(parent, body_attr);
  ParSubMesh complement =
      ParSubMesh::CreateFromDomain(parent, complement_attr);
  H1_FECollection fec(order, dim), fec_p(order - 1, dim);
  ParFiniteElementSpace fes_u(&body, &fec, dim), fes_zeta(&parent, &fec),
      fes_c(&complement, &fec, dim), fes_p(&body, &fec_p),
      fes_x(&parent, &fec, dim);

  IdentityDiffeomorphism identity(dim);
  DisplacedDiffeomorphism map(identity);
  ParGridFunction h_parent(&fes_x), h_body(&fes_u), h_complement(&fes_c);
  VectorFunctionCoefficient shift(dim, Shift);
  h_parent.ProjectCoefficient(shift);
  h_body.ProjectCoefficient(shift);
  h_complement.ProjectCoefficient(shift);
  map.AddField(h_parent);
  map.AddField(h_body);
  map.AddField(h_complement);

  const Radial model = Model(dim);
  TabulatedProfile profile = ModelProfile(model);
  auto rho_physical = MantleDensity();
  JacobianCoefficient jacobian(map);
  ProductCoefficient rho(jacobian, rho_physical);

  const Vector omega({0.0, 0.0, std::sqrt(kOmega2)});
  CentrifugalSpatialPotential psi(dim, omega);
  SpatialPotentialCoefficient psi_c(psi, &map);
  SpatialPotentialGradientCoefficient grad_psi_c(dim, psi, &map);
  EquilibriumPotential potential(fes_zeta, rho, {{core, &profile}}, kG,
                                 DtNDegree(dim), &map);
  potential.SetAppliedPotential(psi_c);
  Vector start(1);
  start = 2.0;
  potential.SetStartFromDensities(start);
  if (!potential.Solve()) {
    return found;
  }
  auto E = NewRadialContinuation(fes_u, fes_c, core, kRc, kR, OuterRadius(dim));
  AppliedPotential applied{&psi_c, &grad_psi_c, &rho};
  auto load = AssembleReferenceLoad(fes_u, fes_c, *E, potential.Potential(), kG,
                                    {{core, &profile}}, nullptr, &applied,
                                    &map);
  RigidBalanceOptions quiet;
  quiet.warn = 1.0;
  ReferenceEquilibriumStress stress(fes_u, fes_p, load, nullptr, nullptr, false,
                                    nullptr, quiet, &map);
  profile.SetDatum(stress.OptimalData()(0));

  ConstantCoefficient lambda(5.0), mu(5.0);
  IsotropicElasticTensorCoefficient Xi(dim, lambda, mu);
  Array<int> surface(body.bdr_attributes.Max());
  surface = 0;
  surface[body.bdr_attributes.Max() - 1] = 1;
  VectorConstantCoefficient zero(Vector({0.0, 0.0, 0.0}));

  {
    // The linear class with the rate's border.
    RelabelledElasticTensorCoefficient relabelled(dim, Xi, map);
    ReferentialElasticRheology rheology(dim, relabelled, stress, map);
    GridFunctionCoefficient zeta0(&potential.Potential());
    FunctionCoefficient sigma([](const Vector& x) {
      const real_t c = Cosine(x);
      return 1e-3 * 0.5 * (3.0 * c * c - 1.0);
    });
    LinearQuasiStaticReferentialSelfGravitatingProblem problem(
        &fes_u, &fes_zeta, rheology, rho, kG, DtNDegree(dim), &zeta0);
    problem.SetSpin(psi);
    problem.SetProfileFluid(fes_c, *E, {ProfileRegion{core, &profile}});
    problem.SetSurfaceLoad(sigma, surface);
    problem.SetRelTol(1e-11);
    problem.AssembleForce(0.0);
    found.linear_solved = problem.Solve();
    found.rate_change = problem.SpinChange();
    found.linear_u = problem.Displacement().ComputeL2Error(zero);
    found.linear_shift = problem.ProfileFluidShifts()(0);
  }

  {
    // The nonlinear class: the rate and the centre free, an ocean, and
    // an ice cap off the axis made of the ocean's water.
    PushedStress pushed(dim, stress, map);
    QuadraticMaterialLaw law(dim, Xi, &pushed);
    real_t ice_size = 0.012;
    FunctionCoefficient ice([&ice_size](const Vector& x) {
      return ice_size * std::exp(-8.0 * (1.0 - Cosine(x)));
    });
    FunctionCoefficient depth(
        [](const Vector& x) { return -0.03 * x[2] / x.Norml2(); });
    ConstantCoefficient gravity(model.q.back() / (kR * kR));
    const auto make = [&] {
      auto made = std::make_unique<QuasiStaticSelfGravitatingProblem>(
          &fes_u, &fes_zeta, &fes_c, *E, law, rho, kG, DtNDegree(dim), &map);
      made->SetRotation(omega);
      made->SetProfileFluid({{core, &profile}}, potential.Potential());
      made->SetSurfaceLoad(ice, surface);
      made->SetOcean(depth, gravity, 0.4, surface);
      made->Options().refresh_contraction = 0.0;
      made->Options().eliminate_fluid_border = true;
      return made;
    };
    auto held = make();
    auto& problem = *held;
    found.nonlinear_solved = problem.Solve();
    Vector r_u, r_zeta, r_gamma, r_omega;
    problem.Residual(r_u, r_zeta, r_gamma, r_omega);
    found.rate = problem.AngularVelocity();
    found.centre = problem.RotationCentre();
    found.sea_level = problem.SeaLevel();
    found.area = problem.OceanArea();
    found.sea_residual = problem.SeaResidual();
    found.u = problem.Displacement().ComputeL2Error(zero);
    found.iterations = problem.Iterations();

    // The static adjoint at the state found. The measurement: the sea's
    // rise against the solid over a patch of the ocean. Its derivative
    // in the ice's size, by the adjoint state paired with the residual's
    // derivative (differences of the residual at the state held), and
    // by the state's derivative paired with the measurement's.
    using Rows = QuasiStaticSelfGravitatingProblem::StateRows;
    FunctionCoefficient patch([](const Vector& x) {
      const real_t c = (-0.8 * x[2] + 0.6 * x[1]) / x.Norml2();
      return std::exp(-6.0 * (1.0 - c));
    });
    Rows state, measured, adjoint;
    problem.GetState(state);
    found.sea_rise = problem.SeaRise(patch);
    problem.SeaRiseDerivative(patch, measured);
    found.adjoint_solved = problem.SolveTangent(measured, adjoint);
    const real_t eps = 1e-4;
    const auto residual_at = [&](real_t size) {
      ice_size = size;
      auto another = make();
      another->SetState(state);
      Rows r;
      another->Residual(r);
      return r;
    };
    Rows slope = residual_at(0.012 * (1.0 + eps));
    const Rows minus = residual_at(0.012 * (1.0 - eps));
    ice_size = 0.012;
    slope.u -= minus.u;
    slope.zeta -= minus.zeta;
    slope.gamma -= minus.gamma;
    slope.omega -= minus.omega;
    slope.sea -= minus.sea;
    found.by_adjoint = -problem.Pair(adjoint, slope) / (2.0 * eps);
    slope.u.Neg();
    slope.zeta.Neg();
    slope.gamma.Neg();
    slope.omega.Neg();
    slope.sea = -slope.sea;
    Rows derivative;
    found.tangent_solved = problem.SolveTangent(slope, derivative);
    found.by_tangent = problem.Pair(measured, derivative) / (2.0 * eps);

    // The tangent's derivative along the state's derivative on the
    // adjoint state, paired with the state's derivative: the third
    // variation on the three, with every border in it; the elastic
    // terms by their own third variation and the rest by differences of
    // the tangent, so that both are gone through. (The two routes are
    // held together in TestStaticSecondOrder.)
    Rows third;
    ThirdVariationOptions how;
    how.method = ThirdVariationOptions::Method::Exact;
    problem.TangentDerivative(derivative, adjoint, third, how);
    found.third = problem.Pair(third, derivative);
    Rows after;
    problem.GetState(after);
    after.u -= state.u;
    after.zeta -= state.zeta;
    found.state_kept = after.u.Normlinf() == 0.0 && after.zeta.Normlinf() == 0.0;
  }
  return found;
}

}  // namespace

int main(int argc, char* argv[]) {
  Mpi::Init(argc, argv);
  Hypre::Init();

  const Found alone = Run(MPI_COMM_SELF);
  const Found together = Run(MPI_COMM_WORLD);

  Check(alone.linear_solved && together.linear_solved ? 0.0 : 1.0, 0.0,
        "the linear class with the rate's border: solves");
  Check(RelErr(together.rate_change, alone.rate_change), 1e-8,
        "the linear class: the change of the rate");
  Check(RelErr(together.linear_u, alone.linear_u), 1e-8,
        "the linear class: |u|");
  Check(RelErr(together.linear_shift, alone.linear_shift), 1e-8,
        "the linear class: the fluid's shift");
  // The load was seen by the rate.
  Check(together.rate_change.Norml2() > 1e-4 ? 0.0 : 1.0, 0.0,
        "the linear class: the rate changes");

  Check(alone.nonlinear_solved && together.nonlinear_solved ? 0.0 : 1.0, 0.0,
        "the nonlinear class with the rate, the centre and an ocean: solves");
  Vector change(together.rate), change_alone(alone.rate);
  change(2) -= std::sqrt(kOmega2);
  change_alone(2) -= std::sqrt(kOmega2);
  Check(RelErr(change, change_alone), 1e-6,
        "the nonlinear class: the change of the rate");
  Check(RelErr(together.centre, alone.centre), 1e-5,
        "the nonlinear class: the point the axis passes through");
  Check(RelErr(together.sea_level, alone.sea_level), 1e-7,
        "the nonlinear class: the sea surface's level");
  Check(RelErr(together.area, alone.area), 1e-7,
        "the nonlinear class: the ocean's area");
  Check(RelErr(together.u, alone.u), 1e-5, "the nonlinear class: |u|");
  Check(together.iterations == alone.iterations ? 0.0 : 1.0, 0.0,
        "the nonlinear class: iterations");
  Check(std::abs(together.sea_residual) / (0.4 * together.area * 0.03), 1e-10,
        "the nonlinear class: the water's mass is kept");
  // The ice moved the axis and the sea fell.
  Check(change.Norml2() > 1e-5 ? 0.0 : 1.0, 0.0,
        "the nonlinear class: the rate changes");
  Check(together.sea_level < 0.0 ? 0.0 : 1.0, 0.0,
        "the nonlinear class: the sea surface falls");

  Check(alone.adjoint_solved && together.adjoint_solved &&
                alone.tangent_solved && together.tangent_solved
            ? 0.0
            : 1.0,
        0.0, "the adjoint and the state's derivative: solves");
  Check(RelErr(together.sea_rise, alone.sea_rise), 1e-6,
        "the sea's rise over the patch");
  Check(RelErr(together.by_tangent, together.by_adjoint), 1e-6,
        "its derivative in the ice's size: the adjoint against the state's "
        "derivative");
  Check(RelErr(together.by_adjoint, alone.by_adjoint), 1e-5,
        "its derivative in the ice's size: against the serial problem's");
  Check(together.state_kept && alone.state_kept ? 0.0 : 1.0, 0.0,
        "the tangent's derivative leaves the state as it was");
  Check(RelErr(together.third, alone.third), 1e-5,
        "the tangent's derivative on three: against the serial problem's");
  Check(std::abs(together.third) > 0.0 ? 0.0 : 1.0, 0.0,
        "the tangent's derivative on three: not nothing");
  if (Mpi::Root()) {
    std::cout << "the tangent's derivative on three: " << together.third
              << "; the serial problem's " << alone.third << "\n";
  }
  if (Mpi::Root()) {
    std::cout << "the sea's rise over the patch " << together.sea_rise
              << "; its derivative in the ice's size, by the adjoint "
              << together.by_adjoint << ", by the state's derivative "
              << together.by_tangent << "\n";
  }

  if (Mpi::Root()) {
    std::cout << "the linear class: the rate's change (" << together.rate_change(0)
              << ", " << together.rate_change(1) << ", "
              << together.rate_change(2) << "); the nonlinear class: the rate ("
              << together.rate(0) << ", " << together.rate(1) << ", "
              << together.rate(2) << "), the centre (" << together.centre(0)
              << ", " << together.centre(1) << ", " << together.centre(2)
              << "), the sea surface's level " << together.sea_level
              << ", the ocean's area " << together.area << ", "
              << together.iterations << " iterations\n"
              << num_checks - num_fails << " of " << num_checks
              << " checks passed.\n";
  }
  return num_fails == 0 ? 0 : 1;
}
