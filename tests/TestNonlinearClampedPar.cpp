/*
  Parallel tests for QuasiStaticClampedProblem (nonlinear_problem.hpp), on
  the body of TestNonlinearClamped.cpp. Run with 1, 2 and 4 ranks; a
  standalone MPI program that fails if any check does.

  Every rank also builds the serial problem on the whole mesh; the
  parallel and serial solutions are compared through quantities that do
  not depend on the partition (the L2 norm of the displacement, the
  energy, the corrections of each iteration). In parallel as well: the
  residual against differences of the energy and the tangent against
  differences of the residual, at a state that is not the reference; the
  affine patch; the reference as the solution without loads; and a
  relabelled body under a load given by a stress. And a solve that
  stops at the floor of rounding (NewtonOptions::floor_tol); and the
  law asked at each point by each coefficient (SetLawAtPoints(false))
  against the law at all the points at once, which every other case
  here runs on.
*/

#include <mpi.h>

#include <cmath>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "Calidore.hpp"
#include "NonlinearTestCommon.hpp"
#include "mfem.hpp"

using namespace mfem;
using namespace Calidore;
using namespace nonlinear_test;

namespace {

int num_checks = 0;
int num_fails = 0;

void Check(double err, double tol, const std::string& what) {
  num_checks++;
  if (!(err <= tol)) {
    num_fails++;
    if (Mpi::Root()) {
      std::cout << "FAIL: " << what << "  (err = " << err << ", tol = " << tol
                << ")\n";
    }
  }
}

double RelErr(double a, double b) { return std::abs(a - b) / std::abs(b); }

double L2Norm(const GridFunction& u) {
  auto zero = Vector(u.FESpace()->GetVDim());
  zero = 0.0;
  auto z = VectorConstantCoefficient(zero);
  return u.ComputeL2Error(z);  // global for a ParGridFunction
}

// The pairing of a dual vector in the vdof layout with a field.
double Pair(ParFiniteElementSpace& fes, const Vector& dual,
            const ParGridFunction& field) {
  auto dual_true = Vector(fes.GetTrueVSize());
  fes.GetProlongationMatrix()->MultTranspose(dual, dual_true);
  auto field_true = Vector(fes.GetTrueVSize());
  field.GetTrueDofs(field_true);
  return InnerProduct(fes.GetComm(), dual_true, field_true);
}

void RunCase(int dim, int order, int type, const std::string& label) {
  auto smesh = MakeBody(dim, type, dim == 2 ? 4 : 2);
  auto bottom = Marker(smesh, 1);
  auto top = Marker(smesh, TopAttribute(dim));
  auto fec = H1_FECollection(order, dim);
  auto material = Material(dim);
  auto& law = material.cubic;
  auto traction = VectorConstantCoefficient(TopTraction(dim, 0.04));

  // Serial reference on every rank.
  auto sfes = FiniteElementSpace(&smesh, &fec, dim);
  auto serial = QuasiStaticClampedProblem(&sfes, law, bottom, traction, top);
  Check(serial.Solve() ? 0.0 : 1.0, 0.0, label + " serial solve");
  const auto u_ref = L2Norm(serial.Displacement());
  const auto energy_ref = serial.Energy();

  auto pmesh = ParMesh(MPI_COMM_WORLD, smesh);
  auto fes = ParFiniteElementSpace(&pmesh, &fec, dim);
  auto problem = QuasiStaticClampedProblem(&fes, law, bottom, traction, top);
  Check(problem.IsParallel() ? 0.0 : 1.0, 0.0, label + " parallel space");
  Check(problem.Solve() ? 0.0 : 1.0, 0.0, label + " solve");
  Check(RelErr(L2Norm(problem.Displacement()), u_ref), 1e-8, label + " |u|");
  Check(RelErr(problem.Energy(), energy_ref), 1e-8, label + " energy");
  const auto& steps = problem.Corrections();
  const auto& steps_ref = serial.Corrections();
  Check(steps.size() == steps_ref.size() ? 0.0 : 1.0, 0.0,
        label + " iterations");
  for (auto k = 0u; k < steps.size() && k < steps_ref.size(); k++) {
    if (steps_ref[k] > 1e-8 * u_ref) {
      Check(RelErr(steps[k], steps_ref[k]), 1e-4,
            label + " correction " + std::to_string(k + 1));
    }
  }

  // Derivatives at a state that is not the reference, along directions
  // that vanish on the clamped part, by the fourth-order central
  // difference.
  auto zero_vector = Vector(dim);
  zero_vector = 0.0;
  auto zero = VectorConstantCoefficient(zero_vector);
  auto state = VectorFunctionCoefficient(
      dim, [](const Vector& x, Vector& u) { SmoothField(x, u, 0.04, 0.3); });
  auto v_c = VectorFunctionCoefficient(
      dim, [](const Vector& x, Vector& u) { SmoothField(x, u, 1.0, 1.1); });
  auto w_c = VectorFunctionCoefficient(
      dim, [](const Vector& x, Vector& u) { SmoothField(x, u, 1.0, 2.7); });
  auto u0 = ParGridFunction(&fes), v = ParGridFunction(&fes),
       w = ParGridFunction(&fes);
  u0.ProjectCoefficient(state);
  v.ProjectCoefficient(v_c);
  w.ProjectCoefficient(w_c);
  v.ProjectBdrCoefficient(zero, bottom);
  w.ProjectBdrCoefficient(zero, bottom);

  auto& u = problem.Displacement();
  const auto h = 1e-4;
  auto derivative = [&](const ParGridFunction& direction, auto&& value) {
    auto at = [&](double step) {
      u = u0;
      u.Add(step, direction);
      return value();
    };
    return (8.0 * (at(h) - at(-h)) - (at(2.0 * h) - at(-2.0 * h))) /
           (12.0 * h);
  };

  u = u0;
  auto r = Vector();
  problem.Residual(r);
  const auto rv = Pair(fes, r, v);
  const auto dE = derivative(v, [&] { return problem.Energy(); });
  Check(RelErr(dE, rv), 1e-8, label + " residual is the energy's variation");

  u = u0;
  const auto& K = *problem.Tangent().SystemMatrix().As<HypreParMatrix>();
  auto v_true = Vector(fes.GetTrueVSize()), w_true = Vector(fes.GetTrueVSize());
  v.GetTrueDofs(v_true);
  w.GetTrueDofs(w_true);
  auto Kw = Vector(fes.GetTrueVSize());
  K.Mult(w_true, Kw);
  const auto vKw = InnerProduct(fes.GetComm(), v_true, Kw);
  const auto dr = derivative(w, [&] {
    auto at = Vector();
    problem.Residual(at);
    return Pair(fes, at, v);
  });
  Check(RelErr(dr, vKw), 1e-8, label + " tangent is the residual's variation");
}

// A law whose tangent is not symmetric (SkewedLaw): the solve, by
// flexible GMRES, against the serial problem's, and the tangent against
// differences of the residual, either way round.
void RunSkewed(int dim, int order, int type, const std::string& label) {
  auto smesh = MakeBody(dim, type, dim == 2 ? 4 : 2);
  auto bottom = Marker(smesh, 1);
  auto top = Marker(smesh, TopAttribute(dim));
  auto fec = H1_FECollection(order, dim);
  auto material = Material(dim);
  auto law = SkewedLaw(material.cubic, 0.5);
  auto traction = VectorConstantCoefficient(TopTraction(dim, 0.04));

  auto sfes = FiniteElementSpace(&smesh, &fec, dim);
  auto serial = QuasiStaticClampedProblem(&sfes, law, bottom, traction, top);
  Check(serial.Solve() ? 0.0 : 1.0, 0.0, label + " serial solve");
  const auto u_ref = L2Norm(serial.Displacement());

  auto pmesh = ParMesh(MPI_COMM_WORLD, smesh);
  auto fes = ParFiniteElementSpace(&pmesh, &fec, dim);
  auto problem = QuasiStaticClampedProblem(&fes, law, bottom, traction, top);
  Check(problem.Solve() ? 0.0 : 1.0, 0.0, label + " solve");
  Check(RelErr(L2Norm(problem.Displacement()), u_ref), 1e-8, label + " |u|");
  Check(problem.Iterations() == serial.Iterations() ? 0.0 : 1.0, 0.0,
        label + " iterations");

  auto zero_vector = Vector(dim);
  zero_vector = 0.0;
  auto zero = VectorConstantCoefficient(zero_vector);
  auto state = VectorFunctionCoefficient(
      dim, [](const Vector& x, Vector& u) { SmoothField(x, u, 0.04, 0.3); });
  auto v_c = VectorFunctionCoefficient(
      dim, [](const Vector& x, Vector& u) { SmoothField(x, u, 1.0, 1.1); });
  auto w_c = VectorFunctionCoefficient(
      dim, [](const Vector& x, Vector& u) { SmoothField(x, u, 1.0, 2.7); });
  auto u0 = ParGridFunction(&fes), v = ParGridFunction(&fes),
       w = ParGridFunction(&fes);
  u0.ProjectCoefficient(state);
  v.ProjectCoefficient(v_c);
  w.ProjectCoefficient(w_c);
  v.ProjectBdrCoefficient(zero, bottom);
  w.ProjectBdrCoefficient(zero, bottom);

  auto& u = problem.Displacement();
  const auto h = 1e-4;
  auto derivative = [&](const ParGridFunction& direction,
                        const ParGridFunction& with) {
    auto at = [&](double step) {
      u = u0;
      u.Add(step, direction);
      auto r = Vector();
      problem.Residual(r);
      return Pair(fes, r, with);
    };
    return (8.0 * (at(h) - at(-h)) - (at(2.0 * h) - at(-2.0 * h))) /
           (12.0 * h);
  };
  u = u0;
  const auto& K = *problem.Tangent().SystemMatrix().As<HypreParMatrix>();
  auto v_true = Vector(fes.GetTrueVSize()), w_true = Vector(fes.GetTrueVSize());
  v.GetTrueDofs(v_true);
  w.GetTrueDofs(w_true);
  auto Kw = Vector(fes.GetTrueVSize()), Kv = Vector(fes.GetTrueVSize());
  K.Mult(w_true, Kw);
  K.Mult(v_true, Kv);
  const auto vKw = InnerProduct(fes.GetComm(), v_true, Kw);
  const auto wKv = InnerProduct(fes.GetComm(), w_true, Kv);
  Check(RelErr(derivative(w, v), vKw), 1e-8,
        label + " tangent is the residual's variation");
  Check(RelErr(derivative(v, w), wKv), 1e-8,
        label + " and its transpose the other way round");
  Check(std::abs(wKv - vKw) > 1e-2 * std::abs(vKw) ? 0.0 : 1.0, 0.0,
        label + " the tangent is not symmetric");

  // The law with an energy by conjugate gradients, and the same law
  // declared without symmetry by flexible GMRES: the same state, in
  // linear iterations of the same order.
  auto declared = SkewedLaw(material.cubic, 0.0);
  auto by_cg =
      QuasiStaticClampedProblem(&fes, material.cubic, bottom, traction, top);
  auto by_gmres =
      QuasiStaticClampedProblem(&fes, declared, bottom, traction, top);
  by_cg.Options().refresh_contraction = 0.0;
  by_gmres.Options().refresh_contraction = 0.0;
  Check(by_cg.Solve() && by_gmres.Solve() ? 0.0 : 1.0, 0.0,
        label + " the law itself, both methods: solves");
  Check(RelErr(L2Norm(by_gmres.Displacement()), L2Norm(by_cg.Displacement())),
        1e-9, label + " the law itself: one state by both methods");
  Check(static_cast<double>(by_gmres.Tangent().TotalIterations()),
        1.2 * by_cg.Tangent().TotalIterations(),
        label + " flexible GMRES's iterations against conjugate gradients'");
}

// A law that holds a history (a StageLaw), its start a field at the
// points of the problem's rule given by the place, so that it is one
// field on any ranks: the solve and the internal variables read off
// after it against the serial problem's, and the tangent against
// differences of the residual. With the Maxwell law, or with the law
// whose stage is not symmetric.
void RunHistory(int dim, int order, int type, bool steered,
                const std::string& label) {
  auto smesh = MakeBody(dim, type, dim == 2 ? 4 : 2);
  auto bottom = Marker(smesh, 1);
  auto top = Marker(smesh, TopAttribute(dim));
  auto fec = H1_FECollection(order, dim);
  auto maxwell = Maxwell(dim);
  auto other = SteeredLaw(dim);
  InternalVariableLaw& law =
      steered ? static_cast<InternalVariableLaw&>(other) : maxwell.law;
  auto traction = VectorConstantCoefficient(TopTraction(dim, 0.03));
  const auto h = 0.9;

  // The solve, and the sum over the points of the weighted square of the
  // internal variables read off after it.
  struct Found {
    bool solved = false;
    double u = 0.0, internal = 0.0;
    int iterations = 0;
  };
  auto solve = [&](FiniteElementSpace& fes, StageLaw& stage,
                   QuasiStaticClampedProblem& problem,
                   QuadratureFunction& start) {
    Found found;
    FillByPlace(start, 0.03, 0.4);
    stage.SetStart(start);
    stage.SetWeight(h);
    found.solved = problem.Solve();
    found.u = L2Norm(problem.Displacement());
    found.iterations = problem.Iterations();
    auto record = QuadratureFunction(start.GetSpace(), law.NumInternal());
    record = 0.0;
    Check(problem.EvaluateLaw() ? 0.0 : 1.0, 0.0, "the law at the state found");
    record = stage.LastInternalVariables();
    auto* mesh = fes.GetMesh();
    auto values = Vector();
    auto sum = 0.0;
    for (auto e = 0; e < mesh->GetNE(); e++) {
      auto* T = mesh->GetElementTransformation(e);
      const auto& rule = start.GetSpace()->GetIntRule(e);
      for (auto q = 0; q < rule.GetNPoints(); q++) {
        const auto& ip = rule.IntPoint(q);
        T->SetIntPoint(&ip);
        record.GetValues(e, q, values);
        sum += ip.weight * T->Weight() * (values * values);
      }
    }
    found.internal = sum;
    return found;
  };

  auto sfes = FiniteElementSpace(&smesh, &fec, dim);
  auto serial_stage = StageLaw(law);
  auto serial =
      QuasiStaticClampedProblem(&sfes, serial_stage, bottom, traction, top);
  auto serial_start = QuadratureFunction(&serial.LawSpace(), law.NumInternal());
  const auto reference = solve(sfes, serial_stage, serial, serial_start);

  auto pmesh = ParMesh(MPI_COMM_WORLD, smesh);
  auto fes = ParFiniteElementSpace(&pmesh, &fec, dim);
  auto stage = StageLaw(law);
  auto problem = QuasiStaticClampedProblem(&fes, stage, bottom, traction, top);
  auto start = QuadratureFunction(&problem.LawSpace(), law.NumInternal());
  auto found = solve(fes, stage, problem, start);
  MPI_Allreduce(MPI_IN_PLACE, &found.internal, 1, MPI_DOUBLE, MPI_SUM,
                MPI_COMM_WORLD);
  Check(reference.solved && found.solved ? 0.0 : 1.0, 0.0, label + " solves");
  Check(RelErr(found.u, reference.u), 1e-8, label + " |u|");
  Check(RelErr(found.internal, reference.internal), 1e-8,
        label + " the internal variables read off");
  Check(found.iterations == reference.iterations ? 0.0 : 1.0, 0.0,
        label + " iterations");
  Check(reference.u > 1e-3 ? 0.0 : 1.0, 0.0, label + " a displacement");

  // The tangent with the history present.
  auto zero_vector = Vector(dim);
  zero_vector = 0.0;
  auto zero = VectorConstantCoefficient(zero_vector);
  auto state = VectorFunctionCoefficient(
      dim, [](const Vector& x, Vector& u) { SmoothField(x, u, 0.04, 0.3); });
  auto v_c = VectorFunctionCoefficient(
      dim, [](const Vector& x, Vector& u) { SmoothField(x, u, 1.0, 1.1); });
  auto w_c = VectorFunctionCoefficient(
      dim, [](const Vector& x, Vector& u) { SmoothField(x, u, 1.0, 2.7); });
  auto u0 = ParGridFunction(&fes), v = ParGridFunction(&fes),
       w = ParGridFunction(&fes);
  u0.ProjectCoefficient(state);
  v.ProjectCoefficient(v_c);
  w.ProjectCoefficient(w_c);
  v.ProjectBdrCoefficient(zero, bottom);
  w.ProjectBdrCoefficient(zero, bottom);
  auto& u = problem.Displacement();
  const auto step = 1e-4;
  auto derivative = [&] {
    auto at = [&](double length) {
      u = u0;
      u.Add(length, w);
      auto r = Vector();
      problem.Residual(r);
      return Pair(fes, r, v);
    };
    return (8.0 * (at(step) - at(-step)) - (at(2.0 * step) - at(-2.0 * step))) /
           (12.0 * step);
  };
  u = u0;
  const auto& K = *problem.Tangent().SystemMatrix().As<HypreParMatrix>();
  auto v_true = Vector(fes.GetTrueVSize()), w_true = Vector(fes.GetTrueVSize());
  v.GetTrueDofs(v_true);
  w.GetTrueDofs(w_true);
  auto Kw = Vector(fes.GetTrueVSize());
  K.Mult(w_true, Kw);
  const auto vKw = InnerProduct(fes.GetComm(), v_true, Kw);
  Check(RelErr(derivative(), vKw), 1e-7,
        label + " tangent is the residual's variation");
}

// Backtracking (NewtonOptions::backtracking) under a traction that
// whole corrections do not reach: the lengths taken and the state, and
// the serial problem's.
void RunBacktracking(const std::string& label) {
  const auto dim = 2;
  auto smesh = MakeBody(dim, 0, 8);
  auto bottom = Marker(smesh, 1);
  auto top = Marker(smesh, TopAttribute(dim));
  auto fec = H1_FECollection(2, dim);
  auto material = Material(dim);
  auto traction = VectorConstantCoefficient(TopTraction(dim, 0.4));

  auto sfes = FiniteElementSpace(&smesh, &fec, dim);
  auto serial =
      QuasiStaticClampedProblem(&sfes, material.cubic, bottom, traction, top);
  serial.Options().refresh_contraction = 0.0;
  serial.Options().backtracking = 8;
  Check(serial.Solve() ? 0.0 : 1.0, 0.0, label + " serial solve");

  auto pmesh = ParMesh(MPI_COMM_WORLD, smesh);
  auto fes = ParFiniteElementSpace(&pmesh, &fec, dim);
  auto problem =
      QuasiStaticClampedProblem(&fes, material.cubic, bottom, traction, top);
  problem.Options().refresh_contraction = 0.0;
  problem.Options().backtracking = 8;
  Check(problem.Solve() ? 0.0 : 1.0, 0.0, label + " solve");
  Check(RelErr(L2Norm(problem.Displacement()), L2Norm(serial.Displacement())),
        1e-8, label + " |u|");
  const auto& lengths = problem.StepLengths();
  const auto& lengths_ref = serial.StepLengths();
  Check(lengths.size() == lengths_ref.size() ? 0.0 : 1.0, 0.0,
        label + " iterations");
  for (auto k = 0u; k < lengths.size() && k < lengths_ref.size(); k++) {
    Check(std::abs(lengths[k] - lengths_ref[k]), 0.0,
          label + " the length of correction " + std::to_string(k + 1));
  }
  Check(!lengths.empty() && lengths.front() < 1.0 ? 0.0 : 1.0, 0.0,
        label + " the first correction is shortened");
}

// The floor of rounding in parallel: at a small load and a tolerance
// tighter than the floor, the solve stops as converged with
// NewtonOptions::floor_tol and says so, at the serial problem's state.
void RunFloor(const std::string& label) {
  const auto dim = 2;
  auto smesh = MakeBody(dim, 0, 4);
  auto bottom = Marker(smesh, 1);
  auto top = Marker(smesh, TopAttribute(dim));
  auto fec = H1_FECollection(2, dim);
  auto material = Material(dim);
  auto traction = VectorConstantCoefficient(TopTraction(dim, 1e-6));

  auto sfes = FiniteElementSpace(&smesh, &fec, dim);
  auto serial =
      QuasiStaticClampedProblem(&sfes, material.cubic, bottom, traction, top);
  serial.Options().refresh_contraction = 0.0;
  serial.Options().rel_tol = 1e-8;
  Check(serial.Solve() ? 0.0 : 1.0, 0.0, label + " serial solve");

  auto pmesh = ParMesh(MPI_COMM_WORLD, smesh);
  auto fes = ParFiniteElementSpace(&pmesh, &fec, dim);
  auto problem =
      QuasiStaticClampedProblem(&fes, material.cubic, bottom, traction, top);
  problem.Options().refresh_contraction = 0.0;
  problem.Options().rel_tol = 1e-15;
  problem.Options().floor_tol = 1e-6;
  Check(problem.Solve() ? 0.0 : 1.0, 0.0, label + " solve");
  Check(problem.StoppedAtFloor() ? 0.0 : 1.0, 0.0, label + " at the floor");
  Check(problem.Iterations(), 6.0, label + " iterations");
  Check(RelErr(L2Norm(problem.Displacement()), L2Norm(serial.Displacement())),
        1e-7, label + " |u|");
}

// The law at all the points of the rule at once (the default) and asked
// at each point (SetLawAtPoints(false)), in parallel: the same solve,
// for a law in the strain and for a stage of the Maxwell law, whose
// internal variables read off are the same.
void RunRoutes(const std::string& label) {
  const auto dim = 2;
  auto smesh = MakeBody(dim, 0, 4);
  auto bottom = Marker(smesh, 1);
  auto top = Marker(smesh, TopAttribute(dim));
  auto fec = H1_FECollection(2, dim);
  auto material = Material(dim);
  auto maxwell = Maxwell(dim);
  auto traction = VectorConstantCoefficient(TopTraction(dim, 0.03));
  auto pmesh = ParMesh(MPI_COMM_WORLD, smesh);
  auto fes = ParFiniteElementSpace(&pmesh, &fec, dim);
  for (const auto with_history : {false, true}) {
    const auto what = label + (with_history ? ", a history" : "");
    double size[2], state[2] = {0.0, 0.0};
    int iterations[2];
    for (auto k = 0; k < 2; k++) {
      auto stage = StageLaw(maxwell.law);
      auto& law = with_history ? static_cast<MaterialLaw&>(stage)
                               : static_cast<MaterialLaw&>(material.cubic);
      auto problem =
          QuasiStaticClampedProblem(&fes, law, bottom, traction, top);
      problem.SetLawAtPoints(k == 0);
      problem.Options().refresh_contraction = 0.0;
      Check(problem.LawIsAtPoints() == (k == 0) ? 0.0 : 1.0, 0.0,
            what + " the way asked for");
      auto start = QuadratureFunction();
      auto record = QuadratureFunction();
      if (with_history) {
        const auto n = maxwell.law.NumInternal();
        start.SetSpace(&problem.LawSpace(), n);
        record.SetSpace(&problem.LawSpace(), n);
        FillByPlace(start, 0.03, 0.4);
        stage.SetStart(start);
        stage.SetWeight(0.9);
      }
      Check(problem.Solve() ? 0.0 : 1.0, 0.0, what + " solve");
      size[k] = L2Norm(problem.Displacement());
      iterations[k] = problem.Iterations();
      if (with_history) {
        Check(problem.EvaluateLaw() ? 0.0 : 1.0, 0.0,
              "the law at the state found");
        record = stage.LastInternalVariables();
        const auto local = record * record;
        MPI_Allreduce(&local, &state[k], 1, MPI_DOUBLE, MPI_SUM,
                      MPI_COMM_WORLD);
      }
    }
    Check(RelErr(size[0], size[1]), 1e-11, what + " |u|");
    Check(std::abs(iterations[0] - iterations[1]), 0.0, what + " iterations");
    if (with_history) {
      Check(RelErr(state[0], state[1]), 1e-11,
            what + " the internal variables");
    }
  }
}

// With an affine displacement prescribed on the whole boundary of a
// homogeneous body, the solution is that displacement.
void RunAffinePatch(int dim, int order, int type, const std::string& label) {
  auto smesh = MakeBody(dim, type, dim == 2 ? 4 : 2);
  auto pmesh = ParMesh(MPI_COMM_WORLD, smesh);
  auto fec = H1_FECollection(order, dim);
  auto fes = ParFiniteElementSpace(&pmesh, &fec, dim);
  auto all = Array<int>(pmesh.bdr_attributes.Max());
  all = 1;
  auto none = Marker(pmesh, 0);

  auto lambda = ConstantCoefficient(1.2), mu = ConstantCoefficient(0.9);
  auto pressure = ConstantCoefficient(0.3);
  auto C = IsotropicElasticTensorCoefficient(dim, lambda, mu);
  auto Xi = BareElasticTensorCoefficient(dim, C, pressure);
  auto stress = DenseMatrix(dim);
  stress = 0.0;
  for (auto j = 0; j < dim; j++) {
    stress(j, j) = -0.3;
  }
  auto T0 = MatrixConstantCoefficient(stress);
  auto law = QuadraticMaterialLaw(dim, Xi, &T0);

  auto A = DenseMatrix(dim);
  for (auto i = 0; i < dim; i++) {
    for (auto j = 0; j < dim; j++) {
      A(i, j) = 0.12 * std::sin(0.4 + 1.9 * i + 0.8 * j);
    }
  }
  auto affine = VectorFunctionCoefficient(
      dim, [&A](const Vector& x, Vector& u) { A.Mult(x, u); });
  auto no_traction_value = Vector(dim);
  no_traction_value = 0.0;
  auto no_traction = VectorConstantCoefficient(no_traction_value);
  auto problem =
      QuasiStaticClampedProblem(&fes, law, all, no_traction, none, &affine);
  problem.Options().refresh_contraction = 0.0;
  Check(problem.Solve() ? 0.0 : 1.0, 0.0, label + " solve");
  Check(problem.Displacement().ComputeL2Error(affine), 1e-9,
        label + " the affine displacement");
}

// Without loads the reference is the solution, whatever the equilibrium
// stress.
void RunNoLoad(int dim, int order, int type, const std::string& label) {
  auto smesh = MakeBody(dim, type, dim == 2 ? 4 : 2);
  auto pmesh = ParMesh(MPI_COMM_WORLD, smesh);
  auto fec = H1_FECollection(order, dim);
  auto fes = ParFiniteElementSpace(&pmesh, &fec, dim);
  auto bottom = Marker(pmesh, 1);
  auto top = Marker(pmesh, TopAttribute(dim));
  auto material = Material(dim);
  auto no_traction_value = Vector(dim);
  no_traction_value = 0.0;
  auto no_traction = VectorConstantCoefficient(no_traction_value);
  auto problem =
      QuasiStaticClampedProblem(&fes, material.cubic, bottom, no_traction, top);
  Check(problem.Solve() ? 0.0 : 1.0, 0.0, label + " solve");
  Check(problem.Iterations() == 1 ? 0.0 : 1.0, 0.0, label + " one iteration");
  Check(L2Norm(problem.Displacement()), 0.0, label + " zero displacement");
}

// A relabelled body under a load given by a stress, with the bottom
// clamped: the equilibrium mapping and the stress load in parallel,
// against the serial problem.
void RunRelabelled(int dim, int order, const std::string& label) {
  auto smesh = MakeBody(dim, 0, dim == 2 ? 4 : 2);
  auto bottom = Marker(smesh, 1);
  auto none = Marker(smesh, 0);
  auto fec = H1_FECollection(order, dim);
  auto relabelling = InteriorRelabelling(dim, 0.08);
  auto material = RelabelledMaterial(dim, relabelling);
  auto no_traction_value = Vector(dim);
  no_traction_value = 0.0;
  auto no_traction = VectorConstantCoefficient(no_traction_value);
  auto load = MatrixFunctionCoefficient(dim, [](const Vector& x,
                                                DenseMatrix& M) {
    SmoothGradient(x, M, 0.02, 0.9);
  });

  auto sfes = FiniteElementSpace(&smesh, &fec, dim);
  auto serial = QuasiStaticClampedProblem(
      &sfes, material.cubic, bottom, no_traction, none, nullptr, &relabelling);
  serial.SetStressLoad(load);
  Check(serial.Solve() ? 0.0 : 1.0, 0.0, label + " serial solve");
  const auto u_ref = L2Norm(serial.Displacement());
  const auto energy_ref = serial.Energy();

  auto pmesh = ParMesh(MPI_COMM_WORLD, smesh);
  auto fes = ParFiniteElementSpace(&pmesh, &fec, dim);
  auto problem = QuasiStaticClampedProblem(
      &fes, material.cubic, bottom, no_traction, none, nullptr, &relabelling);
  problem.SetStressLoad(load);
  Check(problem.Solve() ? 0.0 : 1.0, 0.0, label + " solve");
  Check(u_ref > 1e-4 ? 0.0 : 1.0, 0.0, label + " a displacement");
  Check(RelErr(L2Norm(problem.Displacement()), u_ref), 1e-8, label + " |u|");
  Check(RelErr(problem.Energy(), energy_ref), 1e-8, label + " energy");
}

}  // namespace

int main(int argc, char* argv[]) {
  Mpi::Init(argc, argv);
  Hypre::Init();

  RunCase(2, 2, 0, "2d-o2-tri");
  RunCase(2, 1, 1, "2d-o1-quad");
  RunCase(3, 1, 1, "3d-o1-hex");
  RunCase(3, 2, 0, "3d-o2-tet");
  RunHistory(2, 2, 0, false, "2d-o2-tri Maxwell history");
  RunHistory(3, 1, 1, false, "3d-o1-hex Maxwell history");
  RunHistory(2, 2, 0, true, "2d-o2-tri history, a stage without symmetry");
  RunHistory(3, 2, 0, true, "3d-o2-tet history, a stage without symmetry");
  RunBacktracking("2d-o2-tri backtracking");
  RunFloor("2d-o2-tri the floor of rounding");
  RunRoutes("2d-o2-tri the law at the points and at each point");
  RunSkewed(2, 2, 0, "2d-o2-tri no energy");
  RunSkewed(3, 2, 0, "3d-o2-tet no energy");
  RunAffinePatch(2, 2, 1, "2d-o2-quad patch");
  RunAffinePatch(3, 1, 0, "3d-o1-tet patch");
  RunNoLoad(2, 2, 0, "2d-o2-tri no load");
  RunNoLoad(3, 1, 1, "3d-o1-hex no load");
  RunRelabelled(2, 2, "2d-o2-tri relabelled");
  RunRelabelled(3, 1, "3d-o1-tet relabelled");

  if (Mpi::Root()) {
    std::cout << num_checks - num_fails << " of " << num_checks
              << " checks passed.\n";
  }
  return num_fails == 0 ? 0 : 1;
}
