/*
  InternalVariableEvolution in parallel: the internal variables of a law
  in time over QuasiStaticClampedProblem, on the ranks of the world against
  the serial problem on the whole mesh, which every rank builds.

  The body of TestNonlinearClamped under a traction that varies in time,
  from the reference: three steps of backward Euler and two of the
  third-order scheme, for the Maxwell law, for the law whose stage is
  not symmetric and for the Maxwell law with a power law. Compared: the
  displacement at the end, the size of the state (the integral of the square of
  the internal variables, summed over the ranks), and the count of static
  solves. The state is a vector on each rank, the points of its own elements.
*/

#include <mpi.h>

#include <cmath>
#include <iostream>
#include <string>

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

struct Found {
  double u = 0.0, state = 0.0;
  int solves = 0, failures = 0;
};

// The run on a space, and the local part of the state's size.
template <class Solver>
Found Run(FiniteElementSpace& fes, InternalVariableLaw& law,
          const Array<int>& bottom, const Array<int>& top, Solver&& solver,
          int steps) {
  const auto dim = fes.GetVDim();
  auto traction = VectorFunctionCoefficient(
      dim, [dim](const Vector&, real_t t, Vector& f) {
        f = TopTraction(dim, 0.04);
        f *= std::sin(1.3 * t) + 0.4 * t;
      });
  auto stage = StageLaw(law);
  auto problem = QuasiStaticClampedProblem(&fes, stage, bottom, traction, top);
  problem.Options().refresh_contraction = 0.0;
  auto evolution = InternalVariableEvolution(problem, stage);
  auto alpha = Vector();
  evolution.ReferenceState(alpha);
  solver.Init(evolution);
  auto t = real_t{0}, dt = real_t{0.3};
  for (auto k = 0; k < steps; k++) {
    solver.Step(alpha, t, dt);
  }
  Found found;
  found.u = L2Norm(problem.Displacement());
  found.solves = evolution.NumSolves();
  found.failures = evolution.SolveFailures();
  auto& space = evolution.Space();
  auto* mesh = space.GetMesh();
  const auto n = law.NumInternal();
  auto offset = 0;
  for (auto e = 0; e < mesh->GetNE(); e++) {
    auto* T = mesh->GetElementTransformation(e);
    const auto& rule = space.GetIntRule(e);
    for (auto q = 0; q < rule.GetNPoints(); q++) {
      const auto& ip = rule.IntPoint(q);
      T->SetIntPoint(&ip);
      for (auto c = 0; c < n; c++, offset++) {
        found.state += ip.weight * T->Weight() * alpha[offset] * alpha[offset];
      }
    }
  }
  return found;
}

// `which`: 0 the Maxwell law, 1 the law whose stage is not symmetric, 2
// the Maxwell law with a power law.
void RunCase(int dim, int order, int type, int which, bool third,
             const std::string& label) {
  auto smesh = MakeBody(dim, type, dim == 2 ? 4 : 2);
  auto bottom = Marker(smesh, 1);
  auto top = Marker(smesh, TopAttribute(dim));
  auto fec = H1_FECollection(order, dim);
  auto maxwell = Maxwell(dim);
  auto other = SteeredLaw(dim);
  auto power = PowerLaw(dim);
  InternalVariableLaw& law =
      which == 1   ? static_cast<InternalVariableLaw&>(other)
      : which == 2 ? static_cast<InternalVariableLaw&>(power.law)
                   : maxwell.law;
  const auto steps = third ? 2 : 3;

  auto sfes = FiniteElementSpace(&smesh, &fec, dim);
  const auto serial = third ? Run(sfes, law, bottom, top, SDIRK33Solver(), steps)
                            : Run(sfes, law, bottom, top,
                                  BackwardEulerSolver(), steps);
  auto pmesh = ParMesh(MPI_COMM_WORLD, smesh);
  auto fes = ParFiniteElementSpace(&pmesh, &fec, dim);
  auto found = third ? Run(fes, law, bottom, top, SDIRK33Solver(), steps)
                     : Run(fes, law, bottom, top, BackwardEulerSolver(), steps);
  MPI_Allreduce(MPI_IN_PLACE, &found.state, 1, MPI_DOUBLE, MPI_SUM,
                MPI_COMM_WORLD);
  Check(serial.u > 1e-3 && serial.state > 1e-8 ? 0.0 : 1.0, 0.0,
        label + " a displacement and a state");
  Check(RelErr(found.u, serial.u), 1e-7, label + " |u|");
  Check(RelErr(found.state, serial.state), 1e-7, label + " the state's size");
  Check(found.solves == serial.solves ? 0.0 : 1.0, 0.0,
        label + " static solves");
  Check(found.failures + serial.failures, 0.0, label + " no failed solve");
  if (Mpi::Root()) {
    std::cout << label << ": |u| " << found.u << " (serial " << serial.u
              << "), the state's size " << std::sqrt(found.state) << " ("
              << std::sqrt(serial.state) << "), " << found.solves
              << " static solves\n";
  }
}

}  // namespace

int main(int argc, char* argv[]) {
  Mpi::Init(argc, argv);
  Hypre::Init();

  RunCase(2, 2, 0, 0, false, "2d-o2-tri Maxwell, backward Euler");
  RunCase(2, 2, 0, 0, true, "2d-o2-tri Maxwell, SDIRK33");
  RunCase(3, 1, 1, 0, false, "3d-o1-hex Maxwell, backward Euler");
  RunCase(2, 2, 0, 1, false,
          "2d-o2-tri a stage without symmetry, backward Euler");
  RunCase(3, 2, 0, 1, true, "3d-o2-tet a stage without symmetry, SDIRK33");
  RunCase(2, 2, 0, 2, false, "2d-o2-tri the power law, backward Euler");
  RunCase(3, 2, 0, 2, true, "3d-o2-tet the power law, SDIRK33");

  if (Mpi::Root()) {
    std::cout << num_checks - num_fails << " of " << num_checks
              << " checks passed.\n";
  }
  return num_fails == 0 ? 0 : 1;
}
