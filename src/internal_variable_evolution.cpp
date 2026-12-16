/**
 * @file internal_variable_evolution.cpp
 * @brief Implementation of internal_variable_evolution.hpp.
 */

#include "Calidore/internal_variable_evolution.hpp"

#include <sstream>

namespace Calidore {

using namespace mfem;

InternalVariableEvolution::InternalVariableEvolution(
    QuasiStaticProblem& problem, StageLaw& stage)
    : TimeDependentOperator(0, 0.0, TimeDependentOperator::IMPLICIT),
      problem_(&problem),
      stage_(&stage),
      space_(&problem.LawSpace()),
      start_(space_, stage.Law().NumInternal()),
      rate_(space_, stage.Law().NumInternal()) {
  height = width = start_.Size();
  start_ = 0.0;
  rate_ = 0.0;
  stage_->SetStart(start_);
  stage_->SetWeight(0.0);
}

void InternalVariableEvolution::ReferenceState(Vector& alpha) {
  const auto n = NumInternal();
  alpha.SetSize(height);
  auto* mesh = space_->GetMesh();
  auto at_point = Vector();
  auto offset = 0;
  for (auto e = 0; e < mesh->GetNE(); e++) {
    auto* T = mesh->GetElementTransformation(e);
    const auto& rule = space_->GetIntRule(e);
    for (auto q = 0; q < rule.GetNPoints(); q++) {
      const auto& ip = rule.IntPoint(q);
      T->SetIntPoint(&ip);
      stage_->Law().ReferenceState(*T, ip, at_point);
      for (auto c = 0; c < n; c++) {
        alpha[offset++] = at_point[c];
      }
    }
  }
}

void InternalVariableEvolution::SetTime(real_t t) {
  TimeDependentOperator::SetTime(t);
  problem_->SetTime(t);
}

void InternalVariableEvolution::Failed(const std::string& message) const {
  MFEM_VERIFY(!abort_on_failure_, message);
  if (solve_failures_++ == 0) {
    first_failure_ = message;
  }
}

bool InternalVariableEvolution::SolveStageProblem(const Vector& start,
                                                  real_t h,
                                                  const char* where) const {
  MFEM_VERIFY(start.Size() == height,
              "InternalVariableEvolution: a state has the law's internal "
              "variables at every point of the problem's rule.");
  static_cast<Vector&>(start_) = start;
  stage_->SetStart(start_);
  stage_->SetWeight(h);
  solves_++;
  auto solved = problem_->Solve();
  if (solved && problem_->StoppedAtFloor()) {
    solves_at_floor_++;
  }
  std::ostringstream message;
  if (!solved) {
    message << "InternalVariableEvolution::" << where
            << ": the static solve did not converge, at the time " << GetTime()
            << " with the weight " << h << ".";
    Failed(message.str());
  }
  // The law at the state found, at every point: the stage's internal
  // variables are then the stage law's to give.
  if (!problem_->EvaluateLaw() && solved) {
    message << "InternalVariableEvolution::" << where
            << ": the law could not be evaluated at the state found, at the "
               "time "
            << GetTime() << " with the weight " << h
            << " (a stage's solve at a point did not converge).";
    Failed(message.str());
    solved = false;
  }
  return solved;
}

void InternalVariableEvolution::ImplicitSolve(const real_t h, const Vector& a,
                                              Vector& k) {
  MFEM_VERIFY(h > 0.0, "InternalVariableEvolution::ImplicitSolve: a weight "
                       "above zero.");
  SolveStageProblem(a, h, "ImplicitSolve");
  k.SetSize(height);
  subtract(stage_->LastInternalVariables(), a, k);
  k *= 1.0 / h;
}

void InternalVariableEvolution::Mult(const Vector& alpha, Vector& k) const {
  SolveStageProblem(alpha, 0.0, "Mult");
  stage_->LastRate(rate_);
  k.SetSize(height);
  k = rate_;
}

bool InternalVariableEvolution::SolveAt(const Vector& alpha) {
  return SolveStageProblem(alpha, 0.0, "SolveAt");
}

}  // namespace Calidore
