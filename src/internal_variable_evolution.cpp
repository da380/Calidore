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
      record_(space_, stage.Law().NumInternal()) {
  height = width = start_.Size();
  start_ = 0.0;
  record_ = 0.0;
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
  if (problem_->Solve()) {
    if (problem_->StoppedAtFloor()) {
      solves_at_floor_++;
    }
    return true;
  }
  std::ostringstream message;
  message << "InternalVariableEvolution::" << where
          << ": the static solve did not converge, at the time " << GetTime()
          << " with the weight " << h << ".";
  MFEM_VERIFY(!abort_on_failure_, message.str());
  if (solve_failures_++ == 0) {
    first_failure_ = message.str();
  }
  return false;
}

void InternalVariableEvolution::ImplicitSolve(const real_t h, const Vector& a,
                                              Vector& k) {
  MFEM_VERIFY(h > 0.0, "InternalVariableEvolution::ImplicitSolve: a weight "
                       "above zero.");
  SolveStageProblem(a, h, "ImplicitSolve");
  // The stage's internal variables at the state found, by one pass of
  // the law over the points.
  stage_->RecordTo(&record_);
  problem_->EvaluateLaw();
  stage_->RecordTo(nullptr);
  k.SetSize(height);
  subtract(record_, a, k);
  k *= 1.0 / h;
}

void InternalVariableEvolution::Mult(const Vector& alpha, Vector& k) const {
  SolveStageProblem(alpha, 0.0, "Mult");
  stage_->RecordRateTo(&record_);
  problem_->EvaluateLaw();
  stage_->RecordRateTo(nullptr);
  k.SetSize(height);
  k = record_;
}

bool InternalVariableEvolution::SolveAt(const Vector& alpha) {
  return SolveStageProblem(alpha, 0.0, "SolveAt");
}

}  // namespace Calidore
