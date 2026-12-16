/**
 * @file internal_variable_evolution.hpp
 * @brief The evolution in time of a law's internal variables, with the
 * static problem solved at each stage: an mfem::TimeDependentOperator.
 *
 * The state is the field of internal variables @f$\alpha@f$ at the
 * points of the problem's rule (QuasiStaticProblem::LawSpace()),
 * and nothing else: at each time the displacement, and whatever else the
 * static problem has, is the solution of that problem at the internal
 * variables, and
 * @f[
 *   \dot\alpha = \mathcal A\bigl(\mathbf E[\alpha, t], \alpha\bigr)
 * @f]
 * is an ordinary system in @f$\alpha@f$, the strain a function of it and
 * of the loads at the time. Any of mfem's solvers in time that asks for
 * no more than this operator gives can be used on it.
 */

#pragma once

#include <string>

#include "Calidore/internal_variable_law.hpp"
#include "Calidore/nonlinear_problem.hpp"
#include "mfem.hpp"

namespace Calidore {

/**
 * @brief The internal variables of a law in time over a static problem
 * at finite strain.
 *
 * The problem is made with a StageLaw of the law, and this operator sets
 * that stage for each solve:
 *
 * - ImplicitSolve(h, a, k), which the diagonally implicit schemes call:
 *   the stage @f$\alpha = a + h\,\mathcal A(\mathbf E, \alpha)@f$ with
 *   the static problem, one nonlinear solve from the problem's last
 *   state, and @f$k = (\alpha - a)/h@f$.
 * - Mult(alpha, k), which explicit schemes call: the static problem
 *   with the internal variables held, one nonlinear solve, and the
 *   law's rate at the points.
 * - SetTime(t): the problem's loads at that time.
 *
 * The state is a vector on each rank, the points of the rank's elements
 * one after another with the law's internal variables at each
 * (a QuadratureFunction on LawSpace() can be made on its data). Schemes
 * of a fixed step act on it rank by rank; one that measures a norm of
 * the state would need the global one, which is not offered.
 *
 * After a step the problem's displacement is that of the last solve.
 * Where a scheme's last stage is the end of the step (backward Euler,
 * mfem's SDIRK33Solver) that is the displacement of the new state; where
 * it is not (SDIRK23Solver), SolveAt() gives it.
 *
 * Neither the problem nor the stage is owned.
 */
class InternalVariableEvolution : public mfem::TimeDependentOperator {
 public:
  /**
   * @param problem The static problem, made with @p stage as its law.
   * @param stage The stage of the law; its start and weight are set by
   * this operator from now on.
   */
  InternalVariableEvolution(QuasiStaticProblem& problem, StageLaw& stage);

  QuasiStaticProblem& Problem() { return *problem_; }
  /** @brief The space of the points the state is at. */
  mfem::QuadratureSpace& Space() { return *space_; }
  /** @brief The law's number of internal variables at a point. */
  int NumInternal() const { return stage_->Law().NumInternal(); }

  /** @brief The state of the reference: the law's reference internal
   * variables at every point. */
  void ReferenceState(mfem::Vector& alpha);

  void SetTime(mfem::real_t t) override;
  void ImplicitSolve(const mfem::real_t h, const mfem::Vector& a,
                     mfem::Vector& k) override;
  void Mult(const mfem::Vector& alpha, mfem::Vector& k) const override;

  /** @brief The static problem at the state @p alpha, the internal
   * variables held, at the time last set: after it the problem's
   * displacement is that state's. Returns the solve's outcome. */
  bool SolveAt(const mfem::Vector& alpha);

  /**
   * @brief What a failed static solve inside a step does: abort (the
   * default) or, with @p abort false, get recorded: the step completes
   * with a state that is not a solution, so the caller reads
   * SolveFailures() after each step and stops.
   */
  void SetAbortOnSolveFailure(bool abort) { abort_on_failure_ = abort; }
  /** @brief Static solves that failed since ClearSolveFailures(). */
  int SolveFailures() const { return solve_failures_; }
  /** @brief Where and when the first of them happened. */
  const std::string& FirstSolveFailure() const { return first_failure_; }
  void ClearSolveFailures() {
    solve_failures_ = 0;
    first_failure_.clear();
  }
  /** @brief Static solves made so far. */
  int NumSolves() const { return solves_; }
  /** @brief Of those, the ones that stopped as converged at the floor
   * of rounding and not at their tolerance (NewtonOptions::floor_tol of
   * the problem; none without it). */
  int SolvesAtFloor() const { return solves_at_floor_; }

 private:
  // The static solve with the stage (start, weight); false on failure,
  // which is recorded or aborts.
  bool SolveStageProblem(const mfem::Vector& start, mfem::real_t h,
                         const char* where) const;
  // A failure: fatal, or recorded.
  void Failed(const std::string& message) const;

  QuasiStaticProblem* problem_;
  StageLaw* stage_;
  mfem::QuadratureSpace* space_;
  mutable mfem::QuadratureFunction start_, rate_;
  bool abort_on_failure_ = true;
  mutable int solve_failures_ = 0, solves_ = 0, solves_at_floor_ = 0;
  mutable std::string first_failure_;
};

}  // namespace Calidore
