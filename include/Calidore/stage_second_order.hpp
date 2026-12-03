/**
 * @file stage_second_order.hpp
 * @brief The discrete second-order adjoint of a run taken by a
 * diagonally implicit Runge-Kutta solver: the derivative of the discrete
 * gradient of DiscreteAdjointOperator::RunStages() along a model
 * direction, i.e. the exact Hessian-vector product of the objective the
 * solver's run defines.
 */
#pragma once
#include <memory>
#include <vector>

#include "Calidore/discrete_adjoint.hpp"
#include "Calidore/stage_trajectory.hpp"
#include "Calidore/tangent.hpp"
#include "mfem.hpp"

namespace Calidore {

/**
 * @brief The second-order adjoint by stages.
 *
 * The first-order gradient along a direction delta is the pairing of
 * delta's sources (the derivative of every solve of the run: the nodes'
 * unrelaxed solves and the stages' effective ones) with the duals of the
 * transposed sweep (DiscreteAdjointSolver::Directional() on a
 * StageTrajectory). Its derivative along v has three parts, as
 * DiscreteSecondOrderSolver's for the exponential trapezoid:
 *
 *  - the derivative duals (Run(): the transposed sweep again, one solve
 *    a stage and one an observed node, with sources from the sweep's own
 *    dependence on the model applied to the first-order duals) paired
 *    with delta's sources on the forward run;
 *  - the first-order duals paired with delta's sources on v's tangent
 *    run (its nodes, and its stages: TangentStageRecord);
 *  - the cross terms, the second derivative of a stage's weights in the
 *    model: with H = h / tau_k for a stage of step h = a_ii dt, e =
 *    1 / (1 + H) and b = 1 - e, the derivatives e' = -e^2, b' = e^2,
 *    e'' = 2 e^3, b'' = -2 e^3 take the place the exponential
 *    trapezoid's weights have there, and the state the stage started
 *    from that of the step's first state (a stage takes nothing from a
 *    strain before its own).
 *
 * The stage's sweep, for the dual Mbar_i of a stage's end state:
 * K_eff lambda_i = D^T sum_k b_k Mbar_{i,k}, and the dual of the state
 * it started from ybar_{i,k} = e_k (Mbar_{i,k} + C_k B lambda_i) -
 * Mbar_{i,k}. Its derivative along v:
 *
 *     K_eff dlambda_i = D^T sum_k [b_k dMbar_{i,k} + b_k' dH_k Mbar_{i,k}]
 *                       - (delta_v K_eff) lambda_i
 *     dybar_{i,k} = e_k (dMbar_{i,k} + C_k B dlambda_i + dC_k B lambda_i)
 *                   + e_k' dH_k (Mbar_{i,k} + C_k B lambda_i) - dMbar_{i,k}
 *
 * with dH_k = h d(1/tau_k)_v, and the table's combinations unchanged;
 * at an observed node K_U dlambda_n = -(delta_v K_U) lambda_n and the
 * state's dual takes C_k B dlambda_n + dC_k B lambda_n.
 *
 * Whole-mesh branches, linear isotropic rheologies, an assembled
 * stiffness (the cross term's Born form is assembled), observations on
 * the displacement rows. The objective is that of the first-order run:
 * with its SetStageQuadrature(), the terms continuous in time by the
 * solver's quadrature. Directional() is symmetric in (v, delta) to the
 * solves' tolerance, and is the derivative along v of the first-order
 * Directional() along delta (TestStageSecondOrderPar).
 */
class StageSecondOrderSolver {
 public:
  /**
   * @param first The first-order adjoint, run on @p forward with
   * @p tableau.
   * @param derivative_twin A zero-load twin for the derivative duals'
   * solves.
   * @param source_twin_v A zero-load twin for v's sources.
   * @param forward The forward run's record.
   * @param tableau The solver's table.
   * @param tangent_nodes v's tangent run at the nodes
   * (TangentLinearSolver::Trajectory()).
   * @param tangent_stages v's tangent run at the stages (handed to
   * TangentViscoelasticOperator::SetStageRecord() before that run).
   * @param v The direction.
   */
  StageSecondOrderSolver(DiscreteAdjointSolver& first,
                         LinearQuasiStaticProblem& derivative_twin,
                         LinearQuasiStaticProblem& source_twin_v,
                         StageTrajectory& forward, const DirkTableau& tableau,
                         const TangentTrajectory& tangent_nodes,
                         const TangentStageRecord& tangent_stages,
                         const TangentDirection& v);

  /** @brief The derivative sweep; false if a solve fails. */
  bool Run();
  /** @brief H[v, delta] (global in parallel); @p source_twin_delta a
   * zero-load twin for delta's sources. */
  mfem::real_t Directional(const TangentDirection& delta,
                           LinearQuasiStaticProblem& source_twin_delta);

  /** @brief The solves Run() took. */
  int NumSolves() const { return solves_; }

 private:
  mfem::real_t Dot(const mfem::Vector& dual, const mfem::GridFunction& u,
                   mfem::FiniteElementSpace& fes) const;
  mfem::real_t SumOverRanks(mfem::real_t local,
                            mfem::FiniteElementSpace& fes) const;

  DiscreteAdjointOperator* op_;  // the first-order duals
  StageTrajectory* forward_;
  DirkTableau tableau_;
  const TangentTrajectory* tangent_nodes_;
  const TangentStageRecord* tangent_stages_;
  TangentDirection v_;
  std::unique_ptr<DiscreteAdjointOperator> dop_;
  std::unique_ptr<TangentViscoelasticOperator> src_v_;
  // The derivative duals: of the observed nodes, and of every stage (its
  // displacement's and its end state's).
  std::vector<std::unique_ptr<mfem::GridFunction>> dlambda_;
  std::vector<std::vector<std::unique_ptr<mfem::GridFunction>>> dstage_lambda_;
  std::vector<std::vector<mfem::Vector>> dstage_dual_;
  int solves_ = 0;
};

}  // namespace Calidore
