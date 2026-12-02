/**
 * @file stage_trajectory.hpp
 * @brief The record of a forward run taken by one of mfem's diagonally
 * implicit Runge-Kutta solvers, stage by stage, and the solvers'
 * coefficient tables: what the tangent and the discrete adjoint of such a
 * run are built from.
 *
 * A stage of such a solver on a ViscoelasticOperator is one call of
 * ImplicitSolve(): a backward Euler step of size @f$h = a_{ii}\,dt@f$ from
 * a state @f$y_i@f$ that is a fixed combination of the step's first state
 * and its earlier stages, one solve with the effective operator of
 * @f$h@f$. The step is therefore a list of such stages and of fixed
 * combinations, whatever the solver; its derivative is the stages'
 * derivatives chained (the tangent: the same mfem solver on the tangent
 * operator, see TangentViscoelasticOperator::RunStages()), and the
 * transpose is the stages' transposes taken last to first with the table's
 * coefficients (DiscreteAdjointOperator::RunStages()).
 */
#pragma once
#include <memory>
#include <vector>

#include "Calidore/adjoint.hpp"
#include "Calidore/tangent.hpp"
#include "Calidore/viscoelastic.hpp"
#include "mfem.hpp"

namespace Calidore {

/**
 * @brief The coefficient table of a diagonally implicit Runge-Kutta
 * solver, as the solver takes its stages:
 * @f$y_i = x + dt \sum_{j<i} a_{ij} k_j@f$, @f$k_i@f$ the slope of the
 * backward Euler step of size @f$a_{ii}\,dt@f$ from @f$y_i@f$ at time
 * @f$t + c_i\,dt@f$, and @f$x^+ = x + dt \sum_i b_i k_i@f$. The named
 * tables are those of mfem's solvers of the same names, entered here
 * because the solvers do not expose them; the discrete adjoint's
 * agreement with the tangent (which runs the solver itself) is the check
 * that a table is its solver's.
 */
struct DirkTableau {
  std::vector<std::vector<mfem::real_t>> a;  ///< lower triangular
  std::vector<mfem::real_t> b, c;
  int Stages() const { return static_cast<int>(b.size()); }

  /// mfem::BackwardEulerSolver.
  static DirkTableau BackwardEuler();
  /// mfem::ImplicitMidpointSolver.
  static DirkTableau ImplicitMidpoint();
  /// mfem::SDIRK23Solver(gamma_opt); 2 is the second-order L-stable one.
  static DirkTableau SDIRK23(int gamma_opt = 1);
  /// mfem::SDIRK33Solver.
  static DirkTableau SDIRK33();
};

/**
 * @brief The forward run's record: its nodes (a ForwardTrajectory) and,
 * for every step between two nodes, the stages the solver took. Made
 * before the run on the forward operator, whose stage hook it holds while
 * it lives; Record() is called at the start and after every step, as
 * ForwardTrajectory's.
 *
 * The displacement of a node is the unrelaxed solve for its state, made
 * afresh (not the last stage's displacement, which is that of the state
 * only where the elimination is exact), so that a node's observation is
 * one stated function of its state on every route.
 *
 * Linear rheologies (one pass a stage). A stage is kept as its
 * displacement and the state it started from. Made with the solver's
 * table, the stages' states are not kept: they are had again, a step at a
 * time, from the step's first state and its stages' displacements
 * (ViscoelasticOperator::BackwardEulerSlope()), which leaves one state a
 * node in the record where there were one a node and one a stage (the
 * states are the larger part: one value a component at every point of the
 * internal space). The table is then checked against the solver as the
 * run is recorded: every stage must start from the state the table gives.
 */
class StageTrajectory {
 public:
  struct Stage {
    mfem::real_t t = 0.0;                   ///< the stage's time
    mfem::real_t h = 0.0;                   ///< its backward Euler step
    std::unique_ptr<mfem::GridFunction> u;  ///< its displacement
  };

  explicit StageTrajectory(ViscoelasticOperator& op);
  /** @brief The record without the stages' states, for a run by the
   * solver of table @p tableau. */
  StageTrajectory(ViscoelasticOperator& op, const DirkTableau& tableau);
  ~StageTrajectory();
  StageTrajectory(const StageTrajectory&) = delete;
  StageTrajectory& operator=(const StageTrajectory&) = delete;

  /** @brief Record the node (@p m, @p t); the stages taken since the last
   * node are the step between the two. */
  void Record(const mfem::Vector& m, mfem::real_t t);

  /** @brief The nodes. */
  ForwardTrajectory& Nodes() { return nodes_; }
  int Size() const { return nodes_.Size(); }
  /** @brief The stages of the step from node @p step to the next. */
  int NumStages(int step) const {
    return static_cast<int>(steps_[step].size());
  }
  const Stage& GetStage(int step, int i) const { return steps_[step][i]; }
  /** @brief The state stage @p i of step @p step started from. Without
   * the stages' states kept, those of the step are formed at the first
   * call for it and held until another step is asked for. */
  const mfem::Vector& StageState(int step, int i);
  /** @brief Whether the stages' states are formed from the table. */
  bool Compact() const { return compact_; }
  ViscoelasticOperator& Op() const { return op_; }

 private:
  ViscoelasticOperator& op_;
  ForwardTrajectory nodes_;
  std::vector<std::vector<Stage>> steps_;
  std::vector<Stage> pending_;
  // The stages' states: kept (states_), or those of one step formed from
  // the table (cache_).
  bool compact_ = false;
  DirkTableau tableau_;
  std::vector<std::vector<mfem::Vector>> states_;
  std::vector<mfem::Vector> pending_states_;
  std::vector<mfem::Vector> pending_slopes_;  // compact: the step so far
  std::vector<mfem::Vector> cache_;
  int cached_step_ = -1;
  void Install();
  /** The state stage @p i starts from: @p x plus the table's sum of the
   * slopes before it. */
  void StageStart(const mfem::Vector& x, mfem::real_t dt, int i,
                  const std::vector<mfem::Vector>& slopes,
                  mfem::Vector& y) const;
};

/** @brief The stages of one step of a StageTrajectory as TangentData: a
 * "node" is a stage, its state the one the stage started from, its
 * displacement and strain the stage's. */
class StageData : public TangentData {
 public:
  StageData(StageTrajectory& trajectory, int step)
      : trajectory_(trajectory), step_(step) {}
  int Size() const override { return trajectory_.NumStages(step_); }
  mfem::real_t Time(int i) const override {
    return trajectory_.GetStage(step_, i).t;
  }
  mfem::real_t Step(int i) const { return trajectory_.GetStage(step_, i).h; }
  const mfem::Vector& State(int i) const override {
    return trajectory_.StageState(step_, i);
  }
  const mfem::GridFunction& Displacement(int i) override {
    return *trajectory_.GetStage(step_, i).u;
  }
  void Strain(int i, mfem::Vector& d) override {
    trajectory_.Op().ComputeStrain(Displacement(i), d);
  }

 private:
  StageTrajectory& trajectory_;
  int step_;
};

/**
 * @brief The objective of the recorded run @p forward of the solver of
 * table @p tableau for @p force, the terms continuous in time by the
 * solver's own quadrature: the point observations at the nodes, and
 * @f$\sum_n \Delta t_n \sum_i b_i\, g(t_{n,i}) \cdot u_{n,i}@f$ over
 * the stages' displacements. It is the objective whose derivatives
 * DiscreteAdjointOperator::RunStages() gives with SetStageQuadrature().
 * Displacement-row terms only (global in parallel).
 */
mfem::real_t StageObjective(StageTrajectory& forward,
                            const DirkTableau& tableau,
                            const AdjointForce& force);

}  // namespace Calidore
