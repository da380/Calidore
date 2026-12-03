/**
 * @file tangent.hpp
 * @brief The tangent-linear (forward-mode) problem: the derivative of a
 * static or quasi-static viscoelastic solution along a direction in the
 * model (bulk and shear moduli, branch moduli and viscosities) and in the
 * load, as one more march of the same stepping with source terms built
 * from the stored forward trajectory. The forward-mode counterpart of
 * adjoint.hpp, and the first ingredient of second-order adjoints and of
 * Gauss-Newton.
 */
#pragma once
#include <functional>
#include <memory>
#include <vector>

#include "mfem.hpp"
#include "Calidore/adjoint.hpp"
#include "Calidore/quasi_static_problem.hpp"
#include "Calidore/viscoelastic.hpp"

namespace Calidore {

class StageTrajectory;

namespace detail {
/** @brief d/dh of the exponential-trapezoid weights (e, alpha, beta) at
 * h = dt/tau (series for small h, as ExponentialTrapezoidWeights). */
void TrapezoidWeightDerivatives(mfem::real_t h, mfem::real_t& de,
                                mfem::real_t& dalpha, mfem::real_t& dbeta);
/** @brief d^2/dh^2 of the exponential-trapezoid weights at h. */
void TrapezoidWeightSecondDerivatives(mfem::real_t h, mfem::real_t& d2e,
                                      mfem::real_t& d2alpha,
                                      mfem::real_t& d2beta);
/** @brief What the tangent and the discrete adjoint require of the route:
 * the twin holds its stiffness as the forward problem does, and that is
 * either on the integrators' own rules (assembled or not; the Born
 * forces are then assembled forms on those rules) or with no matrix on a
 * named rule with the internal variables collocated there, the moduli
 * written at its points (ViscoelasticOperator::RefreshesModuliAtPoints();
 * the Born forces are then the form of the direction's moduli at the
 * points). A stiffness on a named rule without collocation is refused.
 * Aborts otherwise, naming @p who. */
void VerifyDerivativeRoute(LinearQuasiStaticProblem& twin,
                           const ViscoelasticOperator& forward,
                           const char* who);
class PointBornForm;
}  // namespace detail

/**
 * @brief A direction in the isotropic generalised Maxwell model
 * (kappa, mu_inf, {mu_k, eta_k}) of the library's parameter convention
 * (IsotropicKernelDensity): absolute perturbations as coefficients, any
 * of them null for zero. A branch's shear modulus is perturbed at FIXED
 * eta_k (so its relaxation time moves with it), eta_k through the
 * evolution alone, as the kernels are defined. The LOAD direction is
 * not here: it is the tangent twin problem's own load (its
 * SetSurfaceLoad, traction or tidal potential), since the forward
 * problem is linear in the load.
 */
struct TangentDirection {
  mfem::Coefficient* kappa = nullptr;        ///< delta kappa
  mfem::Coefficient* mu_longterm = nullptr;  ///< delta mu_inf
  std::vector<mfem::Coefficient*> mu;        ///< delta mu_k per branch
  std::vector<mfem::Coefficient*> eta;       ///< delta eta_k per branch

  mfem::Coefficient* Mu(int k) const {
    return k < static_cast<int>(mu.size()) ? mu[k] : nullptr;
  }
  mfem::Coefficient* Eta(int k) const {
    return k < static_cast<int>(eta.size()) ? eta[k] : nullptr;
  }
  bool HasElasticModuli() const;
};

/**
 * @brief The Born force of a moduli perturbation: minus the elastic form
 * assembled with the perturbation (delta kappa, delta mu_U) applied to a
 * displacement, in the AddForce layout. The integrators are those of the
 * isotropic rheology (kappa div-div + 2 mu dev-dev) with the same default
 * rules, so the force is the exact derivative of the assembled stiffness
 * along the direction. delta mu_U = delta mu_inf + sum_k delta mu_k (the
 * unrelaxed modulus is what the stiffness carries).
 */
class ModuliBornForce {
 public:
  /** @p rule: the stiffness's when it is on a named one
   * (LinearQuasiStaticProblem::StiffnessRule()), else null. */
  ModuliBornForce(mfem::FiniteElementSpace& fes, const TangentDirection& dir,
                  int num_branches, const mfem::IntegrationRule* rule = nullptr);
  bool Empty() const { return !form_; }
  /** @brief f += -dK u (L-vector layout). */
  void AddTo(const mfem::GridFunction& u, mfem::Vector& f);

 private:
  std::vector<std::unique_ptr<mfem::Coefficient>> owned_;
  std::unique_ptr<mfem::BilinearForm> form_;
  mfem::Vector buf_;
};

/**
 * @brief The data a tangent step reads: the fields of the trajectory
 * being linearised at its nodes. ForwardTrajectory serves the forward
 * run (ForwardTrajectoryData); the second-order adjoint serves the
 * adjoint's own reversed trajectory, a window of nodes at a time.
 */
class TangentData {
 public:
  virtual ~TangentData() = default;
  virtual int Size() const = 0;
  virtual mfem::real_t Time(int n) const = 0;
  virtual const mfem::Vector& State(int n) const = 0;
  virtual const mfem::GridFunction& Displacement(int n) = 0;
  /** @brief The strain D u of node @p n, full internal layout. */
  virtual void Strain(int n, mfem::Vector& d) = 0;
};

/** @brief ForwardTrajectory as TangentData. */
class ForwardTrajectoryData : public TangentData {
 public:
  explicit ForwardTrajectoryData(ForwardTrajectory& f) : f_(f) {}
  int Size() const override { return f_.Size(); }
  mfem::real_t Time(int n) const override { return f_.Time(n); }
  const mfem::Vector& State(int n) const override { return f_.State(n); }
  const mfem::GridFunction& Displacement(int n) override {
    return f_.Displacement(n);
  }
  void Strain(int n, mfem::Vector& d) override { f_.Strain(n, d); }

 private:
  ForwardTrajectory& f_;
};

/**
 * @brief The recorded tangent trajectory: per forward node the tangent
 * internal state, displacement and, on a gravitating twin, the potential
 * and the border unknowns (the uniform potential term of a water load,
 * the angular velocity of a rotating solve).
 */
class TangentTrajectory {
 public:
  int Size() const { return static_cast<int>(t_.size()); }
  mfem::real_t Time(int n) const { return t_[n]; }
  const mfem::Vector& State(int n) const { return m_[n]; }
  const mfem::GridFunction& Displacement(int n) const { return *u_[n]; }
  /** @brief The tangent potential at node @p n, null when the twin has
   * none. */
  const mfem::GridFunction* Potential(int n) const {
    return n < static_cast<int>(phi_.size()) ? phi_[n].get() : nullptr;
  }
  /** @brief The tangent uniform term (0 without a water load). */
  mfem::real_t Uniform(int n) const { return uniform_[n]; }
  /** @brief The tangent angular velocity (empty without rotation). */
  const mfem::Vector& Omega(int n) const { return omega_[n]; }
  void Clear();
  /** @brief Record the twin problem's state at @p t (its potential and
   * border unknowns are read off the problem when it carries them). */
  void Record(mfem::real_t t, const mfem::Vector& m,
              LinearQuasiStaticProblem& twin);

 private:
  std::vector<mfem::real_t> t_;
  std::vector<mfem::Vector> m_, omega_;
  std::vector<mfem::real_t> uniform_;
  std::vector<std::unique_ptr<mfem::GridFunction>> u_, phi_;
};

/**
 * @brief The stages of a tangent run by an implicit Runge-Kutta solver
 * (TangentViscoelasticOperator::RunStages()): for every step and stage,
 * the tangent of the state the stage started from and of the stage's
 * displacement. What the second-order adjoint by stages reads beside the
 * tangent's nodes. Filled when handed to
 * TangentViscoelasticOperator::SetStageRecord() before the run.
 */
struct TangentStageRecord {
  std::vector<std::vector<mfem::Vector>> state;
  std::vector<std::vector<std::unique_ptr<mfem::GridFunction>>> u;
  void Clear() {
    state.clear();
    u.clear();
  }
};

/**
 * @brief The tangent of the exponential-trapezoid viscoelastic evolution:
 * the forward operator's own stepping on the zero-load (or
 * load-direction) twin problem, with the derivative's source terms
 * injected at every elastic solve through the force hook and the
 * internal-variable update completed after each step.
 *
 * The forward step is the effective solve @f$K(C_\infty + \sum_k
 * \beta_k C_k)\,u^{n+1} = f + \sum_k B^T C_k (e_k m_k^n + a_k d^n)@f$
 * (the weights @f$\beta_k = 1 - b_k@f$ at @f$h_k = dt/\tau_k@f$ as
 * interpolated nodal coefficients in the assembled stiffness) followed
 * by the pointwise update @f$m_k^{n+1} = e_k m_k^n + a_k d^n + b_k
 * d^{n+1}@f$, @f$d = Du@f$. Differentiating THAT (not the unrelaxed
 * form @f$K_U u = f + \sum B^T C_k m_k@f$, which coincides with it only
 * when the internal space resolves the strain exactly, and does not on
 * curved elements) gives the same step for @f$(\delta u, \delta m)@f$
 * with
 *
 *  - in the effective solve, the Born force @f$-K(\delta\kappa,
 *    \delta\mu_\infty + \sum_k [\beta_k\delta\mu_k + \delta\beta_k
 *    \mu_k])\,u^{n+1}@f$ of the moduli AND of the weights'
 *    dependence on the relaxation times, @f$\delta\beta_k = -b_k'
 *    \delta h_k@f$, and the branch force @f$\sum_k B^T [2\delta\mu_k
 *    (e_k m_k^n + a_k d^n) + C_k(\delta e_k m_k^n + \delta a_k d^n)]@f$
 *    of the step's known part;
 *  - in an unrelaxed solve (the start, an observation), the Born force
 *    @f$-\delta K_U\,u@f$ (ModuliBornForce) and @f$\sum_k B^T
 *    (2\delta\mu_k) m_k@f$;
 *  - after the step, the state completed by @f$\delta m_k^{n+1}
 *    \mathrel{+}= s_k@f$, @f$s_k = \delta h_k(-e_k m_k^n + a_k' d^n +
 *    b_k' d^{n+1})@f$, with @f$\delta h_k = dt\,\delta(1/\tau_k)@f$,
 *    @f$\delta(1/\tau_k) = (1/\tau_k)(\delta\mu_k/\mu_k -
 *    \delta\eta_k/\eta_k)@f$.
 *
 * The forward trajectory must come from ExponentialTrapezoidStep on a
 * LINEAR isotropic rheology (the adjoint's assumptions); the twin shares
 * the forward problem's spaces and rheology and carries the load
 * direction as its own load. The operator owns the force hook.
 */
class TangentViscoelasticOperator : public ViscoelasticOperator {
 public:
  /** @param twin The tangent problem (zero load, or the load direction).
   * @param forward The forward operator: its internal space, coupling, rule and strain
   * map are adopted. */
  TangentViscoelasticOperator(LinearQuasiStaticProblem& twin,
                              const ViscoelasticOperator& forward);
  ~TangentViscoelasticOperator() override;

  void SetDirection(const TangentDirection& dir);
  const TangentDirection& Direction() const { return dir_; }
  /** @brief Nodal delta(1/tau_k) of the direction, branch layout (empty
   * for a branch the direction leaves alone). */
  const mfem::Vector& DeltaInverseRelaxationTime(int k) const {
    return ditau_[k];
  }
  bool HasDeltaInverseRelaxationTime(int k) const { return has_ditau_[k]; }
  /** @brief Nodal delta mu_k of the direction (branch layout; zero
   * when the direction leaves the branch's modulus alone). */
  const mfem::Vector& DeltaBranchModulus(int k) const { return dmu_[k]; }
  bool HasDeltaBranchModulus(int k) const { return has_dmu_[k]; }
  /** @brief The nodal delta beta_k of the step prepared last
   * (PrepareStep), on the internal scalar space. */
  const mfem::GridFunction& DeltaBeta(int k) const { return *dbeta_[k]; }

  /** @brief March the tangent problem along @p forward's grid and record
   * it in @p out; false if a solve fails. */
  bool Run(ForwardTrajectory& forward, TangentTrajectory& out);

  // --- single steps on any data (the second-order sweep) ------------------

  /** @brief The unrelaxed tangent solve at node @p node of @p data (the
   * start of a march, or after a jump): the problem's displacement is
   * then the tangent of the data's displacement at that node for the
   * state @p dm at time @p t. */
  bool Start(const mfem::Vector& dm, mfem::real_t t, TangentData& data,
             int node);

  /** @brief One tangent step of the exponential trapezoid scheme from
   * node @p n0 to node @p n1 of @p data (dt = their time difference),
   * completing the state with the relaxation source; @p t is advanced
   * to Time(n1). */
  bool Step(mfem::Vector& dm, mfem::real_t& t, TangentData& data, int n0,
            int n1);

  // --- a run taken by one of mfem's implicit Runge-Kutta solvers ----------

  /** @brief The forward stages that the next ImplicitSolve() calls
   * linearise, in the order the solver takes them (the stages of one
   * step of a StageTrajectory, as StageData). */
  void BeginStages(TangentData& stages);
  /** @brief The stages linearised since BeginStages(). */
  int StagesTaken() const { return stage_cursor_; }
  /**
   * @brief The tangent of a backward Euler stage, as mfem's solvers ask
   * for it: the stage of the twin for the state @p dm with the sources of
   * the direction at the forward stage next in line (the Born force of
   * the stage's effective operator on its displacement, the branch
   * forces of the state it started from, and the state's source through
   * the weights' dependence on the relaxation times). With no stages
   * begun, the twin's own stage.
   */
  void ImplicitSolve(mfem::real_t dt, const mfem::Vector& dm,
                     mfem::Vector& dk) override;
  /**
   * @brief The tangent of the run @p forward records: @p solver, of the
   * kind that made the forward run, steps this operator from node to
   * node, each of its stages the tangent of the forward's; at every node
   * the unrelaxed solve with the node's sources, recorded in @p out.
   * Nothing of the solver's coefficients is used: the solver itself
   * forms the combinations.
   */
  bool RunStages(StageTrajectory& forward, mfem::ODESolver& solver,
                 TangentTrajectory& out);
  /** @brief Keep the stages of the next RunStages() in @p record (null:
   * keep none). */
  void SetStageRecord(TangentStageRecord* record) { stage_record_ = record; }
  /** @brief Prepare the sources of stage @p i of @p stages, of step
   * @p h, engaging the effective modulus of the stage (as PrepareStep()
   * does for a trapezoid step); ComputeSources(stages, i, true, ...) and
   * StateSource() then give them. */
  void PrepareStage(TangentData& stages, int i, mfem::real_t h);

  // --- the sources as vectors (the discrete adjoint pairs them) -----------

  /** @brief Prepare the sources of the step n0 -> n1 of @p data (the
   * state source, the known-part branch sources, the effective Born
   * form), engaging the effective modulus for its step size. */
  void PrepareStep(TangentData& data, int n0, int n1);
  /** @brief The displacement-row source (L-vector, @p f_u) and the
   * branch-layout sources (@p zeta, one per branch, empty when zero) of
   * the solve at @p node of @p data: the effective solve of the step
   * prepared by PrepareStep() when @p in_step, the unrelaxed solve
   * otherwise. The step's state source is StateSource(). */
  void ComputeSources(TangentData& data, int node, bool in_step,
                      mfem::Vector& f_u, std::vector<mfem::Vector>& zeta);
  /** @brief The state source s_k of the step prepared by PrepareStep()
   * (branch layout; empty when zero). */
  const mfem::Vector& StateSource(int k) const { return s_[k]; }

 private:
  void Inject(mfem::real_t t);
  void RelaxationSource(TangentData& data, int n0, int n1);
  /** @brief The sources of a one-solve step of size @p dt and weights
   * @p scheme, from the state of node @p n0 (and, for the trapezoid, its
   * strain) to the strain of node @p n1. */
  void StepSource(TangentData& data, int n0, int n1, mfem::real_t dt,
                  Scheme scheme);

  void BuildEffectiveBorn();

  TangentDirection dir_;
  std::unique_ptr<ModuliBornForce> born_;  ///< the unrelaxed Born force
  std::vector<mfem::Vector> dmu_, ditau_;  ///< nodal, branch layout
  std::vector<bool> has_dmu_, has_ditau_;
  std::vector<mfem::Vector> s_;      ///< the state's relaxation source
  std::vector<mfem::Vector> known_;  ///< the step's known-part source
  // The effective Born form of the current step size: delta kappa and
  // delta mu_inf + sum_k [beta_k delta mu_k + delta beta_k mu_k].
  std::vector<std::unique_ptr<mfem::GridFunction>> dbeta_;
  std::vector<std::unique_ptr<mfem::Coefficient>> eff_owned_;
  std::unique_ptr<mfem::BilinearForm> born_eff_;
  mfem::real_t born_eff_dt_ = -1.0;
  // With the moduli at the stiffness's points (RefreshesModuliAtPoints()):
  // one form with no matrix for both Born forces, the direction's moduli
  // written at its points; the direction's kappa and mu_inf at the nodes.
  void SetPointBorn(bool effective);
  std::unique_ptr<detail::PointBornForm> point_born_;
  mfem::Vector dkappa_node_, dmu_inf_node_, point_lambda_, point_mu_;
  bool point_born_nonzero_ = false;
  bool point_born_effective_ = false;  ///< which moduli the form holds
  bool point_born_set_ = false;
  mfem::real_t step_dt_ = 0.0;
  Scheme step_scheme_ = Scheme::None;
  TangentData* stage_data_ = nullptr;  ///< see BeginStages()
  TangentStageRecord* stage_record_ = nullptr;
  int stage_cursor_ = 0;
  TangentData* data_ = nullptr;
  bool in_step_ = false;
  int node_ = 0;  ///< the data node the current solve's sources read
  mfem::Vector fbuf_, dn_, dn1_, zbuf_, bbuf_;
};

/**
 * @brief The tangent-linear driver, the forward-mode twin of
 * AdjointSolver: a STATIC configuration (one solve of the twin with the
 * Born force of the forward displacement) and a QUASI-STATIC one
 * (TangentViscoelasticOperator on the forward trajectory). Pair()
 * evaluates the derivative of an observation functional given as an
 * AdjointForce: the point and continuous terms applied to the tangent
 * fields with the trapezoid weights of the forward grid, which is the
 * exact derivative of the functional the forward run samples.
 */
class TangentLinearSolver {
 public:
  /** @brief Static: @p twin is the zero-load (or load-direction) twin,
   * @p forward_displacement the solved forward field. */
  TangentLinearSolver(LinearQuasiStaticProblem& twin,
                      const mfem::GridFunction& forward_displacement);
  /** @brief Quasi-static: the tangent operator is built on @p twin with
   * the layout of @p forward's operator. */
  TangentLinearSolver(LinearQuasiStaticProblem& twin,
                      ForwardTrajectory& forward);
  /** @brief Quasi-static, a run by one of mfem's implicit Runge-Kutta
   * solvers: @p forward its record, @p solver one of the kind that made
   * it (TangentViscoelasticOperator::RunStages()). */
  TangentLinearSolver(LinearQuasiStaticProblem& twin, StageTrajectory& forward,
                      mfem::ODESolver& solver);

  void SetDirection(const TangentDirection& dir) { dir_ = dir; }
  bool Run();

  /** @brief The tangent displacement: the twin's (static), or the last
   * node's (evolution). */
  const mfem::GridFunction& Displacement() const;
  const TangentTrajectory& Trajectory() const { return traj_; }
  TangentViscoelasticOperator* Operator() { return op_.get(); }

  /** @brief dJ along the direction for the functional @p force describes
   * (global in parallel): its point and continuous terms on the
   * displacement and potential rows, and its border data (uniform term,
   * omega) on the recorded border unknowns. */
  mfem::real_t Pair(const AdjointForce& force) const;

 private:
  mfem::real_t Dot(const mfem::Vector& dual, const mfem::GridFunction& u,
                   mfem::FiniteElementSpace& fes) const;

  LinearQuasiStaticProblem& twin_;
  const mfem::GridFunction* u_forward_ = nullptr;
  ForwardTrajectory* forward_ = nullptr;
  StageTrajectory* stages_ = nullptr;
  mfem::ODESolver* solver_ = nullptr;
  std::unique_ptr<TangentViscoelasticOperator> op_;
  TangentDirection dir_;
  TangentTrajectory traj_;
};

}  // namespace Calidore
