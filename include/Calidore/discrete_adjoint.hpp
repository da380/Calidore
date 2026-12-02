/**
 * @file discrete_adjoint.hpp
 * @brief The discrete first-order adjoint: the exact transpose of the
 * exponential-trapezoid scheme (the transpose of tangent.hpp), giving the
 * exact gradient of the discrete objective with respect to the moduli and
 * to the data surface load. The parity with the continuous adjoint of
 * adjoint.hpp that sl3dpp has.
 */
#pragma once
#include <memory>
#include <vector>

#include "mfem.hpp"
#include "Calidore/adjoint.hpp"
#include "Calidore/stage_trajectory.hpp"
#include "Calidore/tangent.hpp"
#include "Calidore/viscoelastic.hpp"

namespace Calidore {

namespace detail {
/** @brief out[q] = int phi_q density dV over the internal scalar space's
 * basis @p sfes (L2 nodal), with the forward stiffness's own rule
 * (ElasticityIntegrator: order 2 OrderGrad of the displacement element
 * of @p ufes), so that a nodal direction paired with @p out equals the
 * assembled elastic form with that direction's interpolant; the rule is
 * taken from the first element (a mesh of one element type). With @p ir
 * given, that rule instead: the stiffness's own when it is held with no
 * matrix on a named rule, the internal nodes its points, where the
 * integral is the density at the node times weight and Jacobian, the
 * derivative of the form along the modulus at that point. */
void IntegrateAgainstInternalBasis(mfem::Coefficient& density,
                                   mfem::FiniteElementSpace& ufes,
                                   mfem::FiniteElementSpace& sfes,
                                   mfem::Vector& out,
                                   const mfem::IntegrationRule* ir = nullptr);
/** @brief The potential and border components of a solved twin, the
 * duals of those rows (null, zero and empty off the mixed gravitating
 * class). */
void ReadRowDuals(LinearQuasiStaticProblem& twin,
                  std::unique_ptr<mfem::GridFunction>& phi,
                  mfem::real_t& uniform, mfem::Vector& omega);
}  // namespace detail

/**
 * @brief The transposed recursion on the zero-load twin: reversed over
 * the forward grid, the dual of the internal state mu_k^n = e_k (mu_k^{n+1}
 * + C_k B_k lambda^{n+1}) and the dual solve K_eff lambda^n = g_n +
 * B^T P sum_k [a_k (C_k B_k lambda^{n+1} + mu_k^{n+1}) + b_k mu_k^n] with
 * the step's own effective operator (unrelaxed at n = 0), g_n the
 * observation duals at node n. Whole-mesh branches, linear isotropic
 * rheologies, the Galerkin strain map. On the mixed gravitating class the
 * dual solve also returns the duals of the potential, uniform-term and
 * angular-velocity rows (the twin's Potential(), UniformPotentialTerm()
 * and AngularVelocity(): the bordered system is symmetric), kept per node
 * beside lambda^n for the load derivative.
 */
class DiscreteAdjointOperator : public ViscoelasticOperator {
 public:
  DiscreteAdjointOperator(LinearQuasiStaticProblem& twin,
                          const ViscoelasticOperator& forward);

  /** @brief Run the transposed sweep for @p force on @p forward; the
   * duals lambda^n, mu^n are kept per node. */
  bool Run(ForwardTrajectory& forward, const AdjointForce& force);

  /**
   * @brief The transposed sweep of a run by a diagonally implicit
   * Runge-Kutta solver of table @p tableau, recorded in @p forward: from
   * the last node to the first, at each node the dual of its observation
   * (one solve with the unrelaxed operator, only where @p force observes
   * the node), and between two nodes the transposes of the step's stages,
   * last to first: for the dual @f$\bar M_i@f$ of a stage's end state,
   * one solve @f$K_{\rm eff}\lambda_i = D^T \sum_k b_k \bar M_{i,k}@f$
   * with the stage's effective operator, and the dual
   * @f$e_k(\bar M_{i,k} + C_k B_k \lambda_i)@f$ of the state it started
   * from; the table's coefficients combine them. Kept: the duals
   * @f$\lambda_i@f$ of every stage, the nodes', and the dual of every
   * node's state; the duals @f$\bar M_i@f$ of a step's stages are had
   * again from those when asked for (StageDual()), so that the record
   * holds one vector of the state's size a node. Whole-mesh branches,
   * linear isotropic rheologies, the Galerkin strain map, as Run().
   */
  bool RunStages(StageTrajectory& forward, const DirkTableau& tableau,
                 const AdjointForce& force);
  /**
   * @brief How RunStages() reads the terms of a force that are continuous
   * in time. Off (the default), they are sampled at the nodes with the
   * trapezoid's weights, second order whatever the solver. On, the
   * objective is the solver's own quadrature,
   * @f$\sum_n \Delta t_n \sum_i b_i\, g(t_{n,i}) \cdot u_{n,i}@f$ with
   * @f$u_{n,i}@f$ the displacement of stage @f$i@f$ of step @f$n@f$:
   * the value the solver gives @f$\int g \cdot u\,dt@f$ carried as one
   * more unknown, of the solver's order. The stages' solves then carry
   * the observation (the nodes none of it), at no solve more.
   * StageObjective() is that objective of a recorded run.
   */
  void SetStageQuadrature(bool on) { stage_quadrature_ = on; }
  bool StageQuadrature() const { return stage_quadrature_; }
  /** @brief After RunStages(): whether node @p n was observed (it has a
   * dual Lambda(n)). */
  bool HasLambda(int n) const { return lambda_[n] != nullptr; }
  /** @brief After RunStages(): the duals of stage @p i of the step from
   * node @p step, the displacement's and the end state's. The end
   * states' duals of one step are held at a time: those of another are
   * formed at the first call for it. */
  const mfem::GridFunction& StageLambda(int step, int i) const {
    return *stage_lambda_[step][i];
  }
  const mfem::Vector& StageDual(int step, int i) const;
  /** @brief After RunStages(): the duals of the potential, uniform-term
   * and angular-velocity rows of that stage's solve (as PotentialDual(),
   * UniformDual(), OmegaDual() for a node's). */
  const mfem::GridFunction* StagePotentialDual(int step, int i) const {
    return stage_rows_[step][i].phi.get();
  }
  mfem::real_t StageUniformDual(int step, int i) const {
    return stage_rows_[step][i].uniform;
  }
  const mfem::Vector& StageOmegaDual(int step, int i) const {
    return stage_rows_[step][i].omega;
  }
  /** @brief Engage the effective modulus of a backward Euler stage of
   * step @p h. */
  void EngageStage(mfem::real_t h) {
    SetEffectiveModulus(h, Scheme::BackwardEuler);
  }

  // --- the transposes one at a time, for a driver that steps the dual
  // itself (the continuous form: CvodesAdjoint) ------------------------------

  /** @brief The dual solve of the rate at time @p t: with the unrelaxed
   * operator, @f$K_U \lambda = D^T \sum_k \bar y_k / \tau_k + g@f$ for a
   * dual @p state_dual of the state and a dual @p g of the displacement
   * (either may be null); the twin's Displacement() is @f$\lambda@f$. */
  bool SolveRateDual(mfem::real_t t, const mfem::Vector* state_dual,
                     const mfem::Vector* g);
  /** @brief The transpose of the rate's Jacobian on @p state_dual, given
   * the @p lambda of SolveRateDual() for it:
   * @f$C_k B_k \lambda - \bar y_k / \tau_k@f$ (@p state_dual null: the
   * first term alone, the state's dual of a displacement's). */
  void RateTranspose(const mfem::GridFunction& lambda,
                     const mfem::Vector* state_dual, mfem::Vector& out) const;
  /** @brief The transpose of a backward Euler step of size @p h at time
   * @p t as a map of states: @p x @f$= (I - h J)^{-T} b@f$, one solve with
   * the effective operator of @p h (the transpose of ImplicitSolve(),
   * which on this twin gives @f$(I - h J)^{-1} b = b + h k@f$). */
  bool ImplicitSolveTranspose(mfem::real_t h, mfem::real_t t,
                              const mfem::Vector& b, mfem::Vector& x);

  int Size() const { return static_cast<int>(lambda_.size()); }
  const mfem::GridFunction& Lambda(int n) const { return *lambda_[n]; }
  const mfem::Vector& Mu(int n) const { return mu_[n]; }
  /** @brief The dual of the potential rows at node @p n (on the parent
   * mesh's potential space); null unless the twin is the mixed
   * gravitating class. */
  const mfem::GridFunction* PotentialDual(int n) const {
    return phi_dual_[n].get();
  }
  /** @brief The dual of the uniform-term row at node @p n (0 without a
   * water load). */
  mfem::real_t UniformDual(int n) const { return uniform_dual_[n]; }
  /** @brief The dual of the angular-velocity rows at node @p n (empty
   * without rotation). */
  const mfem::Vector& OmegaDual(int n) const { return omega_dual_[n]; }

  /** @brief y = B^T P x (the transpose of the strain map), x in the full
   * internal layout, y the displacement L-vector. */
  void StrainMapTranspose(const mfem::Vector& x, mfem::Vector& y) const;

  // --- the scheme's data, for the kernels -----------------------------------

  /** @brief Engage the effective modulus of a step of size @p dt (the
   * weights' values follow); the unrelaxed operator for dt <= 0. */
  void EngageStep(mfem::real_t dt);
  /** @brief The weight coefficient beta_k of the engaged step, as the
   * assembled stiffness carries it. */
  mfem::Coefficient& BetaCoefficient(int k) { return *beta_ptrs_[k]; }
  /** @brief Nodal 2 mu_k at the internal nodes. */
  const mfem::Vector& NodalBranchModulus(int k) const {
    return branch_modulus_[k];
  }
  /** @brief Nodal 1/tau_k (linear rheology: fixed). */
  const mfem::Vector& NodalInverseRelaxationTime(int k) const {
    return itau0_[k];
  }
  int NumNodes() const { return nd_; }
  /** @brief zeta = B lambda (full internal layout). */
  void Coupling(const mfem::GridFunction& lambda, mfem::Vector& zeta) const;

 private:
  /** @return Whether the force has anything at the node. */
  bool NodeDual(ForwardTrajectory& forward, const AdjointForce& force, int n,
                mfem::real_t w, mfem::Vector& g);
  std::vector<std::vector<std::unique_ptr<mfem::GridFunction>>> stage_lambda_;
  /** The solve of a stage's transpose: K_eff lambda = D^T sum_k b_k Mbar_k
   * with the effective operator of @p h, the force assembled at @p t. */
  bool SolveStageDual(mfem::real_t h, mfem::real_t t, const mfem::Vector& Mbar,
                      const AdjointForce* force = nullptr,
                      mfem::real_t weight = 0.0);
  bool stage_quadrature_ = false;
  void FormEndDual(mfem::real_t dt, int i, const mfem::Vector& xbar,
                   const std::vector<mfem::Vector>& ybar,
                   mfem::Vector& Mbar) const;
  void FormStartDual(mfem::real_t h, const mfem::Vector& Mbar,
                     const mfem::GridFunction& lambda,
                     mfem::Vector& ybar) const;
  DirkTableau tableau_;
  std::vector<mfem::real_t> stage_dt_;
  std::vector<mfem::Vector> node_dual_;  // of the nodes' states
  // The end states' duals of the stages of step dual_step_.
  mutable std::vector<mfem::Vector> stage_dual_;
  mutable int dual_step_ = -1;
  struct RowDuals {
    std::unique_ptr<mfem::GridFunction> phi;
    mfem::real_t uniform = 0.0;
    mfem::Vector omega;
  };
  std::vector<std::vector<RowDuals>> stage_rows_;

  std::vector<std::unique_ptr<mfem::GridFunction>> lambda_;
  std::vector<mfem::Vector> mu_;
  std::vector<std::unique_ptr<mfem::GridFunction>> phi_dual_;
  std::vector<mfem::real_t> uniform_dual_;
  std::vector<mfem::Vector> omega_dual_;
  PotentialForceSlot* phi_slot_ = nullptr;
  BorderForceSlot* border_slot_ = nullptr;
};

/**
 * @brief The discrete adjoint driver: the duals and the directional
 * derivatives of the objective along TangentDirections, by pairing the
 * duals with the tangent's sources (the derivative of the scheme), exact
 * to solver tolerance. Two configurations, as TangentLinearSolver:
 *
 * - STATIC: per point observation i, one solve of the twin with the
 *   observation's duals on its slots (displacement, potential, border),
 *   giving lambda_i; then dJ = sum_i <lambda_i, -dK u> with -dK u the
 *   Born force of the direction on the forward displacement
 *   (ModuliBornForce). The twin's operator is symmetric, so this is the
 *   transpose of the static tangent solve.
 * - QUASI-STATIC: the transposed sweep of DiscreteAdjointOperator on the
 *   twin, paired with the sources of TangentViscoelasticOperator on a
 *   second twin.
 *
 * The kernels as dual vectors on the internal space: AddKernel(),
 * AssembleKernels(), Dual(), Pair() (quasi-static configuration).
 *
 * The DATA SURFACE LOAD (frozen shoreline; both configurations): the
 * problem is linear in its load, so dJ along a load direction delta sigma
 * is the sum over the solves of the dual state paired with the full
 * assembled load of delta sigma at the solve's time,
 *
 *     dJ = sum_n [ <lambda^n, f_u^n> + <phi^n_dual, l_phi^n>
 *                  + Phi_g^n_dual S^n + omega^n_dual . r^n ],
 *
 * every row the load touches (displacement force, potential load, the
 * uniform-term datum int delta sigma dS, the omega-row data
 * -int delta sigma Pi psi_k dS) against its dual: DirectionalLoad() reads
 * them off a load twin, LoadDual() is the transpose of that assembly on
 * the body's scalar trace space, int psi_j g SL1(dual) dS with
 * g SL1(dual) = -(lambda . grad Phi0 + phi_dual + psi(omega_dual)
 * - Phi_g_dual), the discrete counterpart of SeaLevelLoadKernel. Static
 * configuration: n runs over the point observations, the load at t = 0.
 * The migrating ocean and the quelled ice kernels are not built here.
 */
class DiscreteAdjointSolver {
 public:
  /** @brief Static: @p twin is the zero-load twin of the solved forward
   * problem (same spaces and rheology), @p forward_displacement the
   * solved forward field. */
  DiscreteAdjointSolver(LinearQuasiStaticProblem& twin,
                        const mfem::GridFunction& forward_displacement);
  /** @brief Quasi-static. @param twin The zero-load twin of the forward
   * problem (the duals' solves). @param source_twin A second zero-load
   * twin for the source builder (its effective modulus is engaged
   * independently). */
  DiscreteAdjointSolver(LinearQuasiStaticProblem& twin,
                        LinearQuasiStaticProblem& source_twin,
                        ForwardTrajectory& forward);
  /** @brief Quasi-static, a run by a diagonally implicit Runge-Kutta
   * solver of table @p tableau recorded in @p forward
   * (DiscreteAdjointOperator::RunStages()). The solves that carry a dual
   * are then the nodes' unrelaxed solves where the force observes them
   * and every stage, in time's order: the load derivative and the load
   * duals run over those (NumLoadDuals(), LoadDualTime()). */
  DiscreteAdjointSolver(LinearQuasiStaticProblem& twin,
                        LinearQuasiStaticProblem& source_twin,
                        StageTrajectory& forward, const DirkTableau& tableau);
  /** @brief The kernels' assembly alone, on the twin of @p forward, for a
   * driver that brings the duals itself (KernelRate(), SetKernelDuals();
   * CvodesAdjoint). Run(), Directional() and the load's are not served. */
  DiscreteAdjointSolver(LinearQuasiStaticProblem& twin,
                        const ViscoelasticOperator& forward);
  void SetForce(const AdjointForce& force) { force_ = &force; }
  /** @brief For a run by stages: the continuous terms of the force by the
   * solver's own quadrature (DiscreteAdjointOperator::SetStageQuadrature()).
   * Before Run(). */
  void SetStageQuadrature(bool on);
  bool Run();
  /** @brief dJ along @p dir (global in parallel). */
  mfem::real_t Directional(const TangentDirection& dir);
  /** @brief The transposed sweep (quasi-static configuration only). */
  DiscreteAdjointOperator& Operator();
  /** @brief The static duals: one per point observation, in the order
   * of the force's observations (static configuration, after Run()). */
  int NumStaticDuals() const { return static_cast<int>(lambda_.size()); }
  const mfem::GridFunction& StaticDual(int i) const { return *lambda_[i]; }

  // --- the data surface load ------------------------------------------------

  /**
   * @brief dJ along the load of @p load_twin (global in parallel): a twin
   * of the forward problem whose own load is the direction (on the mixed
   * class its water-load DATA is delta sigma(x, t), time-aware through
   * AssembleForce(t) as in the forward), with no moduli direction — the
   * tangent's load direction. Per solve of the forward (quasi-static: the
   * unrelaxed start at node 0 and the effective solve of each step,
   * paired with lambda^n; static: each point observation's dual, the load
   * at t = 0) the twin's AssembleForce(t_n) is read row by row and paired
   * with the dual state: the external load with lambda, and on the mixed
   * class PotentialLoad(), UniformRowLoad() and AngularVelocityRowLoad()
   * with the potential, uniform-term and omega duals; on a class without
   * a potential, the external load alone. A tidal potential on the load
   * twin and the referential class are refused (their rows are not
   * read); Dirichlet data are not read.
   */
  mfem::real_t DirectionalLoad(LinearQuasiStaticProblem& load_twin);

  /**
   * @brief Assemble the load duals of the mixed gravitating class (after
   * Run()): per solve, the transpose of the surface-load assembly on the
   * body boundary marked in @p surface_marker (SubMesh attributes, as
   * SetWaterLoad takes them) applied to the dual state,
   * j_n = int psi_j g SL1(dual_n) dS on LoadDualSpace(), each term by the
   * quadrature rule of the row it transposes (2 p_u for the displacement
   * rows' VectorBoundaryLFIntegrator, the default BoundaryLFIntegrator
   * rule of LoadDualSpace() for the potential, mass and omega rows), so
   * that sum_n PairLoad(LoadDual(n), delta_sigma(t_n)) = DirectionalLoad()
   * to rounding for a load read as a GridFunctionCoefficient of
   * LoadDualSpace() fields.
   */
  void AssembleLoadDuals(const mfem::Array<int>& surface_marker);
  int NumLoadDuals() const { return static_cast<int>(load_duals_.size()); }
  /** @brief The load dual of solve @p n (quasi-static: node n; static:
   * observation n), in the LinearForm layout of LoadDualSpace() (the
   * rank's partial sums; pair with PairLoad()). */
  const mfem::Vector& LoadDual(int n) const { return load_duals_[n]; }
  /** @brief The time at which the load enters solve @p n (a node's time,
   * or a stage's for a run by stages; 0 in the static configuration). */
  mfem::real_t LoadDualTime(int n) const { return SolveTime(n); }
  /** @brief Sum over the solves of LoadDual(n): the dual for a load
   * constant in time (the discrete objective samples the load at the
   * nodes, so the sum carries no time weights). */
  const mfem::Vector& IntegratedLoadDual() const { return load_dual_sum_; }
  /** @brief The space of the load duals: the twin's
   * PotentialSpaceOnBody(), the body's scalar space on which the class
   * assembles its surface-load forms. */
  mfem::FiniteElementSpace& LoadDualSpace();
  /** @brief <dual, delta> for a load dual and a load @p delta on
   * LoadDualSpace() (global in parallel, shared dofs once). */
  mfem::real_t PairLoad(const mfem::Vector& dual,
                        const mfem::GridFunction& delta) const;

  // --- the kernels as dual vectors (stage 2) --------------------------------

  using Parameter = IsotropicKernelDensity::Parameter;

  /** @brief Register a kernel: the dual of J with respect to the nodal
   * values of the parameter on the internal scalar space
   * (DiscreteAdjointOperator::InternalScalarSpace(), L2 nodal: the dofs
   * are true dofs), @p branch for Mu (at fixed eta_k) and Eta. Returns
   * its index. */
  int AddKernel(Parameter parameter, int branch = 0);
  /** @brief Assemble the registered kernels from the duals of Run(). The
   * elastic densities of kappa, mu_inf and the branch moduli (with the
   * steps' weights beta_k on the latter) are integrated against the
   * internal space's basis; the nodal terms of the branch sources, the
   * weights' derivatives and the state source are added pointwise. */
  void AssembleKernels();
  int NumKernels() const { return static_cast<int>(kernels_.size()); }
  /** @brief The registered kernels' densities in time of the continuous
   * form, kernel after kernel in @p rate (each on the internal scalar
   * space): for a forward state @p m with displacement @p u and strain
   * @p d, a dual @p state_dual of the state and the @p lambda of
   * DiscreteAdjointOperator::SolveRateDual() for it, the pairing of the
   * duals with the derivative of the rate
   * @f$(d(u) - m_k) / \tau_k@f$ along each parameter: the unrelaxed
   * solve's densities with @p lambda, and
   * @f$\delta(1/\tau_k)\,(d - m_k) \cdot \bar y_k@f$ at the nodes.
   * @p d and @p state_dual null: the first part alone (an observation of
   * the displacement at one time). */
  void KernelRate(const mfem::GridFunction& u, const mfem::GridFunction& lambda,
                  const mfem::Vector& m, const mfem::Vector* d,
                  const mfem::Vector* state_dual, mfem::Vector& rate);
  /** @brief Take the kernels' duals from @p all, laid out as KernelRate()'s
   * rate. */
  void SetKernelDuals(const mfem::Vector& all);
  /** @brief The assembled dual of kernel @p i (local layout; L2: true). */
  const mfem::Vector& Dual(int i) const { return kernels_[i].dual; }
  /** @brief The pairing of kernel @p i with a nodal direction on the
   * internal scalar space (global in parallel): equals Directional()
   * along that direction read as a GridFunctionCoefficient. */
  mfem::real_t Pair(int i, const mfem::GridFunction& delta) const;

 private:
  bool RunStatic();
  mfem::real_t DirectionalStatic(const TangentDirection& dir);
  mfem::real_t DirectionalEvolution(const TangentDirection& dir);
  /** @brief <dual, u> for an L-vector @p dual (the rank's partial sums)
   * and a consistent @p u: global in parallel, shared dofs once. */
  mfem::real_t Dot(const mfem::Vector& dual, const mfem::GridFunction& u,
                   mfem::FiniteElementSpace& fes) const;
  /** @brief The sum over ranks of a local pairing on @p fes's
   * element-local (L2) dofs; the identity in serial. */
  mfem::real_t SumOverRanks(mfem::real_t local,
                            mfem::FiniteElementSpace& fes) const;
  /** @brief The assembled load of @p load_twin (after its AssembleForce)
   * paired with one dual state, every row the load touches. */
  mfem::real_t PairAssembledLoad(LinearQuasiStaticProblem& load_twin,
                                 const mfem::GridFunction& lambda,
                                 const mfem::GridFunction* phi,
                                 mfem::real_t uniform,
                                 const mfem::Vector& omega) const;
  /** @brief The dual states of the solves (static or quasi-static). */
  int NumSolves() const;
  void DualState(int n, const mfem::GridFunction*& lambda,
                 const mfem::GridFunction*& phi, mfem::real_t& uniform,
                 const mfem::Vector*& omega) const;
  mfem::real_t SolveTime(int n) const;
  mfem::real_t DirectionalStages(const TangentDirection& dir);

  struct Kernel {
    Parameter parameter;
    int branch;
    mfem::Vector dual;
  };
  void AddUnrelaxedKernels(const mfem::GridFunction& u,
                           const mfem::GridFunction& lambda,
                           const mfem::Vector& state);
  void AddStepKernels(mfem::real_t dt, bool trapezoid,
                      const mfem::GridFunction& u1,
                      const mfem::GridFunction& lam, const mfem::Vector& state0,
                      const mfem::Vector* dn, const mfem::Vector& dn1,
                      const mfem::Vector& dual1);
  void AddElastic(Kernel& kernel, const mfem::GridFunction& u,
                  const mfem::GridFunction& lambda, mfem::Coefficient* weight,
                  const mfem::Vector* nodal_scale);

  // Static configuration.
  LinearQuasiStaticProblem* twin_ = nullptr;
  const mfem::GridFunction* u_forward_ = nullptr;
  std::vector<std::unique_ptr<mfem::GridFunction>> lambda_;
  std::vector<std::unique_ptr<mfem::GridFunction>> phi_dual_;
  std::vector<mfem::real_t> uniform_dual_;
  std::vector<mfem::Vector> omega_dual_;
  // Quasi-static configuration.
  ForwardTrajectory* forward_ = nullptr;
  StageTrajectory* stages_ = nullptr;
  DirkTableau tableau_;
  std::unique_ptr<DiscreteAdjointOperator> op_;
  std::unique_ptr<TangentViscoelasticOperator> src_;
  const AdjointForce* force_ = nullptr;
  std::vector<Kernel> kernels_;
  /** A solve of a run by stages: a node's (stage < 0), or stage @c stage
   * of the step from node @c node. */
  struct Solve {
    int node;
    int stage;
  };
  std::vector<Solve> solves_;
  std::vector<mfem::Vector> load_duals_;
  mfem::Vector load_dual_sum_;
};

}  // namespace Calidore
