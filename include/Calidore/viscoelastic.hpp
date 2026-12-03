/**
 * @file viscoelastic.hpp
 * @brief Quasi-static generalised Maxwell viscoelasticity as a
 * TimeDependentOperator on top of a LinearQuasiStaticProblem, with
 * explicit, implicit and exponential time stepping.
 */

#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "mfem.hpp"
#include "Calidore/quasi_static_problem.hpp"
#include "Calidore/strain_coupling.hpp"

namespace Calidore {

namespace detail {

/**
 * @brief Weights of the exponential trapezoid step for @f$h = dt/\tau@f$:
 * @f$m \leftarrow e^{-h} m + \alpha\, d^n + \beta\, d^{n+1}@f$ with
 * @f$\alpha = (1-e^{-h})/h - e^{-h}@f$ and @f$\beta = 1 - (1-e^{-h})/h@f$
 * (series for small @p h).
 */
void ExponentialTrapezoidWeights(mfem::real_t h, mfem::real_t& e,
                                 mfem::real_t& alpha, mfem::real_t& beta);

/**
 * @brief The same three weights for a backward Euler stage of
 * @f$h = dt/\tau@f$ (ViscoelasticOperator::ImplicitSolve()):
 * @f$m \leftarrow m/(1+h) + h/(1+h)\, d^{n+1}@f$, so @f$e = 1/(1+h)@f$,
 * @f$\alpha = 0@f$, @f$\beta = h/(1+h)@f$.
 */
inline void BackwardEulerWeights(mfem::real_t h, mfem::real_t& e,
                                 mfem::real_t& alpha, mfem::real_t& beta) {
  e = 1.0 / (1.0 + h);
  alpha = 0.0;
  beta = h * e;
}

}  // namespace detail

/**
 * @brief Generalised Maxwell viscoelastic evolution operator.
 *
 * For every Prony branch @f$k@f$ of the quasi-static problem's rheology, a
 * symmetric tensor internal variable @f$m_k@f$ lives on a discontinuous
 * (L2) nodal space on the displacement mesh: trace-free when the rheology
 * is isotropic (Rheology::TraceFreeInternalVariables()), a full symmetric
 * tensor for an anisotropic one. The ODE state is the concatenation of the
 * @f$m_k@f$; the displacement is slaved to it through the quasi-static
 * solve
 * @f[
 *   K_U u = f_{ext}(t) + \sum_k B^T (C_k m_k), \qquad
 *   \dot m_k = (D u - m_k)/\tau_k ,
 * @f]
 * with @f$B_{IJ} = \int \Phi_I : \varepsilon(\phi_J)@f$ (deviatoric
 * strain in the trace-free case) assembled once with a unit coefficient,
 * all material weighting applied pointwise at the internal-variable nodes
 * (@f$C_k m_k = 2\mu_k m_k@f$ for the isotropic body, a sampled Mandel
 * tensor otherwise), the rows of @f$B@f$ restricted per branch to the
 * nodes the branch lives on (Rheology::BranchMarker(): a branch of a
 * CompositeRheology exists on its region only, and its state block holds
 * just those nodes), and @f$D@f$ the strain map @f$u \mapsto
 * \varepsilon(u)@f$ (or its deviator) at those nodes, either the Galerkin
 * projection (default; adjoint-consistent) or nodal interpolation. The
 * projection is @f$(G^{-1} \otimes M^{-1}) B@f$ with @f$M@f$ the scalar L2
 * mass matrix and @f$G_{cc'} = E_c : E_{c'}@f$ the Frobenius metric of the
 * basis tensors @f$E_c@f$ (not orthonormal: the off-diagonal ones have
 * norm 2, and in the trace-free basis the diagonal ones overlap). When
 * every branch is confined to a region, the per-step strain is evaluated
 * on the union of the branch nodes only — an exact row restriction, the
 * L2 rows being element-local — so no strain work is done where no
 * internal variable lives; ComputeStrain() itself always evaluates on the
 * whole mesh.
 *
 * **With no matrix.** @f$B@f$ is by default an assembled sparse matrix,
 * whose size grows with the sixth power of the order (on hexahedra at
 * order 6 it is some 2 million entries an element). Under a problem
 * that holds its stiffness with no matrix
 * (LinearQuasiStaticProblemBase::SetMatrixFree()), or when asked
 * (Coupling::MatrixFree), @f$B@f$ is a StrainCouplingOperator instead:
 * the same form applied element by element by kernels, on the rule of
 * the assembled form (see Collocation for the rules). The
 * branch forces of a solve are then summed at the internal nodes and
 * sent through @f$B^T@f$ once. In 3-D, on a mesh of one element
 * geometry, with the Galerkin strain map; the per-step strain is then
 * always evaluated on the whole mesh.
 *
 * **Collocation.** When the forms take a named rule, the mesh is of one
 * element geometry (quadrilaterals, hexahedra, triangles or tetrahedra)
 * and the internal order is left to the operator, the internal variables
 * are held at the points of the stiffness's rule, that of order
 * 2 p + excess. On quadrilaterals and hexahedra the internal space is the
 * Gauss-Legendre L2 space whose nodes are those points (of order n - 1
 * for the n = p + 1 + excess / 2 points a direction); on triangles and
 * tetrahedra it is the space of RuleNodalElement, made for the rule. B
 * and the L2 mass are integrated by that rule. The mass is then
 * diagonal, the Galerkin strain map is the strain at the points (the two
 * strain maps coincide), the weights of the effective modulus are read
 * by the stiffness at the nodes they are defined at, and the elimination
 * of the new internal variables is exact
 * (@f$B^T \beta C D = K(\beta C)@f$ to rounding) whatever the geometry
 * and however the relaxation times vary. The state is then tied to the
 * rule.
 *
 * It matters to the order of the time stepping. Where the elimination is
 * not exact (below), the equilibrium a step solves differs from that of
 * the system Mult() defines by the projection error of the internal
 * space times dt / tau, and every implicit scheme is then first order in
 * the step whatever its own order, with a small constant (measured on
 * tetrahedra of order 2: all of the exponential trapezoid, the midpoint
 * rule and the SDIRK solvers first order; collocated, each at its own).
 *
 * The rule is named: at the constructor; by a problem that holds its
 * stiffness with no matrix (SetMatrixFree()'s quadrature_excess); by a
 * problem whose assembled stiffness has been put on one
 * (LinearQuasiStaticProblemBase::SetStiffnessQuadrature()); and, by
 * default, by the operator itself, which on a mesh of one element
 * geometry with the internal order left to it puts the problem's
 * assembled stiffness on the rule of excess kDefaultExcess. That is a
 * change to the problem (its elastic solves are on that rule from then
 * on); kOwnRules at the constructor leaves the problem alone and the
 * internal variables in the L2 space of the default order, not
 * collocated. An operator made as a twin's (the second constructor) puts
 * the twin's assembled stiffness on the rule of the first's problem.
 *
 * Under a problem that holds its stiffness with no matrix on the rule, a
 * change of the effective modulus (a new step size, a return to the
 * unrelaxed operator) is written into the operator's data at the points
 * and nothing is assembled again (RefreshesModuliAtPoints()). (A rule
 * named at the constructor that is not the rule of the problem's
 * stiffness gives the nodes and the diagonal mass, but not the exact
 * elimination.) Not collocated (a mesh of more than one geometry, prisms
 * or pyramids; the integrators' own rules; a given internal order), a
 * named rule gives B the rule of order p + p' + excess and leaves the
 * mass its own.
 *
 * **State-dependent relaxation times.** A branch may carry a RelaxationLaw
 * (Rheology::Law(k)), @f$\tau_k = \tau_{k0} F_k(\varepsilon, \sigma, m_k)@f$
 * evaluated at the internal nodes from the current state; the elastic part
 * stays linear and the global structure is unchanged. Explicit stepping and
 * ETD1 use the times of the current state (ETD1: frozen over the step,
 * first order). The exponential trapezoid and the implicit stages use a
 * predictor–corrector: the effective modulus is built with the times of
 * the start state (trapezoid) or the last evaluated times (implicit
 * stage), the step is taken, the times are re-evaluated at the midpoint
 * (trapezoid) or end (backward Euler) state and the step repeated, up to
 * SetCorrectorIterations() times or until the times stop changing. Each
 * pass is one elastic solve with a different effective operator (see
 * LinearQuasiStaticProblemBase::SetPreconditionerReuse()). For a linear
 * rheology (Rheology::IsLinear()) the times are fixed: they are never
 * re-evaluated and no corrector pass is taken.
 *
 * Time stepping:
 *  - Mult(): the explicit right-hand side, for any explicit MFEM ODESolver
 *    (stable only for @f$dt \lesssim 2.8\,\tau_{min}@f$ with RK4).
 *  - ExponentialEulerStep(): first order, exact relaxation with the strain
 *    frozen; one solve per step; no step restriction.
 *  - ExponentialTrapezoidStep(): second order, exact for a strain varying
 *    linearly in time; one solve per step with an effective modulus; no
 *    step restriction. The recommended workhorse.
 *  - ImplicitSolve(): backward Euler / SDIRK stages through MFEM's implicit
 *    ODESolvers, also via an effective modulus.
 * The last two need the quasi-static problem to support SetRelaxationWeights()
 * (the effective modulus is @f$C_\infty + \sum_k \beta_k C_k@f$ with nodal
 * weights @f$\beta_k@f$); the operator switches the problem between its
 * unrelaxed and effective operators lazily, so mixing schemes is allowed
 * but costs a reassembly at each switch.
 *
 * Observation: after a step the displacement held by the quasi-static problem
 * is consistent with the new state for the trapezoid and backward-Euler
 * schemes; after an SDIRK step it belongs to the last stage state, and after
 * the explicit or exponential-Euler ones it is stale. SolveElastic() gives a
 * consistent displacement for any (m, t), re-solving only when needed;
 * SyncFields() copies the state into the registered output GridFunctions.
 *
 * The internal-variable spaces use Ordering::byNODES, so component @f$c@f$
 * of a branch occupies @f$[c\,n_d, (c+1)\,n_d)@f$, with the component
 * convention of SymmetricComponentOrder. Works on
 * serial and parallel problems alike (all operations are element-local; the
 * forces are L-vectors, which is what AddForce expects).
 */
class ViscoelasticOperator : public mfem::TimeDependentOperator {
 public:
  enum class StrainMap { Galerkin, Interpolation };
  /** @brief How @f$B@f$ is held: an assembled matrix, a
   * StrainCouplingOperator with no matrix, or (Auto) the second when the
   * problem holds its stiffness with no matrix and the first
   * otherwise. */
  enum class Coupling { Auto, Assembled, MatrixFree };
  /** @brief Values of the constructor's quadrature_excess beside a
   * number not negative: the problem's rule when it holds its stiffness
   * with no matrix and names one (else the integrators' own); the
   * integrators' own rules. */
  static constexpr int kProblemRule = -2;
  static constexpr int kOwnRules = -1;
  /** @brief The excess of the rule an assembled stiffness is put on by
   * default (see the constructor). */
  static constexpr int kDefaultExcess = 0;

  /**
   * @param problem The quasi-static problem; must outlive this operator.
   * @param internal_order Polynomial order of the L2 internal-variable
   * spaces; < 0 leaves it to the operator: collocated where it can be
   * (see the class description), else the smallest order resolving
   * eps(u) on straight elements, displacement order - 1 on simplices
   * and the displacement order on tensor-product elements.
   * @param map The strain map u -> d at the internal-variable nodes.
   * @param coupling How B is held (see the class description).
   * @param quadrature_excess The rule of the operator's forms:
   * kProblemRule (default: the problem's, and where an assembled
   * problem names none and the internal variables can be collocated,
   * the rule of excess kDefaultExcess, which the problem's stiffness is
   * then put on), kOwnRules (the integrators' own; never collocated),
   * or a number e not negative for the rules of order 2 p + e of
   * MatrixFreePMultigrid::Options::quadrature_excess, whatever the
   * problem does.
   */
  ViscoelasticOperator(LinearQuasiStaticProblem& problem,
                       int internal_order = -1,
                       StrainMap map = StrainMap::Galerkin,
                       Coupling coupling = Coupling::Auto,
                       int quadrature_excess = kProblemRule);

  /**
   * @brief An operator on @p problem discretised as @p like is: its
   * internal space (collocated if @p like is), strain map, way of
   * holding B, and rule. For the operators of a twin of @p like's
   * problem (the tangent, the adjoints), whose states and couplings must
   * be @p like's own.
   */
  ViscoelasticOperator(LinearQuasiStaticProblem& problem,
                       const ViscoelasticOperator& like);

  // --- state layout ---------------------------------------------------------

  int NumBranches() const { return static_cast<int>(itau_.size()); }
  /** @brief Block offsets of the state, one block per branch. */
  const mfem::Array<int>& Offsets() const { return offsets_; }
  int BranchOffset(int k) const { return offsets_[k]; }
  /** @brief Size of branch @p k's state block: NumComponents() times its
   * active nodes, laid out component-major (c * NumBranchNodes(k) + q). */
  int BranchSize(int k) const { return offsets_[k + 1] - offsets_[k]; }
  /** @brief The scalar dofs of InternalScalarSpace() branch @p k lives on:
   * all of them unless the rheology restricts the branch to a region. */
  const mfem::Array<int>& BranchNodes(int k) const { return nodes_[k]; }
  int NumBranchNodes(int k) const { return nodes_[k].Size(); }
  /** @brief Tensor components of the internal variables (n_s - 1
   * trace-free, n_s full). */
  int NumComponents() const { return nc_; }
  bool TraceFree() const { return tracefree_; }
  /** @brief Aliasing view (no copy) of branch @p k in @p m. */
  mfem::Vector Branch(const mfem::Vector& m, int k) const;
  /** @brief Scatter branch @p k of @p m into the layout of
   * InternalVariableSpace() (zero off its nodes). */
  void BranchToFull(const mfem::Vector& m, int k, mfem::Vector& full) const;

  mfem::FiniteElementSpace& InternalVariableSpace() { return *dfes_; }
  mfem::FiniteElementSpace& InternalScalarSpace() { return *sfes_; }
  /** @brief Output view of branch @p k; see SyncFields(). */
  const mfem::GridFunction& InternalVariable(int k) const { return *m_out_[k]; }
  StrainMap Map() const { return map_; }
  /** @brief True when the internal nodes are the points of the
   * stiffness's quadrature rule (see the class description). */
  bool Collocated() const { return collocated_; }
  /** @brief The rule of the operator's forms as resolved: kOwnRules, or
   * the excess of the rule named (by the problem or the constructor). */
  int RuleExcess() const { return excess_; }
  /** @brief True when a change of the effective modulus is written to
   * the problem's operator at its quadrature points
   * (LinearQuasiStaticProblemBase::SetRelaxationWeightsAtPoints()) and
   * the operator is not made again: collocated on the rule of a problem
   * that holds its stiffness with no matrix. */
  bool RefreshesModuliAtPoints() const { return moduli_at_points_; }
  /** @brief True when B is applied with no matrix (see Coupling). */
  bool MatrixFreeCoupling() const { return B_mf_ != nullptr; }
  /** @brief True when the per-step strain map is restricted to the union
   * of the branch regions (every branch confined by its marker; decided
   * per rank in parallel). ComputeStrain() is always the whole-mesh map. */
  bool RestrictedStrainMap() const { return strain_restricted_; }
  LinearQuasiStaticProblem& Problem() { return problem_; }
  LinearQuasiStaticProblem& Problem() const { return problem_; }

  // --- ODE interface --------------------------------------------------------

  /** @brief Explicit right-hand side at GetTime(): one elastic solve with the
   * unrelaxed operator, then the pointwise rates. */
  void Mult(const mfem::Vector& m, mfem::Vector& k) const override;

  /** @brief Backward-Euler stage: k such that k = f(m + dt k, GetTime()),
   * via the effective modulus C_inf + sum_k C_k/(1 + dt/tau_k). */
  void ImplicitSolve(mfem::real_t dt, const mfem::Vector& m,
                     mfem::Vector& k) override;

  /** @brief One exponential Euler (ETD1) step: solve at (m, t), freeze the
   * strain, relax exactly. */
  void ExponentialEulerStep(mfem::Vector& m, mfem::real_t& t, mfem::real_t dt);

  /** @brief One exponential trapezoid step (second order, implicit in the
   * new strain through the effective modulus; predictor–corrector on the
   * relaxation times when they are state-dependent). Also forms the ETD1
   * prediction of the same step for ErrorEstimate(). */
  void ExponentialTrapezoidStep(mfem::Vector& m, mfem::real_t& t,
                                mfem::real_t dt);

  /**
   * @brief Local error estimate of the last ExponentialTrapezoidStep(): the
   * RMS over the state of @f$(m - \hat m) / (atol + rtol\,\max(|m^n|,
   * |m^{n+1}|))@f$ with @f$\hat m@f$ the first-order ETD1 prediction (global
   * in parallel). Below one means the step met the tolerances.
   */
  mfem::real_t ErrorEstimate(mfem::real_t rtol, mfem::real_t atol) const;

  // --- nonlinear controls ---------------------------------------------------

  /** @brief Corrector passes of the trapezoid and implicit steps for
   * state-dependent relaxation times (default 1), stopping early when the
   * relative change of the nodal times falls below @p tol. */
  void SetCorrectorIterations(int max_passes, mfem::real_t tol = 1e-3) {
    max_corrector_ = max_passes;
    corrector_tol_ = tol;
  }
  int LastCorrectorPasses() const { return last_passes_; }

  /** @brief True if the rheology is linear (no state-dependent law). */
  bool IsLinear() const { return linear_; }

  /** @brief Re-evaluate the relaxation times at the state (@p d strain,
   * @p m full state vector); no-op for a linear rheology. */
  void EvaluateRelaxationTimes(const mfem::Vector& d,
                               const mfem::Vector& m) const;

  /** @brief Current nodal @f$1/\tau_k@f$ (state-dependent laws: as of the
   * last evaluation). */
  const mfem::Vector& InverseRelaxationTimes(int k) const { return itau_[k]; }

  // --- observation ----------------------------------------------------------

  /** @brief Make the problem's displacement consistent with (m, t) using the
   * unrelaxed operator; skips the solve when it already is. */
  bool SolveElastic(const mfem::Vector& m, mfem::real_t t);

  /** @brief Forget that the problem's displacement is consistent with the
   * last (m, t). Needed when the external load jumps at a step boundary:
   * a step ending at the jump is taken with the load's left limit, the
   * next one must start from the right limit, and the cache keyed on
   * (m, t) cannot tell the two apart. */
  void InvalidateDisplacement() { cache_valid_ = false; }

  /** @brief Hook called after every AssembleForce(t) this operator issues
   * (the unrelaxed, implicit and exponential-trapezoid solves alike),
   * before the branch forces: the slot for time-dependent dual loads
   * superposed through Problem().AddForce(). The time is the one the
   * force was assembled at — the step's target time for the implicit and
   * trapezoid effective solves. Used by AdjointSolver for the
   * continuous-in-time adjoint force terms; clear with nullptr. The hook
   * must be deterministic in t, or the (m, t) displacement cache lies. */
  void SetForceHook(std::function<void(mfem::real_t)> hook) {
    force_hook_ = std::move(hook);
  }

  /** @brief A function called at the end of every ImplicitSolve(), with
   * the stage's time, its step and the state it started from; the
   * problem's displacement is then the stage's. For recording the
   * stages an implicit Runge-Kutta solver takes (StageTrajectory).
   * Empty to remove. */
  using StageHook = std::function<void(mfem::real_t t, mfem::real_t dt,
                                       const mfem::Vector& m)>;
  void SetStageHook(StageHook hook) { stage_hook_ = std::move(hook); }

  /** @brief The slope @p k of a backward Euler step of size @p dt from the
   * state @p m whose displacement is @p u: the pointwise part of
   * ImplicitSolve(), k = (m_new - m) / dt with
   * m_new = (m + h d(u)) / (1 + h), h = dt / tau. With the stage's own
   * displacement it is the slope the stage returned, so that the states a
   * Runge-Kutta step passes through can be had again from its first state
   * and its stages' displacements. Linear rheologies. */
  void BackwardEulerSlope(mfem::real_t dt, const mfem::Vector& m,
                          const mfem::GridFunction& u, mfem::Vector& k) const;

  /** @brief A configurational (load-law) corrector fired inside the
   * implicit and exponential-trapezoid pass loops after each elastic
   * solve and internal-variable update, with the step's target time:
   * return true to request another pass of the SAME step — the hook
   * updated a solution-dependent load law and refreshed its data
   * (shoreline migration tracking the ocean function) — or false when
   * settled. The hook owns its convergence measure; @p cap bounds its
   * extra passes per step. Runs alongside the nonlinear
   * relaxation-time corrector (both must settle), and only in the
   * implicit and trapezoid steppers (the explicit paths have no pass
   * loop). Clear with nullptr. */
  void SetStepCorrector(std::function<bool(mfem::real_t)> corrector,
                        int cap = 16) {
    step_corrector_ = std::move(corrector);
    step_corrector_cap_ = cap;
  }

  /** @brief Copy the state into the output GridFunctions. */
  void SyncFields(const mfem::Vector& m);

  /** @brief Register the problem's fields and the internal variables. */
  void RegisterFields(mfem::DataCollection& dc);

  /** @brief Smallest relaxation time over all nodes and branches (global in
   * parallel); the explicit stability limit is a small multiple of it. */
  mfem::real_t MinRelaxationTime() const;

  /**
   * @brief Opt-in effective-medium regularisation — OFF by default (the
   * operator solves the model as given): floor every relaxation time at
   * @p tau_min, in the problem's time units (cap the nodal 1/tau; for
   * state-dependent laws after every update). 0 removes the floor.
   *
   * Use: regions whose relaxation is much faster than the steps resolve
   * have a saturated influence on the response (once their effective
   * shear mu tau / dt is far below that of the surroundings, a lower tau
   * changes the surface response by roughly the contrast itself), while
   * the near-incompressible effective shear they produce (kappa fixed) is
   * what makes the elastic solves hard. A floor bounds that contrast at a
   * controlled change of the model: measured on a free ball with an
   * enclosed soft core, a contrast floor of 1e-3 moves the degree-2
   * response by 0.2 %, 1e-2 by 2 %. Choose tau_min against the largest step of the run;
   * MinRelaxationTime() reports the floored value.
   */
  void SetRelaxationTimeFloor(mfem::real_t tau_min);
  /** @brief The relaxation-time floor (0: none). */
  mfem::real_t RelaxationTimeFloor() const { return tau_floor_; }

  /**
   * @brief What a failed elastic solve inside a step does: abort (the
   * default) or, with @p abort false, get recorded — the step completes
   * with the unconverged displacement, which is NOT a solution, so the
   * caller checks SolveFailures() after each step and stops (writing what
   * it has). Long runs use this to keep their completed outputs.
   */
  void SetAbortOnSolveFailure(bool abort) { abort_on_failure_ = abort; }
  /** @brief Elastic solves that failed inside steps since the last
   * ClearSolveFailures() (soft mode only; global in parallel, since the
   * solve outcome is). */
  int SolveFailures() const { return solve_failures_; }
  /** @brief Where and when the first recorded failure happened. */
  const std::string& FirstSolveFailure() const { return first_failure_; }
  void ClearSolveFailures() {
    solve_failures_ = 0;
    first_failure_.clear();
  }

  /** @brief The strain map: d = D u at the internal nodes. */
  void ComputeStrain(const mfem::GridFunction& u, mfem::Vector& d) const;

  /** @brief The geometric coupling form B, when it is assembled (not
   * with MatrixFreeCoupling()). */
  const mfem::MixedBilinearForm& CouplingForm() const {
    MFEM_VERIFY(B_, "CouplingForm: B is held with no matrix.");
    return *B_;
  }

  /** @brief dual = B u, in the layout of InternalVariableSpace(), by the
   * matrix or without it. */
  void ApplyCoupling(const mfem::Vector& u, mfem::Vector& dual) const;

  /** @brief force = B^T zeta (zeta in the layout of
   * InternalVariableSpace()), by the matrix or without it. */
  void ApplyCouplingTranspose(const mfem::Vector& zeta,
                              mfem::Vector& force) const;

  /** @brief force = D^T x for the Galerkin strain map D = (G^{-1} (x)
   * M^{-1}) B (both factors symmetric), x in the layout of
   * InternalVariableSpace(): the transpose of ComputeStrain(). */
  void ApplyStrainMapTranspose(const mfem::Vector& x,
                               mfem::Vector& force) const;

  /** @brief Restore the problem's unrelaxed operator (done lazily anyway). */
  void UseUnrelaxedOperator() const;

 protected:
  enum class Scheme { None, BackwardEuler, ExponentialTrapezoid };

  /** @brief Pointwise rate of branch @p k: (d - m_k) / tau_k. */
  virtual void Rate(int k, const mfem::Vector& m_k, const mfem::Vector& d,
                    mfem::Vector& k_out) const;

  /** @brief Exact relaxation of branch @p k over @p dt with @p d frozen. */
  virtual void LocalExponentialUpdate(int k, mfem::real_t dt, mfem::Vector& m_k,
                                      const mfem::Vector& d) const;

  /** @brief y = C_k x pointwise at the internal nodes (2 mu_k x for the
   * isotropic body, the sampled tensor otherwise). */
  void ApplyBranchModulus(int k, const mfem::Vector& x, mfem::Vector& y) const;

  /** @brief Push B_k^T zeta (zeta in branch @p k's layout) into the
   * problem. With MatrixFreeCoupling() the zeta are summed at the
   * internal nodes instead, and FlushCoupledForce() pushes the sum. */
  void AddCoupledForce(int k, const mfem::Vector& zeta) const;

  /** @brief With MatrixFreeCoupling(): push B^T of the summed zeta into
   * the problem (one application for all branches). Called before each
   * solve; otherwise a no-op. */
  void FlushCoupledForce() const;

  /** @brief AssembleForce(t), the branch forces sum_k B^T(C_k m_k), and
   * Solve(). */
  bool ElasticUpdate(const mfem::Vector& m, mfem::real_t t) const;

  /** @brief d_ = D u for the problem's current displacement, through the
   * union-restricted map when RestrictedStrainMap(). */
  void ComputeCurrentStrain() const;

  /** @brief Row restriction of ComputeStrain() to the union of the branch
   * nodes, into the full layout of @p d (rows off the union stay zero). */
  void ComputeStrainRestricted(const mfem::GridFunction& u,
                               mfem::Vector& d) const;

  /** @brief Set the relaxation weights for (dt, scheme), reassembling only
   * when they change. */
  void SetEffectiveModulus(mfem::real_t dt, Scheme scheme) const;

  /** @brief Fill the nodal exponential-trapezoid weights for @p dt at the
   * current relaxation times, recomputing only when either changed. */
  void EnsureTrapezoidWeights(mfem::real_t dt) const;

  bool CacheMatches(const mfem::Vector& m, mfem::real_t t) const;
  void UpdateCache(const mfem::Vector& m, mfem::real_t t) const;

  /** @brief Max over nodes and branches of the relative change of 1/tau
   * between @p old_itau and the current values (global). */
  mfem::real_t RelaxationTimeChange(
      const std::vector<mfem::Vector>& old_itau) const;
  mfem::real_t GlobalMax(mfem::real_t v) const;

  LinearQuasiStaticProblem& problem_;
  StrainMap map_;

  // Internal-variable discretisation.
  mfem::FiniteElementSpace* ufes_ = nullptr;
  std::unique_ptr<mfem::FiniteElementCollection> fec_;
  std::unique_ptr<mfem::FiniteElementSpace> dfes_;  ///< tensor space
  std::unique_ptr<mfem::FiniteElementSpace> sfes_;  ///< scalar companion
  std::unique_ptr<mfem::MixedBilinearForm> B_;      ///< geometric coupling
  std::unique_ptr<StrainCouplingOperator> B_mf_;    ///< ... with no matrix
  mutable mfem::Vector coupled_;         ///< summed zeta (B_mf_ only)
  mutable bool coupled_pending_ = false; ///< coupled_ awaits its flush
  std::unique_ptr<mfem::DiscreteLinearOperator> D_interp_;
  std::unique_ptr<mfem::SparseMatrix> Minv_;  ///< block-diagonal L2 M^{-1}
  mfem::DenseMatrix Ginv_;  ///< inverse Frobenius metric of the basis tensors
  bool tracefree_ = true;   ///< trace-free (isotropic) internal variables
  bool collocated_ = false; ///< internal nodes are the rule's points
  int excess_ = kOwnRules;  ///< see RuleExcess()
  bool moduli_at_points_ = false;  ///< see RefreshesModuliAtPoints()
  LinearQuasiStaticProblemBase* base_problem_ = nullptr;
  mfem::Array<int> point_node_;    ///< internal node of each stiffness point
  mutable mfem::Vector shear_reduction_;
  int nd_ = 0;              ///< scalar dofs
  int nc_ = 0;              ///< tensor components
  int ns_ = 0;              ///< d(d+1)/2
  mfem::Array<int> offsets_;
  // Per branch: its active scalar nodes, the inverse map (node -> position
  // in the block, -1 off the branch), and the rows of B for its nodes
  // (B_ itself for a whole-mesh branch). Nodal material data below is
  // stored per branch at its active nodes, in block order.
  std::vector<mfem::Array<int>> nodes_, slot_;
  std::vector<const mfem::SparseMatrix*> Bk_;
  std::vector<std::unique_ptr<mfem::SparseMatrix>> Bk_owned_;

  // Per-step strain restriction when every branch is confined to a region:
  // the union of the branch nodes (element-closed, so the row restriction
  // is exact) and the strain-map rows for it. Decided per rank in parallel;
  // a whole-mesh branch keeps the plain path.
  bool strain_restricted_ = false;
  mfem::Array<int> union_nodes_;
  std::unique_ptr<mfem::SparseMatrix> B_union_;     ///< union rows of B
  std::unique_ptr<mfem::SparseMatrix> Minv_union_;  ///< union block of M^{-1}
  std::unique_ptr<mfem::SparseMatrix> D_union_;     ///< union rows of D_interp_

  // Material data sampled at the internal nodes.
  /// Isotropic: nodal 2 mu_k. Anisotropic: per node the n_s x n_s matrix
  /// W with sigma_s = sum_t W_st m_t on unscaled tensor components
  /// (row-major, node-major: W(p)(s,t) at p ns ns + s ns + t).
  std::vector<mfem::Vector> branch_modulus_;
  /// Nodal W-form of C_U (for the stress of state-dependent laws).
  mfem::Vector CU_;
  std::vector<mfem::Vector> itau0_;         ///< nodal 1 / tau_k0
  mutable std::vector<mfem::Vector> itau_;  ///< current nodal 1 / tau_k
  bool linear_ = true;                      ///< no state-dependent law
  std::vector<const RelaxationLaw*> law_;   ///< per branch, may be null
  std::vector<mfem::Vector> law_params_;    ///< per branch, node-major
  std::vector<int> num_params_;
  std::vector<std::unique_ptr<mfem::GridFunction>> beta_;  ///< nodal weights
  std::vector<std::unique_ptr<mfem::GridFunctionCoefficient>> beta_coef_;
  // The clamp of the interpolated weights to their exact bounds [0, 1]
  // (rapidly varying tau makes the interpolant overshoot them between
  // nodes, costing the effective operator its definiteness).
  std::vector<std::unique_ptr<mfem::TransformedCoefficient>> beta_clamped_;
  std::vector<mfem::Coefficient*> beta_ptrs_;
  std::vector<std::unique_ptr<mfem::GridFunction>> m_out_;
  std::function<void(mfem::real_t)> force_hook_;  ///< see SetForceHook
  StageHook stage_hook_;                          ///< see SetStageHook
  std::function<bool(mfem::real_t)> step_corrector_;  ///< see SetStepCorrector
  int step_corrector_cap_ = 16;
  mutable mfem::Vector d_, d_prev_, dual_, force_, zeta_;  ///< scratch

  // The weight memo: the (scheme, dt, tau version) the beta_ VALUES
  // hold. It survives UseUnrelaxedOperator() — only relax_engaged_
  // flips — so a flip back to the same effective modulus re-engages
  // the problem's cached flavour (RestoreRelaxationWeights) instead of
  // recomputing and reassembling.
  mutable Scheme scheme_ = Scheme::None;
  mutable mfem::real_t effective_dt_ = -1.0;
  mutable long effective_version_ = -1;  ///< tau version the weights hold
  mutable bool relax_engaged_ = false;   ///< weights active in the problem
  mutable long tau_version_ = 0;         ///< bumped by EvaluateRelaxationTimes
  mfem::real_t tau_floor_ = 0.0;  ///< SetRelaxationTimeFloor (0: off)
  bool abort_on_failure_ = true;        ///< SetAbortOnSolveFailure
  mutable int solve_failures_ = 0;      ///< soft mode: failed step solves
  mutable std::string first_failure_;   ///< soft mode: the first one
  /** @brief Abort, or record, a failed step solve (see
   * SetAbortOnSolveFailure). */
  void CheckSolve(bool ok, const char* where) const;
  void ApplyRelaxationTimeFloor(int k, int q) const {
    if (tau_floor_ > 0.0 && itau_[k][q] * tau_floor_ > 1.0) {
      itau_[k][q] = 1.0 / tau_floor_;
    }
  }

  // Exponential-trapezoid nodal weights (e, alpha, beta) per branch, valid
  // for the step size and tau version they were computed at.
  mutable std::vector<mfem::Vector> etw_e_, etw_alpha_, etw_beta_;
  mutable mfem::real_t etw_dt_ = -1.0;
  mutable long etw_version_ = -1;

  // Scratch of the trapezoid and implicit steps.
  mfem::Vector m_start_, m_mid_, d_mid_;
  std::vector<mfem::Vector> old_itau_;
  int max_corrector_ = 1;
  mfem::real_t corrector_tol_ = 1e-3;
  int last_passes_ = 0;

  // ETD1 predictor of the last trapezoid step, for the error estimate.
  mfem::Vector predictor_diff_, m_scale_;

  // (m, t) for which d_ and the problem's displacement are consistent, if
  // cache_valid_.
  mutable mfem::Vector cached_m_;
  mutable mfem::real_t cached_t_ = 0.0;
  mutable bool cache_valid_ = false;

  bool parallel_ = false;
#ifdef MFEM_USE_MPI
  MPI_Comm comm_ = MPI_COMM_NULL;
#endif
};

/**
 * @brief ODESolver adaptor for ViscoelasticOperator::ExponentialEulerStep().
 */
class ExponentialEulerSolver : public mfem::ODESolver {
 public:
  void Init(mfem::TimeDependentOperator& f) override;
  void Step(mfem::Vector& x, mfem::real_t& t, mfem::real_t& dt) override;

 private:
  ViscoelasticOperator* op_ = nullptr;
};

/**
 * @brief ODESolver adaptor for
 * ViscoelasticOperator::ExponentialTrapezoidStep().
 */
class ExponentialTrapezoidSolver : public mfem::ODESolver {
 public:
  void Init(mfem::TimeDependentOperator& f) override;
  void Step(mfem::Vector& x, mfem::real_t& t, mfem::real_t& dt) override;

 private:
  ViscoelasticOperator* op_ = nullptr;
};

/**
 * @brief Adaptive exponential trapezoid stepping: the embedded ETD1 /
 * trapezoid pair gives a free local error estimate
 * (ViscoelasticOperator::ErrorEstimate()), and a standard controller
 * @f$dt \leftarrow dt\,\min(grow, \max(shrink, safety\,err^{-1/2}))@f$
 * shrinks and retries a step whose estimate exceeds one. Serves linear
 * bodies (where the effective operator depends on dt) and state-dependent
 * relaxation times alike; there is no stability limit, only accuracy.
 * The estimate is the local error of the first-order companion, so the
 * tolerance is conservative for the second-order solution that is
 * propagated (by a factor of order @f$\tau/dt@f$); choose rtol
 * accordingly.
 *
 * Step(x, t, dt) takes a step of at most @p dt (never below the lower bound)
 * and returns in @p dt the step proposed next; Integrate() runs to a final
 * time, hitting it exactly.
 */
class AdaptiveExponentialTrapezoidSolver : public mfem::ODESolver {
 public:
  void Init(mfem::TimeDependentOperator& f) override;
  void Step(mfem::Vector& x, mfem::real_t& t, mfem::real_t& dt) override;

  /** @brief Integrate from @p t to @p t_final with the current step @p dt
   * (updated on return); returns the number of accepted steps. */
  int Integrate(mfem::Vector& x, mfem::real_t& t, mfem::real_t t_final,
                mfem::real_t& dt);

  void SetTolerances(mfem::real_t rtol, mfem::real_t atol) {
    rtol_ = rtol;
    atol_ = atol;
  }
  void SetStepBounds(mfem::real_t dt_min, mfem::real_t dt_max) {
    dt_min_ = dt_min;
    dt_max_ = dt_max;
  }
  void SetStepFactors(mfem::real_t shrink, mfem::real_t grow,
                      mfem::real_t safety) {
    shrink_ = shrink;
    grow_ = grow;
    safety_ = safety;
  }
  int NumAcceptedSteps() const { return accepted_; }
  int NumRejectedSteps() const { return rejected_; }
  mfem::real_t LastErrorEstimate() const { return last_err_; }

 private:
  ViscoelasticOperator* op_ = nullptr;
  mfem::real_t rtol_ = 1e-4, atol_ = 1e-10;
  mfem::real_t dt_min_ = 0.0, dt_max_ = mfem::infinity();
  mfem::real_t shrink_ = 0.2, grow_ = 4.0, safety_ = 0.9;
  int accepted_ = 0, rejected_ = 0;
  mfem::real_t last_err_ = 0.0;
  mfem::Vector trial_;
};

}  // namespace Calidore
