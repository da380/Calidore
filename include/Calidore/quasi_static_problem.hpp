/**
 * @file quasi_static_problem.hpp
 * @brief Linear quasi-static problems: the abstract interface used by the
 * viscoelastic layer, a base class owning the shared bookkeeping (serial and
 * parallel), and two reference problems (pure traction, clamped).
 *
 * A problem is the equilibrium of a body at a time @f$t@f$: geometry,
 * boundary conditions, loads and solver. Whether the body is elastic or
 * viscoelastic is decided by its Rheology; the problem assembles the
 * rheology's (effective) elastic stiffness and never sees the internal
 * variables, which the viscoelastic layer evolves around it.
 *
 * **Naming convention for problem classes.** Names are built from fixed
 * axis slots, left to right:
 * @verbatim
 *   [Linear|Nonlinear] [QuasiStatic|Dynamic]
 *     [Mixed|Referential]? [SelfGravitating]? [variant] Problem
 * @endverbatim
 * - Linearity and time regime always appear (Static needs no slot of its
 *   own: it is QuasiStatic at fixed data).
 * - The elasticity is *referential in every class*; the formulation slot
 *   says how the *gravity* is described, so it exists only for
 *   self-gravitating problems: `Mixed` = referential displacement with
 *   the spatial (Eulerian) potential perturbation (the Dahlen-style
 *   organisation, mixed_problem.hpp); `Referential` = fully referential,
 *   including the potential (referential_problem.hpp). Without gravity
 *   there is nothing to mix and the slot is omitted: the classes in this
 *   file are referential, trivially so when the body is unstressed.
 * - Properties of the *reference state* — hydrostatic vs non-hydrostatic
 *   equilibrium stress, and natural vs non-natural particle labels in the
 *   sense of Al-Attar & Crawford 2016 (natural: the label *is* the
 *   equilibrium position, @f$\varphi_e = \mathrm{id}@f$) — are carried by
 *   the Rheology, not by class names; a class that *requires* a special
 *   reference state (the mixed formulation requires hydrostatic +
 *   natural) says so in its documentation.
 * - The variant tail names a boundary-condition or interface
 *   specialisation (`Traction`, `Clamped`, `Slip`), and a derived class
 *   extends its parent's name rightward.
 */

#pragma once

#include <memory>
#include <vector>

#include "mfem.hpp"
#include "Calidore/rheology.hpp"
#include "Calidore/null_space.hpp"
#include "Calidore/p_multigrid.hpp"

namespace Calidore::detail {
class DisplacementBlockPA;
}

namespace Calidore {

class Diffeomorphism;

/**
 * @brief Options of the Maxwell relaxation (secular static) solve; see
 * LinearQuasiStaticProblemBase::SetFluid.
 *
 * The per-step effective fluid shear is @f$\mu_c/(1+\beta)@f$ with
 * @f$\beta = \Delta t/\tau@f$: @p dt_over_tau is the physical phase's
 * @f$\beta@f$, and after stagnation @f$\beta@f$ is multiplied by
 * @p escalate per step up to @p beta_max (the regulariser-continuation
 * endgame; @f$\beta \to \infty@f$ recovers the unregularised static
 * fluid operator, so the cap is a conditioning guard for iterative
 * solvers).
 */
struct MaxwellRelaxationOptions {
  /** @brief @f$\beta@f$ of the physical phase. The default 3 resolves
   * the plateau — the safe choice at @f$N^2 < 0@f$, where larger
   * values coarsen the plateau and degrade the returned band-level
   * answer (measured on the fc model: quality falls monotonically
   * from beta 3 to 100). On @f$N^2 \ge 0@f$ models 10–30 is
   * typically ~3x cheaper and converges with no escalation at all;
   * ~100 overshoots (the per-step shear starts too small for the
   * preconditioner). */
  mfem::real_t dt_over_tau = 3.0;
  mfem::real_t tol = 1e-6;  ///< relative solid-increment convergence stop
                            ///< (well below mesh error; tighten per need)
  mfem::real_t stag_ratio = 0.9;  ///< stagnation: delta > ratio * previous
  int min_steps = 4;    ///< steps before stagnation may fire
  int max_steps = 200;  ///< hard cap on relaxation steps
  mfem::real_t escalate = 10.0;  ///< beta multiplier per post-stagnation step
  mfem::real_t beta_max = 1e8;   ///< beta cap (per-step shear floor)
  /** @brief Escalation economy: once stagnated, a step whose linear
   * solve costs more than iter_budget times the first step's
   * iterations stops the escalation there (the best state is
   * returned); 0 disables. */
  mfem::real_t iter_budget = 20.0;
  /** @brief Inexact stepping: each step's linear solve runs at
   * relative tolerance inexact * (the previous solid increment),
   * clamped to [the problem's RelTol(), inexact_max] — a fixed-point
   * iteration is self-correcting, so solver digits beyond the next
   * increment are wasted. The returned state is always polished by
   * one full-tolerance solve, so the endpoint accuracy is the
   * problem's RelTol() either way. 0 runs every step at full
   * tolerance (the reproducible-path mode). */
  mfem::real_t inexact = 0.1;
  mfem::real_t inexact_max = 1e-3;  ///< loosest per-step tolerance
  /** @brief Anderson-mixing depth on the memory-displacement
   * fixed-point map (0: plain backward Euler). Mixing accelerates the
   * configurational cascade at the PHYSICAL beta — on a linear map it
   * behaves like GMRES on the fixed-point system, so it can converge
   * growing (Rayleigh–Taylor) content too — without driving the
   * per-step shear toward the conditioning floor. The window restarts
   * at every operator (beta) change. Measured at depth 4: about 40 %
   * fewer steps; wall time -10-35 % in serial 2-D and on the 3-D ball
   * (347 vs 539 iterations at the default beta), but +70 % on a small
   * parallel 2-D case (the mixed updates degrade warm starts and
   * tighten the inexact tolerances sooner). Problem-dependent, so
   * opt-in. Destroys the physical-time reading of the
   * trajectory, so plateau_mode ignores it and steps plainly. */
  int anderson = 0;
  bool plateau_mode = false;     ///< stop at the physical plateau instead
  /** @brief Frozen preconditioner: with prec_eps > 0 the displacement
   * preconditioner is built once on the operator at
   * @f$\epsilon = @f$ prec_eps (the fluid made moderately solid) and
   * held for the whole continuation. The solid-everywhere spectrum
   * bound is uniform in the operator's @f$\epsilon@f$, so the
   * small-@f$\epsilon@f$ endgame solves are expected to run near the
   * moderate-@f$\epsilon@f$ rate instead of degrading until the
   * iteration-spike heuristic rebuilds on the current — ever worse
   * conditioned — operator. 0 keeps the spike-heuristic reuse
   * (SetPreconditionerReuse). */
  mfem::real_t prec_eps = 0.0;
};

/**
 * @brief A fluid region of a self-gravitating body: a set of parent-mesh
 * attributes carrying no displacement unknown, its density, and its
 * interfaces with the solid. Consumed by
 * LinearQuasiStaticMixedSelfGravitatingProblem (the full treatment ladder
 * below) and by LinearQuasiStaticReferentialSelfGravitatingProblem
 * (Treatment::Full only).
 *
 * - @p attributes: the parent-mesh attributes of the fluid (not part of the
 *   displacement SubMesh).
 * - @p density: @f$\rho_F@f$, evaluated on the parent's fluid elements (for
 *   the background potential and, through the fallback below, for
 *   @f$\rho'_F@f$) and, unless @p interface_density is given, on the
 *   *SubMesh's boundary elements* of the interfaces: a coefficient of
 *   position (FunctionCoefficient) serves both; a coefficient keyed by
 *   domain attribute or a GridFunctionCoefficient on the parent does not.
 * - @p density_gradient: @f$\rho'_F = d\rho/d\Phi_0 = g^{-1}\partial_r\rho@f$
 *   on the fluid elements (BarotropicDensityGradientCoefficient, or an
 *   analytic form for radial models). When null it follows from
 *   @p stratification and @p bulk_modulus where both are given
 *   (DeclaredDensityGradientCoefficient), and is otherwise computed from
 *   the element-wise L2 projection of @p density and the discrete
 *   @f$\nabla\Phi_0@f$.
 * - @p interface_marker: the SubMesh boundary attributes of the fluid's
 *   interfaces with the solid (sized to the SubMesh's bdr_attributes.Max()).
 *   Nothing distinguishes a fluid below the solid from a fluid above: the
 *   sign of @f$\mathbf{m}\cdot\nabla\Phi_0@f$ does that.
 * - @p interface_density: @f$\rho_F@f$ on those boundary elements; default
 *   @p density.
 * - @p interface_potential_coupling: when false, the interface potential
 *   coupling is dropped — both halves, so the operator stays symmetric —
 *   and the fluid presses on the solid through the buoyancy term alone
 *   (a "Winkler foundation").
 * - @p treatment: a named rung of the CMB-approximation ladder
 *   (the benchmark option `-cmb` is this enum). A
 *   non-Full treatment owns its degradations: it refuses a user-supplied
 *   @p density_gradient, UniformCore and Winkler refuse a user-supplied
 *   @p interface_density and require @p uniform_density > 0, and
 *   @p interface_potential_coupling must be left true (Winkler drops it
 *   itself). The expert fields above remain available under Full for
 *   custom configurations. A solid region enclosed by the fluid (an
 *   inner core) may be left out of the displacement SubMesh and its
 *   attributes listed in @p attributes under a non-Full treatment — the
 *   literature's condition, which models nothing below the CMB: the
 *   treatment zeroes @f$\rho'_F@f$ over it, its background density still
 *   sources @f$\Phi_0@f$ (an attribute in neither the SubMesh nor a
 *   FluidRegion contributes no mass), and its interfaces, interior to
 *   the unmeshed region, assemble nothing. Do not fold under Full: the
 *   barotropic fallback would compute @f$\rho'_F@f$ over the solid, and
 *   no check catches it (the class cannot know which attributes are
 *   solid).
 * - @p uniform_density: the constant interface density of UniformCore and
 *   Winkler; the literature's choice is the fluid-side density at the
 *   region's outermost interface (the core-top density for a core).
 * - @p bulk_modulus: @f$\kappa@f$ on the parent's fluid elements, needed
 *   only by the level border (SetLevelBorder()), which is the one place
 *   the closure consults the fluid's compressibility. Evaluated like
 *   @p density, on the parent mesh.
 * - @p stratification: the excess of the Bullen parameter over one,
 *   @f$-\kappa\rho'_F/\rho^2 - 1@f$, on the parent's fluid elements:
 *   zero where the fluid is neutrally stratified, positive where it is
 *   stably stratified. With @p bulk_modulus it gives the density
 *   gradient where @p density_gradient is null, and the profile border
 *   (SetProfileBorder()) divides the region into neutral and stratified
 *   layers by it. When null the profile border computes it from
 *   @p density_gradient and @p bulk_modulus; a density gradient taken
 *   numerically from fields on the mesh carries errors of the size of
 *   the discretisation, which a model that is neutral, or nearly so,
 *   does not survive, so such a model should supply this.
 */
struct FluidRegion {
  /** @brief The CMB-approximation ladder: each rung degrades the full
   * Dahlen treatment (F1)+(F2)+(F3) one step further towards the
   * unmeshed-core boundary condition of the GIA literature. */
  enum class Treatment {
    Full,         ///< (F1)+(F2)+(F3) with the model's own densities.
    NoMass,       ///< (F1) dropped: the fluid's Eulerian density
                  ///< perturbation is removed (density_gradient zero).
    UniformCore,  ///< As NoMass, and the interface density replaced by
                  ///< the constant uniform_density on every interface:
                  ///< the standard unmeshed-core CMB condition.
    Winkler       ///< As UniformCore, and the interface potential
                  ///< coupling dropped (both halves): buoyancy only.
  };

  /// The region's domain attributes. One fluid is one region: layers
  /// of a model that adjoin with no jump of the density (a fluid cut
  /// where its stratification changes) belong together here, their
  /// ends declared to a border as its layers' ends. Given as regions
  /// of their own, each is closed by a border of its own and nothing
  /// holds the pressure continuous where they meet: the response of
  /// degree 0 is then wrong by several per cent.
  mfem::Array<int> attributes;
  mfem::Coefficient* density = nullptr;
  mfem::Coefficient* density_gradient = nullptr;
  mfem::Array<int> interface_marker;
  mfem::Coefficient* interface_density = nullptr;
  bool interface_potential_coupling = true;
  Treatment treatment = Treatment::Full;
  mfem::real_t uniform_density = 0.0;
  mfem::Coefficient* bulk_modulus = nullptr;
  mfem::Coefficient* stratification = nullptr;
};

/** @brief The gauge penalty's form: Deviatoric (a fluid: dev-dev
 * shear) or Harmonic (a vacuum-extension field: full-gradient
 * @f$\epsilon\mu_g\nabla u:\nabla v@f$). */
enum class GaugePenalty { Deviatoric, Harmonic };

/** @brief Options of the gauge-penalty fluid treatment (see
 * LinearQuasiStaticProblemBase::SetFluid). */
struct GaugePenaltyOptions {
  mfem::real_t epsilon = 1e-2;  ///< penalty factor
  int refinements = 2;          ///< Tikhonov refinements per Solve()
  GaugePenalty form = GaugePenalty::Deviatoric;
};

/**
 * @brief The deviatoric fluid operator @f$\epsilon\mu Q@f$ — the one
 * engine under both fluid treatments and the vacuum-extension
 * regularisation. One assembled matrix, two readings: the
 * relabelling-gauge penalty of the gauge treatment,
 * and the per-step effective shear
 * @f$\gamma\hat Q@f$ of the Maxwell step at
 * @f$\epsilon = 1/(1+\beta)@f$.
 *
 * Owns the attribute marker, the scaled coefficients, the penalty
 * integrator (borrowed, not owned, by the problem's combined solver
 * form), the assembled @f$\epsilon\mu Q@f$ and the
 * unit-@f$\epsilon@f$ cache that turns an epsilon-only change into a
 * scaled sparse copy (Rescale) instead of a finite element assembly.
 * The problem class owns what sits on top: the composition
 * @f$A + \epsilon\mu Q@f$, the solvers, and the two drivers (the
 * Tikhonov refinement loop and the Maxwell relaxation).
 */
class FluidRegionOperator {
 public:
  /** @brief Configure for the marked element attributes (sized to
   * attributes.Max(); copied): the penalty integrator at scale
   * epsilon * mu, assembled covariantly through @p map for the
   * Deviatoric form when one is given (a non-identity map is refused
   * for Harmonic — gauge data is shared, not mapped). Replaces any
   * previous configuration; nothing is assembled yet. @p mu is not
   * owned and must outlive the operator. */
  void Configure(mfem::FiniteElementSpace& fes,
                 const mfem::Array<int>& marker, mfem::Coefficient& mu,
                 mfem::real_t epsilon, GaugePenalty form,
                 Diffeomorphism* map);
  void Clear();
  bool Active() const { return integ_ != nullptr; }

  /** @brief Change the scale (the coefficient value only; the caller
   * chooses Assemble or Rescale). */
  void SetEpsilon(mfem::real_t epsilon);
  /** @brief The current scale (0 when inactive). */
  mfem::real_t Epsilon() const;
  bool HasUnitCache() const { return unit_.Ptr() != nullptr; }

  /** @brief Fresh finite element assembly of @f$\epsilon\mu Q@f$ at
   * the current epsilon (unconstrained: the drivers zero essential
   * rows of their residuals instead), refreshing the unit cache. */
  void Assemble(mfem::FiniteElementSpace& fes);
  /** @brief Rebuild @f$\epsilon\mu Q@f$ from the unit cache by a
   * scaled sparse copy — the epsilon-only fast path. */
  void Rescale();

  /** @brief The assembled @f$\epsilon\mu Q@f$ on true dofs. */
  const mfem::OperatorHandle& Q() const { return Q_; }
  /** @brief The penalty integrator, for the problem's combined
   * solver form to borrow (the borrower owns nothing). */
  mfem::BilinearFormIntegrator* Integrator() { return integ_; }
  const mfem::Array<int>& Marker() const { return marker_; }
  /** @brief Non-const access for borrowers that store a marker
   * reference (mfem's AddDomainIntegrator); the marker lives as long
   * as the configuration. */
  mfem::Array<int>& Marker() { return marker_; }

  /** @brief @f$r = \epsilon\mu Q\,x@f$ (r sized by the caller). */
  void ApplyQ(const mfem::Vector& x, mfem::Vector& r) const;

 private:
  mfem::Array<int> marker_;
  std::unique_ptr<mfem::ConstantCoefficient> eps_;
  std::unique_ptr<mfem::ProductCoefficient> mu_eps_;
  // The mapped Deviatoric penalty's pulled-back tensor (lambda = -2mu/d).
  std::unique_ptr<mfem::Coefficient> lambda_eps_;
  std::unique_ptr<mfem::MatrixCoefficient> Cdev_;
  std::unique_ptr<mfem::BilinearForm> integrators_;  ///< owns integ_
  mfem::BilinearFormIntegrator* integ_ = nullptr;
  std::unique_ptr<mfem::BilinearForm> q_form_;
  mfem::OperatorHandle Q_, unit_;
  bool parallel_ = false;
};

/**
 * @brief Diagnostics of the last Maxwell relaxation solve.
 *
 * @c stop: "converged" (solid increment below tolerance), "stagnation"
 * (plateau_mode stop at the physical plateau), "solver_floor" (the
 * escalation hit the iterative solver's conditioning floor),
 * "beta_max" (the escalation stalled at its beta cap) or "max_steps".
 * On the last three the returned state is the BEST one seen — the
 * lowest solid increment, restored by one warm re-solve when the
 * escalation had overshot it — and @c delta_returned is its increment;
 * on "solver_floor"/"beta_max" that is typically the physical plateau,
 * the honest answer when the continuation cannot be completed.
 */
struct MaxwellRelaxationReport {
  int steps = 0;      ///< relaxation steps taken
  int operators = 0;  ///< distinct per-step operators (beta changes)
  int stag_step = -1;  ///< step where stagnation fired (-1: never)
  const char* stop = "none";
  mfem::real_t delta_returned = -1.0;  ///< increment of the state returned
                                       ///< (before the final polish solve)
  std::vector<mfem::real_t> t_over_tau;   ///< physical time per step
  std::vector<mfem::real_t> delta_solid;  ///< relative solid increment
  std::vector<long> iterations;  ///< linear-solver iterations per step
};

/**
 * @brief Capability interface of problems carrying a gravitational
 * potential block: superpose a dual load on the potential rows — the
 * AddForce() analogue, with the same protocol (call after
 * AssembleForce(t), which clears the increments; accumulates; the
 * problem applies its compatibility treatment internally). The dual is
 * in the L-vector layout of PotentialForceSpace(), i.e. a LinearForm on
 * that space before any parallel assembly. The adjoint machinery
 * (adjoint.hpp) discovers the slot by this interface for
 * @f$D_\phi J@f$ observation terms; forward code may use it for any
 * superposed potential-row dual.
 */
class PotentialForceSlot {
 public:
  virtual ~PotentialForceSlot() = default;
  virtual void AddPotentialForce(const mfem::Vector& f) = 0;
  /** @brief The space whose L-vector layout AddPotentialForce() takes. */
  virtual mfem::FiniteElementSpace& PotentialForceSpace() = 0;
};

/**
 * @brief Capability interface of problems whose bordered solve carries
 * the uniform potential term and/or the angular-velocity components as
 * border unknowns: superpose data on the corresponding border ROWS of
 * the right-hand side — the duals of those solution components, with
 * the AddForce() protocol (call after AssembleForce(t), which clears
 * the increments; accumulates). The bordered system is symmetric, so
 * an observation functional touching the uniform term or omega loads
 * exactly these rows in its adjoint (adjoint.hpp uses this for
 * sea-level observations, whose functional reads both).
 */
class BorderForceSlot {
 public:
  virtual ~BorderForceSlot() = default;
  /** @param uniform_row Datum on the uniform-term (mass) row; ignored
   * as zero when the water border is off.
   * @param omega_rows Data on the angular-velocity rows (sized to the
   * rotation border's width), or null. */
  virtual void AddBorderForce(mfem::real_t uniform_row,
                              const mfem::Vector* omega_rows) = 0;
};

/**
 * @brief Abstract interface for linear quasi-static problems.
 *
 * Per evaluation time @f$t@f$ the protocol is
 * @code
 *   AssembleForce(t);        // all time-dependent data to t; external loads;
 *                            // increments cleared
 *   AddForce(f); ...         // superpose dual vectors on the displacement
 *   Solve();                 // displacement <- K^{-1}(external + increments)
 * @endcode
 *
 * - AssembleForce(t) is called at every stage of a time integrator, with
 *   possibly non-monotone t; it must be cheap and idempotent at fixed t.
 * - AddForce(f) takes the vdof (L-vector) layout of DisplacementSpace(),
 *   i.e. the layout of a LinearForm on that space before FormLinearSystem.
 *   In parallel the problem applies the prolongation transpose inside
 *   Solve(); callers never handle true dofs. AddForce accumulates.
 * - Solve() may be internally iterative or nonlinear, but is a black box to
 *   callers; linearity in the *forces* is part of the contract. It returns
 *   false if the linear solver did not converge.
 * - Problems carrying more unknowns than the displacement (a gravitational
 *   potential, say) keep them internal: the interface only ever refers to
 *   the displacement. There is one displacement field; several solid
 *   regions share it on a (possibly disconnected) SubMesh, and regional
 *   material differences are the rheology's business.
 *
 * Implicit and exponential-trapezoid viscoelastic stepping eliminate the
 * internal variables and need the stiffness reassembled with the
 * *effective* modulus @f$C_\infty + \sum_k \beta_k C_k@f$, with pointwise
 * relaxation weights @f$\beta_k@f$ (see ElasticStiffness); problems that
 * can do so advertise it through SupportsRelaxationWeights().
 */
class LinearQuasiStaticProblem {
 public:
  virtual ~LinearQuasiStaticProblem() = default;

  /** @brief The (vector) displacement space. */
  virtual mfem::FiniteElementSpace& DisplacementSpace() = 0;

  /** @brief Read-only access to the displacement. */
  virtual const mfem::GridFunction& Displacement() const = 0;

  /** @brief The rheology the operator was assembled with. */
  virtual const Calidore::Rheology& Rheology() const = 0;

  /** @brief Bring all time-dependent data to time @p t and reset forcing. */
  virtual void AssembleForce(mfem::real_t t) = 0;

  /** @brief Superpose a dual vector (LinearForm layout) on the displacement. */
  virtual void AddForce(const mfem::Vector& f) = 0;

  /** @brief Solve for the displacement(s); false on solver failure. */
  virtual bool Solve() = 0;

  /** @brief Whether SetRelaxationWeights() is available. */
  virtual bool SupportsRelaxationWeights() const { return false; }

  /** @brief The one quadrature rule of an assembled stiffness put on a
   * named rule (LinearQuasiStaticProblemBase::SetStiffnessQuadrature()),
   * for the forms that must be on the stiffness's rule to be its
   * derivative; null when the stiffness is on the integrators' own
   * rules, or held with no matrix. */
  virtual const mfem::IntegrationRule* StiffnessRule() const {
    return nullptr;
  }

  /**
   * @brief Reassemble the stiffness with @f$C_\infty + \sum_k
   * \beta_k C_k@f$, one weight coefficient per branch of the rheology
   * (typically nodal fields on the internal-variable mesh). The problem
   * must invalidate its solver setup and reassemble on every call (the same
   * coefficient objects may carry new values). The coefficients must stay
   * alive while the problem may use them: until the next call to
   * SetRelaxationWeights(), and RestoreRelaxationWeights() re-engages the
   * same objects.
   */
  virtual void SetRelaxationWeights(
      const std::vector<mfem::Coefficient*>& /*beta*/) {
    MFEM_ABORT("relaxation weights not supported by this problem");
  }

  /** @brief Restore the unrelaxed modulus @f$C_U@f$. */
  virtual void ClearRelaxationWeights() {}

  /**
   * @brief Re-engage the weight set of the last SetRelaxationWeights()
   * call, PROMISING ITS VALUES UNCHANGED since then — the caller's
   * assertion, which lets the problem restore a cached assembled
   * operator (matrix, preconditioner, operator version) instead of
   * reassembling. Returns false when no such cached state is held (the
   * caller then falls back to SetRelaxationWeights()); true when the
   * weights are engaged, restored or already active.
   */
  virtual bool RestoreRelaxationWeights() { return false; }

  /** @brief Register output fields with a DataCollection. */
  virtual void RegisterFields(mfem::DataCollection& dc) = 0;
};

/**
 * @brief Base class implementing the interface on a serial or parallel
 * displacement space.
 *
 * The stiffness integrators come from the rheology's ElasticStiffness
 * (two split mfem::ElasticityIntegrators for the isotropic body, one
 * ElasticTensorIntegrator for an anisotropic one), assembled with the
 * unrelaxed modulus or, after SetRelaxationWeights(), the effective one.
 * The operator is (re)assembled lazily in Solve() whenever it is out of
 * date.
 *
 * Serial and parallel are handled in one class: the space decides. Forms,
 * grid function and system matrix are created through their parallel
 * variants when the space is a ParFiniteElementSpace.
 *
 * A derived class:
 *  1. adds loads to ExternalLoad() (and registers time-dependent
 *     coefficients with RegisterTimeDependent) in its constructor;
 *  2. optionally calls SetEssentialBoundary() and overrides
 *     UpdateBoundaryValues();
 *  3. optionally adds further integrators to StiffnessIntegrators();
 *  4. optionally overrides SetupSolver()/SolveLinearSystem() (the defaults
 *     are preconditioned CG with Gauss-Seidel or BoomerAMG).
 */
class LinearQuasiStaticProblemBase : public LinearQuasiStaticProblem {
 public:
  /**
   * @param fes Displacement space (vdim = space dimension); serial or
   * parallel; not owned.
   * @param rheology The material; not owned, must outlive the problem.
   */
  LinearQuasiStaticProblemBase(mfem::FiniteElementSpace* fes,
                               const Calidore::Rheology& rheology);

  mfem::FiniteElementSpace& DisplacementSpace() override { return *fes_; }
  const mfem::GridFunction& Displacement() const override { return *u_; }
  const Calidore::Rheology& Rheology() const override {
    return *rheology_;
  }

  void AssembleForce(mfem::real_t t) override;
  void AddForce(const mfem::Vector& f) override;
  bool Solve() override;

  bool SupportsRelaxationWeights() const override { return true; }
  void SetRelaxationWeights(
      const std::vector<mfem::Coefficient*>& beta) override;
  void ClearRelaxationWeights() override;
  bool RestoreRelaxationWeights() override;

  void RegisterFields(mfem::DataCollection& dc) override;

  /** @brief True if the displacement space is a ParFiniteElementSpace. */
  bool IsParallel() const;

  /** @brief Time of the most recent AssembleForce(). */
  mfem::real_t Time() const { return t_; }

  /** @brief The external load; add integrators here (before the first
   * AssembleForce). */
  mfem::LinearForm& ExternalLoad() { return *b_; }

  /** @brief Integrators of the stiffness; add further ones here (before the
   * first Solve). The rheology's integrators are already present. */
  mfem::BilinearForm& StiffnessIntegrators() { return *integrators_; }

  /** @brief The rheology's stiffness object of this problem (its relaxation
   * state). */
  const ElasticStiffness& Stiffness() const { return *stiffness_; }

  /** @brief Register a coefficient whose SetTime() AssembleForce() calls. */
  void RegisterTimeDependent(mfem::Coefficient& c) { td_coefs_.push_back(&c); }
  void RegisterTimeDependent(mfem::VectorCoefficient& c) {
    td_vcoefs_.push_back(&c);
  }

  // --- fluid regions --------------------------------------------------------
  //
  // Neither treatment here is the route to a fluid region now: that is
  // the region eliminated with its border (profile_border.hpp), or in
  // the referential class the fluid by its pressure profile. These two
  // are kept for comparison.
  //
  // One engine, two treatments. Both treatments of an inviscid fluid
  // region run on the same deviatoric fluid operator eps mu Q (the
  // rheology supplies the fluid's bulk modulus; the shear term below
  // is artificial), read two ways:
  //   - MAXWELL RELAXATION (SetFluid with MaxwellRelaxationOptions,
  //     the call's default): eps mu Q is the per-step
  //     effective shear of an artificial Maxwell solid, and Solve()
  //     relaxes the Heaviside-loaded system to the secular static
  //     response. Honest at any stratification, any geometry, any
  //     number of fluid regions.
  //   - GAUGE PENALTY (SetFluid with GaugePenaltyOptions): eps mu Q is
  //     a relabelling-gauge fixing term, removed by iterated Tikhonov
  //     refinement. The cheaper specialist for
  //     neutral or near-neutral models with a validated epsilon
  //     window; also the Maxwell treatment's own per-step engine (the
  //     refinement iteration is exactly the beta -> infinity limit of
  //     the Maxwell step).

  /** @brief Alias of the namespace-scope penalty form. */
  using GaugePenalty = Calidore::GaugePenalty;

  /** @brief Alias of the namespace-scope penalty options. */
  using GaugePenaltyOptions = Calidore::GaugePenaltyOptions;

  /**
   * @brief Declare the marked element attributes an inviscid fluid
   * region, treated by MAXWELL RELAXATION, the default of the two
   * treatments here (neither is the route to a fluid region now: see
   * the note above). The rheology supplies the fluid's physical stiffness (its
   * bulk modulus, with zero shear); this call makes the fluid an
   * artificial Maxwell solid and Solve() the SECULAR relaxation: the
   * load is applied as a Heaviside step and the quasi-static Maxwell
   * system is stepped by backward Euler until the SOLID region stops
   * moving — the secular static response, computed with nothing but
   * welded elastic solves (honest at any stratification, on any
   * geometry, for any number of fluid regions).
   *
   * The problem is linear, so the Maxwell internal variable is the
   * deviatoric fluid strain of a memory displacement @f$w@f$, and one
   * backward Euler step is
   * @f[
   *   (A + \gamma\hat Q)\,u_{n+1} = f + \gamma\hat Q\,w_n, \qquad
   *   w_{n+1} = (w_n + \beta u_{n+1})/(1+\beta),
   * @f]
   * with @f$\beta = \Delta t/\tau@f$, @f$\gamma = \mu_c/(1+\beta)@f$
   * and @f$\hat Q@f$ the unit-shear deviatoric fluid stiffness. The
   * fixed point is the @f$A@f$-solution — independent of @f$\mu_c@f$,
   * @f$\tau@f$ and the schedule — and the per-step operator is the
   * engine's @f$A + \epsilon\mu_c Q@f$ at @f$\epsilon = 1/(1+\beta)@f$
   * (the gauge treatment's refinement iteration is exactly the
   * @f$\beta \to \infty@f$ case; GaugeRefine()). The stepper runs the
   * physical @f$\beta@f$ until the solid increment stagnates (the
   * configurational cascade, and at @f$N^2 < 0@f$ Rayleigh–Taylor
   * growth), then escalates @f$\beta@f$ geometrically — backward
   * Euler is L-stable, so growing modes are damped: regulariser
   * continuation toward the static welded solve — guarded by the
   * best-state checkpoint and the increment-validated inexact solves
   * (MaxwellRelaxationOptions). The stopping metric is the SOLID
   * displacement increment only: the fluid displacement does not
   * converge at @f$N^2 \ne 0@f$ and must not be monitored.
   * Diagnostics in MaxwellReport(); Solve() returns false if a step's
   * linear solve failed with no fallback state.
   *
   * Replaces any previous fluid treatment. Incompatible with
   * SetGaugePreconditionerOnly(). Essential boundary conditions must
   * not touch the marked attributes.
   *
   * @param fluid_marker Element attributes of the fluid regions
   * (sized to attributes.Max(); copied).
   * @param mu_scale Artificial fluid shear scale @f$\mu_c@f$ (a
   * natural choice is a neighbouring solid's shear modulus or the
   * fluid's bulk modulus; the limit is exactly independent of it);
   * not owned, must outlive the problem.
   * @param opts Schedule and stopping options.
   * @param map Optional mapping for the covariant deviatoric form
   * (see the penalty overload); not owned. Derived classes may
   * default it (ConfigureFluidOperator).
   */
  void SetFluid(const mfem::Array<int>& fluid_marker,
                mfem::Coefficient& mu_scale,
                const MaxwellRelaxationOptions& opts = {},
                Diffeomorphism* map = nullptr);

  /**
   * @brief As above, but treated by the GAUGE PENALTY: the engine's
   * term is read as the gauge-fixing shear penalty
   * @f$\epsilon\,2\mu_g\,\mathrm{dev}\,\varepsilon(u):\mathrm{dev}\,
   * \varepsilon(u')@f$ of the relabelling formulation, on the *solver*
   * operator only, and Solve() removes the @f$O(\epsilon)@f$ bias from
   * the observables by iterated Tikhonov refinement (GaugeRefine()). The specialist treatment for neutral or
   * near-neutral models with a validated epsilon window; the physical
   * operator (SystemMatrix()) is unchanged, and the fluid displacement
   * is gauge (the solid displacement and fields derived from
   * @f$\mathrm{div}(\rho u)@f$ or interface normal displacements are
   * the observables).
   *
   * With @p map non-null (the identity included) the Deviatoric form
   * is assembled covariantly, as ElasticTensorIntegrator(C, map) with
   * @f$C@f$ the isotropic tensor of @f$\lambda = -2\epsilon\mu_g/d@f$,
   * @f$\mu = \epsilon\mu_g@f$ pulled back through the map, so that a
   * relabelled problem's penalty is the exact pull-back of the
   * unmapped one. The Harmonic form is vacuum-extension gauge data,
   * shared rather than mapped, and refuses a non-identity map.
   * Essential boundary conditions must not touch the marked
   * attributes.
   */
  void SetFluid(const mfem::Array<int>& fluid_marker,
                mfem::Coefficient& mu_scale,
                const GaugePenaltyOptions& opts,
                Diffeomorphism* map = nullptr);

  /** @brief Remove the fluid treatment and its engine. */
  void ClearFluid();

  bool HasMaxwellFluid() const {
    return fluid_treatment_ == FluidTreatment::Maxwell;
  }

  /** @brief Diagnostics of the last Maxwell relaxation Solve(). */
  const MaxwellRelaxationReport& MaxwellReport() const {
    return maxwell_report_;
  }

  bool HasGaugedFluid() const { return fluid_op_.Active(); }

  /** @brief Change @f$\epsilon@f$ (marks the operator stale). */
  void SetGaugeEpsilon(mfem::real_t epsilon);
  mfem::real_t GaugeEpsilon() const;

  /** @brief The solid-everywhere preconditioner mode: the Krylov operator becomes the CLEAN
   * @f$A@f$ — no penalty in the operator — while the preconditioner is
   * built on @f$A + \epsilon_{\mathrm{prec}} Q@f$ with
   * @f$\epsilon_{\mathrm{prec}}@f$ of order one (the model made solid
   * everywhere). The gauge refinements are disabled: there is no
   * @f$O(\epsilon)@f$ bias to remove, and the regularisation moves into
   * the STOPPING RULE — MINRES ignores the exact gauge kernel (zero
   * right-hand side under an SPD preconditioner), but the near-gauge
   * modes keep eigenvalue @f$\lambda \sim h^p@f$, so the residual is
   * expected to plateau at the near-kernel content of the load and
   * drift semi-convergently beyond it; run at a matched tolerance.
   * Call after SetFluid(GaugePenaltyOptions); supported by the block-MINRES paths
   * only. (The slipping class overrides it: there the fluid gauge is
   * SetFluidGauge(), the AL constraint penalty stays in the operator,
   * and the per-sweep Tikhonov term is dropped.) */
  virtual void SetGaugePreconditionerOnly(mfem::real_t eps_prec);
  bool GaugePreconditionerOnly() const { return gauge_prec_only_; }

  /**
   * @brief Route Solve() through the pressure-split @f$(u, p)@f$
   * reformulation of the solid, @f$p = \kappa\,\mathrm{div}\,u@f$: MINRES
   * on the symmetric block system
   * @f[ \begin{pmatrix} A_\mu & B^T \\ B & -M_{1/\kappa} \end{pmatrix}
   *     \begin{pmatrix} u \\ p \end{pmatrix} =
   *     \begin{pmatrix} f \\ 0 \end{pmatrix}, @f]
   * with @f$A_\mu@f$ the deviatoric stiffness @f$2\mu\,\mathrm{dev}\,
   * \varepsilon : \mathrm{dev}\,\varepsilon@f$, @f$B@f$ the divergence
   * coupling onto a continuous pressure space one order below the
   * displacement (Taylor–Hood), and @f$M_{1/\kappa}@f$ the pressure mass
   * weighted by @f$1/\kappa@f$; preconditioned block-diagonally by the
   * house AMG on the full-gradient operator @f$2\mu\,\varepsilon :
   * \varepsilon@f$ and the diagonal of the pressure mass weighted by
   * @f$1/\kappa + 1/(2\mu)@f$. The point: the AMG never sees
   * @f$\kappa@f$, so the regimes that degrade the primal preconditioner —
   * near incompressibility, and effective shear moduli collapsed by
   * @f$\Delta t \gg \tau@f$ viscosity contrasts — move into the Schur
   * block, where a weighted mass matrix absorbs them.
   *
   * Scope: the clamped solid and the free (traction) solid, whose rigid
   * modes are projected out of the displacement block (they are
   * divergence-free, so the pressure rows never see them) — requires an
   * isotropic(-split) rheology, displacement order >= 2 and no fluid
   * treatment; classes with gravity blocks or interface constraints
   * refuse. The modulus-flavour cache is bypassed: every weight switch
   * reassembles the blocks. Note the discrete solution is the Taylor–Hood
   * one, which differs from the primal discretisation at
   * discretisation-error level (and is free of volumetric locking); with
   * a continuous pressure that error is first order at material
   * interfaces, where the shear modulus jumps — SetPressureSplitPerRegion()
   * removes it.
   *
   * @param theta Which part of the volumetric term the pressure carries:
   * @f$p = \lambda_p\,\mathrm{div}\,u@f$ with
   * @f$\lambda_p = \kappa - \theta\,2\mu/d@f$ (floored at
   * @f$10^{-3}\kappa@f$), the displacement block keeping the rest,
   * @f$2\mu\,\varepsilon:\varepsilon + (\lambda - \lambda_p)\,
   * \mathrm{div}\,\mathrm{div}@f$. 0 (the default) is the kappa split
   * above (deviatoric block, p the mean stress); 1 is the Herrmann split
   * (block @f$2\mu\,\varepsilon:\varepsilon@f$, the operator the AMG is
   * built on; p = lambda div u). The displacement is the same for every
   * theta (an exact reformulation); only Pressure()'s meaning changes.
   */
  void SetPressureSplitSolver(mfem::real_t theta = 0.0);

  /** @brief Experimental pressure-split Schur-block options: a Chebyshev
   * smoother of order @p chebyshev_order on the weighted pressure mass
   * (0: Jacobi, the default), and a factor @p scale on the Schur weight
   * (MINRES is not invariant to the relative scaling of the blocks).
   * Takes effect at the next assembly. */
  /** @brief A continuous pressure within each material region (element
   * attribute), discontinuous across regions: Taylor-Hood per region, so
   * the pressure jump at material interfaces is represented exactly
   * instead of smeared. Parallel builds only. Call before
   * SetPressureSplitSolver(). */
  void SetPressureSplitPerRegion(bool on = true) { psplit_per_region_ = on; }

  /** @brief Experimental: add a coarse correction to the Schur block of
   * the pressure-split preconditioner, spanned by the constant pressure
   * of each material region (element attribute), with the exact coarse
   * Schur complement Z^T (M_c + B A^{-1} B^T) Z (one displacement-block
   * solve per region and assembly). Targets the region-mean modes of
   * soft regions enclosed by stiff ones, which the weighted mass
   * misjudges by the shear contrast. Parallel builds only. */
  void SetPressureSplitCoarse(bool on = true) {
    psplit_coarse_ = on;
    MarkOperatorDirty();
  }

  void SetPressureSplitSchurOptions(int chebyshev_order, mfem::real_t scale,
                                    bool triangular = false) {
    psplit_cheb_order_ = chebyshev_order;
    psplit_schur_scale_ = scale;
    psplit_triangular_ = triangular;
    MarkOperatorDirty();
  }

  /** @brief Back to the primal displacement solve. */
  void ClearPressureSplitSolver();

  /**
   * @brief Where the displacement AMG of a class that adds terms to the
   * stiffness (the gravitating classes' gravity and fluid folds) is built.
   * On (the default): on the full operator the solver is handed, shifted
   * by @p shift_factor (default 100) times the free-body mass-shift scale
   * (MassShiftedMatrix). Off: on the rheology's stiffness alone.
   *
   * Measured (static solves,
   * stratified Earth model, mantle shear scaled by f = 1, 0.1, 0.01 into
   * the time-stepping regime): the full operator needs 3.9x fewer MINRES
   * iterations for the referential class at f = 0.01 (1028 -> 265) and
   * 1.2x fewer for the mixed one (246 -> 212); identical solutions. The
   * shift must cover the operator's negative directions (discrete rigid
   * rotations, O(h^2); coarse inner-core models need factor ~100) for an
   * SPD preconditioner under MINRES; SetBlockGMRES() drops the SPD need.
   * The factor is an empirical margin set on those models: eps ~ mu / L^2
   * at factor 100, the stiffness of the smoothest non-rigid mode, which is
   * of the order of the first-order gravity term rho g / L for Earth-like
   * bodies (rho g L / mu ~ 1); it is not a small perturbation and should
   * not be tuned down on a non-gravitating intuition. A load on which the
   * shifted preconditioner is not positive is caught by
   * SetWarmStartTolerance() and reported as a failed solve.
   */
  void SetPreconditionerFullOperator(bool on,
                                     mfem::real_t shift_factor = 100.0) {
    prec_full_operator_ = on;
    prec_full_shift_ = shift_factor;
    prec_stale_ = true;
    MarkOperatorDirty();
  }
  /**
   * @brief The displacement block's preconditioner as a p-multigrid
   * (PMultigridPreconditioner) on the matrix the default preconditioner
   * is built on, in place of the AMG (parallel) or the Gauss-Seidel
   * sweep (serial) on that matrix.
   *
   * In parallel the coarsest level has the AMG with the settings of the
   * default. Taken where the space's order is above
   * @p options.coarse_order; at or below it the default stands.
   * Measured on Love-number runs at orders 3 to 5, 16 ranks: a fifth to
   * a quarter off a solve, the iterations the same or fewer.
   */
  void SetPreconditionerPMultigrid(
      bool on, PMultigridPreconditioner::Options options = {}) {
    prec_pmg_ = on;
    prec_pmg_options_ = options;
    prec_stale_ = true;
    MarkOperatorDirty();
  }
  bool PreconditionerPMultigrid() const { return prec_pmg_; }
  /**
   * @brief Hold the stiffness operator with no matrix: the form applied
   * by partial assembly, preconditioned by a MatrixFreePMultigrid of the
   * elastic tensor form (with the mass shift of the default
   * preconditioner where the body is free). Off by default.
   *
   * For an isotropic rheology, or one of a single elastic tensor form,
   * on the whole body with no mapping, no essential dofs and no gauged
   * fluid; the classes that
   * add forms to the stiffness say which of theirs are taken
   * (MakeMatrixFreeStiffness()). The space's order must be above
   * @p options.coarse_order. What the forms' partial assembly needs of
   * the mesh and the device is the integrators' to say: with libCEED in
   * mfem and a device that uses it (`ceed-cpu`, ...), tetrahedra and
   * hexahedra.
   */
  void SetMatrixFree(bool on, MatrixFreePMultigrid::Options options = {}) {
    matrix_free_ = on;
    matrix_free_options_ = options;
    prec_stale_ = true;
    MarkOperatorDirty();
  }
  bool MatrixFree() const { return matrix_free_; }
  const MatrixFreePMultigrid::Options& MatrixFreeOptions() const {
    return matrix_free_options_;
  }

  /** @brief The excess of the stiffness's default rule (see
   * SetStiffnessQuadrature()). */
  static constexpr int kDefaultStiffnessExcess = 0;

  /**
   * @brief The quadrature rule of the assembled stiffness: for @p excess
   * not negative, the rule of order 2 p + @p excess of the mesh's element
   * geometry (p the displacement order; the rules of
   * MatrixFreePMultigrid::Options::quadrature_excess), on every element;
   * negative, the integrators' own rules, which follow each element's
   * transformation. The rheology's stiffness alone: the forms a derived
   * class adds keep their rules.
   *
   * The default, on a mesh of one element geometry, is the named rule of
   * excess kDefaultStiffnessExcess: order 2 p, exact for the stiffness
   * of a straight-sided element with moduli that vary linearly over it.
   * The integrators' own rule is of twice the order of the gradient
   * under the element's transformation, which on such an element is
   * 2 (p - 1) for a simplex, and on a curved one much more (order 10
   * for a hexahedron of order 2, 216 points to the named rule's 27). On
   * a mesh of several element geometries the default is the integrators'
   * own, and a named rule is refused.
   *
   * With a named rule a ViscoelasticOperator left to choose its internal
   * order holds the internal variables at the rule's points, on
   * simplices as on quadrilaterals and hexahedra, and its elimination of
   * them in a step is then exact (see its Collocation); an elastic
   * problem and a viscoelastic one made alike then have the same
   * stiffness. A stiffness held with no matrix takes its rule from
   * SetMatrixFree()'s options and ignores this.
   */
  void SetStiffnessQuadrature(int excess);
  int StiffnessQuadrature() const { return stiffness_excess_; }
  const mfem::IntegrationRule* StiffnessRule() const override {
    return matrix_free_ ? nullptr : stiffness_rule_;
  }

  /**
   * @brief SetRelaxationWeights() for a stiffness held with no matrix,
   * without making it again: @p beta as there, and with it the same
   * change as numbers at the stiffness's quadrature points (point, then
   * element, of the rule of MatrixFreeOptions().quadrature_excess),
   * @p shear_reduction = sum_k (1 - beta_k) mu_k, the amount by which
   * the weights lower the unrelaxed shear modulus there. The two moduli
   * in the operator's data at the points are rewritten from those of the
   * unrelaxed operator; the geometry, the gravity terms and the
   * preconditioner (within its reuse policy) stay. The caller answers
   * for the two descriptions agreeing; the coefficients are what a later
   * full assembly or a new preconditioner reads.
   *
   * Returns false, having done nothing, where this does not apply (the
   * stiffness assembled; a rheology that is not isotropic; a size that
   * is not the operator's): the caller then uses SetRelaxationWeights().
   * After it, ClearRelaxationWeights() restores the unrelaxed moduli in
   * place as well.
   */
  bool SetRelaxationWeightsAtPoints(const std::vector<mfem::Coefficient*>& beta,
                                    const mfem::Vector& shear_reduction);
  /** @brief Quadrature points of the stiffness held with no matrix
   * (after the operator is made; 0 otherwise, or where its tensor is
   * not isotropic). */
  int NumStiffnessPoints();
  /** @brief Times the two moduli were rewritten in place
   * (SetRelaxationWeightsAtPoints() and the clears after it). */
  int NumModuliRefreshes() const { return moduli_refreshes_; }
  /** @brief Flexible GMRES(200) instead of MINRES for the gravitating
   * classes' block solves (no SPD requirement on the preconditioner; the
   * tolerance is rel_tol on the true residual instead of MINRES's
   * preconditioner norm). Default: on for the referential class, off for
   * the mixed one (measured: on a
   * stratified model with mantle shear scaled into the time-stepping
   * regime, FGMRES cut the referential iterations by 15-20%, e.g. 265 ->
   * 227 at mu x 0.01; note the two stop on different norms, MINRES on the
   * preconditioned residual and FGMRES on the true one at rel_tol ||B||,
   * so the counts are not a like-for-like comparison). Memory: FGMRES
   * keeps up to 200 block vectors, ~1.3 GB in total at 787k unknowns. */
  void SetBlockGMRES(bool on = true) {
    block_gmres_ = on;
    MarkOperatorDirty();
  }

  /** @brief Whether Solve() runs the pressure-split route. */
  bool UsingPressureSplit() const { return pressure_split_; }

  /** @brief The pressure of the last pressure-split solve (null before
   * SetPressureSplitSolver()); on the internal pressure space. */
  const mfem::GridFunction* Pressure() const { return psplit_p_.get(); }

  /** @brief Stagnation (plateau) stop for the SetGaugePreconditionerOnly
   * mode: the block solve runs as warm-started restarts of @p chunk
   * iterations and stops when the residual of a chunk exceeds @p ratio
   * times the previous chunk's — the plateau at the load's near-kernel
   * content, which IS the intended stopping point (early stopping is
   * the regulariser there; iterating past it semi-converges). With the
   * stop active one tight relative tolerance serves every load: where
   * no plateau exists the tolerance fires, where one does the
   * stagnation fires first. */
  void SetGaugePlateauStop(mfem::real_t ratio = 0.5, int chunk = 25);

  void SetGaugeRefinements(int n) { gauge_refinements_ = n; }
  int GaugeRefinements() const { return gauge_refinements_; }

  /** @brief Diagnostic: the assembled gauge penalty eps Q applied to a
   * displacement true-dof vector (zero without a gauged fluid). */
  void ApplyGaugePenalty(const mfem::Vector& u_true, mfem::Vector& r);

  /** @brief Norms of the physical residual @f$\|\epsilon Q\,\delta\|@f$ at
   * the start of each refinement step of the last Solve(); their decay is
   * the observed contraction factor. */
  const std::vector<mfem::real_t>& GaugeResiduals() const {
    return gauge_residuals_;
  }

  /** @brief The regularised matrix @f$A + \epsilon Q@f$ the solver runs on
   * (assembling if needed); equals SystemMatrix() without a gauged fluid. */
  const mfem::OperatorHandle& RegularizedMatrix();

  /** @brief Relative tolerance of the linear solves: each stops at
   * rel_tol times the preconditioned norm of its right-hand side (see
   * SetWarmStartTolerance()). */
  void SetRelTol(mfem::real_t rel_tol) { rel_tol_ = rel_tol; }
  mfem::real_t RelTol() const { return rel_tol_; }

  /** @brief A counter every operator (re)assembly or gauge rescale
   * bumps: caches derived from the assembled operator (border columns,
   * unit responses) are valid exactly while it stands still. */
  int OperatorVersion() const { return operator_version_; }

  /** @brief Print level of the default CG solver (quiet by default); takes
   * effect at the next operator assembly. */
  void SetPrintLevel(mfem::IterativeSolver::PrintLevel level) {
    print_level_ = level;
  }

  /**
   * @brief Keep the preconditioner across reassemblies of the stiffness
   * (a change of relaxation weights, e.g. every step under a variable dt or
   * state-dependent relaxation times) as long as the solver's iteration
   * count stays within @p factor of its count when the preconditioner was
   * built; then rebuild it. @p factor <= 1 rebuilds at every assembly.
   * Default 2: the BoomerAMG setup, the dominant cost of an assembly, is
   * then paid only when the operator has drifted far. The matrix itself is
   * always the current one.
   */
  void SetPreconditionerReuse(mfem::real_t factor) { prec_reuse_ = factor; }
  mfem::real_t PreconditionerReuse() const { return prec_reuse_; }

  /** @brief Number of preconditioner setups so far. */
  int NumPreconditionerSetups() const { return prec_setups_; }

  /** @brief Number of operator assemblies so far. */
  int NumAssemblies() const { return assemblies_; }

  /** @brief Number of Solve() calls so far. */
  int NumSolves() const { return solves_; }

  /** @brief Outer solver iterations accumulated over all solves. */
  long TotalIterations() const { return total_its_; }

  /** @brief The current (eliminated) system matrix, assembling if needed. */
  const mfem::OperatorHandle& SystemMatrix();

 protected:
  /** @brief Impose essential conditions on the marked boundary attributes
   * (all components). */
  void SetEssentialBoundary(const mfem::Array<int>& ess_bdr);

  /** @brief Refresh Dirichlet values in the solution at time @p t; called by
   * AssembleForce(). Default: nothing. */
  virtual void UpdateBoundaryValues(mfem::real_t /*t*/) {}

  /** @brief Build/refresh preconditioner and solver for a new operator.
   * Default: SetupDefaultCG(). */
  virtual void SetupSolver(mfem::OperatorHandle& A);

  /** @brief The whole stiffness form as one integrator with partial
   * assembly, for SetMatrixFree(). Default: the rheology's elastic
   * tensor form, and a refusal if anything else has been added. */
  virtual std::unique_ptr<mfem::BilinearFormIntegrator>
  MakeMatrixFreeStiffness();

  /** @brief The rheology's tensor as it now stands, for an isotropic
   * rheology or one of a single elastic tensor form, on the whole body
   * with no mapping; a refusal else. */
  mfem::MatrixCoefficient& MatrixFreeTensor();

  /// The rheology's domain forms among the stiffness integrators.
  int NumRheologyDomainForms() const { return n_rheology_domain_; }

  /** @brief Solve A X = B with the solver from SetupSolver(); return
   * convergence. Default: warm-started preconditioned CG. */
  virtual bool SolveLinearSystem(const mfem::Vector& B, mfem::Vector& X);

  /** @brief Whether this class's Solve() path supports the pressure-split
   * route: base solves without machinery of their own. Default false; the
   * clamped class opts in. */
  virtual bool SupportsPressureSplit() const { return false; }
  /** @brief The null space of a free body's displacement block, which the
   * pressure-split route projects out (null: the body is held by
   * essential conditions). */
  virtual const NullSpaceProjector* PressureSplitNullSpace() {
    return nullptr;
  }
  /** @brief Whether the class carries the pressure split inside its own
   * SolveLinearSystem (Solve() then assembles and solves as usual, and the
   * class builds its split stack in SetupSolver); false: the base's (u, p)
   * route (PressureSplitSolve) replaces the solve. */
  virtual bool PressureSplitInClassSolve() const { return false; }
  /** @brief The shared pressure-split pieces, for a class carrying the
   * split in its own solve: B (pressure x displacement), the compressibility
   * mass (1/lambda_p) M, the displacement AMG on 2 mu eps:eps (mass-shifted
   * for a free body), the Schur-block preconditioner, lambda_p, and the
   * pressure block size. Assembled by AssemblePressureSplitParts(). */
  struct PressureSplitParts {
    mfem::Operator* B = nullptr;
    mfem::Operator* M = nullptr;
    mfem::Solver* amg = nullptr;
    mfem::Solver* schur = nullptr;
    mfem::Coefficient* lambda_p = nullptr;
    int np = 0;
  };
  PressureSplitParts AssemblePressureSplitParts();

  /** @brief Preconditioned CG (Gauss-Seidel serial, BoomerAMG with elasticity
   * options in parallel) in prec_/cg_, warm-started; the preconditioner is
   * reused per SetPreconditionerReuse(). Equivalent to
   * SetupDefaultPreconditioner(A) followed by SetupCG(*A.Ptr(), *prec_). */
  void SetupDefaultCG(mfem::OperatorHandle& A);

  /** @brief The default preconditioner on A in prec_, rebuilt or reused per
   * SetPreconditionerReuse(). */
  void SetupDefaultPreconditioner(mfem::OperatorHandle& A);

  /** @brief A fresh CG in cg_ on @p op preconditioned by @p prec, with the
   * problem's tolerance and print level, in iterative mode. The operator is
   * set before the preconditioner so that the latter is not reset onto it.
   * Where the rheology's stiffness is not symmetric
   * (Rheology::SymmetricStiffness()) the solver is flexible GMRES(200)
   * in CG's place. */
  void SetupCG(const mfem::Operator& op, mfem::Solver& prec);

  /** @brief Record a solve's iteration count against the preconditioner's
   * baseline; marks it stale when the count has grown past the reuse
   * factor. Derived solvers call this after their outer solve. */
  void NoteIterations(int its);

  /**
   * @brief Make a warm-started solve converge to the same target as a cold
   * one: sets an absolute tolerance rel_tol * sqrt((M B, B)) in the
   * preconditioner norm, which is what a cold start would use. Returns false
   * when B vanishes (solution zero, no solve needed).
   */
  /** @brief After a false SetWarmStartTolerance() / SetBlockKrylovTolerance():
   * true if the (projected) load vanished, so the zero solution is exact and
   * the solve succeeds; false if the load did not vanish but the
   * preconditioner was not positive on it, which a derived class reports as
   * a failed solve. */
  bool WarmStartZeroLoad() const { return warm_start_zero_load_; }
  bool SetWarmStartTolerance(mfem::IterativeSolver& solver, mfem::Solver& prec,
                             const mfem::Vector& B) const;
  /** @brief The tolerance of a solve by a method that measures the
   * residual itself (flexible GMRES): rel_tol times the load's norm, as
   * an absolute tolerance, so that a warm start comes to the same
   * target as a cold one. Returns false when B vanishes. */
  bool SetTrueResidualTolerance(mfem::IterativeSolver& solver,
                                const mfem::Vector& B) const;
  /** @brief The tolerance of a solve by the solver of SetupCG(): the
   * warm start's for CG, the true residual's for flexible GMRES. */
  bool SetKrylovTolerance(mfem::IterativeSolver& solver, mfem::Solver& prec,
                          const mfem::Vector& B) const;

  /** @brief Inner product, global in parallel. */
  mfem::real_t Dot(const mfem::Vector& x, const mfem::Vector& y) const;

  /** @brief The vector mass matrix @f$\int \rho\, u \cdot v@f$ on the
   * displacement space (unit weight when @p rho is null), as a true-dof
   * operator. Returns the form, which must outlive @p M. */
  std::unique_ptr<mfem::BilinearForm> AssembleMassOperator(
      mfem::Coefficient* rho, mfem::OperatorHandle& M);

  /** @brief (Re)assemble the stiffness and set up the solver. */
  void AssembleOperator();

  /**
   * @brief The engine's configuration hook, called by both SetFluid
   * overloads (and by internal users such as the vacuum extension and
   * the gauge-KKT mode). The base forwards to
   * FluidRegionOperator::Configure; a derived class customises — the
   * referential class defaults the Deviatoric map to its rheology's
   * equilibrium mapping, the slipping class refuses (its fluid has its
   * own space and SetFluidGauge()).
   */
  virtual void ConfigureFluidOperator(const mfem::Array<int>& marker,
                                      mfem::Coefficient& mu,
                                      mfem::real_t epsilon,
                                      GaugePenalty form,
                                      Diffeomorphism* map);

  /**
   * @brief The Tikhonov refinement loop of a penalty-treatment
   * Solve(): the @f$\beta = \infty@f$, fixed-@f$\epsilon@f$,
   * no-escalation case of the Maxwell step — after the first
   * regularised solve has put its solution in @p X, each refinement is
   * the full solve @f$(A + \epsilon Q)\,u_{k+1} = f + \epsilon Q\,
   * u_k@f$ through the virtual SolveLinearSystem(), so problems whose
   * solves carry further unknowns (a potential block) inherit it
   * unchanged, companion loads reapplied each time (equivalent, by
   * linearity, to accumulating zero-companion-load increments).
   * Residuals @f$\|\epsilon Q\,\delta_k\|@f$ are recorded
   * (GaugeResiduals()).
   */
  bool GaugeRefine(mfem::Vector& X);

  /** @brief The Maxwell relaxation loop of Solve() (the Maxwell
   * treatment of SetFluid):
   * owns the whole solve, including the per-step operator updates and
   * the final RecoverFEMSolution. Runs through the virtual
   * SolveLinearSystem(), so problems carrying further unknowns (a
   * potential block) inherit it unchanged. */
  bool MaxwellSolve();

  /** @brief True dofs supported on NON-fluid elements (interface dofs
   * included) — the stopping metric's dofs — into
   * maxwell_solid_tdofs_. */
  void BuildMaxwellSolidDofs();

  /** @brief Global max of @f$|x_i|@f$ over maxwell_solid_tdofs_. */
  mfem::real_t MaxOverSolidDofs(const mfem::Vector& x) const;

  /** @brief Assemble the operator if it is out of date. When only the
   * gauge epsilon has changed since the last full assembly, the update
   * is the cheap RescaleGaugeOperator() path. */
  void EnsureOperator();

  /** @brief Fast operator update when only the gauge epsilon changed:
   * the physical @f$A@f$ is untouched, and @f$\epsilon Q@f$ and
   * @f$A + \epsilon Q@f$ are rebuilt from the cached unit-penalty
   * matrix by scaled sparse addition — no FEM reassembly. Ends with
   * SetupSolver() on the new operator. */
  void RescaleGaugeOperator();

  mfem::FiniteElementSpace* fes_;
#ifdef MFEM_USE_MPI
  mfem::ParFiniteElementSpace* pfes_ = nullptr;
#endif
  const Calidore::Rheology* rheology_;
  std::unique_ptr<ElasticStiffness> stiffness_;

  std::unique_ptr<mfem::BilinearForm> integrators_;  ///< owns integrators
  std::unique_ptr<mfem::BilinearForm> a_;            ///< assembled stiffness
  std::unique_ptr<mfem::LinearForm> b_;              ///< external load
  std::unique_ptr<mfem::GridFunction> u_;            ///< displacement
  mfem::Vector increment_, rhs_;
  mfem::Array<int> ess_tdof_list_;
  mfem::OperatorHandle A_;
  mfem::Vector X_, B_;

#ifdef MFEM_USE_MPI
  // The free-body preconditioner matrix A + eps M (SetupDefaultPreconditioner),
  // which the AMG references; rebuilt with it. Declared before prec_ so that
  // it outlives the AMG built on it.
  std::unique_ptr<mfem::HypreParMatrix> prec_shift_mat_;
#endif
  std::unique_ptr<mfem::Solver> prec_;
#ifdef MFEM_USE_MPI
  /// True if the displacement problem has no essential dofs on any rank.
  bool FreeDisplacementBody() const;
  /// A + eps M with eps ~ mu / L^2 estimated from the matrices.
  std::unique_ptr<mfem::HypreParMatrix> MassShiftedMatrix(
      mfem::HypreParMatrix& A, mfem::real_t factor = 1.0) const;
  /// Scale factor of the free-body mass shift (see MassShiftedMatrix).
  static constexpr mfem::real_t kPrecMassShift = 1e-2;
#endif
  // The block-solve options and helpers are built in every configuration
  // (the public setters are unconditional, and the serial block solves
  // take the same Krylov choice); only the AMG matrices above are MPI-only.
  bool prec_full_operator_ = true;   // SetPreconditionerFullOperator
  bool prec_pmg_ = false;            // SetPreconditionerPMultigrid
  PMultigridPreconditioner::Options prec_pmg_options_;
  bool matrix_free_ = false;         // SetMatrixFree
  MatrixFreePMultigrid::Options matrix_free_options_;
  int stiffness_excess_ = -1;  // SetStiffnessQuadrature
  /** Whether the mesh has one element geometry, on all ranks together,
   * and which. */
  bool OneElementGeometry(mfem::Geometry::Type* geometry) const;
  const mfem::IntegrationRule* stiffness_rule_ = nullptr;
  std::unique_ptr<mfem::ConstantCoefficient> matrix_free_shift_;
  std::unique_ptr<mfem::MatrixCoefficient> matrix_free_tensor_;
  void AssembleOperatorMatrixFree();
  // SetRelaxationWeightsAtPoints: the block's data at the points, the
  // unrelaxed operator's two moduli kept to rewrite them from, and
  // whether the data now hold other moduli than those.
  detail::DisplacementBlockPA* MatrixFreeBlock();
  bool CaptureUnrelaxedModuli();
  void RewriteModuli(const mfem::Vector* shear_reduction);
  mfem::Vector unrelaxed_w_lambda_, unrelaxed_w_mu_, moduli_w_lambda_,
      moduli_w_mu_;
  bool unrelaxed_moduli_valid_ = false;
  bool moduli_in_place_ = false;
  int moduli_refreshes_ = 0;
  void SetupMatrixFreePreconditioner();
  mfem::real_t prec_full_shift_ = 100.0;
  bool block_gmres_ = false;         // SetBlockGMRES
  /** @brief MINRES, or FGMRES with SetBlockGMRES(), for a block solve. */
  std::unique_ptr<mfem::IterativeSolver> MakeBlockKrylov() const;
  /** @brief The block solve's tolerance: the preconditioner-norm warm-start
   * target for MINRES (SetWarmStartTolerance), rel_tol ||B|| on the true
   * residual for FGMRES. False when B vanishes. */
  bool SetBlockKrylovTolerance(mfem::IterativeSolver& solver,
                               mfem::Solver& prec, const mfem::Vector& B) const;
#ifdef MFEM_USE_MPI
  // The rheology-only stiffness the AMG is built on when a derived class
  // has added integrators (SetupDefaultPreconditioner), and its form,
  // which owns the matrix.
  std::unique_ptr<mfem::BilinearForm> prec_elastic_form_;
  mfem::OperatorHandle prec_elastic_A_;
  void AssembleElasticPreconditionerMatrix();
#endif
  /// Number of domain/boundary integrators the rheology contributes to
  /// StiffnessIntegrators() (those added first, in the constructor). The
  /// detection is by count, so it relies on derived classes appending
  /// their terms AFTER construction, and it counts every face integrator
  /// as non-elastic (a rheology adding face terms at construction would be
  /// dropped from the elastic-only preconditioner matrix).
  int n_rheology_domain_ = 0, n_rheology_boundary_ = 0;
  /// True if a derived class has added integrators beyond the rheology's.
  bool HasNonElasticIntegrators();
  /// CG; flexible GMRES where the rheology's stiffness is not symmetric.
  std::unique_ptr<mfem::IterativeSolver> cg_;
  const mfem::Operator* cg_operator_ = nullptr;  ///< what cg_ solves with
  // Preconditioner reuse: the form and matrix the preconditioner was built
  // on are kept alive while it is reused.
  mfem::real_t prec_reuse_ = 2.0;
  bool prec_stale_ = true;
  int prec_baseline_its_ = -1;
  int prec_setups_ = 0;
  int assemblies_ = 0;
  int solves_ = 0;
  long total_its_ = 0;
  std::unique_ptr<mfem::BilinearForm> prec_form_;
  mfem::OperatorHandle prec_A_;
  /** True when the preconditioner was built on the current solver matrix
   * and is being reused, with that matrix not yet captured. */
  bool PreconditionerAwaitsCapture() const;
  /** True when the live preconditioner's matrices sit in a flavour
   * slot (so a derived capture must not treat the current matrices as
   * its referents). */
  bool PreconditionerMatricesSlotted() const { return prec_ref_slot_ >= 0; }
  /** Take @p src into prec_A_ (with its ownership) so it outlives the
   * next reassembly. */
  void CapturePreconditionerMatrix(mfem::OperatorHandle& src);

  // Fluid regions: the engine (the deviatoric fluid operator, with
  // its marker, coefficients, integrator and matrices) lives in
  // fluid_op_; the treatment slot says which driver Solve() runs on
  // top of it. The problem class keeps the composition A + eps mu Q
  // (a_solve_form_ / A_solve_) and the solvers.
  FluidRegionOperator fluid_op_;
  enum class FluidTreatment { None, Penalty, Maxwell };
  FluidTreatment fluid_treatment_ = FluidTreatment::None;
  int gauge_refinements_ = 2;
  bool gauge_prec_only_ = false;  // clean-A operator, A + eps_prec Q prec
  mfem::real_t gauge_plateau_ratio_ = 0.0;  // 0: no stagnation stop
  int gauge_plateau_chunk_ = 25;

  /** @brief The chunked solve of SetGaugePlateauStop: repeated
   * warm-started @p krylov restarts through @p outer until convergence
   * or the per-chunk residual ratio exceeds gauge_plateau_ratio_.
   * Returns the total iterations; @p converged reports tolerance OR
   * plateau (both are intended stops). Restores the solver's
   * iteration cap. */
  int PlateauMult(mfem::Solver& outer, mfem::IterativeSolver& krylov,
                  const mfem::Vector& B, mfem::Vector& X, bool& converged);
  std::unique_ptr<mfem::BilinearForm> a_solve_form_;
  mfem::OperatorHandle A_solve_;
  std::vector<mfem::real_t> gauge_residuals_;

 public:
  /** @brief Mark the assembled operator out of date, so that it is
   * assembled again before the next solve: the call of a caller whose
   * coefficients, read by the stiffness integrators, have changed (the
   * state of a nonlinear solve, for one). EVERY mutation of operator
   * data outside the modulus-flavour switch goes through here (never by
   * writing the flag): it also drops the cached flavour states, whose
   * revived operator versions would otherwise resurrect stale
   * version-keyed caches (border columns). */
  void MarkOperatorDirty();

 protected:
  /** @brief As MarkOperatorDirty() when only the gauge epsilon
   * changed, keeping the cheap RescaleGaugeOperator() update path. */
  void MarkGaugeEpsilonDirty();

  /** @brief Flavour-cache hooks for derived classes whose solver
   * matrices derive from the assembled displacement operator (the
   * referential @f$E^T G E@f$ fold): move that state into / out of the
   * derived class's own slot pair (0 unrelaxed, 1 relaxed). Stash and
   * restore are called only on a successful base stash / restore;
   * OnFlavorRelease(which, prec_referent) drops slot @p which, with
   * @p prec_referent true when the live (reused) preconditioner may
   * have been built on that slot's matrices — the hook then moves its
   * pieces into its own keep-alive instead of destroying them. */
  virtual void OnFlavorStash(int /*which*/) {}
  virtual void OnFlavorRestore(int /*which*/) {}
  virtual void OnFlavorRelease(int /*which*/, bool /*prec_referent*/) {}

  /** @brief Transfer an OperatorHandle (pointer and ownership);
   * @p from is left empty. For the flavour hooks. */
  static void MoveHandle(mfem::OperatorHandle& from,
                         mfem::OperatorHandle& to);

  /** @brief The engine's assembled @f$\epsilon\mu Q@f$ (for the
   * derived drivers' residuals and blocks). */
  const mfem::OperatorHandle& GaugeQ() const { return fluid_op_.Q(); }

  // Maxwell (secular) treatment state; see SetFluid.
  MaxwellRelaxationOptions maxwell_opts_;
  MaxwellRelaxationReport maxwell_report_;
  mfem::Array<int> maxwell_solid_tdofs_;

  /** @brief The epsilon-window tripwire shared by every GaugeRefine
   * implementation: the refinement corrections contract at
   * @f$\sim\epsilon/(\lambda+\epsilon)@f$, so a rate above 0.9 is the
   * semi-convergence signature (epsilon too small for this mesh/model)
   * and a rate above 0.2 leaves a bias @f$\sim\mathrm{rate}^k@f$ beyond
   * the refinement budget (epsilon too large, or too few refinements).
   * Warn only. */
  void WarnGaugeContraction() const;

  mutable mfem::Vector warm_z_;  ///< SetWarmStartTolerance workspace
  /// Why the last SetWarmStartTolerance / SetBlockKrylovTolerance returned
  /// false: the load vanished (true; a zero solution is exact) or the
  /// preconditioner was not positive on it (false; the solve has failed).
  mutable bool warm_start_zero_load_ = true;
  mutable bool prec_indefinite_reported_ = false;
  mfem::real_t t_ = 0.0;
  mfem::real_t rel_tol_ = 1e-12;
  mfem::IterativeSolver::PrintLevel print_level_ =
      mfem::IterativeSolver::PrintLevel();
  /** Bumped by every operator (re)assembly or rescale, and REVERTED to
   * a cached flavour's value when that flavour is restored: anything
   * derived from the assembled operator (cached border columns, unit
   * responses) is valid exactly while this number stands still. */
  int operator_version_ = 0;
  std::vector<mfem::Coefficient*> td_coefs_;
  std::vector<mfem::VectorCoefficient*> td_vcoefs_;

 private:
  // The modulus-flavour cache: the assembled matrices of the unrelaxed
  // (slot 0) and the last relaxed (slot 1) stiffness, so a
  // viscoelastic stepper alternating between the two (effective steps
  // interleaved with unrelaxed observation solves) swaps cached
  // matrices and operator versions instead of reassembling. THE
  // PRECONDITIONER IS NOT PER-FLAVOUR: it keeps the shared-reuse
  // policy (SetPreconditionerReuse, the iteration-spike staleness), so
  // the cache changes which matrices are live, never which
  // preconditioner serves them. Slots are dropped by
  // MarkOperatorDirty() / MarkGaugeEpsilonDirty() — any non-flavour
  // mutation — and slot 1 by SetRelaxationWeights() (its values may
  // have changed; only RestoreRelaxationWeights() promises them
  // unchanged).
  struct FlavorSlot {
    bool valid = false;
    std::unique_ptr<mfem::BilinearForm> a, a_solve_form;
    mfem::OperatorHandle A, A_solve;
    int version = 0;
    mfem::real_t gauge_eps = -1.0;
  };
  /** Move the clean assembled state into @p which (no-op marking the
   * slot invalid when the live state is dirty or unassembled). */
  void StashFlavor(int which);
  /** Restore @p which into the live members and re-run SetupSolver();
   * false when the slot is invalid or its gauge epsilon no longer
   * matches the engine's. */
  bool TryRestoreFlavor(int which);
  /** Drop @p which's storage. When the live (reused) preconditioner
   * was built on matrices the slot holds, they move into the
   * prec_form_/prec_A_ keep-alive instead of dying (and the derived
   * hook does the same for its pieces). */
  void ReleaseFlavorSlot(int which);
  void InvalidateFlavorSlots();

  FlavorSlot flavor_[2];
  std::vector<mfem::Coefficient*> relax_beta_;
  // Which slot holds the matrices the LIVE preconditioner was built on
  // (-1: they are live, captured, or there is no preconditioner).
  int prec_ref_slot_ = -1;
  bool operator_dirty_ = true;
  bool eps_only_dirty_ = false;

  // --- the pressure-split (u, p) solve ---------------------------------------
  //
  // State of SetPressureSplitSolver(): Taylor-Hood pressure space and
  // field, the block operator's forms and matrices, and the MINRES stack.
  // The blocks are (re)assembled by AssemblePressureSplitOperator()
  // whenever the operator is dirty; the flavour cache is bypassed (its
  // slots hold primal matrices only), so weight switches always mark
  // dirty. The (kappa, mu) pointers come from the stiffness's
  // IsotropicSplit() and track the live effective modulus.
  bool pressure_split_ = false;
  mfem::real_t psplit_theta_ = 0.0;  // see SetPressureSplitSolver()
  int psplit_cheb_order_ = 0;            // SetPressureSplitSchurOptions()
  mfem::real_t psplit_schur_scale_ = 1.0;
  bool psplit_triangular_ = false;  // block lower-triangular + FGMRES
  bool psplit_per_region_ = false;     // per-region continuous pressure
  bool psplit_coarse_ = false;         // region-mean coarse correction
  std::unique_ptr<mfem::Solver> psplit_schur_cc_;
  // Per-region pressure: the continuous space Q (order k-1) whose region
  // copies P = [D_1 G, ..., D_R G] embeds into the L2 host psplit_fes_
  // (G the injection Q -> L2, D_r the region-r element rows); the blocks
  // are assembled on the host and projected, B_P = P^T B, M_P = P^T M P.
  std::unique_ptr<mfem::FiniteElementCollection> psplit_qfec_;
  std::unique_ptr<mfem::FiniteElementSpace> psplit_qfes_;
  mfem::Vector psplit_pP_;  // per-region pressure (warm start)
#ifdef MFEM_USE_MPI
  std::unique_ptr<mfem::HypreParMatrix> psplit_P_, psplit_PT_;
  void ProjectPerRegionPressure();
#endif
  std::unique_ptr<mfem::BlockLowerTriangularPreconditioner> psplit_tri_prec_;
  std::unique_ptr<mfem::Operator> psplit_neg_schur_;
  // Free bodies (PressureSplitNullSpace()): the projected displacement
  // block and AMG, and the mass-shifted matrix the AMG is built on.
  std::unique_ptr<ProjectedOperator> psplit_proj_op_;
  std::unique_ptr<ProjectedSolver> psplit_proj_prec_;
  mfem::Coefficient* psplit_lambda_p_ = nullptr;  // the pressure's lambda
  /** @brief The split's blocks shared by every class carrying it: the
   * coefficients, B, the pressure masses (per-region projected), the
   * displacement AMG on 2 mu eps:eps (mass-shifted for a free body) and
   * the Schur preconditioner. (AssemblePressureSplitOperator adds the
   * plain solid's displacement block and its (u, p) solver.) */
  void AssemblePressureSplitBlocks();
  mfem::Coefficient* psplit_kappa_ = nullptr;
  mfem::Coefficient* psplit_mu_ = nullptr;
  std::vector<std::unique_ptr<mfem::Coefficient>> psplit_coefs_;
  std::unique_ptr<mfem::FiniteElementCollection> psplit_fec_;
  std::unique_ptr<mfem::FiniteElementSpace> psplit_fes_;
  std::unique_ptr<mfem::GridFunction> psplit_p_;
  std::unique_ptr<mfem::BilinearForm> psplit_amu_form_, psplit_aprec_form_,
      psplit_mass_form_, psplit_schur_form_;
  std::unique_ptr<mfem::MixedBilinearForm> psplit_b_form_;
  mfem::OperatorHandle psplit_Amu_, psplit_Aprec_, psplit_B_, psplit_M_,
      psplit_Mw_;
  std::unique_ptr<mfem::TransposeOperator> psplit_BT_;
#ifdef MFEM_USE_MPI
  // The free-body mass-shifted matrix the split's AMG is built on; declared
  // before the AMG so that it outlives it.
  std::unique_ptr<mfem::HypreParMatrix> psplit_shift_mat_;
#endif
  std::unique_ptr<mfem::Solver> psplit_amg_, psplit_schur_prec_;
  std::unique_ptr<mfem::BlockOperator> psplit_op_;
  std::unique_ptr<mfem::BlockDiagonalPreconditioner> psplit_prec_;
  std::unique_ptr<mfem::IterativeSolver> psplit_minres_;
  mfem::Array<int> psplit_offsets_;
  // The operator version the blocks were assembled at: a primal assembly
  // (SystemMatrix() diagnostics) clears operator_dirty_ without touching
  // the blocks, so the split solve keys on the version, not the flag.
  int psplit_version_ = -1;
  void AssemblePressureSplitOperator();
  bool PressureSplitSolve();
};

/**
 * @brief Pure traction (Neumann) problem: a traction is applied on the marked
 * boundary attributes; no essential conditions.
 *
 * The stiffness retains the rigid-body null space. CG runs on @f$P A P@f$
 * with the preconditioner @f$P M P@f$, where @f$P@f$ is the Euclidean
 * projector orthogonal to the rigid modes (MakeRigidModeProjector()); the
 * load and the warm start are projected before the solve and the solution
 * after it, so any net force or torque is removed and the displacement is
 * orthogonal to the rigid modes in the true-dof inner product.
 *
 * **Reference state.** The class is reference-state aware through its
 * rheology: with a ReferentialElasticRheology the stiffness is the mapped
 * material + geometric split for the general @f$(\hat C, \mathbf{S}_e,
 * \varphi_e)@f$ (the non-gravitating referential problem), and the rigid
 * rotations of the projector are those of the *mapped* positions
 * @f$W\varphi_e@f$ (Rheology::EquilibriumMapping()); translations are
 * exact null modes either way, rotations null through moment balance of
 * the background state — RigidPairResiduals() verifies both. The
 * traction is per unit *referential* area; for a spatial traction on a
 * mapped boundary compose with NansonAreaCoefficient (mappings.hpp) —
 * composition is the problem layer's/driver's business, coefficients
 * stay referential.
 */
class LinearQuasiStaticTractionProblem : public LinearQuasiStaticProblemBase {
 public:
  /**
   * @param fes Displacement space; serial or parallel; not owned.
   * @param rheology The material; not owned, must outlive the problem.
   * @param traction Boundary traction; registered as time-dependent.
   * @param bdr_marker Boundary attributes it acts on (copied).
   */
  LinearQuasiStaticTractionProblem(mfem::FiniteElementSpace* fes,
                                   const Calidore::Rheology& rheology,
                                   mfem::VectorCoefficient& traction,
                                   const mfem::Array<int>& bdr_marker);

  /**
   * @brief Fix the rigid gauge of the solution by zero net momentum and
   * angular momentum, @f$\int \rho\, u \cdot (a + b \times x) = 0@f$
   * (unit @f$\rho@f$ when null), instead of orthogonality to the rigid
   * modes in the true-dof inner product (the default). Only the rigid
   * component of the displacement changes. May be called at any time.
   * With a non-natural reference state the rotational condition reads
   * @f$b \times \varphi_e(x)@f$ (the projector's mapped modes) with the
   * *referential* density @f$\rho@f$ — the referential statement of zero
   * angular momentum, no extra Jacobian factor.
   */
  void SetMassWeightedGauge(mfem::Coefficient* rho = nullptr);
  /** @brief Back to the true-dof (Euclidean) gauge. */
  void SetEuclideanGauge();

  /**
   * @brief Diagnostic: @f$\|A n\| / (\|A\|_{\max}\|n\|)@f$ for each rigid
   * mode of the projector under the assembled stiffness (assembles if
   * needed). Translations are exact discrete null vectors (round-off);
   * with a pre-stressed/mapped reference state the mapped rotations are
   * near-null through moment balance, decreasing with refinement.
   */
  std::vector<mfem::real_t> RigidPairResiduals();

 protected:
  void SetupSolver(mfem::OperatorHandle& A) override;
  bool SolveLinearSystem(const mfem::Vector& B, mfem::Vector& X) override;
  // The pressure-split route on the free body: the rigid modes are
  // divergence-free, so only the displacement block is projected (the
  // Euclidean gauge; SetMassWeightedGauge() does not apply to it).
  bool SupportsPressureSplit() const override { return true; }
  const NullSpaceProjector* PressureSplitNullSpace() override {
    return &RigidModes();
  }

 private:
  /** @brief The rigid-mode projector (built on first use; the space does
   * not change). */
  const NullSpaceProjector& RigidModes();

  mfem::Array<int> marker_;
  std::unique_ptr<mfem::BilinearForm> gauge_form_;
  mfem::OperatorHandle gauge_M_;  ///< mass-weighted gauge, if set
  std::unique_ptr<NullSpaceProjector> projector_;
  std::unique_ptr<ProjectedOperator> projected_op_;    ///< P A P
  std::unique_ptr<ProjectedSolver> projected_prec_;    ///< P M P
  std::unique_ptr<ProjectedSolver> projected_;         ///< wraps cg_
};

/**
 * @brief Essential/natural problem: the displacement is prescribed on one
 * set of boundary attributes and a traction applied on another; all other
 * boundaries are traction-free. ("Mixed" in the boundary-condition sense
 * only — no relation to the mixed *formulation* of the self-gravitating
 * classes.)
 *
 * Reference-state aware exactly as LinearQuasiStaticTractionProblem (the
 * stiffness is the rheology's; prescribed values and tractions are
 * referential fields), with no null-space machinery to adapt: the
 * essential conditions remove the rigid modes.
 */
class LinearQuasiStaticClampedProblem : public LinearQuasiStaticProblemBase {
 public:
  /**
   * @param fes Displacement space; serial or parallel; not owned.
   * @param rheology The material; not owned, must outlive the problem.
   * @param ess_bdr Boundary attributes with prescribed displacement (copied).
   * @param traction Boundary traction; registered as time-dependent.
   * @param traction_marker Boundary attributes it acts on (copied).
   * @param dirichlet Prescribed displacement (registered as time-dependent);
   * nullptr means homogeneous.
   */
  LinearQuasiStaticClampedProblem(mfem::FiniteElementSpace* fes,
                                  const Calidore::Rheology& rheology,
                                  const mfem::Array<int>& ess_bdr,
                                  mfem::VectorCoefficient& traction,
                                  const mfem::Array<int>& traction_marker,
                                  mfem::VectorCoefficient* dirichlet = nullptr);

 protected:
  void UpdateBoundaryValues(mfem::real_t t) override;

  // The base solve path with essential conditions and no extra solver
  // machinery: the pressure split's home.
  bool SupportsPressureSplit() const override { return true; }

 private:
  mfem::Array<int> ess_bdr_, marker_;
  std::unique_ptr<mfem::VectorConstantCoefficient> zero_;
  mfem::VectorCoefficient* dirichlet_;
};

}  // namespace Calidore
