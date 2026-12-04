/**
 * @file mixed_problem.hpp
 * @brief Quasi-static elasticity of a self-gravitating body in the *mixed*
 * referential–spatial formulation: the (referential) displacement on a
 * SubMesh of the body coupled to the *spatial* (Eulerian) gravitational
 * potential perturbation on the enclosing ball, with a
 * Dirichlet-to-Neumann outer condition.
 *
 * On the naming axes (see quasi_static_problem.hpp): the formulation slot
 * distinguishes how the *gravity* is described — the elasticity is
 * referential in every problem class. Mixed is the Dahlen-style
 * organisation, and it *requires* a hydrostatic, natural reference state
 * (Al-Attar & Crawford 2016: the particle label is the equilibrium
 * position). The fully referential classes
 * (referential_problem.hpp) lift both restrictions.
 */

#pragma once

#include <list>
#include <memory>
#include <vector>

#include "mfem.hpp"
#include "Calidore/bordered.hpp"
#include "Calidore/level_border.hpp"
#include "Calidore/profile_border.hpp"
#include "Calidore/coefficient.hpp"
#include "Calidore/poisson.hpp"
#include "Calidore/quasi_static_problem.hpp"
#include "Calidore/null_space.hpp"
#include "Calidore/submesh.hpp"

namespace Calidore {

class DomainVectorGradVectorIntegrator;


/**
 * @brief Self-gravitating linear quasi-static problem in the mixed
 * referential–spatial formulation (eq. 3 of Yu, Al-Attar, Syvret & Lloyd
 * 2025, with the fluid regions of their Appendix A / Al-Attar & Tromp 2014
 * eq. 2.52), implementing LinearQuasiStaticProblem so that the
 * viscoelastic layer runs on it unchanged.
 *
 * **Formulation and reference state.** The displacement is referential;
 * the potential perturbation @f$\phi@f$ is the *Eulerian* (spatial) one.
 * The derivation assumes the reference state is **hydrostatic** (the
 * equilibrium stress is @f$-p_0 I@f$, entering through @f$\Phi_0@f$ and
 * the fluid terms) and **natural** in the sense of Al-Attar & Crawford
 * 2016 — the particle label is the equilibrium position
 * (@f$\varphi_e = \mathrm{id}@f$). These are requirements of this class,
 * not defaults: for a non-hydrostatic or non-natural reference state use
 * LinearQuasiStaticReferentialSelfGravitatingProblem, which takes the
 * general @f$(\hat C, \mathbf{S}_e, \varphi_e)@f$.
 *
 * **Geometry.** The body @f$M = M_S \cup M_F@f$ is a region of a ball
 * @f$B@f$ whose external boundary is a sphere (a circle in 2-D). The
 * displacement @f$u@f$ lives on a (Par)SubMesh of the *solid* regions
 * @f$M_S@f$ (possibly disconnected, e.g. inner core and mantle), the
 * potential perturbation @f$\phi@f$ on @f$B@f$, and the exterior of @f$B@f$
 * is represented by a PoissonDtNOperator. Fluid regions @f$M_F@f$ (a liquid
 * core) carry no displacement; they enter through their density, the
 * hydrostatic Poisson term, and the interface terms below.
 *
 * **Weak form** (with @f$G@f$ the gravitational constant in the chosen
 * units, @f$\rho@f$ the density and @f$\Phi_0@f$ the background potential,
 * @f$\mathbf{m}@f$ the outward normal of the solid on the fluid–solid
 * interfaces @f$\Sigma_F@f$, @f$\rho_F@f$ the fluid-side density there,
 * and @f$\rho'_F = d\rho/d\Phi_0@f$ in the fluid):
 * @f[
 *   a(u,v) + \tfrac12\int_{M_S} \rho\,[v\cdot\nabla(u\cdot\nabla\Phi_0)
 *     + u\cdot\nabla(v\cdot\nabla\Phi_0) -
 * (v\cdot\nabla\Phi_0)\,\mathrm{div}\,u
 *     - (u\cdot\nabla\Phi_0)\,\mathrm{div}\,v]
 *     - \int_{\Sigma_F} \rho_F\,(\mathbf{m}\cdot\nabla\Phi_0)
 *       (\mathbf{m}\cdot u)(\mathbf{m}\cdot v)
 *     + c(\phi, v) = \ell_u(v) - c(\psi, v),
 * @f]
 * @f[
 *   \frac{1}{4\pi G}\Big[\int_B \nabla\phi\cdot\nabla\chi
 *     + \mathrm{DtN}(\phi,\chi)\Big] + \int_{M_F} \rho'_F\,\phi\,\chi
 *     + c(\chi, u) = \ell_\phi(\chi) - \int_{M_F} \rho'_F\,\psi\,\chi,
 * @f]
 * with the coupling form
 * @f$c(\phi, v) = \int_{M_S} \rho\,\nabla\phi\cdot v
 *   - \int_{\Sigma_F} \rho_F\,\phi\,(\mathbf{m}\cdot v)@f$,
 * @f$a@f$ the bulk/deviatoric elastic form of LinearQuasiStaticProblemBase, and
 * @f$\psi@f$ an optional applied (tidal) potential. Without fluid regions
 * the interface and @f$\rho'_F@f$ terms are absent and this is eq. 3 of the
 * paper. A surface mass load @f$\sigma@f$ (mass per unit area, positive
 * when mass is added) on marked boundary attributes of the SubMesh
 * contributes @f$\ell_u(v) = -\int \sigma\,\nabla\Phi_0\cdot v@f$ and
 * @f$\ell_\phi(\chi) = -\int \sigma\,\chi@f$. Further displacement loads
 * can be added to ExternalLoad() and further potential loads to
 * ExternalPotentialLoad(); AddForce() acts on the displacement as usual.
 *
 * **Background potential.** Solved once from the density of the solid
 * (injected from the SubMesh) and of the fluids (on the parent) with the
 * plain Poisson–DtN operator, unless a coefficient is supplied, e.g. from a
 * radial model. The fluid mass term @f$\int_{M_F}\rho'_F\phi\chi@f$ is
 * assembled afterwards (it may depend on @f$\nabla\Phi_0@f$) and added to
 * the potential block.
 *
 * **Solvers** (SetSolverType()):
 * - BlockMINRES (default): MINRES on the @f$[u;\phi]@f$ block system with a
 *   block-diagonal preconditioner (Gauss-Seidel or BoomerAMG on the
 *   displacement block and on the shifted Laplacian), restricted by a
 *   ProjectedSolver to displacements orthogonal to the rigid modes (and,
 *   in 2-D, potentials orthogonal to the constant). Typically an order of
 *   magnitude cheaper than SchurCG.
 * - SchurCG: the potential is eliminated and CG runs on the displacement
 *   Schur complement @f$S = A_{uu} - C A_{\phi\phi}^{-1} C^T@f$, which is
 *   symmetric and, for a gravitationally stable body, positive on the
 *   complement of the rigid modes; each application costs one inner
 *   Poisson solve. The reference against which BlockMINRES is checked.
 * Both warm start across solves. The inner potential solves use CG; with
 * fluid regions the potential block is @f$(K + \mathrm{DtN})/4\pi G +
 * M_F@f$ with @f$M_F \le 0@f$ where density increases downward, positive
 * for Earth-like models but not by a wide margin —
 * PotentialBlockMinEigenvalue() reports it.
 *
 * **Null space and gauge.** The global rigid modes, paired with their
 * potential @f$-u_r\cdot\nabla\Phi_0@f$ extended through the fluid, are
 * near-null vectors of the coupled system (see RigidModeResiduals()), so
 * the system is regularised by restricting the displacement to the
 * orthogonal complement of the rigid modes in the Euclidean true-dof inner
 * product. Both solvers solve exactly that restricted system (the block
 * form of BlockMINRES has the Schur complement of SchurCG), so they agree
 * to solver tolerance and share the gauge: no rigid-body component in the
 * displacement, the potential the discrete solution of its equation for
 * that displacement. A solid region enclosed by fluid (an inner core) has,
 * for a spherically symmetric model, its own near-null rotations;
 * AddRegionRotations() removes them as well. Its translations are restored
 * gravitationally (the Slichter mode) and must not be projected; being
 * soft, they are where discretisation error shows first.
 *
 * In two dimensions the constant potential is a null vector of the
 * Laplace–DtN block; potential loads are made compatible by subtracting a
 * uniform flux through the outer boundary, and the potential is restricted
 * to the complement of the constant (every potential solve runs on
 * @f$P A_{\phi\phi} P@f$, the block solver restricts the potential block
 * likewise). With fluid regions this is a regularisation: the constant is
 * not null for @f$M_F \ne 0@f$, and the 2-D problem is not gauge invariant
 * (a constant potential shift loads the interfaces through the fluid
 * pressure), so 2-D fluid results are for testing on small meshes only.
 *
 * **Serial and parallel** in one class: pass ParFiniteElementSpaces on a
 * ParSubMesh and its ParMesh for the parallel path. The solid density is
 * evaluated on the SubMesh; fluid densities on the parent (see FluidRegion).
 *
 * SetRelaxationWeights() reassembles the displacement block only (the
 * interface term is reassembled with it, harmlessly); the potential block,
 * the coupling and the DtN are built once.
 *
 * **The level border** (SetLevelBorder()). The
 * reduction above leaves one free function of @f$\Phi_0@f$ per fluid
 * region --- the degree-0 hole on a sphere, every degree off it --- and
 * the border closes it: per region, nodal unknowns on a grid in
 * @f$\Phi_0@f$ (the flux through the level surfaces, the lift and its
 * multiplier) and one multiplier per level wall, coupled to the
 * potential through volume integrals over the fluid elements and to the
 * solid through each wall's level-mean normal flux, eliminated by the
 * shared bordered engine. Requires each region's @p bulk_modulus. Gated
 * against pyslfp at degree 0 on the fluid models of the Love-number
 * benchmark, and inert at every degree
 * @f$\ell \ge 1@f$ on a sphere. Data on the border's own rows enter
 * through AddLevelBorderForce(), and the border can read its levels off
 * an analytic background (SetLevelBorder(levels, true, grad_phi0)).
 *
 * **Gauged fluid regions** (the alternative to Dahlen's treatment above).
 * Instead of FluidRegions, the fluid attributes
 * join the displacement SubMesh: the rheology gives them their bulk modulus
 * with zero shear, @p density covers them, and SetFluid() adds the
 * gauge shear penalty and the Tikhonov refinement of
 * LinearQuasiStaticProblemBase. Every operator of this class then extends
 * over the fluid on its own: the coupling and the gravity terms integrate
 * over the whole SubMesh, and the interface terms (buoyancy and interface potential coupling), the fluid mass
 * term @f$M_F@f$ and its near-indefiniteness, and the 2-D constant-mode
 * inconsistency never arise, because the class sees no FluidRegions. The
 * refinement solves the regularised coupled system against the physical
 * residual @f$[\epsilon Q\,\delta_u; 0]@f$ with zero potential load and no
 * tidal term through the shared refinement driver. The two treatments agree exactly
 * when the fluid is materially barotropic, i.e. its bulk modulus satisfies
 * the Adams-Williamson condition @f$\kappa = \rho^2 g / |d\rho/dr|@f$
 * (@f$N^2 = 0@f$); for a two-parameter fluid the static
 * @f$\kappa@f$-response differs from Dahlen's secular one, and the gauge
 * freedom itself shrinks to label-preserving relabellings. Do not project
 * inner-core rotations in this mode (AddRegionRotations()): with the fluid
 * meshed they cost @f$O(\epsilon)@f$ energy and the penalty handles them.
 *
 * Pressure split (experimental; SetPressureSplitSolver, parallel, block
 * MINRES with the elimination border): the (u, p, phi) system
 * [[A - lambda_p div div, B^T, C], [B, -M/lambda_p, 0], [C^T, 0, A_phiphi]]
 * preconditioned block-diagonally (AMG on 2 mu eps:eps, the weighted
 * pressure mass, the potential's AMG). It is accurate and mesh-robust on
 * compressible models (~2.5x the primal's iterations), but NOT robust in
 * relaxed, gravity-dominated regimes (mu_eff << rho g R): removing kappa
 * from the displacement block exposes the first-order gravity term
 * rho (div u)(g.v), which kappa div div bounds in the primal route (for
 * Earth rho g R ~ kappa). The primal route is the production one for
 * gravitating problems.
 */
/**
 * @brief What a LinearQuasiStaticMixedSelfGravitatingProblem must be told
 * as it is made, because its constructor builds the operators concerned.
 */
struct MixedProblemConstruction {
  /**
   * The potential's operator and the two couplings as operators with no
   * matrix (DiffusionMassIntegrator with partial assembly;
   * GradientCouplingOperator), and SetMatrixFree() and
   * SetPotentialPreconditionerMatrixFree() switched on, so that nothing
   * of the fine spaces is assembled. For a solid body in 3-D on a mesh
   * of one element geometry. The setters may be used afterwards as
   * usual; the operator and the couplings stay as made.
   */
  bool matrix_free = false;
  /**
   * The options SetMatrixFree() is given. Its quadrature_excess is also
   * that of the potential's operator and the couplings (rules of order
   * 2 p + excess, p + p' + excess for a coupling between orders p and
   * p'); negative, they have the rules of the forms they replace
   * (mfem's DiffusionIntegrator and GradientIntegrator) and are the same
   * operators.
   */
  MatrixFreePMultigrid::Options multigrid = {};
};

class LinearQuasiStaticMixedSelfGravitatingProblem
    : public LinearQuasiStaticProblemBase,
      public PotentialForceSlot,
      public BorderForceSlot {
 public:
  /** BlockCG runs CG on the same projected block system as BlockMINRES:
   * admissible because the assembled symmetric system is congruent to a
   * positive-definite one for a gravitationally stable body (the
   * physical functional's saddle sign does not survive the
   * symmetrisation); CG breakdown would indicate indefiniteness. */
  enum class SolverType { SchurCG, BlockMINRES, BlockCG };

  /**
   * @brief KKT (exact-gauge) alternative to the penalised gauged fluid:
   * minimise @f$\tfrac12(Qu,u)@f$ subject to the full coupled
   * equations, with @f$Q@f$ the UNIT-scale deviatoric gauge form on
   * @p fluid_marker. One MINRES on the doubled saddle
   * @f$[\mathrm{diag}(Q,0), A; A, 0]@f$: the physical equations hold
   * exactly — no @f$\epsilon@f$, no bias, no Tikhonov refinements, no
   * semi-convergence — and the gauge is fixed as the minimum-Q-energy
   * representative. The auxiliary field @f$v@f$ is determined up to
   * @f$\ker A@f$, which MINRES on the consistent system tolerates.
   * Internally configures the fluid engine at @f$\epsilon = 1@f$ (zero
   * refinements), whose @f$A+Q@f$ assembly doubles as the
   * preconditioner of both displacement slots (of the primal slot only
   * when @p mgw_prec is set). The KKT solve is always MINRES; the call is
   * refused under SchurCG. Not the production path: under the available
   * block-diagonal preconditioners MINRES reaches mesh-level physics but
   * does not converge algebraically at acceptable cost.
   *
   * @param fluid_marker Element attributes of the fluid (as for
   * SetFluid()).
   * @param mu_gauge Gauge shear scale @f$\mu_g@f$; not owned, must outlive
   * the problem.
   * @param mgw_prec Precondition the multiplier displacement slot by the
   * Murphy-Golub-Wathen composite @f$P(A)\,(A+Q)\,P(A)@f$, with
   * @f$P(A)@f$ a preconditioner of the physical @f$A_{uu}@f$, instead of
   * the @f$A+Q@f$ preconditioner. Worthwhile only when @f$P(A)@f$ is of
   * AMG quality; with a Gauss-Seidel smoother it degrades the solve.
   */
  void EnableGaugeKKT(const mfem::Array<int>& fluid_marker,
                      mfem::Coefficient& mu_gauge, bool mgw_prec = false);

  /** @brief Diagnostic: relative physical residual
   * @f$\|A(u,\phi) - f\| / \|f\|@f$ of the last gauge-KKT iterate (the
   * constraint rows of the saddle), and the stationarity residual
   * @f$\|Qu + Av\|@f$ relative to @f$\|Qu\|@f$, as a pair. */
  std::pair<mfem::real_t, mfem::real_t> KKTResiduals() const;

  /**
   * @param fes_u Displacement space (vdim = dim) on a (Par)SubMesh of the
   * ball; not owned.
   * @param fes_phi Scalar potential space on the parent (Par)Mesh; not
   * owned.
   * @param rheology The material of the body; must outlive the problem.
   * @param density Density on the body; evaluated on the SubMesh.
   * @param gravitational_constant @f$G@f$ in the units of the problem.
   * @param dtn_degree Truncation degree of the DtN expansion.
   * @param background_potential Optional @f$\Phi_0@f$ (projected onto
   * @p fes_phi); solved from the densities when null.
   * @param fluids Fluid regions (copied); their coefficients must outlive
   * the problem. Empty for a solid body.
   * @param construction What must be known here (MixedProblemConstruction).
   */
  LinearQuasiStaticMixedSelfGravitatingProblem(
      mfem::FiniteElementSpace* fes_u, mfem::FiniteElementSpace* fes_phi,
      const Calidore::Rheology& rheology, mfem::Coefficient& density,
      mfem::real_t gravitational_constant, int dtn_degree,
      mfem::Coefficient* background_potential = nullptr,
      const std::vector<FluidRegion>& fluids = {},
      const MixedProblemConstruction& construction = {});

  /// Whether the potential's operator and the couplings have no matrix
  /// (MixedProblemConstruction::matrix_free).
  bool OperatorsMatrixFree() const { return operators_matrix_free_; }

  // --- loads ----------------------------------------------------------------

  /**
   * @brief Add a surface mass load @f$\sigma@f$ (registered as
   * time-dependent) on the SubMesh boundary attributes marked in
   * @p bdr_marker (sized to the SubMesh's bdr_attributes.Max(); copied).
   */
  void SetSurfaceLoad(mfem::Coefficient& sigma,
                      const mfem::Array<int>& bdr_marker);

  /**
   * @brief Potential load @f$\ell_\phi@f$ as a linear form on the shadow of
   * the potential space on the SubMesh; add integrators before the first
   * AssembleForce(). Markers refer to the SubMesh.
   */
  mfem::LinearForm& ExternalPotentialLoad() { return *b_phi_; }

  /**
   * @brief Superpose a dual vector on the potential rows
   * (PotentialForceSlot): the AddForce() analogue, in the L-vector
   * layout of the potential space on the PARENT mesh. Accumulates onto
   * the assembled @f$\ell_\phi@f$ and is cleared by the next
   * AssembleForce(); the 2-D compatibility treatment is applied to the
   * increment as to the assembled load. The increment deliberately
   * does NOT feed the border data (sea_Sd_, rot_r_): the bordered
   * system is symmetric with the uniform term and @f$\omega@f$ among
   * its unknowns, so the exact discrete adjoint of a potential
   * observation loads only the potential block, and the continuum
   * mass-like reading of the datum (Yu et al. 2025, eq. 58) is
   * realised through the symmetric border columns automatically —
   * feeding the rows double-counts (see the implementation
   * comment).
   */
  void AddPotentialForce(const mfem::Vector& f) override;
  mfem::FiniteElementSpace& PotentialForceSpace() override {
    return *fes_phi_;
  }

  /**
   * @brief Superpose data on the border rows (BorderForceSlot): the
   * duals of the uniform-term and angular-velocity solution
   * components, for adjoint loads of observations that read them
   * (e.g. sea level, SL1 = -(u.grad Phi0 + phi + psi(omega))/g +
   * Phi_g/g). Accumulates; cleared by AssembleForce(). Requires the
   * respective border to be enabled.
   */
  void AddBorderForce(mfem::real_t uniform_row,
                      const mfem::Vector* omega_rows) override;

  /**
   * @brief Apply a (tidal) potential @f$\psi@f$ (registered as
   * time-dependent; interpolated on the potential space at each
   * AssembleForce()). Its load is @f$-c(\psi, v)@f$ on the displacement and
   * @f$-\int_{M_F}\rho'_F\psi\chi@f$ on the potential, i.e. the coupling and
   * fluid-mass operators applied to the interpolant.
   */
  void SetTidalPotential(mfem::Coefficient& psi);

  /** @brief Release the tidal-potential slot (e.g. before SetRotation()
   * on a problem whose construction wired a tidal expansion). */
  void ClearTidalPotential() { psi_ = nullptr; }
  /** @brief Whether a tidal potential is applied (SetTidalPotential()). */
  bool HasTidalPotential() const { return psi_ != nullptr; }

  /**
   * @brief The symmetric tidal pairing of @p psi with the problem's
   * current solution: @f$T(\psi, (u,\phi)) = c(\psi, u) +
   * \int_{M_F}\rho'_F\,\psi\,\phi@f$ — the coupling and fluid-mass
   * operators applied to the interpolant of @f$\psi@f$ and paired with
   * the state. This is the @f$\omega@f$-row functional of the
   * rotational-feedback border (Yu et al. 2025, eqs. A5–A6): by the
   * symmetry of the combined weak form it is exactly minus the tidal
   * load of @f$\psi@f$ dotted with the solution, so its sign and its
   * fluid/interface bookkeeping are inherited from the verified tidal
   * machinery. Global in parallel.
   */
  mfem::real_t TidalCoupling(mfem::Coefficient& psi);

  /** @brief The fluid block of the same pairing between two potentials:
   * @f$\int_{M_F}\rho'_F\,\psi_a\,\psi_b@f$ (zero without fluid
   * regions) — the @f$\psi\psi'@f$ term of eq. A6. */
  mfem::real_t TidalTidalCoupling(mfem::Coefficient& a, mfem::Coefficient& b);

  /**
   * @brief Gravitationally self-consistent water load with a frozen
   * shoreline — the condensed sea-level equation.
   *
   * With the ocean weight @f$w = \rho_w C_0/g@f$ and the surface trace
   * @f$\tau = u\cdot\nabla\Phi_0 + \phi@f$, the load
   * @f$\sigma = -w\,\tau + w\,\Phi_g + \sigma_{data}@f$ is folded into
   * the operator: the symmetric boundary blocks
   * @f$-\int w\,\tau'\tau\,dS@f$ (added to the stiffness, the coupling
   * and the potential blocks, with @f$\nabla\Phi_0@f$ in its
   * normal-projected form @f$(m\cdot\nabla\Phi_0)\,m@f$ — exact on an
   * equipotential surface), and the rank-one @f$\Phi_g@f$ border with
   * the mass-conservation row @f$\int\sigma\,dS = 0@f$, eliminated by
   * Sherman–Morrison inside the solve (one extra inner solve per
   * Solve()). @p sigma_data (e.g. @f$\rho_i(1-C_0)I_1@f$, may be
   * time-dependent) is registered as an ordinary surface load, and its
   * surface integral feeds the mass row.
   *
   * Call once, after construction and before the first Solve();
   * incompatible with the gauge-KKT saddle, and 3-D only (a 2-D ocean
   * is not supported, and the 2-D compatibility relocation — the
   * log-DtN monopole gauge — would make the bordered system
   * asymmetric). The uniform term of the
   * last solve is UniformPotentialTerm(); the sea-level change is the
   * postprocessing @f$SL_1 = -\tau/g + \Phi_g/g@f$
   * (SeaLevelOperator). Shoreline migration is strictly second order, so
   * the frozen @f$C_0@f$ here is the first-order-exact
   * production path.
   */
  void SetWaterLoad(mfem::Coefficient& ocean_weight,
                    mfem::Coefficient& sigma_data,
                    const mfem::Array<int>& surface_marker);

  /**
   * @brief Rebuild every piece of the water load that depends on the
   * CURRENT values of the ocean-weight coefficient: the coupling and
   * potential boundary blocks, the @f$\Phi_g@f$ border and the
   * rotation cross data. Call after mutating the coefficient's internal
   * state (shoreline migration: the ocean fraction moved); the volume
   * operator reassembles on the next solve. The data-load coefficient
   * needs no refresh — loads are reassembled every AssembleForce().
   */
  void RefreshWaterLoad();

  /** @brief @f$\Phi_g@f$ of the last Solve() (0 before). */
  mfem::real_t UniformPotentialTerm() const { return phi_g_; }

  /**
   * @brief Rotational feedback inside the solve: the angular-velocity
   * border of the traditional theory, solved jointly with the water load's
   * @f$\Phi_g@f$ border by a small block elimination.
   *
   * The border columns are the centrifugal coupling @f$T(\psi_k,
   * \cdot)@f$ (the tidal operators applied to the unit potentials) and,
   * with SetWaterLoad(), the water's @f$-\int w\,\tau'\psi_k\,dS@f$
   * columns; the dense block is @f$D + P@f$ (inertia + the fluid
   * @f$\psi\psi'@f$ term) minus the surface @f$\int w\psi_k\psi_j@f$
   * block, bordered by @f$\int w\psi_k@f$ against @f$\Phi_g@f$; the
   * @f$\omega@f$-row data @f$\int\sigma\psi_k\,dS@f$ is read off the
   * assembled surface-load form, so every registered surface load
   * enters. Works with or without SetWaterLoad(); without it this
   * reproduces RotationalFeedback exactly (the agreement is a test).
   * The principal moments are data, not model-derived (paper §2.4).
   * Call after construction, before the first Solve(); incompatible
   * with the gauge-KKT saddle and with SetTidalPotential() (the
   * centrifugal potential owns that slot's physics here).
   */
  void SetRotation(mfem::real_t Omega,
                   const mfem::Vector& principal_moments);

  /** @brief @f$\omega@f$ of the last Solve() (zero before; empty
   * without SetRotation()). */
  const mfem::Vector& AngularVelocity() const { return omega_; }
  /** @brief The rotation rate of SetRotation() (0 without rotation). */
  mfem::real_t RotationRate() const { return rot_Omega_; }

  /** @brief Solve the bordered system monolithically — one MINRES on
   * @f$[K\ B; B^T D_b]@f$ with a block-diagonal preconditioner whose
   * border block is the preconditioner-probed Schur complement
   * @f$|D_b - B^T P^{-1} B|@f$ (equilibrated columns, true-residual
   * refinement) — instead of by block elimination: the per-column
   * solves disappear at the price of an indefinite outer iteration
   * whose cost is flat in the border count. Gated to agree with the
   * elimination at solver grade; the elimination stays the default.
   * With the level border (measured on a body with a uniform fluid
   * core, h 0.2, order 2, 8 ranks): agreement to eight digits; the one-off degree-0 solve is
   * ~2.4x cheaper than the elimination's column setup (2.9 s against
   * 6.9 s), but EVERY solve then costs 3-6x the naked iterations
   * (the border scalars degrade the outer Krylov), so the elimination
   * wins from the second solve at a frozen operator — take this route
   * for one-off static problems only. BlockMINRES/BlockCG
   * solver types with the plain gauge, in 3-D only. */
  void SetMonolithicBorder(bool on = true) {
    MFEM_VERIFY(!on || dim_ == 3,
                "SetMonolithicBorder: 3-D only (the 2-D compatibility "
                "relocation makes the bordered system asymmetric).");
    MFEM_VERIFY(!on || !picard_border_,
                "SetMonolithicBorder: incompatible with SetPicardBorder.");
    monolithic_border_ = on;
  }

  /**
   * @brief Solve the bordered system by block Gauss–Seidel (Picard
   * feedback) instead of by block elimination: iterate the base
   * @f$(u,\phi)@f$ solve against the current border scalars,
   * @f$K x^{k+1} = b - B\,y^k@f$, then update the scalars from the
   * dense rows, @f$D_b\,y^{k+1} = r - B^T x^{k+1}@f$ — the water and
   * rotation feedbacks as explicit loads. No per-column solves and no
   * condensed system; each pass is one warm-started base solve, and
   * the pass count is set by the physical loop gain
   * @f$\rho(D_b^{-1}B^T K^{-1} B)@f$ (percent-grade for water; slower
   * as the moments approach neutrality). The border scalars warm-start
   * from the previous Solve(), so inside a time integration each step
   * enters far down the contraction and the coupled solve approaches
   * one base solve per step. Gated to agree with the elimination at
   * solver grade; the elimination stays the default and is the
   * automatic fallback (with a warning) when the loop does not meet
   * @p tol in @p max_passes. Incompatible with SetMonolithicBorder().
   *
   * @param on Enable the route.
   * @param tol Relative border-scalar increment stop.
   * @param max_passes Pass cap before the elimination fallback.
   */
  void SetPicardBorder(bool on = true, mfem::real_t tol = 1e-10,
                       int max_passes = 50) {
    MFEM_VERIFY(!on || !monolithic_border_,
                "SetPicardBorder: incompatible with SetMonolithicBorder.");
    MFEM_VERIFY(!on || !level_enabled_,
                "SetPicardBorder: incompatible with SetLevelBorder.");
    MFEM_VERIFY(!on || !profile_enabled_,
                "SetPicardBorder: incompatible with SetProfileBorder.");
    MFEM_VERIFY(tol > 0.0 && max_passes > 1,
                "SetPicardBorder: invalid tolerance or pass cap.");
    picard_border_ = on;
    picard_tol_ = tol;
    picard_max_ = max_passes;
  }

  /** @brief Passes of the last Picard-border Solve() (0 before, or on
   * the other routes; -1 when the last solve fell back to the
   * elimination). */
  int LastPicardPasses() const { return picard_passes_; }

  /**
   * @brief The level border: Dahlen's closure completed on the level
   * foliation of @f$\Phi_0@f$. The
   * reduction alone leaves one free function of @f$\Phi_0@f$ per fluid
   * region and so returns an arbitrary member of a family at degree 0
   * (and, off the sphere, at every degree); the border adds, per
   * region, the one-dimensional unknowns on a grid of @p levels nodes
   * in @f$\Phi_0@f$ --- the flux @f$U@f$ through the level surfaces,
   * the lift @f$s@f$, its multiplier @f$\nu = -f'@f$ (the extra Poisson
   * source), and one wall multiplier per level wall (the level-mean
   * wall pressure) --- and couples them to the potential through
   * volume integrals of the hat functions composed with @f$\Phi_0@f$,
   * and to the solid through the level-mean normal flux of each wall.
   * The bordered system is symmetric and is solved by the shared
   * elimination engine (one base solve per potential-coupled border
   * unknown, cached across solves at a frozen operator). On a sphere
   * the border is inert at every degree @f$\ell \ge 1@f$ and turns
   * degree 0 into the compressible fluid problem.
   *
   * Requirements: every region under Treatment::Full with a
   * @p bulk_modulus; level walls (every interface attribute of a
   * region classified by the sign of @f$\mathbf m\cdot\nabla\Phi_0@f$
   * as the region's outer or inner wall); the level foliation regular
   * (asserted: @f$|\nabla\Phi_0|@f$ away from zero on the fluid except
   * near a centre). Incompatible with SetPicardBorder() and
   * SetMonolithicBorder(). Composes with SetRotation(): the border's
   * centrifugal columns are wired on this class (the level means of
   * the centrifugal potential pair with the @f$\nu@f$ rows;
   * TestRotation's LevelBorderCentrifugalCoupling). Call once, after
   * construction and before the first Solve().
   */
  void SetLevelBorder(int levels = 16);

  /**
   * @brief SetLevelBorder() with the level structure taken from an
   * analytic background. With @p exact_levels false this is
   * SetLevelBorder(@p levels) and @p grad_phi0 must be null. With
   * @p exact_levels true the builder evaluates @f$\Phi_0@f$ from the
   * coefficient the class was constructed with (the
   * @p background_potential argument, or the last
   * SetBackgroundPotential(); it must still be alive at this call) and
   * @f$\nabla\Phi_0@f$ from
   * @p grad_phi0, at the fluid quadrature points and on the walls, in
   * place of the projected GridFunction and its gradient: the grid's
   * end levels, the histogram element volumes and means, the hat
   * blocks, the @f$\nu@f$ columns, the wall classification and the
   * wall columns' normal factor
   * @f$-\mathbf m\cdot\nabla\Phi_0/|\nabla\Phi_0|@f$ all read the
   * analytic field, and the foliation and level-wall checks run on it
   * with their criteria unchanged. The rest of the operator
   * (the gravity terms, the fluid mass term) keeps the projected
   * @f$\Phi_0@f$. Refused when the class solved for @f$\Phi_0@f$
   * itself or @p grad_phi0 is null. Both coefficients are evaluated on
   * the parent mesh and on the solid SubMesh, so they must be functions
   * of position (FunctionCoefficient, VectorFunctionCoefficient or
   * equivalent); they are read during this call only.
   *
   * @param levels Nodes of each region's grid (at least three).
   * @param exact_levels Read the background from the coefficients.
   * @param grad_phi0 @f$\nabla\Phi_0@f$, the gradient of the
   * construction coefficient; required with @p exact_levels.
   */
  void SetLevelBorder(int levels, bool exact_levels,
                      mfem::VectorCoefficient* grad_phi0 = nullptr);

  /**
   * @brief Superpose data on the level border's own rows: the
   * (U, s, nu) rows of region @p region's grid and its wall
   * (lambda) rows, ADDED to the border's right-hand side as
   * AddBorderForce() adds to the uniform-term and angular-velocity
   * rows. The rows then read, with @f$B^T@f$ the coupling columns and
   * @f$D_b@f$ the 1-D block, @f$(B^T x + D_b y)_i = r_i@f$.
   * Accumulates; cleared by AssembleForce(); applies to the
   * elimination and the monolithic routes alike.
   *
   * The data are NODAL VALUES OF INTEGRATED SOURCES: the caller has
   * already integrated its continuum sources against the hat functions
   * @f$N_i(c)@f$ of the border's own grid (LevelBorderGrid()), so that
   * @p rU[i] = @f$\int N_i\,r_U\,dc@f$ and likewise for @p rs and
   * @p rnu; nothing is integrated here. (By the coarea formula a
   * source held as a density per unit volume of the fluid, @f$q@f$,
   * gives @f$\int N_i\,\bar q A\,dc = \int_F N_i(\Phi_0)\,q\,dV@f$,
   * the pairing in which the @f$s@f$ and @f$\nu@f$ rows' volume terms
   * are assembled.)
   *
   * @param region The fluid region (0 <= region < NumLevelBorderRegions()).
   * @param rU Data on the U rows, sized n+1 in node order; at a centre,
   * where U_0 = 0 is removed, the entry @p rU[0] is ignored.
   * @param rs Data on the s rows, sized n+1 in node order.
   * @param rnu Data on the nu rows, sized n+1 in node order.
   * @param rlambda Data on the wall rows, one per wall in wall order
   * (outer first, as LevelBorderSolution()'s lambda).
   * Any argument may be empty (Size() 0) for no data on those rows.
   * The data are global: pass the same values on every rank.
   */
  void AddLevelBorderForce(int region, const mfem::Vector& rU,
                           const mfem::Vector& rs, const mfem::Vector& rnu,
                           const mfem::Vector& rlambda);

  /** @brief Number of level-border regions (zero before
   * SetLevelBorder()), in the order of the FluidRegion list. */
  int NumLevelBorderRegions() const {
    return level_enabled_ ? static_cast<int>(level_.size()) : 0;
  }

  /** @brief The grid of region @p region's level border, for
   * integrating sources against its hat functions (AddLevelBorderForce()):
   * the node levels @p c (n+1 of them, increasing; the hats are linear
   * in @f$c@f$), whether the region contains a centre (@p centre, where
   * U_0 = 0 is removed), and the node of each wall in wall order
   * (@p wall_node: n for the outer wall, 0 for an inner one). Available
   * from SetLevelBorder(), before any solve. */
  void LevelBorderGrid(int region, mfem::Vector& c, bool& centre,
                       std::vector<int>& wall_node) const;

  /** @brief The whole of region @p region's level border (grid, element
   * volumes and means, the dense block, the columns; level_border.hpp),
   * read-only. Available from SetLevelBorder(). */
  const LevelBorder& LevelBorderData(int region) const;

  /** @brief Whether SetLevelBorder() is on. */
  bool HasLevelBorder() const { return level_enabled_; }

  /**
   * @brief Close the eliminated fluid regions by the profile border,
   * the dual form of the closure that SetLevelBorder() solves in its
   * primal form (profile_border.hpp).
   *
   * Per region the unknown is the perturbation of the fluid's pressure
   * profile, a function of the level of @f$\Phi_0@f$: one number on a
   * neutral layer, a polynomial on a stratified one. It couples to the
   * potential through a volume integral over the fluid and to the solid
   * through an integral over the region's wall, both by quadrature with
   * the profile evaluated at the level of each point. The hypsometry of
   * the level surfaces is not used and the walls are not classified, so
   * a wall need not be a level surface. The bordered system is
   * symmetric and runs on the shared elimination engine or the
   * monolithic route (SetMonolithicBorder()).
   *
   * Requirements: every region under Treatment::Full with a
   * @p bulk_modulus, and stably or neutrally stratified (an unstable
   * region is refused unless ProfileBorderOptions::unstable_as_neutral).
   * Incompatible with SetLevelBorder() and SetPicardBorder(). Composes
   * with SetRotation() and with a tidal potential, which enter the
   * border's rows as the potential does. Call once, after construction
   * and before the first Solve().
   *
   * @param options The polynomial degree, the survey bins and the
   * neutral tolerance.
   * @param exact_levels Read the levels from the background potential
   * coefficient (the constructor's background_potential or
   * SetBackgroundPotential()) in place of its projection.
   */
  void SetProfileBorder(const ProfileBorderOptions& options = {},
                        bool exact_levels = false);

  /** @brief Whether SetProfileBorder() is on. */
  bool HasProfileBorder() const { return profile_enabled_; }

  /** @brief The number of fluid regions carrying a profile border, in
   * the order of the FluidRegion list. */
  int NumProfileBorderRegions() const {
    return profile_enabled_ ? static_cast<int>(profile_.size()) : 0;
  }

  /** @brief A region's profile border (layers, dense block, columns
   * and, after a solve, its unknowns), read-only. */
  const ProfileBorder& ProfileBorderData(int region) const;

  /** @brief The border unknowns of region @p region after the last
   * Solve(): the node levels @p c, the flux @p U (per node; zero at a
   * centre), the lift @p s, the multiplier @p nu, and the wall
   * multipliers @p lambda (outer wall first). */
  void LevelBorderSolution(int region, mfem::Vector& c, mfem::Vector& U,
                           mfem::Vector& s, mfem::Vector& nu,
                           mfem::Vector& lambda) const;

  /** @brief Diagnostics of the level border of @p region after the last
   * Solve(), global in parallel: the border's flux @f$U@f$ at each wall
   * node against the solid's level-mean normal flux
   * @f$\oint u_s\cdot\hat\nu\,dS@f$ there (outer wall first; the
   * constraint makes them equal), and the region's bulk mass
   * perturbation @f$\int(\rho_\Phi\phi + \nu)\,dV@f$ against
   * @f$-\rho_F@f$ times the outer flux plus @f$\rho_F@f$ times the
   * inner one (mass conservation makes them equal). Layout: per wall
   * (U, flux), then (bulk, wall mass). */
  mfem::Vector LevelBorderDiagnostics(int region) const;

  /** @brief The level border's fluid-block energy of @p region: the
   * smallest eigenvalue of the closure's quadratic form @f$J[V]@f$ at
   * zero potential on the border's own grid (LevelBorder::
   * FluidBlockMinEigenvalue). Positive = coercive; a theorem for
   * @f$D\le 0@f$, a check for @f$D>0@f$. Needs no solve. */
  mfem::real_t LevelBorderFluidBlockMinEigenvalue(
      int region, mfem::Vector* eigenvalues = nullptr) const;

  /** @brief @f$\psi(\omega)@f$ of the last Solve() as a coefficient
   * (requires SetRotation()); amplitudes follow each solve. */
  mfem::Coefficient& SolutionCentrifugalPotential();
  /** @brief The unit centrifugal potential @f$\psi_k@f$ of the rotation
   * border (the potential of a unit @f$\omega_k@f$; requires
   * SetRotation()). */
  mfem::Coefficient& UnitCentrifugalPotential(int k);

  // --- solver controls ------------------------------------------------------

  void SetSolverType(SolverType type);
  SolverType GetSolverType() const { return type_; }

  /** @brief Relative tolerance of the inner potential solves (default: a
   * hundredth of RelTol(); never below 1e-13, the round-off floor of CG's
   * squared-residual criterion). */
  void SetInnerRelTol(mfem::real_t tol);

  /** @brief Shift @f$\epsilon@f$ of the potential preconditioner
   * @f$(K + \epsilon M)/4\pi G@f$ (default 1e-3). */
  void SetPreconditionerShift(mfem::real_t eps);

  /** @brief Print level of the inner potential solves (quiet by default). */
  void SetInnerPrintLevel(mfem::IterativeSolver::PrintLevel level);
  /**
   * @brief Fix the rigid gauge of the displacement by zero net momentum and
   * angular momentum with the body's density, @f$\int \rho\, u \cdot
   * (a + b \times x) = 0@f$ for every projected mode (including region
   * rotations), instead of orthogonality in the true-dof inner product
   * (the default). Both solvers then return the same representative. The
   * potential follows the displacement in either case.
   */
  void SetMassWeightedGauge(bool on = true);

  /** @brief The Tisserand gauge of the generalised rotational door
   * (Maitra & Al-Attar 2024, \S 3.8): on this class it IS the
   * mass-weighted gauge — the displacement mesh holds the solid alone,
   * so the solid restriction of the Tisserand condition (forced with an
   * eliminated fluid, whose relative angular momentum is pure
   * relabelling) is automatic. A named alias for the rotational door's
   * reading of SetMassWeightedGauge(). */
  void SetTisserandGauge(bool on = true) { SetMassWeightedGauge(on); }

  /** @brief The model's whole-body inertia tensor
   * @f$\int\rho\,(|x|^2\mathbf 1 - x\otimes x)\dV@f$: the solid's
   * density over the displacement SubMesh plus every fluid region's
   * hydrostatic density over the parent's fluid elements (3-D). */
  mfem::DenseMatrix ModelInertiaTensor();

  /**
   * @brief The GENERALISED rotational door (Maitra & Al-Attar 2024):
   * the traditional border with D built from the model's OWN inertia
   * (ModelInertiaTensor, whole-body), the displacement pinned by the
   * Tisserand gauge and @f$\Omega@f$ along a principal axis — as on
   * the referential class, which this mirrors; the mixed class's
   * hydrostatic natural reference admits it on rotating hydrostatic
   * figures, where the model inertia is realistic. Verifies the
   * principal-axis and non-degeneracy conditions (a near-spherical
   * model has no finite wander response of its own — use the
   * input-moments overload, whose uniqueness the gauge supplies
   * equally), enables SetTisserandGauge() and dispatches to the same
   * border, including the level border's centrifugal cross-block.
   */
  void SetRotation(mfem::real_t Omega);

  /** @brief Replace the background potential and mark the operator stale. */
  void SetBackgroundPotential(mfem::Coefficient& phi0);

  /**
   * @brief Assemble the gravity term @f$\tfrac12\rho\,v\cdot\grad(u\cdot
   * \grad\Phi_0)@f$ (and its transpose) by the product rule with this
   * Hessian of the background potential, @f$H_{kl} = \partial_k\partial_l
   * \Phi_0@f$ (an analytic one, say), instead of the default below.
   * Differentiating the nodal interpolant of @f$u\cdot\grad\Phi_0@f$
   * (DomainVectorGradVectorIntegrator's own default) limits the
   * energy-norm accuracy of a gravitating solve to second order whatever
   * the element order (benchmarks/elastic/manufactured); with a Hessian
   * the rates are optimal. Call before the first assembly
   * (AssembleForce()); not owned; nullptr selects the interpolant.
   */
  void SetBackgroundHessian(mfem::MatrixCoefficient* hessian);

  /** @brief THE DEFAULT: SetBackgroundHessian() with
   * the Hessian of the discrete background potential itself
   * (HessianGridFunctionCoefficient on its shadow), accurate to one
   * order below the potential space. With the potential space at the
   * displacement's order the stress converges at the optimal rate and
   * the displacement one order below it (held by the gradient of the
   * projected @f$\Phi_0@f$); one order above, both are optimal, at about
   * twice the cost (the potential unknowns triple). The Hessian itself
   * costs 10-15 % of a solve. SetBackgroundHessian(nullptr) restores
   * the interpolant. */
  void UseDiscreteBackgroundHessian();

  /**
   * @brief Project out the rigid rotations of the solid region(s) with the
   * given SubMesh attributes (a solid inner core enclosed by fluid), which
   * are near-null vectors when density and background potential are
   * invariant under those rotations. May be called at any time before or
   * between solves; translations of the region are never projected.
   */
  void AddRegionRotations(const mfem::Array<int>& solid_attributes);

  // --- outputs --------------------------------------------------------------

  mfem::FiniteElementSpace& PotentialSpace() { return *fes_phi_; }

  /** @brief Potential perturbation on the ball. */
  const mfem::GridFunction& Potential() const { return *phi_; }

  /** @brief Potential perturbation restricted to the body (shadow space). */
  const mfem::GridFunction& PotentialOnBody() const { return *phi_shadow_; }
  /** @brief The shadow of the potential space on the body's SubMesh. */
  mfem::FiniteElementSpace& PotentialSpaceOnBody() { return *shadow_phi_; }
  /**
   * @brief The potential of the assembled potential loads (the surface mass
   * loads) on their own, as if the body were not there: the Laplace-DtN
   * equation solved for the potential load, without the displacement and
   * without the fluid mass term, both of which are the body's response. On
   * the shadow space. For load Love numbers this is the load's own
   * potential on the same discretisation as the solution. Call after
   * AssembleForce(); returns the inner solver's convergence.
   */
  bool SolveLoadPotential(mfem::GridFunction& phi_body);

  const mfem::GridFunction& BackgroundPotential() const { return *phi0_; }
  const mfem::GridFunction& BackgroundPotentialOnBody() const {
    return *phi0_shadow_;
  }

  /** @brief @f$\nabla\Phi_0@f$ on the body, as used in the operator. */
  mfem::VectorCoefficient& BackgroundGravity() const {
    return *grad_phi0_shadow_;
  }

  const PoissonDtNOperator& DtN() const { return *dtn_; }

  /** @brief The coupling operator @f$C@f$ (potential true dofs to
   * displacement true dofs) of the weak form. */
  const mfem::Operator& Coupling() const { return *C_op_; }

  /** @brief The potential block @f$A_{\phi\phi} = (K + \mathrm{DtN})/4\pi G
   * + M_F@f$ on true dofs. */
  const mfem::Operator& PotentialOperator() const { return *A_phiphi_; }

  /** @brief One of the lowest generalised eigenpairs of the Schur
   * complement on the complement of the rigid modes (SchurEigenvalues()). */
  struct SchurEigenvalue {
    mfem::real_t value;     ///< @f$\lambda@f$ in @f$S x = \lambda M x@f$
    mfem::real_t residual;  ///< @f$\|S x - \lambda M x\| / \|\lambda M x\|@f$
    /// @f$\|x\|_M@f$ restricted to the elements of the attributes given,
    /// over @f$\|x\|_M@f$: where the mode lives (0 if none were given).
    mfem::real_t region_fraction;
  };
  /**
   * @brief Global gravitational stability, measured: the lowest
   * generalised eigenvalues of the Schur complement
   * @f$S = A_{uu} - C A_{\phi\phi}^{-1} C^T@f$ against the unit vector mass
   * @f$M@f$ on the displacement space, on the complement of the rigid
   * modes. LOBPCG finds the @p nev lowest modes of the operator as
   * assembled (the current effective modulus, the fluid treatment and the
   * water-load border excluded; the solver's own SPD preconditioner,
   * SetPreconditionerFullOperator); the rigid modes, which come out near
   * zero up to discretisation and mix with their neighbours, are then
   * projected out of the converged subspace and the Rayleigh-Ritz values
   * on what remains are returned, lowest first, with each one's residual
   * and its mass fraction on @p region (e.g. the fluid attributes, to tell
   * a fluid-core mode from a mantle one). The body is globally stable iff
   * the first value is positive. Units: those of @f$\mu/(\rho L^2)@f$ in the
   * problem's non-dimensionalisation. Parallel builds only; a diagnostic,
   * O(nev) operator applications (one potential solve each) per LOBPCG
   * iteration.
   */
  std::vector<SchurEigenvalue> SchurEigenvalues(
      int nev, int max_iter = 400, mfem::real_t tol = 1e-8,
      const mfem::Array<int>* region = nullptr);

  /** @brief The potential load @f$\ell_\phi@f$ of the last AssembleForce()
   * on true dofs (tidal part and 2-D compatibility included). */
  const mfem::Vector& PotentialLoad() const { return B_phi_; }
  /** @brief The uniform-term (mass) row datum of the last AssembleForce():
   * @f$\int\sigma_{data}\,dS@f$ of the water load's data (0 without
   * SetWaterLoad()); global in parallel, AddBorderForce() increments
   * excluded. */
  mfem::real_t UniformRowLoad() const { return sea_Sd_; }
  /** @brief The angular-velocity row data of the last AssembleForce():
   * @f$-\int\sigma\,\Pi\psi_k\,dS@f$ over every registered surface
   * load, @f$\Pi\psi_k@f$ the interpolant of UnitCentrifugalPotential(k)
   * on the potential space (empty without SetRotation()); global in
   * parallel, AddBorderForce() increments excluded. */
  const mfem::Vector& AngularVelocityRowLoad() const { return rot_r_; }
  const SubMeshDofInjection& Injection() const { return *injection_; }
  mfem::real_t GravitationalConstant() const { return G_; }
  mfem::Coefficient& Density() const { return *rho_; }

  /** @brief Iterations of the outer solver in the last Solve(). */
  int LastOuterIterations() const { return outer_its_; }

  /** @brief Inner potential-solve iterations accumulated over the last
   * Solve() (zero for BlockMINRES). */
  int LastInnerIterations() const { return inner_its_; }

  /**
   * @brief Diagnostic: how well the discretisation preserves the rigid-body
   * null space. Returns, for each rigid mode @f$u_r@f$ (translations then
   * rotations), @f$\|S u_r\| / (\|A_{uu}\|_{\max} \|u_r\|)@f$ with
   * @f$S@f$ the displacement Schur complement; zero for the continuous
   * problem, and decreasing with refinement for the discrete one. The
   * rigid modes are unit vectors in the Euclidean true-dof norm. Assembles
   * the operator if needed; costs one inner solve per mode.
   */
  std::vector<mfem::real_t> RigidModeResiduals();

  /** @brief The residual of RigidModeResiduals() for an arbitrary true-dof
   * displacement @p u (normalised by its norm): @f$\|S u\| /
   * (\|A_{uu}\|_{\max} \|u\|)@f$. */
  mfem::real_t ModeResidual(const mfem::Vector& u);

  /** @brief Rigid-body modes (orthonormal, true dofs), translations then
   * rotations then any region rotations; the null space projected out of
   * the displacement. */
  const NullSpaceProjector& RigidModes() const { return *projector_u_; }

  /**
   * @brief Diagnostic: the extreme Ritz values of the potential block
   * @f$A_{\phi\phi} = (K + \mathrm{DtN})/4\pi G + M_F@f$ (Euclidean
   * inner product) after @p lanczos_steps Lanczos steps from a fixed
   * pseudo-random start. Returns the smallest; the largest is stored in
   * @p largest when given. In 2-D the constant (projected out of every
   * potential solve) is deflated. Negative means the fluid mass term has
   * made the block indefinite (the inner CG solves then cannot be trusted).
   */
  mfem::real_t PotentialBlockMinEigenvalue(int lanczos_steps = 40,
                                           mfem::real_t* largest = nullptr);

  bool HasFluidRegions() const { return !fluids_.empty(); }
  const std::vector<FluidRegion>& FluidRegions() const { return fluids_; }

  // --- interface overrides --------------------------------------------------

  void AssembleForce(mfem::real_t t) override;

  /** @brief Registers "displacement", "potential" and
   * "background_potential" (the latter two on the body). */
  void RegisterFields(mfem::DataCollection& dc) override;

  /** @brief Gauged-fluid mode requires an empty FluidRegion list (the
   * fluid lives inside the displacement SubMesh; see the class notes):
   * verified here, on the engine's configuration hook. */
  void ConfigureFluidOperator(const mfem::Array<int>& marker,
                              mfem::Coefficient& mu, mfem::real_t epsilon,
                              GaugePenalty form,
                              Diffeomorphism* map) override;

 public:
  /**
   * @brief With SetMatrixFree(): the potential's preconditioner as a
   * MatrixFreePMultigrid of its shifted Laplacian (DiffusionMassIntegrator)
   * in place of the AMG on that matrix. Off by default: measured on
   * Love-number runs at orders 3 to 5 it takes a tenth fewer iterations
   * and no less time, and more time where the kernels are not compiled
   * for the machine; what it saves is the matrix. 3-D.
   */
  void SetPotentialPreconditionerMatrixFree(bool on) {
    potential_matrix_free_ = on;
    MarkOperatorDirty();
  }

 protected:
  void SetupSolver(mfem::OperatorHandle& A) override;
  /// The elastic tensor form and the gravity terms as one integrator
  /// (GravitatingElasticityIntegrator); solid bodies.
  std::unique_ptr<mfem::BilinearFormIntegrator> MakeMatrixFreeStiffness()
      override;
  bool SolveLinearSystem(const mfem::Vector& B, mfem::Vector& X) override;

  /** @brief The system solve without the water-load border (the body of
   * SolveLinearSystem() before SetWaterLoad()). */
  bool SolveUnbordered(const mfem::Vector& B, mfem::Vector& X);
  // The pressure split (SetPressureSplitSolver) on the gravitating solve:
  // the (u, p, phi) block MINRES, built beside the (u, phi) stack.
  bool SupportsPressureSplit() const override { return true; }
  const NullSpaceProjector* PressureSplitNullSpace() override {
    return projector_u_.get();
  }
  bool PressureSplitInClassSolve() const override { return true; }
  void SetupSplitMinres(mfem::OperatorHandle& A);
  bool SolveSplitBlock(const mfem::Vector& B, mfem::Vector& X);
  bool SolveBorderedMonolithic(const std::vector<mfem::Vector>& Bu,
                               const std::vector<mfem::Vector>& Bphi,
                               const mfem::DenseMatrix& Db,
                               const mfem::Vector& r,
                               const mfem::Vector& B_in, mfem::Vector& X);

 private:
  /** @brief @f$S x = A_{uu} x - C A_{\phi\phi}^{-1} C^T x@f$. */
  class SchurOperator : public mfem::Operator {
   public:
    SchurOperator(const LinearQuasiStaticMixedSelfGravitatingProblem& p,
                  const mfem::Operator& A_uu);
    void Mult(const mfem::Vector& x, mfem::Vector& y) const override;

   private:
    const LinearQuasiStaticMixedSelfGravitatingProblem* p_;
    const mfem::Operator* A_uu_;
    mutable mfem::Vector t_, w_, cw_;
  };

  void SetupPotentialOperators();
  void SetupPotentialPreconditioner();
  void SetupPotentialSolver();
  void SetupFluidMass();
  void SetupCoupling();
  void SetupGravityIntegrators();
  void SetupRigidModes();
  void SetupCoupledNullSpace();
  void ComputeBackgroundPotential(mfem::Coefficient* phi0);
  void SetupSchur(mfem::OperatorHandle& A);
  void SetupMinres(mfem::OperatorHandle& A);

  /** @brief Cold-started inner solve of @f$A_{\phi\phi} x = b@f$ on true
   * dofs; returns convergence, accumulates inner_its_. */
  bool SolvePotential(const mfem::Vector& b, mfem::Vector& x) const;

  /** @brief Dual L-vector of @p fes to true dofs (P^T). */
  void ToTrueDofs(const mfem::FiniteElementSpace& fes, const mfem::Vector& L,
                  mfem::Vector& T) const;

  /** @brief In 2-D: make a potential load compatible with the constant. */
  void MakeCompatible(mfem::Vector& B_phi) const;
  /** @brief Whether the border's columns take MakeCompatible(): not with
   * a border of the eliminated fluid regions, whose operator sees the
   * potential's constant. */
  bool GaugeBorderColumns() const;

  /** @brief Push true-dof potential @p Phi into phi_ and phi_shadow_. */
  void DistributePotential(const mfem::Vector& Phi);

  /** @brief Interpolate the tidal potential at the current time and form
   * its loads C Psi and M_F Psi on true dofs. */
  void AssembleTidalLoad();

  /** @brief @f$\rho_F@f$ on the interfaces of region @p f (its
   * interface_density or density). */
  mfem::Coefficient& InterfaceDensity(const FluidRegion& f) const {
    return f.interface_density ? *f.interface_density : *f.density;
  }

  bool ParallelPotential() const;

  // geometry and spaces
  int dim_;
  mfem::FiniteElementSpace* fes_phi_;
#ifdef MFEM_USE_MPI
  mfem::ParFiniteElementSpace* pfes_phi_ = nullptr;
#endif
  std::unique_ptr<mfem::FiniteElementSpace> shadow_phi_;
  std::unique_ptr<SubMeshDofInjection> injection_;

  // physics
  mfem::Coefficient* rho_;
  mfem::real_t G_, four_pi_G_;
  int dtn_degree_;
  // Declared before shift_coef_: the constructor initialises
  // shift_coef_ from shift_, and members initialise in declaration
  // order.
  mfem::real_t shift_ = 1e-3;
  mfem::ConstantCoefficient one_, inv_four_pi_G_, shift_coef_;
  // SetPotentialPreconditionerMatrixFree(), and whether the potential's
  // preconditioner as it stands was made with no matrix: SetupSolver()
  // makes it again when the choice has changed.
  bool potential_matrix_free_ = false;
  bool operators_matrix_free_ = false;
  // Options::quadrature_excess of the operators with no matrix.
  int operators_quadrature_excess_ = -1;
  bool potential_prec_matrix_free_ = false;
  std::unique_ptr<mfem::ProductCoefficient> half_rho_, minus_half_rho_;
  std::unique_ptr<mfem::ScalarVectorProductCoefficient> minus_half_rho_grad_;

  // potential fields
  std::unique_ptr<mfem::GridFunction> phi0_, phi0_shadow_, phi_, phi_shadow_;
  std::unique_ptr<mfem::GradientGridFunctionCoefficient> grad_phi0_,
      grad_phi0_shadow_;
  mfem::Vector Phi_true_;

  // fluid regions
  std::vector<FluidRegion> fluids_;
  std::list<mfem::Array<int>> fluid_markers_;  ///< parent-attribute markers
  /// Coefficients owned by the CMB-approximation treatments, applied once
  /// in the constructor (never cleared: fluids_ points into them).
  std::vector<std::unique_ptr<mfem::Coefficient>> treatment_coefs_;
  std::vector<std::unique_ptr<mfem::Coefficient>> fluid_coefs_;
  std::unique_ptr<mfem::L2_FECollection> l2_fec_;
  std::unique_ptr<mfem::FiniteElementSpace> l2_fes_;
  std::vector<std::unique_ptr<mfem::GridFunction>> rho_fluid_l2_;
  std::unique_ptr<BoundaryNormalDotCoefficient> m_dot_grad_phi0_;

  // potential operators: A_lap = (K + DtN)/4piG; A_phiphi = A_lap + M_F
  std::unique_ptr<PoissonDtNOperator> dtn_;
#ifdef MFEM_USE_MPI
  std::unique_ptr<mfem::RAPOperator> dtn_rap_;
#endif
  const mfem::Operator* dtn_op_ = nullptr;
  std::unique_ptr<mfem::BilinearForm> k_phi_form_, k_shift_form_,
      m_fluid_form_;
  mfem::OperatorHandle K_phi_, K_shift_, M_fluid_;
  std::unique_ptr<mfem::SumOperator> A_lap_, A_full_;
  mfem::Operator* A_phiphi_ = nullptr;
  std::unique_ptr<mfem::Solver> prec_phi_;
  std::unique_ptr<mfem::CGSolver> cg_phi_;
  // 2-D: the constant is projected out, CG runs on P A_phiphi P with the
  // preconditioner P M P.
  std::unique_ptr<NullSpaceProjector> projector_c_;
  std::unique_ptr<ProjectedOperator> projected_phi_op_;
  std::unique_ptr<ProjectedSolver> projected_phi_, projected_prec_phi_;
  mfem::Solver* phi_solver_ = nullptr;

  // coupling C (trial phi on B, test u on M) and its transpose, true dofs
  std::unique_ptr<mfem::MixedBilinearForm> c_form_;
  mfem::OperatorHandle C_;
  std::unique_ptr<mfem::Operator> C_owned_, Ct_owned_;
  const mfem::Operator* C_op_ = nullptr;
  const mfem::Operator* Ct_op_ = nullptr;

  // loads
  std::unique_ptr<mfem::LinearForm> b_phi_;
  mfem::Vector B_phi_;
  std::list<mfem::Array<int>> load_markers_;
  std::vector<std::unique_ptr<mfem::Coefficient>> load_coefs_;
  std::vector<std::unique_ptr<mfem::VectorCoefficient>> load_vcoefs_;
  mfem::Coefficient* psi_ = nullptr;
  std::unique_ptr<mfem::GridFunction> psi_gf_;
  mfem::Vector Psi_true_, tidal_u_, B_eff_;

  // The water-load feedback (SetWaterLoad): the ocean weight, its
  // derived coefficients (kept alive), the sea phi-phi boundary matrix
  // summed onto the potential block, the Phi_g border vectors
  // (c = int w tau' dS on each row; the compatibilised phi copy is the
  // inner-solve rhs in 2-D), the mass-row scalars and the last solve's
  // uniform term.
  bool sea_enabled_ = false;
  mfem::Coefficient* sea_w_ = nullptr;
  mfem::Coefficient* sea_sigma_data_ = nullptr;
  mfem::Array<int> sea_marker_;
  std::vector<std::unique_ptr<mfem::Coefficient>> sea_coefs_;
  std::unique_ptr<mfem::BilinearForm> sea_phiphi_form_;
  mfem::OperatorHandle S_sea_;
  std::unique_ptr<mfem::SumOperator> A_sea_sum_;
  mfem::Vector sea_cu_, sea_cphi_, sea_cphi_compat_;
  mfem::real_t sea_m_ = 0.0, sea_Sd_ = 0.0, phi_g_ = 0.0;
  mfem::real_t border_r0_add_ = 0.0;   ///< AddBorderForce, uniform row
  mfem::Vector border_rot_add_;        ///< AddBorderForce, omega rows
  mfem::Vector sea_yu_, sea_yphi_;

  // The rotational border (SetRotation): the unit centrifugal
  // potentials, the inertia matrix, the water cross-column vectors and
  // surface couplings (built when both features are on), the omega-row
  // data of the current assembly, and the last solve's omega.
  bool rot_enabled_ = false;
  mfem::real_t rot_Omega_ = 0.0;
  mfem::DenseMatrix rot_D_;
  std::vector<std::unique_ptr<mfem::Coefficient>> rot_psi_;
  std::unique_ptr<mfem::Coefficient> rot_psi_total_;
  std::vector<mfem::Vector> rot_cpsi_u_, rot_cpsi_phi_;
  mfem::DenseMatrix rot_Pw_;   ///< int w psi_k psi_j dS
  mfem::Vector rot_mpsi_;     ///< int w psi_k dS
  mfem::Vector rot_r_;        ///< -int sigma psi_k dS per assembly
  // Load-independent rotation border data, valid while
  // rot_cache_version_ equals OperatorVersion(): the columns (with the
  // water psi columns already subtracted) and the psi-psi fluid block.
  std::vector<mfem::Vector> rot_Bu_, rot_Bphi_;
  mfem::DenseMatrix rot_TT_;
  /// The border's centrifugal cross-block per region: the nu columns
  /// against the psi interpolants, cached with the rotation columns.
  std::vector<mfem::DenseMatrix> rot_level_nu_;
  int rot_cache_version_ = -1;
  mfem::Vector omega_;
  // The shared elimination engine (bordered.hpp): it owns the
  // border-column cache — the unit responses K^-1 B_j are
  // load-independent, so across solves with an unchanged operator
  // (viscoelastic steps at fixed effective modulus, Picard passes
  // between refreshes) they are reused rather than re-solved, the
  // dominant cost of the bordered solve.
  std::unique_ptr<BorderedElimination> border_elim_;
  bool monolithic_border_ = false;

  // The Picard-border route (SetPicardBorder): block Gauss-Seidel over
  // the same assembled border data, with the scalars warm-started from
  // the previous solve through phi_g_/omega_.
  bool picard_border_ = false;
  mfem::real_t picard_tol_ = 1e-10;
  int picard_max_ = 50;
  int picard_passes_ = 0;
  /** The Gauss-Seidel loop; false only on a base-solve failure (a
   * non-converged loop falls back to the elimination inside
   * SolveLinearSystem instead). */
  bool SolveBorderedPicard(const std::vector<mfem::Vector>& Bu,
                           const std::vector<mfem::Vector>& Bphi,
                           const mfem::DenseMatrix& Db,
                           const mfem::Vector& r, const mfem::Vector& B_in,
                           mfem::Vector& X, bool& converged);

  /** @brief Rebuild the water-rotation cross data (both features on). */
  void BuildBorderCrossData();
  /** @brief (Re)build the water phi-phi boundary block and rewire the
   * potential operator/solver. */
  void BuildWaterPhiPhi();
  /** @brief (Re)build the Phi_g border vectors and the mass-row scale. */
  void BuildWaterBorder();
  mfem::Operator* sea_phiphi_base_ = nullptr;
  /** The mass-row data form int sigma_data dS (built on first use). */
  std::unique_ptr<mfem::LinearForm> sea_mass_form_;
  /** @brief The surface-mass column of density @p s: the tau'-pairing
   * vectors on the two rows. */
  void BuildSurfaceMassColumn(mfem::Coefficient& s, mfem::Vector& cu,
                              mfem::Vector& cphi);
  /** @brief @f$\int_{\partial M} f\,dS@f$ over the water marker. */
  mfem::real_t SurfaceIntegralOnMarker(mfem::Coefficient& f);

  // 2-D compatibility
  mfem::Vector ones_, L_outer_;
  mfem::real_t outer_length_ = 0.0;

  // null spaces
  std::unique_ptr<NullSpaceProjector> projector_u_, projector_block_;
  bool mass_gauge_ = false;
  std::unique_ptr<mfem::BilinearForm> gauge_form_;
  mfem::OperatorHandle gauge_M_;                   ///< rho-weighted mass
  std::unique_ptr<mfem::BlockOperator> gauge_block_;  ///< diag(M, 0)
  int num_global_modes_ = 0;

  // outer solvers
  SolverType type_ = SolverType::BlockMINRES;
  std::unique_ptr<SchurOperator> schur_;
  std::unique_ptr<ProjectedOperator> projected_op_;
  std::unique_ptr<ProjectedSolver> projected_;
  mfem::Array<int> offsets_;
  std::unique_ptr<mfem::BlockOperator> block_op_;
  std::unique_ptr<mfem::BlockDiagonalPreconditioner> block_prec_;
  DomainVectorGradVectorIntegrator* grav_g1_ = nullptr;  // owned by the form
  std::unique_ptr<mfem::MatrixCoefficient> hess_phi0_shadow_;
  std::unique_ptr<ProjectedSolver> projected_prec_;  ///< P M P, both solvers
  std::unique_ptr<mfem::IterativeSolver> minres_;  ///< MINRES or block CG

  // ---- the level border (SetLevelBorder) ----
  // LevelBorder and its builder live in level_border.hpp, shared with
  // the referential class.
  bool level_enabled_ = false;
  int level_n_ = 0;
  std::vector<LevelBorder> level_;
  /// The background coefficient of the constructor or of the last
  /// SetBackgroundPotential() (null when the class solved for Phi0):
  /// the exact-levels border's Phi0.
  mfem::Coefficient* phi0_coef_ = nullptr;
  /// The exact-levels gradient (SetLevelBorder(levels, true, grad)).
  mfem::VectorCoefficient* level_grad_phi0_ = nullptr;
  /// AddLevelBorderForce data per region, in the border's local
  /// ordering (U | s | nu | lambda); empty when none since the last
  /// AssembleForce().
  std::vector<mfem::Vector> level_add_;
  std::vector<mfem::Coefficient*> fluid_rho_prime_;  ///< per region
  std::vector<std::unique_ptr<mfem::Coefficient>> level_coefs_;
  void BuildLevelBorders();

  // ---- the profile border (SetProfileBorder) ----
  // ProfileBorder and its builder live in profile_border.hpp.
  bool profile_enabled_ = false;
  std::vector<ProfileBorder> profile_;
  /// The border's centrifugal cross-block per region: the potential
  /// columns against the psi interpolants, cached with the rotation
  /// columns.
  std::vector<mfem::DenseMatrix> rot_profile_;

  // ---- KKT gauge (EnableGaugeKKT): the doubled saddle solver ----
  bool gauge_kkt_ = false;
  mfem::Array<int> offsets_kkt4_;
  std::unique_ptr<NullSpaceProjector> projector_kkt4_;
  std::unique_ptr<mfem::BlockOperator> block_op_kkt4_;
  std::unique_ptr<mfem::BlockDiagonalPreconditioner> block_prec_kkt4_;
  std::unique_ptr<ProjectedOperator> projected_op_kkt4_;
  std::unique_ptr<ProjectedSolver> projected_kkt4_, projected_prec_kkt4_;
  std::unique_ptr<mfem::MINRESSolver> minres_kkt4_;
  std::unique_ptr<mfem::BlockVector> Xk4_, Bk4_;
  bool kkt_mgw_ = false;
  std::unique_ptr<mfem::Solver> prec_clean_u_;  ///< on the CLEAN A_uu
  std::unique_ptr<mfem::Solver> prec_vu_;       ///< MGW composite
  void SetupKKTGauge();

  std::unique_ptr<mfem::BlockVector> X_block_, B_block_;
  // The (u, p, phi) split stack (SetupSplitMinres).
  mfem::Array<int> split_offsets_;
  std::unique_ptr<mfem::BilinearForm> split_d_form_;
  mfem::OperatorHandle split_D_;
  mfem::ConstantCoefficient split_zero_{0.0};
#ifdef MFEM_USE_MPI
  std::unique_ptr<mfem::HypreParMatrix> split_A_;
#endif
  std::unique_ptr<mfem::TransposeOperator> split_BT_;
  std::unique_ptr<mfem::BlockOperator> split_op_;
  std::unique_ptr<mfem::BlockDiagonalPreconditioner> split_prec_;
  std::unique_ptr<NullSpaceProjector> split_proj_;
  std::unique_ptr<ProjectedOperator> split_proj_op_;
  std::unique_ptr<ProjectedSolver> split_proj_prec_, split_outer_;
  std::unique_ptr<mfem::MINRESSolver> split_minres_;
  std::unique_ptr<mfem::BlockVector> split_X_, split_B_;
  mfem::Vector rhs_s_, w_;

  // tolerances and statistics
  mfem::real_t inner_rel_tol_ = 1e-13;
  bool inner_tol_set_ = false;
  mfem::IterativeSolver::PrintLevel inner_print_level_ =
      mfem::IterativeSolver::PrintLevel();
  int outer_its_ = 0;
  mutable int inner_its_ = 0;
};

}  // namespace Calidore
