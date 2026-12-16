/**
 * @file equilibrium_potential.hpp
 * @brief The equilibrium potential of a body whose fluid regions are
 * hydrostatic with given pressure profiles.
 *
 * With the density of the solid parts @f$S@f$ given by position and that
 * of each fluid region @f$\Omega@f$ by the level of the potential
 * (PressureProfile), the potential @f$\zeta@f$ solves the semilinear
 * problem
 * @f[
 *   \int \nabla\zeta\cdot\nabla\chi\,dV + \langle \mathrm{DtN}\,\zeta,
 *   \chi\rangle + 4\pi G\Bigl[\int_S \rho\,\chi\,dV
 *   + \int_\Omega \hat\rho(\zeta)\,\chi\,dV\Bigr] = 0
 * @f]
 * for every test function @f$\chi@f$, which is the stationarity of
 * @f[
 *   \tfrac12\int|\nabla\zeta|^2\,dV + \tfrac12\langle\mathrm{DtN}\,\zeta,
 *   \zeta\rangle + 4\pi G\Bigl[\int_S\rho\,\zeta\,dV
 *   - \int_\Omega\Pi(\zeta)\,dV\Bigr].
 * @f]
 * It is solved by Newton's method, whose tangent adds
 * @f$4\pi G\int_\Omega\hat\rho'(\zeta)\,\phi\,\chi\,dV@f$ to the Laplace
 * form. The mass of each fluid region is a result.
 *
 * **The start, and the empty region.** The problem can have more than
 * one solution. Where a profile's density reaches zero at a finite level
 * (the free surface of TabulatedProfile's continuation), the potential
 * of the solid parts alone, with a region left empty, is a solution
 * whenever every level it gives the region is above that surface; and
 * Newton's method from a poor start finds it. The solve therefore has no
 * default start: one is given by SetStart() or
 * SetStartFromDensities(), and the potential of any reasonable guess of
 * the body's density serves. After the solve each region is examined,
 * and a result in which the density of a region vanishes anywhere is
 * refused unless EquilibriumPotentialOptions::allow_unfilled is set.
 *
 * **An applied potential.** With SetAppliedPotential() the fluid's level
 * is @f$\zeta + \psi@f$: a rotating body's fluid lies on the level
 * surfaces of the geopotential. The density is then given by the level
 * of the sum, so a constant added to @f$\psi@f$ moves every level and
 * changes the fluid's mass: the same profile with and without the
 * applied potential is not the same fluid. SolveAtFixedMass() holds the
 * fluid's mass instead, and is indifferent to the constant.
 *
 * **Two dimensions.** The constant is null for the DtN operator and the
 * level has no absolute origin. The mean of the potential on the outer
 * circle is given (EquilibriumPotentialOptions::boundary_mean) and the
 * equation holds for the test functions of zero mean there; the
 * multiplier of the condition is the monopole's flux.
 *
 * **A mapped body.** With a mapping @f$\boldsymbol\xi@f$ of the mesh onto
 * the body (the identity on the outer sphere) the forms are pulled back:
 * the Laplace form with @f$J F^{-1}F^{-T}@f$ and the fluid's terms with
 * @f$J@f$. The solid's density is then per unit volume of the mesh, as
 * in the referential classes; the fluid's is the physical one, a
 * function of the level.
 *
 * Every form is on one quadrature rule, of order @f$2p@f$ plus the
 * excess given at construction. That makes the energy,
 * the residual and the tangent derivatives of one another, and a mapped
 * problem with its mapping interpolated on the mesh's nodes the same
 * discrete problem as the one on the moved mesh.
 */

#pragma once

#include <memory>
#include <vector>

#include "mfem.hpp"
#include "Calidore/mappings.hpp"
#include "Calidore/poisson.hpp"
#include "Calidore/fluid_equation_of_state.hpp"
#include "Calidore/pressure_profile.hpp"

namespace Calidore {

/** @brief A fluid region of a EquilibriumPotential. */
struct ProfileRegion {
  /// Domain attributes of the region.
  mfem::Array<int> attributes;
  /// The region's profile; not owned.
  const PressureProfile* profile = nullptr;
  /// For a deformation problem: the degree of the polynomial in the
  /// level that the change of the region's Bernoulli function is. Zero
  /// is one constant, the whole of it for a neutral region; a stably
  /// stratified region takes more (five to seven coefficients reach the
  /// accuracy of a mesh). The equilibrium state does not read it.
  int degree = 0;
  /// For a stratified region (degree above zero) at finite amplitude
  /// (QuasiStaticSelfGravitatingProblem): the fluid's equation of state;
  /// not owned. Null takes the one the profile and its bulk modulus
  /// give (HomotheticEquationOfState), continued beyond the pressures
  /// of the reference state with the derivatives below.
  const FluidEquationOfState* equation_of_state = nullptr;
  /// The pressure derivative of the fluid's bulk modulus beyond the
  /// reference's highest pressure and beyond its lowest, for the
  /// equation of state made from the profile; zero is the profile's
  /// own (HomotheticEquationOfState).
  mfem::real_t continuation_high_pressure = 0.0;
  mfem::real_t continuation_low_pressure = 0.0;
  /// For a region at finite amplitude: levels at which its
  /// stratification changes. The region is then a stack of layers, the
  /// intervals of its reference levels between those of them that lie
  /// within its range; each is neutral, with one constant, or
  /// stratified, with a polynomial of the degree, by the mean excess of
  /// its Bullen parameter over one, and the change of the Bernoulli
  /// function is continuous across them. In any order.
  std::vector<mfem::real_t> breaks;
  /// A layer is neutral when that mean excess is within this of zero.
  /// One below it by more is unstable, and refused.
  mfem::real_t neutral_tolerance = 1e-4;
  /// For a region with a degree above zero: find layers from the
  /// profile as well. Its levels are surveyed in this many bins, each
  /// neutral or stratified by its excess, and a break is put where the
  /// kind changes (found between the two bins by bisection of the
  /// excess against the tolerance), unless one of `breaks` is within a
  /// quarter of a bin of it and marks it already. Zero: no survey, the
  /// breaks are those given. The breaks so found are where the profile
  /// puts them, not where the mesh has its interfaces: a layer's
  /// boundary that cuts through elements costs accuracy, and breaks
  /// given at interfaces of the mesh are the better practice where the
  /// model has them (a model's fluid can be cut there before meshing).
  int survey_bins = 0;

  /// Whether the region has more than the one number of a neutral
  /// region: a degree above zero, or breaks.
  bool Stratified() const { return degree > 0 || !breaks.empty(); }
};

/**
 * @brief A stratified region made ready for a deformation problem: the
 * equation of state (its own, when the region does not give one), the
 * layers with the basis of the change of the Bernoulli function, and
 * the fluid as a profile at given coefficients, zero at first.
 */
struct StratifiedRegion {
  std::unique_ptr<FluidEquationOfState> equation_of_state;
  std::unique_ptr<LayeredBernoulliBasis> basis;
  std::unique_ptr<StratifiedProfile> profile;
};

/**
 * @brief Makes a StratifiedRegion of a region and the range of its
 * levels in the reference state.
 *
 * The labels are those levels (the region's equation of state's own
 * when it gives one, which must hold them). The layers are the labels'
 * intervals between the region's breaks that lie within them, each
 * neutral, with one constant, when the mean excess of its Bullen
 * parameter over one is within the region's tolerance of zero, and
 * otherwise stratified, with a polynomial of the region's degree; an
 * unstable layer is refused. A region without breaks is one layer,
 * unless it asks for the survey (ProfileRegion::survey_bins), which
 * finds breaks from the profile's excess, further to any given.
 *
 * Every point at which a form of the fluid is evaluated must have its
 * level within the range given: one outside takes the extreme label,
 * and the border loses its part there.
 *
 * @param index The region's number, for the messages.
 */
StratifiedRegion MakeStratifiedRegion(const ProfileRegion& region,
                                      mfem::real_t lowest_level,
                                      mfem::real_t highest_level, int index);

/** @brief Options of a EquilibriumPotential. */
struct EquilibriumPotentialOptions {
  /// Newton stops when the correction is this small relative to the
  /// potential (norms of the true dofs).
  mfem::real_t newton_rel_tol = 1e-11;
  int newton_max = 30;
  /// Of the conjugate gradients of each Newton step.
  mfem::real_t linear_rel_tol = 1e-12;
  int linear_max = 10000;
  /// The preconditioner of those is multigrid (in parallel) on the
  /// Laplace form with two terms added, either of which makes it
  /// definite: this multiple of the mass matrix, and this multiple of
  /// the outer sphere's mass matrix over its radius. The second is the
  /// DtN operator's own action on a potential that is constant on the
  /// sphere, and with it the preconditioner knows of the exterior, which
  /// the first does not. Read at the first solve.
  mfem::real_t preconditioner_mass = 0.01;
  mfem::real_t preconditioner_boundary = 0.0;
  /// The multigrid's strength threshold and its levels of aggressive
  /// coarsening; negative leaves each as mfem sets it (0.25 and one
  /// level).
  mfem::real_t multigrid_strength = -1.0;
  int multigrid_aggressive_levels = -1;
  /// Two dimensions: the mean of the potential on the outer circle.
  mfem::real_t boundary_mean = 0.0;
  /// Accept a solution in which the density of a fluid region vanishes
  /// somewhere: a region that is empty or partly empty.
  bool allow_unfilled = false;
  /// 1 prints each Newton step on the root.
  int print_level = 0;
};

/** @brief What a EquilibriumPotential found in one fluid region. */
struct ProfileRegionReport {
  mfem::real_t mass = 0.0;
  mfem::real_t volume = 0.0;
  /// The volume on which the density is zero.
  mfem::real_t empty_volume = 0.0;
  /// The range of the level over the region.
  mfem::real_t lowest_level = 0.0, highest_level = 0.0;
  bool Filled() const { return empty_volume == 0.0; }
};

/** @brief The record of EquilibriumPotential::Solve(). */
struct EquilibriumPotentialReport {
  /// Newton's method met its tolerance.
  bool converged = false;
  /// The density vanishes nowhere in any fluid region.
  bool filled = false;
  /// Relative size of each Newton correction.
  std::vector<mfem::real_t> corrections;
  /// Norm of the residual before each step and, if converged, after the
  /// last.
  std::vector<mfem::real_t> residuals;
  /// Conjugate-gradient iterations of each step.
  std::vector<int> linear_iterations;
  /// One per region, in the order given.
  std::vector<ProfileRegionReport> regions;
};

/**
 * @brief The equilibrium potential of a body with hydrostatic fluid
 * regions given by profile. See the file's description.
 *
 * Serial or parallel by the space given.
 */
class EquilibriumPotential {
 public:
  /**
   * @param fes The potential's space, on the whole mesh (the body and
   * its buffer, with a spherical outer boundary).
   * @param rho_solid The density of the solid parts; read outside the
   * fluid regions only, where it must vanish in the buffer. Per unit
   * volume of the mesh when there is a mapping.
   * @param regions The fluid regions.
   * @param G The gravitational constant.
   * @param dtn_degree The degree of the DtN operator's harmonics.
   * @param map A mapping of the mesh onto the body, or null. Not owned.
   * @param quadrature_excess Every form is on the rule of order 2p plus
   * this.
   */
  EquilibriumPotential(mfem::FiniteElementSpace& fes,
                     mfem::Coefficient& rho_solid,
                     std::vector<ProfileRegion> regions, mfem::real_t G,
                     int dtn_degree, Diffeomorphism* map = nullptr,
                     int quadrature_excess = 2);
  ~EquilibriumPotential();

  EquilibriumPotentialOptions& Options() { return options_; }
  const EquilibriumPotentialOptions& Options() const { return options_; }

  /** @brief Starts the solve from a given potential. */
  void SetStart(const mfem::GridFunction& potential);
  void SetStart(mfem::Coefficient& potential);
  /** @brief Starts the solve from the potential of the solid parts with
   * each fluid region at a uniform density, one for each region in the
   * order given: a rough value of the region's mean density is enough. */
  void SetStartFromDensities(const mfem::Vector& fluid_density);

  /** @brief An applied potential @f$\psi@f$ (the centrifugal potential
   * of a rotating body, say): the fluid is then at rest on the level
   * surfaces of @f$\zeta + \psi@f$, its density
   * @f$\hat\rho(\zeta + \psi)@f$, and the levels reported are those. The
   * potential solved for is still the gravitational one. The energy is
   * given up to the term @f$\int_S\rho\,\psi@f$, which does not depend
   * on it. Not owned; before the solve. With a mapping the coefficient
   * is read at the mesh's point and must be the potential at its image,
   * @f$\psi\circ\boldsymbol\xi@f$ (TransformedFunctionCoefficient). */
  void SetAppliedPotential(mfem::Coefficient& psi);

  /** @brief Newton's method from the start given. True when it converged
   * and every region is filled, or is allowed not to be; Report() has
   * the rest. */
  [[nodiscard]] bool Solve();
  const EquilibriumPotentialReport& Report() const { return report_; }

  /** @brief The potential held: the start, then the result of Solve(). */
  const mfem::GridFunction& Potential() const { return *zeta_; }

  /** @brief @f$4\pi G@f$ times the functional of the file's description
   * at the potential held. */
  mfem::real_t Energy() const;
  /** @brief The first variation of Energy() on the true dofs. With
   * @p compatible, in two dimensions, less the monopole's flux through
   * the outer circle: what the equation for test functions of zero mean
   * there leaves. */
  void Residual(mfem::Vector& r, bool compatible = true) const;
  /** @brief The tangent's action at the potential held, on true dofs. */
  void TangentMult(const mfem::Vector& x, mfem::Vector& y);

  /** @brief What the potential held gives one region. */
  ProfileRegionReport Examine(int region) const;
  /** @brief The volume of a region below each of the levels given, at
   * the potential held: the hypsometry of its levels, smoothed.
   *
   * It is @f$\int_\Omega S((c - \zeta)/w)\,J\,dX@f$ with @f$S@f$ a
   * step from zero to one over @f$[-1, 1]@f$ that is once
   * differentiable (two parabolas): the volume below @f$c@f$ averaged
   * over the levels within @p width of it. The plain count of the rule's
   * points below a level is a staircase, whose derivative a profile
   * built on it would inherit; this is smooth, by the rule's accuracy
   * on a once-differentiable integrand, and differs from the volume
   * below by the square of the width where the hypsometry is smooth.
   *
   * @param levels Any; with an applied potential they are levels of the
   * sum. */
  void VolumeBelow(int region, const std::vector<mfem::real_t>& levels,
                   mfem::real_t width, std::vector<mfem::real_t>& volume) const;
  /** @brief The mass of the whole body at the potential held. */
  mfem::real_t TotalMass() const;

  /** @brief The density of the whole body at the potential held: the
   * solid's, and each fluid's at the level (times @f$J@f$ when there is
   * a mapping). It reads the problem's potential as it then is, and
   * must not outlive the problem. */
  std::unique_ptr<mfem::Coefficient> DensityCoefficient() const;
  /** @brief @f$d\hat\rho/dc@f$ at the level in the fluid regions and
   * zero elsewhere; as DensityCoefficient(). */
  std::unique_ptr<mfem::Coefficient> DensityDerivativeCoefficient() const;

  /** @brief The inner product of two true-dof vectors, over the ranks. */
  mfem::real_t Dot(const mfem::Vector& a, const mfem::Vector& b) const;

 private:
  class Projected;

  bool Root() const;
  const mfem::IntegrationRule* Rule() const;
  mfem::BilinearFormIntegrator* NewDiffusion() const;
  void ToTrue(const mfem::Vector& on_dofs, mfem::Vector& on_true) const;
  void Load(mfem::Coefficient& c, mfem::Vector& on_true) const;
  mfem::real_t Integral(mfem::Coefficient& c) const;
  void AssembleTangent();
  void AssemblePreconditioner() const;
  int SolveLinear(const mfem::Operator& A, const mfem::Vector& b,
                  mfem::Vector& x) const;
  void FixBoundaryMean();

  mfem::FiniteElementSpace* fes_;
#ifdef MFEM_USE_MPI
  mfem::ParFiniteElementSpace* pfes_ = nullptr;
#endif
  mfem::Coefficient* rho_solid_;
  std::vector<ProfileRegion> regions_;
  std::vector<const PressureProfile*> by_attribute_;
  mfem::real_t four_pi_G_;
  Diffeomorphism* map_;
  mfem::Coefficient* applied_ = nullptr;
  int dim_ = 0;
  int quadrature_excess_;
  mfem::Array<int> fluid_marker_;
  bool started_ = false;
  EquilibriumPotentialOptions options_;
  EquilibriumPotentialReport report_;

  std::unique_ptr<mfem::GridFunction> zeta_;
  std::unique_ptr<mfem::BilinearForm> k_, j_;
  mfem::OperatorHandle K_, J_;
  // The preconditioner, made at the first linear solve.
  mutable std::unique_ptr<mfem::BilinearForm> ks_;
  mutable mfem::OperatorHandle Ks_;
  mutable std::unique_ptr<mfem::ConstantCoefficient> eps_, robin_;
  mutable std::unique_ptr<mfem::Solver> prec_;
  std::unique_ptr<PoissonDtNOperator> dtn_;
#ifdef MFEM_USE_MPI
  std::unique_ptr<mfem::RAPOperator> rap_;
#endif
  const mfem::Operator* dtn_op_ = nullptr;
  std::unique_ptr<mfem::Coefficient> drho_;
  std::unique_ptr<mfem::ProductCoefficient> scaled_;
  std::unique_ptr<mfem::SumOperator> tangent_, laplace_;
  mfem::Vector ones_, outer_;
  mfem::real_t outer_length_ = 0.0;
};

/** @brief The record of SolveAtFixedMass(). */
struct FixedMassReport {
  /// Every region's mass is its target's to the tolerance, by solves
  /// that all converged.
  bool converged = false;
  /// Solves of the potential, the probes among them.
  int solves = 0;
  /// The shift found for each region.
  mfem::Vector shifts;
  /// Each region's mass over its target, less one.
  mfem::Vector mass_errors;
};

/**
 * @brief The equilibrium potential with the mass of each fluid region
 * given, in place of the level of its profile.
 *
 * With the density by level the mass of a region is a result
 * (EquilibriumPotential), and the profile's place in level is a datum:
 * one that a constant added to the level changes, as the constant of an
 * applied potential does. Here each region's profile is a
 * ShiftedProfile and its shift is found so that the region holds the
 * mass given: the state of a fluid of given equation of state and given
 * mass. The shifts are found by a quasi-Newton iteration on the
 * masses, each evaluation a solve of the potential from the last one
 * (the first Jacobian by one probe for each region, then Broyden's
 * update).
 *
 * @param potential The problem, with a start given or a solve done. Its
 * regions' profiles must be the ones given here, in the same order.
 * @param profiles Each region's profile; their shifts are changed.
 * @param masses The mass of each region.
 * @param rel_tol On each mass, relative.
 * @param max_solves Of the potential.
 */
FixedMassReport SolveAtFixedMass(EquilibriumPotential& potential,
                                 const std::vector<ShiftedProfile*>& profiles,
                                 const mfem::Vector& masses,
                                 mfem::real_t rel_tol = 1e-9,
                                 int max_solves = 40);

/** @brief Options of SolveAtFixedInventory(). */
struct FixedInventoryOptions {
  /// Intervals of the table of each region's profile in level; the
  /// hypsometry is smoothed over one of them.
  int intervals = 200;
  /// The iteration stops when the potential changes by less than this,
  /// relative (norms of the true dofs).
  mfem::real_t rel_tol = 1e-9;
  int max_iterations = 50;
  /// The iteration is accelerated by Anderson's mixing over this many
  /// past steps.
  int anderson_depth = 6;
};

/** @brief The record of SolveAtFixedInventory(). */
struct FixedInventoryReport {
  /// The potential's change met the tolerance, by solves that converged.
  bool converged = false;
  int iterations = 0;
  /// The potential's relative change at each iteration.
  std::vector<mfem::real_t> changes;
  /// Each region's mass over its inventory's, less one: the smoothing of
  /// the hypsometry and the table leave it small, not zero.
  mfem::Vector mass_errors;
  /// The volume of each region's inventory over the region's own as the
  /// mesh and its mapping have it, at the last iteration. The region's
  /// volumes below its levels are multiplied by this, so that the whole
  /// inventory fills the whole region. Off one by the mesh's error on a
  /// region made to hold its inventory; by more where the region's
  /// shape was changed and its inventory kept, and the fluid found is
  /// then that of an inventory scaled to the region. Its root of the
  /// dimension's order, less one, is the relative change of the
  /// region's size that would hold the inventory as given.
  mfem::Vector volume_ratios;
};

/**
 * @brief The equilibrium potential with each fluid region given by its
 * inventory (InventoryProfile): its density against the volume of fluid
 * beneath, in place of its density against the level.
 *
 * The profile in level is slaved to the geometry of the levels, and the
 * two are found together by iteration: from the potential held, the
 * volume of each region below a table of levels across its range
 * (EquilibriumPotential::VolumeBelow()); from that and the inventory the
 * profile in level; from the profile a solve of the potential; until
 * the potential stops changing. The plain iteration converges linearly
 * and slowly, and is accelerated (FixedInventoryOptions).
 *
 * The inventory's volume and the region's must agree. Where they do not
 * the region's volumes are scaled to the inventory's
 * (FixedInventoryReport::volume_ratios): right for the mesh's error,
 * and for more than that a statement about the fluid that the caller
 * should mean.
 *
 * @param potential The problem, with a start given: its regions'
 * profiles must be the ones given here, in the same order.
 * @param profiles Each region's inventory; their levels are set.
 */
FixedInventoryReport SolveAtFixedInventory(
    EquilibriumPotential& potential,
    const std::vector<InventoryProfile*>& profiles,
    const FixedInventoryOptions& options = {});

}  // namespace Calidore
