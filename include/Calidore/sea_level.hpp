/**
 * @file sea_level.hpp
 * @brief Surface layer of the sea-level machinery: a boundary SubMesh of
 * the body's exterior surface, scalar fields on it, trace restriction
 * from body (and ancestor-mesh) fields, the sea-level-change
 * postprocessing, and surface/ocean integrals.
 */

#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "mfem.hpp"
#include "Calidore/mixed_problem.hpp"

namespace Calidore {

class LinearQuasiStaticReferentialSelfGravitatingProblem;

namespace detail {
class IceStack;
}

/**
 * @brief Surface fields and sea-level postprocessing on the body's
 * exterior surface.
 *
 * The operator owns a boundary SubMesh of the surface marked on the body
 * mesh, a scalar H1 space on it (sea level is physically continuous),
 * and the named surface fields: the initial sea level @f$SL_0@f$, the
 * ice thickness @f$I@f$, and the sea-level change @f$SL_1@f$. Fields of
 * the body mesh — or of a mesh the body is itself a SubMesh of, such as
 * the potential of the mixed self-gravitating class — are restricted to
 * the surface by (Par)SubMesh transfers. When the body is a SubMesh,
 * the surface is cut from the body's parent mesh (whose interface
 * boundary elements carry the same attributes), because MFEM's
 * CreateFromBoundary cannot take a SubMesh parent; body fields then hop
 * up through the parent and down to the surface.
 *
 * The sea-level change of a solved state is the postprocessing
 * @f[
 *   SL_1 = -\frac{1}{g}\left(\mathbf{u}\cdot\nabla\Phi_0 + \phi + \psi\right)
 *          + c ,
 * @f]
 * (Yu et al. 2025, eq. 34; physicist sign convention: @f$\Phi_0@f$
 * increases outward, @f$g = |\nabla\Phi_0|@f$), with the uniform
 * @f$c@f$ chosen so that the ocean's water mass changes by a prescribed
 * amount (zero by default: mass-conserving redistribution). The
 * combination @f$\mathbf{u}\cdot\nabla\Phi_0 + \phi@f$ and @f$g@f$ are
 * interpolated nodally on the body and transferred; @f$\psi@f$ (a
 * centrifugal or tidal potential) must be evaluable on the surface mesh
 * (an analytic coefficient is).
 *
 * The ocean function @f$C@f$ of the initial state (eq. 29:
 * @f$C = 1@f$ where @f$\rho_w SL_0 - \rho_i I > 0@f$) enters integrals
 * pointwise at quadrature from the surface fields, never through a
 * projection. Until SetInitialState() is called the whole surface is
 * ocean (@f$C \equiv 1@f$), the all-ocean configuration.
 * A shoreline crossing an element makes the integrand discontinuous
 * there; the quadrature error is the documented price of
 * shorelines-as-data.
 *
 * Serial and parallel in one source: the surface SubMesh and all
 * transfers follow the body space's parallelism. In parallel a rank may
 * own no surface elements; every method is safe to call on such ranks
 * (the integrals are collective over the body communicator).
 *
 * Nothing here depends on a problem class.
 */
class SeaLevelOperator {
 public:
  /**
   * @param body_fes A space on the body mesh (typically the
   * displacement space); fixes the mesh and the parallelism. Must
   * outlive the operator.
   * @param surface_marker Boundary marker of the exterior surface,
   * sized to the body mesh's bdr_attributes.Max().
   * @param order Polynomial order of the surface fields; < 0 means the
   * body space's maximum element order (the trace order).
   */
  SeaLevelOperator(mfem::FiniteElementSpace& body_fes,
                   const mfem::Array<int>& surface_marker, int order = -1);

  mfem::Mesh& SurfaceMesh() { return *surf_mesh_; }
  mfem::FiniteElementSpace& SurfaceSpace() { return *sfes_; }
  bool IsParallel() const { return parallel_; }

  // --- data -----------------------------------------------------------------

  /** @brief Water and ice densities entering the ocean function and the
   * mass bookkeeping (defaults 1.0 and 0.9; non-dimensional, like the
   * models). */
  void SetDensities(mfem::real_t rho_water, mfem::real_t rho_ice) {
    rho_water_ = rho_water;
    rho_ice_ = rho_ice;
  }
  mfem::real_t WaterDensity() const { return rho_water_; }
  mfem::real_t IceDensity() const { return rho_ice_; }

  /** @brief Project the initial sea level and ice thickness onto the
   * surface fields; they define the ocean function. The coefficients
   * must be evaluable on the surface mesh (analytic ones are). */
  void SetInitialState(mfem::Coefficient& sea_level,
                       mfem::Coefficient& ice_thickness);
  bool HasInitialState() const { return sl0_ != nullptr; }
  mfem::GridFunction& InitialSeaLevel();
  mfem::GridFunction& IceThickness();

  /** @brief Nodal indicator of the ocean function into @p c (a surface
   * GridFunction) — for display; integrals use the pointwise rule. */
  void OceanFunction(mfem::GridFunction& c) const;

  // --- restriction ----------------------------------------------------------

  /**
   * @brief Trace of the scalar field @p scalar into the surface field
   * @p out. The field may live on the surface mesh (copied), on the
   * body mesh (one transfer), or on a mesh the body is a SubMesh of
   * (two transfers, e.g. the mixed class's potential on its parent
   * mesh). The field's space must have the operator's order.
   */
  void Restrict(const mfem::GridFunction& scalar,
                mfem::GridFunction& out) const;

  // --- sea-level postprocessing ---------------------------------------------

  struct SeaLevelChangeInfo {
    mfem::real_t uniform = 0.0;     ///< the mass-fixing constant c
    mfem::real_t ocean_area = 0.0;  ///< @f$\int_O dS@f$
  };

  /**
   * @brief Compute the sea-level change field of a solved state (see
   * the class comment), into SeaLevelChangeField().
   *
   * @param u Displacement on the body mesh.
   * @param grad_phi0 The equilibrium @f$\nabla\Phi_0@f$ (outward;
   * @f$g = |\nabla\Phi_0|@f$ is formed from it), evaluable on the body.
   * @param phi The Eulerian potential perturbation, on the body mesh or
   * an ancestor (see Restrict()).
   * @param psi Optional centrifugal/tidal potential, evaluable on the
   * surface mesh.
   * @param water_mass_change Prescribed change of the ocean's water
   * mass (0: redistribution only); fixes the uniform constant.
   */
  SeaLevelChangeInfo SeaLevelChange(const mfem::GridFunction& u,
                                    mfem::VectorCoefficient& grad_phi0,
                                    const mfem::GridFunction& phi,
                                    mfem::Coefficient* psi = nullptr,
                                    mfem::real_t water_mass_change = 0.0);
  mfem::GridFunction& SeaLevelChangeField();

  /**
   * @brief The sea-level change of a coupled water-load solve:
   * @f$SL_1 = -(u\cdot\nabla\Phi_0 + \phi + \psi)/g + \Phi_g/g@f$ with
   * the uniform term the solve determined
   * (LinearQuasiStaticMixedSelfGravitatingProblem::UniformPotentialTerm),
   * into SeaLevelChangeField(). No mass bookkeeping here — the solve's
   * mass row already fixed it.
   */
  void SeaLevelChangeFrom(const mfem::GridFunction& u,
                          mfem::VectorCoefficient& grad_phi0,
                          const mfem::GridFunction& phi, mfem::real_t phi_g,
                          mfem::Coefficient* psi = nullptr);

  /**
   * @brief The referential form of the above: the combination
   * @f$u\cdot\nabla\Phi_0 + \phi@f$ IS the referential potential
   * @f$\zeta^1@f$, so @f$SL_1 = (-(\zeta^1+\psi) + \Phi_g)/g@f$ with
   * @p zeta the problem's body potential
   * (LinearQuasiStaticReferentialSelfGravitatingProblem::PotentialOnBody)
   * and @f$g = |\nabla\Phi_0|@f$ as before (quasi_static_models.tex,
   * the referential sea-level subsection).
   */
  void SeaLevelChangeFrom(const mfem::GridFunction& zeta,
                          mfem::VectorCoefficient& grad_phi0,
                          mfem::real_t phi_g,
                          mfem::Coefficient* psi = nullptr);

  // --- integrals ------------------------------------------------------------

  /**
   * @brief Write a surface field's nodal values with their coordinates
   * to @p path as CSV (header `x,y[,z],value`; one row per global node,
   * written by rank 0 in parallel) — the exchange format of
   * `earth_data/surface_to_netcdf.py`, which grids the nodes onto a regular
   * lon–lat array for NetCDF / pyshtools / cartopy. Exact nodal data,
   * no resampling on the C++ side.
   */
  void WriteSurfaceField(const mfem::GridFunction& f,
                         const std::string& path) const;

  /**
   * @brief Read one value column of a surface CSV in WriteSurfaceField's
   * format into the surface field @p f — the ingest leg of the exchange
   * format (the `earth_data/` ice-ng export writes it). Rows are
   * matched to local nodes by their coordinates (quantized, with a
   * neighbour-bin search; every rank reads the whole file), so neither
   * the file's row order nor the rank count that wrote it matters.
   * @p column indexes the value columns (0 = the first). Returns the
   * names of ALL value columns, in order — a time stack (IceHistory)
   * names each column by its time.
   */
  std::vector<std::string> ReadSurfaceField(mfem::GridFunction& f,
                                            const std::string& path,
                                            int column = 0) const;

  /** @brief The reverse of Restrict(): a surface field extended to a
   * nodal field on the body or the top mesh (@p out's mesh decides;
   * values off the surface are zero). */
  void Extend(const mfem::GridFunction& surface_field,
              mfem::GridFunction& out) const;

  /** @brief The scalar hop space on the top mesh (the mesh the surface
   * SubMesh is cut from): the home of parent-side nodal surface data. */
  mfem::FiniteElementSpace& TopScalarSpace() { return *top_sfes_; }
  /** @brief The scalar hop space on the body mesh, when the body is not
   * itself the top mesh (null then: TopScalarSpace() is the body's). */
  mfem::FiniteElementSpace* BodyScalarSpace() { return body_sfes_.get(); }

  /** @brief @f$\int_{\partial M} f\,dS@f$ over the surface (global in
   * parallel). */
  mfem::real_t SurfaceIntegral(mfem::Coefficient& f) const;
  /** @brief @f$\int_{\partial M} C f\,dS@f$ with the pointwise ocean
   * function (all-ocean before SetInitialState()). */
  mfem::real_t OceanIntegral(mfem::Coefficient& f) const;
  mfem::real_t OceanArea() const;

 private:
  friend class detail::IceStack;

  /** @brief Single-pass CSV ingest: the value columns @p columns (empty:
   * all) of @p path become new surface fields in @p out; returns every
   * value column's name. */
  std::vector<std::string> ReadSurfaceColumns(
      const std::string& path, const std::vector<int>& columns,
      std::vector<std::unique_ptr<mfem::GridFunction>>& out) const;
  /** @brief g = |grad Phi0| interpolated on the body and restricted to
   * the surface field @p g. */
  void RestrictedGravity(mfem::VectorCoefficient& grad_phi0,
                         mfem::GridFunction& g) const;
  void TransferPair(const mfem::GridFunction& src,
                    mfem::GridFunction& dst) const;
  mfem::real_t GlobalSum(mfem::real_t v) const;
  mfem::GridFunction& BodyScratch() const;
  mfem::GridFunction& TopScratch() const;

  mfem::FiniteElementSpace* body_fes_ = nullptr;
  mfem::Mesh* body_mesh_ = nullptr;
  // The mesh the surface SubMesh is cut from: the body's own parent when
  // the body is itself a SubMesh (MFEM's CreateFromBoundary cannot take
  // a SubMesh parent), the body mesh otherwise.
  mfem::Mesh* top_mesh_ = nullptr;
  bool parallel_ = false;
#ifdef MFEM_USE_MPI
  MPI_Comm comm_ = MPI_COMM_NULL;
#endif
  int order_ = 0;

  std::unique_ptr<mfem::FiniteElementCollection> fec_;
  std::unique_ptr<mfem::Mesh> surf_mesh_;  ///< SubMesh or ParSubMesh
  std::unique_ptr<mfem::FiniteElementSpace> sfes_;

  // Scalar hop spaces for restrictions and nodal products: on the top
  // mesh always, and on the body when it differs.
  std::unique_ptr<mfem::FiniteElementCollection> body_fec_;
  std::unique_ptr<mfem::FiniteElementSpace> top_sfes_, body_sfes_;
  mutable std::unique_ptr<mfem::GridFunction> body_scratch_, top_scratch_;

  std::unique_ptr<mfem::GridFunction> sl0_, ice_, sl1_;
  mfem::real_t rho_water_ = 1.0, rho_ice_ = 0.9;
};

namespace detail {
class MigratingOceanState;
}

/**
 * @brief Shoreline migration for the coupled water load, with frozen
 * shorelines as the switchable first-order control.
 *
 * The ocean function of eq. (29) follows the evolving sea level,
 * @f$C = C(\rho_w SL - \rho_i I > 0)@f$ with @f$SL = SL_0 + SL_1@f$
 * and @f$SL_1@f$ read from the problem's own solution (including
 * @f$\psi(\omega)@f$ when SetRotation() is on). The load law (eq. 32)
 * splits as in the frozen-C derivation but with the CURRENT C:
 * the ocean weight is @f$w = \rho_w C/g@f$ and the data load
 * @f$\sigma_d = \rho_w(C - C_0)SL_0 +
 * \rho_i[(1-C)(I_0+\Delta I) - (1-C_0)I_0]@f$, which reduces to the
 * frozen form at @f$C = C_0@f$. Both are owned here as mutable
 * coefficients handed to SetWaterLoad() at construction; each Picard
 * pass updates the state copies, calls
 * RefreshWaterLoad() (boundary-only rebuilds) and re-solves, until the
 * shoreline stops moving (@f$\int|\Delta C|\,dS@f$ below a fraction
 * of the initial ocean area) or the iteration cap. The first pass IS
 * the frozen-C solve, so `max_iterations = 0` is the off-switch.
 *
 * The load integrand vanishes at the shoreline, so migration is second
 * order in the perturbation amplitude: the migrating-minus-frozen
 * difference scales quadratically with the load amplitude. Over ice-age
 * histories the excursions are finite, hence this machinery.
 *
 * The state coefficients (initial sea level, initial ice, ice change)
 * must be evaluable on the body mesh (analytic ones are); the smooth
 * shoreline width is in units of @f$\rho_w \times@f$ length, as in
 * the examples.
 */
class ShorelineMigration {
 public:
  struct Options {
    int max_iterations = 12;  ///< 0: frozen shorelines (the off-switch)
    mfem::real_t tol = 1e-3;  ///< stop: relative SL1 increment
    mfem::real_t shore = 1e-5;  ///< smoothing width of the ocean fraction
    /** @brief Inexact Picard (the quasi-static stepper's pattern): pass
     * k's linear solve runs at relative tolerance inexact * (the
     * previous SL1 increment), clamped to [the problem's RelTol(),
     * inexact_max]; the Picard seed (the frozen-C pass) runs at
     * inexact_max. The returned state is always polished by one
     * full-tolerance solve whose operator carries the FINAL ocean
     * function, so the endpoint is at the problem's RelTol() either way.
     * 0 runs every pass at full tolerance; the off-switch
     * (max_iterations = 0) always solves at full tolerance. */
    mfem::real_t inexact = 0.1;
    mfem::real_t inexact_max = 1e-3;  ///< loosest per-pass tolerance
    /** @brief Contraction guard on the inexact path. A loose pass whose
     * SL1 increment fails to contract, change_k > guard * change_{k-1},
     * is re-solved at full tolerance (warm-started; counted in
     * TotalOuterIterations()); the guard then escalates to full
     * tolerance once and stays there for the rest of the loop. It must
     * act on stagnation or growth only: the solution feeds back into
     * the operator through C, and the bordered elimination for
     * @f$\Phi_g@f$ can turn a loose solver residual into an
     * O(tolerance) absolute SL1 shift. Increments at or below
     * 10 * inexact_max never fire it: a loose pass moves SL1 by about
     * the loose tolerance, so such increments are benign rattle near
     * convergence. 0 disables the guard. */
    mfem::real_t guard = 0.95;
    bool verbose = false;  ///< per-pass trace (tolerance, change, Phi_g)
  };

  ShorelineMigration(LinearQuasiStaticMixedSelfGravitatingProblem& problem,
                     mfem::VectorCoefficient& grad_phi0,
                     mfem::Coefficient& initial_sea_level,
                     mfem::Coefficient& initial_ice,
                     mfem::Coefficient& ice_change, mfem::real_t rho_water,
                     mfem::real_t rho_ice,
                     const mfem::Array<int>& surface_marker,
                     Options options);

  /** @brief As above, driving the referential class: the state
   * update's @f$\tau@f$ is @f$\zeta^1@f$ directly (the ζζ collapse;
   * quasi_static_models.tex, the referential sea-level subsection) —
   * the one structural difference between the classes here. */
  ShorelineMigration(
      LinearQuasiStaticReferentialSelfGravitatingProblem& problem,
      mfem::VectorCoefficient& grad_phi0,
      mfem::Coefficient& initial_sea_level, mfem::Coefficient& initial_ice,
      mfem::Coefficient& ice_change, mfem::real_t rho_water,
      mfem::real_t rho_ice, const mfem::Array<int>& surface_marker,
      Options options);
  ~ShorelineMigration();

  /** @brief Solve at time @p t: the frozen-C pass, then Picard on the
   * shoreline until it stops moving. The problem's fields end at the
   * final (migrated) solution. */
  bool Solve(mfem::real_t t);

  /**
   * @brief One migration correction against the problem's CURRENT
   * solution, for a time stepper's pass loop
   * (ViscoelasticOperator::SetStepCorrector): update the migrating
   * state from the solution, measure the shoreline change
   * (LastShorelineChange()), and when it exceeds Options::tol refresh
   * the water load and return true — the stepper then runs another
   * pass of the same step. The first correction of a step always
   * refreshes when the step moved the sea level (the ocean function
   * must track it); the within-step increments that follow are second
   * order and settle in a pass or two. Solver tolerances belong to the
   * stepper here (no inexact schedule, no polish); Solve() remains the
   * static orchestration and must not be mixed with stepping use.
   */
  bool Correct();

  /** @brief Reset the per-step pass count (Iterations()) at a step's
   * start; optional bookkeeping for Correct() loops. */
  void BeginStep() {
    iterations_ = 0;
    last_change_ = 0.0;
  }

  /**
   * @brief Record the CURRENT migrated state as the ocean of time
   * @p t (ascending times; call once per converged step): the
   * recorded-C stack that the adjoint's reversed playback consumes.
   */
  void RecordStep(mfem::real_t t);

  /**
   * @brief Playback: restore the recorded ocean of the LATEST record
   * at or before @p t (left-limit convention; before the first record
   * the state is the initial ocean @f$C_0@f$) and refresh the water
   * load. For the adjoint driver's time-sync hook on the reversed
   * sweep; memoised per record, and not to be mixed with forward
   * stepping or Solve().
   */
  void SetRecordedTime(mfem::real_t t);

  int RecordedSteps() const { return static_cast<int>(record_.size()); }

  int Iterations() const { return iterations_; }
  /** @brief Outer solver iterations summed over every pass of the last
   * Solve(), the polish included — the inexact option's economy shows
   * here. */
  int TotalOuterIterations() const { return outer_its_total_; }
  /** @brief The relative surface-L2 increment of @f$SL_1@f$ between
   * the last two passes — the loop's convergence measure (a direct
   * @f$\Delta C@f$ snapshot cannot resolve a shoreline strip narrower
   * than the mesh). */
  mfem::real_t LastShorelineChange() const { return last_change_; }
  /** @brief The current ocean fraction (for inspection/plotting). */
  mfem::Coefficient& OceanFraction();

 private:
  mfem::real_t ShorelineChange();
  /** @p replace overwrites the current SL1 without pushing the
   * previous one (the guard's re-measure against the same baseline). */
  void UpdateState(bool replace = false);

  // The problem, through its base plus the class-specific closures
  // bound by the constructors (the bordered.hpp pattern): water
  // refresh, the border scalars/fields, and the tau route are all the
  // classes differ by here.
  LinearQuasiStaticProblemBase& base_;
  std::function<void()> refresh_;
  std::function<mfem::real_t()> phi_g_;
  std::function<int()> last_outer_;
  std::function<mfem::Coefficient*()> rot_psi_;  // null without rotation
  std::function<const mfem::GridFunction&()> potential_on_body_;
  bool referential_ = false;
  /** @brief The shared constructor tail (state, spaces, parallelism);
   * @p potential_fes is the parent-mesh scalar space. */
  void Init(mfem::VectorCoefficient& grad_phi0,
            mfem::Coefficient& initial_sea_level,
            mfem::Coefficient& initial_ice, mfem::Coefficient& ice_change,
            mfem::real_t rho_water, mfem::real_t rho_ice,
            mfem::FiniteElementSpace& potential_fes);
  Options options_;
  mfem::Array<int> marker_;
  std::unique_ptr<detail::MigratingOceanState> state_;
  std::unique_ptr<mfem::Coefficient> weight_, data_, frac_coef_;
  mfem::VectorCoefficient* grad_phi0_ = nullptr;
  std::unique_ptr<mfem::FiniteElementCollection> sfec_;
  std::unique_ptr<mfem::FiniteElementSpace> sfes_, pfes_;
  // Per-pass scratch of UpdateState(); g is cached for the duration of a
  // Solve().
  std::unique_ptr<mfem::GridFunction> tau_, phi_, psi_, g_;
  bool g_valid_ = false;
  mfem::real_t last_change_ = 0.0;
  int iterations_ = 0, outer_its_total_ = 0;
  // The recorded-C stack (RecordStep/SetRecordedTime): the per-step
  // migrated SL1 state on the body and parent spaces, and the playback
  // memo (-2: forward mode, -1: the initial ocean, k: record k).
  struct RecordedState {
    mfem::real_t t;
    std::unique_ptr<mfem::GridFunction> body, parent;
  };
  std::vector<RecordedState> record_;
  int playback_at_ = -2;
  bool parallel_ = false;
#ifdef MFEM_USE_MPI
  MPI_Comm comm_ = MPI_COMM_NULL;
#endif
};

namespace detail {
class IceStack;
}

/**
 * @brief A time stack of nodal surface fields, linearly interpolated in
 * time — ice-age loading histories, read from the `earth_data/` ice-ng
 * export.
 *
 * The file is WriteSurfaceField's CSV with one value column per time
 * and the header naming each column by its time, ascending (the export
 * writes model time; whatever unit the caller steps in). Each column is
 * read onto the surface space and extended to the body and top meshes,
 * so the coefficients are evaluable wherever the load machinery
 * assembles (SetSurfaceLoad's body boundary, SetWaterLoad's parent-side
 * blocks, and the surface mesh itself).
 *
 * Interpolant() is the field @f$I(t)@f$ and Change() the increment
 * @f$I(t) - I(t_0)@f$ from the stack's first time (what the load laws
 * want); both are time-dependent Coefficients — AssembleForce()'s
 * SetTime() picks the bracketing pair, Eval() interpolates linearly,
 * clamped outside the stack's range.
 */
class IceHistory {
 public:
  /** @param sea The surface layer (fixes meshes, spaces, parallelism);
   * must outlive this object.
   * @param path The time-stack CSV. */
  IceHistory(SeaLevelOperator& sea, const std::string& path);
  ~IceHistory();

  int NumTimes() const;
  mfem::real_t Time(int k) const;
  /** @brief The k-th field on the surface space. */
  const mfem::GridFunction& Field(int k) const;
  /** @brief @f$I(t)@f$, time-interpolated (body/top/surface evaluable). */
  mfem::Coefficient& Interpolant();
  /** @brief @f$I(t) - I(t_0)@f$, the load laws' increment. */
  mfem::Coefficient& Change();
  /** @brief The k-th field as a TIME-INDEPENDENT coefficient (evaluable
   * like Interpolant()): the linearisation-instant data of frozen-C
   * load laws, immune to the stepper's SetTime(). */
  mfem::Coefficient& FieldCoefficient(int k);

 private:
  std::unique_ptr<detail::IceStack> stack_;
  std::unique_ptr<mfem::Coefficient> interp_, change_;
  std::vector<std::unique_ptr<mfem::Coefficient>> fixed_;
};

}  // namespace Calidore
