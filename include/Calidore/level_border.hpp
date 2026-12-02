/**
 * @file level_border.hpp
 * @brief The level border of the Dahlen closure: the one-dimensional
 * bordered extension that closes the eliminated hydrostatic fluid's
 * per-level mass budget. The builder is
 * shared by the mixed class (Eulerian potential) and the referential
 * class (which conjugates the columns through its potential glue); the
 * bordered algebra itself runs on the shared elimination engine
 * (bordered.hpp) or the monolithic route.
 */

#pragma once

#include <list>
#include <memory>
#include <vector>

#include "mfem.hpp"
#include "Calidore/quasi_static_problem.hpp"

namespace Calidore {

/**
 * @brief One fluid region's level border: the 1-D grid in the level
 * value, the per-element level-mean coefficients, the dense block
 * @f$D_b@f$ (local ordering U | s | nu | lambda), and the coupling
 * columns — the @f$\nu@f$ columns on the potential's true dofs and the
 * wall columns on the solid displacement's true dofs. Built by
 * BuildLevelBorders(); the owning problem class scatters the columns
 * into its bordered solve.
 */
struct LevelBorder {
  int n = 0;                 ///< elements of the 1-D grid (n+1 nodes)
  bool centre = false;       ///< the region contains a centre: U_0 = 0
  mfem::Vector c;            ///< node levels, c[0] < ... < c[n]
  mfem::Vector vol, mass, kap;   ///< per-element volume, mass, kappa-volume
  mfem::DenseMatrix Db;      ///< the 1-D block, local ordering below
  std::vector<mfem::Vector> nu_phi;   ///< the nu columns on potential true dofs
  std::vector<mfem::Vector> nu_u;     ///< glue-conjugated u parts of the nu
                                      ///< columns (referential class only)
  std::vector<mfem::Vector> wall_u;   ///< the wall columns on u true dofs
  std::vector<int> wall_node;         ///< node of each wall (n: outer)
  /// Per wall (same order as wall_u): the range of @f$\Phi_0@f$ over
  /// the wall. The builder refuses a wall whose spread exceeds
  /// LevelBorderContext::wall_level_tol of the level range (transverse
  /// walls are not built) and, on a shell, inner and outer bands that
  /// overlap (the fluid's Reeb graph would not be a single edge).
  std::vector<mfem::real_t> wall_level_min, wall_level_max;
  int nU = 0, oU = 0, os = 0, onu = 0, ol = 0, size = 0;
  mfem::Vector y;            ///< the last solve's border unknowns
  int UIndex(int node) const { return centre ? node - 1 : node; }

  /**
   * @brief The fluid block's energy: the smallest eigenvalue of the
   * Schur complement of @f$D_b@f$ over @f$(s,\nu)@f$ at zero potential
   * and no wall constraint, i.e. the discrete @f$J[V]@f$ of the closure
   * at @f$\delta V = 0@f$ on the interior @f$U@f$ nodes (the wall
   * values are the solid's, fixed). Positive means the
   * closure's quadratic form is coercive: a theorem for @f$D\le 0@f$,
   * a check for @f$D>0@f$ (a uniform compressible
   * core has @f$D=\rho^2/\kappa>0@f$ and loses coercivity at small
   * enough @f$\kappa@f$). All eigenvalues in @p eigenvalues if given.
   * Dense Jacobi iteration (no LAPACK needed); the block is small.
   */
  mfem::real_t FluidBlockMinEigenvalue(mfem::Vector* eigenvalues = nullptr) const;

  /** @brief Unpack the last solve's border unknowns onto the grid
   * (U_0 = 0 restored at a centre). */
  void Solution(mfem::Vector& c_out, mfem::Vector& U, mfem::Vector& s,
                mfem::Vector& nu, mfem::Vector& lambda) const;
};

/**
 * @brief The class-side fields the builder reads: the solid
 * displacement space, the parent potential space, and the background
 * potential with its solid-shadow copy and the two gradients. For the
 * mixed class the potential is the Eulerian @f$\Phi_0@f$; for the
 * referential class it is @f$\zeta^0@f$, equal to @f$\Phi_0@f$ at the
 * natural reference state the glue requires. Parallelism is read off
 * the spaces.
 *
 * The exact-levels option: when @p pot0_coef and @p grad_pot0_coef are
 * set, the builder evaluates the background potential and its gradient
 * from them, at the fluid quadrature points (parent mesh) and on the
 * walls (the solid SubMesh's boundary elements), in place of the
 * projected fields; both must therefore be functions of position
 * (FunctionCoefficient, VectorFunctionCoefficient or equivalent). The
 * histogram, the element means, the wall classification and every
 * check are otherwise unchanged.
 */
struct LevelBorderContext {
  mfem::FiniteElementSpace* fes_u = nullptr;    ///< solid (SubMesh)
  mfem::FiniteElementSpace* fes_pot = nullptr;  ///< potential (parent)
  mfem::GridFunction* pot0 = nullptr;           ///< background, parent
  mfem::GridFunction* pot0_shadow = nullptr;    ///< on the solid shadow
  mfem::VectorCoefficient* grad_pot0 = nullptr;         ///< parent
  mfem::VectorCoefficient* grad_pot0_shadow = nullptr;  ///< solid shadow
  /// Exact levels: the background potential as a function of position
  /// (both meshes), used in place of @p pot0 and @p pot0_shadow when set.
  mfem::Coefficient* pot0_coef = nullptr;
  /// Exact levels: its gradient as a function of position, used in place
  /// of @p grad_pot0 and @p grad_pot0_shadow when set. Set both or none.
  mfem::VectorCoefficient* grad_pot0_coef = nullptr;
  int n = 15;  ///< 1-D grid elements (nodes n+1)
  /// Largest admissible spread of @f$\Phi_0@f$ over a wall, as a
  /// fraction of the region's level range (the level-wall check).
  mfem::real_t wall_level_tol = 0.05;
};

/**
 * @brief Build one LevelBorder per fluid region: wall classification by
 * the sign of the wall-normal background gravity, the foliation
 * assertion (@f$|\nabla\Phi_0|@f$ bounded away from zero off a centre),
 * the grid uniform in the level, the level-mean coefficients and hat
 * blocks on the fluid quadrature points, the @f$\nu@f$ columns on the
 * SAME quadrature points (the discrete mass balance is then an
 * identity), the wall columns, and the dense block. The background is
 * read from the context's exact-levels coefficients where set, from the
 * projected fields otherwise.
 *
 * @param fluids One Treatment::Full region per entry, each with its
 * bulk_modulus; @p fluid_markers its parent-attribute markers,
 * @p rho_prime its @f$\rho_\Phi@f$ coefficients (one per region).
 * @param coefs Receives coefficients the borders reference; must
 * outlive them.
 */
std::vector<LevelBorder> BuildLevelBorders(
    const LevelBorderContext& ctx, const std::vector<FluidRegion>& fluids,
    const std::list<mfem::Array<int>>& fluid_markers,
    const std::vector<mfem::Coefficient*>& rho_prime,
    std::vector<std::unique_ptr<mfem::Coefficient>>& coefs);

}  // namespace Calidore
