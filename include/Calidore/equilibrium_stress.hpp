/**
 * @file equilibrium_stress.hpp
 * @brief The equilibrium stress of the solid parts of a body with
 * hydrostatic fluid regions given by profile: the minimum-deviatoric
 * stress in balance with the discrete loads of the reference state, and
 * the pressure datum of each fluid region.
 *
 * The reference state is found in the order of a triangular system.
 * First the potential (ReferencePotential), which fixes the density and,
 * up to a datum, the pressure of each fluid region. Then the stress of
 * the solid, here. The loads on the solid at the reference are the terms
 * of the displacement's residual other than the elastic one: with
 * @f$\mathbf V@f$ the continuation of a displacement @f$\mathbf v@f$ of
 * the solid over the rest of the ball,
 * @f[
 *   L[\mathbf v] = \int_D \mathbf M(\nabla\zeta) : \nabla\mathbf V\,dX
 *   - \int_{\Omega}\Pi(\zeta)\,\operatorname{div}\mathbf V\,dX ,
 *   \qquad
 *   \mathbf M(\mathbf g) = \frac{1}{8\pi G}\bigl(|\mathbf g|^2\mathbf 1
 *   - 2\,\mathbf g\otimes\mathbf g\bigr),
 * @f]
 * the first integral over the whole ball and the second over the fluid
 * regions. In the continuous problem that is the weight of the solid and
 * the pressure of the fluid on its walls; discretely it is so only to
 * the accuracy of the mesh, and it is this form, the one the deformation
 * problem's residual is made of, that the stress must balance for the
 * reference to be a discrete equilibrium. AssembleReferenceLoad() makes
 * it, and ReferenceEquilibriumStress solves the Stokes problem it loads:
 * @f$\mathbf T^0 = -q\,\mathbf 1 + 2\mu\,\mathbf e(\mathbf v)@f$ with
 * @f[
 *   \int_S 2\mu\,\mathbf e(\mathbf v) : \mathbf e(\mathbf w)\,dV
 *   - \int_S q\operatorname{div}\mathbf w\,dV + L[\mathbf w] = 0,
 *   \qquad \operatorname{div}\mathbf v = 0,
 * @f]
 * so that @f$\int_S\mathbf T^0 : \nabla\mathbf w\,dV + L[\mathbf w] = 0@f$
 * for every discrete @f$\mathbf w@f$ outside the rigid motions. The
 * load's component on the rigid motions is the net force and torque of
 * the discrete reference, a discretisation error; the solve leaves it.
 *
 * **The pressure datum.** The constant of each region's pressure changes
 * neither its density nor the potential, and nothing in the equilibrium
 * of the fluid fixes it. Writing @f$\Pi = \Pi_0 + c@f$, the stress norm
 * @f$J = \int_S\mu\,|\mathbf e(\mathbf v)|^2\,dV@f$ is a convex quadratic
 * in the data, with @f$\partial J/\partial c_k@f$ the flux of
 * @f$\mathbf v@f$ through the region's wall. By default the data are the
 * minimisers: the multipliers of zero flux through each wall, at which
 * the Stokes flow keeps every cavity's volume. Data may be given instead;
 * the excess of the norm over its minimum is then reported, and nothing
 * is refused.
 */

#pragma once

#include <memory>
#include <vector>

#include "mfem.hpp"
#include "Calidore/background.hpp"
#include "Calidore/reference_potential.hpp"

namespace Calidore {

/** @brief The gravitational stress of a potential,
 * @f$\mathbf M = (|\mathbf g|^2\mathbf 1 - 2\,\mathbf g\otimes\mathbf g)
 * / 8\pi G@f$ with @f$\mathbf g = \nabla\zeta@f$: the derivative of the
 * field energy's density in the configuration, at the identity. */
class MaxwellStressCoefficient : public mfem::MatrixCoefficient {
 public:
  MaxwellStressCoefficient(const mfem::GridFunction& zeta, mfem::real_t G)
      : mfem::MatrixCoefficient(zeta.FESpace()->GetMesh()->SpaceDimension()),
        zeta_(&zeta), G_(G) {}
  void Eval(mfem::DenseMatrix& M, mfem::ElementTransformation& T,
            const mfem::IntegrationPoint& ip) override;

 private:
  const mfem::GridFunction* zeta_;
  mfem::real_t G_;
  mfem::Vector g_;
};

/** @brief The loads of the reference state on the solid, as dual
 * vectors on the true dofs of its displacement space. */
struct ReferenceLoad {
  /// @f$L@f$ with every region's pressure as its profile gives it.
  mfem::Vector load;
  /// For each fluid region, @f$L@f$'s change with its pressure datum:
  /// @f$-\int_{\Omega_k}\operatorname{div}\mathbf V\,dX@f$, unit
  /// pressure on its wall.
  std::vector<mfem::Vector> unit_pressure;
};

/**
 * @brief The loads of the reference state (the file's description).
 *
 * @param fes_u The displacement space, on the (Par)SubMesh of the solid.
 * @param fes_complement A displacement space on the (Par)SubMesh of
 * everything else: the fluid regions and the buffer.
 * @param continuation The continuation from the first to the second, on
 * true dofs (NewRadialContinuation(), or the extension of a buffer alone
 * when there is no fluid).
 * @param potential The reference potential, on the ball.
 * @param fluids The fluid regions, by the parent's attributes; may be
 * empty.
 * @param rule The one rule of the forms; null takes order 2p + 2 of the
 * mesh's geometry.
 *
 * The meshes are taken as they are (the identity configuration): a body
 * whose shape is in the mesh's nodes. Serial or parallel by the spaces.
 */
ReferenceLoad AssembleReferenceLoad(
    mfem::FiniteElementSpace& fes_u, mfem::FiniteElementSpace& fes_complement,
    const mfem::Operator& continuation, const mfem::GridFunction& potential,
    mfem::real_t G, const std::vector<ProfileRegion>& fluids,
    const mfem::IntegrationRule* rule = nullptr);

/**
 * @brief The minimum-deviatoric stress in balance with a ReferenceLoad,
 * with the pressure data of the fluid regions; the file's description.
 * As a coefficient on the solid's mesh it is @f$\mathbf T^0@f$.
 *
 * Serial or parallel by the spaces.
 */
class ReferenceEquilibriumStress : public mfem::MatrixCoefficient {
 public:
  /**
   * @param fes_u The displacement space on the solid, the velocity space
   * of the Stokes problem; not owned.
   * @param fes_p A scalar space on the same mesh, at least one order
   * lower (Taylor-Hood); not owned.
   * @param load The loads.
   * @param data The pressure data, one for each region; null takes the
   * optimal ones.
   * @param weight @f$\mu@f$, the weight of the norm; null is one half,
   * uniform.
   */
  ReferenceEquilibriumStress(mfem::FiniteElementSpace& fes_u,
                             mfem::FiniteElementSpace& fes_p,
                             const ReferenceLoad& load,
                             const mfem::Vector* data = nullptr,
                             mfem::Coefficient* weight = nullptr);
  ~ReferenceEquilibriumStress();

  void Eval(mfem::DenseMatrix& T0, mfem::ElementTransformation& T,
            const mfem::IntegrationPoint& ip) override;

  /** @brief The data in use: each region's pressure is its profile's
   * plus this. */
  const mfem::Vector& Data() const { return data_; }
  /** @brief The minimisers of the stress norm. */
  const mfem::Vector& OptimalData() const { return optimal_; }
  /** @brief The flux of the Stokes velocity out of each fluid region
   * through its wall, at the data in use: zero at the optimal data. */
  const mfem::Vector& Fluxes() const { return fluxes_; }
  /** @brief @f$J = \int_S\mu|\mathbf e(\mathbf v)|^2\,dV@f$ at the data
   * in use, and at the optimal data: what the discrete Stokes problem
   * minimises. The discrete flow is solenoidal only weakly, so this is
   * above the norm of the deviator of the stress returned by the square
   * of the flow's divergence; the two agree as the mesh is refined. */
  mfem::real_t StressNorm() const { return norm_; }
  mfem::real_t OptimalStressNorm() const { return optimal_norm_; }
  /** @brief The second derivative of the norm in the data. */
  const mfem::DenseMatrix& DatumHessian() const { return hessian_; }
  /** @brief The load's pairing with each rigid motion (translations,
   * then rotations about the origin): the net force and torque of the
   * discrete reference, which no stress balances. */
  const mfem::Vector& RigidLoad() const { return rigid_load_; }

  /** @brief The Stokes velocity and pressure at the data in use. */
  const mfem::GridFunction& Velocity() const { return *v_; }
  const mfem::GridFunction& Pressure() const { return *q_; }

 private:
  mfem::real_t Dot(const mfem::Vector& a, const mfem::Vector& b) const;

  mfem::FiniteElementSpace* fes_u_;
  mfem::Coefficient* weight_;
  std::unique_ptr<StokesSaddleSolver> solver_;
  std::unique_ptr<mfem::GridFunction> v_, q_;
  mfem::Vector data_, optimal_, fluxes_, rigid_load_;
  mfem::DenseMatrix hessian_, grad_;
  mfem::real_t norm_ = 0.0, optimal_norm_ = 0.0;
};

}  // namespace Calidore
