/**
 * @file equilibrium_stress.hpp
 * @brief The equilibrium stress of the solid parts of a body with
 * hydrostatic fluid regions given by profile: the minimum-deviatoric
 * stress in balance with the discrete loads of the reference state, and
 * the pressure datum of each fluid region.
 *
 * The reference state is found in the order of a triangular system.
 * First the potential (EquilibriumPotential), which fixes the density and,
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
 *
 * **Every equilibrium stress.** The stresses in balance with the same
 * loads are an affine family,
 * @f[
 *   \mathbf T = \mathbf T^\star + \sum_k c_k\,\mathbf T_k
 *   + \mathbf T_0 ,
 * @f]
 * with @f$\mathbf T^\star@f$ the stress at the optimal data,
 * @f$\mathbf T_k@f$ the stress in balance with unit pressure on the wall
 * of region @f$k@f$ and nothing else
 * (ReferenceEquilibriumStress::UnitPressureStress(); a change of that
 * region's datum), and @f$\mathbf T_0@f$ any self-equilibrated stress:
 * @f$\int_S\mathbf T_0 : \nabla\mathbf w\,dV = 0@f$ for every
 * @f$\mathbf w@f$, which is no divergence in the solid and no traction
 * on its surface and walls. SelfEquilibratedStress makes those from any
 * symmetric tensor field, by taking from it the minimum-deviatoric
 * stress that balances what it fails to: a linear map of the field, so
 * that the family is parametrised by the data and by one tensor field
 * with no constraint on it.
 */

#pragma once

#include <limits>
#include <memory>
#include <vector>

#include "mfem.hpp"
#include "Calidore/background.hpp"
#include "Calidore/mappings.hpp"
#include "Calidore/equilibrium_potential.hpp"

namespace Calidore {

/** @brief The gravitational stress of a potential,
 * @f$\mathbf M = (|\mathbf g|^2\mathbf 1 - 2\,\mathbf g\otimes\mathbf g)
 * / 8\pi G@f$ with @f$\mathbf g = \nabla\zeta@f$: the derivative of the
 * field energy's density in the configuration, at the identity. With a
 * mapping the potential is held on the mesh, the gradient is the one in
 * the mapped body, @f$\mathbf g = F^{-T}\nabla\zeta@f$, and the value
 * is the stress there. */
class MaxwellStressCoefficient : public mfem::MatrixCoefficient {
 public:
  MaxwellStressCoefficient(const mfem::GridFunction& zeta, mfem::real_t G,
                           Diffeomorphism* map = nullptr)
      : mfem::MatrixCoefficient(zeta.FESpace()->GetMesh()->SpaceDimension()),
        zeta_(&zeta), G_(G), map_(map) {}
  void Eval(mfem::DenseMatrix& M, mfem::ElementTransformation& T,
            const mfem::IntegrationPoint& ip) override;

 private:
  const mfem::GridFunction* zeta_;
  mfem::real_t G_;
  Diffeomorphism* map_;
  mfem::Vector g_, g0_;
  mfem::DenseMatrix F_, Fi_;
};

/**
 * @brief An applied potential @f$\psi@f$ of the reference state, the
 * centrifugal potential of a rotating body: it is added to the
 * gravitational potential where a density meets it. The fluid's level
 * is then @f$\zeta + \psi@f$ (EquilibriumPotential::SetAppliedPotential())
 * and the loads gain the force @f$\rho\nabla\psi@f$ on the solid and on
 * the fluid,
 * @f[
 *   L[\mathbf v] \mathrel{+}= \int_S\rho\,\nabla\psi\cdot\mathbf v\,dV
 *   + \int_\Omega\hat\rho(\zeta + \psi)\,\nabla\psi\cdot\mathbf V\,dX .
 * @f]
 * Nothing is owned. With a mapping of the mesh onto the body the value
 * and the gradient are those at the image of the mesh's point,
 * @f$\psi\circ\boldsymbol\xi@f$ and
 * @f$(\nabla\psi)\circ\boldsymbol\xi@f$, and the solid's density is
 * per unit volume of the mesh, as EquilibriumPotential takes it.
 */
struct AppliedPotential {
  mfem::Coefficient* value = nullptr;
  mfem::VectorCoefficient* gradient = nullptr;
  /// The solid's density, on the solid's mesh.
  mfem::Coefficient* solid_density = nullptr;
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
 * @param applied An applied potential (AppliedPotential), or null.
 * @param map A mapping of the mesh onto the body, or null: the body is
 * then the mesh as it is, its shape in the mesh's nodes. With a mapping
 * the mesh is a reference and the body its image; the potential is the
 * one EquilibriumPotential finds with the same mapping, held on the
 * mesh; the forms are pulled back,
 * @f$\int\mathbf S : \nabla_x\mathbf w\,dV =
 * \int J\,(\mathbf S\circ\boldsymbol\xi)\,F^{-T} : \nabla\mathbf w\,dX@f$,
 * and the loads are on the same degrees of freedom: a displacement of
 * the body at the image of each of the mesh's points. The continuation
 * acts on the mesh, so the radial ones serve a body whose walls are
 * spheres in the mesh though not in space. The mapping must be one that
 * can be evaluated on both SubMeshes: a function of position, or a
 * discrete one held on each (DisplacedDiffeomorphism).
 *
 * Serial or parallel by the spaces.
 */
ReferenceLoad AssembleReferenceLoad(
    mfem::FiniteElementSpace& fes_u, mfem::FiniteElementSpace& fes_complement,
    const mfem::Operator& continuation, const mfem::GridFunction& potential,
    mfem::real_t G, const std::vector<ProfileRegion>& fluids,
    const mfem::IntegrationRule* rule = nullptr,
    const AppliedPotential* applied = nullptr, Diffeomorphism* map = nullptr);

/** @brief What ReferenceEquilibriumStress does about a component that is
 * not in balance. The measure is RigidImbalance(). */
struct RigidBalanceOptions {
  /** @brief A warning is printed above this. */
  mfem::real_t warn = 1e-3;
  /** @brief The construction is refused above this; by default never. */
  mfem::real_t refuse = std::numeric_limits<mfem::real_t>::infinity();
};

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
   * @param deviatoric The Stokes problem in its deviatoric form
   * (StokesSaddleSolver): the stress is then @f$-q\,\mathbf 1 +
   * 2\mu\operatorname{dev}\mathbf e(\mathbf v)@f$ and StressNorm() is
   * the norm of its deviator exactly.
   * @param components The connected components of a solid that is not
   * connected (a mantle, and an inner core in the fluid between), each
   * by its domain attributes; null is one component. Each must be in
   * balance by itself: for a component immersed in a fluid that is the
   * principle of Archimedes and its counterpart for the torque, a
   * condition on where the component is, which the loads either meet or
   * do not. RigidLoad() reports each component's; the stress is found
   * outside the rigid motions of each, so that what it balances is the
   * load less that part, not the load of the model as given.
   * @param balance When to warn of that, and whether to refuse.
   * @param map The mapping the loads were made with, or null. The Stokes
   * problem is then that of the mapped body, pulled back
   * (StokesSaddleSolver); the velocity is the body's at the image of the
   * mesh's point; the norm, the fluxes and the rigid motions are the
   * mapped body's; and Eval() returns the pull-back
   * @f$J F^{-1}(\mathbf T\circ\boldsymbol\xi)F^{-T}@f$ that the
   * referential problems take. Not owned.
   */
  ReferenceEquilibriumStress(mfem::FiniteElementSpace& fes_u,
                             mfem::FiniteElementSpace& fes_p,
                             const ReferenceLoad& load,
                             const mfem::Vector* data = nullptr,
                             mfem::Coefficient* weight = nullptr,
                             bool deviatoric = false,
                             const std::vector<mfem::Array<int>>* components =
                                 nullptr,
                             const RigidBalanceOptions& balance = {},
                             Diffeomorphism* map = nullptr);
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
   * of the flow's divergence; the two agree as the mesh is refined. In
   * the deviatoric form it is @f$\int_S\mu|\operatorname{dev}\mathbf
   * e(\mathbf v)|^2\,dV@f$, the deviator's norm itself. */
  mfem::real_t StressNorm() const { return norm_; }
  mfem::real_t OptimalStressNorm() const { return optimal_norm_; }
  /** @brief The second derivative of the norm in the data. */
  const mfem::DenseMatrix& DatumHessian() const { return hessian_; }
  /** @brief The load's pairing with each rigid motion (translations,
   * then rotations about the origin) of each component in turn: the net
   * force and torque on it in the discrete reference, which no stress
   * balances. For the whole body these are a discretisation error. For
   * a component in a fluid they are also its weight less the weight of
   * the fluid it displaces, and vanish only where it floats. */
  const mfem::Vector& RigidLoad() const { return rigid_load_; }
  /** @brief For each component, how far its load is from balance: the
   * largest over its rigid motions @f$\mathbf r@f$ of
   * @f$|L[\mathbf r]| / (\|L\|\,\|\mathbf r\|)@f$, with @f$L@f$ the
   * load on the component's degrees of freedom and the norms those of
   * the coefficients. Between zero and one, and without units; the
   * discretisation alone leaves it small and falling with the mesh. */
  const mfem::Vector& RigidImbalance() const { return imbalance_; }

  /** @brief The Stokes velocity and pressure at the data in use. */
  const mfem::GridFunction& Velocity() const { return *v_; }
  const mfem::GridFunction& Pressure() const { return *q_; }

  /** @brief @f$\mathbf T_k@f$, the stress in balance with unit pressure
   * on the wall of region @p k and no other load: the stress's
   * derivative in that region's datum. It reads this object's fields and
   * must not outlive it. */
  std::unique_ptr<mfem::MatrixCoefficient> UnitPressureStress(int k) const;

  /** @brief The Stokes solver, for a SelfEquilibratedStress on the same
   * spaces to share. */
  const StokesSaddleSolver& Solver() const { return *solver_; }

 private:
  mfem::real_t Dot(const mfem::Vector& a, const mfem::Vector& b) const;

  mfem::FiniteElementSpace* fes_u_;
  mfem::Coefficient* weight_;
  bool deviatoric_;
  Diffeomorphism* map_ = nullptr;
  std::unique_ptr<StokesSaddleSolver> solver_;
  std::unique_ptr<mfem::GridFunction> v_, q_;
  std::vector<std::unique_ptr<mfem::GridFunction>> unit_v_, unit_q_;
  mfem::Vector data_, optimal_, fluxes_, rigid_load_, imbalance_;
  mfem::DenseMatrix hessian_, grad_;
  mfem::real_t norm_ = 0.0, optimal_norm_ = 0.0;
};

/**
 * @brief A self-equilibrated stress made from any symmetric tensor field
 * @f$\mathbf S@f$ on the solid:
 * @f$\mathbf T_0 = \mathbf S - \mathbf T_S@f$, where
 * @f$\mathbf T_S = -q\,\mathbf 1 + 2\mu\,\mathbf e(\mathbf v)@f$ is the
 * minimum-deviatoric stress with
 * @f$\int_S\mathbf T_S : \nabla\mathbf w\,dV =
 * \int_S\mathbf S : \nabla\mathbf w\,dV@f$ for every discrete
 * @f$\mathbf w@f$, by one Stokes solve. Then
 * @f$\int_S\mathbf T_0 : \nabla\mathbf w\,dV = 0@f$ for every discrete
 * @f$\mathbf w@f$: added to an equilibrium stress it leaves the balance
 * with the loads as it was. The map from @f$\mathbf S@f$ is linear, and
 * a field that is already self-equilibrated is returned to within the
 * discretisation's error.
 *
 * @f$\mathbf S@f$ must be symmetric (its pairing with a rotation is then
 * zero, as a stress's must be). The balance is exact for forms on the
 * rule given here.
 *
 * Serial or parallel by the spaces.
 */
class SelfEquilibratedStress : public mfem::MatrixCoefficient {
 public:
  /**
   * @param fes_u The displacement space on the solid; not owned.
   * @param fes_p A scalar space on the same mesh, at least one order
   * lower; not owned.
   * @param S The field; not owned, and read whenever this is evaluated.
   * @param rule The rule of @f$\int\mathbf S : \nabla\mathbf w@f$; null
   * takes order 2p + 2 of the mesh's geometry, as
   * AssembleReferenceLoad() does.
   * @param solver A Stokes solver on the same spaces to share
   * (ReferenceEquilibriumStress::Solver()); null makes one, with
   * @p weight and @p deviatoric as ReferenceEquilibriumStress takes
   * them.
   */
  SelfEquilibratedStress(mfem::FiniteElementSpace& fes_u,
                         mfem::FiniteElementSpace& fes_p,
                         mfem::MatrixCoefficient& S,
                         const mfem::IntegrationRule* rule = nullptr,
                         const StokesSaddleSolver* solver = nullptr,
                         mfem::Coefficient* weight = nullptr,
                         bool deviatoric = false);
  ~SelfEquilibratedStress();

  void Eval(mfem::DenseMatrix& T0, mfem::ElementTransformation& T,
            const mfem::IntegrationPoint& ip) override;

  /** @brief The Stokes fields of the part taken away. */
  const mfem::GridFunction& Velocity() const { return *v_; }
  const mfem::GridFunction& Pressure() const { return *q_; }

 private:
  mfem::MatrixCoefficient* S_;
  mfem::Coefficient* weight_;
  bool deviatoric_;
  std::unique_ptr<StokesSaddleSolver> own_solver_;
  std::unique_ptr<mfem::GridFunction> v_, q_;
  mfem::DenseMatrix grad_, part_;
};

}  // namespace Calidore
