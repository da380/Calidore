/**
 * @file fluid_forms.hpp
 * @brief The forms of a hydrostatic fluid region given by its pressure
 * profile, at a deformed state: the fluid's term of the one functional
 * of the body, its first derivatives and its second.
 *
 * A fluid region @f$\Omega_0@f$ has no displacement of its own. With
 * the solid's displacement continued into it, @f$\mathbf F = \mathbf 1 +
 * \nabla\mathbf U@f$ and @f$J = \det\mathbf F@f$, the referential
 * potential @f$\zeta@f$, and one number @f$\gamma@f$ for a neutral
 * region, the fluid enters the functional as
 * @f[
 *   -\int_{\Omega_0}\Pi(\zeta - \gamma)\,J\,dX + \gamma\,m_0 ,
 * @f]
 * @f$\Pi@f$ the pressure as a function of the level (PressureProfile),
 * @f$\hat\rho = -\Pi'@f$ the density and @f$m_0@f$ the region's mass.
 * The follower load on the wall, the wall's buoyancy, the fluid's source
 * of gravity and the conservation of its mass are the derivatives of
 * this term. With @f$\mathbf H_V = \mathbf F^{-1}\nabla\mathbf V@f$,
 * @f$\operatorname{tr}\mathbf H_V = \mathbf F^{-T} : \nabla\mathbf V@f$,
 * and everything at the level @f$c = \zeta - \gamma@f$:
 *
 * | | form | made of |
 * |---|---|---|
 * | energy | @f$-\int\Pi J@f$ | ProfileFluidCoefficient (Energy) |
 * | @f$r_u@f$ | @f$-\int\Pi J\operatorname{tr}\mathbf H_V@f$ | ProfileFluidStressCoefficient (Pressure) in DomainLFDeformationGradientIntegrator |
 * | @f$r_\zeta@f$ | @f$\int\hat\rho J\eta@f$ | ProfileFluidCoefficient (Mass) in mfem::DomainLFIntegrator |
 * | @f$r_\gamma@f$ | @f$m_0 - \int\hat\rho J@f$ | ProfileFluidCoefficient (Mass), integrated |
 * | @f$K_{uu}@f$ | @f$-\int\Pi J[\operatorname{tr}\mathbf H_V\operatorname{tr}\mathbf H_{V'} - \operatorname{tr}(\mathbf H_V\mathbf H_{V'})]@f$ | ProfileFluidGeometricIntegrator |
 * | @f$K_{u\zeta}@f$ | @f$\int\hat\rho\,\eta J\operatorname{tr}\mathbf H_V@f$ | ProfileFluidCouplingIntegrator |
 * | @f$K_{\zeta\zeta}@f$ | @f$\int\hat\rho' J\eta\eta'@f$ | ProfileFluidCoefficient (MassDerivative) in mfem::MassIntegrator |
 * | @f$K_{u\gamma}@f$ | @f$-\int\hat\rho J\operatorname{tr}\mathbf H_V@f$ | ProfileFluidStressCoefficient (Density) in DomainLFDeformationGradientIntegrator, negated |
 * | @f$K_{\zeta\gamma}@f$ | @f$-\int\hat\rho' J\eta@f$ | ProfileFluidCoefficient (MassDerivative) in mfem::DomainLFIntegrator, negated |
 * | @f$K_{\gamma\gamma}@f$ | @f$\int\hat\rho' J@f$ | ProfileFluidCoefficient (MassDerivative), integrated |
 *
 * The forms are derivatives of one another when all are on one
 * quadrature rule. Nothing here refers to the geometry of the level
 * surfaces or to the wall.
 *
 * **With an applied potential** @f$\psi@f$ given in space (the
 * centrifugal potential of a rotating frame, SpatialPotential) the
 * level is @f$c = \zeta + \psi(\mathbf X + \mathbf U) - \gamma@f$:
 * the fluid lies on the levels of the geopotential where it is. The
 * forms above are then at that level, and the displacement enters
 * through @f$\psi@f$ as well. With @f$\mathbf g = \nabla\psi@f$ and
 * @f$\mathbf H = \nabla\nabla\psi@f$ at the point's place, the terms
 * further to those above:
 *
 * | | form | made of |
 * |---|---|---|
 * | @f$r_u@f$ | @f$\int\hat\rho J\,\mathbf g\cdot\mathbf V@f$ | ProfileFluidAppliedForceCoefficient (Mass) in mfem::VectorDomainLFIntegrator |
 * | @f$K_{uu}@f$ | @f$\int[\hat\rho' J(\mathbf g\cdot\mathbf V)(\mathbf g\cdot\mathbf V') + \hat\rho J\,\mathbf V\cdot\mathbf H\mathbf V' + \hat\rho J((\mathbf g\cdot\mathbf V)\operatorname{tr}\mathbf H_{V'} + (\mathbf g\cdot\mathbf V')\operatorname{tr}\mathbf H_V)]@f$ | ProfileFluidGeometricIntegrator, which adds them |
 * | @f$K_{u\zeta}@f$ | @f$\int\hat\rho' J(\mathbf g\cdot\mathbf V)\eta@f$ | ProfileFluidCouplingIntegrator, which adds it |
 * | @f$K_{u\gamma}@f$ | @f$-\int\hat\rho' J\,\mathbf g\cdot\mathbf V@f$ | ProfileFluidAppliedForceCoefficient (MassDerivative), negated |
 * | @f$K_{u\gamma_k}@f$ | @f$-\int\partial_k\partial_c\Pi\,J\,\mathbf g\cdot\mathbf V@f$ | ProfileFluidAppliedForceCoefficient (GammaLevel), negated |
 */

#pragma once

#include "mfem.hpp"
#include "Calidore/fluid_equation_of_state.hpp"
#include "Calidore/mappings.hpp"
#include "Calidore/pressure_profile.hpp"
#include "Calidore/spatial_potential.hpp"

namespace Calidore {

/**
 * @brief The state of a profile fluid that its forms read: the profile,
 * the potential as a field on the mesh the form is assembled on, the
 * shift @f$\gamma@f$ of the level, and the configuration.
 *
 * Nothing is owned, and the potential, the shift and the mapping are
 * read as they are when a form is assembled.
 */
struct ProfileFluidState {
  const PressureProfile* profile = nullptr;
  /// The referential potential, on the mesh of the form.
  const mfem::GridFunction* potential = nullptr;
  /// The shift of the level; null is zero.
  const mfem::real_t* gamma = nullptr;
  /// The configuration @f$X \mapsto X + U@f$; null is the identity.
  Diffeomorphism* map = nullptr;
  /// The fluid's elements, as a marker by attribute of the form's mesh;
  /// null is every element. Elsewhere the coefficients are zero and the
  /// integrators add nothing, so that a form over a larger mesh needs no
  /// marker of its own.
  const mfem::Array<int>* attributes = nullptr;
  /// A potential given in space, added to the potential in the level at
  /// the point's place (its image under the configuration); null is
  /// none.
  const SpatialPotential* applied = nullptr;

  /// Whether an element is the fluid's.
  bool Holds(const mfem::ElementTransformation& T) const {
    return !attributes || (T.Attribute <= attributes->Size() &&
                           (*attributes)[T.Attribute - 1]);
  }

  /// The potential that acts on the fluid at a point: the referential
  /// potential, with the applied one at the point's place.
  mfem::real_t Potential(mfem::ElementTransformation& T,
                         const mfem::IntegrationPoint& ip) const {
    mfem::real_t c = potential->GetValue(T, ip);
    if (applied) {
      mfem::Vector x;
      MappedPosition(map, T, ip, x);
      c += applied->Value(x);
    }
    return c;
  }

  /// The level at a point.
  mfem::real_t Level(mfem::ElementTransformation& T,
                     const mfem::IntegrationPoint& ip) const {
    return Potential(T, ip) - (gamma ? *gamma : 0.0);
  }
};

/**
 * @brief The fluid's weight in an applied potential, as a force on the
 * continued displacement: @f$w\,J\,\nabla\psi@f$ at the point's place,
 * @f$w@f$ the density, its derivative in the level, or (a stratified
 * fluid's) @f$\partial_k\partial_c\Pi@f$. Zero outside the fluid and
 * without an applied potential.
 */
class ProfileFluidAppliedForceCoefficient : public mfem::VectorCoefficient {
 public:
  enum class Kind {
    Mass,            ///< @f$\hat\rho J\,\mathbf g@f$
    MassDerivative,  ///< @f$\hat\rho' J\,\mathbf g@f$
    GammaLevel,      ///< @f$\partial_k\partial_c\Pi\,J\,\mathbf g@f$
  };
  ProfileFluidAppliedForceCoefficient(int dim, const ProfileFluidState& state,
                                      Kind kind, int k = 0);
  void Eval(mfem::Vector& V, mfem::ElementTransformation& T,
            const mfem::IntegrationPoint& ip) override;

 private:
  ProfileFluidState state_;
  Kind kind_;
  int k_;
  mfem::Vector x_;
};

/** @brief A scalar density of the fluid's forms at a point. */
class ProfileFluidCoefficient : public mfem::Coefficient {
 public:
  enum class Kind {
    Energy,          ///< @f$-\Pi J@f$
    Mass,            ///< @f$\hat\rho J@f$
    MassDerivative,  ///< @f$\hat\rho' J@f$
  };
  ProfileFluidCoefficient(const ProfileFluidState& state, Kind kind)
      : state_(state), kind_(kind) {}
  mfem::real_t Eval(mfem::ElementTransformation& T,
                    const mfem::IntegrationPoint& ip) override;

 private:
  ProfileFluidState state_;
  Kind kind_;
};

/** @brief @f$-\Pi J\mathbf F^{-T}@f$ (the fluid's first Piola stress,
 * whose pairing with @f$\nabla\mathbf V@f$ is the fluid's term of
 * @f$r_u@f$) or @f$\hat\rho J\mathbf F^{-T}@f$. */
class ProfileFluidStressCoefficient : public mfem::MatrixCoefficient {
 public:
  enum class Kind {
    Pressure,  ///< @f$-\Pi J\mathbf F^{-T}@f$
    Density,   ///< @f$\hat\rho J\mathbf F^{-T}@f$
  };
  ProfileFluidStressCoefficient(int dim, const ProfileFluidState& state,
                                Kind kind)
      : mfem::MatrixCoefficient(dim), state_(state), kind_(kind) {}
  void Eval(mfem::DenseMatrix& M, mfem::ElementTransformation& T,
            const mfem::IntegrationPoint& ip) override;

 private:
  ProfileFluidState state_;
  Kind kind_;
  mfem::DenseMatrix F_;
};

/**
 * @brief The fluid's term of @f$K_{uu}@f$,
 * @f[
 *   (\mathbf V, \mathbf V') \mapsto -\int\Pi\,J\,\bigl[
 *   \operatorname{tr}\mathbf H_V\operatorname{tr}\mathbf H_{V'}
 *   - \operatorname{tr}(\mathbf H_V\mathbf H_{V'})\bigr]\,dX ,
 * @f]
 * the second variation of the volume element weighted by the pressure:
 * the stiffness of the follower load. Symmetric; on a vector space of
 * the mesh's dimension, byNODES or byVDIM.
 */
class ProfileFluidGeometricIntegrator : public mfem::BilinearFormIntegrator {
 public:
  explicit ProfileFluidGeometricIntegrator(
      const ProfileFluidState& state, const mfem::IntegrationRule* ir = nullptr)
      : mfem::BilinearFormIntegrator(ir), state_(state) {}

  void AssembleElementMatrix(const mfem::FiniteElement& el,
                             mfem::ElementTransformation& Trans,
                             mfem::DenseMatrix& elmat) override;

 private:
  ProfileFluidState state_;
  mfem::DenseMatrix dshape_, g_, F_, Finv_, hessian_;
  mfem::Vector shape_, x_, gradient_;
};

/**
 * @brief The fluid's term of @f$K_{u\zeta}@f$,
 * @f[
 *   (\mathbf V, \eta) \mapsto \int\hat\rho\,\eta\,J\,
 *   \operatorname{tr}\mathbf H_V\,dX ,
 * @f]
 * with the displacement the trial space and the potential the test
 * space, or the other way about, both on one mesh.
 */
class ProfileFluidCouplingIntegrator : public mfem::BilinearFormIntegrator {
 public:
  /** @param potential_is_trial The transposed form: the potential the
   * trial space and the displacement the test space. */
  explicit ProfileFluidCouplingIntegrator(
      const ProfileFluidState& state, const mfem::IntegrationRule* ir = nullptr,
      bool potential_is_trial = false)
      : mfem::BilinearFormIntegrator(ir),
        state_(state),
        potential_is_trial_(potential_is_trial) {}

  void AssembleElementMatrix2(const mfem::FiniteElement& trial_fe,
                              const mfem::FiniteElement& test_fe,
                              mfem::ElementTransformation& Trans,
                              mfem::DenseMatrix& elmat) override;

 private:
  ProfileFluidState state_;
  bool potential_is_trial_;
  mfem::DenseMatrix dshape_, g_, F_, Finv_;
  mfem::Vector shape_, u_shape_, x_, gradient_;
};

/**
 * @brief The densities of a stratified fluid's border: the derivatives
 * of its pressure in the coefficients of the change of its Bernoulli
 * function, at the level of a point, times @f$J@f$.
 *
 * | | density | where |
 * |---|---|---|
 * | @f$r_{\gamma_k}@f$ | @f$m_k - \int\partial_k\Pi\,J@f$ | Gamma, integrated |
 * | @f$K_{\zeta\gamma_k}@f$ | @f$-\int\partial_k\partial_c\Pi\,J\,\eta@f$ | GammaLevel in mfem::DomainLFIntegrator, negated |
 * | @f$K_{\gamma_k\gamma_l}@f$ | @f$-\int\partial_k\partial_l\Pi\,J@f$ | GammaGamma, integrated, negated |
 * | @f$K_{u\gamma_k}@f$ | @f$-\int\partial_k\Pi\,J\operatorname{tr}\mathbf H_V@f$ | StratifiedFluidStressCoefficient in DomainLFDeformationGradientIntegrator, negated |
 *
 * The state's profile is a StratifiedProfile, at its coefficients as
 * they are when a form is assembled; the state's shift of the level is
 * not used (it is the profile's business).
 */
class StratifiedFluidCoefficient : public mfem::Coefficient {
 public:
  enum class Kind {
    Gamma,       ///< @f$\partial_k\Pi\,J@f$
    GammaLevel,  ///< @f$\partial_k\partial_c\Pi\,J@f$
    GammaGamma,  ///< @f$\partial_k\partial_l\Pi\,J@f$
  };
  StratifiedFluidCoefficient(const ProfileFluidState& state, Kind kind, int k,
                             int l = 0);
  mfem::real_t Eval(mfem::ElementTransformation& T,
                    const mfem::IntegrationPoint& ip) override;

 private:
  ProfileFluidState state_;
  const StratifiedProfile* profile_;
  Kind kind_;
  int k_, l_;
};

/** @brief @f$\partial_k\Pi\,J\mathbf F^{-T}@f$ of a stratified fluid. */
class StratifiedFluidStressCoefficient : public mfem::MatrixCoefficient {
 public:
  StratifiedFluidStressCoefficient(int dim, const ProfileFluidState& state,
                                   int k);
  void Eval(mfem::DenseMatrix& M, mfem::ElementTransformation& T,
            const mfem::IntegrationPoint& ip) override;

 private:
  ProfileFluidState state_;
  const StratifiedProfile* profile_;
  int k_;
  mfem::DenseMatrix F_;
};

}  // namespace Calidore
