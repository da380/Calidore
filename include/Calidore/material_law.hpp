/**
 * @file material_law.hpp
 * @brief Hyperelastic laws about a given equilibrium state, and the
 * coefficients that evaluate them at a deformation.
 *
 * The reference configuration is the given equilibrium. With
 * @f$\mathbf F@f$ the deformation gradient from it and
 * @f$\mathbf E = \tfrac12(\mathbf F^T\mathbf F - \mathbf 1)@f$ the Green
 * strain, a law gives the strain energy per unit reference volume
 * @f$W(X, \mathbf E)@f$, the second Piola--Kirchhoff stress
 * @f$\mathbf S = \partial W/\partial\mathbf E@f$ and the tensor
 * @f$\partial\mathbf S/\partial\mathbf E@f$. The first Piola--Kirchhoff
 * stress is @f$\mathbf P = \mathbf F\mathbf S@f$. No stress-free state
 * appears: at @f$\mathbf E = 0@f$ the stress is the equilibrium stress
 * of the reference configuration and the tensor is the second elastic
 * tensor there.
 *
 * Symmetric tensors are passed as Mandel vectors in the ordering of
 * SymmetricTensorBasis (components scaled by 1 on the diagonal and
 * @f$\sqrt2@f$ off it), in which the contraction of two tensors is the
 * dot product of their vectors and a fourth-order tensor with the
 * classical symmetries is a symmetric matrix.
 *
 * A law is asked in two ways. At a point (MaterialLaw::Evaluate()),
 * which is what a law must write. And at every point of a quadrature
 * space at once (MaterialLaw::EvaluateAtPoints()), on fields: the
 * default of that is a loop over the points that calls the first, and
 * a law overrides it where it has something better to do with the
 * whole field at once, a loop of its own on arrays among them.
 */

#pragma once

#include <memory>

#include "Calidore/elastic_tensor.hpp"
#include "Calidore/mappings.hpp"
#include "mfem.hpp"

namespace Calidore {

/** @brief The Green strain @f$\tfrac12(\mathbf F^T\mathbf F - \mathbf 1)@f$
 * of a deformation gradient, as a Mandel vector. */
void GreenStrain(const mfem::DenseMatrix& F, mfem::Vector& e);

/** @brief The symmetric d x d matrix of a Mandel vector. */
void MandelToMatrix(int dim, const mfem::Vector& s, mfem::DenseMatrix& S);

/** @brief The Mandel vector of a symmetric d x d matrix (its symmetric
 * part is taken). */
void MatrixToMandel(const mfem::DenseMatrix& S, mfem::Vector& s);

/**
 * @brief A hyperelastic law about a given equilibrium: at a point, the
 * energy density, the second Piola--Kirchhoff stress and its derivative
 * with respect to the Green strain.
 */
class MaterialLaw {
 public:
  explicit MaterialLaw(int dim)
      : dim_(dim), size_(SymmetricTensorBasis::Size(dim)) {}
  virtual ~MaterialLaw() = default;

  int SpaceDim() const { return dim_; }
  /** @brief The number of components of a symmetric tensor, d(d+1)/2. */
  int StrainSize() const { return size_; }

  /**
   * @brief Evaluate the law at a point.
   * @param e The Green strain, a Mandel vector.
   * @param S The second Piola--Kirchhoff stress, a Mandel vector; not
   * computed where null.
   * @param tangent The derivative of the stress with respect to the
   * strain, a Mandel matrix; not computed where null.
   * @return The energy density, per unit reference volume.
   */
  virtual mfem::real_t Evaluate(mfem::ElementTransformation& T,
                                const mfem::IntegrationPoint& ip,
                                const mfem::Vector& e, mfem::Vector* S,
                                mfem::DenseMatrix* tangent) = 0;

  /**
   * @brief Evaluate the law at every point of a quadrature space.
   *
   * The fields are by point, in the space's order of elements and of
   * each element's points. Here it is a loop on the host over the
   * points that calls Evaluate() with the element's transformation at
   * each; a law may override it. An override has no transformation in
   * hand: what it needs of the body (its moduli) it samples at the
   * points itself, once.
   *
   * @param strain The Green strain: a Mandel vector a point, on a
   * QuadratureSpace of the law's mesh.
   * @param energy The energy density, one number a point; not computed
   * where null.
   * @param stress The second Piola--Kirchhoff stress, a Mandel vector a
   * point; not computed where null.
   * @param tangent The derivative of the stress in the strain, a Mandel
   * matrix a point, by columns; not computed where null.
   * The fields asked for are put on the strain's space with their
   * sizes where they are not on it already.
   * @return The number of points at which the law could not be
   * evaluated, whose values are then not to be used: none here, where
   * Evaluate() answers or aborts.
   */
  virtual int EvaluateAtPoints(const mfem::QuadratureFunction& strain,
                               mfem::QuadratureFunction* energy,
                               mfem::QuadratureFunction* stress,
                               mfem::QuadratureFunction* tangent);

  /**
   * @brief The derivative of the tangent of Evaluate() along a direction
   * of the strain: the Mandel matrix
   * @f$\partial^2\mathbf S/\partial\mathbf E^2 : \mathbf D@f$, the third
   * derivative of an energy on one direction, which the second order of
   * a derivative (a Hessian on a vector) asks for.
   *
   * A law need not write it. Here it is by central differences of the
   * tangent Evaluate() returns, the strain moved either way along the
   * direction by 1e-5 of one more than the strain's size: good to some
   * 1e-9 of the tangent's change over a strain of order one. A law that
   * has it in closed form overrides this; the two are then held together
   * by a test. To ask for the differences of a law that has its own:
   * `law.MaterialLaw::TangentDerivative(...)`.
   *
   * @param e The Green strain, a Mandel vector.
   * @param direction @f$\mathbf D@f$, a Mandel vector.
   * @param derivative The Mandel matrix, resized.
   */
  virtual void TangentDerivative(mfem::ElementTransformation& T,
                                 const mfem::IntegrationPoint& ip,
                                 const mfem::Vector& e,
                                 const mfem::Vector& direction,
                                 mfem::DenseMatrix& derivative);

  /**
   * @brief Whether the tangent of Evaluate() changes with the strain. A
   * law whose stress is affine in the strain says no, and is then not
   * asked for TangentDerivative(), which is nothing.
   */
  virtual bool TangentDependsOnStrain() const { return true; }

  /**
   * @brief Whether the tangent of Evaluate() is a symmetric matrix, as
   * the derivative of a stress that is the derivative of an energy is.
   * A law whose stress has no energy says no here: the problems that
   * take it then solve their linear systems by a method that needs no
   * symmetry, and what Evaluate() returns as the energy is not one.
   */
  virtual bool SymmetricTangent() const { return true; }

  /**
   * @brief The law of the reference state: the one whose stress at the
   * reference configuration is the equilibrium stress there, which an
   * incremental residual takes off. The law itself, unless its stress
   * holds more than the reference's (a stage of a law with internal
   * variables holds a history: StageLaw).
   */
  virtual MaterialLaw& ReferenceLaw() { return *this; }

 private:
  int dim_, size_;
};

/**
 * @brief The quadratic law with a prescribed equilibrium stress,
 * @f[
 *   W = \mathbf T_0 : \mathbf E + \tfrac12\,\mathbf E : \Xi : \mathbf E,
 *   \qquad \mathbf S = \mathbf T_0 + \Xi : \mathbf E,
 * @f]
 * with @f$\mathbf T_0@f$ the equilibrium stress of the reference
 * configuration and @f$\Xi@f$ its second elastic tensor, the bare tensor
 * (BareElasticTensorCoefficient converts seismological moduli). It keeps
 * every geometric effect of a finite deformation and makes no statement
 * about the dependence of the moduli on strain.
 */
class QuadraticMaterialLaw : public MaterialLaw {
 public:
  /**
   * @param Xi The second elastic tensor, an n_s x n_s Mandel matrix
   * coefficient; not owned.
   * @param T0 The equilibrium stress, a symmetric d x d matrix
   * coefficient; not owned; null for a natural reference state.
   */
  QuadraticMaterialLaw(int dim, mfem::MatrixCoefficient& Xi,
                       mfem::MatrixCoefficient* T0 = nullptr);

  mfem::real_t Evaluate(mfem::ElementTransformation& T,
                        const mfem::IntegrationPoint& ip,
                        const mfem::Vector& e, mfem::Vector* S,
                        mfem::DenseMatrix* tangent) override;
  /** @brief Nothing: the stress is affine in the strain. */
  void TangentDerivative(mfem::ElementTransformation& T,
                         const mfem::IntegrationPoint& ip, const mfem::Vector& e,
                         const mfem::Vector& direction,
                         mfem::DenseMatrix& derivative) override;
  bool TangentDependsOnStrain() const override { return false; }

 private:
  mfem::MatrixCoefficient* Xi_;
  mfem::MatrixCoefficient* T0_;
  mfem::DenseMatrix Xi_q_, T0_q_;
  mfem::Vector t0_, s_;
};

/**
 * @brief A law with the isotropic terms of third order in the strain
 * added to another,
 * @f[
 *   W = W_{\mathrm{base}} + \frac{\nu_1}{6}(\operatorname{tr}\mathbf E)^3
 *   + \nu_2\,\operatorname{tr}\mathbf E\,\operatorname{tr}\mathbf E^2
 *   + \frac{4\nu_3}{3}\operatorname{tr}\mathbf E^3 ,
 * @f]
 * the general isotropic function of that order (Toupin and Bernstein's
 * constants; Murnaghan's are @f$l = \nu_1/2 + \nu_2@f$,
 * @f$m = \nu_2 + 2\nu_3@f$, @f$n = 4\nu_3@f$). Its stress is
 * @f$\tfrac{\nu_1}{2}(\operatorname{tr}\mathbf E)^2\mathbf 1 +
 * \nu_2(\operatorname{tr}\mathbf E^2\,\mathbf 1 +
 * 2\operatorname{tr}\mathbf E\,\mathbf E) + 4\nu_3\mathbf E^2@f$ and its
 * tangent depends on the strain.
 *
 * Over the quadratic law it is the first law in which the moduli change
 * with strain: the three constants fix, to first order, how the bulk and
 * the shear modulus change with pressure, which the quadratic law leaves
 * at the values its truncation implies. It is offered for trying whether
 * that dependence matters to a result, with constants from outside the
 * library.
 */
class ThirdOrderIsotropicLaw : public MaterialLaw {
 public:
  /** @param base The law to add to; not owned.
   * @param nu1, nu2, nu3 The three constants, which may vary over the
   * body; not owned. */
  ThirdOrderIsotropicLaw(MaterialLaw& base, mfem::Coefficient& nu1,
                         mfem::Coefficient& nu2, mfem::Coefficient& nu3);

  mfem::real_t Evaluate(mfem::ElementTransformation& T,
                        const mfem::IntegrationPoint& ip,
                        const mfem::Vector& e, mfem::Vector* S,
                        mfem::DenseMatrix* tangent) override;
  /** @brief In closed form: the terms of third order have a tangent that
   * is linear in the strain, whose derivative along a direction is that
   * tangent at the direction; with the base law's. */
  void TangentDerivative(mfem::ElementTransformation& T,
                         const mfem::IntegrationPoint& ip, const mfem::Vector& e,
                         const mfem::Vector& direction,
                         mfem::DenseMatrix& derivative) override;

 private:
  // The tangent of the terms of third order at a strain, added.
  void AddTangent(mfem::real_t nu1, mfem::real_t nu2, mfem::real_t nu3,
                  const mfem::Vector& e, mfem::DenseMatrix& tangent);

  MaterialLaw* base_;
  mfem::Coefficient* nu_[3];
  mfem::DenseMatrix E_, E2_, H_, D_;
  mfem::Vector unit_, column_;
};

/**
 * @brief A law about an equilibrium that is the image of the mesh under
 * a mapping, as a law about the mesh.
 *
 * The mesh is then a reference of labels, @f$\varphi_e@f$ takes it to
 * the equilibrium configuration with gradient @f$\mathbf F_e@f$ and
 * Jacobian @f$J_e@f$, and a configuration has the gradient
 * @f$\hat{\mathbf F}@f$ from the mesh. The deformation from equilibrium
 * is @f$\mathbf F = \hat{\mathbf F}\mathbf F_e^{-1}@f$, so that with
 * @f$\mathbf G = \mathbf F_e^{-1}@f$
 * @f[
 *   \mathbf E = \mathbf G^T\hat{\mathbf E}\,\mathbf G
 *   + \tfrac12(\mathbf G^T\mathbf G - \mathbf 1),
 * @f]
 * and the energy per unit volume of the mesh is
 * @f$\hat W = J_e\,W(\mathbf E)@f$, with stress
 * @f$\hat{\mathbf S} = J_e\,\mathbf G\,\mathbf S\,\mathbf G^T@f$ and the
 * tangent transformed likewise. At @f$\hat{\mathbf F} = \mathbf F_e@f$
 * the strain from equilibrium vanishes and the stress is the pull-back
 * of the equilibrium stress.
 *
 * The inner law is evaluated at points of the mesh: where it varies over
 * the body, its coefficients are to be those of the point's image (a
 * field of position composed with the mapping).
 */
class MappedMaterialLaw : public MaterialLaw {
 public:
  /** @param law The law about the equilibrium; not owned.
   * @param equilibrium @f$\varphi_e@f$; not owned. */
  MappedMaterialLaw(MaterialLaw& law, Diffeomorphism& equilibrium);

  mfem::real_t Evaluate(mfem::ElementTransformation& T,
                        const mfem::IntegrationPoint& ip,
                        const mfem::Vector& e, mfem::Vector* S,
                        mfem::DenseMatrix* tangent) override;
  /** @brief The strains taken to the equilibrium's at every point, the
   * inner law's EvaluateAtPoints() on them, and its energy, stress and
   * tangent brought back: an inner law's own way with a field is kept. */
  int EvaluateAtPoints(const mfem::QuadratureFunction& strain,
                       mfem::QuadratureFunction* energy,
                       mfem::QuadratureFunction* stress,
                       mfem::QuadratureFunction* tangent) override;
  bool SymmetricTangent() const override { return law_->SymmetricTangent(); }
  /** @brief The inner law's, along the direction taken to the
   * equilibrium's strain, brought back as the tangent is. */
  void TangentDerivative(mfem::ElementTransformation& T,
                         const mfem::IntegrationPoint& ip, const mfem::Vector& e,
                         const mfem::Vector& direction,
                         mfem::DenseMatrix& derivative) override;
  bool TangentDependsOnStrain() const override {
    return law_->TangentDependsOnStrain();
  }
  /** @brief The inner law's reference law about the same equilibrium. */
  MaterialLaw& ReferenceLaw() override;

 private:
  // At a point: Q_ and e0_ of E = Q e^ + e0, and the Jacobian J_e.
  mfem::real_t Congruence(mfem::ElementTransformation& T,
                          const mfem::IntegrationPoint& ip);

  MaterialLaw* law_;
  Diffeomorphism* equilibrium_;
  std::unique_ptr<MappedMaterialLaw> reference_;
  MaterialLaw* reference_of_ = nullptr;
  mfem::DenseMatrix G_, GtG_, Q_, D_, QtD_, s1_, s2_, s3_;
  mfem::Vector e0_, e_, s_, d_;
  // The inner law's fields of EvaluateAtPoints(), and the congruence of
  // each point between the two passes.
  mfem::QuadratureFunction inner_strain_, inner_stress_, inner_tangent_;
  mfem::Vector congruences_, jacobians_;
};

namespace detail {

/** @brief The quadrature space of a field at points, which must be one
 * on the elements of a mesh. */
mfem::QuadratureSpace& PointsOf(const mfem::QuadratureFunction& field);

/** @brief A field put on a space with a number of components a point,
 * where it is not so already. */
void PutOnPoints(mfem::QuadratureFunction& field, mfem::QuadratureSpace& space,
                 int components);

}  // namespace detail

/**
 * @brief A law at every point of a rule at the deformation of a mapping:
 * one evaluation of the law for all that is read of it at a state.
 *
 * The coefficients below each ask the law for themselves at the point
 * they are evaluated at, so that a residual and the two stiffnesses of
 * its tangent ask it three times over. With one of these they read
 * fields instead (their UsePoints()): Evaluate() forms the mapping's
 * gradient and the Green strain at every point of the space, asks the
 * law once through MaterialLaw::EvaluateAtPoints(), and keeps the
 * stress, with the energy and the tangent where asked for. The stress
 * of the law's reference law at the reference mapping, which the
 * incremental forms take off, is made once.
 *
 * The fields are those of the last Evaluate(), and are read while they
 * stand: whoever changes the mapping says so (Invalidate()), and from
 * then until the next Evaluate() a coefficient asks the law for itself,
 * as it does without this, and as it does for a field the last
 * evaluation did not make and at a point that is not one of the
 * space's rule. So a coefficient never returns a value of another
 * state than the mapping's, so long as every change of the mapping is
 * told; what is lost by a reading out of turn is the one evaluation.
 */
class LawAtPoints {
 public:
  /** @param law The law about the mesh; not owned.
   * @param map The configuration; not owned.
   * @param reference The reference mapping of the incremental forms, or
   * null; not owned.
   * @param space The quadrature space of the rule; not owned. */
  LawAtPoints(MaterialLaw& law, Diffeomorphism& map, Diffeomorphism* reference,
              mfem::QuadratureSpace& space);

  /** @brief The law at the mapping as it is now: the stress, with the
   * energy and the tangent as asked. Returns the number of points at
   * which the law could not be evaluated
   * (MaterialLaw::EvaluateAtPoints()). */
  int Evaluate(bool energy, bool tangent);

  /** @brief The mapping has changed: the fields stand no longer. */
  void Invalidate() { valid_ = false; }
  bool HasEnergy() const { return valid_ && has_energy_; }
  bool HasTangent() const { return valid_ && has_tangent_; }

  /** @brief The number of a point of the rule in the fields; -1 where
   * the fields do not stand, or for a point that is not one of the
   * rule's on an element of the mesh. */
  int Point(mfem::ElementTransformation& T,
            const mfem::IntegrationPoint& ip) const;

  /** @brief @f$W@f$ at a point, less
   * @f$\mathbf P_0 : (\mathbf F - \mathbf F_0)@f$ with a reference. */
  mfem::real_t Energy(int point) const;
  /** @brief @f$\mathbf F\mathbf S@f$ at a point, less the reference's
   * @f$\mathbf P_0@f$ with a reference. */
  void FirstPiolaKirchhoff(int point, mfem::DenseMatrix& P) const;
  void SecondPiolaKirchhoff(int point, mfem::DenseMatrix& S) const;
  void Tangent(int point, mfem::DenseMatrix& C) const;

  mfem::QuadratureSpace& Space() const { return *space_; }
  /** @brief The Green strains of the last Evaluate(). */
  const mfem::QuadratureFunction& Strain() const { return strain_; }

 private:
  // The gradients of a mapping at the points, and their Green strains.
  void Deformation(Diffeomorphism& map, mfem::Vector& gradients,
                   mfem::QuadratureFunction& strain);

  MaterialLaw* law_;
  Diffeomorphism* map_;
  Diffeomorphism* reference_;
  mfem::QuadratureSpace* space_;
  int dim_, size_;
  mfem::Array<int> offsets_;
  mfem::QuadratureFunction strain_, energy_, stress_, tangent_;
  mfem::Vector gradients_, reference_gradients_, reference_stress_;
  bool valid_ = false, has_energy_ = false, has_tangent_ = false;
  bool reference_made_ = false;
};

/**
 * @brief The energy density of a law at the deformation of a mapping,
 * @f$W(X, \mathbf E(\mathbf F))@f$ with @f$\mathbf F@f$ the mapping's
 * gradient. With a @p reference mapping, of gradient
 * @f$\mathbf F_0@f$, the term linear in the displacement from it,
 * @f$\mathbf P(\mathbf F_0) : (\mathbf F - \mathbf F_0)@f$, is taken
 * off, which gives the energy whose first variation is the incremental
 * residual. The stress taken off is that of the law's reference law
 * (MaterialLaw::ReferenceLaw()).
 */
class StrainEnergyDensityCoefficient : public mfem::Coefficient {
 public:
  StrainEnergyDensityCoefficient(MaterialLaw& law, Diffeomorphism& map,
                                 Diffeomorphism* reference = nullptr);
  mfem::real_t Eval(mfem::ElementTransformation& T,
                    const mfem::IntegrationPoint& ip) override;
  /** @brief Read the fields of a law at points, made for the same law
   * and mappings, in place of asking the law at the points of its rule
   * (null: ask the law everywhere). */
  void UsePoints(const LawAtPoints* points) { points_ = points; }

 private:
  const LawAtPoints* points_ = nullptr;
  MaterialLaw* law_;
  Diffeomorphism* map_;
  Diffeomorphism* reference_;
  mfem::DenseMatrix F_, S_, F0_, P0_;
  mfem::Vector e_, s_;
};

/**
 * @brief The second Piola--Kirchhoff stress of a law at the deformation
 * of a mapping, a symmetric d x d matrix: the stress of the geometric
 * stiffness of the tangent (GeometricStiffnessIntegrator).
 */
class SecondPiolaKirchhoffStressCoefficient : public mfem::MatrixCoefficient {
 public:
  SecondPiolaKirchhoffStressCoefficient(MaterialLaw& law, Diffeomorphism& map);
  void Eval(mfem::DenseMatrix& S, mfem::ElementTransformation& T,
            const mfem::IntegrationPoint& ip) override;
  /** @brief Read the fields of a law at points, made for the same law
   * and mappings, in place of asking the law (null: ask the law). */
  void UsePoints(const LawAtPoints* points) { points_ = points; }

 private:
  const LawAtPoints* points_ = nullptr;
  MaterialLaw* law_;
  Diffeomorphism* map_;
  mfem::DenseMatrix F_;
  mfem::Vector e_, s_;
};

/**
 * @brief The first Piola--Kirchhoff stress of a law at the deformation
 * of a mapping, @f$\mathbf P = \mathbf F\mathbf S@f$, a d x d matrix with
 * @f$P_{iA}@f$ the force in direction i per unit reference area of
 * normal A: the coefficient of the elastic residual
 * @f$\int \mathbf P : \nabla\mathbf v@f$
 * (DomainLFDeformationGradientIntegrator). With a @p reference mapping
 * the stress of the law's reference law (MaterialLaw::ReferenceLaw()) at
 * that mapping is taken off, which gives the incremental residual.
 */
class FirstPiolaKirchhoffStressCoefficient : public mfem::MatrixCoefficient {
 public:
  FirstPiolaKirchhoffStressCoefficient(MaterialLaw& law, Diffeomorphism& map,
                                       Diffeomorphism* reference = nullptr);
  void Eval(mfem::DenseMatrix& P, mfem::ElementTransformation& T,
            const mfem::IntegrationPoint& ip) override;
  /** @brief Read the fields of a law at points, made for the same law
   * and mappings, in place of asking the law (null: ask the law). */
  void UsePoints(const LawAtPoints* points) { points_ = points; }

 private:
  const LawAtPoints* points_ = nullptr;
  MaterialLaw* law_;
  Diffeomorphism* map_;
  Diffeomorphism* reference_;
  mfem::DenseMatrix F_, S_, F0_, P0_;
  mfem::Vector e_, s_;
};

/**
 * @brief The derivative of the second Piola--Kirchhoff stress with
 * respect to the Green strain at the deformation of a mapping, an
 * n_s x n_s Mandel matrix: the tensor of the material stiffness of the
 * tangent (MaterialStiffnessIntegrator).
 */
class MaterialTangentCoefficient : public mfem::MatrixCoefficient {
 public:
  MaterialTangentCoefficient(MaterialLaw& law, Diffeomorphism& map);
  void Eval(mfem::DenseMatrix& C, mfem::ElementTransformation& T,
            const mfem::IntegrationPoint& ip) override;
  /** @brief Read the fields of a law at points, made for the same law
   * and mappings, in place of asking the law (null: ask the law). */
  void UsePoints(const LawAtPoints* points) { points_ = points; }

 private:
  const LawAtPoints* points_ = nullptr;
  MaterialLaw* law_;
  Diffeomorphism* map_;
  mfem::DenseMatrix F_;
  mfem::Vector e_;
};

}  // namespace Calidore
