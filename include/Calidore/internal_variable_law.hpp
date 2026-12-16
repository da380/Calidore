/**
 * @file internal_variable_law.hpp
 * @brief Laws with internal variables about a given equilibrium state,
 * the solve at a point of an implicit stage of their evolution, and a
 * stage as a MaterialLaw.
 *
 * With @f$\mathbf E@f$ the Green strain from the reference
 * configuration and @f$\alpha@f$ a vector of @f$n@f$ numbers at a point
 * (material scalars, or the components of material tensors), a law gives
 * two things: a strain energy @f$W(X, \mathbf E, \alpha)@f$ per unit
 * reference volume, whose derivative in the strain at the current
 * internal variables is the second Piola--Kirchhoff stress,
 * @f$\mathbf S = \partial W/\partial\mathbf E@f$; and the rate of the
 * internal variables,
 * @f[
 *   \dot\alpha = \mathcal A(X, \mathbf E, \alpha).
 * @f]
 * Both are functions of the strain and of material quantities, so a law
 * is frame indifferent by its form. The history is in @f$\alpha@f$ and
 * nowhere else. The reference state has internal variables
 * @f$\alpha_0@f$ at which the rate vanishes at zero strain.
 *
 * **A stage.** Implicit schemes in time come to stages of one form:
 * with a start @f$a@f$ (the state at the beginning of a step, with what
 * the earlier stages have added) and a weight @f$h@f$ (the step, or the
 * step times a coefficient of the scheme),
 * @f[
 *   \alpha = a + h\,\mathcal A(\mathbf E, \alpha).
 * @f]
 * At a given strain this is @f$n@f$ equations at a point, for
 * @f$\alpha(\mathbf E)@f$: SolveStage() solves them by Newton's method,
 * unless the law gives the solution in closed form. The stage's stress
 * is that of the law at @f$\alpha(\mathbf E)@f$, and its derivative
 * @f[
 *   \frac{d\mathbf S}{d\mathbf E} =
 *   \frac{\partial^2 W}{\partial\mathbf E^2} +
 *   \frac{\partial^2 W}{\partial\mathbf E\,\partial\alpha}
 *   \Bigl(1 - h\frac{\partial\mathcal A}{\partial\alpha}\Bigr)^{-1}
 *   h\frac{\partial\mathcal A}{\partial\mathbf E} ,
 * @f]
 * which need not be symmetric. So a stage is a law in the strain alone,
 * a MaterialLaw (StageLaw), and a problem that takes a MaterialLaw
 * solves a stage as it solves any static problem. In general the stage
 * is a static problem in its equations and not the stationarity of an
 * energy; where the rate derives from a dissipation potential it is
 * one, and the tangent is symmetric (a law says so:
 * InternalVariableLaw::SymmetricStage()).
 *
 * Symmetric tensors are Mandel vectors, as in material_law.hpp.
 */

#pragma once

#include <memory>
#include <vector>

#include "Calidore/material_law.hpp"
#include "mfem.hpp"

namespace Calidore {

struct StageOptions;

/**
 * @brief A law with internal variables about a given equilibrium: at a
 * point, the energy density with its derivatives, and the rate of the
 * internal variables with its derivatives.
 *
 * The matrices of derivatives have a row for each component of what is
 * differentiated and a column for each component of the argument.
 */
class InternalVariableLaw {
 public:
  explicit InternalVariableLaw(int dim, int num_internal = 0)
      : dim_(dim),
        size_(SymmetricTensorBasis::Size(dim)),
        num_internal_(num_internal) {}
  virtual ~InternalVariableLaw() = default;

  int SpaceDim() const { return dim_; }
  /** @brief The number of components of a symmetric tensor, d(d+1)/2. */
  int StrainSize() const { return size_; }
  /** @brief The number @f$n@f$ of internal variables at a point. */
  int NumInternal() const { return num_internal_; }

  /** @brief The internal variables of the reference state,
   * @f$\alpha_0@f$: there the rate vanishes at zero strain. */
  virtual void ReferenceState(mfem::ElementTransformation& T,
                              const mfem::IntegrationPoint& ip,
                              mfem::Vector& alpha) = 0;

  /**
   * @brief The energy and its derivatives at a point.
   * @param e The Green strain, a Mandel vector.
   * @param alpha The internal variables.
   * @param S The second Piola--Kirchhoff stress
   * @f$\partial W/\partial\mathbf E@f$, a Mandel vector.
   * @param dS_de Its derivative in the strain at fixed internal
   * variables, @f$n_s\times n_s@f$.
   * @param dS_dalpha Its derivative in the internal variables,
   * @f$n_s\times n@f$.
   * @param dW_dalpha @f$\partial W/\partial\alpha@f$, minus the force
   * conjugate to the internal variables.
   * @return The energy density, per unit reference volume.
   *
   * An output that is null is not computed.
   */
  virtual mfem::real_t Energy(mfem::ElementTransformation& T,
                              const mfem::IntegrationPoint& ip,
                              const mfem::Vector& e, const mfem::Vector& alpha,
                              mfem::Vector* S, mfem::DenseMatrix* dS_de,
                              mfem::DenseMatrix* dS_dalpha,
                              mfem::Vector* dW_dalpha) = 0;

  /**
   * @brief The rate of the internal variables at a point,
   * @f$\mathcal A(\mathbf E, \alpha)@f$, and its derivatives in the
   * strain (@f$n\times n_s@f$) and in the internal variables
   * (@f$n\times n@f$); a derivative that is null is not computed.
   */
  virtual void Rate(mfem::ElementTransformation& T,
                    const mfem::IntegrationPoint& ip, const mfem::Vector& e,
                    const mfem::Vector& alpha, mfem::Vector& rate,
                    mfem::DenseMatrix* drate_de,
                    mfem::DenseMatrix* drate_dalpha) = 0;

  /**
   * @brief A stage in closed form, where the law has one: the solution
   * of @f$\alpha = a + h\,\mathcal A(\mathbf E, \alpha)@f$ and, where
   * asked, its derivative in the strain (@f$n\times n_s@f$).
   * @return False where the law has no closed form (the default):
   * nothing is computed, and the stage is solved by Newton's method.
   */
  virtual bool ClosedFormStage(mfem::ElementTransformation& T,
                               const mfem::IntegrationPoint& ip,
                               const mfem::Vector& e,
                               const mfem::Vector& start, mfem::real_t h,
                               mfem::Vector& alpha,
                               mfem::DenseMatrix* dalpha_de) {
    return false;
  }

  /**
   * @brief Whether the derivative of a stage's stress in the strain is a
   * symmetric matrix, as it is where the rate derives from a dissipation
   * potential (a generalised standard material). False unless a law says
   * otherwise: the problems then solve by a method that needs no
   * symmetry.
   */
  virtual bool SymmetricStage() const { return false; }

  /**
   * @brief A stage at every point of a quadrature space: its internal
   * variables, with the energy, the stress and the consistent tangent
   * @f$\partial\mathbf S/\partial\mathbf E + (\partial\mathbf S/
   * \partial\alpha)(\partial\alpha/\partial\mathbf E)@f$ there.
   *
   * The fields are by point, as MaterialLaw::EvaluateAtPoints() has
   * them. Here it is a loop on the host over the points: SolveStage()
   * and Energy() at each. A law may override it, with its parameters
   * sampled at the points by itself.
   *
   * @param strain The Green strain, a Mandel vector a point.
   * @param start, h The stage's start, the law's number of internal
   * variables a point, and its weight.
   * @param alpha The stage's internal variables, put on the strain's
   * space where it is not on it.
   * @param energy, stress, tangent As MaterialLaw::EvaluateAtPoints();
   * not computed where null.
   * @param closed_form Whether the law's stage in closed form is used
   * where it has one.
   * @return The number of points at which the stage's solve did not
   * converge. At such a point the internal variables are left at the
   * start and the stress and the tangent are the law's there: values
   * that are finite and not a solution.
   */
  virtual int StageAtPoints(const mfem::QuadratureFunction& strain,
                            const mfem::QuadratureFunction& start,
                            mfem::real_t h, const StageOptions& options,
                            mfem::QuadratureFunction& alpha,
                            mfem::QuadratureFunction* energy,
                            mfem::QuadratureFunction* stress,
                            mfem::QuadratureFunction* tangent,
                            bool closed_form = true);

  /** @brief The rate at every point of a quadrature space, at given
   * strains and internal variables; a loop over Rate() here. */
  virtual void RateAtPoints(const mfem::QuadratureFunction& strain,
                            const mfem::QuadratureFunction& alpha,
                            mfem::QuadratureFunction& rate);

  /** @brief The reference state at every point of the space @p alpha is
   * on; a loop over ReferenceState() here. */
  virtual void ReferenceStateAtPoints(mfem::QuadratureFunction& alpha);

 protected:
  /** @brief For a law whose number of internal variables is known after
   * its construction. */
  void SetNumInternal(int n) { num_internal_ = n; }

 private:
  int dim_, size_, num_internal_;
};

/** @brief The tolerances of SolveStage(). */
struct StageOptions {
  /// Newton's method stops when the largest component of a correction is
  /// at most rel_tol times the largest of the internal variables and of
  /// their change from the start, or at most abs_tol.
  mfem::real_t rel_tol = 1e-13;
  mfem::real_t abs_tol = 0.0;
  /// Where a law's rate carries rounding of terms larger than its
  /// internal variables (an equilibrium stress beside a small strain),
  /// the corrections stop falling above rel_tol. A correction that is
  /// not less than half the one before it, and is at most floor_tol
  /// times the same scale, is taken for that floor, and the iteration
  /// stops there.
  mfem::real_t floor_tol = 1e-9;
  /// The most iterations taken.
  int max_iterations = 50;
};

/**
 * @brief A stage at a point: the solution @f$\alpha@f$ of
 * @f$\alpha = a + h\,\mathcal A(\mathbf E, \alpha)@f$ at the strain
 * @p e, by the law's closed form where it has one and by Newton's
 * method from the start @f$a@f$ otherwise.
 *
 * @param dalpha_de If not null, the derivative of the solution in the
 * strain, @f$(1 - h\,\partial\mathcal A/\partial\alpha)^{-1}
 * h\,\partial\mathcal A/\partial\mathbf E@f$ (@f$n\times n_s@f$).
 * @param closed_form False solves by Newton's method whatever the law
 * offers.
 * @return The iterations taken (zero for a closed form), or -1 where
 * Newton's method did not meet its tolerance.
 */
int SolveStage(InternalVariableLaw& law, mfem::ElementTransformation& T,
               const mfem::IntegrationPoint& ip, const mfem::Vector& e,
               const mfem::Vector& start, mfem::real_t h, mfem::Vector& alpha,
               mfem::DenseMatrix* dalpha_de = nullptr,
               const StageOptions& options = {}, bool closed_form = true);

/**
 * @brief A stage of a law with internal variables as a law in the
 * strain alone: the stress of the law at the stage's internal variables
 * and its derivative, the consistent tangent of the stage.
 *
 * The start of the stage is a field at quadrature points, a
 * QuadratureFunction of @f$n@f$ components on the space of the rule the
 * problem integrates with: the law is then evaluated at those points
 * and at no others, and an evaluation elsewhere is refused. The weight
 * is one number. That space is the problem's to give
 * (QuasiStaticProblem::LawSpace()), and the problem takes its
 * law when it is made: so a stage is made without a start, given to the
 * problem, and given its start before the first evaluation.
 *
 * What Evaluate() returns as the energy is the law's at the stage's
 * internal variables, which is no potential of the stage's stress.
 *
 * The stage's stress holds the history, and at the reference
 * configuration it is not the reference's stress. ReferenceLaw() is the
 * law at the reference state's internal variables, with no step: its
 * stress there is the equilibrium stress, which is what an incremental
 * residual takes off.
 */
class StageLaw : public MaterialLaw {
 public:
  /**
   * @param law The law; not owned.
   * @param start The start @f$a@f$ of the stage at the points; not
   * owned, and read at each evaluation.
   * @param h The weight of the stage.
   */
  StageLaw(InternalVariableLaw& law, const mfem::QuadratureFunction& start,
           mfem::real_t h);
  /** @brief A stage without its start, which SetStart() gives before
   * the first evaluation; the weight zero until SetWeight(). */
  explicit StageLaw(InternalVariableLaw& law);
  ~StageLaw() override;

  /** @brief The weight @f$h@f$ of the stage. */
  void SetWeight(mfem::real_t h) { h_ = h; }
  mfem::real_t Weight() const { return h_; }
  /** @brief Another field as the start. */
  void SetStart(const mfem::QuadratureFunction& start);

  mfem::real_t Evaluate(mfem::ElementTransformation& T,
                        const mfem::IntegrationPoint& ip,
                        const mfem::Vector& e, mfem::Vector* S,
                        mfem::DenseMatrix* tangent) override;
  /** @brief The stage at every point: the law's
   * InternalVariableLaw::StageAtPoints() with the stage's start and
   * weight, on the start's space. The internal variables found are
   * kept (LastInternalVariables()), and the number of points whose
   * solve did not converge is returned, where Evaluate() aborts. */
  int EvaluateAtPoints(const mfem::QuadratureFunction& strain,
                       mfem::QuadratureFunction* energy,
                       mfem::QuadratureFunction* stress,
                       mfem::QuadratureFunction* tangent) override;
  /** @brief The stage's internal variables at the strains of the last
   * EvaluateAtPoints(), a field on the start's space. After a problem's
   * QuasiStaticProblem::EvaluateLaw() they are those of the stage at
   * the problem's state. */
  const mfem::QuadratureFunction& LastInternalVariables() const {
    return last_alpha_;
  }
  /** @brief The law's rate @f$\mathcal A(\mathbf E, \alpha)@f$ at the
   * strains and the internal variables of the last EvaluateAtPoints(). */
  void LastRate(mfem::QuadratureFunction& rate);
  bool SymmetricTangent() const override { return law_->SymmetricStage(); }
  MaterialLaw& ReferenceLaw() override { return *reference_; }

  /** @brief The law the stage is of. */
  InternalVariableLaw& Law() { return *law_; }

  /** @brief The stage's internal variables at a point of the rule and a
   * strain there. */
  void InternalVariables(mfem::ElementTransformation& T,
                         const mfem::IntegrationPoint& ip,
                         const mfem::Vector& e, mfem::Vector& alpha);

  /** @brief The tolerances of the solve at a point, and whether a law's
   * closed form is used (it is, unless set false). */
  StageOptions& Options() { return options_; }
  void UseClosedForm(bool on) { closed_form_ = on; }

 private:
  // The start at the point, which must be one of the rule's.
  void Start(mfem::ElementTransformation& T, const mfem::IntegrationPoint& ip);

  InternalVariableLaw* law_;
  const mfem::QuadratureFunction* start_;
  std::unique_ptr<MaterialLaw> reference_;
  mfem::real_t h_;
  StageOptions options_;
  bool closed_form_ = true;
  mfem::Vector a_, alpha_, rate_;
  mfem::DenseMatrix dalpha_de_, dS_dalpha_, product_;
  mfem::QuadratureFunction last_alpha_, last_strain_;
};

/**
 * @brief The material Maxwell law: viscous strains @f$\mathbf E^v_k@f$
 * of branches as internal variables, material tensors, with
 * @f[
 *   W = \mathbf T_0:\mathbf E + \tfrac12\,\mathbf E:C_\infty:\mathbf E
 *   + \sum_k \tfrac12\,(\mathbf E - \mathbf E^v_k):C_k:
 *     (\mathbf E - \mathbf E^v_k), \qquad
 *   \dot{\mathbf E}{}^v_k = \frac{\mathbf E - \mathbf E^v_k}{\tau_k}
 * @f]
 * on the range of @f$C_k@f$. The stress is
 * @f$\mathbf S = \mathbf T_0 + C_U:\mathbf E - \sum_k C_k:\mathbf E^v_k@f$
 * with @f$C_U = C_\infty + \sum_k C_k@f$ the unrelaxed tensor:
 * internal stresses that obey linear rate equations. At small strain
 * it is the generalised Maxwell body, with the term of the equilibrium
 * stress in the geometry, which does not relax.
 *
 * Its rate derives from a quadratic dissipation potential, and a stage
 * is in closed form and symmetric: with @f$h_k = h/\tau_k@f$,
 * @f$\mathbf E^v_k = (a_k + h_k\mathbf E)/(1 + h_k)@f$, which makes the
 * stage the quadratic law with the tensor
 * @f$C_\infty + \sum_k C_k/(1 + h_k)@f$ and the stress
 * @f$\mathbf T_0 - \sum_k C_k:a_k/(1 + h_k)@f$ at zero strain.
 *
 * The internal variables are the branches' viscous strains one after
 * another, each a Mandel vector. The reference state has none.
 */
class MaxwellLaw : public InternalVariableLaw {
 public:
  /**
   * @param C_infinity The long-term tensor @f$C_\infty@f$, an
   * @f$n_s\times n_s@f$ Mandel matrix coefficient; not owned.
   * @param T0 The equilibrium stress of the reference, a symmetric
   * d x d matrix coefficient; not owned; null for a natural reference
   * state.
   */
  MaxwellLaw(int dim, mfem::MatrixCoefficient& C_infinity,
             mfem::MatrixCoefficient* T0 = nullptr);

  /** @brief A branch with the tensor @f$C_k@f$ (Mandel, of full rank)
   * and the relaxation time @f$\tau_k@f$; neither owned. */
  void AddBranch(mfem::MatrixCoefficient& C, mfem::Coefficient& tau);
  /** @brief An isotropic branch in shear, @f$C_k = 2\mu_k P_{dev}@f$
   * with @f$P_{dev}@f$ the projection on trace-free tensors: its viscous
   * strain is trace-free and its rate that of the strain's deviator.
   * Neither coefficient is owned. */
  void AddShearBranch(mfem::Coefficient& mu, mfem::Coefficient& tau);
  int NumBranches() const { return static_cast<int>(branches_.size()); }

  void ReferenceState(mfem::ElementTransformation& T,
                      const mfem::IntegrationPoint& ip,
                      mfem::Vector& alpha) override;
  mfem::real_t Energy(mfem::ElementTransformation& T,
                      const mfem::IntegrationPoint& ip, const mfem::Vector& e,
                      const mfem::Vector& alpha, mfem::Vector* S,
                      mfem::DenseMatrix* dS_de, mfem::DenseMatrix* dS_dalpha,
                      mfem::Vector* dW_dalpha) override;
  void Rate(mfem::ElementTransformation& T, const mfem::IntegrationPoint& ip,
            const mfem::Vector& e, const mfem::Vector& alpha,
            mfem::Vector& rate, mfem::DenseMatrix* drate_de,
            mfem::DenseMatrix* drate_dalpha) override;
  bool ClosedFormStage(mfem::ElementTransformation& T,
                       const mfem::IntegrationPoint& ip, const mfem::Vector& e,
                       const mfem::Vector& start, mfem::real_t h,
                       mfem::Vector& alpha,
                       mfem::DenseMatrix* dalpha_de) override;
  bool SymmetricStage() const override { return true; }

  /**
   * @brief The stage at every point in closed form: the law's own way
   * with a field, and the pattern of one for a device.
   *
   * Two loops. The first samples the law's coefficients at the points
   * into arrays (on the host, at each call: a coefficient may have
   * changed since the last). The second runs over the points on those
   * arrays alone, calling the function of a point's numbers
   * (detail/maxwell_point.hpp) that the methods at a point call too.
   * Without the closed form asked for, or with more branches than that
   * function holds, it is the default's loop.
   */
  int StageAtPoints(const mfem::QuadratureFunction& strain,
                    const mfem::QuadratureFunction& start, mfem::real_t h,
                    const StageOptions& options,
                    mfem::QuadratureFunction& alpha,
                    mfem::QuadratureFunction* energy,
                    mfem::QuadratureFunction* stress,
                    mfem::QuadratureFunction* tangent,
                    bool closed_form = true) override;

 protected:
  struct Branch {
    mfem::MatrixCoefficient* C = nullptr;  // null for a branch in shear
    mfem::Coefficient* mu = nullptr;
    mfem::Coefficient* tau = nullptr;
  };
  // The branch's tensor at the point, and the projection on its range.
  void BranchTensor(const Branch& branch, mfem::ElementTransformation& T,
                    const mfem::IntegrationPoint& ip, mfem::DenseMatrix& C,
                    mfem::DenseMatrix& range);

  // The law's parameters at a point, in the arrays of
  // detail/maxwell_point.hpp: the long-term tensor in C_q_, the
  // equilibrium stress in t0_ and the branches' tensors in point_c_
  // (`tensors`); the branches' times in point_tau_ (`times`). The
  // branches' ranges, which are the same at every point, are in
  // ranges_.
  void SamplePoint(mfem::ElementTransformation& T,
                   const mfem::IntegrationPoint& ip, bool tensors, bool times);

  mfem::MatrixCoefficient* C_infinity_;
  mfem::MatrixCoefficient* T0_;
  std::vector<Branch> branches_;
  mfem::DenseMatrix C_q_, T0_q_, range_, deviator_, branch_C_;
  mfem::Vector t0_;
  mfem::Vector point_c_, point_tau_, ranges_;
  // The parameters at all the points, for StageAtPoints().
  mfem::Vector all_c_infinity_, all_t0_, all_c_, all_tau_;
};

/**
 * @brief The Maxwell law with relaxation times that fall with the
 * stress: a composite of Newtonian and power-law creep,
 * @f[
 *   \tau_k = \frac{\tau_{k0}}{1 + \gamma_k\,
 *   (s / 2\mu_{0k})^{\,n_k - 1}},
 * @f]
 * Newtonian where the stress @f$s@f$ is small against
 * @f$2\mu_0\gamma^{-1/(n-1)}@f$ and a power law of exponent @f$n@f$
 * above it (the form of PowerLawRelaxation in the small-strain layer).
 * The energy is the Maxwell law's, and so is the stress.
 *
 * @f$s@f$ is the norm of the deviator of the Cauchy stress,
 * @f$\mathbf T = J^{-1}\mathbf F\mathbf S\mathbf F^T@f$, written in
 * material quantities: with @f$\mathbf C = \mathbf 1 + 2\mathbf E@f$,
 * @f[
 *   s^2 = \frac{\operatorname{tr}(\mathbf S\mathbf C\mathbf S\mathbf C)
 *   - \operatorname{tr}(\mathbf S\mathbf C)^2/d}{\det\mathbf C},
 * @f]
 * the deviator that of the mesh's dimension. It is the whole stress,
 * of every branch and of the equilibrium, so a branch's rate depends on
 * the others' internal variables: the rate derives from no potential,
 * a stage is solved by Newton's method at each point, and its tangent
 * is not symmetric.
 *
 * With the equilibrium stress in it (the default) @f$s@f$ is of the
 * stress that is there. About a hydrostatic equilibrium that is, to
 * first order in the strain, the stress of the shear modulus of small
 * motions, @f$2(\mu - p_0)\,\mathrm{dev}\,\mathbf E@f$ for a law whose
 * tensor has the shear modulus @f$\mu@f$: the pressure's part in the
 * deviator comes with the strain. Without it
 * (SetEquilibriumStressInNorm(false)) @f$s@f$ is of the stress less the
 * equilibrium's, carried to the current configuration in the same way,
 * @f$2\mu\,\mathrm{dev}\,\mathbf E@f$ to that order.
 *
 * A branch without a power law is the Maxwell law's; with none the law
 * is that law, closed form and symmetry included.
 */
class PowerLawMaxwellLaw : public MaxwellLaw {
 public:
  PowerLawMaxwellLaw(int dim, mfem::MatrixCoefficient& C_infinity,
                     mfem::MatrixCoefficient* T0 = nullptr);

  /** @brief The power law of branch @p k (counted as the branches were
   * added): @f$\gamma_k@f$, @f$n_k@f$ and @f$\mu_{0k}@f$, which may
   * vary over the body; not owned. */
  void SetPowerLaw(int k, mfem::Coefficient& gamma, mfem::Coefficient& n,
                   mfem::Coefficient& mu0);
  /** @brief Whether the equilibrium stress is in the stress whose norm
   * sets the relaxation times (it is, unless set false). */
  void SetEquilibriumStressInNorm(bool in) { equilibrium_in_norm_ = in; }

  /** @brief @f$s@f$ at a point. */
  mfem::real_t StressNorm(mfem::ElementTransformation& T,
                          const mfem::IntegrationPoint& ip,
                          const mfem::Vector& e, const mfem::Vector& alpha);

  void Rate(mfem::ElementTransformation& T, const mfem::IntegrationPoint& ip,
            const mfem::Vector& e, const mfem::Vector& alpha,
            mfem::Vector& rate, mfem::DenseMatrix* drate_de,
            mfem::DenseMatrix* drate_dalpha) override;
  bool ClosedFormStage(mfem::ElementTransformation& T,
                       const mfem::IntegrationPoint& ip, const mfem::Vector& e,
                       const mfem::Vector& start, mfem::real_t h,
                       mfem::Vector& alpha,
                       mfem::DenseMatrix* dalpha_de) override;
  bool SymmetricStage() const override { return powers_ == 0; }
  /** @brief The Maxwell law's closed form where no branch has a power
   * law; with one, the loop over the points of the default, the stage
   * solved at each by Newton's method. */
  int StageAtPoints(const mfem::QuadratureFunction& strain,
                    const mfem::QuadratureFunction& start, mfem::real_t h,
                    const StageOptions& options,
                    mfem::QuadratureFunction& alpha,
                    mfem::QuadratureFunction* energy,
                    mfem::QuadratureFunction* stress,
                    mfem::QuadratureFunction* tangent,
                    bool closed_form = true) override;

 private:
  struct PowerLaw {
    mfem::Coefficient* gamma = nullptr;
    mfem::Coefficient* n = nullptr;
    mfem::Coefficient* mu0 = nullptr;
  };
  // s^2 and, where asked, its derivatives in the strain and in the
  // internal variables.
  mfem::real_t SquaredStressNorm(mfem::ElementTransformation& T,
                                 const mfem::IntegrationPoint& ip,
                                 const mfem::Vector& e,
                                 const mfem::Vector& alpha,
                                 mfem::Vector* in_strain,
                                 mfem::Vector* in_internal);

  std::vector<PowerLaw> power_laws_;
  int powers_ = 0;
  bool equilibrium_in_norm_ = true;
  mfem::Vector s_, g_s_, g_e_, ds2_de_, ds2_dalpha_;
  mfem::DenseMatrix dS_de_, dS_dalpha_;
};

}  // namespace Calidore
