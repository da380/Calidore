/**
 * @file nonlinear_problem.hpp
 * @brief Static problems at finite strain about a given equilibrium.
 */

#pragma once

#include <functional>
#include <memory>
#include <vector>

#include "Calidore/material_law.hpp"
#include "Calidore/quasi_static_problem.hpp"
#include "Calidore/referential_problem.hpp"
#include "mfem.hpp"

namespace Calidore {

/** @brief The options of a Newton solve with a frozen or refreshed
 * tangent. */
struct NewtonOptions {
  /// The iteration stops when the L2 norm of a correction is at most
  /// rel_tol times that of the displacement, or at most abs_tol. With
  /// unknowns beside the displacement (QuasiStaticSelfGravitatingProblem:
  /// the potential, the fluids' levels, the sea surface's, the rate of
  /// rotation and its centre) each one's correction must also be at most
  /// rel_tol times its own change from the reference, or, for one that
  /// has not moved, at most what the displacement's tolerance comes to
  /// in its units (as a root mean square over the body: a length for the
  /// centre, times the reference's gravity for a potential or a level,
  /// over the body's radius and times the rate for the rate).
  ///
  /// The default is of a correction, and Newton's method proper squares
  /// its corrections: a state whose last correction was a millionth of
  /// the displacement is right to far less. It is not tighter because of
  /// the floor of rounding (floor_tol below): on a body of the Earth's
  /// size in units of its radius the corrections stop falling at 1e-14
  /// or so of the radius, and under a load whose displacement is of
  /// metres, 1e-7 of the radius, a tolerance much below 1e-6 is never
  /// met. With the tangent kept (refresh_contraction) the corrections
  /// fall by a constant factor, and what is left is of the size of the
  /// last one: a solve that must be tighter asks for it here.
  mfem::real_t rel_tol = 1e-6;
  mfem::real_t abs_tol = 0.0;
  /// The floor of rounding. The corrections of a solve stop falling at
  /// a size that the arithmetic sets and the tolerance does not know: a
  /// part in 1e15 or so of the body's size, whatever the displacement's,
  /// through the tangent's condition. A displacement small against the
  /// body then has its floor above a tolerance that is relative to it,
  /// and the iteration runs to max_iterations and reports a failure at
  /// a state as good as it can be made. With floor_tol above zero a
  /// correction of a tangent made at its state that is not less than
  /// half the one before it, and is at most floor_tol times the
  /// displacement, is taken for the floor: the solve stops there as
  /// converged, and StoppedAtFloor() says so. (The corrections of a
  /// tangent that is kept are not judged: with the default
  /// refresh_contraction one that stops falling gives way to a tangent
  /// made anew.)
  /// With unknowns beside the displacement each one's correction must
  /// then be within the rule of rel_tol read with floor_tol in its
  /// place. Zero, the default, leaves the tolerance the one rule. A
  /// correction can stop falling for another cause, a linear solve that
  /// is not tight enough among them, which the rule does not tell from
  /// rounding: StoppedAtFloor() is there to be read.
  mfem::real_t floor_tol = 0.0;
  /// The most iterations taken.
  int max_iterations = 25;
  /// The tangent is assembled at the state of the first iteration and
  /// kept until a correction exceeds this fraction of the one before it.
  /// That correction is not taken, and from then on the tangent is
  /// assembled at every iteration. Zero or less assembles it at every
  /// iteration from the start, which is Newton's method proper.
  mfem::real_t refresh_contraction = 0.1;
  /// Relative tolerance of the linear solves.
  mfem::real_t linear_rel_tol = 1e-12;
  /// With fluid regions (QuasiStaticSelfGravitatingProblem): each linear
  /// solve eliminates the fluids' border and not the fields, one solve
  /// in place of one for each coefficient of the border and one more
  /// (LinearQuasiStaticReferentialSelfGravitatingProblem::
  /// SetProfileFluidCondensation()). The solution is the same.
  bool eliminate_fluid_border = false;
  /// The most halvings of a correction; zero takes every correction
  /// whole. With it a correction is taken at the first of the lengths
  /// 1, 1/2, 1/4, ... at which the residual's norm falls, by the part
  /// 1e-4 of the length at least. Where none of them does (at the floor
  /// of rounding, or with a tangent that is kept) the correction is
  /// taken whole, as without the option; and a correction already within
  /// the tolerance is not searched. The norm is of the rows that are
  /// free; with unknowns beside the displacement each kind of row is
  /// weighted by the size of its unknown (the body's radius R for the
  /// displacement and the centre, g R with g the reference's gravity
  /// for the potential, a fluid's levels and the sea surface's, the
  /// reference's rate for the rate), which makes every term an energy.
  /// The weights are fixed numbers, and the balance of the fields' rows
  /// against the scalars' changes with the mesh. A search costs one
  /// evaluation of the residual for each length tried beyond the first.
  int backtracking = 0;
  /// Print one line for each iteration, on the root rank.
  bool print = false;
};

/**
 * @brief How the derivative of a tangent along a direction of the state
 * is made (TangentDerivative() of the nonlinear classes): the third
 * variation of the functional, which the second order of a derivative
 * asks for.
 */
struct ThirdVariationOptions {
  enum class Method {
    /** By central differences of the exact tangent: the tangent made at
     * the state moved either way along the direction, on the field. It
     * covers every term a class has. Its error falls as the square of
     * the step until rounding, which grows as the step falls, has it: on
     * the tests' disc with a fluid core, 2.6e-4 of the derivative's size
     * at a step of 1e-3, 2.6e-8 at 1e-5, 1.7e-9 at 1e-6 and 1.8e-8 at
     * 1e-7, where rounding has taken over. */
    Differences,
    /** By the third variation itself, for the terms whose own is
     * written, and those only: the elastic terms (the law's and the
     * strain's), which is the whole of the clamped class, and on the
     * self-gravitating class every term's but a stratified fluid
     * region's, with which the fluids', the potential's, the rate's
     * and the ocean's are by differences of their part of the tangent
     * still (QuasiStaticSelfGravitatingProblem::ThirdVariationIsWhole()). */
    Exact
  };
  Method method = Method::Differences;
  /** Of the differences: the state is moved either way by the direction
   * scaled so that its greatest value is this part of the state's scale
   * (the body's size for a displacement; for the other rows, the
   * reference potential's greatest value, the rate).
   * With an ocean that has a shore the differences are not to be
   * relied on at any step: one that takes a point of the surface's rule
   * across the shore differences the ocean's function with the rest,
   * which the tangent's derivative at the state's ocean function has
   * not in it, and a row can come out many times its size; whether a
   * point is crossed is the step's luck. Method::Exact has the ocean's
   * own third variation and crosses nothing. */
  mfem::real_t step = 1e-5;
  /** Of the differences: Richardson's extrapolation, the differences at
   * the step and at half of it combined to the fourth order of the
   * step, for four tangents where two were. With it a step of 1e-3 or
   * 1e-4 does (on that disc, from 1e-3, 1.6e-8). */
  bool extrapolate = false;
  /** With Method::Exact: the law's tangent's derivative by differences
   * of its tangent (MaterialLaw::TangentDerivative() as the base class
   * has it) where the law has its own. */
  bool law_by_differences = false;
};

/**
 * @brief What an evolution in time asks of a static problem at finite
 * strain whose law holds a history (a StageLaw): the solve from the
 * state, the loads at a time, and the law's points.
 *
 * The internal variables of a law are at the points of the one rule the
 * problem evaluates its law on. LawSpace() is the quadrature space of
 * that rule, on which their fields are made, and EvaluateLaw() one
 * evaluation of the law at every point of it, at the state, which
 * leaves a stage's internal variables there to be read
 * (StageLaw::LastInternalVariables()).
 */
class QuasiStaticProblem {
 public:
  virtual ~QuasiStaticProblem() = default;

  /** @brief Solve from the state. Returns false if the iteration did not
   * meet its tolerance or a linear solve failed. */
  virtual bool Solve() = 0;
  /** @brief Whether the last Solve() stopped as converged at the floor
   * of rounding and not at its tolerance (NewtonOptions::floor_tol). */
  virtual bool StoppedAtFloor() const = 0;
  /** @brief The loads and the prescribed displacement at the time @p t:
   * the time is set on their coefficients, and they are read again at
   * the next evaluation. */
  virtual void SetTime(mfem::real_t t) = 0;
  /** @brief The quadrature space of the rule the law is evaluated on. */
  virtual mfem::QuadratureSpace& LawSpace() = 0;
  /** @brief One evaluation of the law at every point of LawSpace(), at
   * the state, through MaterialLaw::EvaluateAtPoints(). Returns false
   * if the law could not be evaluated at some point (a stage's solve
   * that did not converge there). */
  virtual bool EvaluateLaw() = 0;

  virtual bool IsParallel() const = 0;
  virtual mfem::FiniteElementSpace& DisplacementSpace() = 0;
  virtual mfem::GridFunction& Displacement() = 0;
};

/**
 * @brief The static deformation at finite strain of a body without
 * gravity, clamped on part of its boundary, under dead loads.
 *
 * The reference configuration is a given equilibrium, with the
 * displacement @f$\mathbf u@f$ from it the unknown and
 * @f$\mathbf F = \mathbf 1 + \nabla\mathbf u@f$. The body has the strain
 * energy of a MaterialLaw. The loads are dead: a traction per unit
 * reference area on part of the boundary and a force per unit reference
 * volume, both fixed in direction and magnitude. The problem is the
 * stationarity of
 * @f[
 *   \Pi[\mathbf u] = \int_B \bigl[W(X, \mathbf E) - \mathbf S_0 :
 *   \nabla\mathbf u\bigr]\,dV - \int_B \mathbf b\cdot\mathbf u\,dV
 *   - \int_{\Gamma_t} \mathbf t\cdot\mathbf u\,dS
 * @f]
 * over displacements with the prescribed values on the clamped part,
 * where @f$\mathbf S_0@f$ is the law's stress at the reference. The term
 * in @f$\mathbf S_0@f$ makes the residual incremental,
 * @f[
 *   r[\mathbf u](\mathbf v) = \int_B (\mathbf F\mathbf S - \mathbf S_0) :
 *   \nabla\mathbf v\,dV - \int_B \mathbf b\cdot\mathbf v\,dV
 *   - \int_{\Gamma_t} \mathbf t\cdot\mathbf v\,dS,
 * @f]
 * so that the reference is a solution without loads whatever the
 * equilibrium stress of the law, which the discrete fields balance only
 * to the accuracy of the mesh.
 *
 * The tangent is a LinearQuasiStaticClampedProblem owned by this one,
 * with the material and geometric stiffness of the law at the current
 * state. Solve() iterates: the residual at the current state, one solve
 * with the tangent, the correction added. A correction takes on the
 * clamped part what the displacement lacks of its prescribed value, so
 * that from the reference the first iteration is the linear problem with
 * the boundary data. The tangent is assembled at the first state and
 * kept while the corrections contract as fast as
 * NewtonOptions::refresh_contraction asks; after that it is assembled at
 * every iteration.
 *
 * A law whose tangent is not symmetric (MaterialLaw::SymmetricTangent())
 * is taken as it is: the linear solves are then by flexible GMRES in
 * conjugate gradients' place, and Energy() is no potential of the
 * residual.
 *
 * The tangent must be positive definite on displacements that vanish on
 * the clamped part; the linear solver does not detect that it is not.
 * With an equilibrium stress this asks that the stress be the
 * equilibrium of the body under its own loads: where the boundary is
 * free or carries a dead load, a stress that pushes on it (a pressure,
 * say) is held in the true problem by a load that follows the surface,
 * which this class does not have, and the tangent without it can lose
 * definiteness.
 *
 * A law that holds a history (a StageLaw) has its internal variables at
 * the points of the rule the law is evaluated on, which needs a mesh of
 * one kind of element (LawSpace()). The residual takes off the stress of
 * the law's reference law at the reference configuration
 * (MaterialLaw::ReferenceLaw()), so that the history's stress stays in
 * it as a load.
 *
 * Serial or parallel by the space.
 */
class QuasiStaticClampedProblem : public QuasiStaticProblem {
 public:
  /**
   * @param fes Displacement space; serial or parallel; not owned.
   * @param law The material; not owned, must outlive the problem.
   * @param ess_bdr Boundary attributes with prescribed displacement
   * (copied).
   * @param traction The traction per unit reference area; not owned.
   * @param traction_marker Boundary attributes it acts on (copied).
   * @param dirichlet The prescribed displacement; nullptr means zero.
   * @param equilibrium The mapping of the mesh onto the equilibrium
   * configuration; nullptr is the identity. With a mapping the mesh is a
   * reference of labels: the law is taken about the image of the mesh
   * (MappedMaterialLaw), the displacement is from that image, and the
   * loads are per unit area and volume of the mesh. Not owned.
   */
  QuasiStaticClampedProblem(mfem::FiniteElementSpace* fes, MaterialLaw& law,
                            const mfem::Array<int>& ess_bdr,
                            mfem::VectorCoefficient& traction,
                            const mfem::Array<int>& traction_marker,
                            mfem::VectorCoefficient* dirichlet = nullptr,
                            Diffeomorphism* equilibrium = nullptr);
  ~QuasiStaticClampedProblem();

  /** @brief A force per unit reference volume; not owned. Call before
   * the first evaluation. */
  void SetBodyForce(mfem::VectorCoefficient& force);

  /** @brief A dead load given by a stress field @f$\mathbf M@f$,
   * @f$\int_B \mathbf M : \nabla\mathbf v\,dV@f$: the body force
   * @f$-\operatorname{Div}\mathbf M@f$ with the traction
   * @f$\mathbf M\mathbf N@f$ on the boundary, in one. Not owned. Once,
   * before the first evaluation. */
  void SetStressLoad(mfem::MatrixCoefficient& stress);

  NewtonOptions& Options() { return options_; }
  const NewtonOptions& Options() const { return options_; }

  /** @brief True if the displacement space is a ParFiniteElementSpace. */
  bool IsParallel() const override;

  mfem::FiniteElementSpace& DisplacementSpace() override { return *fes_; }

  /** @brief The displacement: the solution after Solve(), and the state
   * at which Energy(), Residual() and Tangent() are evaluated. Writing
   * to it sets that state, and Solve() starts from it. */
  mfem::GridFunction& Displacement() override { return *u_; }
  const mfem::GridFunction& Displacement() const { return *u_; }

  /** @brief The traction, the forces and the prescribed displacement at
   * the time @p t: the time is set on their coefficients, and the load
   * is assembled again at the next evaluation. */
  void SetTime(mfem::real_t t) override;
  /** @brief The quadrature space of the rule of the residual, the
   * energy and the tangent. On a mesh of one kind of element. */
  mfem::QuadratureSpace& LawSpace() override;
  /** @brief One evaluation of the law at every point of that rule, at
   * the current displacement; false if it failed at some point. */
  bool EvaluateLaw() override;

  /**
   * @brief Whether the law is evaluated at all the points of the rule
   * at once, one evaluation serving the residual and the two
   * stiffnesses of the tangent at a state (LawAtPoints,
   * MaterialLaw::EvaluateAtPoints()); on by default. Off, each of
   * those asks the law for itself at every point, as it does in any
   * case on a mesh of more than one kind of element, where no one rule
   * serves them. The two give the same residual, tangent and energy.
   */
  void SetLawAtPoints(bool on);
  /** @brief Whether the law is so evaluated: asked for, and the mesh of
   * one kind of element. */
  bool LawIsAtPoints() const;

  /** @brief The functional @f$\Pi@f$ at the current displacement. */
  mfem::real_t Energy();

  /** @brief The residual at the current displacement, a dual vector in
   * the vdof (L-vector) layout of the displacement space: its pairing
   * with a displacement that vanishes on the clamped part is the first
   * variation of Energy(). */
  void Residual(mfem::Vector& r);

  /** @brief The tangent at the current displacement: the linear problem
   * owned by this one, its operator marked for assembly at this state. */
  LinearQuasiStaticClampedProblem& Tangent();

  /**
   * @brief One solve with the tangent made at the state, with a dual of
   * the displacement as its load (on the displacement's dofs, as
   * Residual() gives the residual; the clamped part has no say). With
   * the derivative of an objective in the displacement as the load, and
   * a law whose tangent is symmetric (TangentIsSymmetric()), the
   * solution is the objective's adjoint displacement, and the
   * objective's derivative along a direction of the coefficients is its
   * own partial derivative less the residual's derivative along it on
   * that displacement (Pair()); with minus the residual's derivative as
   * the load, the solution is the displacement's derivative. The
   * tangent is the exact one, made anew. At the state held.
   */
  bool SolveTangent(const mfem::Vector& load, mfem::Vector& solution);
  /** @brief A dual on a field, both on the displacement's dofs, summed
   * over the ranks. */
  mfem::real_t Pair(const mfem::Vector& dual, const mfem::Vector& field) const;
  bool TangentIsSymmetric() const { return law_->SymmetricTangent(); }
  /** @brief The kernel of a coefficient of the law, from an adjoint
   * displacement, at the points of the law's rule; as
   * QuasiStaticSelfGravitatingProblem::LawKernel(). */
  void LawKernel(const mfem::Vector& adjoint,
                 const std::function<void(mfem::real_t)>& move,
                 mfem::real_t step, mfem::QuadratureFunction& kernel);
  /** @brief The integral over the mesh of a kernel at the law's points
   * against a change. */
  mfem::real_t LawIntegral(const mfem::QuadratureFunction& kernel,
                           mfem::Coefficient& change);

  /** @brief The tangent at the state on a field: the residual's
   * derivative along it, on the displacement's dofs as Residual() gives
   * the residual (the clamped part is not taken out). No matrix is
   * made. */
  void ApplyTangent(const mfem::Vector& x, mfem::Vector& y);
  /** @brief The derivative of the tangent along a direction of the
   * displacement, on a field: the third variation of the functional on
   * the two, a dual on the displacement's dofs. Symmetric in the two and
   * in what it is paired with, for a law with an energy. As
   * QuasiStaticSelfGravitatingProblem::TangentDerivative(); here the
   * exact route is the whole of it. */
  void TangentDerivative(const mfem::Vector& direction, const mfem::Vector& on,
                         mfem::Vector& out,
                         const ThirdVariationOptions& options = {});
  /** @brief The derivative of LawKernel() along a direction of the
   * displacement; as QuasiStaticSelfGravitatingProblem's. */
  void LawKernelDerivative(const mfem::Vector& adjoint,
                           const mfem::Vector& direction,
                           const std::function<void(mfem::real_t)>& move,
                           mfem::real_t step, mfem::QuadratureFunction& kernel);
  /** @brief The derivative of LawKernel() in the coefficient itself. */
  void LawKernelCurvature(const mfem::Vector& adjoint,
                          const std::function<void(mfem::real_t)>& move,
                          mfem::real_t step, mfem::QuadratureFunction& kernel);
  /** @brief The residual's derivative along a change of a coefficient of
   * the law, on the displacement's dofs. */
  void LawLoad(const std::function<void(mfem::real_t)>& move, mfem::real_t step,
               mfem::Coefficient& change, mfem::Vector& out);
  /** @brief The derivative along a change of a coefficient of the law of
   * the tangent on a field. */
  void LawTangentLoad(const mfem::Vector& on,
                      const std::function<void(mfem::real_t)>& move,
                      mfem::real_t step, mfem::Coefficient& change,
                      mfem::Vector& out);

  /** @brief Solve from the current displacement. Returns false if the
   * iteration did not meet its tolerance or a linear solve failed. */
  bool Solve() override;

  /** @brief Whether the last Solve() stopped as converged at the floor
   * of rounding and not at its tolerance (NewtonOptions::floor_tol). */
  bool StoppedAtFloor() const override { return at_floor_; }
  /** @brief Corrections taken by the last Solve(). */
  int Iterations() const { return static_cast<int>(corrections_.size()); }
  /** @brief The L2 norms of the corrections taken by the last Solve(), in
   * order. */
  const std::vector<mfem::real_t>& Corrections() const { return corrections_; }
  /** @brief The part of each of those corrections that was taken: one,
   * unless NewtonOptions::backtracking shortened it. */
  const std::vector<mfem::real_t>& StepLengths() const { return steps_; }
  /** @brief Assemblies of the tangent so far. */
  int TangentAssemblies() const;

 private:
  mfem::real_t Norm(const mfem::GridFunction& v) const;

  mfem::FiniteElementSpace* fes_;
  MaterialLaw* law_;
  mfem::Array<int> ess_bdr_, traction_marker_;
  mfem::VectorCoefficient* traction_;
  mfem::VectorCoefficient* dirichlet_;
  mfem::VectorCoefficient* body_force_ = nullptr;
  mfem::MatrixCoefficient* stress_load_ = nullptr;
  NewtonOptions options_;

  // The law at the points of the rule at the state, where it is so
  // evaluated: null otherwise. Returns the points that failed.
  LawAtPoints* Points();
  int EvaluatePoints(bool energy, bool tangent, const char* where,
                     bool must_succeed);
  // The residual from the law as last evaluated.
  void AssembleResidual(mfem::Vector& r);

  std::unique_ptr<mfem::GridFunction> u_;
  std::unique_ptr<IdentityDiffeomorphism> identity_;
  std::unique_ptr<MappedMaterialLaw> mapped_law_;
  std::unique_ptr<DisplacedDiffeomorphism> map_;
  std::unique_ptr<StrainEnergyDensityCoefficient> energy_c_;
  std::unique_ptr<FirstPiolaKirchhoffStressCoefficient> stress_c_;
  std::unique_ptr<SecondPiolaKirchhoffStressCoefficient> tangent_stress_c_;
  std::unique_ptr<MaterialTangentCoefficient> tangent_c_;
  std::unique_ptr<ReferentialElasticRheology> rheology_;
  MaterialLaw* about_mesh_ = nullptr;
  Diffeomorphism* base_ = nullptr;
  std::unique_ptr<LawAtPoints> points_;
  // For EvaluateLaw() where the coefficients ask the law themselves.
  std::unique_ptr<LawAtPoints> read_points_;
  bool law_at_points_ = true;
  std::unique_ptr<mfem::VectorConstantCoefficient> zero_;
  std::unique_ptr<mfem::VectorGridFunctionCoefficient> state_c_;
  std::unique_ptr<mfem::VectorSumCoefficient> lacking_c_;
  std::unique_ptr<LinearQuasiStaticClampedProblem> tangent_;
  std::unique_ptr<mfem::LinearForm> internal_, load_;
  bool load_assembled_ = false;
  mfem::real_t time_ = 0.0;  // SetTime()
  std::unique_ptr<mfem::QuadratureSpace> law_space_;
  std::vector<mfem::real_t> corrections_, steps_;
  bool at_floor_ = false;
  // The norm of a residual on the true dofs that are free.
  mfem::real_t FreeNorm(const mfem::Vector& residual);
  mfem::Array<int> clamped_tdofs_;
  bool clamped_tdofs_made_ = false;
};

/**
 * @brief The static deformation at finite strain of a self-gravitating
 * solid body, in the referential form.
 *
 * The body @f$B@f$ sits in a ball whose outer sphere carries the exterior
 * potential's Dirichlet-to-Neumann condition, with a buffer shell of
 * vacuum between. The reference configuration is a given equilibrium of
 * referential density @f$\rho@f$. The unknowns are the displacement
 * @f$\mathbf u@f$ on the body and the referential potential
 * @f$\zeta@f$ on the ball, the potential at the place a point of the
 * reference has moved to. With
 * @f$\mathbf F = \mathbf 1 + \nabla\mathbf u@f$, continued through the
 * buffer by a prescribed extension of the displacement, and
 * @f$\mathbf a(\mathbf F) = J\,\mathbf F^{-1}\mathbf F^{-T}@f$, the
 * problem is the stationarity in both of
 * @f[
 *   V[\mathbf u, \zeta] = \int_B W(X, \mathbf E)\,dV
 *   + \int_B \rho\,\zeta\,dV
 *   + \frac{1}{8\pi G}\int \langle\mathbf a(\mathbf F)\nabla\zeta,
 *     \nabla\zeta\rangle\,dV + \int_{\partial B}\sigma\,\zeta\,dS ,
 * @f]
 * the third integral over the ball with the exterior's energy on its
 * sphere. The load is a
 * surface mass @f$\sigma@f$ per unit reference area, carried by the
 * points of the surface: it enters through the potential alone, and that
 * is exact at finite strain. Stationarity in @f$\zeta@f$ is Poisson's
 * equation pulled back to the reference; it is linear in @f$\zeta@f$.
 *
 * The residual is incremental: the residual of the reference state
 * @f$(\mathbf 0, \zeta_0)@f$ without load is subtracted from both rows,
 * @f$\zeta_0@f$ being the discrete potential of the reference. In the
 * potential's row that removes the density's source identically; in the
 * displacement's it removes the imbalance of the given equilibrium
 * stress and gravity on the mesh, so that without load the reference is
 * the solution.
 *
 * The tangent is the linear referential class at the current state,
 * LinearQuasiStaticReferentialSelfGravitatingProblem with the current
 * configuration its mapping, the law's stress and tangent its rheology
 * and the current potential its background; its block solve gives the
 * corrections of both unknowns. A new object of that class is made at
 * each state at which the residual is wanted, and the gravity terms of
 * the residual are read from the potential's column of its operator, so
 * that the tangent is the derivative of the residual as assembled; what
 * only a solve needs is assembled only where the object is solved. Solve()
 * keeps or refreshes the tangent as QuasiStaticClampedProblem does
 * (NewtonOptions).
 *
 * **Fluid regions** (SetProfileFluid()). A fluid region given by its
 * pressure profile has no displacement of its own. With the solid's
 * displacement continued into it (the space and the extension given to
 * the constructor are then those of everything that is not the body,
 * the fluid and the buffer together: NewRadialContinuation()), it adds
 * to the functional
 * @f[
 *   -\int_{\Omega_0}\Pi(\zeta - \gamma)\,J\,dX + \gamma\,m_0
 * @f]
 * for a neutral region, with one more unknown @f$\gamma@f$, the shift
 * of the region's levels, conjugate to its mass @f$m_0@f$. The
 * pressure's follower load on the wall, the wall's buoyancy, the
 * fluid's source of gravity and the conservation of its mass are the
 * derivatives of that term (fluid_forms.hpp), and none is coded as
 * such. The fluid's terms of the residual are assembled from those
 * forms; the tangent is the linear class with its profile fluid at the
 * current state. The reference potential is given: the discrete
 * equilibrium potential of the same fluids (EquilibriumPotential), and
 * the residual of the reference is subtracted as for a solid body. The
 * region's mass is that of the reference on this problem's own rule, so
 * that the conservation's residual vanishes there identically.
 *
 * A stably stratified region (ProfileRegion::degree above zero) is a
 * family of materials ordered by their reference level, with an
 * equation of state (fluid_equation_of_state.hpp): by default the one
 * its profile and bulk modulus give. Its unknown is the change of its
 * Bernoulli function, a polynomial of that degree in the label,
 * @f$\gamma(s) = \sum_k\gamma_k b_k(s)@f$, and its term of the
 * functional
 * @f[
 *   -\int_{\Omega_0}\Pi_\gamma(\zeta)\,J\,dX + \sum_k\gamma_k m_k,
 *   \qquad \Pi_\gamma(c) = \max_s P(\gamma(s) - c, s),
 * @f]
 * with @f$m_k@f$ the moments of the region's inventory,
 * @f$\int\hat\rho_0 b_k@f$ over the reference state on this problem's
 * rule. At given coefficients the fluid is a pressure profile
 * (StratifiedProfile), and the same forms serve; the border has the
 * profile's derivatives in the coefficients. A neutral region is the
 * case of one coefficient. A region may be a stack of layers, neutral
 * and stratified (ProfileRegion::breaks): the change of the Bernoulli
 * function is then one constant on a neutral layer and a polynomial on
 * a stratified one, continuous across them.
 *
 * A law whose tangent is not symmetric (MaterialLaw::SymmetricTangent())
 * is taken as it is. The displacement's block of the tangent is then not
 * symmetric, the potential's, the coupling and the borders as before;
 * the linear solves are by flexible GMRES, as they are for any law, and
 * Energy() is no potential of the residual.
 *
 * A law that holds a history (a StageLaw) has its internal variables at
 * the points of the class's one rule (LawSpace()), and its history's
 * stress is a load in the residual: what the reference takes off is the
 * stress of the law's reference law (MaterialLaw::ReferenceLaw()). The
 * fluids, an applied potential, the rate of rotation, the ocean and its
 * ice hold no history of their own. SetTime() reads the loads again at
 * a time.
 *
 * Serial or parallel by the spaces.
 */
class QuasiStaticSelfGravitatingProblem : public QuasiStaticProblem {
 public:
  /**
   * @param fes_u The displacement space, on a (Par)SubMesh of the ball
   * that is the body.
   * @param fes_zeta The potential's space, on the ball.
   * @param fes_buffer A displacement space on the (Par)SubMesh that is
   * the buffer, of @p fes_u's collection: it holds the extension.
   * @param extension The prescribed vacuum extension, body to buffer
   * (NewRadialVacuumExtension): vdofs in serial. It must give the
   * identity mapping on the outer sphere.
   * @param law The material law of the body.
   * @param density @f$\rho@f$, on the body, per unit volume of the
   * mesh.
   * @param equilibrium The mapping of the mesh onto the equilibrium
   * configuration; nullptr is the identity. With a mapping the mesh is a
   * reference of labels: the law is taken about the image of the mesh
   * (MappedMaterialLaw), the displacement is from that image, and the
   * density and the loads are per unit volume and area of the mesh. The
   * mapping must be the identity on the outer sphere.
   *
   * None of the arguments is owned.
   */
  QuasiStaticSelfGravitatingProblem(
      mfem::FiniteElementSpace* fes_u, mfem::FiniteElementSpace* fes_zeta,
      mfem::FiniteElementSpace* fes_buffer, const mfem::SparseMatrix& extension,
      MaterialLaw& law, mfem::Coefficient& density,
      mfem::real_t gravitational_constant, int dtn_degree,
      Diffeomorphism* equilibrium = nullptr);
#ifdef MFEM_USE_MPI
  /** @brief Parallel overload: @p extension on true dofs. */
  QuasiStaticSelfGravitatingProblem(
      mfem::ParFiniteElementSpace* fes_u, mfem::ParFiniteElementSpace* fes_zeta,
      mfem::ParFiniteElementSpace* fes_buffer,
      const mfem::HypreParMatrix& extension, MaterialLaw& law,
      mfem::Coefficient& density, mfem::real_t gravitational_constant,
      int dtn_degree, Diffeomorphism* equilibrium = nullptr);
#endif
  ~QuasiStaticSelfGravitatingProblem();

  /** @brief The surface mass @f$\sigma@f$ per unit reference area on the
   * marked boundary attributes of the body's mesh; not owned. Once,
   * before the first evaluation. */
  void SetSurfaceLoad(mfem::Coefficient& sigma, const mfem::Array<int>& marker);

  /** @brief Dead loads on the displacement,
   * @f$\int_B \mathbf b\cdot\mathbf v\,dV +
   * \int_B \mathbf M : \nabla\mathbf v\,dV@f$: a force per unit volume
   * of the mesh and a load given by a stress field. Either may be null;
   * not owned. Once, before the first evaluation. */
  void SetBodyLoad(mfem::VectorCoefficient* force,
                   mfem::MatrixCoefficient* stress);

  /** @brief A load on the potential's row,
   * @f$\ell_\zeta(\chi) = \int q\,\chi\,dV +
   * \int \mathbf g\cdot\nabla\chi\,dV@f$ over the ball, on the right of
   * the potential's equation as the surface mass's
   * @f$-\int\sigma\chi\,dS@f$ is: a mass of density @f$m@f$ is
   * @f$q = -m@f$. Either may be null; not owned. Once, before the first
   * evaluation. */
  void SetPotentialLoad(mfem::Coefficient* source,
                        mfem::VectorCoefficient* flux);

  /**
   * @brief A potential given in space that acts on the body's matter
   * where it is: the centrifugal potential of a frame turning steadily
   * at a given rate (CentrifugalSpatialPotential). The functional then
   * has @f$\int\rho\,\psi(\boldsymbol\varphi)@f$ for the solid and
   * for a surface mass, and the fluids' level is the potential with
   * @f$\psi@f$ at the point's place (fluid_forms.hpp). The reference
   * is the equilibrium of that frame, as for the linear class
   * (LinearQuasiStaticReferentialSelfGravitatingProblem::
   * SetAppliedPotential()), and the body's rigid motions are removed
   * as there: the state is that at the given rate about the given
   * axis. Before SetProfileFluid() and the first evaluation. Not
   * owned.
   */
  void SetAppliedPotential(const SpatialPotential& psi);

  /**
   * @brief The body turning freely: steady rotation with the rate an
   * unknown, the angular momentum conserved (three dimensions).
   *
   * The state is then a stationary point of @f$E_\Omega + h|
   * \boldsymbol\Omega|@f$ in the fields and in the angular velocity
   * @f$\boldsymbol\Omega@f$ of the body's frame, @f$E_\Omega@f$ the
   * functional of SetAppliedPotential() with the centrifugal potential
   * at @f$\boldsymbol\Omega@f$ and @f$h@f$ the size of the angular
   * momentum, which is the reference's (the body's own inertia, its
   * fluids' and, with SetOcean(), that of the reference's column of
   * water and ice; nothing of a surface load's; at the rate given
   * here). At the
   * state @f$\boldsymbol\Omega@f$ is along the axis of the body's
   * greatest moment as deformed and loaded, and its size @f$h@f$ over
   * that moment: the rotation follows the figure. The tangent is the
   * linear class with its rate's border
   * (LinearQuasiStaticReferentialSelfGravitatingProblem::SetSpin()).
   *
   * The reference must be a rotating equilibrium about a principal
   * axis of greatest moment, which a sphere is not. The rigid motions
   * are removed from the displacement as before, a choice of frame.
   *
   * With @p free_centre the point the axis passes through is part of
   * the state as well, and at the state the axis is through the centre
   * of mass of the body as deformed and loaded (see
   * LinearQuasiStaticReferentialSelfGravitatingProblem::SetSpin()).
   *
   * @param angular_velocity Of the reference, three components. In
   * place of SetAppliedPotential(); before SetProfileFluid().
   */
  void SetRotation(const mfem::Vector& angular_velocity,
                   bool free_centre = true);
  /** @brief The point the axis passes through at the state (a part of
   * the state with a free centre; the origin at the reference). */
  mfem::Vector& RotationCentre() { return centre_; }
  const mfem::Vector& RotationCentre() const { return centre_; }
  /** @brief The angular velocity of the body's frame at the state (a
   * part of the state: writing to it sets it). */
  mfem::Vector& AngularVelocity() { return Omega_; }
  const mfem::Vector& AngularVelocity() const { return Omega_; }
  /** @brief @f$h@f$, the size of the reference's angular momentum. */
  mfem::real_t AngularMomentum();
  /** @brief How far the reference's angular velocity is from a
   * principal axis of its inertia: the part of @f$\mathbf I
   * \boldsymbol\Omega@f$ off the axis, over the rate and the spread of
   * the principal moments, which for a small angle between the two is
   * that angle. What is left of the rate's rows at the reference is
   * taken off them with the reference's other terms; above @f$10^{-2}@f$
   * the reference is refused as not a steady rotation. */
  mfem::real_t ReferenceAxisTilt();
  /**
   * @brief The state in the frame of a part of the solid (the mantle):
   * the frame in which that part's displacement from the reference has
   * no net rotation, @f$\int\tilde\rho\,\boldsymbol\varphi_e\times
   * \mathbf u = 0@f$ over it, and with a free centre no net
   * translation either.
   *
   * The class's own frame is the one its solves make (no net rigid
   * motion of each correction, in the dof vector's measure). Nothing
   * that can be measured depends on the frame; this one is for
   * reporting the rotation's axis and the centre against the mantle.
   * The state is moved along the null vectors: the configuration
   * turned by @f$\boldsymbol\theta@f$ (the displacement by
   * @f$\boldsymbol\theta\times\boldsymbol\varphi@f$), the rate and
   * the centre with it, and the configuration shifted, the centre with
   * it across the axis (along the axis the point is held, and a
   * translation along it is a null vector without the point). The
   * configuration's move is a rotation proper, its
   * vector found from the linearised condition in a few passes. The
   * potential is moved with it. At the body's particles it is the
   * same function of the particle; in the buffer and in a fluid's
   * cavity, where the continuation does not turn with the body, it
   * changes with the move, by the potential's part of the rigid
   * motion: the potential's row of the tangent at the state solved for
   * the move (LinearQuasiStaticReferentialSelfGravitatingProblem::
   * PotentialPartner()), which is the move's first order. The moved
   * state is then a solution to the move's second order and the
   * mesh's error. The move is for the small one the class's frame
   * gives, and a larger one is refused. After Solve().
   *
   * @param solid_attributes The part, by the body's domain attributes.
   * @param theta If not null, the rotation of the move (the sum of the
   * passes' rotation vectors).
   * @param shift If not null, the translation of the move.
   */
  void MoveToFrame(const mfem::Array<int>& solid_attributes,
                   mfem::Vector* theta = nullptr,
                   mfem::Vector* shift = nullptr);

  /**
   * @brief Whether the linear solves project the rigid motions as pairs
   * with their parts in the potential
   * (LinearQuasiStaticReferentialSelfGravitatingProblem::
   * SetRigidPartners()); off by default. Each tangent makes its parts
   * from the last tangent's. Not with soft regions' deflation.
   *
   * An option, and not a better default as measured. Each correction's
   * displacement is cleared of rigid motions by taking pairs out, and a
   * pair is null to the mesh's error only: the iteration then converges
   * at a rate that error sets (in three dimensions on a coarse mesh,
   * six iterations for four at order 2 and ten for four at order 1; in
   * two dimensions at order 2 the same count). What is left of the
   * residual at the state found, which is along the vectors projected,
   * has a part in the potential's row, where with the displacements
   * projected the potential's row is solved and all of it is in the
   * displacement's. The two states agree to the mesh's error.
   */
  void SetRigidPartners(bool on) { rigid_partners_ = on; }
  bool RigidPartners() const { return rigid_partners_; }
  /** @brief The potential's solves' iterations in making the parts for
   * the last tangent solved. */
  int RigidPartnerIterations() const { return partner_iterations_; }
  /** @brief The tolerance of the potential's solves that make the parts
   * of the tangents' rigid motions and of MoveToFrame()'s move
   * (LinearQuasiStaticReferentialSelfGravitatingProblem::
   * SetRigidPartnerTolerance()); 1e-11 unless set. */
  void SetRigidPartnerTolerance(mfem::real_t tol) { partner_tol_ = tol; }
  mfem::real_t RigidPartnerTolerance() const { return partner_tol_; }
  /** @brief The residual with the rate's rows:
   * @f$-\mathbf I\boldsymbol\Omega + h\,\boldsymbol\Omega/|
   * \boldsymbol\Omega|@f$ at the state (less the reference's, if that
   * is steady only to the mesh's error); and after them, with a free
   * centre, the centre's three, @f$\mathbf A@f$ on the mass's first
   * moment about the centre. */
  void Residual(mfem::Vector& r_u, mfem::Vector& r_zeta,
                mfem::Vector& r_gamma, mfem::Vector& r_omega);

  /**
   * @brief A thin ocean on the body's surface: the sea-level equation
   * as a term of the functional, with the shoreline free to move.
   *
   * The water is a fluid with a free surface whose depth is small
   * beside any element. Through its depth, with the normal gravity
   * @f$g@f$ taken as the reference's, its term of the functional is
   * @f[
   *   \gamma_w M_w - \int_{\Gamma_0}\frac{\rho_w}{2g}\,
   *   (\gamma_w - \zeta)_+^2\,dA ,
   * @f]
   * @f$\zeta@f$ the potential at the surface's particle and
   * @f$\gamma_w@f$ the level of the sea surface, one number, conjugate
   * to the water's mass. The positive part is the ocean function: the
   * water lies where the sea surface is above the solid's, wherever
   * that comes to be. Its variation in the potential is the water as a
   * surface mass, in @f$\gamma_w@f$ the conservation of the water;
   * linearised at a fixed ocean function it is the water load of the
   * linear classes
   * (LinearQuasiStaticReferentialSelfGravitatingProblem::
   * SetWaterLoad()), and the tangent here is that at the state's ocean
   * function, so that Newton's method is the semismooth one, of which
   * the usual iteration on the shoreline is an instance.
   *
   * As everything in this class the term is taken from the reference:
   * with @f$b@f$ the depth of the sea floor below the reference's sea
   * level (negative on land) and @f$s = (\Delta\gamma_w -
   * \Delta\zeta)/g@f$ the rise of the sea surface against the solid's,
   * the water's depth is @f$(b + s)_+@f$ and its change from the
   * reference's is the load. The depth is data: on a spherical
   * reference the continents are in it and not in the mesh.
   *
   * The water is counted per unit area of the reference (no surface
   * Jacobian), which is within the thin ocean's own accuracy. Three
   * dimensions.
   *
   * In a turning frame (after SetAppliedPotential() or SetRotation())
   * the sea surface is a level of the geopotential: the potential at
   * the particle has the applied potential's value at the particle's
   * place added, less the reference's at the reference's, and @p
   * gravity is the reference's with its centrifugal part. The column of
   * water (and of ice, SetIce()) then has weight in the applied
   * potential on the displacement's rows, and with the rate an unknown
   * it is in the inertia and the centre of mass by its whole mass, the
   * reference's column included: the angular momentum that is kept is
   * that of the body with its ocean and ice.
   *
   * @param depth @f$b@f$, a function of the place on the surface (it is
   * read on the boundary elements of the body's mesh and of the
   * ball's).
   * @param gravity @f$g@f$, likewise.
   * @param water_density @f$\rho_w@f$.
   * @param surface_marker The surface, by the boundary attributes of
   * the body's mesh.
   * @param balance_load The water's mass changes by what the surface
   * load takes or gives: @f$\Delta M = -\int\sigma\,dA@f$ (ice from
   * the ocean, or to it). Otherwise by @p added_mass.
   * @param added_mass @f$\Delta M@f$ where the load is not balanced.
   *
   * None of the arguments is owned. Before the first evaluation.
   */
  void SetOcean(mfem::Coefficient& depth, mfem::Coefficient& gravity,
                mfem::real_t water_density,
                const mfem::Array<int>& surface_marker,
                bool balance_load = true, mfem::real_t added_mass = 0.0);
  /**
   * @brief Ice on the surface as a thin layer of given mass per unit
   * area of the reference, in the reference state and now, that may
   * float.
   *
   * The ice rests on the sea floor or floats on the water, whichever
   * its column's energy is least for: it floats where water of the
   * depth of the sea surface above the floor is heavier than it,
   * @f$\rho_w d > \sigma_i@f$, with its draft the depth of water of
   * its own mass. The column's mass on the floor is then the heavier
   * of the ice and of the water of the whole depth,
   * @f$\lambda = \max(\sigma_i, \rho_w d_+)@f$, and the ocean's term is
   * @f$\gamma_w M - \int\Lambda(\gamma_w - \zeta; \sigma_i)\,dA@f$
   * with @f$\Lambda' = \lambda@f$ and @f$M@f$ the mass of ice and water
   * together. Floating ice has no part in it: its column is the
   * water's of the whole depth. Grounding lines move as shorelines do.
   *
   * With this the ice is no surface load (SetSurfaceLoad()): what
   * grounded ice gains the ocean loses through the one mass.
   * SetOcean()'s @p added_mass is then what is added to ice and water
   * together from outside.
   *
   * Both are the ice that is there, not negative, and not a change of
   * it (a negative value is refused).
   *
   * After SetOcean(), before the first evaluation. Not owned.
   */
  void SetIce(mfem::Coefficient& reference, mfem::Coefficient& now);

  /** @brief @f$\Delta\gamma_w@f$, the change of the sea surface's level
   * (a potential; over @f$g@f$ a height): a part of the state. */
  mfem::real_t& SeaLevel() { return gamma_w_; }
  mfem::real_t SeaLevel() const { return gamma_w_; }
  /** @brief The water's row of the residual at the last evaluation of
   * the residual: the mass the water should have gained less what it
   * has. */
  mfem::real_t SeaResidual() const { return sea_residual_; }
  /** @brief The area the water covers at the state, open or under
   * floating ice, as the ocean's rule integrates it. */
  mfem::real_t OceanArea();

  /** @brief Fluid regions given by their pressure profiles: a neutral
   * one (ProfileRegion::degree zero) with one shift of its levels, a
   * stratified one with a polynomial of its degree. See the class's
   * description. The space and the extension of the constructor must be
   * the complement's and the continuation over it. Once, before the
   * first evaluation.
   * @param fluids The regions, by the ball's attributes; the profiles
   * are not owned, and each must carry the pressure's datum.
   * @param reference_potential The discrete equilibrium potential of
   * the reference with these fluids, on the potential's space. */
  void SetProfileFluid(std::vector<ProfileRegion> fluids,
                       const mfem::GridFunction& reference_potential);
  bool HasProfileFluid() const { return !fluids_.empty(); }
  /**
   * @brief How far the reference is from a discrete equilibrium: the
   * size of what it leaves of the displacement's rows (its stress's
   * term with the gravity's, the fluids' and an applied potential's)
   * over the larger of the stress's term and the gravity's, as vectors
   * on the true dofs.
   *
   * Every evaluation takes that remainder off, so that the reference is
   * a solution without loads; but the stress and a fluid's pressure
   * still act in the tangent and at second order, and a reference far
   * from equilibrium (a wrong pressure datum on a fluid's wall, a stress
   * with a traction on a free surface) changes the response without any
   * other sign. For an equilibrium the number is the mesh's error. A
   * thin ocean's reference column is no part of it.
   */
  mfem::real_t ReferenceImbalance();
  /** @brief A solid region of the body that only fluid touches (an
   * inner core): its rotations are removed from every linear solve's
   * displacement, with the body's rigid motions
   * (LinearQuasiStaticReferentialSelfGravitatingProblem::
   * AddRegionRotations()). On a spherically symmetric model they cost
   * nothing. By the body's domain attributes; before the first solve. */
  void AddRegionRotations(const mfem::Array<int>& solid_attributes) {
    free_rotations_.push_back(solid_attributes);
  }
  /** @brief The rigid motions of a solid region enclosed by fluid as
   * soft modes of every linear solve: kept in the problem, and given to
   * the preconditioner as a coarse space
   * (LinearQuasiStaticReferentialSelfGravitatingProblem::
   * AddSoftRegionMotions()). For a body that is not a sphere, on which
   * an inner core's rotation is physical. Before the first solve. */
  void AddSoftRegionMotions(const mfem::Array<int>& solid_attributes) {
    soft_regions_.push_back(solid_attributes);
  }
  /** @brief The state's shift of each neutral region's levels and the
   * coefficients of each stratified region's change of its Bernoulli
   * function, region after region (FluidOffsets()). */
  mfem::Vector& LevelShifts() { return gamma_; }
  /** @brief Where each region's coefficients begin in LevelShifts(),
   * and their number at the end. */
  const mfem::Array<int>& FluidOffsets() const { return fluid_offsets_; }
  /** @brief Each neutral region's mass and each stratified region's
   * moments of its inventory: the reference's. */
  const mfem::Vector& FluidMasses();
  /** @brief A stratified region's fluid as a profile at the current
   * coefficients; null for a neutral region. */
  const StratifiedProfile* StratifiedFluid(int region);
  /** @brief The layers of a stratified region, lowest first, each with
   * the degree it was given (zero: neutral); empty for a neutral
   * region. */
  std::vector<BernoulliLayer> FluidLayers(int region) const;

  NewtonOptions& Options() { return options_; }
  const NewtonOptions& Options() const { return options_; }

  bool IsParallel() const override;

  mfem::FiniteElementSpace& DisplacementSpace() override { return *fes_u_; }
  mfem::FiniteElementSpace& PotentialSpace() { return *fes_zeta_; }

  /**
   * @brief The loads at the time @p t: the time is set on the
   * coefficients of the surface load, of the body's and the potential's
   * loads and of the ice now (SetIce()'s second), and what is made of
   * them once is made again at the next evaluation: the loads of the two
   * rows, and the mass the water gains from a surface load. The
   * reference, its ice and its ocean's depth among it, is not touched.
   */
  void SetTime(mfem::real_t t) override;
  /** @brief The quadrature space of the class's one rule, on the body's
   * mesh. */
  mfem::QuadratureSpace& LawSpace() override;
  /** @brief One evaluation of the law at every point of that rule, at
   * the state; false if it failed at some point. */
  bool EvaluateLaw() override;

  /**
   * @brief Whether the law is evaluated at all the points of the rule
   * at once, one evaluation serving the residual and the two
   * stiffnesses of the tangent at a state (LawAtPoints,
   * MaterialLaw::EvaluateAtPoints()); on by default. Off, each of
   * those asks the law for itself at every point. The two give the
   * same residual, tangent and energy.
   */
  void SetLawAtPoints(bool on);
  bool LawIsAtPoints() const { return law_at_points_; }

  /** @brief The state, at which Energy(), Residual() and Tangent() are
   * evaluated and from which Solve() starts, and the solution after it.
   * Before anything is written to them the state is the reference:
   * no displacement, and the potential ReferencePotential(). */
  mfem::GridFunction& Displacement() override;
  mfem::GridFunction& Potential();

  /** @brief @f$\zeta_0@f$, the discrete potential of the reference. */
  const mfem::GridFunction& ReferencePotential();

  /** @brief @f$V@f$ at the state, less its value's part that the
   * incremental residual drops: its first variation is Residual(). */
  mfem::real_t Energy();

  /** @brief The residual at the state, on the true dofs of the two
   * spaces. */
  void Residual(mfem::Vector& r_u, mfem::Vector& r_zeta);
  /** @brief The same with the rows of the fluid regions' shifts: each
   * region's mass less the mass it holds at the state. */
  void Residual(mfem::Vector& r_u, mfem::Vector& r_zeta,
                mfem::Vector& r_gamma);

  /** @brief The tangent at the state: a linear problem made there, owned
   * by this one until the next call or Solve(). */
  LinearQuasiStaticReferentialSelfGravitatingProblem& Tangent();

  /**
   * @brief The rows of the state, or of a dual of it: the residual, the
   * derivative of an objective in the state, an adjoint state.
   *
   * The displacement's and the potential's are on the true dofs of
   * their spaces; then the fluid regions' shifts (LevelShifts()); with
   * SetRotation() the rate's three and, with a free centre, the
   * centre's three after them; with SetOcean() the sea surface's level.
   * A row the problem has not is of no size (the level: nothing).
   */
  struct StateRows {
    mfem::Vector u, zeta, gamma, omega;
    mfem::real_t sea = 0.0;
  };
  /** @brief The state, by its rows. */
  void GetState(StateRows& state);
  /** @brief Sets the state: one found elsewhere, or a start. */
  void SetState(const StateRows& state);
  /** @brief The residual at the state by its rows, the water's among
   * them (SeaResidual()). */
  void Residual(StateRows& residual);
  /** @brief A dual's rows on a state's, summed over the ranks. */
  mfem::real_t Pair(const StateRows& a, const StateRows& b) const;

  /**
   * @brief One solve with the tangent made at the state,
   * @f$K x = b@f$, with a dual of the state as its load on every row.
   *
   * It is Newton's linear solve with @p load where the residual goes,
   * by the exact tangent (made anew: a tangent Solve() kept is not it),
   * with its borders, its projections and its preconditioner. Two uses.
   * With minus the residual's derivative along a direction of the
   * coefficients as the load, the solution is the state's derivative
   * along it. With the derivative of an objective in the state as the
   * load, and a law whose tangent is symmetric (TangentIsSymmetric():
   * the block and its borders are then symmetric), the solution is the
   * objective's adjoint state @f$s^\dagger@f$, and the objective's
   * derivative along any direction of the coefficients is its own
   * partial derivative less @f$s^\dagger@f$ paired with the residual's
   * derivative along it (Pair()).
   *
   * The load must be compatible: paired with the tangent's null vectors
   * it must vanish. For an objective that is to be invariant under
   * them: the rigid motions of the whole, with the rate's and the
   * centre's parts where those are unknowns (the axis's direction is no
   * objective; the axis against the mantle is); in two dimensions with
   * fluid regions, a constant added to the potential and to the shifts.
   * The solve projects what is not compatible out of the load and
   * answers another question; LastTangentDefect() measures it, and the
   * solve is refused (false is returned, with a line on the root) where
   * the potential's or the borders' rows are off by more than a
   * millionth of the load. The displacement's row is off by the mesh's
   * error in the rigid motions, some thousandths, for a load that is
   * compatible in the continuum.
   *
   * At the state held; after Solve() for a derivative at a solution.
   */
  bool SolveTangent(const StateRows& load, StateRows& solution);
  /** @brief Of the last SolveTangent(): the tangent on its solution
   * less the load, each row's norm over the whole load's. */
  struct TangentDefect {
    mfem::real_t u = 0.0, zeta = 0.0, borders = 0.0;
  };
  const TangentDefect& LastTangentDefect() const { return tangent_defect_; }
  /** @brief Whether the law's tangent, and with it the tangent of the
   * whole, is symmetric. */
  bool TangentIsSymmetric() const { return law_->SymmetricTangent(); }

  /**
   * @brief A measurement of the sea level (SetOcean()): the integral
   * over the surface of a density times the sea surface's rise against
   * the solid's, @f$\int q\,s\,dA@f$,
   * @f$s = (\Delta\gamma_w - \Delta\zeta - \Delta\psi)/g@f$ at the
   * surface's particles: the change of the sea surface's level, less
   * the change of the potential at the particle and of the applied
   * potential at its place, over gravity; a height, and what a tide
   * gauge fixed to the solid reads where there is sea. It is the rise
   * the ocean's own terms have, on their rule, wet or dry (the density
   * says where it is asked). No rigid motion of the whole changes it.
   *
   * @param density @f$q@f$, on the body's boundary elements (a weight
   * over a patch, divided by its integral, gives a mean).
   */
  mfem::real_t SeaRise(mfem::Coefficient& density);
  /** @brief The derivative of SeaRise() in the state, by rows. */
  void SeaRiseDerivative(mfem::Coefficient& density, StateRows& derivative);
  /** @brief The second derivative of SeaRise() in the state on a
   * direction, by rows: what the second order of a derivative asks of a
   * measurement beside its derivative. The rise is linear in the
   * potential and in the sea surface's level; it has the applied
   * potential at the particle's place, so this is that potential's
   * second derivative on the direction (its displacement and, with
   * SetRotation(), its changes of the rate and the centre), and nothing
   * without an applied potential. (ExteriorPotential() is linear in
   * the state and has none; RateAgainstPart() has
   * RateAgainstPartSecondDerivative().) */
  void SeaRiseSecondDerivative(mfem::Coefficient& density,
                               const StateRows& direction, StateRows& out);

  /**
   * @brief The kernel of a coefficient of the law, from an adjoint
   * state, at the points of the law's rule (LawSpace()): the derivative
   * of the adjoint's objective along a change @f$\delta c@f$ of the
   * coefficient is @f$\int K\,\delta c\,dV@f$ over the mesh
   * (LawIntegral()).
   *
   * A law is not asked for its derivatives in its coefficients. It is
   * asked at the state's strain with the coefficient moved by @p step
   * either way, by @p move, which the caller gives: @p move(h) puts the
   * coefficient at its value plus @f$h@f$ at every point (and
   * @p move(0) puts it back). A law takes its coefficients point by
   * point, so the one uniform move gives the derivative at every point
   * at once: the kernel there is minus the first Piola-Kirchhoff
   * stress's slope in the coefficient on the gradient of the adjoint
   * displacement. By central differences, good to the square of the
   * step over the coefficient's size (a law that is linear in its
   * coefficient, as the quadratic law is in its moduli, is done
   * exactly to rounding). For a law with internal variables the stage's
   * stress is the one differenced.
   *
   * For coefficients that the reference's own balance does not have in
   * it: the moduli, not a pre-stress, whose derivative along equilibria
   * goes through the reference's construction.
   */
  void LawKernel(const StateRows& adjoint,
                 const std::function<void(mfem::real_t)>& move,
                 mfem::real_t step, mfem::QuadratureFunction& kernel);
  /** @brief @f$\int K\,\delta c\,dV@f$ of a kernel at the law's points
   * against a change, on the law's rule, summed over the ranks. */
  mfem::real_t LawIntegral(const mfem::QuadratureFunction& kernel,
                           mfem::Coefficient& change);

  /**
   * @brief The tangent at the state on rows, @f$K x@f$: the residual's
   * derivative along them, row by row, borders and all, at any state (an
   * equilibrium or not). The tangent is made anew.
   */
  void ApplyTangent(const StateRows& x, StateRows& y);

  /**
   * @brief The derivative of the tangent along a direction of the state,
   * on rows: @f$\partial_s (K x)\,\delta s@f$, the third variation of
   * the functional on the two, as rows. For a law with an energy it is
   * symmetric in the two, and in what it is paired with.
   *
   * It is what the second order of a derivative needs beside the
   * tangent. With @f$s^\dagger@f$ the adjoint state of an objective
   * @f$J@f$ (@f$K s^\dagger = \partial_s J@f$) and a direction
   * @f$\delta c@f$ of a coefficient, the objective's second derivative
   * on that direction (a Hessian on a vector) is two solves more:
   * - the state's derivative, @f$K\,\delta s = -\partial_c r\,\delta c@f$;
   * - the adjoint state's,
   *   @f$K\,\delta s^\dagger = \partial_s^2 J\,\delta s
   *   - \partial_s(K s^\dagger)\,\delta s
   *   - \partial_c(K s^\dagger)\,\delta c@f$, the second term this;
   * - and then, as a kernel, the first order's kernel with
   *   @f$\delta s^\dagger@f$ for the adjoint state, plus the kernel's
   *   own derivatives along @f$\delta s@f$ and @f$\delta c@f$ with
   *   @f$s^\dagger@f$.
   * For a coefficient of the law the pieces are LawLoad(),
   * LawTangentLoad(), LawKernel(), LawKernelDerivative() and
   * LawKernelCurvature().
   *
   * By ThirdVariationOptions::Method::Differences, the tangent made at
   * the state moved either way: two tangents, no solve. By
   * Method::Exact, the terms that have their own third variations
   * written by them (ThirdVariationIsWhole() names them), the others by
   * the same differences of their part of the tangent; where there are
   * no others, no tangent is made. At the state held, which is put
   * back.
   */
  void TangentDerivative(const StateRows& direction, const StateRows& on,
                         StateRows& out,
                         const ThirdVariationOptions& options = {});

  /** @brief Whether ThirdVariationOptions::Method::Exact is the third
   * variation itself and nothing by differences: where every term the
   * problem has is one whose own is written. The elastic terms,
   * gravity, the neutral fluid regions' and an applied potential's are
   * (the fluids' with the profile's
   * PressureProfile::DensitySecondDerivative(), an applied potential's
   * with its SpatialPotential::ThirdDerivative()), with the rate and
   * the centre as unknowns too (SetRotation(): by
   * CentrifugalSpatialPotential::MixedGradient()), and the ocean's
   * (at the state's ocean function: what a shore that moves adds is in
   * neither route's). A stratified region's is not yet, and with one
   * the other fluids', the potential's, the rate's and the ocean's are
   * left to the differences with it. */
  bool ThirdVariationIsWhole() const;

  /**
   * @brief The derivative of LawKernel() along a direction of the state:
   * the kernel of the coefficient with the stress's slope taken of the
   * stress's variation along the direction, at the law's points.
   */
  void LawKernelDerivative(const StateRows& adjoint, const StateRows& direction,
                           const std::function<void(mfem::real_t)>& move,
                           mfem::real_t step, mfem::QuadratureFunction& kernel);
  /**
   * @brief The derivative of LawKernel() in the coefficient itself: the
   * objective's second derivative along changes @f$\delta c@f$,
   * @f$\delta c'@f$ of the coefficient at the state held has
   * @f$\int K_2\,\delta c\,\delta c'\,dV@f$ of it. By second
   * differences of the law with the coefficient moved; nothing, to
   * rounding over the square of the step, for a law that is linear in
   * the coefficient.
   */
  void LawKernelCurvature(const StateRows& adjoint,
                          const std::function<void(mfem::real_t)>& move,
                          mfem::real_t step, mfem::QuadratureFunction& kernel);
  /**
   * @brief The residual's derivative along a change of a coefficient of
   * the law, @f$\partial_c r\,\delta c@f$, as rows (the displacement's
   * alone has any of it); the coefficient moved as for LawKernel().
   * Minus it is the load of the state's derivative (SolveTangent()).
   */
  void LawLoad(const std::function<void(mfem::real_t)>& move, mfem::real_t step,
               mfem::Coefficient& change, StateRows& out);
  /**
   * @brief The derivative along a change of a coefficient of the law of
   * the tangent on rows, @f$\partial_c(K x)\,\delta c@f$, as rows.
   */
  void LawTangentLoad(const StateRows& on,
                      const std::function<void(mfem::real_t)>& move,
                      mfem::real_t step, mfem::Coefficient& change,
                      StateRows& out);

  /**
   * @brief The kernel of the ice (SetIce()'s ice as it is now, a mass on
   * a unit of area), from an adjoint state: the derivative of the
   * adjoint's objective along a change @f$\delta\sigma_i@f$ of the ice
   * is @f$\int K\,\delta\sigma_i\,dA@f$ with
   * @f[
   *   K = \mathbb 1_{\text{aground}}\,\bigl(\gamma_w^\dagger
   *   - \zeta^\dagger - \nabla\psi\cdot\mathbf u^\dagger
   *   - \psi_a\,\omega_a^\dagger\bigr),
   * @f]
   * the variation along the adjoint state of the sea surface's level
   * against the geopotential at the particle (@f$g@f$ times the adjoint
   * state's sea rise): ice aground is a mass on the surface drawn from
   * the water it shares its mass with. Ice afloat has none: its column
   * is the water's of the whole depth. It is minus the adjoint state
   * paired with the residual's derivative in the ice; at a grounding
   * line the derivative is one-sided.
   *
   * A coefficient on the body's boundary elements, of the state and the
   * rows as they are when it is made; to be used while the problem and
   * its state stand.
   */
  std::unique_ptr<mfem::Coefficient> IceKernel(const StateRows& adjoint);
  /** @brief @f$\int K\,\delta\sigma_i\,dA@f$ with IceKernel()'s
   * kernel, on the ocean's rule. */
  mfem::real_t IceDerivative(const StateRows& adjoint,
                             mfem::Coefficient& change);

  /**
   * @brief The residual's derivative along a change of the ice,
   * @f$\partial_{\sigma_i} r\,\delta\sigma_i@f$, as rows: the ice
   * aground as a mass on the surface, in the potential's row, taken
   * from the water in the sea's, and with its weight in an applied
   * potential in the displacement's and the rate's. At the state's
   * ocean function: floating ice has none, and a grounding line that
   * moves is not in it. Minus it is the load of the state's derivative
   * (SolveTangent()); IceKernel() is minus an adjoint state on it.
   */
  void IceLoad(mfem::Coefficient& change, StateRows& out);
  /**
   * @brief The derivative along a change of the ice of the tangent on
   * rows, @f$\partial_{\sigma_i}(K x)\,\delta\sigma_i@f$: the ice
   * aground's weight in the applied potential, differentiated along the
   * rows; nothing without an applied potential.
   */
  void IceTangentLoad(const StateRows& on, mfem::Coefficient& change,
                      StateRows& out);
  /**
   * @brief The derivative of IceKernel() along a direction of the
   * state, at the state's ocean function: with IceKernel() of the
   * adjoint state's derivative it is the second order of an objective's
   * derivative in the ice (see TangentDerivative()). The kernel has no
   * derivative in the ice itself there: the residual is affine in ice
   * aground.
   */
  std::unique_ptr<mfem::Coefficient> IceKernelDerivative(
      const StateRows& adjoint, const StateRows& direction);
  /**
   * @brief The kernel of the surface load (SetSurfaceLoad(), with
   * SetOcean()), from an adjoint state: as IceKernel()'s, for a mass on
   * the surface wherever it is put, with the sea level's part where the
   * water's mass changes by what the load takes (SetOcean()'s
   * @p balance_load) and without it otherwise. On the body's boundary
   * elements; to be used while the problem and its state stand.
   *
   * Unlike the ice's, it is the discrete residual's derivative only to
   * the difference of two rules: the load is put on the potential's row
   * by the linear class's own rule and has its weight in the applied
   * potential on the ocean's, and the kernel is integrated on the
   * ocean's (three parts in ten thousand on a coarse mesh). The
   * residual is affine in the load, so its difference between two loads
   * at a state is its derivative exactly, where that is wanted.
   */
  std::unique_ptr<mfem::Coefficient> SurfaceLoadKernel(
      const StateRows& adjoint);
  /** @brief @f$\int K\,\delta\sigma\,dA@f$ with SurfaceLoadKernel()'s
   * kernel, on the ocean's rule. */
  mfem::real_t SurfaceLoadDerivative(const StateRows& adjoint,
                                     mfem::Coefficient& change);
  /** @brief The derivative of an adjoint state's objective in the mass
   * added to the ice and the water together (SetOcean()'s
   * @p added_mass): minus the adjoint state's sea level. */
  mfem::real_t AddedMassDerivative(const StateRows& adjoint) const {
    return -adjoint.sea;
  }
  /** @brief The integral of a density over the ocean's surface, on the
   * ocean's rule (by the body's boundary elements, summed over the
   * ranks): of a kernel against a change, of a weight. */
  mfem::real_t SurfaceIntegral(mfem::Coefficient& density);

  /**
   * @brief A measurement of gravity: the change from the reference of a
   * coefficient of the exterior gravitational potential, in the frame
   * whose origin is the centre of mass of the whole (the body with its
   * water and ice) and in which a part of the solid has no net rotation.
   *
   * The exterior potential is @f$\sum_i \Phi_i\,Y_i\,(b/r)^{l_i+1}@f$
   * outside a sphere that holds the body, and the coefficients are read
   * where it is that: on the outer sphere of the mesh, radius
   * @f$b@f$, where the mapping is the identity and the class's potential
   * is the potential in space (the applied potential is no part of it;
   * a load's own attraction is). No statement is made on the body's
   * surface, which is not a sphere. A rigid motion of the whole changes
   * the coefficients at fixed places at first order, degree one by the
   * monopole and a shift, degree two and order one by the reference's
   * flattening and a turn; so they are no objective as the solve leaves
   * them, and are taken to a frame: the shift that takes the degree-one
   * coefficients away (the centre of mass's, whose frame it then is:
   * degree one is nothing there, and is refused), and the part's net
   * rotation @f$\mathbf I^{-1}\int\tilde\rho\,\boldsymbol\varphi_e
   * \times\mathbf u@f$ undone, each at first order by the reference
   * potential's gradient on the outer sphere.
   *
   * The value is a Stokes coefficient: over the monopole's value and
   * carried to @p reference_radius, @f$\Delta C_i = (\Phi_i / \Phi_0
   * Y_0)\,(b/a)^{l_i}@f$, so that the exterior potential's change is
   * @f$(GM/r)\sum_i (a/r)^{l_i}\Delta C_i Y_i@f$; times the radius it
   * is the geoid's height. In the class's harmonics (SurfaceHarmonics:
   * real, of unit norm on the unit sphere; the geodesists' fully
   * normalised ones are these times @f$\sqrt{4\pi}@f$).
   *
   * Degrees from two to the outer condition's: above it the outer
   * sphere has a condition of no flux and the potential on it is not
   * the exterior one. Three dimensions.
   *
   * @param solid_attributes The part without net rotation (the mantle),
   * by the body's domain attributes.
   */
  mfem::real_t ExteriorPotential(int l, int m,
                                 const mfem::Array<int>& solid_attributes,
                                 mfem::real_t reference_radius = 1.0);
  /** @brief The derivative of ExteriorPotential() in the state, by
   * rows. */
  void ExteriorPotentialDerivative(int l, int m,
                                   const mfem::Array<int>& solid_attributes,
                                   StateRows& derivative,
                                   mfem::real_t reference_radius = 1.0);

  /**
   * @brief A measurement of the rotation (SetRotation()): the angular
   * velocity as a part of the solid has it,
   * @f$\boldsymbol\Omega + \boldsymbol\theta\times\boldsymbol\Omega@f$
   * with @f$\boldsymbol\theta = -\mathbf I^{-1}\int\tilde\rho\,
   * \boldsymbol\varphi_e\times\mathbf u@f$ over the part: the rate in
   * the frame in which the part's displacement has no net rotation, to
   * first order in that rotation (MoveToFrame() makes the move itself,
   * and exactly). The rate's own components are no objective: a rigid
   * rotation of the whole turns them. This it leaves, to first order.
   *
   * @param solid_attributes The part, by the body's domain attributes.
   */
  mfem::Vector RateAgainstPart(const mfem::Array<int>& solid_attributes);
  /** @brief The derivative in the state, by rows, of RateAgainstPart()'s
   * component along @p direction. */
  void RateAgainstPartDerivative(const mfem::Array<int>& solid_attributes,
                                 const mfem::Vector& direction,
                                 StateRows& derivative);
  /** @brief The second derivative in the state of that component, on
   * rows @p along: the measurement is bilinear in the rate and the
   * part's displacement. */
  void RateAgainstPartSecondDerivative(
      const mfem::Array<int>& solid_attributes, const mfem::Vector& direction,
      const StateRows& along, StateRows& out);

  /** @brief Solve from the state. Returns false if the iteration did not
   * meet its tolerance or a linear solve failed. */
  bool Solve() override;

  /** @brief Whether the last Solve() stopped as converged at the floor
   * of rounding and not at its tolerance (NewtonOptions::floor_tol). */
  bool StoppedAtFloor() const override { return at_floor_; }
  /** @brief Corrections taken by the last Solve(). */
  int Iterations() const { return static_cast<int>(corrections_.size()); }
  /** @brief The L2 norms of the displacement corrections taken by the
   * last Solve(), in order. */
  const std::vector<mfem::real_t>& Corrections() const { return corrections_; }
  /** @brief The part of each of those corrections that was taken: one,
   * unless NewtonOptions::backtracking shortened it. */
  const std::vector<mfem::real_t>& StepLengths() const { return steps_; }
  /** @brief Tangents used by Solve() so far. */
  int TangentAssemblies() const { return tangents_; }

 private:
  void Initialise(Diffeomorphism* equilibrium);
  void EnsureReference();
  // The copies of the displacement on the buffer and on the ball.
  void SyncFields();
  // The linear problem at the state (or at the reference): its gravity
  // forms alone, from which the residual's are read, or with the profile
  // fluids, as the tangent.
  std::unique_ptr<LinearQuasiStaticReferentialSelfGravitatingProblem>
  NewLinear(bool reference, bool with_fluid = false, bool with_ocean = false);
  // The residual at the state from a linear problem made there, and the
  // potential row of its operator applied to the potential.
  void StateResidual(LinearQuasiStaticReferentialSelfGravitatingProblem& at,
                     mfem::Vector& r_u, mfem::Vector& r_zeta,
                     mfem::Vector* a_zeta = nullptr,
                     mfem::Vector* r_gamma = nullptr,
                     mfem::Vector* r_omega = nullptr);
  // The fluids' terms at the state: of the two rows, of the shifts' rows
  // (the mass held, not yet taken from the region's), and of the energy.
  void FluidTerms(mfem::Vector& r_u, mfem::Vector& r_zeta, mfem::Vector& held,
                  mfem::real_t* energy);
  void ToTrue(mfem::FiniteElementSpace& fes, const mfem::Vector& on_dofs,
              mfem::Vector& on_true) const;
  mfem::real_t Dot(const mfem::Vector& a, const mfem::Vector& b) const;
  mfem::real_t Norm(const mfem::GridFunction& v) const;

  mfem::FiniteElementSpace* fes_u_;
  mfem::FiniteElementSpace* fes_zeta_;
  mfem::FiniteElementSpace* fes_buffer_;
  const mfem::SparseMatrix* extension_ = nullptr;
#ifdef MFEM_USE_MPI
  const mfem::HypreParMatrix* pextension_ = nullptr;
#endif
  MaterialLaw* law_;
  mfem::Coefficient* rho_;
  mfem::real_t G_;
  int dtn_degree_;
  mfem::Coefficient* sigma_ = nullptr;
  mfem::Array<int> surface_marker_;
  const mfem::IntegrationRule* surface_rule_ = nullptr;
  mfem::VectorCoefficient* body_force_ = nullptr;
  mfem::MatrixCoefficient* stress_load_ = nullptr;
  mfem::Coefficient* potential_source_ = nullptr;
  mfem::VectorCoefficient* potential_flux_ = nullptr;
  NewtonOptions options_;

  std::unique_ptr<IdentityDiffeomorphism> identity_;
  std::unique_ptr<MappedMaterialLaw> mapped_law_;
  std::unique_ptr<mfem::FiniteElementSpace> fes_ball_;  // displacement, ball
  std::unique_ptr<mfem::GridFunction> u_, u_buffer_, u_ball_, zeta_, zeta0_;
  std::unique_ptr<DisplacedDiffeomorphism> map_;
  std::unique_ptr<StrainEnergyDensityCoefficient> energy_c_;
  std::unique_ptr<FirstPiolaKirchhoffStressCoefficient> stress_c_;
  std::unique_ptr<SecondPiolaKirchhoffStressCoefficient> tangent_stress_c_;
  std::unique_ptr<MaterialTangentCoefficient> tangent_c_;
  std::unique_ptr<ReferentialElasticRheology> rheology_;
  std::unique_ptr<mfem::GridFunctionCoefficient> zeta_c_;
  std::unique_ptr<mfem::VectorConstantCoefficient> zero_;
  std::unique_ptr<mfem::LinearForm> internal_;
  // The one rule of the energy, the residual and the tangent, its order,
  // and its quadrature space where one was asked for.
  const mfem::IntegrationRule* rule_ = nullptr;
  int rule_order_ = 0;
  std::unique_ptr<mfem::QuadratureSpace> law_space_;
  // The law at the points of the rule at the state, where it is so
  // evaluated (null otherwise), and one evaluation of it: what it makes
  // beside the stress, whether it must succeed, and the points at which
  // the last one failed (over the ranks).
  LawAtPoints* Points();
  void EvaluatePoints(const char* where);
  MaterialLaw* about_mesh_ = nullptr;
  Diffeomorphism* law_base_ = nullptr;
  std::unique_ptr<LawAtPoints> points_;
  // For EvaluateLaw() where the coefficients ask the law themselves.
  std::unique_ptr<LawAtPoints> read_points_;
  bool law_at_points_ = true;
  bool points_energy_ = false, points_tangent_ = true;
  bool points_must_succeed_ = true;
  int points_failed_ = 0;

  // The reference: its residual's gravity parts and the loads of the two
  // rows, true dofs. The loads are made again after SetTime().
  bool reference_ready_ = false;
  bool loads_ready_ = false;
  mfem::real_t time_ = 0.0;
  mfem::Vector reference_u_, reference_zeta_, load_zeta_, load_u_;

  // The profile fluids: the regions, their markers on the ball and on
  // the complement, the shifts, the masses, the potential on the
  // complement's mesh, and the reference's fluid terms.
  std::vector<ProfileRegion> fluids_;
  std::vector<mfem::Array<int>> fluid_ball_markers_, fluid_complement_markers_;
  mfem::Vector gamma_, masses_;
  mfem::Array<int> fluid_offsets_;
  // For each region, empty for a neutral one: the stratified region's
  // equation of state, layers, and the fluid as a profile at the state.
  std::vector<StratifiedRegion> fluid_stratified_;
  void SyncFluids();
  // The regions whose rotations are removed (AddRegionRotations()).
  std::vector<mfem::Array<int>> free_rotations_;
  std::vector<mfem::Array<int>> soft_regions_;
  // The applied potential (SetAppliedPotential()): the solid's and the
  // surface mass's terms of the residual and of the energy.
  const SpatialPotential* applied_ = nullptr;
  // The potential of the reference, whose first-order terms its stress
  // balances: the applied one, or with the rate an unknown the one at
  // the reference's rate.
  const SpatialPotential* applied_reference_ = nullptr;
  Diffeomorphism* base_map_ = nullptr;  // the equilibrium mapping; null: none
  void AppliedTerms(mfem::Vector& r_u, mfem::real_t* energy);
  // The thin ocean (SetOcean()).
  bool ocean_ = false, ocean_balance_ = true;
  mfem::Coefficient* ocean_depth_ = nullptr;
  mfem::Coefficient* ocean_gravity_ = nullptr;
  mfem::real_t rho_w_ = 0.0, gamma_w_ = 0.0, ocean_added_ = 0.0;
  mfem::real_t sea_residual_ = 0.0, ocean_mass_ = 0.0;
  mfem::Array<int> ocean_marker_;
  const mfem::IntegrationRule* ocean_rule_ = nullptr;
  mfem::Coefficient* ice_reference_ = nullptr;
  mfem::Coefficient* ice_ = nullptr;
  bool ocean_at_reference_ = false;
  std::unique_ptr<SubMeshDofInjection> ocean_injection_;
  std::unique_ptr<mfem::Coefficient> ocean_rise_;
  std::unique_ptr<mfem::Coefficient> ocean_column_, ocean_reference_column_,
      ocean_surface_mass_;
  void MakeOceanCoefficients();
  std::unique_ptr<mfem::FiniteElementSpace> fes_zeta_body_;
  std::unique_ptr<mfem::GridFunction> zeta_body_, zeta0_body_;
  std::unique_ptr<mfem::Coefficient> ocean_change_, ocean_weight_,
      ocean_energy_, ocean_function_, ocean_none_;
  mfem::real_t OceanIntegral(mfem::Coefficient& density);
  // The rate of rotation as an unknown (SetRotation()).
  TangentDefect tangent_defect_;
  void PartInertia(const mfem::Array<int>& marker, mfem::DenseMatrix& inverse,
                   mfem::Vector* momentum);
  void PartMarker(const mfem::Array<int>& solid_attributes,
                  mfem::Array<int>& marker, const char* where);
  // Rows of this problem's state, or an abort; and rows of nothing.
  void CheckRows(const StateRows& rows, const char* where) const;
  void NoRows(StateRows& rows) const;
  // The elastic terms' variation at the state, on the displacement's
  // true dofs: the tangent's elastic part on rows, or with a direction
  // its derivative along it.
  void ElasticVariation(const StateRows& on, const StateRows* direction,
                        bool law_by_differences, mfem::Vector& out);
  // The distance to move the state along a direction for differences.
  mfem::real_t StepAlong(const StateRows& direction, mfem::real_t step);
  // Rows as fields on the body's mesh, the complement's and the ball's.
  struct RowsOnMeshes;
  void Spread(const StateRows& rows, RowsOnMeshes& fields);
  // A potential on the ball, on the body's mesh and on the complement's
  // (spaces made at the first call).
  void EnsureParts();
  void PotentialOnParts(const mfem::GridFunction& on_ball,
                        mfem::GridFunction& on_body,
                        mfem::GridFunction& on_complement);
  std::unique_ptr<mfem::FiniteElementSpace> part_fes_zeta_body_,
      part_fes_zeta_complement_;
  std::unique_ptr<SubMeshDofInjection> part_inject_body_,
      part_inject_complement_;
  // Whether the fluids' terms and an applied potential's have their own
  // third variations here.
  bool FluidsHaveThirdVariation() const;
  // The neutral fluid regions' variation along one direction or two,
  // added to the rows; and that of the solid's mass and a surface
  // load's in an applied potential.
  void FluidVariation(const StateRows* const* rows,
                      const RowsOnMeshes* const* directions, int n,
                      StateRows& out);
  void AppliedVariation(const StateRows* const* rows,
                        const RowsOnMeshes* const* directions, int n,
                        StateRows& out);
  // The ice aground's rows: the residual's derivative along a change of
  // it, or with rows the tangent's on them.
  void IceRows(mfem::Coefficient& change, const StateRows* on, StateRows& out);
  void SurfaceMassRows(mfem::Coefficient& mass, const StateRows* on,
                       StateRows& out);
  // The ocean's term, on every row it has a part in.
  void OceanVariation(const StateRows* const* rows,
                      const RowsOnMeshes* const* directions, int n,
                      StateRows& out);
  // The rate's own terms, on the rate's rows and the centre's.
  void SpinVariation(const StateRows* const* rows, int n, StateRows& out);
  // The gravity energy's variation at the state along one direction or
  // two, added to the rows of the displacement and of the potential.
  void GravityVariation(const RowsOnMeshes* const* directions, int n,
                        StateRows& out);
  struct ExteriorHarmonics;
  std::unique_ptr<ExteriorHarmonics> exterior_;
  ExteriorHarmonics& Exterior();
  void ExteriorWeights(int l, int m, mfem::real_t reference_radius,
                       mfem::Vector& on_potential, mfem::Vector& on_rotation,
                       mfem::real_t& scale);
  bool spin_ = false;
  std::unique_ptr<CentrifugalSpatialPotential> spin_psi_, spin_reference_;
  mfem::Vector Omega_, spin_c0_, centre_, spin_cc0_;
  mfem::real_t spin_h_ = 0.0, spin_mass_ = 0.0, spin_tilt_ = 0.0;
  mfem::real_t reference_imbalance_ = 0.0;
  bool free_centre_ = false;
  void SpinMoments(mfem::Vector& S, bool with_load,
                   mfem::real_t* mass = nullptr,
                   mfem::DenseMatrix* inertia = nullptr);
  void ReferenceSpin();
  std::unique_ptr<mfem::FiniteElementSpace> fes_zeta_complement_;
  std::unique_ptr<mfem::GridFunction> zeta_complement_;
  std::unique_ptr<mfem::GridFunctionCoefficient> zeta0_c_;

  std::unique_ptr<LinearQuasiStaticReferentialSelfGravitatingProblem> tangent_;
  // The rigid motions' parts in the potential: whether the linear solves
  // project them, the last tangent's, and what making them cost.
  bool rigid_partners_ = false;
  std::vector<mfem::Vector> partners_kept_;
  int partner_iterations_ = 0;
  mfem::real_t partner_tol_ = 1e-11;
  int tangents_ = 0;
  std::vector<mfem::real_t> corrections_, steps_;
  bool at_floor_ = false;
};

}  // namespace Calidore
