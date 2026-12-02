/**
 * @file cvodes_adjoint.hpp
 * @brief The continuous adjoint of the viscoelastic evolution through
 * SUNDIALS' CVODES (mfem's CVODESSolver): the forward run and the dual's
 * run each by an adaptive multistep solver with its own steps and its own
 * error control, the kernels as the dual run's quadrature. Present only
 * where mfem is built with SUNDIALS (MFEM_USE_SUNDIALS).
 *
 * What it is for. The discrete adjoints (discrete_adjoint.hpp) give the
 * exact gradient of the objective of one scheme at one set of steps. This
 * gives the gradient of the objective of the evolution in time itself, on
 * the same discretisation in space, to the solvers' tolerances; the
 * difference between the two is the forward scheme's error in time, in the
 * gradient, and their costs can be set side by side.
 */
#pragma once
#include "mfem.hpp"

#ifdef MFEM_USE_SUNDIALS

#include <memory>

#include "Calidore/adjoint.hpp"
#include "Calidore/discrete_adjoint.hpp"
#include "Calidore/viscoelastic.hpp"

namespace Calidore {

/**
 * @brief The driver. The system is @f$\dot m_k = (d(u) - m_k)/\tau_k@f$
 * with @f$K_U u = f(t) + \sum_k B^T C_k m_k@f$, from rest at @f$t = 0@f$;
 * the objective is that of an AdjointForce on the displacement rows:
 * point observations at the end time and terms continuous in time,
 * @f$J = g_T \cdot u(T) + \int_0^T g(t) \cdot u\,dt@f$.
 *
 * CVODES integrates the state forward, keeping checkpoints; then the dual
 * @f$\dot{\bar y} = -J_m^T \bar y - C B K_U^{-1} g(t)@f$ backward from
 * @f$\bar y(T) = C B K_U^{-1} g_T@f$, the forward state interpolated
 * between its checkpoints, with the kernels
 * (DiscreteAdjointSolver::KernelRate()) as quadrature variables under the
 * same error control. A right-hand side costs one solve with the
 * unrelaxed operator, forward or dual; a Newton correction one solve with
 * the effective operator of the solver's current @f$\gamma@f$ (the
 * backward Euler stage and its transpose,
 * ViscoelasticOperator::ImplicitSolve() on the zero-load twin and
 * DiscreteAdjointOperator::ImplicitSolveTranspose()). The kernels'
 * quadrature needs the forward displacement at the dual's times: one more
 * forward solve a right-hand side.
 *
 * Linear isotropic rheologies, whole-mesh branches, as the discrete
 * adjoint; no potential or border terms in the force.
 */
class CvodesAdjoint {
 public:
  struct Options {
    mfem::real_t rel_tol = 1e-8;  ///< the state's
    mfem::real_t abs_tol = 1e-12;
    mfem::real_t rel_tol_dual = 1e-8;  ///< the dual's
    mfem::real_t abs_tol_dual = 1e-12;
    mfem::real_t rel_tol_kernel = 1e-8;  ///< the kernels' quadrature
    mfem::real_t abs_tol_kernel = 1e-14;
    /// The forward steps CVODES' record holds (two states a step, made
    /// before the run). The run must fit: see Run().
    int checkpoint_steps = 1000;
    int max_steps = 100000;
    bool hermite = true;  ///< cubic Hermite interpolation; else polynomial
  };

  /** @brief The numbers of solves of a run. */
  struct Counts {
    long forward_rate = 0;    ///< unrelaxed, the state's right-hand side
    long forward_newton = 0;  ///< effective, the state's corrections
    long forward_steps = 0;
    long dual_rate = 0;     ///< unrelaxed, the dual's right-hand side
    long dual_newton = 0;   ///< effective, the dual's corrections
    long dual_forward = 0;  ///< unrelaxed forward solves for the kernels
  };

  /**
   * @param forward The forward operator (its problem loaded).
   * @param kernels The kernels' assembly on a zero-load twin
   * (DiscreteAdjointSolver's constructor for that), its kernels
   * registered; the twin also serves the Newton corrections of both runs.
   */
  CvodesAdjoint(ViscoelasticOperator& forward, DiscreteAdjointSolver& kernels,
                const Options& options);
  ~CvodesAdjoint();

  /** @brief The forward run alone, from rest to @p t_end; @p m the state
   * there, the forward problem's displacement that of @p m. */
  bool Forward(mfem::real_t t_end, mfem::Vector& m);

  /** @brief The forward run to @p t_end and the dual's back; the kernels
   * of @p force are then @p kernels' (Dual(), Pair()). The forward run is
   * kept whole, Options::checkpoint_steps bounding its steps: CVODES'
   * checkpoints are not used, because it has a later interval's record by
   * running the state again from the checkpoint and relies on the second
   * run repeating the first step for step, which right-hand sides solved
   * by iteration do not promise. */
  bool Run(mfem::real_t t_end, const AdjointForce& force);

  const Counts& Solves() const { return counts_; }

 private:
  class System;
  ViscoelasticOperator& forward_;
  DiscreteAdjointSolver& kernels_;
  Options options_;
  Counts counts_;
};

}  // namespace Calidore

#endif  // MFEM_USE_SUNDIALS
