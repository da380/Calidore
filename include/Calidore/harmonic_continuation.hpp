/**
 * @file harmonic_continuation.hpp
 * @brief The harmonic continuation of the solid's displacement over
 * everything that is not the solid: a continuation that assumes nothing
 * of the shape of the walls.
 *
 * The regions of the ball that have no displacement of their own (the
 * fluid regions, the buffer) take a continuation of the solid's
 * (referential_problem.hpp: NewRadialContinuation()). The radial rules
 * need walls that are spheres in the mesh's coordinates, and a region
 * that has one wall. The harmonic continuation needs neither: each
 * component of @f$\mathbf U = E\mathbf u@f$ solves Laplace's equation
 * in the complement with the solid's values on every wall and on the
 * surface, and zero on the outer sphere. A fluid shell between two
 * solids is continued from both its walls, and a wall with topography
 * built into the mesh is a wall like any other.
 *
 * @f$E@f$ is dense, an inverse of the complement's Laplacian, and is
 * not made as a matrix. HarmonicContinuation is the operator: its action
 * and its transpose's are each one solve with that Laplacian. That is
 * what the loads of the reference state need
 * (AssembleReferenceLoad(), which folds a few vectors by
 * @f$E^T@f$). The deformation problems, which take their continuation
 * as a matrix, do not yet take this one.
 */

#pragma once

#include <memory>

#include "mfem.hpp"

namespace Calidore {

/**
 * @brief The harmonic continuation @f$E@f$ as an operator from the true
 * dofs of the solid's displacement space to those of the complement's.
 * See the file's description. Serial or parallel by the spaces.
 */
class HarmonicContinuation : public mfem::Operator {
 public:
  /**
   * @param body_fes The displacement space on the (Par)SubMesh of the
   * solid.
   * @param complement_fes A displacement space of the same collection on
   * the (Par)SubMesh of everything else. Every boundary of that mesh
   * must be either shared with the solid or the outer boundary of the
   * ball, where the continuation is zero.
   * @param rel_tol The relative tolerance of the Laplace solves.
   *
   * Neither space is owned; both must outlive the operator.
   */
  HarmonicContinuation(mfem::FiniteElementSpace& body_fes,
                       mfem::FiniteElementSpace& complement_fes,
                       mfem::real_t rel_tol = 1e-12);
  ~HarmonicContinuation() override;

  /** @brief @f$\mathbf U = E\mathbf u@f$. */
  void Mult(const mfem::Vector& u, mfem::Vector& U) const override;
  /** @brief @f$E^T@f$ applied to a dual vector of the complement. */
  void MultTranspose(const mfem::Vector& w, mfem::Vector& y) const override;

  /** @brief Conjugate-gradient iterations of the last solve. */
  int LastIterations() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace Calidore
