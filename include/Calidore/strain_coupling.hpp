/**
 * @file strain_coupling.hpp
 * @brief The coupling of a vector field's strain to a symmetric tensor
 * field, applied with no matrix.
 */

#pragma once

#include "mfem.hpp"

namespace Calidore {

/**
 * @brief The form
 * @f$(u, m) \mapsto \int m : \varepsilon(u)@f$ between a vector H1 space
 * and a space of symmetric tensors (the internal variables of
 * ViscoelasticOperator: a nodal scalar space to the power of the
 * components, Ordering::byNODES, in the order of
 * SymmetricComponentOrder), as an operator with no matrix: Mult() takes
 * the vector's local vector to the tensor's, MultTranspose() the other
 * way.
 *
 * It is the matrix of DomainSymmetricMatrixStrainIntegrator or, with
 * @p tracefree (five components, the deviatoric strain), of
 * DomainTraceFreeSymmetricMatrixDeviatoricStrainIntegrator, on the same
 * integration rule, which is the default here too. The geometry is
 * evaluated once at the quadrature points, on the host; the form is
 * applied element by element by kernels of the library's own on the
 * configured mfem::Device, sum-factorised where both spaces have a
 * tensor basis (hexahedra) and dense in the element otherwise. 3-D, one
 * element geometry.
 *
 * The spaces are used at construction and afterwards: they must outlive
 * the operator.
 */
class StrainCouplingOperator : public mfem::Operator {
 public:
  StrainCouplingOperator(mfem::FiniteElementSpace& vector_fes,
                         mfem::FiniteElementSpace& tensor_fes, bool tracefree,
                         const mfem::IntegrationRule* ir = nullptr);

  /// The rule of the two integrators named above for these spaces.
  static const mfem::IntegrationRule& DefaultRule(
      mfem::FiniteElementSpace& vector_fes,
      mfem::FiniteElementSpace& tensor_fes);

  /// m = B u, on local vectors.
  void Mult(const mfem::Vector& u, mfem::Vector& m) const override;

  /// u = B^T m, on local vectors.
  void MultTranspose(const mfem::Vector& m, mfem::Vector& u) const override;

 private:
  const mfem::Operator* vector_restriction_ = nullptr;
  const mfem::Operator* tensor_restriction_ = nullptr;
  const mfem::DofToQuad* vector_maps_ = nullptr;
  const mfem::DofToQuad* tensor_maps_ = nullptr;
  mfem::Vector data_;
  bool tracefree_ = false;
  int ne_ = 0;
  mutable mfem::Vector vector_e_, tensor_e_;
};

}  // namespace Calidore
