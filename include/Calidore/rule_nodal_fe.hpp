/**
 * @file rule_nodal_fe.hpp
 * @brief A discontinuous nodal element whose nodes are the points of a
 * quadrature rule, and its collection.
 */

#pragma once

#include <memory>
#include <string>

#include "mfem.hpp"

namespace Calidore {

/**
 * @brief A scalar nodal element on a reference element whose nodes are
 * the points of a given quadrature rule, in the rule's order: shape
 * function @f$i@f$ is one at point @f$i@f$ and zero at the others.
 *
 * The functions are polynomials of the lowest degree @f$k@f$ at which
 * the conditions can be met: with as many points as @f$P_k@f$ (or
 * @f$Q_k@f$) has dimensions and the points unisolvent, the Lagrange
 * basis of that space on the points; with fewer, the functions of least
 * coefficient norm in the orthonormal basis of the space. Fields of the
 * element are in effect values at the rule's points; what the functions
 * do between the points matters only to output and to anything that
 * reads such a field off the rule.
 *
 * This is what lets a field be held at the quadrature points of a
 * simplex through the interfaces of a finite element space (on
 * quadrilaterals and hexahedra the Gauss-Legendre L2 element already is
 * the element of the Gauss rule).
 */
class RuleNodalElement : public mfem::NodalFiniteElement {
 public:
  RuleNodalElement(mfem::Geometry::Type geometry,
                   const mfem::IntegrationRule& rule);

  void CalcShape(const mfem::IntegrationPoint& ip,
                 mfem::Vector& shape) const override;
  void CalcDShape(const mfem::IntegrationPoint& ip,
                  mfem::DenseMatrix& dshape) const override;

 private:
  static int LowestDegree(mfem::Geometry::Type geometry, int points);

  std::unique_ptr<mfem::L2_FECollection> basis_fec_;
  const mfem::FiniteElement* basis_ = nullptr;  // of basis_fec_
  mfem::DenseMatrix coefficients_;              // points x basis functions
  mutable mfem::Vector basis_shape_;
  mutable mfem::DenseMatrix basis_dshape_;
};

/**
 * @brief The collection of RuleNodalElement on one element geometry:
 * discontinuous, every degree of freedom interior to the element, the
 * degrees of freedom of an element in the order of the rule's points.
 *
 * The rule must outlive nothing: its points are copied. A field of the
 * collection cannot be read back from a file by name (the collection is
 * not one of mfem's).
 */
class RuleNodalCollection : public mfem::FiniteElementCollection {
 public:
  RuleNodalCollection(mfem::Geometry::Type geometry,
                      const mfem::IntegrationRule& rule);

  const mfem::FiniteElement* FiniteElementForGeometry(
      mfem::Geometry::Type geometry) const override;
  int DofForGeometry(mfem::Geometry::Type geometry) const override;
  const int* DofOrderForOrientation(mfem::Geometry::Type geometry,
                                    int orientation) const override;
  const char* Name() const override { return name_.c_str(); }
  int GetContType() const override { return DISCONTINUOUS; }

 private:
  mfem::Geometry::Type geometry_;
  std::unique_ptr<RuleNodalElement> element_;
  std::string name_;
};

}  // namespace Calidore
