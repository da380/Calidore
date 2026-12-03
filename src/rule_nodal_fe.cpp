#include "Calidore/rule_nodal_fe.hpp"

namespace Calidore {

using namespace mfem;

namespace {

int Dimension(Geometry::Type geometry) { return Geometry::Dimension[geometry]; }

// The number of functions of the L2 element of a degree on a geometry.
int BasisSize(Geometry::Type geometry, int degree) {
  L2_FECollection fec(degree, Dimension(geometry));
  return fec.FiniteElementForGeometry(geometry)->GetDof();
}

}  // namespace

int RuleNodalElement::LowestDegree(Geometry::Type geometry, int points) {
  int degree = 0;
  while (BasisSize(geometry, degree) < points) {
    degree++;
  }
  return degree;
}

RuleNodalElement::RuleNodalElement(Geometry::Type geometry,
                                   const IntegrationRule& rule)
    : NodalFiniteElement(Dimension(geometry), geometry, rule.GetNPoints(),
                         LowestDegree(geometry, rule.GetNPoints()),
                         FunctionSpace::Pk) {
  const int n = rule.GetNPoints();
  for (int i = 0; i < n; i++) {
    Nodes.IntPoint(i) = rule.IntPoint(i);
  }
  // The functions are sum_j C_ij p_j with p the basis of the L2 element
  // of the degree; C V^T = I for V_ij = p_j(x_i), and of the solutions
  // the one of least norm, C = (V V^T)^{-1} V. Should the points fail to
  // be independent on the space, the next degree is tried.
  for (int degree = order;; degree++) {
    MFEM_VERIFY(degree <= order + 4,
                "RuleNodalElement: the rule's points are not independent "
                "on polynomials of any reasonable degree.");
    basis_fec_ = std::make_unique<L2_FECollection>(degree, dim,
                                                   BasisType::GaussLegendre);
    basis_ = basis_fec_->FiniteElementForGeometry(geometry);
    const int m = basis_->GetDof();
    DenseMatrix V(n, m);
    Vector row(m);
    for (int i = 0; i < n; i++) {
      basis_->CalcShape(rule.IntPoint(i), row);
      V.SetRow(i, row);
    }
    DenseMatrix G(n);
    MultAAt(V, G);
    DenseMatrix Ginv(n);
    {
      DenseMatrixInverse inverse(G);
      inverse.GetInverseMatrix(Ginv);
    }
    coefficients_.SetSize(n, m);
    Mult(Ginv, V, coefficients_);
    // The test: the functions at the points are the identity.
    DenseMatrix check(n);
    MultABt(coefficients_, V, check);
    real_t worst = 0.0;
    for (int i = 0; i < n; i++) {
      for (int j = 0; j < n; j++) {
        worst = std::max(worst,
                         std::abs(check(i, j) - (i == j ? 1.0 : 0.0)));
      }
    }
    if (std::isfinite(worst) && worst < 1e-10) {
      order = degree;
      basis_shape_.SetSize(m);
      basis_dshape_.SetSize(m, dim);
      break;
    }
  }
}

void RuleNodalElement::CalcShape(const IntegrationPoint& ip,
                                 Vector& shape) const {
  basis_->CalcShape(ip, basis_shape_);
  coefficients_.Mult(basis_shape_, shape);
}

void RuleNodalElement::CalcDShape(const IntegrationPoint& ip,
                                  DenseMatrix& dshape) const {
  basis_->CalcDShape(ip, basis_dshape_);
  Mult(coefficients_, basis_dshape_, dshape);
}

RuleNodalCollection::RuleNodalCollection(Geometry::Type geometry,
                                         const IntegrationRule& rule)
    : FiniteElementCollection(RuleNodalElement(geometry, rule).GetOrder()),
      geometry_(geometry),
      element_(std::make_unique<RuleNodalElement>(geometry, rule)),
      name_("RuleNodal_" + std::string(Geometry::Name[geometry]) + "_" +
            std::to_string(rule.GetNPoints())) {}

const FiniteElement* RuleNodalCollection::FiniteElementForGeometry(
    Geometry::Type geometry) const {
  return geometry == geometry_ ? element_.get() : nullptr;
}

int RuleNodalCollection::DofForGeometry(Geometry::Type geometry) const {
  return geometry == geometry_ ? element_->GetDof() : 0;
}

const int* RuleNodalCollection::DofOrderForOrientation(
    Geometry::Type /*geometry*/, int /*orientation*/) const {
  return nullptr;
}

}  // namespace Calidore
