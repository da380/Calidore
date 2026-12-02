#include "Calidore/strain_coupling.hpp"

#include "Calidore/detail/pa_kernels.hpp"

namespace Calidore {

using namespace mfem;

const IntegrationRule& StrainCouplingOperator::DefaultRule(
    FiniteElementSpace& vector_fes, FiniteElementSpace& tensor_fes) {
  const FiniteElement& vector_fe = *vector_fes.GetTypicalFE();
  const FiniteElement& tensor_fe = *tensor_fes.GetTypicalFE();
  ElementTransformation& T0 =
      *vector_fes.GetMesh()->GetTypicalElementTransformation();
  return IntRules.Get(vector_fe.GetGeomType(), vector_fe.GetOrder() +
                                                   tensor_fe.GetOrder() +
                                                   T0.OrderW() - 1);
}

StrainCouplingOperator::StrainCouplingOperator(FiniteElementSpace& vector_fes,
                                               FiniteElementSpace& tensor_fes,
                                               bool tracefree,
                                               const IntegrationRule* ir)
    : Operator(tensor_fes.GetVSize(), vector_fes.GetVSize()),
      tracefree_(tracefree) {
  Mesh& mesh = *vector_fes.GetMesh();
  MFEM_VERIFY(tensor_fes.GetMesh() == &mesh,
              "StrainCouplingOperator: the two spaces are on one mesh.");
  MFEM_VERIFY(mesh.Dimension() == 3 && mesh.SpaceDimension() == 3 &&
                  vector_fes.GetVDim() == 3 &&
                  tensor_fes.GetVDim() == (tracefree ? 5 : 6),
              "StrainCouplingOperator: a vector space and a space of "
              "symmetric tensors in 3-D.");
  Array<Geometry::Type> geoms;
  mesh.GetGeometries(3, geoms);
  MFEM_VERIFY(geoms.Size() <= 1,
              "StrainCouplingOperator: a mesh of one element geometry.");
  ne_ = mesh.GetNE();
  if (ne_ == 0) {
    return;
  }
  const FiniteElement& vector_fe = *vector_fes.GetTypicalFE();
  const FiniteElement& tensor_fe = *tensor_fes.GetTypicalFE();
  if (ir == nullptr) {
    ir = &DefaultRule(vector_fes, tensor_fes);
  }
  const bool tensor = UsesTensorBasis(vector_fes) && UsesTensorBasis(tensor_fes);
  const DofToQuad::Mode mode = tensor ? DofToQuad::TENSOR : DofToQuad::FULL;
  vector_maps_ = &vector_fe.GetDofToQuad(*ir, mode);
  tensor_maps_ = &tensor_fe.GetDofToQuad(*ir, mode);
  const ElementDofOrdering ordering = tensor ? ElementDofOrdering::LEXICOGRAPHIC
                                             : ElementDofOrdering::NATIVE;
  vector_restriction_ = vector_fes.GetElementRestriction(ordering);
  tensor_restriction_ = tensor_fes.GetElementRestriction(ordering);
  MFEM_VERIFY(vector_restriction_ && tensor_restriction_,
              "StrainCouplingOperator: no element restriction.");
  vector_e_.SetSize(vector_restriction_->Height());
  tensor_e_.SetSize(tensor_restriction_->Height());
  vector_e_.UseDevice(true);
  tensor_e_.UseDevice(true);

  const int nq = ir->GetNPoints();
  const int n = detail::pa::kCouplingDataSize;
  data_.SetSize(n * nq * ne_);
  data_.UseDevice(true);
  real_t* d = data_.HostWrite();
  for (int e = 0; e < ne_; e++) {
    ElementTransformation& T = *mesh.GetElementTransformation(e);
    for (int q = 0; q < nq; q++) {
      const IntegrationPoint& ip = ir->IntPoint(q);
      T.SetIntPoint(&ip);
      const DenseMatrix& Jinv = T.InverseJacobian();
      const real_t w = ip.weight * T.Weight();
      real_t* p = d + static_cast<std::size_t>(n) *
                          (q + static_cast<std::size_t>(nq) * e);
      for (int a = 0; a < 3; a++) {
        for (int j = 0; j < 3; j++) {
          p[3 * a + j] = w * Jinv(a, j);
        }
      }
    }
  }
}

void StrainCouplingOperator::Mult(const Vector& u, Vector& m) const {
  if (ne_ == 0) {
    m = 0.0;
    return;
  }
  vector_restriction_->Mult(u, vector_e_);
  tensor_e_ = 0.0;
  detail::pa::ApplyStrainCoupling(false, tracefree_, ne_, *tensor_maps_,
                                  *vector_maps_, data_, vector_e_, tensor_e_);
  tensor_restriction_->MultTranspose(tensor_e_, m);
}

void StrainCouplingOperator::MultTranspose(const Vector& m, Vector& u) const {
  if (ne_ == 0) {
    u = 0.0;
    return;
  }
  tensor_restriction_->Mult(m, tensor_e_);
  vector_e_ = 0.0;
  detail::pa::ApplyStrainCoupling(true, tracefree_, ne_, *tensor_maps_,
                                  *vector_maps_, data_, tensor_e_, vector_e_);
  vector_restriction_->MultTranspose(vector_e_, u);
}

}  // namespace Calidore
