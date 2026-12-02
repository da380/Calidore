/**
 * @file mappings.cpp
 * @brief Implementation of the mapping layer in mappings.hpp.
 */

#include "Calidore/mappings.hpp"

#include <algorithm>

namespace Calidore {

using namespace mfem;

real_t Diffeomorphism::Jacobian(ElementTransformation& T,
                                const IntegrationPoint& ip) {
  EvalGradient(F_, T, ip);
  return F_.Det();
}

void Diffeomorphism::MapNormal(const Vector& n, ElementTransformation& T,
                               const IntegrationPoint& ip, Vector& nu) {
  EvalGradient(F_, T, ip);
  adj_.SetSize(vdim);
  CalcAdjugate(F_, adj_);
  nu.SetSize(vdim);
  adj_.MultTranspose(n, nu);
}

namespace {

// Unit normal of a boundary element at the integration point (CalcOrtho
// of the Jacobian, normalised); false if degenerate. Aborts on non
// boundary-element transformations.
bool ReferenceUnitNormal(ElementTransformation& T, const IntegrationPoint& ip,
                         Vector& n) {
  MFEM_VERIFY(T.ElementType == ElementTransformation::BDR_ELEMENT,
              "mappings: Nanson coefficients are only defined on boundary "
              "elements.");
  T.SetIntPoint(&ip);
  n.SetSize(T.GetSpaceDim());
  CalcOrtho(T.Jacobian(), n);
  const real_t nrm = n.Norml2();
  if (nrm <= 0.0) {
    return false;
  }
  n /= nrm;
  return true;
}

}  // namespace

real_t NansonAreaCoefficient::Eval(ElementTransformation& T,
                                   const IntegrationPoint& ip) {
  if (!ReferenceUnitNormal(T, ip, n_)) {
    return 0.0;
  }
  xi_->MapNormal(n_, T, ip, nu_);
  return nu_.Norml2();
}

real_t MappedBoundaryNormalDotCoefficient::Eval(ElementTransformation& T,
                                                const IntegrationPoint& ip) {
  if (!ReferenceUnitNormal(T, ip, n_)) {
    return 0.0;
  }
  xi_->MapNormal(n_, T, ip, nu_);
  const real_t s = nu_.Norml2();
  if (s <= 0.0) {
    return 0.0;
  }
  V_->Eval(v_, T, ip);
  return (nu_ * v_) / s;
}

CallableDiffeomorphism::CallableDiffeomorphism(int dim, MapFunc xi,
                                               GradientFunc F)
    : Diffeomorphism(dim), xi_(std::move(xi)), grad_(std::move(F)), x_(dim) {}

void CallableDiffeomorphism::Eval(Vector& V, ElementTransformation& T,
                                  const IntegrationPoint& ip) {
  T.Transform(ip, x_);
  V.SetSize(vdim);
  xi_(x_, V);
}

void CallableDiffeomorphism::EvalGradient(DenseMatrix& F,
                                          ElementTransformation& T,
                                          const IntegrationPoint& ip) {
  T.Transform(ip, x_);
  F.SetSize(vdim);
  grad_(x_, F);
}

RadialDiffeomorphism::RadialDiffeomorphism(int dim, Coefficient& f,
                                           VectorCoefficient& grad_f)
    : Diffeomorphism(dim), f_(&f), grad_f_(&grad_f), x_(dim), g_(dim) {
  MFEM_VERIFY(grad_f.GetVDim() == dim, "RadialDiffeomorphism: grad_f vdim.");
}

RadialDiffeomorphism::RadialDiffeomorphism(
    int dim, std::function<mfem::real_t(mfem::real_t)> f,
    std::function<mfem::real_t(mfem::real_t)> df)
    : Diffeomorphism(dim), fr_(std::move(f)), dfr_(std::move(df)), x_(dim),
      g_(dim) {}

real_t RadialDiffeomorphism::Scalar(ElementTransformation& T,
                                    const IntegrationPoint& ip) {
  return f_ ? f_->Eval(T, ip) : fr_(x_.Norml2());
}

void RadialDiffeomorphism::Eval(Vector& V, ElementTransformation& T,
                                const IntegrationPoint& ip) {
  T.Transform(ip, x_);
  V.SetSize(vdim);
  V = x_;
  V *= Scalar(T, ip);
}

void RadialDiffeomorphism::EvalGradient(DenseMatrix& F,
                                        ElementTransformation& T,
                                        const IntegrationPoint& ip) {
  T.Transform(ip, x_);
  const real_t f = Scalar(T, ip);
  if (grad_f_) {
    grad_f_->Eval(g_, T, ip);
  } else {
    const real_t r = x_.Norml2();
    g_ = x_;
    g_ *= r > 0.0 ? dfr_(r) / r : 0.0;
  }
  F.SetSize(vdim);
  for (int i = 0; i < vdim; i++) {
    for (int A = 0; A < vdim; A++) {
      F(i, A) = x_(i) * g_(A);
    }
    F(i, i) += f;
  }
}

TaperedDiffeomorphism::TaperedDiffeomorphism(Diffeomorphism& xi,
                                             real_t r_inner, real_t r_outer)
    : Diffeomorphism(xi.GetVDim()),
      xi_(&xi),
      r0_(r_inner),
      r1_(r_outer),
      x_(vdim),
      y_(vdim) {
  MFEM_VERIFY(r_outer > r_inner && r_inner >= 0.0,
              "TaperedDiffeomorphism: need 0 <= r_inner < r_outer.");
}

void TaperedDiffeomorphism::Taper(real_t r, real_t& t, real_t& dt) const {
  if (r <= r0_) {
    t = 1.0;
    dt = 0.0;
    return;
  }
  if (r >= r1_) {
    t = 0.0;
    dt = 0.0;
    return;
  }
  const real_t w = r1_ - r0_;
  const real_t s = (r - r0_) / w;
  t = 1.0 - s * s * (3.0 - 2.0 * s);
  dt = -6.0 * s * (1.0 - s) / w;
}

void TaperedDiffeomorphism::Eval(Vector& V, ElementTransformation& T,
                                 const IntegrationPoint& ip) {
  T.Transform(ip, x_);
  const real_t r = x_.Norml2();
  if (r >= r1_) {
    V = x_;
    return;
  }
  xi_->Eval(V, T, ip);
  if (r <= r0_) {
    return;
  }
  real_t t, dt;
  Taper(r, t, dt);
  // V = x + t (xi - x)
  V -= x_;
  V *= t;
  V += x_;
}

void TaperedDiffeomorphism::EvalGradient(DenseMatrix& F,
                                         ElementTransformation& T,
                                         const IntegrationPoint& ip) {
  T.Transform(ip, x_);
  const real_t r = x_.Norml2();
  F.SetSize(vdim);
  if (r >= r1_) {
    F = 0.0;
    for (int i = 0; i < vdim; i++) {
      F(i, i) = 1.0;
    }
    return;
  }
  xi_->EvalGradient(F, T, ip);
  if (r <= r0_) {
    return;
  }
  real_t t, dt;
  Taper(r, t, dt);
  xi_->Eval(y_, T, ip);
  y_ -= x_;  // the displacement xi - x
  // F = I + t (F_xi - I) + (dt / r) (xi - x) (x)^T
  for (int i = 0; i < vdim; i++) {
    for (int A = 0; A < vdim; A++) {
      F(i, A) = t * F(i, A) + dt / r * y_(i) * x_(A);
    }
    F(i, i) += 1.0 - t;
  }
}

GridFunctionDiffeomorphism::GridFunctionDiffeomorphism(const mfem::GridFunction& h)
    : Diffeomorphism(h.VectorDim()), h_(&h), x_(h.VectorDim()) {
  MFEM_VERIFY(
      h.VectorDim() == h.FESpace()->GetMesh()->SpaceDimension(),
      "GridFunctionDiffeomorphism: the displacement must have vdim equal "
      "to the space dimension.");
}

GridFunctionDiffeomorphism::GridFunctionDiffeomorphism(
    std::unique_ptr<mfem::FiniteElementCollection> fec,
    std::unique_ptr<mfem::FiniteElementSpace> fes,
    std::unique_ptr<mfem::GridFunction> h)
    : Diffeomorphism(h->VectorDim()),
      owned_fec_(std::move(fec)),
      owned_fes_(std::move(fes)),
      owned_h_(std::move(h)),
      h_(owned_h_.get()),
      x_(vdim) {}

void GridFunctionDiffeomorphism::Eval(Vector& V, ElementTransformation& T,
                                      const IntegrationPoint& ip) {
  T.Transform(ip, x_);
  h_->GetVectorValue(T, ip, V);
  V += x_;
}

void GridFunctionDiffeomorphism::EvalGradient(DenseMatrix& F,
                                              ElementTransformation& T,
                                              const IntegrationPoint& ip) {
  if (T.ElementType == ElementTransformation::BDR_ELEMENT) {
    // The deformation gradient is a volume quantity: evaluate it on the
    // adjacent element at the image of the boundary point (the Nanson
    // coefficients evaluate maps on boundary elements; mfem's
    // GetVectorGradient needs a square Jacobian). The idiom is
    // GridFunction::GetVectorValue's boundary branch: boundary elements
    // and boundary faces may be oriented differently, so the point goes
    // through TransformBdrElementToFace.
    // The face route works for INTERNAL boundary elements too (an
    // interface carried as boundary elements, the house convention),
    // where GetBdrFaceTransformations would return null; the factor is
    // side-independent for a continuous map, so element 1 serves.
    Mesh* mesh = h_->FESpace()->GetMesh();
    int f, o;
    mesh->GetBdrElementFace(T.ElementNo, &f, &o);
    FaceElementTransformations* fet = mesh->GetFaceElementTransformations(f);
    MFEM_VERIFY(fet != nullptr,
                "GridFunctionDiffeomorphism: no face transformation for "
                "the boundary element.");
    const IntegrationPoint fip =
        Mesh::TransformBdrElementToFace(fet->GetGeometryType(), o, ip);
    fet->SetAllIntPoints(&fip);
    ElementTransformation& T1 = fet->GetElement1Transformation();
    EvalGradient(F, T1, T1.GetIntPoint());
    return;
  }
  // An integrand has set the point already: setting it again would
  // have the transformation make its Jacobian again.
  if (&T.GetIntPoint() != &ip) {
    T.SetIntPoint(&ip);
  }
  F.SetSize(vdim);
  const auto* fes = h_->FESpace();
  if (T.ElementNo != cached_element_ ||
      fes->GetSequence() != cached_sequence_) {
    cached_plain_ = fes->GetElementVDofs(T.ElementNo, vdofs_) == nullptr;
    cached_element_ = T.ElementNo;
    cached_sequence_ = fes->GetSequence();
  }
  if (!cached_plain_) {
    h_->GetVectorGradient(T, F);
  } else {
    const auto* fe = fes->GetFE(T.ElementNo);
    const auto& dshape = gradients_.At(*fe, ip);
    h_->GetSubVector(vdofs_, values_);
    const auto values = DenseMatrix(values_.GetData(), fe->GetDof(), vdim);
    reference_gradient_.SetSize(vdim, fe->GetDim());
    MultAtB(values, dshape, reference_gradient_);
    Mult(reference_gradient_, T.InverseJacobian(), F);
  }
  for (int i = 0; i < vdim; i++) {
    F(i, i) += 1.0;
  }
}

DisplacedDiffeomorphism::DisplacedDiffeomorphism(Diffeomorphism& base)
    : Diffeomorphism(base.GetVDim()), base_(&base) {}

void DisplacedDiffeomorphism::AddField(const mfem::GridFunction& u) {
  const mfem::Mesh* mesh = u.FESpace()->GetMesh();
  MFEM_VERIFY(u.VectorDim() == vdim,
              "DisplacedDiffeomorphism: the displacement must have the "
              "mapping's dimension.");
  for (const mfem::Mesh* held : meshes_) {
    MFEM_VERIFY(held != mesh,
                "DisplacedDiffeomorphism: a field of this mesh is held "
                "already.");
  }
  meshes_.push_back(mesh);
  fields_.push_back(std::make_unique<GridFunctionDiffeomorphism>(u));
}

GridFunctionDiffeomorphism& DisplacedDiffeomorphism::Field(
    ElementTransformation& T) {
  for (std::size_t i = 0; i < meshes_.size(); i++) {
    if (T.mesh == meshes_[i]) {
      return *fields_[i];
    }
  }
  MFEM_ABORT("DisplacedDiffeomorphism: evaluated on a mesh for which no "
             "displacement was given.");
}

void DisplacedDiffeomorphism::Eval(Vector& V, ElementTransformation& T,
                                   const IntegrationPoint& ip) {
  // The field's own mapping is x + u.
  Field(T).Eval(v_, T, ip);
  T.Transform(ip, x_);
  base_->Eval(V, T, ip);
  V += v_;
  V -= x_;
}

void DisplacedDiffeomorphism::EvalGradient(DenseMatrix& F,
                                           ElementTransformation& T,
                                           const IntegrationPoint& ip) {
  // The field's own gradient is 1 + grad u, on boundary elements too.
  Field(T).EvalGradient(F_, T, ip);
  base_->EvalGradient(F, T, ip);
  F += F_;
  for (int i = 0; i < vdim; i++) {
    F(i, i) -= 1.0;
  }
}

real_t TransformedFunctionCoefficient::Eval(ElementTransformation& T,
                                            const IntegrationPoint& ip) {
  xi_->Eval(y_, T, ip);
  return f_(y_);
}

void TransformedVectorFunctionCoefficient::Eval(Vector& V,
                                                ElementTransformation& T,
                                                const IntegrationPoint& ip) {
  xi_->Eval(y_, T, ip);
  V.SetSize(vdim);
  f_(y_, V);
}

void TransformedMatrixFunctionCoefficient::Eval(DenseMatrix& M,
                                                ElementTransformation& T,
                                                const IntegrationPoint& ip) {
  xi_->Eval(y_, T, ip);
  M.SetSize(height, width);
  f_(y_, M);
}

void PullbackStressCoefficient::Eval(DenseMatrix& M,
                                     ElementTransformation& T,
                                     const IntegrationPoint& ip) {
  xi_->EvalGradient(F_, T, ip);
  const auto J = F_.Det();
  F_.Invert();
  S_->Eval(Sq_, T, ip);
  const int d = height;
  tmp_.SetSize(d);
  M.SetSize(d);
  Mult(F_, Sq_, tmp_);
  MultABt(tmp_, F_, M);
  M *= J;
}

real_t JacobianCoefficient::Eval(ElementTransformation& T,
                                 const IntegrationPoint& ip) {
  return xi_->Jacobian(T, ip);
}

void PullbackDiffusionCoefficient::Eval(DenseMatrix& K,
                                        ElementTransformation& T,
                                        const IntegrationPoint& ip) {
  xi_->EvalGradient(F_, T, ip);
  const real_t J = F_.Det();
  F_.Invert();
  K.SetSize(F_.Height());
  MultABt(F_, F_, K);
  K *= J;
}

void PullbackGradientCoefficient::Eval(Vector& V, ElementTransformation& T,
                                       const IntegrationPoint& ip) {
  v_->Eval(w_, T, ip);
  xi_->EvalGradient(F_, T, ip);
  F_.Invert();
  V.SetSize(vdim);
  F_.MultTranspose(w_, V);
}

namespace {

// The interpolation space of a mesh's geometry: its nodal collection,
// order and ordering, or H1 order 1 for a mesh without nodes. Shared by
// the serial and parallel Interpolate.
std::unique_ptr<FiniteElementCollection> GeometricCollection(
    const Mesh& mesh, int& ordering) {
  const GridFunction* nodes = mesh.GetNodes();
  if (nodes) {
    ordering = nodes->FESpace()->GetOrdering();
    return std::unique_ptr<FiniteElementCollection>(
        FiniteElementCollection::New(nodes->FESpace()->FEColl()->Name()));
  }
  ordering = Ordering::byVDIM;
  return std::make_unique<H1_FECollection>(1, mesh.Dimension());
}

// h = interpolant of xi minus interpolant of the identity (the latter
// exact, the nodal space containing linears).
void SetDisplacement(GridFunction& h, Diffeomorphism& xi) {
  h.ProjectCoefficient(xi);
  GridFunction id(h.FESpace());
  VectorFunctionCoefficient identity(
      h.VectorDim(), [](const Vector& x, Vector& y) { y = x; });
  id.ProjectCoefficient(identity);
  h -= id;
}

}  // namespace

GridFunctionDiffeomorphism Interpolate(Diffeomorphism& xi, Mesh& mesh) {
  int ordering = Ordering::byVDIM;
  auto fec = GeometricCollection(mesh, ordering);
  auto fes = std::make_unique<FiniteElementSpace>(
      &mesh, fec.get(), mesh.SpaceDimension(), ordering);
  auto h = std::make_unique<GridFunction>(fes.get());
  SetDisplacement(*h, xi);
  return GridFunctionDiffeomorphism(std::move(fec), std::move(fes),
                                    std::move(h));
}

Mesh MappedMesh(const Mesh& mesh, Diffeomorphism& xi) {
  auto mapped = Mesh(mesh);
  if (mapped.GetNodes() == nullptr) {
    mapped.SetCurvature(1);
  }
  mapped.Transform(xi);
  return mapped;
}

real_t MaxIdentityDeviation(Diffeomorphism& xi, Mesh& mesh,
                            const Array<int>& bdr_marker) {
  const int sdim = mesh.SpaceDimension();
  Vector x(sdim), y(sdim);
  real_t dev = 0.0;
  for (int i = 0; i < mesh.GetNBE(); i++) {
    const int attr = mesh.GetBdrAttribute(i);
    if (bdr_marker[attr - 1] == 0) {
      continue;
    }
    ElementTransformation* T = mesh.GetBdrElementTransformation(i);
    const IntegrationRule& ir =
        IntRules.Get(T->GetGeometryType(), 2 * T->OrderJ() + 2);
    for (int q = 0; q < ir.GetNPoints(); q++) {
      const IntegrationPoint& ip = ir.IntPoint(q);
      T->Transform(ip, x);
      xi.Eval(y, *T, ip);
      y -= x;
      dev = std::max(dev, y.Norml2());
    }
  }
  return dev;
}

#ifdef MFEM_USE_MPI

GridFunctionDiffeomorphism Interpolate(Diffeomorphism& xi, ParMesh& mesh) {
  int ordering = Ordering::byVDIM;
  auto fec = GeometricCollection(mesh, ordering);
  auto fes = std::make_unique<ParFiniteElementSpace>(
      &mesh, fec.get(), mesh.SpaceDimension(), ordering);
  auto h = std::make_unique<ParGridFunction>(fes.get());
  SetDisplacement(*h, xi);
  return GridFunctionDiffeomorphism(std::move(fec), std::move(fes),
                                    std::move(h));
}

ParMesh MappedMesh(const ParMesh& mesh, Diffeomorphism& xi) {
  auto mapped = ParMesh(mesh);
  if (mapped.GetNodes() == nullptr) {
    mapped.SetCurvature(1);
  }
  mapped.Transform(xi);
  return mapped;
}

real_t MaxIdentityDeviation(Diffeomorphism& xi, ParMesh& mesh,
                            const Array<int>& bdr_marker) {
  const real_t local =
      MaxIdentityDeviation(xi, static_cast<Mesh&>(mesh), bdr_marker);
  real_t global;
  MPI_Allreduce(&local, &global, 1, MPITypeMap<real_t>::mpi_type, MPI_MAX,
                mesh.GetComm());
  return global;
}

#endif

}  // namespace Calidore
