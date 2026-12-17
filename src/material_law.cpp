/**
 * @file material_law.cpp
 * @brief Implementation of material_law.hpp.
 */

#include "Calidore/material_law.hpp"

#include <algorithm>

namespace Calidore {

using namespace mfem;

void GreenStrain(const DenseMatrix& F, Vector& e) {
  const auto dim = F.Width();
  e.SetSize(SymmetricTensorBasis::Size(dim));
  for (auto j = 0; j < dim; j++) {
    for (auto k = 0; k <= j; k++) {
      auto c = real_t{0};
      for (auto i = 0; i < dim; i++) {
        c += F(i, j) * F(i, k);
      }
      const auto value = 0.5 * (c - (j == k ? 1.0 : 0.0));
      e[SymmetricTensorBasis::Index(dim, j, k)] =
          SymmetricTensorBasis::Scale(j, k) * value;
    }
  }
}

void MandelToMatrix(int dim, const Vector& s, DenseMatrix& S) {
  S.SetSize(dim);
  for (auto j = 0; j < dim; j++) {
    for (auto k = 0; k <= j; k++) {
      const auto value = s[SymmetricTensorBasis::Index(dim, j, k)] /
                         SymmetricTensorBasis::Scale(j, k);
      S(j, k) = value;
      S(k, j) = value;
    }
  }
}

void MatrixToMandel(const DenseMatrix& S, Vector& s) {
  const auto dim = S.Width();
  s.SetSize(SymmetricTensorBasis::Size(dim));
  for (auto j = 0; j < dim; j++) {
    for (auto k = 0; k <= j; k++) {
      s[SymmetricTensorBasis::Index(dim, j, k)] =
          SymmetricTensorBasis::Scale(j, k) * 0.5 * (S(j, k) + S(k, j));
    }
  }
}

namespace detail {

QuadratureSpace& PointsOf(const QuadratureFunction& field) {
  const auto* space = dynamic_cast<const QuadratureSpace*>(field.GetSpace());
  MFEM_VERIFY(space,
              "A law's fields at points are on a QuadratureSpace of "
              "the mesh's elements.");
  // (A field holds its space without const; nothing here changes it.)
  return const_cast<QuadratureSpace&>(*space);
}

void PutOnPoints(QuadratureFunction& field, QuadratureSpace& space,
                 int components) {
  if (field.GetSpace() != &space || field.GetVDim() != components) {
    field.SetSpace(&space, components);
  }
}

}  // namespace detail

int MaterialLaw::EvaluateAtPoints(const QuadratureFunction& strain,
                                  QuadratureFunction* energy,
                                  QuadratureFunction* stress,
                                  QuadratureFunction* tangent) {
  auto& space = detail::PointsOf(strain);
  MFEM_VERIFY(strain.GetVDim() == size_,
              "MaterialLaw::EvaluateAtPoints: the strain has a Mandel vector "
              "at each point.");
  if (energy) {
    detail::PutOnPoints(*energy, space, 1);
  }
  if (stress) {
    detail::PutOnPoints(*stress, space, size_);
  }
  if (tangent) {
    detail::PutOnPoints(*tangent, space, size_ * size_);
  }
  auto* mesh = space.GetMesh();
  auto e = Vector(), S = Vector();
  auto D = DenseMatrix();
  auto point = 0;
  for (auto element = 0; element < mesh->GetNE(); element++) {
    auto* T = mesh->GetElementTransformation(element);
    const auto& rule = space.GetIntRule(element);
    for (auto q = 0; q < rule.GetNPoints(); q++, point++) {
      const auto& ip = rule.IntPoint(q);
      T->SetIntPoint(&ip);
      strain.GetValues(element, q, e);
      const auto W =
          Evaluate(*T, ip, e, stress ? &S : nullptr, tangent ? &D : nullptr);
      if (energy) {
        (*energy)[point] = W;
      }
      if (stress) {
        std::copy(S.GetData(), S.GetData() + size_,
                  stress->GetData() + point * size_);
      }
      if (tangent) {
        std::copy(D.GetData(), D.GetData() + size_ * size_,
                  tangent->GetData() + point * size_ * size_);
      }
    }
  }
  return 0;
}

void MaterialLaw::TangentDerivative(ElementTransformation& T,
                                    const IntegrationPoint& ip, const Vector& e,
                                    const Vector& direction,
                                    DenseMatrix& derivative) {
  derivative.SetSize(size_);
  derivative = 0.0;
  const auto along = direction.Norml2();
  if (!(along > 0.0)) {
    return;
  }
  // The strain moved either way along the unit direction.
  const auto h = 1e-5 * (1.0 + e.Norml2());
  auto moved = Vector(size_);
  auto minus = DenseMatrix();
  moved = e;
  moved.Add(h / along, direction);
  T.SetIntPoint(&ip);
  Evaluate(T, ip, moved, nullptr, &derivative);
  moved = e;
  moved.Add(-h / along, direction);
  T.SetIntPoint(&ip);
  Evaluate(T, ip, moved, nullptr, &minus);
  derivative -= minus;
  derivative *= 0.5 * along / h;
}

QuadraticMaterialLaw::QuadraticMaterialLaw(int dim, MatrixCoefficient& Xi,
                                           MatrixCoefficient* T0)
    : MaterialLaw(dim), Xi_(&Xi), T0_(T0) {
  MFEM_VERIFY(Xi.GetHeight() == StrainSize() && Xi.GetWidth() == StrainSize(),
              "QuadraticMaterialLaw: the elastic tensor must be n_s x n_s "
              "with n_s = d(d+1)/2.");
  MFEM_VERIFY(!T0 || (T0->GetHeight() == dim && T0->GetWidth() == dim),
              "QuadraticMaterialLaw: the equilibrium stress must be d x d.");
}

real_t QuadraticMaterialLaw::Evaluate(ElementTransformation& T,
                                      const IntegrationPoint& ip,
                                      const Vector& e, Vector* S,
                                      DenseMatrix* tangent) {
  Xi_->Eval(Xi_q_, T, ip);
  s_.SetSize(StrainSize());
  Xi_q_.Mult(e, s_);
  auto energy = 0.5 * (s_ * e);
  if (T0_) {
    T0_->Eval(T0_q_, T, ip);
    MatrixToMandel(T0_q_, t0_);
    energy += t0_ * e;
    s_ += t0_;
  }
  if (S) {
    *S = s_;
  }
  if (tangent) {
    *tangent = Xi_q_;
  }
  return energy;
}

void QuadraticMaterialLaw::TangentDerivative(ElementTransformation&,
                                             const IntegrationPoint&,
                                             const Vector&, const Vector&,
                                             DenseMatrix& derivative) {
  derivative.SetSize(StrainSize());
  derivative = 0.0;
}

ThirdOrderIsotropicLaw::ThirdOrderIsotropicLaw(MaterialLaw& base,
                                               Coefficient& nu1,
                                               Coefficient& nu2,
                                               Coefficient& nu3)
    : MaterialLaw(base.SpaceDim()), base_(&base), nu_{&nu1, &nu2, &nu3} {}

real_t ThirdOrderIsotropicLaw::Evaluate(ElementTransformation& T,
                                        const IntegrationPoint& ip,
                                        const Vector& e, Vector* S,
                                        DenseMatrix* tangent) {
  const auto dim = SpaceDim();
  auto energy = base_->Evaluate(T, ip, e, S, tangent);
  const auto nu1 = nu_[0]->Eval(T, ip), nu2 = nu_[1]->Eval(T, ip),
             nu3 = nu_[2]->Eval(T, ip);
  MandelToMatrix(dim, e, E_);
  E2_.SetSize(dim);
  mfem::Mult(E_, E_, E2_);
  const auto j1 = E_.Trace(), j2 = E2_.Trace();
  auto j3 = real_t{0};
  for (auto i = 0; i < dim; i++) {
    for (auto j = 0; j < dim; j++) {
      j3 += E2_(i, j) * E_(j, i);
    }
  }
  energy += nu1 * j1 * j1 * j1 / 6.0 + nu2 * j1 * j2 + 4.0 * nu3 * j3 / 3.0;
  if (S) {
    // nu1 j1^2 / 2 + nu2 (j2 1 + 2 j1 E) + 4 nu3 E^2
    D_.SetSize(dim);
    D_ = 0.0;
    D_.Add(2.0 * nu2 * j1, E_);
    D_.Add(4.0 * nu3, E2_);
    for (auto i = 0; i < dim; i++) {
      D_(i, i) += 0.5 * nu1 * j1 * j1 + nu2 * j2;
    }
    MatrixToMandel(D_, column_);
    *S += column_;
  }
  if (tangent) {
    AddTangent(nu1, nu2, nu3, e, *tangent);
  }
  return energy;
}

void ThirdOrderIsotropicLaw::AddTangent(real_t nu1, real_t nu2, real_t nu3,
                                        const Vector& e, DenseMatrix& tangent) {
  // On a symmetric H: nu1 j1 tr(H) 1
  //   + nu2 (2 tr(E H) 1 + 2 tr(H) E + 2 j1 H) + 4 nu3 (E H + H E),
  // column by column on the Mandel basis. It is linear in E.
  const auto dim = SpaceDim();
  const auto size = StrainSize();
  MandelToMatrix(dim, e, E_);
  const auto j1 = E_.Trace();
  unit_.SetSize(size);
  D_.SetSize(dim);
  for (auto a = 0; a < size; a++) {
    unit_ = 0.0;
    unit_[a] = 1.0;
    MandelToMatrix(dim, unit_, H_);
    const auto trH = H_.Trace();
    auto trEH = real_t{0};
    for (auto i = 0; i < dim; i++) {
      for (auto j = 0; j < dim; j++) {
        trEH += E_(i, j) * H_(j, i);
      }
    }
    mfem::Mult(E_, H_, D_);
    D_.Symmetrize();
    D_ *= 8.0 * nu3;
    D_.Add(2.0 * nu2 * trH, E_);
    D_.Add(2.0 * nu2 * j1, H_);
    for (auto i = 0; i < dim; i++) {
      D_(i, i) += nu1 * j1 * trH + 2.0 * nu2 * trEH;
    }
    MatrixToMandel(D_, column_);
    for (auto b = 0; b < size; b++) {
      tangent(b, a) += column_[b];
    }
  }
}

void ThirdOrderIsotropicLaw::TangentDerivative(ElementTransformation& T,
                                               const IntegrationPoint& ip,
                                               const Vector& e,
                                               const Vector& direction,
                                               DenseMatrix& derivative) {
  derivative.SetSize(StrainSize());
  derivative = 0.0;
  if (base_->TangentDependsOnStrain()) {
    base_->TangentDerivative(T, ip, e, direction, derivative);
  }
  T.SetIntPoint(&ip);
  const auto nu1 = nu_[0]->Eval(T, ip), nu2 = nu_[1]->Eval(T, ip),
             nu3 = nu_[2]->Eval(T, ip);
  AddTangent(nu1, nu2, nu3, direction, derivative);
}

MappedMaterialLaw::MappedMaterialLaw(MaterialLaw& law,
                                     Diffeomorphism& equilibrium)
    : MaterialLaw(law.SpaceDim()), law_(&law), equilibrium_(&equilibrium) {}

MaterialLaw& MappedMaterialLaw::ReferenceLaw() {
  auto& inner = law_->ReferenceLaw();
  if (&inner == law_) {
    return *this;
  }
  if (!reference_ || reference_of_ != &inner) {
    reference_ = std::make_unique<MappedMaterialLaw>(inner, *equilibrium_);
    reference_of_ = &inner;
  }
  return *reference_;
}

real_t MappedMaterialLaw::Congruence(ElementTransformation& T,
                                     const IntegrationPoint& ip) {
  const auto dim = SpaceDim();
  equilibrium_->EvalGradient(G_, T, ip);
  const auto J = G_.Det();
  G_.Invert();  // G = F_e^{-1}
  // E = G^T E^ G + (G^T G - 1) / 2, in Mandel form Q e^ + e0.
  SymmetricTensorBasis::CongruenceMatrix(dim, G_, Q_, s1_, s2_, s3_);
  GtG_.SetSize(dim);
  MultAtB(G_, G_, GtG_);
  for (auto i = 0; i < dim; i++) {
    GtG_(i, i) -= 1.0;
  }
  GtG_ *= 0.5;
  MatrixToMandel(GtG_, e0_);
  return J;
}

real_t MappedMaterialLaw::Evaluate(ElementTransformation& T,
                                   const IntegrationPoint& ip, const Vector& e,
                                   Vector* S, DenseMatrix* tangent) {
  const auto size = StrainSize();
  const auto J = Congruence(T, ip);
  e_.SetSize(size);
  Q_.Mult(e, e_);
  e_ += e0_;
  const auto energy =
      law_->Evaluate(T, ip, e_, S ? &s_ : nullptr, tangent ? &D_ : nullptr);
  if (S) {
    S->SetSize(size);
    Q_.MultTranspose(s_, *S);
    *S *= J;
  }
  if (tangent) {
    QtD_.SetSize(size);
    MultAtB(Q_, D_, QtD_);
    tangent->SetSize(size);
    Mult(QtD_, Q_, *tangent);
    *tangent *= J;
  }
  return J * energy;
}

void MappedMaterialLaw::TangentDerivative(ElementTransformation& T,
                                          const IntegrationPoint& ip,
                                          const Vector& e,
                                          const Vector& direction,
                                          DenseMatrix& derivative) {
  // C^ = J Q^T C(Q e^ + e0) Q, so along d^ it is J Q^T C'[Q d^] Q.
  const auto size = StrainSize();
  const auto J = Congruence(T, ip);
  e_.SetSize(size);
  Q_.Mult(e, e_);
  e_ += e0_;
  d_.SetSize(size);
  Q_.Mult(direction, d_);
  T.SetIntPoint(&ip);
  law_->TangentDerivative(T, ip, e_, d_, D_);
  QtD_.SetSize(size);
  MultAtB(Q_, D_, QtD_);
  derivative.SetSize(size);
  Mult(QtD_, Q_, derivative);
  derivative *= J;
}

int MappedMaterialLaw::EvaluateAtPoints(const QuadratureFunction& strain,
                                        QuadratureFunction* energy,
                                        QuadratureFunction* stress,
                                        QuadratureFunction* tangent) {
  const auto size = StrainSize();
  auto& space = detail::PointsOf(strain);
  MFEM_VERIFY(strain.GetVDim() == size,
              "MappedMaterialLaw::EvaluateAtPoints: the strain has a Mandel "
              "vector at each point.");
  auto* mesh = space.GetMesh();
  const auto points = space.GetSize();
  // The strains from equilibrium, with each point's congruence kept.
  detail::PutOnPoints(inner_strain_, space, size);
  congruences_.SetSize(points * size * size);
  jacobians_.SetSize(points);
  auto e = Vector(), inner = Vector();
  auto point = 0;
  for (auto element = 0; element < mesh->GetNE(); element++) {
    auto* T = mesh->GetElementTransformation(element);
    const auto& rule = space.GetIntRule(element);
    for (auto q = 0; q < rule.GetNPoints(); q++, point++) {
      const auto& ip = rule.IntPoint(q);
      T->SetIntPoint(&ip);
      jacobians_[point] = Congruence(*T, ip);
      strain.GetValues(element, q, e);
      inner_strain_.GetValues(element, q, inner);
      Q_.Mult(e, inner);
      inner += e0_;
      std::copy(Q_.GetData(), Q_.GetData() + size * size,
                congruences_.GetData() + point * size * size);
    }
  }
  const auto failures = law_->EvaluateAtPoints(
      inner_strain_, energy, stress ? &inner_stress_ : nullptr,
      tangent ? &inner_tangent_ : nullptr);
  // The energy, the stress and the tangent per unit volume of the mesh.
  if (energy) {
    for (auto p = 0; p < points; p++) {
      (*energy)[p] *= jacobians_[p];
    }
  }
  if (stress) {
    detail::PutOnPoints(*stress, space, size);
  }
  if (tangent) {
    detail::PutOnPoints(*tangent, space, size * size);
  }
  auto Q = DenseMatrix(), D = DenseMatrix(), out = DenseMatrix();
  auto s = Vector(), S = Vector();
  for (auto p = 0; p < points && (stress || tangent); p++) {
    const auto J = jacobians_[p];
    Q.UseExternalData(congruences_.GetData() + p * size * size, size, size);
    if (stress) {
      s.SetDataAndSize(inner_stress_.GetData() + p * size, size);
      S.SetDataAndSize(stress->GetData() + p * size, size);
      Q.MultTranspose(s, S);
      S *= J;
    }
    if (tangent) {
      D.UseExternalData(inner_tangent_.GetData() + p * size * size, size, size);
      out.UseExternalData(tangent->GetData() + p * size * size, size, size);
      QtD_.SetSize(size);
      MultAtB(Q, D, QtD_);
      Mult(QtD_, Q, out);
      out *= J;
    }
  }
  return failures;
}

namespace {

// The law at the deformation of a mapping: F and the Green strain at the
// point, then the law.
real_t EvaluateAt(MaterialLaw& law, Diffeomorphism& map,
                  ElementTransformation& T, const IntegrationPoint& ip,
                  DenseMatrix& F, Vector& e, Vector* s, DenseMatrix* tangent) {
  F.SetSize(law.SpaceDim());
  map.EvalGradient(F, T, ip);
  GreenStrain(F, e);
  return law.Evaluate(T, ip, e, s, tangent);
}

// The first Piola-Kirchhoff stress of the law at a reference mapping, and
// that mapping's gradient.
void ReferenceStress(MaterialLaw& law, Diffeomorphism& reference,
                     ElementTransformation& T, const IntegrationPoint& ip,
                     Vector& e, Vector& s, DenseMatrix& S, DenseMatrix& F0,
                     DenseMatrix& P0) {
  const auto dim = law.SpaceDim();
  EvaluateAt(law, reference, T, ip, F0, e, &s, nullptr);
  MandelToMatrix(dim, s, S);
  P0.SetSize(dim);
  Mult(F0, S, P0);
}

}  // namespace

// ---------------------------------------------------------------------------
// LawAtPoints

LawAtPoints::LawAtPoints(MaterialLaw& law, Diffeomorphism& map,
                         Diffeomorphism* reference, QuadratureSpace& space)
    : law_(&law),
      map_(&map),
      reference_(reference),
      space_(&space),
      dim_(law.SpaceDim()),
      size_(law.StrainSize()) {
  const auto elements = space.GetMesh()->GetNE();
  offsets_.SetSize(elements + 1);
  offsets_[0] = 0;
  for (auto element = 0; element < elements; element++) {
    offsets_[element + 1] =
        offsets_[element] + space.GetIntRule(element).GetNPoints();
  }
}

void LawAtPoints::Deformation(Diffeomorphism& map, Vector& gradients,
                              QuadratureFunction& strain) {
  auto* mesh = space_->GetMesh();
  const auto block = dim_ * dim_;
  gradients.SetSize(space_->GetSize() * block);
  detail::PutOnPoints(strain, *space_, size_);
  auto F = DenseMatrix(dim_);
  auto e = Vector();
  auto point = 0;
  for (auto element = 0; element < mesh->GetNE(); element++) {
    auto* T = mesh->GetElementTransformation(element);
    const auto& rule = space_->GetIntRule(element);
    for (auto q = 0; q < rule.GetNPoints(); q++, point++) {
      const auto& ip = rule.IntPoint(q);
      T->SetIntPoint(&ip);
      map.EvalGradient(F, *T, ip);
      std::copy(F.GetData(), F.GetData() + block,
                gradients.GetData() + point * block);
      GreenStrain(F, e);
      std::copy(e.GetData(), e.GetData() + size_,
                strain.GetData() + point * size_);
    }
  }
}

int LawAtPoints::Evaluate(bool energy, bool tangent) {
  const auto block = dim_ * dim_;
  if (reference_ && !reference_made_) {
    // The first Piola-Kirchhoff stress of the reference law at the
    // reference mapping, once.
    auto strain = QuadratureFunction(), stress = QuadratureFunction();
    Deformation(*reference_, reference_gradients_, strain);
    const auto failed = law_->ReferenceLaw().EvaluateAtPoints(strain, nullptr,
                                                              &stress, nullptr);
    MFEM_VERIFY(failed == 0,
                "LawAtPoints: the reference law could not be "
                "evaluated at the reference mapping.");
    reference_stress_.SetSize(space_->GetSize() * block);
    auto F0 = DenseMatrix(), S = DenseMatrix(), P0 = DenseMatrix();
    auto s = Vector();
    for (auto point = 0; point < space_->GetSize(); point++) {
      F0.UseExternalData(reference_gradients_.GetData() + point * block, dim_,
                         dim_);
      P0.UseExternalData(reference_stress_.GetData() + point * block, dim_,
                         dim_);
      s.SetDataAndSize(stress.GetData() + point * size_, size_);
      MandelToMatrix(dim_, s, S);
      Mult(F0, S, P0);
    }
    reference_made_ = true;
  }
  Deformation(*map_, gradients_, strain_);
  has_energy_ = energy;
  has_tangent_ = tangent;
  valid_ = true;
  return law_->EvaluateAtPoints(strain_, energy ? &energy_ : nullptr, &stress_,
                                tangent ? &tangent_ : nullptr);
}

int LawAtPoints::Point(ElementTransformation& T,
                       const IntegrationPoint& ip) const {
  if (!valid_ || T.ElementType != ElementTransformation::ELEMENT ||
      T.mesh != space_->GetMesh()) {
    return -1;
  }
  const auto& rule = space_->GetIntRule(T.ElementNo);
  if (ip.index < 0 || ip.index >= rule.GetNPoints()) {
    return -1;
  }
  const auto& point = rule.IntPoint(ip.index);
  if (point.x != ip.x || point.y != ip.y || point.z != ip.z) {
    return -1;
  }
  return offsets_[T.ElementNo] + ip.index;
}

real_t LawAtPoints::Energy(int point) const {
  MFEM_ASSERT(has_energy_, "LawAtPoints: the energy was not made.");
  auto energy = energy_[point];
  if (reference_) {
    const auto block = dim_ * dim_;
    const auto* F = gradients_.GetData() + point * block;
    const auto* F0 = reference_gradients_.GetData() + point * block;
    const auto* P0 = reference_stress_.GetData() + point * block;
    // (By columns, as the pointwise coefficient sums it.)
    for (auto i = 0; i < dim_; i++) {
      for (auto j = 0; j < dim_; j++) {
        const auto k = i + j * dim_;
        energy -= P0[k] * (F[k] - F0[k]);
      }
    }
  }
  return energy;
}

void LawAtPoints::SecondPiolaKirchhoff(int point, DenseMatrix& S) const {
  auto s =
      Vector(const_cast<real_t*>(stress_.GetData()) + point * size_, size_);
  MandelToMatrix(dim_, s, S);
}

void LawAtPoints::FirstPiolaKirchhoff(int point, DenseMatrix& P) const {
  const auto block = dim_ * dim_;
  auto F = DenseMatrix(
      const_cast<real_t*>(gradients_.GetData()) + point * block, dim_, dim_);
  auto S = DenseMatrix();
  SecondPiolaKirchhoff(point, S);
  P.SetSize(dim_);
  Mult(F, S, P);
  if (reference_) {
    const auto* P0 = reference_stress_.GetData() + point * block;
    for (auto k = 0; k < block; k++) {
      P.GetData()[k] -= P0[k];
    }
  }
}

void LawAtPoints::Tangent(int point, DenseMatrix& C) const {
  MFEM_ASSERT(has_tangent_, "LawAtPoints: the tangent was not made.");
  C.SetSize(size_);
  const auto* data = tangent_.GetData() + point * size_ * size_;
  std::copy(data, data + size_ * size_, C.GetData());
}

StrainEnergyDensityCoefficient::StrainEnergyDensityCoefficient(
    MaterialLaw& law, Diffeomorphism& map, Diffeomorphism* reference)
    : law_(&law), map_(&map), reference_(reference) {}

real_t StrainEnergyDensityCoefficient::Eval(ElementTransformation& T,
                                            const IntegrationPoint& ip) {
  if (const auto point =
          points_ && points_->HasEnergy() ? points_->Point(T, ip) : -1;
      point >= 0) {
    return points_->Energy(point);
  }
  auto energy = EvaluateAt(*law_, *map_, T, ip, F_, e_, nullptr, nullptr);
  if (reference_) {
    ReferenceStress(law_->ReferenceLaw(), *reference_, T, ip, e_, s_, S_, F0_,
                    P0_);
    const auto dim = law_->SpaceDim();
    for (auto i = 0; i < dim; i++) {
      for (auto j = 0; j < dim; j++) {
        energy -= P0_(i, j) * (F_(i, j) - F0_(i, j));
      }
    }
  }
  return energy;
}

SecondPiolaKirchhoffStressCoefficient::SecondPiolaKirchhoffStressCoefficient(
    MaterialLaw& law, Diffeomorphism& map)
    : MatrixCoefficient(law.SpaceDim()), law_(&law), map_(&map) {}

void SecondPiolaKirchhoffStressCoefficient::Eval(DenseMatrix& S,
                                                 ElementTransformation& T,
                                                 const IntegrationPoint& ip) {
  if (const auto point = points_ ? points_->Point(T, ip) : -1; point >= 0) {
    points_->SecondPiolaKirchhoff(point, S);
    return;
  }
  EvaluateAt(*law_, *map_, T, ip, F_, e_, &s_, nullptr);
  MandelToMatrix(law_->SpaceDim(), s_, S);
}

FirstPiolaKirchhoffStressCoefficient::FirstPiolaKirchhoffStressCoefficient(
    MaterialLaw& law, Diffeomorphism& map, Diffeomorphism* reference)
    : MatrixCoefficient(law.SpaceDim()),
      law_(&law),
      map_(&map),
      reference_(reference) {}

void FirstPiolaKirchhoffStressCoefficient::Eval(DenseMatrix& P,
                                                ElementTransformation& T,
                                                const IntegrationPoint& ip) {
  if (const auto point = points_ ? points_->Point(T, ip) : -1; point >= 0) {
    points_->FirstPiolaKirchhoff(point, P);
    return;
  }
  const auto dim = law_->SpaceDim();
  EvaluateAt(*law_, *map_, T, ip, F_, e_, &s_, nullptr);
  MandelToMatrix(dim, s_, S_);
  P.SetSize(dim);
  Mult(F_, S_, P);
  if (reference_) {
    ReferenceStress(law_->ReferenceLaw(), *reference_, T, ip, e_, s_, S_, F0_,
                    P0_);
    P -= P0_;
  }
}

MaterialTangentCoefficient::MaterialTangentCoefficient(MaterialLaw& law,
                                                       Diffeomorphism& map)
    : MatrixCoefficient(law.StrainSize()), law_(&law), map_(&map) {}

void MaterialTangentCoefficient::Eval(DenseMatrix& C, ElementTransformation& T,
                                      const IntegrationPoint& ip) {
  if (const auto point =
          points_ && points_->HasTangent() ? points_->Point(T, ip) : -1;
      point >= 0) {
    points_->Tangent(point, C);
    return;
  }
  C.SetSize(law_->StrainSize());
  EvaluateAt(*law_, *map_, T, ip, F_, e_, nullptr, &C);
}

}  // namespace Calidore
