/**
 * @file internal_variable_law.cpp
 * @brief Implementation of internal_variable_law.hpp.
 */

#include "Calidore/internal_variable_law.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "Calidore/detail/maxwell_point.hpp"

namespace Calidore {

using namespace mfem;

int SolveStage(InternalVariableLaw& law, ElementTransformation& T,
               const IntegrationPoint& ip, const Vector& e,
               const Vector& start, real_t h, Vector& alpha,
               DenseMatrix* dalpha_de, const StageOptions& options,
               bool closed_form) {
  const auto n = law.NumInternal();
  MFEM_VERIFY(start.Size() == n && e.Size() == law.StrainSize(),
              "SolveStage: the start has the law's number of internal "
              "variables and the strain its number of components.");
  if (closed_form &&
      law.ClosedFormStage(T, ip, e, start, h, alpha, dalpha_de)) {
    return 0;
  }
  // Newton's method on alpha - a - h A(e, alpha) = 0, from the start.
  alpha = start;
  auto rate = Vector(), residual = Vector(n), correction = Vector(n);
  auto change = Vector(n);
  auto jacobian = DenseMatrix();
  const auto stage_jacobian = [&] {
    jacobian *= -h;
    for (auto i = 0; i < n; i++) {
      jacobian(i, i) += 1.0;
    }
  };
  auto iterations = -1;
  auto previous = std::numeric_limits<real_t>::infinity();
  for (auto it = 0; it < options.max_iterations && iterations < 0; it++) {
    law.Rate(T, ip, e, alpha, rate, nullptr, &jacobian);
    stage_jacobian();
    subtract(alpha, start, residual);
    residual.Add(-h, rate);
    jacobian.Invert();
    jacobian.Mult(residual, correction);
    alpha -= correction;
    subtract(alpha, start, change);
    const auto scale = std::max(alpha.Normlinf(), change.Normlinf());
    const auto size = correction.Normlinf();
    // Within the tolerance, or at the floor of rounding: no longer
    // falling, and small.
    if (size <= std::max(options.rel_tol * scale, options.abs_tol) ||
        (size >= 0.5 * previous && size <= options.floor_tol * scale)) {
      iterations = it + 1;
    }
    previous = size;
  }
  if (iterations < 0) {
    return -1;
  }
  if (dalpha_de) {
    auto drate_de = DenseMatrix();
    law.Rate(T, ip, e, alpha, rate, &drate_de, &jacobian);
    stage_jacobian();
    jacobian.Invert();
    dalpha_de->SetSize(n, law.StrainSize());
    Mult(jacobian, drate_de, *dalpha_de);
    *dalpha_de *= h;
  }
  return iterations;
}

// ---------------------------------------------------------------------------
// The law at every point: the defaults

int InternalVariableLaw::StageAtPoints(
    const QuadratureFunction& strain, const QuadratureFunction& start, real_t h,
    const StageOptions& options, QuadratureFunction& alpha,
    QuadratureFunction* energy, QuadratureFunction* stress,
    QuadratureFunction* tangent, bool closed_form) {
  auto& space = detail::PointsOf(strain);
  MFEM_VERIFY(strain.GetVDim() == size_ && start.GetSpace() == &space &&
                  start.GetVDim() == num_internal_,
              "InternalVariableLaw::StageAtPoints: the strain has a Mandel "
              "vector at each point, and the start the law's internal "
              "variables at each point of the same space.");
  const auto n = num_internal_;
  detail::PutOnPoints(alpha, space, n);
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
  auto e = Vector(), a = Vector(), found = Vector(), S = Vector();
  auto D = DenseMatrix(), dalpha_de = DenseMatrix(), dS_dalpha = DenseMatrix();
  auto product = DenseMatrix(size_);
  auto point = 0, failures = 0;
  for (auto element = 0; element < mesh->GetNE(); element++) {
    auto* T = mesh->GetElementTransformation(element);
    const auto& rule = space.GetIntRule(element);
    for (auto q = 0; q < rule.GetNPoints(); q++, point++) {
      const auto& ip = rule.IntPoint(q);
      T->SetIntPoint(&ip);
      strain.GetValues(element, q, e);
      start.GetValues(element, q, a);
      const auto solved =
          SolveStage(*this, *T, ip, e, a, h, found,
                     tangent ? &dalpha_de : nullptr, options, closed_form) >= 0;
      if (!solved) {
        failures++;
        found = a;
      }
      std::copy(found.GetData(), found.GetData() + n,
                alpha.GetData() + point * n);
      if (!energy && !stress && !tangent) {
        continue;
      }
      const auto W = Energy(*T, ip, e, found, stress ? &S : nullptr,
                            tangent ? &D : nullptr,
                            tangent ? &dS_dalpha : nullptr, nullptr);
      if (energy) {
        (*energy)[point] = W;
      }
      if (stress) {
        std::copy(S.GetData(), S.GetData() + size_,
                  stress->GetData() + point * size_);
      }
      if (tangent) {
        if (solved) {
          // dS/dE at fixed internal variables, and through them.
          Mult(dS_dalpha, dalpha_de, product);
          D += product;
        }
        std::copy(D.GetData(), D.GetData() + size_ * size_,
                  tangent->GetData() + point * size_ * size_);
      }
    }
  }
  return failures;
}

void InternalVariableLaw::RateAtPoints(const QuadratureFunction& strain,
                                       const QuadratureFunction& alpha,
                                       QuadratureFunction& rate) {
  auto& space = detail::PointsOf(strain);
  MFEM_VERIFY(strain.GetVDim() == size_ && alpha.GetSpace() == &space &&
                  alpha.GetVDim() == num_internal_,
              "InternalVariableLaw::RateAtPoints: the strain has a Mandel "
              "vector at each point, and the internal variables are on the "
              "same space.");
  const auto n = num_internal_;
  detail::PutOnPoints(rate, space, n);
  auto* mesh = space.GetMesh();
  auto e = Vector(), a = Vector(), r = Vector();
  auto point = 0;
  for (auto element = 0; element < mesh->GetNE(); element++) {
    auto* T = mesh->GetElementTransformation(element);
    const auto& rule = space.GetIntRule(element);
    for (auto q = 0; q < rule.GetNPoints(); q++, point++) {
      const auto& ip = rule.IntPoint(q);
      T->SetIntPoint(&ip);
      strain.GetValues(element, q, e);
      alpha.GetValues(element, q, a);
      Rate(*T, ip, e, a, r, nullptr, nullptr);
      std::copy(r.GetData(), r.GetData() + n, rate.GetData() + point * n);
    }
  }
}

void InternalVariableLaw::ReferenceStateAtPoints(QuadratureFunction& alpha) {
  auto& space = detail::PointsOf(alpha);
  const auto n = num_internal_;
  detail::PutOnPoints(alpha, space, n);
  auto* mesh = space.GetMesh();
  auto a = Vector();
  auto point = 0;
  for (auto element = 0; element < mesh->GetNE(); element++) {
    auto* T = mesh->GetElementTransformation(element);
    const auto& rule = space.GetIntRule(element);
    for (auto q = 0; q < rule.GetNPoints(); q++, point++) {
      const auto& ip = rule.IntPoint(q);
      T->SetIntPoint(&ip);
      ReferenceState(*T, ip, a);
      std::copy(a.GetData(), a.GetData() + n, alpha.GetData() + point * n);
    }
  }
}

// ---------------------------------------------------------------------------
// StageLaw

namespace {

// A law with internal variables at those of its reference state: a law
// in the strain alone, with no history.
class ReferenceStateLaw : public MaterialLaw {
 public:
  explicit ReferenceStateLaw(InternalVariableLaw& law)
      : MaterialLaw(law.SpaceDim()), law_(&law) {}
  real_t Evaluate(ElementTransformation& T, const IntegrationPoint& ip,
                  const Vector& e, Vector* S, DenseMatrix* tangent) override {
    law_->ReferenceState(T, ip, alpha_);
    return law_->Energy(T, ip, e, alpha_, S, tangent, nullptr, nullptr);
  }

 private:
  InternalVariableLaw* law_;
  Vector alpha_;
};

}  // namespace

StageLaw::StageLaw(InternalVariableLaw& law, const QuadratureFunction& start,
                   real_t h)
    : MaterialLaw(law.SpaceDim()),
      law_(&law),
      start_(nullptr),
      reference_(std::make_unique<ReferenceStateLaw>(law)),
      h_(h) {
  SetStart(start);
}

StageLaw::StageLaw(InternalVariableLaw& law)
    : MaterialLaw(law.SpaceDim()),
      law_(&law),
      start_(nullptr),
      reference_(std::make_unique<ReferenceStateLaw>(law)),
      h_(0.0) {}

StageLaw::~StageLaw() = default;

void StageLaw::SetStart(const QuadratureFunction& start) {
  MFEM_VERIFY(start.GetVDim() == law_->NumInternal(),
              "StageLaw: the start has a component for each of the law's "
              "internal variables.");
  start_ = &start;
}

void StageLaw::Start(ElementTransformation& T, const IntegrationPoint& ip) {
  MFEM_VERIFY(start_, "StageLaw: evaluated before its start was set.");
  const auto* space = start_->GetSpace();
  MFEM_VERIFY(T.ElementType == ElementTransformation::ELEMENT &&
                  T.mesh == space->GetMesh(),
              "StageLaw: evaluated off the elements of the mesh its internal "
              "variables are on.");
  const auto& rule = space->GetIntRule(T.ElementNo);
  auto of_the_rule = ip.index >= 0 && ip.index < rule.GetNPoints();
  if (of_the_rule) {
    const auto& point = rule.IntPoint(ip.index);
    of_the_rule = point.x == ip.x && point.y == ip.y && point.z == ip.z;
  }
  MFEM_VERIFY(of_the_rule,
              "StageLaw: evaluated at a point that is not one of its rule's. "
              "The internal variables are at the points of the rule the "
              "problem integrates with, and the law is evaluated there "
              "alone.");
  start_->GetValues(T.ElementNo, ip.index, a_);
}

real_t StageLaw::Evaluate(ElementTransformation& T, const IntegrationPoint& ip,
                          const Vector& e, Vector* S, DenseMatrix* tangent) {
  Start(T, ip);
  const auto iterations =
      SolveStage(*law_, T, ip, e, a_, h_, alpha_,
                 tangent ? &dalpha_de_ : nullptr, options_, closed_form_);
  MFEM_VERIFY(iterations >= 0,
              "StageLaw: the stage's solve at a point did not converge.");
  const auto energy = law_->Energy(T, ip, e, alpha_, S, tangent,
                                   tangent ? &dS_dalpha_ : nullptr, nullptr);
  if (tangent) {
    // dS/dE at fixed internal variables, and through them.
    product_.SetSize(StrainSize());
    Mult(dS_dalpha_, dalpha_de_, product_);
    *tangent += product_;
  }
  return energy;
}

int StageLaw::EvaluateAtPoints(const QuadratureFunction& strain,
                               QuadratureFunction* energy,
                               QuadratureFunction* stress,
                               QuadratureFunction* tangent) {
  MFEM_VERIFY(start_, "StageLaw: evaluated before its start was set.");
  MFEM_VERIFY(strain.GetSpace() == start_->GetSpace(),
              "StageLaw::EvaluateAtPoints: the strains are at the points the "
              "stage's start is at.");
  // (Kept for LastRate(): the caller's field may be gone by then.)
  last_strain_ = strain;
  return law_->StageAtPoints(strain, *start_, h_, options_, last_alpha_, energy,
                             stress, tangent, closed_form_);
}

void StageLaw::LastRate(QuadratureFunction& rate) {
  MFEM_VERIFY(last_strain_.Size() > 0,
              "StageLaw::LastRate: after an evaluation at the points.");
  law_->RateAtPoints(last_strain_, last_alpha_, rate);
}

void StageLaw::InternalVariables(ElementTransformation& T,
                                 const IntegrationPoint& ip, const Vector& e,
                                 Vector& alpha) {
  Start(T, ip);
  const auto iterations = SolveStage(*law_, T, ip, e, a_, h_, alpha, nullptr,
                                     options_, closed_form_);
  MFEM_VERIFY(iterations >= 0,
              "StageLaw: the stage's solve at a point did not converge.");
}

// ---------------------------------------------------------------------------
// MaxwellLaw

namespace {

// One more branch's projection on its range, by columns: the identity,
// or the deviator for a branch in shear.
void AppendRange(Vector& ranges, const DenseMatrix& deviator, bool shear) {
  const auto ns = deviator.Height();
  auto grown = Vector(ranges.Size() + ns * ns);
  std::copy(ranges.GetData(), ranges.GetData() + ranges.Size(),
            grown.GetData());
  for (auto j = 0; j < ns; j++) {
    for (auto i = 0; i < ns; i++) {
      grown[ranges.Size() + i + j * ns] =
          shear ? deviator(i, j) : (i == j ? 1.0 : 0.0);
    }
  }
  ranges.SetSize(grown.Size());
  ranges.Set(1.0, grown);
}

}  // namespace

MaxwellLaw::MaxwellLaw(int dim, MatrixCoefficient& C_infinity,
                       MatrixCoefficient* T0)
    : InternalVariableLaw(dim), C_infinity_(&C_infinity), T0_(T0) {
  MFEM_VERIFY(C_infinity.GetHeight() == StrainSize() &&
                  C_infinity.GetWidth() == StrainSize(),
              "MaxwellLaw: the long-term tensor must be n_s x n_s with "
              "n_s = d(d+1)/2.");
  MFEM_VERIFY(!T0 || (T0->GetHeight() == dim && T0->GetWidth() == dim),
              "MaxwellLaw: the equilibrium stress must be d x d.");
  SymmetricTensorBasis::DeviatoricProjector(dim, deviator_);
}

void MaxwellLaw::AddBranch(MatrixCoefficient& C, Coefficient& tau) {
  MFEM_VERIFY(C.GetHeight() == StrainSize() && C.GetWidth() == StrainSize(),
              "MaxwellLaw: a branch's tensor must be n_s x n_s.");
  branches_.push_back({&C, nullptr, &tau});
  SetNumInternal(NumBranches() * StrainSize());
  AppendRange(ranges_, deviator_, false);
}

void MaxwellLaw::AddShearBranch(Coefficient& mu, Coefficient& tau) {
  branches_.push_back({nullptr, &mu, &tau});
  SetNumInternal(NumBranches() * StrainSize());
  AppendRange(ranges_, deviator_, true);
}

void MaxwellLaw::SamplePoint(ElementTransformation& T,
                             const IntegrationPoint& ip, bool tensors,
                             bool times) {
  const auto ns = StrainSize(), branches = NumBranches();
  if (tensors) {
    C_infinity_->Eval(C_q_, T, ip);
    if (T0_) {
      T0_->Eval(T0_q_, T, ip);
      MatrixToMandel(T0_q_, t0_);
    }
    point_c_.SetSize(branches * ns * ns);
    for (auto k = 0; k < branches; k++) {
      BranchTensor(branches_[k], T, ip, branch_C_, range_);
      std::copy(branch_C_.GetData(), branch_C_.GetData() + ns * ns,
                point_c_.GetData() + k * ns * ns);
    }
  }
  if (times) {
    point_tau_.SetSize(branches);
    for (auto k = 0; k < branches; k++) {
      point_tau_[k] = branches_[k].tau->Eval(T, ip);
    }
  }
}

void MaxwellLaw::ReferenceState(ElementTransformation&,
                                const IntegrationPoint&, Vector& alpha) {
  alpha.SetSize(NumInternal());
  alpha = 0.0;
}

void MaxwellLaw::BranchTensor(const Branch& branch, ElementTransformation& T,
                              const IntegrationPoint& ip, DenseMatrix& C,
                              DenseMatrix& range) {
  const auto ns = StrainSize();
  if (branch.C) {
    branch.C->Eval(C, T, ip);
    range.SetSize(ns);
    range = 0.0;
    for (auto i = 0; i < ns; i++) {
      range(i, i) = 1.0;
    }
  } else {
    C = deviator_;
    C *= 2.0 * branch.mu->Eval(T, ip);
    range = deviator_;
  }
}

real_t MaxwellLaw::Energy(ElementTransformation& T, const IntegrationPoint& ip,
                          const Vector& e, const Vector& alpha, Vector* S,
                          DenseMatrix* dS_de, DenseMatrix* dS_dalpha,
                          Vector* dW_dalpha) {
  const auto ns = StrainSize(), n = NumInternal();
  MFEM_VERIFY(alpha.Size() == n,
              "MaxwellLaw: a viscous strain for each branch.");
  SamplePoint(T, ip, true, false);
  if (S) {
    S->SetSize(ns);
  }
  if (dS_de) {
    dS_de->SetSize(ns);
  }
  if (dS_dalpha) {
    dS_dalpha->SetSize(ns, n);
  }
  if (dW_dalpha) {
    dW_dalpha->SetSize(n);
  }
  return detail::maxwell_point::Energy(
      ns, NumBranches(), C_q_.GetData(), T0_ ? t0_.GetData() : nullptr,
      point_c_.GetData(), e.GetData(), alpha.GetData(),
      S ? S->GetData() : nullptr, dS_de ? dS_de->GetData() : nullptr,
      dS_dalpha ? dS_dalpha->GetData() : nullptr,
      dW_dalpha ? dW_dalpha->GetData() : nullptr);
}

void MaxwellLaw::Rate(ElementTransformation& T, const IntegrationPoint& ip,
                      const Vector& e, const Vector& alpha, Vector& rate,
                      DenseMatrix* drate_de, DenseMatrix* drate_dalpha) {
  const auto ns = StrainSize(), n = NumInternal();
  MFEM_VERIFY(alpha.Size() == n,
              "MaxwellLaw: a viscous strain for each branch.");
  SamplePoint(T, ip, false, true);
  rate.SetSize(n);
  if (drate_de) {
    drate_de->SetSize(n, ns);
  }
  if (drate_dalpha) {
    drate_dalpha->SetSize(n);
  }
  detail::maxwell_point::Rate(
      ns, NumBranches(), ranges_.GetData(), point_tau_.GetData(), e.GetData(),
      alpha.GetData(), rate.GetData(), drate_de ? drate_de->GetData() : nullptr,
      drate_dalpha ? drate_dalpha->GetData() : nullptr);
}

bool MaxwellLaw::ClosedFormStage(ElementTransformation& T,
                                 const IntegrationPoint& ip, const Vector& e,
                                 const Vector& start, real_t h, Vector& alpha,
                                 DenseMatrix* dalpha_de) {
  const auto ns = StrainSize(), n = NumInternal();
  SamplePoint(T, ip, false, true);
  alpha.SetSize(n);
  if (dalpha_de) {
    dalpha_de->SetSize(n, ns);
  }
  detail::maxwell_point::Stage(ns, NumBranches(), ranges_.GetData(),
                               point_tau_.GetData(), h, e.GetData(),
                               start.GetData(), alpha.GetData(),
                               dalpha_de ? dalpha_de->GetData() : nullptr);
  return true;
}

int MaxwellLaw::StageAtPoints(const QuadratureFunction& strain,
                              const QuadratureFunction& start, real_t h,
                              const StageOptions& options,
                              QuadratureFunction& alpha,
                              QuadratureFunction* energy,
                              QuadratureFunction* stress,
                              QuadratureFunction* tangent, bool closed_form) {
  const auto ns = StrainSize(), n = NumInternal(), branches = NumBranches();
  if (!closed_form || branches > detail::maxwell_point::kMaxBranches) {
    return InternalVariableLaw::StageAtPoints(
        strain, start, h, options, alpha, energy, stress, tangent, closed_form);
  }
  auto& space = detail::PointsOf(strain);
  MFEM_VERIFY(strain.GetVDim() == ns && start.GetSpace() == &space &&
                  start.GetVDim() == n,
              "MaxwellLaw::StageAtPoints: the strain has a Mandel vector at "
              "each point, and the start a viscous strain for each branch at "
              "each point of the same space.");
  detail::PutOnPoints(alpha, space, n);
  if (energy) {
    detail::PutOnPoints(*energy, space, 1);
  }
  if (stress) {
    detail::PutOnPoints(*stress, space, ns);
  }
  if (tangent) {
    detail::PutOnPoints(*tangent, space, ns * ns);
  }
  // The parameters at the points, with the law's coefficients as they
  // are now.
  const auto points = space.GetSize();
  const auto block = ns * ns;
  all_c_infinity_.SetSize(points * block);
  all_t0_.SetSize(T0_ ? points * ns : 0);
  all_c_.SetSize(points * branches * block);
  all_tau_.SetSize(points * branches);
  auto* mesh = space.GetMesh();
  auto point = 0;
  for (auto element = 0; element < mesh->GetNE(); element++) {
    auto* T = mesh->GetElementTransformation(element);
    const auto& rule = space.GetIntRule(element);
    for (auto q = 0; q < rule.GetNPoints(); q++, point++) {
      const auto& ip = rule.IntPoint(q);
      T->SetIntPoint(&ip);
      SamplePoint(*T, ip, true, true);
      std::copy(C_q_.GetData(), C_q_.GetData() + block,
                all_c_infinity_.GetData() + point * block);
      if (T0_) {
        std::copy(t0_.GetData(), t0_.GetData() + ns,
                  all_t0_.GetData() + point * ns);
      }
      std::copy(point_c_.GetData(), point_c_.GetData() + branches * block,
                all_c_.GetData() + point * branches * block);
      std::copy(point_tau_.GetData(), point_tau_.GetData() + branches,
                all_tau_.GetData() + point * branches);
    }
  }
  // The stage, on the arrays alone. (An mfem::forall over the points in
  // a source compiled for a device, with the arrays read there, is what
  // running this on one would change; the function called is marked for
  // it.)
  const auto* c_infinity = all_c_infinity_.GetData();
  const auto* t0 = T0_ ? all_t0_.GetData() : nullptr;
  const auto* c = all_c_.GetData();
  const auto* tau = all_tau_.GetData();
  const auto* range = ranges_.GetData();
  const auto* e = strain.GetData();
  const auto* a = start.GetData();
  auto* found = alpha.GetData();
  auto* W = energy ? energy->GetData() : nullptr;
  auto* S = stress ? stress->GetData() : nullptr;
  auto* D = tangent ? tangent->GetData() : nullptr;
  for (auto p = 0; p < points; p++) {
    if (!W && !S && !D) {
      detail::maxwell_point::Stage(ns, branches, range, tau + p * branches, h,
                                   e + p * ns, a + p * n, found + p * n,
                                   nullptr);
      continue;
    }
    const auto value = detail::maxwell_point::StageWithStress(
        ns, branches, c_infinity + p * block, t0 ? t0 + p * ns : nullptr,
        c + p * branches * block, range, tau + p * branches, h, e + p * ns,
        a + p * n, found + p * n, S ? S + p * ns : nullptr,
        D ? D + p * block : nullptr);
    if (W) {
      W[p] = value;
    }
  }
  return 0;
}

// ---------------------------------------------------------------------------
// PowerLawMaxwellLaw

PowerLawMaxwellLaw::PowerLawMaxwellLaw(int dim, MatrixCoefficient& C_infinity,
                                       MatrixCoefficient* T0)
    : MaxwellLaw(dim, C_infinity, T0) {}

void PowerLawMaxwellLaw::SetPowerLaw(int k, Coefficient& gamma, Coefficient& n,
                                     Coefficient& mu0) {
  MFEM_VERIFY(k >= 0 && k < NumBranches(),
              "PowerLawMaxwellLaw::SetPowerLaw: no such branch.");
  power_laws_.resize(NumBranches());
  if (!power_laws_[k].gamma) {
    powers_++;
  }
  power_laws_[k] = {&gamma, &n, &mu0};
}

namespace {

// The deviator of a d x d matrix in place, its diagonal by differences
// of the diagonal's entries: exact for a multiple of the identity, where
// the entries less their mean are not in three dimensions.
void Deviator(DenseMatrix& M) {
  const auto dim = M.Height();
  if (dim == 2) {
    const auto half = 0.5 * (M(0, 0) - M(1, 1));
    M(0, 0) = half;
    M(1, 1) = -half;
    return;
  }
  const auto a = M(0, 0), b = M(1, 1), c = M(2, 2);
  M(0, 0) = ((a - b) + (a - c)) / 3.0;
  M(1, 1) = ((b - a) + (b - c)) / 3.0;
  M(2, 2) = ((c - a) + (c - b)) / 3.0;
}

}  // namespace

real_t PowerLawMaxwellLaw::SquaredStressNorm(ElementTransformation& T,
                                             const IntegrationPoint& ip,
                                             const Vector& e,
                                             const Vector& alpha,
                                             Vector* in_strain,
                                             Vector* in_internal) {
  const auto dim = SpaceDim(), ns = StrainSize(), n = NumInternal();
  const auto derivatives = in_strain || in_internal;
  // The stress less the equilibrium's, which is kept apart from it:
  // under an equilibrium stress that is large against the rest, their
  // sum has lost the rest to rounding, and the deviator of the sum the
  // more. (s^2 as tr(SCSC) - tr(SC)^2 / d from the sum is a difference
  // of two numbers of the pressure's square.)
  SamplePoint(T, ip, true, false);
  s_.SetSize(ns);
  if (derivatives) {
    dS_de_.SetSize(ns);
    dS_dalpha_.SetSize(ns, n);
  }
  detail::maxwell_point::Energy(
      ns, NumBranches(), C_q_.GetData(), nullptr, point_c_.GetData(),
      e.GetData(), alpha.GetData(), s_.GetData(),
      derivatives ? dS_de_.GetData() : nullptr,
      derivatives ? dS_dalpha_.GetData() : nullptr, nullptr);
  const auto with_equilibrium = equilibrium_in_norm_ && T0_ != nullptr;
  // S - T0, E and C = 1 + 2 E as matrices.
  auto S = DenseMatrix(), E = DenseMatrix(), C = DenseMatrix();
  MandelToMatrix(dim, s_, S);
  MandelToMatrix(dim, e, E);
  C = E;
  C *= 2.0;
  for (auto i = 0; i < dim; i++) {
    C(i, i) += 1.0;
  }
  // N, the deviator of S C, with S the whole stress in the norm: of
  // (S - T0) C, and with the equilibrium stress of T0 and of 2 T0 E,
  // none of them a small difference of large terms.
  auto N = DenseMatrix(dim);
  Mult(S, C, N);
  Deviator(N);
  if (with_equilibrium) {
    // (SamplePoint() has left the equilibrium stress in T0_q_.)
    auto part = DenseMatrix(T0_q_);
    Deviator(part);
    N += part;
    part.SetSize(dim);
    Mult(T0_q_, E, part);
    Deviator(part);
    N.Add(2.0, part);
    S += T0_q_;
  }
  auto q = real_t{0};
  for (auto i = 0; i < dim; i++) {
    for (auto j = 0; j < dim; j++) {
      q += N(i, j) * N(j, i);
    }
  }
  const auto det = C.Det();
  if (!derivatives) {
    return q / det;
  }
  // The gradients of s^2 = q / det C, q = tr(N N), in S at fixed C and
  // in E at fixed S (through C, with dC = 2 dE):
  //   2 C N / det C,    2 (2 N S - q C^-1) / det C.
  auto CN = DenseMatrix(dim), NS = DenseMatrix(dim), inverse = DenseMatrix(C);
  Mult(C, N, CN);
  Mult(N, S, NS);
  inverse.Invert();
  auto in_S = DenseMatrix(dim), in_E = DenseMatrix(dim);
  for (auto i = 0; i < dim; i++) {
    for (auto j = 0; j < dim; j++) {
      in_S(i, j) = 2.0 * CN(i, j) / det;
      in_E(i, j) = 2.0 * (2.0 * NS(i, j) - q * inverse(i, j)) / det;
    }
  }
  MatrixToMandel(in_S, g_s_);
  MatrixToMandel(in_E, g_e_);
  if (in_strain) {
    in_strain->SetSize(ns);
    dS_de_.MultTranspose(g_s_, *in_strain);
    *in_strain += g_e_;
  }
  if (in_internal) {
    in_internal->SetSize(n);
    dS_dalpha_.MultTranspose(g_s_, *in_internal);
  }
  return q / det;
}

real_t PowerLawMaxwellLaw::StressNorm(ElementTransformation& T,
                                      const IntegrationPoint& ip,
                                      const Vector& e, const Vector& alpha) {
  return std::sqrt(
      std::max(SquaredStressNorm(T, ip, e, alpha, nullptr, nullptr),
               real_t{0}));
}

void PowerLawMaxwellLaw::Rate(ElementTransformation& T,
                              const IntegrationPoint& ip, const Vector& e,
                              const Vector& alpha, Vector& rate,
                              DenseMatrix* drate_de,
                              DenseMatrix* drate_dalpha) {
  // The Maxwell law's rate, each branch's times
  // 1 + gamma (s / 2 mu_0)^(n - 1).
  MaxwellLaw::Rate(T, ip, e, alpha, rate, drate_de, drate_dalpha);
  if (powers_ == 0) {
    return;
  }
  const auto ns = StrainSize(), n = NumInternal();
  const auto derivatives = drate_de || drate_dalpha;
  const auto s2 = std::max(
      SquaredStressNorm(T, ip, e, alpha, derivatives ? &ds2_de_ : nullptr,
                        derivatives ? &ds2_dalpha_ : nullptr),
      real_t{0});
  power_laws_.resize(NumBranches());
  for (auto k = 0; k < NumBranches(); k++) {
    const auto& law = power_laws_[k];
    if (!law.gamma) {
      continue;
    }
    const auto gamma = law.gamma->Eval(T, ip);
    const auto power = law.n->Eval(T, ip) - 1.0;
    const auto scale = 2.0 * law.mu0->Eval(T, ip);
    // (s / scale)^power in s^2, and its derivative in s^2: at no stress
    // the latter has no limit for an exponent below three, and is left
    // out.
    const auto ratio2 = s2 / (scale * scale);
    const auto factor = 1.0 + gamma * std::pow(ratio2, 0.5 * power);
    const auto slope =
        s2 > 0.0 ? gamma * 0.5 * power * std::pow(ratio2, 0.5 * power - 1.0) /
                       (scale * scale)
                 : 0.0;
    for (auto i = 0; i < ns; i++) {
      const auto row = k * ns + i;
      const auto linear = rate[row];
      for (auto j = 0; j < ns && drate_de; j++) {
        (*drate_de)(row, j) =
            factor * (*drate_de)(row, j) + linear * slope * ds2_de_[j];
      }
      for (auto j = 0; j < n && drate_dalpha; j++) {
        (*drate_dalpha)(row, j) =
            factor * (*drate_dalpha)(row, j) + linear * slope * ds2_dalpha_[j];
      }
      rate[row] = factor * linear;
    }
  }
}

int PowerLawMaxwellLaw::StageAtPoints(
    const QuadratureFunction& strain, const QuadratureFunction& start, real_t h,
    const StageOptions& options, QuadratureFunction& alpha,
    QuadratureFunction* energy, QuadratureFunction* stress,
    QuadratureFunction* tangent, bool closed_form) {
  if (powers_ > 0) {
    return InternalVariableLaw::StageAtPoints(
        strain, start, h, options, alpha, energy, stress, tangent, closed_form);
  }
  return MaxwellLaw::StageAtPoints(strain, start, h, options, alpha, energy,
                                   stress, tangent, closed_form);
}

bool PowerLawMaxwellLaw::ClosedFormStage(ElementTransformation& T,
                                         const IntegrationPoint& ip,
                                         const Vector& e, const Vector& start,
                                         real_t h, Vector& alpha,
                                         DenseMatrix* dalpha_de) {
  return powers_ == 0 &&
         MaxwellLaw::ClosedFormStage(T, ip, e, start, h, alpha, dalpha_de);
}

}  // namespace Calidore
