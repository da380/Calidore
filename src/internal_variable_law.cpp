/**
 * @file internal_variable_law.cpp
 * @brief Implementation of internal_variable_law.hpp.
 */

#include "Calidore/internal_variable_law.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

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

void StageLaw::RecordTo(QuadratureFunction* record) {
  MFEM_VERIFY(!record || (start_ && record->GetSpace() == start_->GetSpace() &&
                          record->GetVDim() == law_->NumInternal()),
              "StageLaw: the record is a field on the start's space, with a "
              "component for each internal variable.");
  record_ = record;
}

void StageLaw::RecordRateTo(QuadratureFunction* record) {
  MFEM_VERIFY(!record || (start_ && record->GetSpace() == start_->GetSpace() &&
                          record->GetVDim() == law_->NumInternal()),
              "StageLaw: the record is a field on the start's space, with a "
              "component for each internal variable.");
  record_rate_ = record;
}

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
  if (record_) {
    auto at_point = Vector();
    record_->GetValues(T.ElementNo, ip.index, at_point);
    at_point = alpha_;
  }
  if (record_rate_) {
    auto at_point = Vector();
    law_->Rate(T, ip, e, alpha_, rate_, nullptr, nullptr);
    record_rate_->GetValues(T.ElementNo, ip.index, at_point);
    at_point = rate_;
  }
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
}

void MaxwellLaw::AddShearBranch(Coefficient& mu, Coefficient& tau) {
  branches_.push_back({nullptr, &mu, &tau});
  SetNumInternal(NumBranches() * StrainSize());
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
  C_infinity_->Eval(C_q_, T, ip);
  stress_.SetSize(ns);
  C_q_.Mult(e, stress_);
  auto energy = 0.5 * (stress_ * e);
  if (T0_) {
    T0_->Eval(T0_q_, T, ip);
    MatrixToMandel(T0_q_, t0_);
    energy += t0_ * e;
    stress_ += t0_;
  }
  if (dS_de) {
    *dS_de = C_q_;
  }
  if (dS_dalpha) {
    dS_dalpha->SetSize(ns, n);
  }
  if (dW_dalpha) {
    dW_dalpha->SetSize(n);
  }
  difference_.SetSize(ns);
  auto branch_stress = Vector(ns);
  for (auto k = 0; k < NumBranches(); k++) {
    BranchTensor(branches_[k], T, ip, C_q_, range_);
    for (auto i = 0; i < ns; i++) {
      difference_[i] = e[i] - alpha[k * ns + i];
    }
    C_q_.Mult(difference_, branch_stress);
    energy += 0.5 * (branch_stress * difference_);
    stress_ += branch_stress;
    if (dS_de) {
      *dS_de += C_q_;
    }
    for (auto i = 0; i < ns; i++) {
      if (dW_dalpha) {
        (*dW_dalpha)[k * ns + i] = -branch_stress[i];
      }
      for (auto j = 0; j < ns && dS_dalpha; j++) {
        (*dS_dalpha)(i, k * ns + j) = -C_q_(i, j);
      }
    }
  }
  if (S) {
    *S = stress_;
  }
  return energy;
}

void MaxwellLaw::Rate(ElementTransformation& T, const IntegrationPoint& ip,
                      const Vector& e, const Vector& alpha, Vector& rate,
                      DenseMatrix* drate_de, DenseMatrix* drate_dalpha) {
  const auto ns = StrainSize(), n = NumInternal();
  MFEM_VERIFY(alpha.Size() == n,
              "MaxwellLaw: a viscous strain for each branch.");
  rate.SetSize(n);
  if (drate_de) {
    drate_de->SetSize(n, ns);
  }
  if (drate_dalpha) {
    drate_dalpha->SetSize(n);
    *drate_dalpha = 0.0;
  }
  for (auto k = 0; k < NumBranches(); k++) {
    const auto& branch = branches_[k];
    const auto shear = branch.C == nullptr;
    const auto over_tau = 1.0 / branch.tau->Eval(T, ip);
    for (auto i = 0; i < ns; i++) {
      // The projection on the branch's range, of the strain less the
      // viscous strain.
      auto value = real_t{0};
      for (auto j = 0; j < ns; j++) {
        const auto p = shear ? deviator_(i, j) : (i == j ? 1.0 : 0.0);
        value += p * (e[j] - alpha[k * ns + j]);
        if (drate_de) {
          (*drate_de)(k * ns + i, j) = p * over_tau;
        }
        if (drate_dalpha) {
          (*drate_dalpha)(k * ns + i, k * ns + j) = -p * over_tau;
        }
      }
      rate[k * ns + i] = value * over_tau;
    }
  }
}

bool MaxwellLaw::ClosedFormStage(ElementTransformation& T,
                                 const IntegrationPoint& ip, const Vector& e,
                                 const Vector& start, real_t h, Vector& alpha,
                                 DenseMatrix* dalpha_de) {
  const auto ns = StrainSize(), n = NumInternal();
  alpha.SetSize(n);
  if (dalpha_de) {
    dalpha_de->SetSize(n, ns);
  }
  for (auto k = 0; k < NumBranches(); k++) {
    const auto& branch = branches_[k];
    const auto shear = branch.C == nullptr;
    const auto hk = h / branch.tau->Eval(T, ip);
    // On the range of the branch (a + h_k E) / (1 + h_k); off it the
    // start, which the rate leaves.
    for (auto i = 0; i < ns; i++) {
      auto on_range = real_t{0}, start_on_range = real_t{0};
      for (auto j = 0; j < ns; j++) {
        const auto p = shear ? deviator_(i, j) : (i == j ? 1.0 : 0.0);
        on_range += p * (start[k * ns + j] + hk * e[j]);
        start_on_range += p * start[k * ns + j];
        if (dalpha_de) {
          (*dalpha_de)(k * ns + i, j) = p * hk / (1.0 + hk);
        }
      }
      alpha[k * ns + i] =
          start[k * ns + i] - start_on_range + on_range / (1.0 + hk);
    }
  }
  return true;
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

real_t PowerLawMaxwellLaw::SquaredStressNorm(ElementTransformation& T,
                                             const IntegrationPoint& ip,
                                             const Vector& e,
                                             const Vector& alpha,
                                             Vector* in_strain,
                                             Vector* in_internal) {
  const auto dim = SpaceDim(), ns = StrainSize(), n = NumInternal();
  const auto derivatives = in_strain || in_internal;
  Energy(T, ip, e, alpha, &s_, derivatives ? &dS_de_ : nullptr,
         derivatives ? &dS_dalpha_ : nullptr, nullptr);
  if (!equilibrium_in_norm_ && T0_) {
    // (Energy() has left the equilibrium stress in t0_.)
    s_ -= t0_;
  }
  // S and C = 1 + 2 E as matrices.
  auto S = DenseMatrix(), C = DenseMatrix(), SC = DenseMatrix(dim);
  MandelToMatrix(dim, s_, S);
  MandelToMatrix(dim, e, C);
  C *= 2.0;
  for (auto i = 0; i < dim; i++) {
    C(i, i) += 1.0;
  }
  Mult(S, C, SC);
  auto a = real_t{0}, b = real_t{0};
  for (auto i = 0; i < dim; i++) {
    b += SC(i, i);
    for (auto j = 0; j < dim; j++) {
      a += SC(i, j) * SC(j, i);
    }
  }
  const auto det = C.Det();
  const auto q = a - b * b / dim;
  if (!derivatives) {
    return q / det;
  }
  // The gradients of s^2 = q / det C in S at fixed C, and in E at fixed
  // S (through C, with dC = 2 dE):
  //   (2 C S C - (2 b / d) C) / det C,
  //   2 (2 S C S - (2 b / d) S - q C^-1) / det C.
  auto CSC = DenseMatrix(dim), SCS = DenseMatrix(dim), inverse = DenseMatrix(C);
  Mult(C, SC, CSC);
  Mult(SC, S, SCS);
  inverse.Invert();
  auto in_S = DenseMatrix(dim), in_E = DenseMatrix(dim);
  for (auto i = 0; i < dim; i++) {
    for (auto j = 0; j < dim; j++) {
      in_S(i, j) = (2.0 * CSC(i, j) - 2.0 * b / dim * C(i, j)) / det;
      in_E(i, j) = 2.0 *
                   (2.0 * SCS(i, j) - 2.0 * b / dim * S(i, j) -
                    q * inverse(i, j)) /
                   det;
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

bool PowerLawMaxwellLaw::ClosedFormStage(ElementTransformation& T,
                                         const IntegrationPoint& ip,
                                         const Vector& e, const Vector& start,
                                         real_t h, Vector& alpha,
                                         DenseMatrix* dalpha_de) {
  return powers_ == 0 &&
         MaxwellLaw::ClosedFormStage(T, ip, e, start, h, alpha, dalpha_de);
}

}  // namespace Calidore
