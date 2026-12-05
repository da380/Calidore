#include "Calidore/fluid_forms.hpp"

#include <cmath>

namespace Calidore {

using namespace mfem;

namespace {

// F^-1 and J of the configuration at a point (the identity without a
// mapping).
real_t InverseGradient(Diffeomorphism* map, ElementTransformation& T,
                       const IntegrationPoint& ip, DenseMatrix& F,
                       DenseMatrix& Finv) {
  const int dim = T.GetSpaceDim();
  Finv.SetSize(dim);
  if (!map) {
    Finv = 0.0;
    for (int d = 0; d < dim; d++) {
      Finv(d, d) = 1.0;
    }
    return 1.0;
  }
  map->EvalGradient(F, T, ip);
  const real_t J = F.Det();
  CalcInverse(F, Finv);
  return J;
}

const IntegrationRule& DefaultRule(const FiniteElement& a,
                                   const FiniteElement& b,
                                   ElementTransformation& T) {
  return IntRules.Get(a.GetGeomType(),
                      a.GetOrder() + b.GetOrder() + T.OrderW() + 2);
}

}  // namespace

real_t ProfileFluidCoefficient::Eval(ElementTransformation& T,
                                     const IntegrationPoint& ip) {
  if (!state_.Holds(T)) {
    return 0.0;
  }
  const real_t c = state_.Level(T, ip);
  const real_t J = state_.map ? state_.map->Jacobian(T, ip) : 1.0;
  switch (kind_) {
    case Kind::Energy:
      return -J * state_.profile->Pressure(c);
    case Kind::Mass:
      return J * state_.profile->Density(c);
    default:
      return J * state_.profile->DensityDerivative(c);
  }
}

void ProfileFluidStressCoefficient::Eval(DenseMatrix& M,
                                         ElementTransformation& T,
                                         const IntegrationPoint& ip) {
  if (!state_.Holds(T)) {
    M.SetSize(height);
    M = 0.0;
    return;
  }
  const real_t c = state_.Level(T, ip);
  const real_t J = InverseGradient(state_.map, T, ip, F_, M);
  M.Transpose();
  M *= kind_ == Kind::Pressure ? -J * state_.profile->Pressure(c)
                               : J * state_.profile->Density(c);
}

ProfileFluidAppliedForceCoefficient::ProfileFluidAppliedForceCoefficient(
    int dim, const ProfileFluidState& state, Kind kind, int k)
    : VectorCoefficient(dim), state_(state), kind_(kind), k_(k) {}

void ProfileFluidAppliedForceCoefficient::Eval(Vector& V,
                                               ElementTransformation& T,
                                               const IntegrationPoint& ip) {
  V.SetSize(vdim);
  V = 0.0;
  if (!state_.applied || !state_.Holds(T)) {
    return;
  }
  const real_t J = state_.map ? state_.map->Jacobian(T, ip) : 1.0;
  real_t weight = 0.0;
  switch (kind_) {
    case Kind::Mass:
      weight = state_.profile->Density(state_.Level(T, ip));
      break;
    case Kind::MassDerivative:
      weight = state_.profile->DensityDerivative(state_.Level(T, ip));
      break;
    default: {
      const auto* stratified =
          dynamic_cast<const StratifiedProfile*>(state_.profile);
      MFEM_VERIFY(stratified, "ProfileFluidAppliedForceCoefficient: the "
                              "state's profile is not a StratifiedProfile.");
      weight = stratified->At(state_.Potential(T, ip)).d_gamma_level[k_];
    }
  }
  MappedPosition(state_.map, T, ip, x_);
  state_.applied->Gradient(x_, V);
  V *= weight * J;
}

void ProfileFluidGeometricIntegrator::AssembleElementMatrix(
    const FiniteElement& el, ElementTransformation& Trans, DenseMatrix& elmat) {
  const int dof = el.GetDof(), dim = el.GetDim();
  dshape_.SetSize(dof, dim);
  g_.SetSize(dof, dim);
  elmat.SetSize(dof * dim);
  elmat = 0.0;
  if (!state_.Holds(Trans)) {
    return;
  }
  const IntegrationRule& rule =
      IntRule ? *IntRule : DefaultRule(el, el, Trans);
  for (int q = 0; q < rule.GetNPoints(); q++) {
    const IntegrationPoint& ip = rule.IntPoint(q);
    Trans.SetIntPoint(&ip);
    const real_t c = state_.Level(Trans, ip);
    const real_t J = InverseGradient(state_.map, Trans, ip, F_, Finv_);
    Trans.SetIntPoint(&ip);
    const real_t w =
        -state_.profile->Pressure(c) * J * ip.weight * Trans.Weight();
    // g(a, i) = (F^-T grad N_a)_i: tr H of the shape N_a e_i.
    el.CalcPhysDShape(Trans, dshape_);
    mfem::Mult(dshape_, Finv_, g_);
    for (int i = 0; i < dim; i++) {
      for (int n = 0; n < dim; n++) {
        if (i == n) {
          continue;  // the two terms cancel
        }
        for (int a = 0; a < dof; a++) {
          for (int b = 0; b < dof; b++) {
            elmat(a + i * dof, b + n * dof) +=
                w * (g_(a, i) * g_(b, n) - g_(b, i) * g_(a, n));
          }
        }
      }
    }
    if (!state_.applied) {
      continue;
    }
    // With an applied potential psi at the point's place, gradient p
    // and Hessian H: rho^' J (p.V)(p.V') + rho^ J V.H V'
    // + rho^ J [(p.V) tr H_V' + (p.V') tr H_V].
    const real_t wq = J * ip.weight * Trans.Weight();
    const real_t density = state_.profile->Density(c) * wq;
    const real_t slope = state_.profile->DensityDerivative(c) * wq;
    MappedPosition(state_.map, Trans, ip, x_);
    state_.applied->Gradient(x_, gradient_);
    hessian_.SetSize(dim);
    state_.applied->Hessian(x_, hessian_);
    shape_.SetSize(dof);
    el.CalcPhysShape(Trans, shape_);
    for (int i = 0; i < dim; i++) {
      for (int n = 0; n < dim; n++) {
        const real_t mass =
            slope * gradient_(i) * gradient_(n) + density * hessian_(i, n);
        for (int a = 0; a < dof; a++) {
          for (int b = 0; b < dof; b++) {
            elmat(a + i * dof, b + n * dof) +=
                mass * shape_(a) * shape_(b) +
                density * (gradient_(i) * shape_(a) * g_(b, n) +
                           gradient_(n) * shape_(b) * g_(a, i));
          }
        }
      }
    }
  }
}

void ProfileFluidCouplingIntegrator::AssembleElementMatrix2(
    const FiniteElement& trial_fe, const FiniteElement& test_fe,
    ElementTransformation& Trans, DenseMatrix& elmat) {
  // The displacement's element and the potential's, whichever is the
  // trial space.
  const FiniteElement& u_fe = potential_is_trial_ ? test_fe : trial_fe;
  const FiniteElement& z_fe = potential_is_trial_ ? trial_fe : test_fe;
  const int u_dof = u_fe.GetDof(), z_dof = z_fe.GetDof();
  const int dim = u_fe.GetDim();
  dshape_.SetSize(u_dof, dim);
  g_.SetSize(u_dof, dim);
  shape_.SetSize(z_dof);
  if (potential_is_trial_) {
    elmat.SetSize(u_dof * dim, z_dof);
  } else {
    elmat.SetSize(z_dof, u_dof * dim);
  }
  elmat = 0.0;
  if (!state_.Holds(Trans)) {
    return;
  }
  const IntegrationRule& rule =
      IntRule ? *IntRule : DefaultRule(trial_fe, test_fe, Trans);
  for (int q = 0; q < rule.GetNPoints(); q++) {
    const IntegrationPoint& ip = rule.IntPoint(q);
    Trans.SetIntPoint(&ip);
    const real_t c = state_.Level(Trans, ip);
    const real_t J = InverseGradient(state_.map, Trans, ip, F_, Finv_);
    Trans.SetIntPoint(&ip);
    const real_t w =
        state_.profile->Density(c) * J * ip.weight * Trans.Weight();
    u_fe.CalcPhysDShape(Trans, dshape_);
    mfem::Mult(dshape_, Finv_, g_);
    z_fe.CalcPhysShape(Trans, shape_);
    // With an applied potential: + rho^' J (p.V) eta.
    real_t slope = 0.0;
    if (state_.applied) {
      slope = state_.profile->DensityDerivative(c) * J * ip.weight *
              Trans.Weight();
      MappedPosition(state_.map, Trans, ip, x_);
      state_.applied->Gradient(x_, gradient_);
      u_shape_.SetSize(u_dof);
      u_fe.CalcPhysShape(Trans, u_shape_);
    }
    for (int i = 0; i < dim; i++) {
      for (int a = 0; a < u_dof; a++) {
        real_t wg = w * g_(a, i);
        if (state_.applied) {
          wg += slope * gradient_(i) * u_shape_(a);
        }
        for (int b = 0; b < z_dof; b++) {
          if (potential_is_trial_) {
            elmat(a + i * u_dof, b) += wg * shape_(b);
          } else {
            elmat(b, a + i * u_dof) += wg * shape_(b);
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// The stratified fluid's border

namespace {

const StratifiedProfile* AsStratified(const ProfileFluidState& state) {
  const auto* profile = dynamic_cast<const StratifiedProfile*>(state.profile);
  MFEM_VERIFY(profile, "A stratified fluid's form: the state's profile is "
                       "not a StratifiedProfile.");
  return profile;
}

}  // namespace

StratifiedFluidCoefficient::StratifiedFluidCoefficient(
    const ProfileFluidState& state, Kind kind, int k, int l)
    : state_(state), profile_(AsStratified(state)), kind_(kind), k_(k), l_(l) {}

real_t StratifiedFluidCoefficient::Eval(ElementTransformation& T,
                                        const IntegrationPoint& ip) {
  if (!state_.Holds(T)) {
    return 0.0;
  }
  const real_t c = state_.Potential(T, ip);
  const real_t J = state_.map ? state_.map->Jacobian(T, ip) : 1.0;
  const StratifiedPressureValue& v = profile_->At(c);
  switch (kind_) {
    case Kind::Gamma:
      return J * v.d_gamma[k_];
    case Kind::GammaLevel:
      return J * v.d_gamma_level[k_];
    default:
      return J * v.d_gamma_gamma(k_, l_);
  }
}

StratifiedFluidStressCoefficient::StratifiedFluidStressCoefficient(
    int dim, const ProfileFluidState& state, int k)
    : MatrixCoefficient(dim), state_(state), profile_(AsStratified(state)),
      k_(k) {}

void StratifiedFluidStressCoefficient::Eval(DenseMatrix& M,
                                            ElementTransformation& T,
                                            const IntegrationPoint& ip) {
  if (!state_.Holds(T)) {
    M.SetSize(height);
    M = 0.0;
    return;
  }
  const real_t c = state_.Potential(T, ip);
  const real_t J = InverseGradient(state_.map, T, ip, F_, M);
  M.Transpose();
  M *= J * profile_->At(c).d_gamma[k_];
}

}  // namespace Calidore
