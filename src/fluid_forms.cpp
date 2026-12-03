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
  const real_t c = state_.Level(T, ip);
  const real_t J = InverseGradient(state_.map, T, ip, F_, M);
  M.Transpose();
  M *= kind_ == Kind::Pressure ? -J * state_.profile->Pressure(c)
                               : J * state_.profile->Density(c);
}

void ProfileFluidGeometricIntegrator::AssembleElementMatrix(
    const FiniteElement& el, ElementTransformation& Trans, DenseMatrix& elmat) {
  const int dof = el.GetDof(), dim = el.GetDim();
  dshape_.SetSize(dof, dim);
  g_.SetSize(dof, dim);
  elmat.SetSize(dof * dim);
  elmat = 0.0;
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
  }
}

void ProfileFluidCouplingIntegrator::AssembleElementMatrix2(
    const FiniteElement& trial_fe, const FiniteElement& test_fe,
    ElementTransformation& Trans, DenseMatrix& elmat) {
  const int trial_dof = trial_fe.GetDof(), test_dof = test_fe.GetDof();
  const int dim = trial_fe.GetDim();
  dshape_.SetSize(trial_dof, dim);
  g_.SetSize(trial_dof, dim);
  shape_.SetSize(test_dof);
  elmat.SetSize(test_dof, trial_dof * dim);
  elmat = 0.0;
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
    trial_fe.CalcPhysDShape(Trans, dshape_);
    mfem::Mult(dshape_, Finv_, g_);
    test_fe.CalcPhysShape(Trans, shape_);
    for (int i = 0; i < dim; i++) {
      for (int a = 0; a < trial_dof; a++) {
        const real_t wg = w * g_(a, i);
        for (int b = 0; b < test_dof; b++) {
          elmat(b, a + i * trial_dof) += wg * shape_(b);
        }
      }
    }
  }
}

}  // namespace Calidore
