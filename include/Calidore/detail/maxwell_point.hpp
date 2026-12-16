/**
 * @file maxwell_point.hpp
 * @brief The material Maxwell law at a point, on plain arrays.
 *
 * The physics of MaxwellLaw (internal_variable_law.hpp) written once, as
 * functions of a point's numbers that touch nothing but the arrays they
 * are given: the law's methods at a point call them, and so does its
 * stage at all the points of a rule at once
 * (MaxwellLaw::StageAtPoints()), in a loop over the points. They are
 * marked for a device, so that such a loop can be an mfem::forall in a
 * source compiled for one; nothing here is.
 *
 * A point's parameters: the long-term tensor @p c_infinity and each
 * branch's tensor in @p c, Mandel matrices of n_s by n_s by columns;
 * the equilibrium stress @p t0, a Mandel vector, or null for none; each
 * branch's projection on its range in @p range, likewise by columns
 * (the identity, or the deviator for a branch in shear); each branch's
 * relaxation time in @p tau. Internal variables are the branches'
 * viscous strains one after another, n = branches * n_s numbers;
 * matrices with a row or a column for each of them are by columns.
 */

#pragma once

#include "mfem.hpp"

namespace Calidore::detail::maxwell_point {

/// The most branches the functions below hold on their stack.
constexpr int kMaxBranches = 8;
constexpr int kMaxStrain = 6;

/**
 * @brief The energy, with the stress and the derivatives asked for (a
 * null pointer: not computed): @p dS_de n_s by n_s, @p dS_dalpha n_s by
 * n, @p dW_dalpha n.
 */
MFEM_HOST_DEVICE inline mfem::real_t Energy(
    int ns, int branches, const mfem::real_t* c_infinity,
    const mfem::real_t* t0, const mfem::real_t* c, const mfem::real_t* e,
    const mfem::real_t* alpha, mfem::real_t* S, mfem::real_t* dS_de,
    mfem::real_t* dS_dalpha, mfem::real_t* dW_dalpha) {
  mfem::real_t stress[kMaxStrain], difference[kMaxStrain];
  mfem::real_t branch_stress[kMaxStrain];
  for (int i = 0; i < ns; i++) {
    stress[i] = 0.0;
  }
  for (int j = 0; j < ns; j++) {
    for (int i = 0; i < ns; i++) {
      stress[i] += c_infinity[i + j * ns] * e[j];
    }
  }
  mfem::real_t energy = 0.0;
  for (int i = 0; i < ns; i++) {
    energy += stress[i] * e[i];
  }
  energy *= 0.5;
  if (t0) {
    for (int i = 0; i < ns; i++) {
      energy += t0[i] * e[i];
      stress[i] += t0[i];
    }
  }
  if (dS_de) {
    for (int i = 0; i < ns * ns; i++) {
      dS_de[i] = c_infinity[i];
    }
  }
  for (int k = 0; k < branches; k++) {
    const mfem::real_t* ck = c + k * ns * ns;
    for (int i = 0; i < ns; i++) {
      difference[i] = e[i] - alpha[k * ns + i];
      branch_stress[i] = 0.0;
    }
    for (int j = 0; j < ns; j++) {
      for (int i = 0; i < ns; i++) {
        branch_stress[i] += ck[i + j * ns] * difference[j];
      }
    }
    mfem::real_t stored = 0.0;
    for (int i = 0; i < ns; i++) {
      stored += branch_stress[i] * difference[i];
      stress[i] += branch_stress[i];
    }
    energy += 0.5 * stored;
    if (dS_de) {
      for (int i = 0; i < ns * ns; i++) {
        dS_de[i] += ck[i];
      }
    }
    if (dW_dalpha) {
      for (int i = 0; i < ns; i++) {
        dW_dalpha[k * ns + i] = -branch_stress[i];
      }
    }
    if (dS_dalpha) {
      for (int j = 0; j < ns; j++) {
        for (int i = 0; i < ns; i++) {
          dS_dalpha[i + (k * ns + j) * ns] = -ck[i + j * ns];
        }
      }
    }
  }
  if (S) {
    for (int i = 0; i < ns; i++) {
      S[i] = stress[i];
    }
  }
  return energy;
}

/**
 * @brief The rate, each branch's the projection on its range of the
 * strain less its viscous strain, over its time; with @p drate_de (n by
 * n_s) and @p drate_dalpha (n by n) where asked.
 */
MFEM_HOST_DEVICE inline void Rate(
    int ns, int branches, const mfem::real_t* range, const mfem::real_t* tau,
    const mfem::real_t* e, const mfem::real_t* alpha, mfem::real_t* rate,
    mfem::real_t* drate_de, mfem::real_t* drate_dalpha) {
  const int n = branches * ns;
  if (drate_dalpha) {
    for (int i = 0; i < n * n; i++) {
      drate_dalpha[i] = 0.0;
    }
  }
  for (int k = 0; k < branches; k++) {
    const mfem::real_t* pk = range + k * ns * ns;
    const mfem::real_t over_tau = 1.0 / tau[k];
    for (int i = 0; i < ns; i++) {
      mfem::real_t value = 0.0;
      for (int j = 0; j < ns; j++) {
        const mfem::real_t p = pk[i + j * ns];
        value += p * (e[j] - alpha[k * ns + j]);
        if (drate_de) {
          drate_de[(k * ns + i) + j * n] = p * over_tau;
        }
        if (drate_dalpha) {
          drate_dalpha[(k * ns + i) + (k * ns + j) * n] = -p * over_tau;
        }
      }
      rate[k * ns + i] = value * over_tau;
    }
  }
}

/**
 * @brief The stage @f$\alpha = a + h\,\mathcal A(\mathbf E, \alpha)@f$
 * in closed form: on a branch's range @f$(a + h_k\mathbf E)/(1 + h_k)@f$
 * with @f$h_k = h/\tau_k@f$, and off it the start, which the rate
 * leaves. With @p dalpha_de (n by n_s) where asked.
 */
MFEM_HOST_DEVICE inline void Stage(
    int ns, int branches, const mfem::real_t* range, const mfem::real_t* tau,
    mfem::real_t h, const mfem::real_t* e, const mfem::real_t* start,
    mfem::real_t* alpha, mfem::real_t* dalpha_de) {
  const int n = branches * ns;
  for (int k = 0; k < branches; k++) {
    const mfem::real_t* pk = range + k * ns * ns;
    const mfem::real_t hk = h / tau[k];
    for (int i = 0; i < ns; i++) {
      mfem::real_t on_range = 0.0, start_on_range = 0.0;
      for (int j = 0; j < ns; j++) {
        const mfem::real_t p = pk[i + j * ns];
        on_range += p * (start[k * ns + j] + hk * e[j]);
        start_on_range += p * start[k * ns + j];
        if (dalpha_de) {
          dalpha_de[(k * ns + i) + j * n] = p * hk / (1.0 + hk);
        }
      }
      alpha[k * ns + i] =
          start[k * ns + i] - start_on_range + on_range / (1.0 + hk);
    }
  }
}

/**
 * @brief A stage whole: its internal variables, and where asked the
 * stress there and the consistent tangent
 * @f$\partial\mathbf S/\partial\mathbf E + (\partial\mathbf S/
 * \partial\alpha)(\partial\alpha/\partial\mathbf E)@f$. Returns the
 * energy. At most kMaxBranches branches.
 */
MFEM_HOST_DEVICE inline mfem::real_t StageWithStress(
    int ns, int branches, const mfem::real_t* c_infinity,
    const mfem::real_t* t0, const mfem::real_t* c, const mfem::real_t* range,
    const mfem::real_t* tau, mfem::real_t h, const mfem::real_t* e,
    const mfem::real_t* start, mfem::real_t* alpha, mfem::real_t* S,
    mfem::real_t* tangent) {
  const int n = branches * ns;
  mfem::real_t dalpha_de[kMaxBranches * kMaxStrain * kMaxStrain];
  mfem::real_t dS_dalpha[kMaxBranches * kMaxStrain * kMaxStrain];
  Stage(ns, branches, range, tau, h, e, start, alpha,
        tangent ? dalpha_de : nullptr);
  const mfem::real_t energy =
      Energy(ns, branches, c_infinity, t0, c, e, alpha, S, tangent,
             tangent ? dS_dalpha : nullptr, nullptr);
  if (tangent) {
    for (int j = 0; j < ns; j++) {
      for (int i = 0; i < ns; i++) {
        mfem::real_t through = 0.0;
        for (int m = 0; m < n; m++) {
          through += dS_dalpha[i + m * ns] * dalpha_de[m + j * n];
        }
        tangent[i + j * ns] += through;
      }
    }
  }
  return energy;
}

}  // namespace Calidore::detail::maxwell_point
