/*
  An independent reference for a spherically symmetric body with a fluid
  core under a uniform surface mass at finite amplitude, its shell a
  Maxwell body: the radial calculation of RadialNonlinearReference.hpp
  with a branch in shear that relaxes.

  The shell's law is the material Maxwell law in radial symmetry. With
  E_r and E_t the radial and tangential Green strains, tr = E_r +
  (d - 1) E_t and the deviator's parts D_r = E_r - tr / d,
  D_t = E_t - tr / d, and with the branch's viscous strain (v_r, v_t),
  trace-free,

      S_r = -p0 + la tr + 2 mu E_r + 2 mu_b (D_r - v_r),
      S_t = -p0 + la tr + 2 mu E_t + 2 mu_b (D_t - v_t),
      dv/dt = (D - v) / tau,

  (la, mu) the long-term moduli. A stage of weight h from the history
  (a_r, a_t) has v = (a + k D) / (1 + k), k = h / tau, so that the
  stress is the above with mu_b / (1 + k) for mu_b and a for v: a static
  problem of the kind the elastic reference solves, with a stress at no
  strain that varies along the radius and is not a pressure.

  The history is at nodes of the reference radius, many and evenly
  spaced, and the shell is integrated on those nodes by Heun's rule,
  which asks for the history at nodes alone; the core is the elastic
  reference's, and so are the conditions at the wall and at the surface
  and the shooting on the centre's level. Nothing of the library's
  stage, of its quadrature points or of its Newton's method is here.
*/

#pragma once

#include <cmath>
#include <vector>

#include "RadialNonlinearReference.hpp"

namespace radial_reference {

struct RadialRelaxationReference {
  // The core, the reference state and the surface's condition (its own
  // moduli are not used).
  RadialNonlinearReference base;
  // The long-term Lame moduli, the branch's shear modulus and its
  // relaxation time.
  real_t la, mu, mu_branch, tau;
  int nodes = 20001;

  // The branch's viscous strain at the nodes.
  std::vector<real_t> history_r, history_t;

  void Prepare(Calidore::PressureProfile& with_datum) {
    base.Prepare(with_datum);
    history_r.assign(nodes, 0.0);
    history_t.assign(nodes, 0.0);
  }

  struct State {
    real_t surface_displacement, wall_displacement;
  };

  // The stage of weight h from the history, under the surface mass
  // sigma. With `keep` the stage's viscous strains become the history.
  State Stage(real_t sigma, real_t h, bool keep) {
    const int d = base.dim;
    const real_t k = h / tau, mu_b = mu_branch / (1.0 + k);
    const real_t step = (base.b - base.a) / (nodes - 1);

    // At the node j, with the tangential stretch lt and the radial
    // first Piola-Kirchhoff stress P: the radial stretch and the
    // tangential stress.
    auto stretch = [&](int j, real_t R, real_t P, real_t lt, real_t& lr,
                       real_t& Pt) {
      const real_t p0 = base.ShellPressure(R);
      const real_t Et = 0.5 * (lt * lt - 1.0);
      auto radial = [&](real_t Er) {
        const real_t tr = Er + (d - 1) * Et;
        return -p0 + la * tr + 2.0 * mu * Er +
               2.0 * mu_b * (Er - tr / d - history_r[j]);
      };
      lr = 1.0;
      for (int it = 0; it < 60; it++) {
        const real_t S = radial(0.5 * (lr * lr - 1.0));
        const real_t slope = la + 2.0 * mu + 2.0 * mu_b * (1.0 - 1.0 / d);
        const real_t correction = (lr * S - P) / (S + lr * slope * lr);
        lr -= correction;
        if (std::abs(correction) < 1e-15) {
          break;
        }
      }
      const real_t Er = 0.5 * (lr * lr - 1.0), tr = Er + (d - 1) * Et;
      Pt = lt * (-p0 + la * tr + 2.0 * mu * Et +
                 2.0 * mu_b * (Et - tr / d - history_t[j]));
    };

    struct Shot {
      real_t surface_radius, surface_stress, wall_radius;
    };
    auto shoot = [&](real_t c0) {
      const auto core = base.IntegrateCore(c0, true, base.core_mass);
      real_t r = core.radius;
      real_t P = -base.profile->Pressure(core.level) *
                 std::pow(core.radius / base.a, d - 1);
      auto rhs = [&](int j, real_t r_, real_t P_, real_t& dr, real_t& dP) {
        const real_t R = base.a + j * step;
        real_t lr, Pt;
        stretch(j, R, P_, r_ / R, lr, Pt);
        dr = lr;
        dP = -(d - 1) * (P_ - Pt) / R +
             base.rho_shell * base.Weight(base.MassWithin(R), r_);
      };
      // Heun's rule from node to node.
      for (int j = 0; j < nodes - 1; j++) {
        real_t dr0, dP0, dr1, dP1;
        rhs(j, r, P, dr0, dP0);
        rhs(j + 1, r + step * dr0, P + step * dP0, dr1, dP1);
        r += 0.5 * step * (dr0 + dr1);
        P += 0.5 * step * (dP0 + dP1);
      }
      return Shot{r, P, core.radius};
    };
    auto residual = [&](real_t c0, Shot& shot) {
      shot = shoot(c0);
      const real_t own = 4.0 * M_PI * base.G * sigma *
                         std::pow(base.b / shot.surface_radius, d - 1);
      return shot.surface_stress +
             sigma * (base.Weight(base.MassWithin(base.b),
                                  shot.surface_radius) +
                      0.5 * own);
    };
    Shot s0, s1;
    real_t c_a = base.centre_level, f_a = residual(c_a, s0);
    const real_t probe =
        1e-6 * std::max(std::abs(base.centre_level), real_t(1));
    real_t c_b = c_a + probe, f_b = residual(c_b, s1);
    for (int it = 0; it < 60 && f_b != f_a; it++) {
      const real_t c_new = c_b - f_b * (c_b - c_a) / (f_b - f_a);
      c_a = c_b;
      f_a = f_b;
      c_b = c_new;
      f_b = residual(c_b, s1);
      if (std::abs(c_b - c_a) <
          1e-14 * std::max(std::abs(c_b), real_t(1))) {
        break;
      }
    }
    if (keep) {
      // One more pass, for the strains at the nodes from the solution's
      // own values there.
      const auto core = base.IntegrateCore(c_b, true, base.core_mass);
      real_t r = core.radius;
      real_t P = -base.profile->Pressure(core.level) *
                 std::pow(core.radius / base.a, d - 1);
      std::vector<real_t> new_r(nodes), new_t(nodes);
      for (int j = 0; j < nodes; j++) {
        const real_t R = base.a + j * step;
        real_t lr, Pt;
        stretch(j, R, P, r / R, lr, Pt);
        const real_t Er = 0.5 * (lr * lr - 1.0);
        const real_t Et = 0.5 * (r * r / (R * R) - 1.0);
        const real_t tr = Er + (d - 1) * Et;
        new_r[j] = (history_r[j] + k * (Er - tr / d)) / (1.0 + k);
        new_t[j] = (history_t[j] + k * (Et - tr / d)) / (1.0 + k);
        if (j < nodes - 1) {
          const real_t dr0 = lr;
          const real_t dP0 =
              -(d - 1) * (P - Pt) / R +
              base.rho_shell * base.Weight(base.MassWithin(R), r);
          const real_t R1 = R + step;
          real_t lr1, Pt1;
          stretch(j + 1, R1, P + step * dP0, (r + step * dr0) / R1, lr1, Pt1);
          const real_t dP1 =
              -(d - 1) * (P + step * dP0 - Pt1) / R1 +
              base.rho_shell *
                  base.Weight(base.MassWithin(R1), r + step * dr0);
          r += 0.5 * step * (dr0 + lr1);
          P += 0.5 * step * (dP0 + dP1);
        }
      }
      history_r = new_r;
      history_t = new_t;
    }
    return State{s1.surface_radius - base.b, s1.wall_radius - base.a};
  }
};

}  // namespace radial_reference
