/*
  An independent reference for a spherically symmetric body under a
  uniform surface mass at finite amplitude (note IV, gate G6): a fluid
  core, a solid shell with the quadratic law about a hydrostatic stress,
  in d = 2 (a disc, plane strain) or 3 dimensions.

  It has no potential field, no pull-back and no Bernoulli function. The
  core is a fluid whose pressure and density are related as the profile
  relates them (the profile's level is used only as the parameter of that
  relation, dp = -rho dc): the equations of stellar structure,
      dm/dr = A r^(d-1) rho,     dc/dr = g = 4 pi G m / (A r^(d-1)),
  from the centre until the core's mass is reached. The shell is in
  radial equilibrium of the first Piola-Kirchhoff stress, a particle of
  reference radius R at r(R):
      dP/dR = -(d-1) (P - P_t) / R + rho_B g(r),   dr/dR = lambda_r,
  with P = lambda_r S_r, P_t = lambda_t S_t, lambda_t = r / R,
      S = -p0 1 + Xi : E,  E_r = (lambda_r^2 - 1) / 2,  E_t = (lambda_t^2 - 1) / 2,
  Xi isotropic with Lame moduli (la, mu), and gravity that of the mass
  within the particle, which the deformation does not change. At the
  wall the fluid's pressure acts on the deformed area, P(a) = -p_w
  (r_a / a)^(d-1). At the surface the load's weight, per unit reference
  area: P(b) = -sigma (g(r_b) + g_s / 2), with g the gravity of the body
  and g_s = 4 pi G sigma (b / r_b)^(d-1) the load's own just outside it.
  The load is a shell of mass: its field is nothing inside and g_s
  outside, and the shell itself feels the mean of the two. That term is
  of second order in the load, and without it the comparison is off by
  it (0.7 per cent at a load that moves the surface by 0.4 per cent).
  One unknown, the level at the centre, by shooting on the surface
  condition.

  The reference state (sigma = 0) is the solution with the centre's level
  the profile's lowest: the core's mass and the shell's pressure p0 are
  taken from that solution, so the reference is this calculation's own.

  With an inner core (inner_radius above zero): a uniform solid ball
  within the fluid, of the same law about its own hydrostatic stress.
  The fluid is then integrated from the ball's deformed surface, with
  the ball's mass within, and `centre_level` is the level there. The
  ball is in the same radial equilibrium as the shell, from the centre,
  where the stretch is one number in every direction: that stretch is a
  second unknown, found (within each trial of the first) so that the
  ball's surface carries the fluid's pressure there on its deformed
  area, P(a_i) = -p_i (r_i / a_i)^(d-1).

  With rotation (omega2 above zero), in two dimensions: a disc turning
  in its plane at a steady rate, in the frame that turns with it. The
  centrifugal potential -Omega^2 r^2 / 2 has the circle's symmetry, so
  the problem stays radial: wherever gravity acts on matter it is
  g - Omega^2 r, at the radius the matter has reached. The fluid's level
  is the geopotential's (dc/dr = g - Omega^2 r), the solids' body force
  and reference pressures have the centrifugal part, and so has the
  load's weight. (In three dimensions the centrifugal potential is not
  radial and this has no meaning.)
*/

#pragma once

#include <cmath>
#include <functional>
#include <vector>

#include "mfem.hpp"
#include "Calidore.hpp"

namespace radial_reference {

using mfem::real_t;

struct RadialNonlinearReference {
  int dim;
  real_t a, b, G, rho_shell, la, mu;
  const Calidore::PressureProfile* profile;  // with its datum
  real_t centre_level;                       // of the reference
  int steps = 4000;
  // An inner core: its radius (zero: none) and density.
  real_t inner_radius = 0.0, rho_inner = 0.0;
  // The square of the rate of rotation (two dimensions).
  real_t omega2 = 0.0;

  // Of the reference, filled by Prepare(): the mass within the wall (an
  // inner core's included), the pressure at the wall and at an inner
  // core's surface.
  real_t core_mass = 0.0, wall_pressure = 0.0, inner_pressure = 0.0;

  real_t Area() const { return dim == 2 ? 2.0 * M_PI : 4.0 * M_PI; }
  real_t Gravity(real_t m, real_t r) const {
    return r > 0.0 ? 4.0 * M_PI * G * m / (Area() * std::pow(r, dim - 1))
                   : 0.0;
  }
  // What acts on matter at the radius r: gravity less the centrifugal
  // acceleration.
  real_t Weight(real_t m, real_t r) const {
    return Gravity(m, r) - omega2 * r;
  }
  // The mass within the particle of reference radius R >= a.
  real_t MassWithin(real_t R) const {
    return core_mass +
           rho_shell * Area() * (std::pow(R, dim) - std::pow(a, dim)) / dim;
  }
  // The shell's reference pressure: zero at the surface.
  real_t ShellPressure(real_t R) const {
    const real_t K =
        4.0 * M_PI * G * (core_mass / Area() - rho_shell * std::pow(a, dim) / dim);
    const real_t I1 = dim == 2 ? std::log(b / R) : 1.0 / R - 1.0 / b;
    return rho_shell *
           (K * I1 + 4.0 * M_PI * G * rho_shell * (b * b - R * R) / (2.0 * dim) -
            0.5 * omega2 * (b * b - R * R));
  }

  real_t InnerMass() const {
    return rho_inner * Area() * std::pow(inner_radius, dim) / dim;
  }
  // The inner core's reference pressure.
  real_t BallPressure(real_t R) const {
    return inner_pressure +
           rho_inner * (4.0 * M_PI * G * rho_inner / (2.0 * dim) - 0.5 * omega2) *
               (inner_radius * inner_radius - R * R);
  }

  struct Core {
    real_t radius, level, mass;
  };

  // The fluid from a level at its innermost point (the centre, or an
  // inner core's surface, now at the radius r0): out to a given radius,
  // or (stop at a mass) until that mass is within.
  Core IntegrateCore(real_t c0, bool to_mass, real_t target,
                     real_t r0 = 0.0) const {
    auto rhs = [&](real_t r, real_t c, real_t m, real_t& dc, real_t& dm) {
      dc = Weight(m, r);
      dm = Area() * std::pow(r, dim - 1) * profile->Density(c);
    };
    auto step = [&](real_t r, real_t h, real_t& c, real_t& m) {
      real_t k1c, k1m, k2c, k2m, k3c, k3m, k4c, k4m;
      rhs(r, c, m, k1c, k1m);
      rhs(r + 0.5 * h, c + 0.5 * h * k1c, m + 0.5 * h * k1m, k2c, k2m);
      rhs(r + 0.5 * h, c + 0.5 * h * k2c, m + 0.5 * h * k2m, k3c, k3m);
      rhs(r + h, c + h * k3c, m + h * k3m, k4c, k4m);
      c += h * (k1c + 2 * k2c + 2 * k3c + k4c) / 6.0;
      m += h * (k1m + 2 * k2m + 2 * k3m + k4m) / 6.0;
    };
    const real_t h = (a - r0) / steps;
    real_t r = r0, c = c0, m = InnerMass();
    if (!to_mass) {
      const real_t hh = (target - r0) / steps;
      for (int i = 0; i < steps; i++) {
        step(r, hh, c, m);
        r += hh;
      }
      return {r, c, m};
    }
    for (int i = 0; i < 4 * steps; i++) {
      real_t c1 = c, m1 = m;
      step(r, h, c1, m1);
      if (m1 >= target) {
        // The part of the step that reaches the mass, by bisection.
        real_t lo = 0.0, hi = h;
        for (int it = 0; it < 60; it++) {
          const real_t mid = 0.5 * (lo + hi);
          real_t c2 = c, m2 = m;
          step(r, mid, c2, m2);
          (m2 >= target ? hi : lo) = mid;
        }
        const real_t part = 0.5 * (lo + hi);
        step(r, part, c, m);
        return {r + part, c, m};
      }
      c = c1;
      m = m1;
      r += h;
    }
    MFEM_ABORT("RadialNonlinearReference: the core's mass is not reached.");
    return {0, 0, 0};
  }

  // The reference: its core's mass and the wall's pressure, and the
  // profile's datum that makes the fluid's pressure the shell's there.
  void Prepare(Calidore::PressureProfile& with_datum) {
    const Core core = IntegrateCore(centre_level, false, a, inner_radius);
    core_mass = core.mass;
    wall_pressure = ShellPressure(a);
    with_datum.SetDatum(wall_pressure - with_datum.Pressure0(core.level));
    inner_pressure = with_datum.Pressure(centre_level);
  }

  struct Shell {
    real_t surface_radius, surface_stress, wall_radius, wall_level;
    real_t inner_radius = 0.0, centre_stretch = 1.0;
  };

  // The stretch along the radius that gives the stress P at the
  // tangential stretch lt, and the tangential first Piola-Kirchhoff
  // stress there.
  void Stretch(real_t P, real_t lt, real_t p0, real_t& lr, real_t& Pt) const {
    const real_t Et = 0.5 * (lt * lt - 1.0);
    lr = 1.0;
    for (int it = 0; it < 50; it++) {
      const real_t Er = 0.5 * (lr * lr - 1.0);
      const real_t S = -p0 + la * (Er + (dim - 1) * Et) + 2.0 * mu * Er;
      const real_t f = lr * S - P;
      const real_t df = S + lr * (la + 2.0 * mu) * lr;
      const real_t d = f / df;
      lr -= d;
      if (std::abs(d) < 1e-15) {
        break;
      }
    }
    const real_t Er = 0.5 * (lr * lr - 1.0);
    Pt = lt * (-p0 + la * (Er + (dim - 1) * Et) + 2.0 * mu * Et);
  }

  // The inner core from the stretch at its centre: the radius of its
  // surface and the stress there.
  void IntegrateBall(real_t stretch, real_t& r, real_t& P) const {
    // From a small radius, within which the state is the centre's.
    real_t R = 1e-4 * inner_radius;
    const real_t E0 = 0.5 * (stretch * stretch - 1.0);
    r = stretch * R;
    P = stretch * (-BallPressure(0.0) + (dim * la + 2.0 * mu) * E0);
    auto rhs = [&](real_t R_, real_t r_, real_t P_, real_t& dr, real_t& dP) {
      real_t lr, Pt;
      Stretch(P_, r_ / R_, BallPressure(R_), lr, Pt);
      dr = lr;
      dP = -(dim - 1) * (P_ - Pt) / R_ +
           rho_inner *
               Weight(rho_inner * Area() * std::pow(R_, dim) / dim, r_);
    };
    const real_t h = (inner_radius - R) / steps;
    for (int i = 0; i < steps; i++) {
      real_t k1r, k1p, k2r, k2p, k3r, k3p, k4r, k4p;
      rhs(R, r, P, k1r, k1p);
      rhs(R + 0.5 * h, r + 0.5 * h * k1r, P + 0.5 * h * k1p, k2r, k2p);
      rhs(R + 0.5 * h, r + 0.5 * h * k2r, P + 0.5 * h * k2p, k3r, k3p);
      rhs(R + h, r + h * k3r, P + h * k3p, k4r, k4p);
      r += h * (k1r + 2 * k2r + 2 * k3r + k4r) / 6.0;
      P += h * (k1p + 2 * k2p + 2 * k3p + k4p) / 6.0;
      R += h;
    }
  }

  // The inner core under the fluid's pressure p at its surface: the
  // stretch at its centre, by the secant rule, and its surface's radius.
  void SolveBall(real_t p, real_t& stretch, real_t& radius) const {
    auto residual = [&](real_t l, real_t& r) {
      real_t P;
      IntegrateBall(l, r, P);
      return P + p * std::pow(r / inner_radius, dim - 1);
    };
    real_t r_a, r_b;
    real_t l_a = 1.0, f_a = residual(l_a, r_a);
    real_t l_b = 1.0 - 1e-6, f_b = residual(l_b, r_b);
    for (int it = 0; it < 60 && f_b != f_a; it++) {
      const real_t l_new = l_b - f_b * (l_b - l_a) / (f_b - f_a);
      l_a = l_b;
      f_a = f_b;
      l_b = l_new;
      f_b = residual(l_b, r_b);
      if (std::abs(l_b - l_a) < 1e-15) {
        break;
      }
    }
    stretch = l_b;
    radius = r_b;
  }

  Shell Integrate(real_t c0) const {
    real_t inner = 0.0, stretch = 1.0;
    if (inner_radius > 0.0) {
      SolveBall(profile->Pressure(c0), stretch, inner);
    }
    const Core core = IntegrateCore(c0, true, core_mass, inner);
    real_t r = core.radius;
    real_t P = -profile->Pressure(core.level) *
               std::pow(core.radius / a, dim - 1);
    auto rhs = [&](real_t R, real_t r_, real_t P_, real_t& dr, real_t& dP) {
      real_t lr, Pt;
      Stretch(P_, r_ / R, ShellPressure(R), lr, Pt);
      dr = lr;
      dP = -(dim - 1) * (P_ - Pt) / R + rho_shell * Weight(MassWithin(R), r_);
    };
    const real_t h = (b - a) / steps;
    real_t R = a;
    for (int i = 0; i < steps; i++) {
      real_t k1r, k1p, k2r, k2p, k3r, k3p, k4r, k4p;
      rhs(R, r, P, k1r, k1p);
      rhs(R + 0.5 * h, r + 0.5 * h * k1r, P + 0.5 * h * k1p, k2r, k2p);
      rhs(R + 0.5 * h, r + 0.5 * h * k2r, P + 0.5 * h * k2p, k3r, k3p);
      rhs(R + h, r + h * k3r, P + h * k3p, k4r, k4p);
      r += h * (k1r + 2 * k2r + 2 * k3r + k4r) / 6.0;
      P += h * (k1p + 2 * k2p + 2 * k3p + k4p) / 6.0;
      R += h;
    }
    return {r, P, core.radius, core.level, inner, stretch};
  }

  struct Solution {
    real_t surface_displacement, wall_displacement, centre_level, wall_level;
    int iterations;
    // With an inner core: the displacement of its surface, and the
    // stretch at its centre.
    real_t inner_displacement = 0.0, centre_stretch = 1.0;
  };

  // The state under the surface mass sigma per unit reference area.
  Solution Solve(real_t sigma) const {
    auto residual = [&](real_t c0, Shell& shell) {
      shell = Integrate(c0);
      const real_t own = 4.0 * M_PI * G * sigma *
                         std::pow(b / shell.surface_radius, dim - 1);
      return shell.surface_stress +
             sigma * (Weight(MassWithin(b), shell.surface_radius) +
                      0.5 * own);
    };
    Shell s0, s1;
    real_t c_a = centre_level, f_a = residual(c_a, s0);
    // A first step by a difference at a small change of the level.
    const real_t probe = 1e-6 * std::max(std::abs(centre_level), real_t(1));
    real_t c_b = c_a + probe, f_b = residual(c_b, s1);
    int iterations = 0;
    for (; iterations < 60; iterations++) {
      const real_t c_new = c_b - f_b * (c_b - c_a) / (f_b - f_a);
      c_a = c_b;
      f_a = f_b;
      c_b = c_new;
      f_b = residual(c_b, s1);
      if (std::abs(c_b - c_a) < 1e-14 * std::max(std::abs(c_b), real_t(1))) {
        break;
      }
    }
    return {s1.surface_radius - b, s1.wall_radius - a, c_b, s1.wall_level,
            iterations, s1.inner_radius - inner_radius, s1.centre_stretch};
  }
};

}  // namespace radial_reference
