/*
  The independent radial reference
  of RadialNonlinearReference.hpp with a stratified core (note IV, gate
  G6 for stage S4).

  In spherical symmetry the particles of the fluid keep their order, so
  the core is a compressible fluid with a given adiabat for each
  particle. With R the reference radius of a particle, r its radius and
  p its pressure,

      dr/dR = (R / r)^(d-1) rho_0(R) / rho(p, R),
      dp/dR = -g rho_0(R) (R / r)^(d-1),  g = 4 pi G m(R) / (A r^(d-1)),

  m(R) the mass within the particle, which the deformation keeps. The
  adiabats are those of note IV (4.3): the bulk modulus a function of
  the pressure alone, so that the density of the particle R at the
  pressure p is

      rho(p, R) = exp(-sigma(R)) rho_base(p),
      rho_base(Pi_0(c)) = rho_0(c) exp(sigma(c)),  d sigma / dc = beta / rho_0,

  continued beyond the pressures of the reference with a bulk modulus
  linear in the pressure. No level, no Bernoulli function and no
  maximisation: sigma is this calculation's own quadrature along its
  own reference state. One unknown, the pressure at the centre, by
  shooting on the surface condition. The shell is the neutral
  reference's.
*/

#pragma once

#include <cmath>
#include <vector>

#include "RadialNonlinearReference.hpp"

namespace radial_reference {

struct RadialStratifiedReference {
  RadialNonlinearReference base;  // the shell, and the reference's core
  real_t b_high = 4.0, b_low = 4.0;  // of the base adiabat's continuation
  int steps = 4000;

  // The reference state of the core on 2 * steps intervals of R (the
  // midpoints of the deformed state's steps are nodes).
  std::vector<real_t> level, mass, sigma;
  real_t p_centre = 0.0, p_wall = 0.0;

  void Prepare(Calidore::PressureProfile& with_datum) {
    base.Prepare(with_datum);
    const auto* profile = base.profile;
    const int n = 2 * steps;
    const real_t h = base.a / n;
    level.assign(n + 1, 0.0);
    mass.assign(n + 1, 0.0);
    sigma.assign(n + 1, 0.0);
    level[0] = base.centre_level;
    auto rhs = [&](real_t r, real_t c, real_t m, real_t& dc, real_t& dm,
                   real_t& ds) {
      dc = base.Gravity(m, r);
      dm = base.Area() * std::pow(r, base.dim - 1) * profile->Density(c);
      ds = profile->Stratification(c) / profile->Density(c) * dc;
    };
    for (int i = 0; i < n; i++) {
      const real_t r = i * h;
      real_t c = level[i], m = mass[i], s = sigma[i];
      real_t k1c, k1m, k1s, k2c, k2m, k2s, k3c, k3m, k3s, k4c, k4m, k4s;
      rhs(r, c, m, k1c, k1m, k1s);
      rhs(r + h / 2, c + h / 2 * k1c, m + h / 2 * k1m, k2c, k2m, k2s);
      rhs(r + h / 2, c + h / 2 * k2c, m + h / 2 * k2m, k3c, k3m, k3s);
      rhs(r + h, c + h * k3c, m + h * k3m, k4c, k4m, k4s);
      level[i + 1] = c + h * (k1c + 2 * k2c + 2 * k3c + k4c) / 6;
      mass[i + 1] = m + h * (k1m + 2 * k2m + 2 * k3m + k4m) / 6;
      sigma[i + 1] = s + h * (k1s + 2 * k2s + 2 * k3s + k4s) / 6;
    }
    p_centre = profile->Pressure(level[0]);
    p_wall = profile->Pressure(level[n]);
  }

  // The base adiabat's density at a pressure.
  real_t BaseDensity(real_t p) const {
    const auto* profile = base.profile;
    const int n = 2 * steps;
    if (p > p_centre) {
      const real_t kappa = profile->BulkModulus(level[0]);
      return profile->Density(level[0]) *
             std::pow(1.0 + b_high * (p - p_centre) / kappa, 1.0 / b_high);
    }
    if (p < p_wall) {
      const real_t kappa = profile->BulkModulus(level[n]);
      const real_t z = 1.0 + b_low * (p - p_wall) / kappa;
      return z <= 0.0 ? 0.0
                      : profile->Density(level[n]) * std::exp(sigma[n]) *
                            std::pow(z, 1.0 / b_low);
    }
    // The reference node interval holding the pressure, then the level
    // within it by Newton's method on the profile, sigma linear between
    // the nodes' (its error is of the square of a small interval).
    int lo = 0, hi = n;
    while (hi - lo > 1) {
      const int mid = (lo + hi) / 2;
      (profile->Pressure(level[mid]) >= p ? lo : hi) = mid;
    }
    real_t c = 0.5 * (level[lo] + level[hi]);
    for (int it = 0; it < 40; it++) {
      const real_t d = (profile->Pressure(c) - p) / profile->Density(c);
      c += d;  // dPi/dc = -rho
      if (std::abs(d) < 1e-15 * std::max(real_t(1), std::abs(c))) {
        break;
      }
    }
    const real_t t = (c - level[lo]) / (level[hi] - level[lo]);
    // Cubic in the level through the nodes' sigma and slopes.
    const auto slope = [&](int i) {
      return profile->Stratification(level[i]) / profile->Density(level[i]);
    };
    const real_t dc = level[hi] - level[lo], t2 = t * t, t3 = t2 * t;
    const real_t s = (2 * t3 - 3 * t2 + 1) * sigma[lo] +
                     (t3 - 2 * t2 + t) * dc * slope(lo) +
                     (-2 * t3 + 3 * t2) * sigma[hi] +
                     (t3 - t2) * dc * slope(hi);
    return profile->Density(c) * std::exp(s);
  }

  struct Core {
    real_t radius, pressure;
  };

  // The deformed core from a pressure at the centre, to the wall.
  Core IntegrateCore(real_t pc) const {
    const auto* profile = base.profile;
    const int d = base.dim;
    const real_t h = base.a / steps;
    // The centre: a uniform stretch, the cube (square) root of the
    // ratio of the densities there.
    const real_t stretch0 =
        std::pow(profile->Density(level[0]) / BaseDensity(pc), 1.0 / d);
    auto rhs = [&](int node, real_t r, real_t p, real_t& dr, real_t& dp) {
      const real_t R = node * (base.a / (2 * steps));
      const real_t rho0 = profile->Density(level[node]);
      const real_t rho = std::exp(-sigma[node]) * BaseDensity(p);
      if (node == 0) {
        dr = stretch0;
        dp = 0.0;
        return;
      }
      const real_t ratio = std::pow(R / r, d - 1);
      dr = ratio * rho0 / rho;
      dp = -base.Gravity(mass[node], r) * rho0 * ratio;
    };
    real_t r = 0.0, p = pc;
    for (int i = 0; i < steps; i++) {
      real_t k1r, k1p, k2r, k2p, k3r, k3p, k4r, k4p;
      rhs(2 * i, r, p, k1r, k1p);
      rhs(2 * i + 1, r + h / 2 * k1r, p + h / 2 * k1p, k2r, k2p);
      rhs(2 * i + 1, r + h / 2 * k2r, p + h / 2 * k2p, k3r, k3p);
      rhs(2 * i + 2, r + h * k3r, p + h * k3p, k4r, k4p);
      r += h * (k1r + 2 * k2r + 2 * k3r + k4r) / 6;
      p += h * (k1p + 2 * k2p + 2 * k3p + k4p) / 6;
    }
    return {r, p};
  }

  struct Shell {
    real_t surface_radius, surface_stress, wall_radius;
  };

  Shell Integrate(real_t pc) const {
    const Core core = IntegrateCore(pc);
    const int d = base.dim;
    real_t r = core.radius;
    real_t P = -core.pressure * std::pow(core.radius / base.a, d - 1);
    auto rhs = [&](real_t R, real_t r_, real_t P_, real_t& dr, real_t& dP) {
      real_t lr, Pt;
      base.Stretch(P_, r_ / R, base.ShellPressure(R), lr, Pt);
      dr = lr;
      dP = -(d - 1) * (P_ - Pt) / R +
           base.rho_shell * base.Gravity(base.MassWithin(R), r_);
    };
    const real_t h = (base.b - base.a) / steps;
    real_t R = base.a;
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
    return {r, P, core.radius};
  }

  struct Solution {
    real_t surface_displacement, wall_displacement, centre_pressure;
    int iterations;
  };

  Solution Solve(real_t load) const {
    const int d = base.dim;
    auto residual = [&](real_t pc, Shell& shell) {
      shell = Integrate(pc);
      const real_t own = 4.0 * M_PI * base.G * load *
                         std::pow(base.b / shell.surface_radius, d - 1);
      return shell.surface_stress +
             load * (base.Gravity(base.MassWithin(base.b),
                                  shell.surface_radius) +
                     0.5 * own);
    };
    Shell s0, s1;
    real_t p_a = p_centre, f_a = residual(p_a, s0);
    real_t p_b = p_a * (1.0 + 1e-6), f_b = residual(p_b, s1);
    int iterations = 0;
    for (; iterations < 60; iterations++) {
      const real_t p_new = p_b - f_b * (p_b - p_a) / (f_b - f_a);
      p_a = p_b;
      f_a = f_b;
      p_b = p_new;
      f_b = residual(p_b, s1);
      if (std::abs(p_b - p_a) < 1e-14 * std::abs(p_b)) {
        break;
      }
    }
    return {s1.surface_radius - base.b, s1.wall_radius - base.a, p_b,
            iterations};
  }
};

}  // namespace radial_reference
