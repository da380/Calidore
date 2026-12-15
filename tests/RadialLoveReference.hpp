/*
  An independent reference for the static response of a spherically
  symmetric body with a fluid core to a surface mass of one harmonic
  degree, in three dimensions and at first order in the load: the load
  Love numbers, by the radial equations of the linear theory.

  It has nothing of the library's: no referential potential, no
  continuation, no profile and no border. Gravity's potential is the
  one whose Laplacian is 4 pi G rho, g its radial derivative.

  The core (r < a) is a fluid at rest whose density is a function of the
  level, rho_0(r) in the reference. At a degree above zero its mass does
  not change and the perturbation of the potential there is all there is
  of it: the pressure and the density stay functions of the level, the
  change of the density at a point is (rho_0' / g) phi, and

      phi'' + 2 phi' / r - L phi / r^2 = 4 pi G (rho_0' / g) phi,
      L = l (l + 1),

  with the solution regular at the centre, of one free amplitude.

  The shell (a < r < b) is an elastic solid of uniform density about a
  hydrostatic stress, with the Lame moduli of small motions (la, mu),
  functions of the radius: Hooke's law for the change of the Cauchy
  stress at a particle. With the displacement U Y r^ + V grad_1 Y, the
  tractions on a sphere y2 Y r^ + y4 grad_1 Y, y5 = phi and
  y6 = phi' + 4 pi G rho U, the six equations of the first order are
  those of Rhs() below.

  At the wall the fluid presses on the solid along the normal, with the
  change of its pressure at the wall's particle; the potential is
  continuous and so is y6, the wall carrying the fluid's edge with it:

      y2 = rho_f (g U + phi),  y4 = 0,  y5 = phi,
      y6 = phi' + 4 pi G rho_f U,

  rho_f the fluid's density at the wall. Three numbers are free there:
  U, V and the fluid's amplitude. At the surface, under the mass
  sigma Y per unit area:

      y2 = -g sigma,  y4 = 0,  y6 + (l + 1) y5 / b = -4 pi G sigma.

  At degree one a translation of the whole (U = V = d, phi = -g d) meets
  the three with no load, and the three are dependent. The third is then
  replaced by a choice of frame, y5 = 0 at the surface (the frame of the
  centre of mass of the body and its load), and what is left of it is
  returned: it vanishes to the integration's accuracy when the
  equations are right. What does not depend on the frame is U - V and
  phi + g U.
*/

#pragma once

#include <cmath>
#include <functional>
#include <vector>

#include "mfem.hpp"

namespace radial_reference {

struct RadialLoveReference {
  using real_t = mfem::real_t;

  real_t a, b, G;
  // The fluid's density and its derivative along the radius, r <= a.
  std::function<real_t(real_t)> fluid_density, fluid_density_slope;
  real_t rho_shell;
  // The Lame moduli of small motions in the shell.
  std::function<real_t(real_t)> la, mu;
  int steps = 4000;

  struct Response {
    // At the surface, per unit load: the radial and the tangential
    // displacement, the potential's perturbation at the place (the
    // load's own with the body's), and gravity there.
    real_t u, v, phi, gravity;
    // The potential's change at the particle, phi + g u.
    real_t at_particle;
    // At degree one: what is left of the condition the frame replaced,
    // over 4 pi G.
    real_t dependent = 0.0;
  };

  // The core's mass.
  real_t CoreMass() const {
    const int n = 2 * steps;
    const real_t h = a / n;
    real_t sum = 0.0;
    for (int i = 0; i <= n; i++) {
      const real_t r = i * h;
      const real_t w = (i == 0 || i == n) ? 1.0 : (i % 2 ? 4.0 : 2.0);
      sum += w * r * r * fluid_density(r);
    }
    return 4.0 * M_PI * sum * h / 3.0;
  }

  real_t ShellGravity(real_t r, real_t core_mass) const {
    const real_t m =
        core_mass + 4.0 * M_PI * rho_shell * (r * r * r - a * a * a) / 3.0;
    return G * m / (r * r);
  }

  // The fluid's potential, regular at the centre, at the wall: its value
  // and its derivative there (of some amplitude).
  void Core(int l, real_t& phi, real_t& dphi) const {
    const real_t L = l * (l + 1.0);
    // From a small radius, by the first two terms of the series; the
    // potential in units of (r / a)^l.
    const real_t r0 = 1e-3 * a;
    const real_t rho0 = fluid_density(0.0);
    const real_t k0 = 3.0 * fluid_density_slope(r0) / (r0 * rho0);
    const real_t c2 = k0 / (2.0 * (2.0 * l + 3.0));
    real_t y[3] = {std::pow(r0 / a, l) * (1.0 + c2 * r0 * r0),
                   std::pow(r0 / a, l) * (l + (l + 2.0) * c2 * r0 * r0) / r0,
                   4.0 * M_PI * rho0 * r0 * r0 * r0 / 3.0};
    auto rhs = [&](real_t r, const real_t* s, real_t* d) {
      const real_t g = G * s[2] / (r * r);
      d[0] = s[1];
      d[1] = -2.0 * s[1] / r + L * s[0] / (r * r) +
             4.0 * M_PI * G * fluid_density_slope(r) / g * s[0];
      d[2] = 4.0 * M_PI * r * r * fluid_density(r);
    };
    const real_t h = (a - r0) / steps;
    real_t r = r0;
    for (int i = 0; i < steps; i++) {
      real_t k1[3], k2[3], k3[3], k4[3], s[3];
      rhs(r, y, k1);
      for (int j = 0; j < 3; j++) s[j] = y[j] + 0.5 * h * k1[j];
      rhs(r + 0.5 * h, s, k2);
      for (int j = 0; j < 3; j++) s[j] = y[j] + 0.5 * h * k2[j];
      rhs(r + 0.5 * h, s, k3);
      for (int j = 0; j < 3; j++) s[j] = y[j] + h * k3[j];
      rhs(r + h, s, k4);
      for (int j = 0; j < 3; j++) {
        y[j] += h * (k1[j] + 2.0 * k2[j] + 2.0 * k3[j] + k4[j]) / 6.0;
      }
      r += h;
    }
    phi = y[0];
    dphi = y[1];
  }

  // The shell's six equations.
  void Rhs(int l, real_t core_mass, real_t r, const real_t* y,
           real_t* d) const {
    const real_t L = l * (l + 1.0);
    const real_t lam = la(r), m = mu(r), beta = lam + 2.0 * m;
    const real_t rho = rho_shell, g = ShellGravity(r, core_mass);
    const real_t gamma = 2.0 * m * (3.0 * lam + 2.0 * m) / (beta * r * r);
    d[0] = -2.0 * lam / (beta * r) * y[0] + y[1] / beta +
           lam * L / (beta * r) * y[2];
    d[1] = (-4.0 * rho * g / r + 2.0 * gamma) * y[0] -
           4.0 * m / (beta * r) * y[1] + L * (rho * g / r - gamma) * y[2] +
           L / r * y[3] + rho * y[5];
    d[2] = -y[0] / r + y[2] / r + y[3] / m;
    d[3] = (rho * g / r - gamma) * y[0] - lam / (beta * r) * y[1] +
           2.0 * m / (beta * r * r) *
               (lam * (2.0 * L - 1.0) + 2.0 * m * (L - 1.0)) * y[2] -
           3.0 / r * y[3] + rho / r * y[4];
    d[4] = y[5] - 4.0 * M_PI * G * rho * y[0];
    d[5] = 4.0 * M_PI * G * rho * L / r * y[2] + L / (r * r) * y[4] -
           2.0 / r * y[5];
  }

  // The response to the surface mass Y_l per unit area.
  Response Solve(int l) const {
    const real_t core_mass = CoreMass();
    const real_t g_a = ShellGravity(a, core_mass);
    const real_t g_b = ShellGravity(b, core_mass);
    const real_t rho_f = fluid_density(a);
    real_t phi_a, dphi_a;
    Core(l, phi_a, dphi_a);
    // The three solutions from the wall: of the wall's radial and
    // tangential displacement, and of the fluid's amplitude.
    real_t y[3][6] = {
        {1.0, rho_f * g_a, 0.0, 0.0, 0.0, 4.0 * M_PI * G * rho_f},
        {0.0, 0.0, 1.0, 0.0, 0.0, 0.0},
        {0.0, rho_f * phi_a, 0.0, 0.0, phi_a, dphi_a}};
    const real_t h = (b - a) / steps;
    for (int k = 0; k < 3; k++) {
      real_t r = a;
      for (int i = 0; i < steps; i++) {
        real_t k1[6], k2[6], k3[6], k4[6], s[6];
        Rhs(l, core_mass, r, y[k], k1);
        for (int j = 0; j < 6; j++) s[j] = y[k][j] + 0.5 * h * k1[j];
        Rhs(l, core_mass, r + 0.5 * h, s, k2);
        for (int j = 0; j < 6; j++) s[j] = y[k][j] + 0.5 * h * k2[j];
        Rhs(l, core_mass, r + 0.5 * h, s, k3);
        for (int j = 0; j < 6; j++) s[j] = y[k][j] + h * k3[j];
        Rhs(l, core_mass, r + h, s, k4);
        for (int j = 0; j < 6; j++) {
          y[k][j] += h * (k1[j] + 2.0 * k2[j] + 2.0 * k3[j] + k4[j]) / 6.0;
        }
        r += h;
      }
    }
    // The surface's three conditions on the three amplitudes.
    real_t A[3][3], rhs[3] = {-g_b, 0.0, -4.0 * M_PI * G};
    real_t third[3];
    for (int k = 0; k < 3; k++) {
      A[0][k] = y[k][1];
      A[1][k] = y[k][3];
      third[k] = y[k][5] + (l + 1.0) / b * y[k][4];
      A[2][k] = third[k];
    }
    if (l == 1) {
      for (int k = 0; k < 3; k++) {
        A[2][k] = y[k][4];
      }
      rhs[2] = 0.0;
    }
    // Gaussian elimination with pivoting, the rows scaled.
    real_t c[3];
    {
      real_t M[3][4];
      for (int i = 0; i < 3; i++) {
        real_t scale = 0.0;
        for (int k = 0; k < 3; k++) {
          scale = std::max(scale, std::abs(A[i][k]));
        }
        for (int k = 0; k < 3; k++) {
          M[i][k] = A[i][k] / scale;
        }
        M[i][3] = rhs[i] / scale;
      }
      for (int i = 0; i < 3; i++) {
        int pivot = i;
        for (int j = i + 1; j < 3; j++) {
          if (std::abs(M[j][i]) > std::abs(M[pivot][i])) {
            pivot = j;
          }
        }
        for (int k = 0; k < 4; k++) {
          std::swap(M[i][k], M[pivot][k]);
        }
        for (int j = i + 1; j < 3; j++) {
          const real_t f = M[j][i] / M[i][i];
          for (int k = i; k < 4; k++) {
            M[j][k] -= f * M[i][k];
          }
        }
      }
      for (int i = 2; i >= 0; i--) {
        c[i] = M[i][3];
        for (int k = i + 1; k < 3; k++) {
          c[i] -= M[i][k] * c[k];
        }
        c[i] /= M[i][i];
      }
    }
    Response found{0.0, 0.0, 0.0, g_b, 0.0, 0.0};
    real_t left = 4.0 * M_PI * G;
    for (int k = 0; k < 3; k++) {
      found.u += c[k] * y[k][0];
      found.v += c[k] * y[k][2];
      found.phi += c[k] * y[k][4];
      left += c[k] * third[k];
    }
    found.at_particle = found.phi + g_b * found.u;
    if (l == 1) {
      found.dependent = left / (4.0 * M_PI * G);
    }
    return found;
  }
};

}  // namespace radial_reference
