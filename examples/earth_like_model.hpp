#pragma once

// An Earth-like body of two layers in closed form, and its units.
//
// Units: the Earth's radius, a density of 5000 kg/m^3, and the time that
// makes G one. Then a pressure or a modulus is in units of
// G rho^2 R^2 = 6.77e10 Pa, a potential in G rho R^2, a gravity in
// G rho R = 2.13 m/s^2, and the Earth's rate squared is 0.0159.
//
// The core, a fluid to the centre: PREM's polynomial of the outer core,
// continued inwards. The mantle: a density linear in the radius, its two
// coefficients such that the whole body has the Earth's mean density and
// moment of inertia (which are what its figure answers to, to first
// order); bulk and shear moduli linear in the radius between PREM-like
// values at the core and at the surface.

#include <cmath>
#include <functional>
#include <vector>

namespace earth_like {

struct Units {
  double length = 6.371e6;       // m
  double density = 5000.0;       // kg/m^3
  double G = 6.6743e-11;         // m^3/(kg s^2)
  double Time() const { return 1.0 / std::sqrt(G * density); }             // s
  double Pressure() const { return G * density * density * length * length; }
  double Gravity() const { return G * density * length; }                  // m/s^2
  double Potential() const { return Gravity() * length; }
};

struct Model {
  Units units;
  double core_radius = 3483.0 / 6371.0;
  // The Earth's mean density (kg/m^3), C / M R^2, and rate (rad/s).
  double mean_density = 5513.4, inertia = 0.3307, rate = 7.292115e-5;
  double water = 1000.0 / 5000.0, ice = 917.0 / 5000.0;
  // The moduli at the core's boundary and at the surface, Pa.
  double kappa_core = 6.5e11, kappa_surface = 1.3e11;
  double mu_core = 2.9e11, mu_surface = 0.68e11;
  double mantle_a = 0.0, mantle_b = 0.0;

  Model() { FitMantle(); }

  double CoreDensity(double x) const {
    return (12.5815 + x * (-1.2638 + x * (-3.6426 - 5.5281 * x))) / 5.0;
  }
  double MantleDensity(double x) const { return mantle_a + mantle_b * x; }
  double Density(double x) const {
    return x <= core_radius ? CoreDensity(x) : MantleDensity(x);
  }
  double Kappa(double x) const {
    return Blend(x, kappa_core, kappa_surface) / units.Pressure();
  }
  double Mu(double x) const {
    return Blend(x, mu_core, mu_surface) / units.Pressure();
  }
  double Lambda(double x) const { return Kappa(x) - 2.0 * Mu(x) / 3.0; }
  // The rate squared, and m = Omega^2 R^3 / G M.
  double Omega2() const {
    return rate * rate * units.Time() * units.Time();
  }
  double Mass() const { return 4.0 * M_PI * Moment(2, 0.0, 1.0); }
  double RotationNumber() const { return Omega2() / Mass(); }

  // int rho x^n dx between two radii, by Simpson's rule on each layer.
  double Moment(int n, double lo, double hi) const {
    double sum = 0.0;
    const double cuts[3] = {0.0, core_radius, 1.0};
    for (int layer = 0; layer < 2; layer++) {
      const double a = std::max(lo, cuts[layer]),
                   b = std::min(hi, cuts[layer + 1]);
      if (b <= a) {
        continue;
      }
      const int steps = 2000;
      const double h = (b - a) / steps;
      for (int i = 0; i < steps; i++) {
        const double x0 = a + i * h, x1 = x0 + 0.5 * h, x2 = x0 + h;
        const auto f = [&](double x) {
          // (The layer's own law at its ends.)
          return (layer == 0 ? CoreDensity(x) : MantleDensity(x)) *
                 std::pow(x, n);
        };
        sum += h / 6.0 * (f(x0) + 4.0 * f(x1) + f(x2));
      }
    }
    return sum;
  }

  // The flattening of the surfaces of constant density to first order in
  // the rate: Clairaut's equation in Radau's form,
  //   r eta' + eta^2 - eta - 6 + 6 (rho / rho_mean) (eta + 1) = 0,
  // eta = d ln f / d ln r, zero at the centre, rho_mean the mean density
  // within r; at the surface f = (5 m / 2) / (eta + 2). At the radii
  // asked for.
  std::vector<double> ClairautFlattening(
      const std::vector<double>& radii) const {
    const int steps = 20000;
    std::vector<double> eta(steps + 1, 0.0), x(steps + 1, 0.0),
        inside(steps + 1, 0.0);
    // The mass within each radius, over 4 pi.
    for (int i = 1; i <= steps; i++) {
      x[i] = static_cast<double>(i) / steps;
      const double a = x[i - 1], b = x[i], m = 0.5 * (a + b);
      inside[i] = inside[i - 1] +
                  (b - a) / 6.0 *
                      (Density(a + 1e-14) * a * a + 4.0 * Density(m) * m * m +
                       Density(b - 1e-14) * b * b);
    }
    const auto ratio = [&](int i, double side) {
      // rho / rho_mean at a node, from the side asked for.
      const double mean = 3.0 * inside[i] / (x[i] * x[i] * x[i]);
      return Density(x[i] + side) / mean;
    };
    for (int i = 1; i < steps; i++) {
      // Heun's rule in ln r, the density taken within the step.
      const double h = std::log(x[i + 1] / x[i]);
      const auto slope = [&](double e, double q) {
        return -(e * e - e - 6.0 + 6.0 * q * (e + 1.0));
      };
      const double q0 = ratio(i, 1e-12), q1 = ratio(i + 1, -1e-12);
      const double k0 = slope(eta[i], q0);
      const double k1 = slope(eta[i] + h * k0, q1);
      eta[i + 1] = eta[i] + 0.5 * h * (k0 + k1);
    }
    const double surface = 2.5 * RotationNumber() / (eta[steps] + 2.0);
    // ln f, integrated down from the surface.
    std::vector<double> log_f(steps + 1, 0.0);
    for (int i = steps; i > 1; i--) {
      log_f[i - 1] = log_f[i] - 0.5 * (eta[i] + eta[i - 1]) *
                                    std::log(x[i] / x[i - 1]);
    }
    std::vector<double> f;
    for (const double r : radii) {
      const int i = std::max(1, std::min(steps, static_cast<int>(
                                                    std::lround(r * steps))));
      f.push_back(surface * std::exp(log_f[i]));
    }
    return f;
  }

 private:
  double Blend(double x, double at_core, double at_surface) const {
    const double t = (x - core_radius) / (1.0 - core_radius);
    return at_core + std::min(1.0, std::max(0.0, t)) *
                         (at_surface - at_core);
  }
  // a + b x through the mantle with the body's mass and moment of
  // inertia: with I_n = int rho x^n dx, I_2 = rho_mean / 3 and
  // I_4 = (3 / 2) (C / M R^2) I_2.
  void FitMantle() {
    const double c = core_radius;
    const double I2 = mean_density / units.density / 3.0;
    const double I4 = 1.5 * inertia * I2;
    mantle_a = mantle_b = 0.0;
    const double want_2 = I2 - Moment(2, 0.0, c),
                 want_4 = I4 - Moment(4, 0.0, c);
    const double a11 = (1 - std::pow(c, 3)) / 3, a12 = (1 - std::pow(c, 4)) / 4,
                 a21 = (1 - std::pow(c, 5)) / 5, a22 = (1 - std::pow(c, 6)) / 6;
    const double det = a11 * a22 - a12 * a21;
    mantle_a = (want_2 * a22 - a12 * want_4) / det;
    mantle_b = (a11 * want_4 - a21 * want_2) / det;
  }
};

}  // namespace earth_like
