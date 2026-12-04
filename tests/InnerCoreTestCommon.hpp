/*
  What the tests of the equilibrium state with an inner core share: the
  radial model on the canned three-layer balls with a buffer
  (data/earth_innercore_{2d,3d}.msh: attributes 1 the inner core, 2 the
  outer core, 3 the mantle, 4 the buffer), its profile, the solids'
  density, and the mesh with the inner core moved off the centre.

  The model, G = 1: a uniform inner core, an outer core of density
  rho_c (1 - a r^2) given by its pressure profile, a uniform mantle.
*/

#pragma once

#include <cmath>
#include <numbers>
#include <vector>

#include "mfem.hpp"
#include "Calidore.hpp"

namespace inner_core_test {

using namespace mfem;
using namespace Calidore;

constexpr real_t kG = 1.0;
constexpr real_t kRi = 0.19306231360853868, kRc = 0.5466959660963742;
constexpr real_t kR = 1.0, kB = 1.2;
constexpr real_t kRhoC = 2.5, kA = 0.6, kRhoM = 1.0;

inline real_t FluidDensity(real_t r) { return kRhoC * (1.0 - kA * r * r); }

// The radial model: density, gravity, potential and hydrostatic
// pressure on a grid with nodes at the interfaces.
struct Radial {
  int dim;
  real_t rho_inner;
  int n = 4000;  // intervals in each layer
  std::vector<real_t> r, g, phi, p;

  real_t Density(int layer, real_t x) const {
    return layer == 0 ? rho_inner : (layer == 1 ? FluidDensity(x) : kRhoM);
  }
  static real_t Edge(int k) {
    const real_t e[4] = {0.0, kRi, kRc, kR};
    return e[k];
  }

  Radial(int dim_, real_t rho_inner_) : dim(dim_), rho_inner(rho_inner_) {
    const int m = 3 * n;
    r.resize(m + 1);
    g.assign(m + 1, 0.0);
    phi.assign(m + 1, 0.0);
    p.assign(m + 1, 0.0);
    for (int i = 0; i <= m; i++) {
      const int layer = std::min(i / n, 2);
      r[i] = Edge(layer) +
             (Edge(layer + 1) - Edge(layer)) * (i - layer * n) / n;
    }
    // q = int 4 pi G rho r^(d-1) dr (Simpson by intervals); g = q / r^(d-1).
    const auto w = [&](real_t x) { return dim == 3 ? x * x : x; };
    real_t q = 0.0;
    for (int i = 0; i < m; i++) {
      const int layer = i / n;
      const real_t a = r[i], b = r[i + 1], c = 0.5 * (a + b);
      q += 4.0 * std::numbers::pi * kG * (b - a) / 6.0 *
           (Density(layer, a) * w(a) + 4.0 * Density(layer, c) * w(c) +
            Density(layer, b) * w(b));
      g[i + 1] = q / w(b);
    }
    // The potential: zero at infinity (3-D) or on the outer circle (2-D).
    phi[m] = dim == 3 ? -q / kR : q * std::log(kR / kB);
    for (int i = m; i > 0; i--) {
      phi[i - 1] = phi[i] - 0.5 * (g[i] + g[i - 1]) * (r[i] - r[i - 1]);
    }
    // The pressure: zero at the surface.
    for (int i = m; i > 0; i--) {
      const int layer = (i - 1) / n;
      p[i - 1] = p[i] + 0.5 * (Density(layer, r[i]) * g[i] +
                               Density(layer, r[i - 1]) * g[i - 1]) *
                            (r[i] - r[i - 1]);
    }
  }

  real_t At(const std::vector<real_t>& v, real_t x) const {
    if (x >= kR) {
      return v.back();
    }
    const int layer = x < kRi ? 0 : (x < kRc ? 1 : 2);
    const real_t t =
        (x - Edge(layer)) / (Edge(layer + 1) - Edge(layer)) * n;
    const int i = std::min(layer * n + static_cast<int>(t), (layer + 1) * n - 1);
    const real_t s = (x - r[i]) / (r[i + 1] - r[i]);
    return v[i] + s * (v[i + 1] - v[i]);
  }
  real_t Potential(real_t x) const {
    if (x >= kR) {
      const real_t q = g.back() * (dim == 3 ? kR * kR : kR);
      return dim == 3 ? -q / x : q * std::log(x / kB);
    }
    return At(phi, x);
  }
  real_t Pressure(real_t x) const { return x >= kR ? 0.0 : At(p, x); }
  // The fluid's mass: q's increment over the shell.
  real_t FluidMass() const {
    const auto w = [&](int i) { return dim == 3 ? r[i] * r[i] : r[i]; };
    return (g[2 * n] * w(2 * n) - g[n] * w(n)) / (dim == 3 ? kG : 2.0 * kG);
  }
};

// The fluid's profile from the radial model, evenly in r^2 across the
// shell.
inline TabulatedProfile ShellProfile(const Radial& model) {
  std::vector<real_t> levels, densities;
  const int table = 2000;
  for (int i = 0; i <= table; i++) {
    const real_t x = std::sqrt(kRi * kRi +
                               (kRc * kRc - kRi * kRi) * i / table);
    levels.push_back(model.Potential(x));
    densities.push_back(FluidDensity(x));
  }
  return TabulatedProfile(levels, densities);
}

// The solids' density by attribute.
class SolidDensity : public Coefficient {
 public:
  explicit SolidDensity(real_t rho_inner) : rho_inner_(rho_inner) {}
  real_t Eval(ElementTransformation& T, const IntegrationPoint&) override {
    return T.Attribute == 1 ? rho_inner_ : (T.Attribute == 3 ? kRhoM : 0.0);
  }

 private:
  real_t rho_inner_;
};

// The inner core moved by `shift` along x, the fluid following by a
// taper to nothing at the outer wall: where a point goes.
inline void MoveInnerCore(real_t shift, const Vector& x, Vector& y) {
  const real_t r = x.Norml2();
  real_t t = r <= kRi ? 1.0 : (r >= kRc ? 0.0 : (kRc - r) / (kRc - kRi));
  t = t * t * (3.0 - 2.0 * t);
  y = x;
  y(0) += shift * t;
}

// The mesh, with the inner core moved by `shift` in its nodes.
inline Mesh LoadMesh(int dim, int refinements, real_t shift) {
  Mesh mesh(dim == 2 ? "../data/earth_innercore_2d.msh"
                     : "../data/earth_innercore_3d.msh",
            1, 1);
  for (int l = 0; l < refinements; l++) {
    mesh.UniformRefinement();
  }
  if (shift != 0.0) {
    mesh.EnsureNodes();
    VectorFunctionCoefficient move(dim, [=](const Vector& x, Vector& y) {
      MoveInnerCore(shift, x, y);
    });
    mesh.Transform(move);
  }
  return mesh;
}

}  // namespace inner_core_test
