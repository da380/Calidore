/*
  What the tests of the pressure profile and the reference potential
  share: a radial model on the canned ball with a fluid core
  (data/spherical_fluid_core_buffer_{2d,3d}.mesh: attributes 1 the core,
  2 the mantle, 3 the buffer; radii r_c, 1 and 1.2, or 1.6 in 3-D), its
  radial
  integration, and a mapping of the ball onto itself.

  The model: G = 1, a core of density rho_c (1 - a r^2) under a uniform
  mantle.
*/

#pragma once

#include <cmath>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "mfem.hpp"
#include "Calidore.hpp"
#include "Calidore/detail/fem_factory.hpp"

namespace equilibrium_potential_test {

using namespace mfem;
using namespace Calidore;

constexpr real_t kG = 1.0;
constexpr real_t kRc = 3483.0 / 6371.0;
constexpr real_t kR = 1.0;
constexpr real_t kB = 1.2;  // the outer circle of the 2-D mesh

// The outer radius of the canned mesh: its buffer is 0.2 in 2-D and 0.6
// in 3-D (meshes/aspherical_body.py).
inline real_t OuterRadius(int dim) { return dim == 2 ? kB : 1.6; }
constexpr real_t kRhoC = 2.5;
constexpr real_t kA = 0.6;
constexpr real_t kRhoM = 1.0;

inline std::string CoreMeshFile(int dim) {
  return dim == 2 ? "../data/spherical_fluid_core_buffer_2d.mesh"
                  : "../data/spherical_fluid_core_buffer_3d.mesh";
}

inline int DtNDegree(int dim) { return dim == 2 ? 16 : 8; }

inline real_t CoreDensity(real_t r) { return kRhoC * (1.0 - kA * r * r); }

// The radial problem in d dimensions, Phi' = q / r^(d-1) and
// q' = 4 pi G r^(d-1) rho, by RK4 from the centre with a node at r_c,
// where the density jumps; the central level by shooting on the
// condition at the surface (the potential decays in 3-D and vanishes on
// the outer circle r = kB in 2-D). The core's density is a function of
// the radius and the level.
struct Radial {
  int dim;
  std::function<real_t(real_t, real_t)> rho_core;
  real_t rho_mantle;
  int n = 4000;  // steps in the core, and in the mantle
  std::vector<real_t> phi, q;

  real_t Node(int i) const {
    return i <= n ? kRc * i / n : kRc + (kR - kRc) * (i - n) / n;
  }

  void Rhs(bool core, real_t r, real_t p, real_t qq, real_t& dp,
           real_t& dq) const {
    const real_t w = dim == 3 ? r * r : r;
    dp = r > 0.0 ? qq / w : 0.0;
    dq = 4.0 * M_PI * kG * w * (core ? rho_core(r, p) : rho_mantle);
  }

  real_t Shoot(real_t c0) {
    phi.assign(2 * n + 1, 0.0);
    q.assign(2 * n + 1, 0.0);
    phi[0] = c0;
    for (int i = 0; i < 2 * n; i++) {
      const bool core = i < n;
      const real_t r = Node(i), h = Node(i + 1) - r;
      real_t k1p, k1q, k2p, k2q, k3p, k3q, k4p, k4q;
      Rhs(core, r, phi[i], q[i], k1p, k1q);
      Rhs(core, r + h / 2, phi[i] + h / 2 * k1p, q[i] + h / 2 * k1q, k2p, k2q);
      Rhs(core, r + h / 2, phi[i] + h / 2 * k2p, q[i] + h / 2 * k2q, k3p, k3q);
      Rhs(core, r + h, phi[i] + h * k3p, q[i] + h * k3q, k4p, k4q);
      phi[i + 1] = phi[i] + h / 6 * (k1p + 2 * k2p + 2 * k3p + k4p);
      q[i + 1] = q[i] + h / 6 * (k1q + 2 * k2q + 2 * k3q + k4q);
    }
    const int m = 2 * n;
    return dim == 3 ? phi[m] + q[m] / kR : phi[m] - q[m] * std::log(kR / kB);
  }

  void Solve(real_t c0) {
    real_t c1 = c0 + 0.1, f0 = Shoot(c0), f1 = Shoot(c1);
    for (int it = 0; it < 60 && std::abs(f1) > 1e-14; it++) {
      const real_t c2 = c1 - f1 * (c1 - c0) / (f1 - f0);
      c0 = c1;
      f0 = f1;
      c1 = c2;
      f1 = Shoot(c1);
    }
  }

  real_t Gravity(int i) const {
    const real_t r = Node(i);
    return i == 0 ? 0.0 : q[i] / (dim == 3 ? r * r : r);
  }

  // The core's mass (per unit length in 2-D): q at r_c is G M in 3-D
  // and 2 G M in 2-D.
  real_t CoreMass() const { return q[n] / (dim == 3 ? kG : 2.0 * kG); }

  real_t Potential(real_t r) const {
    const int m = 2 * n;
    if (r >= kR) {
      return dim == 3 ? -q[m] / r : q[m] * std::log(r / kB);
    }
    int i = r < kRc ? static_cast<int>(r / kRc * n)
                    : n + static_cast<int>((r - kRc) / (kR - kRc) * n);
    i = std::min(i, r < kRc ? n - 1 : m - 1);
    const real_t h = Node(i + 1) - Node(i), t = (r - Node(i)) / h, t2 = t * t,
                 t3 = t2 * t;
    return (2 * t3 - 3 * t2 + 1) * phi[i] + (t3 - 2 * t2 + t) * h * Gravity(i) +
           (-2 * t3 + 3 * t2) * phi[i + 1] + (t3 - t2) * h * Gravity(i + 1);
  }
};

// The model in d dimensions, integrated.
inline Radial Model(int dim, real_t rho_mantle = kRhoM) {
  Radial model{dim, [](real_t r, real_t) { return CoreDensity(r); },
               rho_mantle};
  model.Solve(-1.0);
  return model;
}

// The core's profile tabulated from a radial model, evenly in r^2.
inline TabulatedProfile ModelProfile(const Radial& model, int table = 2000) {
  std::vector<real_t> levels, densities;
  for (int i = 0; i <= table; i++) {
    const real_t r = kRc * std::sqrt(static_cast<real_t>(i) / table);
    levels.push_back(model.Potential(r));
    densities.push_back(CoreDensity(r));
  }
  return TabulatedProfile(levels, densities);
}

// A table's fluid with a bulk modulus that is (1 + excess) times the
// neutral one of its density, the excess constant between given levels
// (one more excess than breaks, lowest levels first): a stack of
// layers, neutral where the excess is zero.
class LayeredExcessProfile : public PressureProfile {
 public:
  LayeredExcessProfile(const TabulatedProfile& table,
                       std::vector<real_t> breaks, std::vector<real_t> excess)
      : table_(&table), breaks_(std::move(breaks)), excess_(std::move(excess)) {
    MFEM_VERIFY(excess_.size() == breaks_.size() + 1,
                "LayeredExcessProfile: one more excess than breaks.");
  }
  real_t Pressure0(real_t c) const override { return table_->Pressure0(c); }
  real_t Density(real_t c) const override { return table_->Density(c); }
  real_t DensityDerivative(real_t c) const override {
    return table_->DensityDerivative(c);
  }
  real_t BulkModulus(real_t c) const override {
    size_t j = 0;
    while (j < breaks_.size() && c > breaks_[j]) {
      j++;
    }
    return (1.0 + excess_[j]) * PressureProfile::BulkModulus(c);
  }
  const std::vector<real_t>& Breaks() const { return breaks_; }

 private:
  const TabulatedProfile* table_;
  std::vector<real_t> breaks_, excess_;
};

// A mapping of the ball onto itself that keeps the spheres r = r_c, 1
// and beyond: xi = x f(x), f = 1 + eps s(r) N / r^2 with
// N = x^2 - y^2 + x z and s = sin^2 on the core and on the mantle.
// Returns f and its gradient.
inline real_t Relabel(const Vector& x, Vector& g, real_t eps) {
  const int d = x.Size();
  const real_t r = x.Norml2();
  g = 0.0;
  if (r < 1e-13 || r >= kR) {
    return 1.0;
  }
  const real_t z = d == 3 ? x(2) : 0.0;
  const real_t N = x(0) * x(0) - x(1) * x(1) + x(0) * z;
  const real_t lo = r < kRc ? 0.0 : kRc, w = r < kRc ? kRc : kR - kRc;
  const real_t a = M_PI * (r - lo) / w;
  const real_t s = std::sin(a) * std::sin(a), ds = M_PI / w * std::sin(2 * a);
  const real_t Y = N / (r * r);
  Vector dN(d);
  dN(0) = 2 * x(0) + z;
  dN(1) = -2 * x(1);
  if (d == 3) {
    dN(2) = x(0);
  }
  for (int i = 0; i < d; i++) {
    const real_t dY = dN(i) / (r * r) - 2 * N * x(i) / (r * r * r * r);
    g(i) = eps * (s * dY + ds * Y * x(i) / r);
  }
  return 1.0 + eps * s * Y;
}

inline CallableDiffeomorphism RelabelMap(int dim, real_t eps) {
  return CallableDiffeomorphism(
      dim,
      [=](const Vector& x, Vector& out) {
        Vector g(x.Size());
        const real_t f = Relabel(x, g, eps);
        out.SetSize(x.Size());
        out.Set(f, x);
      },
      [=](const Vector& x, DenseMatrix& F) {
        const int d = x.Size();
        Vector g(d);
        const real_t f = Relabel(x, g, eps);
        F.SetSize(d);
        for (int i = 0; i < d; i++) {
          for (int j = 0; j < d; j++) {
            F(i, j) = (i == j ? f : 0.0) + x(i) * g(j);
          }
        }
      });
}

// The mantle's density on the canned mesh: by attribute.
inline PWConstCoefficient MantleDensity(real_t rho_mantle = kRhoM) {
  Vector values(3);
  values = 0.0;
  values(1) = rho_mantle;
  return PWConstCoefficient(values);
}

// The relative L2 error of a potential against a radial one; under a
// mapping, against the radial potential at the image point.
inline real_t PotentialError(const GridFunction& zeta, const Radial& radial,
                             Diffeomorphism* map = nullptr) {
  std::unique_ptr<Coefficient> exact;
  if (map) {
    exact = std::make_unique<TransformedFunctionCoefficient>(
        *map,
        [&radial](const Vector& x) { return radial.Potential(x.Norml2()); });
  } else {
    exact = std::make_unique<FunctionCoefficient>(
        [&radial](const Vector& x) { return radial.Potential(x.Norml2()); });
  }
  ConstantCoefficient zero(0.0);
  auto ref = Calidore::detail::MakeGridFunction(
      const_cast<FiniteElementSpace*>(zeta.FESpace()));
  ref->ProjectCoefficient(*exact);
  return zeta.ComputeL2Error(*exact) / ref->ComputeL2Error(zero);
}

}  // namespace equilibrium_potential_test
