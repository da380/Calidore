/**
 * @file spatial_potential.hpp
 * @brief A potential given in space, which acts on matter where the
 * matter is: the centrifugal potential of a steadily rotating frame, or
 * any applied potential of that kind.
 *
 * Such a potential @f$\psi(\mathbf x)@f$ is a function of position, not
 * a field of the problem: it has no equation, and is added to the
 * gravitational potential wherever that acts on matter (the solid's
 * weight, a fluid's level, a load's weight), at the place the matter
 * has reached. At a displaced configuration it is therefore read at
 * @f$\boldsymbol\varphi(\mathbf X)@f$, and its gradient and Hessian
 * enter the first and second variations in the displacement.
 */

#pragma once

#include <array>

#include "mfem.hpp"
#include "Calidore/mappings.hpp"

namespace Calidore {

/** @brief A function of position with its first and second
 * derivatives. */
class SpatialPotential {
 public:
  virtual ~SpatialPotential() = default;
  virtual mfem::real_t Value(const mfem::Vector& x) const = 0;
  virtual void Gradient(const mfem::Vector& x, mfem::Vector& g) const = 0;
  virtual void Hessian(const mfem::Vector& x, mfem::DenseMatrix& H) const = 0;
  /** @brief The third derivative on two vectors, the vector
   * @f$\partial_i\partial_j\partial_k\psi\,a_i b_j@f$: what the third
   * variation of a term with the potential in it asks for. A potential
   * need not write it: here it is by central differences of Hessian()
   * along @p a, over 1e-5 of one more than the place's size. A potential
   * that has it in closed form overrides this, and one whose Hessian()
   * is the same everywhere says so (HessianDependsOnPlace()) and is not
   * asked. */
  virtual void ThirdDerivative(const mfem::Vector& x, const mfem::Vector& a,
                               const mfem::Vector& b, mfem::Vector& out) const {
    out.SetSize(x.Size());
    out = 0.0;
    const mfem::real_t along = a.Norml2();
    if (!(along > 0.0)) {
      return;
    }
    const mfem::real_t h = 1e-5 * (1.0 + x.Norml2());
    mfem::Vector moved(x);
    mfem::DenseMatrix plus(x.Size()), minus(x.Size());
    moved.Add(h / along, a);
    Hessian(moved, plus);
    moved = x;
    moved.Add(-h / along, a);
    Hessian(moved, minus);
    plus -= minus;
    plus.Mult(b, out);
    out *= 0.5 * along / h;
  }
  virtual bool HessianDependsOnPlace() const { return true; }
};

/** @brief A quadratic, @f$\psi = -\tfrac12\,\mathbf d\cdot\mathbf A\,
 * \mathbf d + \mathbf b\cdot\mathbf d + k@f$ with @f$\mathbf d =
 * \mathbf x - \mathbf c@f$, @f$\mathbf A@f$ symmetric. */
class QuadraticSpatialPotential : public SpatialPotential {
 public:
  QuadraticSpatialPotential() = default;
  explicit QuadraticSpatialPotential(const mfem::DenseMatrix& A)
      : A_(A), centre_(A.Height()), b_(A.Height()) {
    centre_ = 0.0;
    b_ = 0.0;
  }
  QuadraticSpatialPotential(const mfem::DenseMatrix& A,
                            const mfem::Vector& centre, const mfem::Vector& b,
                            mfem::real_t constant)
      : A_(A), centre_(centre), b_(b), k_(constant) {}

  mfem::real_t Value(const mfem::Vector& x) const override {
    mfem::Vector d(x), Ad(x.Size());
    d -= centre_;
    A_.Mult(d, Ad);
    return -0.5 * (d * Ad) + (b_ * d) + k_;
  }
  void Gradient(const mfem::Vector& x, mfem::Vector& g) const override {
    mfem::Vector d(x);
    d -= centre_;
    g.SetSize(x.Size());
    A_.Mult(d, g);
    g.Neg();
    g += b_;
  }
  void Hessian(const mfem::Vector&, mfem::DenseMatrix& H) const override {
    H = A_;
    H.Neg();
  }
  void ThirdDerivative(const mfem::Vector& x, const mfem::Vector&,
                       const mfem::Vector&, mfem::Vector& out) const override {
    out.SetSize(x.Size());
    out = 0.0;
  }
  bool HessianDependsOnPlace() const override { return false; }

 private:
  mfem::DenseMatrix A_;
  mfem::Vector centre_, b_;
  mfem::real_t k_ = 0.0;
};

/**
 * @brief The centrifugal potential of a frame turning steadily,
 * @f$\psi = -\tfrac12|\boldsymbol\Omega\times(\mathbf x - \mathbf
 * c)|^2@f$: a quadratic, @f$-\tfrac12(\mathbf x-\mathbf c)\cdot\mathbf
 * A(\mathbf x-\mathbf c)@f$ with @f$\mathbf A = \Omega^2\mathbf 1 -
 * \boldsymbol\Omega\otimes\boldsymbol\Omega@f$.
 *
 * In three dimensions the angular velocity is a vector. In two the body
 * turns in its plane, about the axis out of it: the angular velocity is
 * one number and @f$\mathbf A = \Omega^2\mathbf 1@f$, a potential with
 * the symmetry of the circle.
 */
class CentrifugalSpatialPotential : public SpatialPotential {
 public:
  /** @param dim 2 or 3.
   * @param omega The angular velocity: three components in three
   * dimensions, one in two. */
  CentrifugalSpatialPotential(int dim, const mfem::Vector& omega)
      : dim_(dim), A_(dim), centre_(dim) {
    centre_ = 0.0;
    SetAngularVelocity(omega);
  }

  void SetAngularVelocity(const mfem::Vector& omega) {
    MFEM_VERIFY(omega.Size() == (dim_ == 3 ? 3 : 1),
                "CentrifugalSpatialPotential: three components of the "
                "angular velocity in three dimensions, one in two.");
    omega_ = omega;
    const mfem::real_t square = omega * omega;
    A_ = 0.0;
    for (int i = 0; i < dim_; i++) {
      A_(i, i) = square;
      if (dim_ == 3) {
        for (int j = 0; j < dim_; j++) {
          A_(i, j) -= omega(i) * omega(j);
        }
      }
    }
  }
  /** @brief The point the axis passes through; the origin by default. */
  void SetCentre(const mfem::Vector& centre) { centre_ = centre; }
  const mfem::Vector& AngularVelocity() const { return omega_; }
  const mfem::Vector& Centre() const { return centre_; }

  /** @brief The matrix @f$\mathbf A = \Omega^2\mathbf 1 -
   * \boldsymbol\Omega\otimes\boldsymbol\Omega@f$. */
  const mfem::DenseMatrix& Matrix() const { return A_; }

  // The derivatives of the potential in its parameters, the angular
  // velocity and the point c the axis passes through (three
  // dimensions), each a quadratic in d = x - c.

  /** @brief @f$\partial\psi/\partial\Omega_k = -\tfrac12\,\mathbf
   * d\cdot\mathbf A_k\mathbf d@f$, @f$\mathbf A_k = 2\Omega_k\mathbf 1
   * - \mathbf e_k\otimes\boldsymbol\Omega - \boldsymbol\Omega\otimes
   * \mathbf e_k@f$. Its integral against a density is minus the
   * @f$k@f$-th component of the angular momentum, about @f$\mathbf
   * c@f$, of matter at rest in the frame. */
  QuadraticSpatialPotential RateDerivative(int k) const {
    return QuadraticSpatialPotential(RateMatrix(k), centre_, Zero(), 0.0);
  }
  /** @brief @f$\partial^2\psi/\partial\Omega_k\partial\Omega_l@f$: the
   * quadratic of @f$2\delta_{kl}\mathbf 1 - \mathbf e_k\otimes\mathbf
   * e_l - \mathbf e_l\otimes\mathbf e_k@f$, whose integral against a
   * density is minus the inertia tensor's @f$kl@f$ component. */
  QuadraticSpatialPotential RateSecondDerivative(int k, int l) const {
    mfem::DenseMatrix A(3);
    A = 0.0;
    for (int i = 0; i < 3; i++) {
      A(i, i) += k == l ? 2.0 : 0.0;
    }
    A(k, l) -= 1.0;
    A(l, k) -= 1.0;
    return QuadraticSpatialPotential(A, centre_, Zero(), 0.0);
  }
  /** @brief @f$\partial\psi/\partial c_k = (\mathbf A\mathbf d)_k@f$:
   * linear in the place. Its integral against a density is
   * @f$\mathbf A@f$ on the mass's first moment about @f$\mathbf c@f$,
   * which vanishes when the axis is through the centre of mass. */
  QuadraticSpatialPotential CentreDerivative(int k) const {
    mfem::Vector b(3);
    A_.GetColumn(k, b);
    return QuadraticSpatialPotential(ZeroMatrix(), centre_, b, 0.0);
  }
  /** @brief @f$\partial^2\psi/\partial c_k\partial c_l = -A_{kl}@f$. */
  QuadraticSpatialPotential CentreSecondDerivative(int k, int l) const {
    return QuadraticSpatialPotential(ZeroMatrix(), centre_, Zero(),
                                     -A_(k, l));
  }
  /** @brief @f$\partial^2\psi/\partial c_k\partial\Omega_l =
   * (\mathbf A_l\mathbf d)_k@f$. */
  QuadraticSpatialPotential CentreRateDerivative(int k, int l) const {
    mfem::Vector b(3);
    RateMatrix(l).GetColumn(k, b);
    return QuadraticSpatialPotential(ZeroMatrix(), centre_, b, 0.0);
  }

  /**
   * @brief The potential's mixed derivatives in the place, the rate and
   * the centre together (three dimensions): the gradient, in a
   * direction more, of its derivative along @p m directions (none, one
   * or two), each a change of the place, of the rate and of the centre.
   * What the third variation of a term with the potential in it asks
   * for where the rate and the centre are unknowns.
   *
   * With @f$\mathbf r = \mathbf x - \mathbf c@f$,
   * @f$\psi = -\tfrac12|\mathbf A_0|^2@f$,
   * @f$\mathbf A_0 = \boldsymbol\Omega\times\mathbf r@f$, a bilinear
   * form of the rate and @f$\mathbf r@f$, so that along directions
   * @f$(\delta\boldsymbol\Omega_i, \delta\mathbf r_i)@f$ it has
   * @f$\mathbf A_i = \delta\boldsymbol\Omega_i\times\mathbf r +
   * \boldsymbol\Omega\times\delta\mathbf r_i@f$,
   * @f$\mathbf A_{ij} = \delta\boldsymbol\Omega_i\times\delta\mathbf r_j
   * + \delta\boldsymbol\Omega_j\times\delta\mathbf r_i@f$ and nothing
   * further. The gradients in the rate and in @f$\mathbf r@f$:
   * - of @f$\psi@f$: @f$-\mathbf r\times\mathbf A_0@f$,
   *   @f$-\mathbf A_0\times\boldsymbol\Omega@f$;
   * - of its derivative along one:
   *   @f$-(\mathbf r\times\mathbf A_i + \delta\mathbf r_i\times\mathbf A_0)@f$,
   *   @f$-(\mathbf A_i\times\boldsymbol\Omega + \mathbf A_0\times
   *   \delta\boldsymbol\Omega_i)@f$;
   * - along two:
   *   @f$-(\mathbf r\times\mathbf A_{ij} + \delta\mathbf r_j\times\mathbf A_i
   *   + \delta\mathbf r_i\times\mathbf A_j)@f$,
   *   @f$-(\mathbf A_{ij}\times\boldsymbol\Omega + \mathbf A_i\times
   *   \delta\boldsymbol\Omega_j + \mathbf A_j\times\delta\boldsymbol\Omega_i)@f$.
   *
   * @param dx, drate, dcentre The directions' changes of the place, of
   * the rate and of the centre; a null pointer is no change.
   * @param in_place The gradient in the place; the gradient in the
   * centre is minus it.
   * @param in_rate The gradient in the rate.
   */
  void MixedGradient(const mfem::Vector& x, int m,
                     const mfem::Vector* const* dx,
                     const mfem::Vector* const* drate,
                     const mfem::Vector* const* dcentre, mfem::Vector& in_place,
                     mfem::Vector& in_rate) const {
    MFEM_VERIFY(dim_ == 3 && m >= 0 && m <= 2,
                "CentrifugalSpatialPotential::MixedGradient: three "
                "dimensions, and no more than two directions.");
    using Three = std::array<mfem::real_t, 3>;
    const auto cross = [](const Three& a, const Three& b) {
      return Three{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
                   a[0] * b[1] - a[1] * b[0]};
    };
    const auto of = [](const mfem::Vector* v) {
      return v ? Three{(*v)(0), (*v)(1), (*v)(2)} : Three{0.0, 0.0, 0.0};
    };
    const Three rate = of(&omega_);
    Three r = of(&x);
    for (int k = 0; k < 3; k++) {
      r[k] -= centre_(k);
    }
    const Three A0 = cross(rate, r);
    Three dr[2], dO[2], A[2];
    for (int i = 0; i < m; i++) {
      dr[i] = of(dx[i]);
      const Three dc = of(dcentre[i]);
      for (int k = 0; k < 3; k++) {
        dr[i][k] -= dc[k];
      }
      dO[i] = of(drate[i]);
      const Three a = cross(dO[i], r), b = cross(rate, dr[i]);
      for (int k = 0; k < 3; k++) {
        A[i][k] = a[k] + b[k];
      }
    }
    Three in_r{0.0, 0.0, 0.0}, in_O{0.0, 0.0, 0.0};
    const auto add = [&](const Three& for_rate, const Three& for_place) {
      for (int k = 0; k < 3; k++) {
        in_O[k] -= for_rate[k];
        in_r[k] -= for_place[k];
      }
    };
    if (m == 0) {
      add(cross(r, A0), cross(A0, rate));
    } else if (m == 1) {
      add(cross(r, A[0]), cross(A[0], rate));
      add(cross(dr[0], A0), cross(A0, dO[0]));
    } else {
      Three A01;
      const Three a = cross(dO[0], dr[1]), b = cross(dO[1], dr[0]);
      for (int k = 0; k < 3; k++) {
        A01[k] = a[k] + b[k];
      }
      add(cross(r, A01), cross(A01, rate));
      add(cross(dr[1], A[0]), cross(A[0], dO[1]));
      add(cross(dr[0], A[1]), cross(A[1], dO[0]));
    }
    in_place.SetSize(3);
    in_rate.SetSize(3);
    for (int k = 0; k < 3; k++) {
      in_place(k) = in_r[k];
      in_rate(k) = in_O[k];
    }
  }
  mfem::real_t Value(const mfem::Vector& x) const override {
    mfem::Vector d(x), Ad(dim_);
    d -= centre_;
    A_.Mult(d, Ad);
    return -0.5 * (d * Ad);
  }
  void Gradient(const mfem::Vector& x, mfem::Vector& g) const override {
    mfem::Vector d(x);
    d -= centre_;
    g.SetSize(dim_);
    A_.Mult(d, g);
    g.Neg();
  }
  void Hessian(const mfem::Vector&, mfem::DenseMatrix& H) const override {
    H = A_;
    H.Neg();
  }
  void ThirdDerivative(const mfem::Vector& x, const mfem::Vector&,
                       const mfem::Vector&, mfem::Vector& out) const override {
    out.SetSize(x.Size());
    out = 0.0;
  }
  bool HessianDependsOnPlace() const override { return false; }

 private:
  mfem::DenseMatrix RateMatrix(int k) const {
    MFEM_VERIFY(dim_ == 3, "CentrifugalSpatialPotential: the derivatives in "
                           "the rate are of three dimensions.");
    mfem::DenseMatrix A(3);
    A = 0.0;
    for (int i = 0; i < 3; i++) {
      A(i, i) += 2.0 * omega_(k);
      A(k, i) -= omega_(i);
      A(i, k) -= omega_(i);
    }
    return A;
  }
  static mfem::Vector Zero() {
    mfem::Vector z(3);
    z = 0.0;
    return z;
  }
  static mfem::DenseMatrix ZeroMatrix() {
    mfem::DenseMatrix z(3);
    z = 0.0;
    return z;
  }

  int dim_;
  mfem::Vector omega_;
  mfem::DenseMatrix A_;
  mfem::Vector centre_;
};

/** @brief The place of a point of the mesh: its image under the
 * mapping, or itself. The transformation is left at the point. */
inline void MappedPosition(Diffeomorphism* map, mfem::ElementTransformation& T,
                           const mfem::IntegrationPoint& ip, mfem::Vector& x) {
  T.SetIntPoint(&ip);
  if (map) {
    map->Eval(x, T, ip);
  } else {
    T.Transform(ip, x);
  }
  T.SetIntPoint(&ip);
}

/** @brief @f$\psi\circ\boldsymbol\varphi@f$ on the mesh. Nothing is
 * owned; the mapping may be null (the identity). */
class SpatialPotentialCoefficient : public mfem::Coefficient {
 public:
  SpatialPotentialCoefficient(const SpatialPotential& psi, Diffeomorphism* map)
      : psi_(&psi), map_(map) {}
  mfem::real_t Eval(mfem::ElementTransformation& T,
                    const mfem::IntegrationPoint& ip) override {
    MappedPosition(map_, T, ip, x_);
    return psi_->Value(x_);
  }

 private:
  const SpatialPotential* psi_;
  Diffeomorphism* map_;
  mfem::Vector x_;
};

/** @brief @f$s\,(\nabla\psi)\circ\boldsymbol\varphi@f$ on the mesh, with
 * an optional scalar weight @f$s@f$. */
class SpatialPotentialGradientCoefficient : public mfem::VectorCoefficient {
 public:
  SpatialPotentialGradientCoefficient(int dim, const SpatialPotential& psi,
                                      Diffeomorphism* map,
                                      mfem::Coefficient* weight = nullptr)
      : mfem::VectorCoefficient(dim), psi_(&psi), map_(map), weight_(weight) {}
  void Eval(mfem::Vector& g, mfem::ElementTransformation& T,
            const mfem::IntegrationPoint& ip) override {
    MappedPosition(map_, T, ip, x_);
    psi_->Gradient(x_, g);
    if (weight_) {
      g *= weight_->Eval(T, ip);
    }
  }

 private:
  const SpatialPotential* psi_;
  Diffeomorphism* map_;
  mfem::Coefficient* weight_;
  mfem::Vector x_;
};

/** @brief @f$s\,(\nabla\nabla\psi)\circ\boldsymbol\varphi@f$ on the
 * mesh, with an optional scalar weight @f$s@f$. */
class SpatialPotentialHessianCoefficient : public mfem::MatrixCoefficient {
 public:
  SpatialPotentialHessianCoefficient(int dim, const SpatialPotential& psi,
                                     Diffeomorphism* map,
                                     mfem::Coefficient* weight = nullptr)
      : mfem::MatrixCoefficient(dim), psi_(&psi), map_(map), weight_(weight) {}
  void Eval(mfem::DenseMatrix& H, mfem::ElementTransformation& T,
            const mfem::IntegrationPoint& ip) override {
    MappedPosition(map_, T, ip, x_);
    H.SetSize(height);
    psi_->Hessian(x_, H);
    if (weight_) {
      H *= weight_->Eval(T, ip);
    }
  }

 private:
  const SpatialPotential* psi_;
  Diffeomorphism* map_;
  mfem::Coefficient* weight_;
  mfem::Vector x_;
};

}  // namespace Calidore
