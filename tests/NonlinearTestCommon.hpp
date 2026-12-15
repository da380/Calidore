#pragma once

/*
  Shared pieces of the finite-strain tests: the material of the test
  body, with a law whose tangent is not constant, the body itself, a
  smooth configuration with its gradient and an interior relabelling.
*/

#include <cmath>
#include <memory>
#include <numbers>

#include "Calidore.hpp"
#include "mfem.hpp"

namespace nonlinear_test {

using namespace mfem;
using namespace Calidore;

// The equilibrium pressure of the test body: positive inside and zero on
// the sides and the top, which are free or loaded, so that the stress
// does not push on them.
inline real_t Pressure(const Vector& x) {
  const auto dim = x.Size();
  auto p = 0.15 * (1.0 - x[dim - 1]);
  for (auto j = 0; j < dim - 1; j++) {
    p *= 4.0 * x[j] * (1.0 - x[j]);
  }
  return p;
}

// The material of the test body: an isotropic tensor that varies over
// the body and a hydrostatic equilibrium stress -p0 1 that varies too;
// the second elastic tensor of the law is the bare tensor of the two,
// as it is for an Earth model. The quadratic law, and that law with the
// isotropic terms of third order, whose tangent depends on the strain.
struct Material {
  FunctionCoefficient lambda{[](const Vector& x) { return 1.0 + 0.3 * x[0]; }};
  FunctionCoefficient mu{[](const Vector& x) { return 0.8 + 0.2 * x[1]; }};
  FunctionCoefficient p0{Pressure};
  IsotropicElasticTensorCoefficient C;
  BareElasticTensorCoefficient Xi;
  MatrixFunctionCoefficient T0;
  QuadraticMaterialLaw quadratic;
  ConstantCoefficient nu1{3.0}, nu2{0.8}, nu3{-0.5};
  ThirdOrderIsotropicLaw cubic;

  explicit Material(int dim)
      : C(dim, lambda, mu),
        Xi(dim, C, p0),
        T0(dim,
           [dim](const Vector& x, DenseMatrix& S) {
             S.SetSize(dim);
             S = 0.0;
             for (auto j = 0; j < dim; j++) {
               S(j, j) = -Pressure(x);
             }
           }),
        quadratic(dim, Xi, &T0),
        cubic(quadratic, nu1, nu2, nu3) {}
};

// A law whose stress is no derivative of an energy: a law's stress with
// a term A e added, A a matrix on Mandel vectors that is antisymmetric,
// of the given size. The tangent loses its major symmetry and keeps its
// symmetric part, so the tangent stays positive where the law's is. What
// it returns as the energy is the law's own, no potential of its stress.
class SkewedLaw : public MaterialLaw {
 public:
  SkewedLaw(MaterialLaw& law, real_t size)
      : MaterialLaw(law.SpaceDim()),
        law_(&law),
        a_(StrainSize()),
        b_(StrainSize()) {
    for (auto i = 0; i < StrainSize(); i++) {
      a_[i] = size * std::sin(1.0 + 1.7 * i);
      b_[i] = std::cos(0.3 + 2.3 * i);
    }
  }
  real_t Evaluate(ElementTransformation& T, const IntegrationPoint& ip,
                  const Vector& e, Vector* S, DenseMatrix* tangent) override {
    const auto W = law_->Evaluate(T, ip, e, S, tangent);
    if (S) {
      const auto ae = a_ * e, be = b_ * e;
      S->Add(be, a_);
      S->Add(-ae, b_);
    }
    if (tangent) {
      for (auto i = 0; i < StrainSize(); i++) {
        for (auto j = 0; j < StrainSize(); j++) {
          (*tangent)(i, j) += a_[i] * b_[j] - b_[i] * a_[j];
        }
      }
    }
    return W;
  }
  bool SymmetricTangent() const override { return false; }

 private:
  MaterialLaw* law_;
  Vector a_, b_;
};

// The Maxwell law of the tests: coefficients that vary over the body, a
// branch with a full tensor and a branch in shear, about a hydrostatic
// equilibrium stress.
struct Maxwell {
  FunctionCoefficient lambda{[](const Vector& x) { return 1.0 + 0.3 * x[0]; }};
  FunctionCoefficient mu{[](const Vector& x) { return 0.8 + 0.2 * x[1]; }};
  FunctionCoefficient lambda1{[](const Vector& x) { return 0.4 + 0.1 * x[1]; }};
  FunctionCoefficient mu1{[](const Vector& x) { return 0.5 - 0.1 * x[0]; }};
  FunctionCoefficient tau1{[](const Vector& x) { return 0.7 + 0.5 * x[0]; }};
  FunctionCoefficient mu2{[](const Vector& x) { return 0.3 + 0.2 * x[0]; }};
  FunctionCoefficient tau2{[](const Vector& x) { return 2.0 - 0.6 * x[1]; }};
  IsotropicElasticTensorCoefficient C, C1;
  MatrixFunctionCoefficient T0;
  MaxwellLaw law;

  explicit Maxwell(int dim)
      : C(dim, lambda, mu),
        C1(dim, lambda1, mu1),
        T0(dim,
           [dim](const Vector& x, DenseMatrix& S) {
             S.SetSize(dim);
             S = 0.0;
             for (auto j = 0; j < dim; j++) {
               S(j, j) = -Pressure(x);
             }
           }),
        law(dim, C, &T0) {
    law.AddBranch(C1, tau1);
    law.AddShearBranch(mu2, tau2);
  }
};

// The same body with relaxation times that fall with the stress
// (PowerLawMaxwellLaw): exponent three on the branch with a full tensor,
// two and a half on the branch in shear, the stresses of the tests about
// where the power law takes over.
struct PowerLaw {
  Maxwell body;  // its coefficients
  ConstantCoefficient gamma1{1.0}, n1{3.0}, mu01{0.15};
  ConstantCoefficient gamma2{0.7}, n2{2.5}, mu02{0.2};
  PowerLawMaxwellLaw law;

  explicit PowerLaw(int dim) : body(dim), law(dim, body.C, &body.T0) {
    law.AddBranch(body.C1, body.tau1);
    law.AddShearBranch(body.mu2, body.tau2);
    law.SetPowerLaw(0, gamma1, n1, mu01);
    law.SetPowerLaw(1, gamma2, n2, mu02);
  }
};

// A law for the tests: one tensor of internal variables,
//   W = e.C0 e / 2 + (e - a).C1 (e - a) / 2,
//   A = (1 + g e.e + q a.a) (e - a) / tau,
// whose rate is not linear and derives from no potential.
class SteeredLaw : public InternalVariableLaw {
 public:
  explicit SteeredLaw(int dim)
      : InternalVariableLaw(dim, SymmetricTensorBasis::Size(dim)) {
    Isotropic(dim, 1.1, 0.9, C0_);
    Isotropic(dim, 0.5, 0.6, C1_);
  }
  void ReferenceState(ElementTransformation&, const IntegrationPoint&,
                      Vector& alpha) override {
    alpha.SetSize(NumInternal());
    alpha = 0.0;
  }
  real_t Energy(ElementTransformation&, const IntegrationPoint&,
                const Vector& e, const Vector& alpha, Vector* S,
                DenseMatrix* dS_de, DenseMatrix* dS_dalpha,
                Vector* dW_dalpha) override {
    const auto n = NumInternal();
    auto s0 = Vector(n), s1 = Vector(n), d = Vector(n);
    subtract(e, alpha, d);
    C0_.Mult(e, s0);
    C1_.Mult(d, s1);
    if (S) {
      *S = s0;
      *S += s1;
    }
    if (dS_de) {
      *dS_de = C0_;
      *dS_de += C1_;
    }
    if (dS_dalpha) {
      *dS_dalpha = C1_;
      *dS_dalpha *= -1.0;
    }
    if (dW_dalpha) {
      *dW_dalpha = s1;
      *dW_dalpha *= -1.0;
    }
    return 0.5 * (s0 * e) + 0.5 * (s1 * d);
  }
  void Rate(ElementTransformation&, const IntegrationPoint&, const Vector& e,
            const Vector& alpha, Vector& rate, DenseMatrix* drate_de,
            DenseMatrix* drate_dalpha) override {
    const auto n = NumInternal();
    const auto factor = 1.0 + kG * (e * e) + kQ * (alpha * alpha);
    rate.SetSize(n);
    subtract(e, alpha, rate);
    for (auto i = 0; i < n; i++) {
      for (auto j = 0; j < n; j++) {
        const auto unit = i == j ? 1.0 : 0.0;
        if (drate_de) {
          drate_de->SetSize(n);
          (*drate_de)(i, j) = (factor * unit + 2.0 * kG * rate[i] * e[j]) / kTau;
        }
        if (drate_dalpha) {
          drate_dalpha->SetSize(n);
          (*drate_dalpha)(i, j) =
              (-factor * unit + 2.0 * kQ * rate[i] * alpha[j]) / kTau;
        }
      }
    }
    rate *= factor / kTau;
  }

 private:
  // lambda 1 1^T + 2 mu on Mandel vectors: the unit less the deviator's
  // projection is 1 1^T / d.
  static void Isotropic(int dim, real_t lambda, real_t mu, DenseMatrix& C) {
    SymmetricTensorBasis::DeviatoricProjector(dim, C);
    C *= -lambda * dim;
    for (auto i = 0; i < C.Height(); i++) {
      C(i, i) += lambda * dim + 2.0 * mu;
    }
  }
  static constexpr real_t kG = 30.0, kQ = 20.0, kTau = 0.8;
  DenseMatrix C0_, C1_;
};

// A field of internal variables at the points of a quadrature space, by
// a function of the place alone (the point's image in the mesh), so that
// it is the same field however the mesh is divided among ranks:
// component c is amplitude * sin(phase + 1.3 c + 2 x_0 + 3 x_1 (+ 5 x_2)).
inline void FillByPlace(QuadratureFunction& field, real_t amplitude,
                        real_t phase) {
  auto* space = field.GetSpace();
  auto* mesh = space->GetMesh();
  auto x = Vector(), values = Vector();
  for (auto e = 0; e < mesh->GetNE(); e++) {
    auto* T = mesh->GetElementTransformation(e);
    const auto& rule = space->GetIntRule(e);
    for (auto q = 0; q < rule.GetNPoints(); q++) {
      T->Transform(rule.IntPoint(q), x);
      const auto at =
          2.0 * x[0] + 3.0 * x[1] + (x.Size() > 2 ? 5.0 * x[2] : 0.0);
      field.GetValues(e, q, values);
      for (auto c = 0; c < values.Size(); c++) {
        values[c] = amplitude * std::sin(phase + 1.3 * c + at);
      }
    }
  }
}

// A smooth displacement of amplitude `a`, not zero anywhere in
// particular.
inline void SmoothField(const Vector& x, Vector& u, real_t a, real_t phase) {
  const auto dim = x.Size();
  u.SetSize(dim);
  for (auto i = 0; i < dim; i++) {
    auto value = std::sin(phase + 1.3 * (i + 1));
    for (auto j = 0; j < dim; j++) {
      value += std::sin(std::numbers::pi * (0.7 + 0.3 * i) * x[j] + phase +
                        0.4 * j);
    }
    u[i] = a * value;
  }
}

// The gradient of SmoothField, G_ij = d u_i / d x_j.
inline void SmoothGradient(const Vector& x, DenseMatrix& G, real_t a,
                           real_t phase) {
  const auto dim = x.Size();
  G.SetSize(dim);
  for (auto i = 0; i < dim; i++) {
    const auto k = std::numbers::pi * (0.7 + 0.3 * i);
    for (auto j = 0; j < dim; j++) {
      G(i, j) = a * k * std::cos(k * x[j] + phase + 0.4 * j);
    }
  }
}

// The configuration x + u(x) of SmoothField, with its exact gradient.
inline CallableDiffeomorphism SmoothConfiguration(int dim, real_t a,
                                                  real_t phase) {
  return CallableDiffeomorphism(
      dim,
      [a, phase](const Vector& x, Vector& y) {
        SmoothField(x, y, a, phase);
        y += x;
      },
      [a, phase](const Vector& x, DenseMatrix& F) {
        SmoothGradient(x, F, a, phase);
        for (auto i = 0; i < F.Height(); i++) {
          F(i, i) += 1.0;
        }
      });
}

// A relabelling of the unit square or cube that moves its interior and
// leaves its boundary where it is, to first order as well:
// x -> x + c b(x) d with b the product of sin^2(pi x_j) and d a fixed
// direction.
inline CallableDiffeomorphism InteriorRelabelling(int dim, real_t c) {
  auto bump = [](const Vector& x, Vector* gradient) {
    const auto dim = x.Size();
    auto b = real_t{1};
    for (auto j = 0; j < dim; j++) {
      const auto s = std::sin(std::numbers::pi * x[j]);
      b *= s * s;
    }
    if (gradient) {
      gradient->SetSize(dim);
      for (auto j = 0; j < dim; j++) {
        auto g = std::numbers::pi * std::sin(2.0 * std::numbers::pi * x[j]);
        for (auto k = 0; k < dim; k++) {
          if (k != j) {
            const auto s = std::sin(std::numbers::pi * x[k]);
            g *= s * s;
          }
        }
        (*gradient)[j] = g;
      }
    }
    return b;
  };
  auto direction = [](int dim, int i) { return i == 0 ? 1.0 : 0.6 / dim; };
  return CallableDiffeomorphism(
      dim,
      [c, bump, direction](const Vector& x, Vector& y) {
        const auto b = bump(x, nullptr);
        y = x;
        for (auto i = 0; i < x.Size(); i++) {
          y[i] += c * b * direction(x.Size(), i);
        }
      },
      [c, bump, direction](const Vector& x, DenseMatrix& F) {
        auto g = Vector();
        bump(x, &g);
        const auto dim = x.Size();
        F.SetSize(dim);
        F = 0.0;
        for (auto i = 0; i < dim; i++) {
          F(i, i) = 1.0;
          for (auto j = 0; j < dim; j++) {
            F(i, j) += c * direction(dim, i) * g[j];
          }
        }
      });
}

// The material of the test body as a relabelled body has it: the fields
// of Material at the image of each point of the mesh.
struct RelabelledMaterial {
  TransformedFunctionCoefficient lambda, mu, p0;
  IsotropicElasticTensorCoefficient C;
  BareElasticTensorCoefficient Xi;
  TransformedMatrixFunctionCoefficient T0;
  QuadraticMaterialLaw quadratic;
  ConstantCoefficient nu1{3.0}, nu2{0.8}, nu3{-0.5};
  ThirdOrderIsotropicLaw cubic;

  RelabelledMaterial(int dim, Diffeomorphism& map)
      : lambda(map, [](const Vector& x) { return 1.0 + 0.3 * x[0]; }),
        mu(map, [](const Vector& x) { return 0.8 + 0.2 * x[1]; }),
        p0(map, Pressure),
        C(dim, lambda, mu),
        Xi(dim, C, p0),
        T0(dim, map,
           [dim](const Vector& x, DenseMatrix& S) {
             S.SetSize(dim);
             S = 0.0;
             for (auto j = 0; j < dim; j++) {
               S(j, j) = -Pressure(x);
             }
           }),
        quadratic(dim, Xi, &T0),
        cubic(quadratic, nu1, nu2, nu3) {}
};

// The unit square or cube with n elements a side; elementType 0 gives
// simplices, 1 tensor-product elements. Boundary attribute 1 is the
// bottom (y = 0 in 2-D, z = 0 in 3-D) and the top is attribute 3 in 2-D
// and 6 in 3-D.
inline Mesh MakeBody(int dim, int elementType, int n) {
  return dim == 2
             ? Mesh::MakeCartesian2D(n, n,
                                     elementType == 0 ? Element::TRIANGLE
                                                      : Element::QUADRILATERAL)
             : Mesh::MakeCartesian3D(n, n, n,
                                     elementType == 0 ? Element::TETRAHEDRON
                                                      : Element::HEXAHEDRON);
}

inline Array<int> Marker(const Mesh& mesh, int attribute) {
  auto marker = Array<int>(mesh.bdr_attributes.Max());
  marker = 0;
  if (attribute > 0) {
    marker[attribute - 1] = 1;
  }
  return marker;
}

inline int TopAttribute(int dim) { return dim == 2 ? 3 : 6; }

// A traction on the top: a shear and a pull, of size `s`.
inline Vector TopTraction(int dim, real_t s) {
  auto t = Vector(dim);
  t = 0.0;
  t[0] = 0.6 * s;
  t[dim - 1] = s;
  return t;
}

}  // namespace nonlinear_test
