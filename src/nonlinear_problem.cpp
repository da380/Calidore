/**
 * @file nonlinear_problem.cpp
 * @brief Implementation of nonlinear_problem.hpp.
 */

#include "Calidore/nonlinear_problem.hpp"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numbers>

#include "Calidore/bilininteg.hpp"
#include "Calidore/detail/fem_factory.hpp"
#include "Calidore/fluid_forms.hpp"
#include "Calidore/lininteg.hpp"
#include "Calidore/spherical_harmonics.hpp"

namespace Calidore {

using namespace mfem;

namespace {

// The quadrature of the energy and of the residual on an element: the
// same rule for both, so that the residual is the first variation of the
// discrete energy and not of another quadrature of it.
int QuadratureOrder(const FiniteElement& fe, ElementTransformation& T) {
  return 2 * fe.GetOrder() + T.OrderW();
}

bool Root(const FiniteElementSpace& fes) {
#ifdef MFEM_USE_MPI
  if (const auto* pfes = dynamic_cast<const ParFiniteElementSpace*>(&fes)) {
    return pfes->GetMyRank() == 0;
  }
#endif
  (void)fes;
  return true;
}

// The kernel of a coefficient of a law at the points of its rule, for
// rows whose displacement is `adjoint`: minus the slope, in the
// coefficient moved uniformly, of the first Piola-Kirchhoff stress about
// the mesh at the state's strain, on the gradient of that displacement.
// The slope by central differences of the law, asked with the
// coefficient moved either way.
void KernelOfTheLaw(MaterialLaw& about_mesh, Diffeomorphism& map,
                    Diffeomorphism* base, QuadratureSpace& space,
                    FiniteElementSpace& fes, const GridFunction& adjoint,
                    const std::function<void(real_t)>& move, real_t step,
                    QuadratureFunction& kernel, const char* where) {
  MFEM_VERIFY(step > 0.0, where << ": a positive step.");
  const auto dim = fes.GetMesh()->SpaceDimension();
  const auto block = dim * dim;
  const auto stress_at = [&](real_t h) {
    move(h);
    auto points = LawAtPoints(about_mesh, map, base, space);
    auto failed = points.Evaluate(false, false);
#ifdef MFEM_USE_MPI
    if (auto* pfes = dynamic_cast<ParFiniteElementSpace*>(&fes)) {
      auto local = failed;
      MPI_Allreduce(&local, &failed, 1, MPI_INT, MPI_SUM, pfes->GetComm());
    }
#endif
    MFEM_VERIFY(failed == 0, where << ": the law could not be evaluated at "
                                      "the state with its coefficient moved.");
    auto stress = Vector(space.GetSize() * block);
    auto P = DenseMatrix();
    for (auto point = 0; point < space.GetSize(); point++) {
      points.FirstPiolaKirchhoff(point, P);
      std::copy(P.GetData(), P.GetData() + block,
                stress.GetData() + point * block);
    }
    return stress;
  };
  auto slope = stress_at(step);
  slope -= stress_at(-step);
  move(0.0);
  slope *= 0.5 / step;
  kernel.SetSpace(&space, 1);
  auto* mesh = fes.GetMesh();
  auto gradient = DenseMatrix();
  auto point = 0;
  for (auto element = 0; element < mesh->GetNE(); element++) {
    auto* T = mesh->GetElementTransformation(element);
    const auto& rule = space.GetIntRule(element);
    for (auto q = 0; q < rule.GetNPoints(); q++, point++) {
      T->SetIntPoint(&rule.IntPoint(q));
      adjoint.GetVectorGradient(*T, gradient);
      auto sum = real_t{0};
      const auto* P = slope.GetData() + point * block;
      for (auto k = 0; k < block; k++) {
        sum += P[k] * gradient.GetData()[k];
      }
      kernel(point) = -sum;
    }
  }
}

// The variations of the first Piola-Kirchhoff stress about the mesh,
// P = F S(E), at the deformation of a mapping, along displacements whose
// gradients are A and B, with e_X = sym(F^T X) and C the law's tangent:
//   first   A S + F (C e_A),
//   second  A (C e_B) + B (C e_A) + F (C sym(A^T B)) + F ((C'[e_B]) e_A),
// C' the tangent's derivative along a strain: the law's own, or by
// differences of the law's tangent. On the gradient of a test function,
// the first is the tangent on a field and the second the tangent's
// derivative along one field on another: the elastic part of the third
// variation, exactly.
class StressVariationCoefficient : public MatrixCoefficient {
 public:
  StressVariationCoefficient(MaterialLaw& law, Diffeomorphism& map,
                             const GridFunction& a,
                             const GridFunction* b = nullptr,
                             bool law_by_differences = false)
      : MatrixCoefficient(law.SpaceDim()),
        law_(&law),
        map_(&map),
        a_(&a),
        b_(b),
        law_by_differences_(law_by_differences) {}

  void Eval(DenseMatrix& P, ElementTransformation& T,
            const IntegrationPoint& ip) override {
    const auto dim = law_->SpaceDim();
    T.SetIntPoint(&ip);
    map_->EvalGradient(F_, T, ip);
    GreenStrain(F_, e_);
    T.SetIntPoint(&ip);
    law_->Evaluate(T, ip, e_, b_ ? nullptr : &s_, &C_);
    T.SetIntPoint(&ip);
    a_->GetVectorGradient(T, A_);
    FtA_.SetSize(dim);
    MultAtB(F_, A_, FtA_);
    MatrixToMandel(FtA_, ea_);
    cea_.SetSize(ea_.Size());
    C_.Mult(ea_, cea_);
    P.SetSize(dim);
    if (!b_) {
      // A S + F (C e_A).
      MandelToMatrix(dim, s_, S_);
      mfem::Mult(A_, S_, P);
      MandelToMatrix(dim, cea_, S_);
      AddMult(F_, S_, P);
      return;
    }
    T.SetIntPoint(&ip);
    b_->GetVectorGradient(T, B_);
    MultAtB(F_, B_, FtA_);
    MatrixToMandel(FtA_, eb_);
    ceb_.SetSize(eb_.Size());
    C_.Mult(eb_, ceb_);
    // A (C e_B) + B (C e_A).
    MandelToMatrix(dim, ceb_, S_);
    mfem::Mult(A_, S_, P);
    MandelToMatrix(dim, cea_, S_);
    AddMult(B_, S_, P);
    // F (C sym(A^T B) + C'[e_B] e_A).
    MultAtB(A_, B_, FtA_);
    MatrixToMandel(FtA_, eab_);
    C_.Mult(eab_, cea_);
    if (law_->TangentDependsOnStrain()) {
      T.SetIntPoint(&ip);
      if (law_by_differences_) {
        law_->MaterialLaw::TangentDerivative(T, ip, e_, eb_, dC_);
      } else {
        law_->TangentDerivative(T, ip, e_, eb_, dC_);
      }
      dC_.AddMult(ea_, cea_);
    }
    MandelToMatrix(dim, cea_, S_);
    AddMult(F_, S_, P);
    T.SetIntPoint(&ip);
  }

 private:
  MaterialLaw* law_;
  Diffeomorphism* map_;
  const GridFunction* a_;
  const GridFunction* b_;
  bool law_by_differences_;
  DenseMatrix F_, A_, B_, FtA_, C_, dC_, S_;
  Vector e_, s_, ea_, eb_, eab_, cea_, ceb_;
};

// On one mesh (the ball's, the body's or the complement's): the state's
// potential, and of each of one or two directions its displacement and
// its potential.
struct GravityOnMesh {
  const GridFunction* zeta = nullptr;
  const GridFunction* u[2] = {nullptr, nullptr};
  const GridFunction* potential[2] = {nullptr, nullptr};
  int n = 0;
};

// The variations of the gravity energy (1 / 8 pi G) int g . a(F) g,
// a(F) = J F^-1 F^-T and g the potential's gradient, along one or two
// directions of the state (a displacement with gradient G_i and a
// potential with gradient g_i), as what a test function's gradient is
// put on. With D a[S] the mixed derivative of a along the displacements
// of a set S, and g(T) the gradient g for no direction, g_i for one and
// nothing for two:
//   the potential's row, on a test potential's gradient,
//     (1 / 4 pi G) sum over S of D a[S] g(the rest);
//   the displacement's row, on a test displacement's gradient V,
//     (1 / 8 pi G) sum over (S, T1, T2) of g(T1) . D a[S, V] g(T2).
// Along one direction these are the tangent's rows on it (less the
// outer condition's, which no state changes); along two, the tangent's
// derivative along one on the other.
//
// The derivatives of a are by Leibniz over the three factors of
//   a(F (1 + K)) = det(1 + K) (1 + K)^-1 a(F) (1 + K)^-T,  K_i = F^-1 G_i:
// D a[S] is the sum over the ways of giving each direction of S to one
// factor of d[S1] R[S2] a R[S3]^T, with for a set of directions
// (t_i = tr K_i)
//   d: 1;  t_i;  t_i t_j - tr(K_i K_j);
//   R: 1;  -K_i;  K_i K_j + K_j K_i.
// The test gradient is one direction more, in which everything is
// linear: with K_V = F^-1 V, the derivative in K_V of d[S + V] is
//   1;  t_i 1 - K_i^T;
//   d[ij] 1 - t_i K_j^T - t_j K_i^T + (K_i K_j)^T + (K_j K_i)^T,
// and R[S + V] is a sum of terms A K_V B over the places K_V can take
// among the K of S, with the sign of the number of factors:
//   -K_V;  K_V K_i + K_i K_V;  -(K_V K_i K_j + K_V K_j K_i + K_i K_V K_j
//   + K_j K_V K_i + K_i K_j K_V + K_j K_i K_V),
// so that x . R[S + V] b has the derivative sum of (A^T x)(B b)^T. The
// row is then F^-T times the sum of those. (The formulas are checked
// exactly, in rational arithmetic, in the notes' scratch.)
class GravityVariationAtPoint {
 public:
  GravityVariationAtPoint(Diffeomorphism& map, const GravityOnMesh& fields,
                          real_t four_pi_G)
      : map_(&map), fields_(fields), scale_(1.0 / four_pi_G) {}

  // Everything of the point that the rows are made of.
  void Set(ElementTransformation& T, const IntegrationPoint& ip) {
    T.SetIntPoint(&ip);
    map_->EvalGradient(Finv_, T, ip);
    const auto dim = Finv_.Height();
    const auto J = Finv_.Det();
    Finv_.Invert();
    a_.SetSize(dim);
    MultAAt(Finv_, a_);
    a_ *= J;
    T.SetIntPoint(&ip);
    fields_.zeta->GetGradient(T, g_);
    for (auto i = 0; i < fields_.n; i++) {
      T.SetIntPoint(&ip);
      fields_.u[i]->GetVectorGradient(T, G_);
      K_[i].SetSize(dim);
      mfem::Mult(Finv_, G_, K_[i]);
      T.SetIntPoint(&ip);
      fields_.potential[i]->GetGradient(T, gi_[i]);
    }
    T.SetIntPoint(&ip);
    // The sets of directions by their bits: d, R and d's derivative in
    // one direction more.
    const auto identity = [dim](DenseMatrix& M) {
      M.SetSize(dim);
      M = 0.0;
      for (auto k = 0; k < dim; k++) {
        M(k, k) = 1.0;
      }
    };
    d_[0] = 1.0;
    identity(R_[0]);
    identity(Dd_[0]);
    real_t t[2] = {0.0, 0.0};
    for (auto i = 0; i < fields_.n; i++) {
      const auto s = 1 << i;
      t[i] = K_[i].Trace();
      d_[s] = t[i];
      R_[s].SetSize(dim);
      R_[s] = 0.0;
      R_[s].Add(-1.0, K_[i]);
      identity(Dd_[s]);
      Dd_[s] *= t[i];
      AddTransposed(-1.0, K_[i], Dd_[s]);
    }
    if (fields_.n == 2) {
      K01_.SetSize(dim);
      K10_.SetSize(dim);
      mfem::Mult(K_[0], K_[1], K01_);
      mfem::Mult(K_[1], K_[0], K10_);
      d_[3] = t[0] * t[1] - K01_.Trace();
      R_[3] = K01_;
      R_[3] += K10_;
      identity(Dd_[3]);
      Dd_[3] *= d_[3];
      AddTransposed(-t[0], K_[1], Dd_[3]);
      AddTransposed(-t[1], K_[0], Dd_[3]);
      AddTransposed(1.0, K01_, Dd_[3]);
      AddTransposed(1.0, K10_, Dd_[3]);
    }
    p_.SetSize(dim);
    q_.SetSize(dim);
    r_.SetSize(dim);
    s_.SetSize(dim);
  }

  void PotentialRow(Vector& q) {
    const auto dim = a_.Height();
    const auto n = fields_.n;
    q.SetSize(dim);
    q = 0.0;
    for (auto set = 0; set < (1 << n); set++) {
      // The directions of the set on a, the rest on the gradient.
      auto rest = -1, left = 0;
      for (auto i = 0; i < n; i++) {
        if (!(set & (1 << i))) {
          rest = i;
          left++;
        }
      }
      if (left > 1) {
        continue;
      }
      const auto& v = left == 0 ? g_ : gi_[rest];
      ForEachSplit(set, [&](int s1, int s2, int s3) {
        // d[s1] R[s2] a R[s3]^T v.
        R_[s3].MultTranspose(v, p_);
        a_.Mult(p_, r_);
        R_[s2].Mult(r_, p_);
        q.Add(d_[s1], p_);
      });
    }
    q *= scale_;
  }

  void DisplacementRow(DenseMatrix& M) {
    const auto dim = a_.Height();
    const auto n = fields_.n;
    L_.SetSize(dim);
    L_ = 0.0;
    // Each direction to a (0), to the first gradient (1) or to the
    // second (2).
    auto ways = 1;
    for (auto i = 0; i < n; i++) {
      ways *= 3;
    }
    for (auto way = 0; way < ways; way++) {
      auto set = 0, first = -1, second = -1;
      auto many = false;
      auto code = way;
      for (auto i = 0; i < n; i++, code /= 3) {
        const auto where = code % 3;
        if (where == 0) {
          set |= 1 << i;
        } else if (where == 1) {
          many = many || first >= 0;
          first = i;
        } else {
          many = many || second >= 0;
          second = i;
        }
      }
      if (many) {
        continue;
      }
      const auto& x = first < 0 ? g_ : gi_[first];
      const auto& y = second < 0 ? g_ : gi_[second];
      ForEachSplit(set, [&](int s1, int s2, int s3) {
        // The test gradient with the determinant's directions:
        // (x . R[s2] a R[s3]^T y) times d's derivative.
        R_[s3].MultTranspose(y, p_);
        a_.Mult(p_, q_);  // a R[s3]^T y
        R_[s2].Mult(q_, p_);
        L_.Add(x * p_, Dd_[s1]);
        // With the left inverse's: x . R[s2 + V] (a R[s3]^T y).
        AddInverseWithTest(s2, d_[s1], x, q_);
        // With the right inverse's: y . R[s3 + V] (a R[s2]^T x).
        R_[s2].MultTranspose(x, p_);
        a_.Mult(p_, q_);
        AddInverseWithTest(s3, d_[s1], y, q_);
      });
    }
    // On V itself: K_V = F^-1 V.
    M.SetSize(dim);
    MultAtB(Finv_, L_, M);
    M *= 0.5 * scale_;
  }

 private:
  static void AddTransposed(real_t c, const DenseMatrix& A, DenseMatrix& to) {
    const auto n = A.Height();
    for (auto i = 0; i < n; i++) {
      for (auto j = 0; j < n; j++) {
        to(i, j) += c * A(j, i);
      }
    }
  }

  // The ways of giving the directions of a set to the three factors.
  template <class Do>
  static void ForEachSplit(int set, Do&& with) {
    for (auto s1 = set;; s1 = (s1 - 1) & set) {
      const auto others = set & ~s1;
      for (auto s2 = others;; s2 = (s2 - 1) & others) {
        with(s1, s2, others & ~s2);
        if (s2 == 0) {
          break;
        }
      }
      if (s1 == 0) {
        break;
      }
    }
  }

  // weight times the derivative in K_V of x . R[set + V] b, added to L.
  void AddInverseWithTest(int set, real_t weight, const Vector& x,
                          const Vector& b) {
    if (set == 0) {
      AddMult_a_VWt(-weight, x, b, L_);
      return;
    }
    if (set != 3) {
      const auto& K = K_[set == 1 ? 0 : 1];
      K.Mult(b, r_);
      AddMult_a_VWt(weight, x, r_, L_);
      K.MultTranspose(x, r_);
      AddMult_a_VWt(weight, r_, b, L_);
      return;
    }
    K01_.Mult(b, r_);
    AddMult_a_VWt(-weight, x, r_, L_);
    K10_.Mult(b, r_);
    AddMult_a_VWt(-weight, x, r_, L_);
    K_[0].MultTranspose(x, r_);
    K_[1].Mult(b, s_);
    AddMult_a_VWt(-weight, r_, s_, L_);
    K_[1].MultTranspose(x, r_);
    K_[0].Mult(b, s_);
    AddMult_a_VWt(-weight, r_, s_, L_);
    K01_.MultTranspose(x, r_);
    AddMult_a_VWt(-weight, r_, b, L_);
    K10_.MultTranspose(x, r_);
    AddMult_a_VWt(-weight, r_, b, L_);
  }

  Diffeomorphism* map_;
  GravityOnMesh fields_;
  real_t scale_;
  DenseMatrix Finv_, a_, G_, K_[2], K01_, K10_, R_[4], Dd_[4], L_;
  real_t d_[4] = {1.0, 0.0, 0.0, 0.0};
  Vector g_, gi_[2], p_, q_, r_, s_;
};

// On one mesh: a neutral fluid region's state as its forms read it, and
// of each of one or two directions the continued displacement, the
// potential and the change of the region's shift.
struct FluidOnMesh {
  ProfileFluidState state;
  const GridFunction* u[2] = {nullptr, nullptr};
  const GridFunction* potential[2] = {nullptr, nullptr};
  real_t shift[2] = {0.0, 0.0};
  int n = 0;
  // With the rate and the centre as unknowns: the applied potential as
  // the centrifugal one it is, and the directions' changes of the two
  // (null: none).
  const CentrifugalSpatialPotential* spin = nullptr;
  const Vector* rate[2] = {nullptr, nullptr};
  const Vector* centre[2] = {nullptr, nullptr};
};

// The gradient, in a direction more, of an applied potential's
// derivative along the displacements (and, with the rate and the centre
// as unknowns, their changes) of a set of none, one or two directions:
// in the place and, with those unknowns, in the rate (the gradient in
// the centre is minus the place's). The potential's gradient; its
// second derivative on a displacement; its third on two.
void PotentialJet(const SpatialPotential& psi,
                  const CentrifugalSpatialPotential* spin, const Vector& x,
                  int m, const Vector* const* V, const Vector* const* rate,
                  const Vector* const* centre, Vector& in_place,
                  Vector& in_rate) {
  if (spin) {
    spin->MixedGradient(x, m, V, rate, centre, in_place, in_rate);
    return;
  }
  in_rate.SetSize(0);
  if (m == 0) {
    psi.Gradient(x, in_place);
  } else if (m == 1) {
    auto H = DenseMatrix(x.Size());
    psi.Hessian(x, H);
    in_place.SetSize(x.Size());
    H.Mult(*V[0], in_place);
  } else if (psi.HessianDependsOnPlace()) {
    psi.ThirdDerivative(x, *V[0], *V[1], in_place);
  } else {
    in_place.SetSize(x.Size());
    in_place = 0.0;
  }
}

// The variations of a neutral fluid region's term -int Pi(c) J, at the
// level c = zeta + psi(x) - gamma (psi an applied potential at the
// point's place, where there is one), along one or two directions of the
// state, as what a test direction is put on. With P = -Pi (so that
// P' is the density) and the level's variations along directions
//   c[i] = eta_i - dgamma_i + g . V_i,  c[ij] = V_i . H V_j,
// g and H the applied potential's gradient and second derivative, and
// for a set R of directions and a shift k of the order
//   Q_k(R) = sum over the partitions of R of P^(blocks + k) prod c[block]
// (P^(k);  P^(k+1) c[i];  P^(k+2) c[i] c[j] + P^(k+1) c[ij]), the
// derivative along the directions D and a test direction t is
//   sum over S in D of
//     [sum over B in S of c[B + t] Q_1(S - B)] J d[D - S]
//     + Q_0(S) J d[D - S + t],
// d the determinant's derivatives as gravity has them. The test
// direction is in c[B + t] by its potential's value, its shift and its
// displacement's value (on g, H V_i or the third derivative on V_i,
// V_j), and in d[.. + t] by its displacement's gradient. So:
//   on the test potential's value (and, negated and integrated, on the
//   test shift):  sum over S of Q_1(S) J d[D - S];
//   on the test displacement's value:  sum over S, B of
//     Q_1(S - B) J d[D - S] (g; H V_i; the third derivative on V_i, V_j);
//   on its gradient:  sum over S of Q_0(S) J F^-T Dd[D - S].
class FluidVariationAtPoint {
 public:
  explicit FluidVariationAtPoint(const FluidOnMesh& fields) : fields_(fields) {}

  // False where the point is not the region's.
  bool Set(ElementTransformation& T, const IntegrationPoint& ip) {
    if (!fields_.state.Holds(T)) {
      return false;
    }
    const auto n = fields_.n;
    const auto& state = fields_.state;
    T.SetIntPoint(&ip);
    const auto c = state.Level(T, ip);
    T.SetIntPoint(&ip);
    const auto& profile = *state.profile;
    P_[0] = -profile.Pressure(c);
    P_[1] = profile.Density(c);
    P_[2] = profile.DensityDerivative(c);
    P_[3] = n == 2 ? profile.DensitySecondDerivative(c) : real_t{0};
    state.map->EvalGradient(Finv_, T, ip);
    const auto dim = Finv_.Height();
    J_ = Finv_.Det();
    Finv_.Invert();
    applied_ = state.applied != nullptr;
    if (applied_) {
      MappedPosition(state.map, T, ip, x_);
      PotentialJet(*state.applied, fields_.spin, x_, 0, nullptr, nullptr,
                   nullptr, in_place_[0], in_rate_[0]);
    }
    // A direction on the jet of a set: on its displacement, and on its
    // changes of the rate and of the centre.
    const auto on = [&](int set, int i) {
      auto sum = in_place_[set] * V_[i];
      if (fields_.spin) {
        if (fields_.rate[i]) {
          sum += in_rate_[set] * *fields_.rate[i];
        }
        if (fields_.centre[i]) {
          sum -= in_place_[set] * *fields_.centre[i];
        }
      }
      return sum;
    };
    for (auto i = 0; i < n; i++) {
      T.SetIntPoint(&ip);
      fields_.u[i]->GetVectorGradient(T, G_);
      K_[i].SetSize(dim);
      mfem::Mult(Finv_, G_, K_[i]);
      T.SetIntPoint(&ip);
      c1_[i] = fields_.potential[i]->GetValue(T, ip) - fields_.shift[i];
      if (applied_) {
        T.SetIntPoint(&ip);
        fields_.u[i]->GetVectorValue(T, ip, V_[i]);
        c1_[i] += on(0, i);
        const Vector* V[1] = {&V_[i]};
        PotentialJet(*state.applied, fields_.spin, x_, 1, V, &fields_.rate[i],
                     &fields_.centre[i], in_place_[1 << i], in_rate_[1 << i]);
      }
    }
    c2_ = 0.0;
    if (n == 2 && applied_) {
      c2_ = on(1, 1);
      const Vector* V[2] = {&V_[0], &V_[1]};
      PotentialJet(*state.applied, fields_.spin, x_, 2, V, fields_.rate,
                   fields_.centre, in_place_[3], in_rate_[3]);
    }
    T.SetIntPoint(&ip);
    // The determinant's derivatives along the sets of directions, and
    // with a direction more.
    const auto identity = [dim](real_t value, DenseMatrix& M) {
      M.SetSize(dim);
      M = 0.0;
      for (auto k = 0; k < dim; k++) {
        M(k, k) = value;
      }
    };
    d_[0] = 1.0;
    identity(1.0, Dd_[0]);
    real_t t[2] = {0.0, 0.0};
    for (auto i = 0; i < n; i++) {
      const auto s = 1 << i;
      t[i] = K_[i].Trace();
      d_[s] = t[i];
      identity(t[i], Dd_[s]);
      AddTransposed(-1.0, K_[i], Dd_[s]);
    }
    if (n == 2) {
      K01_.SetSize(dim);
      K10_.SetSize(dim);
      mfem::Mult(K_[0], K_[1], K01_);
      mfem::Mult(K_[1], K_[0], K10_);
      d_[3] = t[0] * t[1] - K01_.Trace();
      identity(d_[3], Dd_[3]);
      AddTransposed(-t[0], K_[1], Dd_[3]);
      AddTransposed(-t[1], K_[0], Dd_[3]);
      AddTransposed(1.0, K01_, Dd_[3]);
      AddTransposed(1.0, K10_, Dd_[3]);
    }
    return true;
  }

  // On the test potential's value; minus it on the test shift.
  real_t OnPotential() const {
    const auto all = (1 << fields_.n) - 1;
    auto sum = real_t{0};
    for (auto set = 0; set <= all; set++) {
      sum += Q(set, 1) * d_[all & ~set];
    }
    return J_ * sum;
  }

  // On the test displacement's value (with an applied potential).
  void OnValue(Vector& f) const {
    const auto dim = Finv_.Height();
    f.SetSize(dim);
    f = 0.0;
    if (!applied_) {
      return;
    }
    const auto all = (1 << fields_.n) - 1;
    for (auto set = 0; set <= all; set++) {
      const auto weight = J_ * d_[all & ~set];
      for (auto in = set;; in = (in - 1) & set) {
        f.Add(weight * Q(set & ~in, 1), in_place_[in]);
        if (in == 0) {
          break;
        }
      }
    }
  }

  // On the test changes of the rate (the first three) and of the centre
  // (the last three), with those as unknowns.
  void OnParameters(real_t* six) const {
    const auto all = (1 << fields_.n) - 1;
    for (auto set = 0; set <= all; set++) {
      const auto weight = J_ * d_[all & ~set];
      for (auto in = set;; in = (in - 1) & set) {
        const auto q = weight * Q(set & ~in, 1);
        for (auto k = 0; k < 3; k++) {
          six[k] += q * in_rate_[in](k);
          six[3 + k] -= q * in_place_[in](k);
        }
        if (in == 0) {
          break;
        }
      }
    }
  }

  // On the test displacement's gradient.
  void OnGradient(DenseMatrix& M) {
    const auto dim = Finv_.Height();
    const auto all = (1 << fields_.n) - 1;
    L_.SetSize(dim);
    L_ = 0.0;
    for (auto set = 0; set <= all; set++) {
      L_.Add(J_ * Q(set, 0), Dd_[all & ~set]);
    }
    M.SetSize(dim);
    MultAtB(Finv_, L_, M);
  }

  int Dimension() const { return Finv_.Height(); }

 private:
  static void AddTransposed(real_t c, const DenseMatrix& A, DenseMatrix& to) {
    const auto n = A.Height();
    for (auto i = 0; i < n; i++) {
      for (auto j = 0; j < n; j++) {
        to(i, j) += c * A(j, i);
      }
    }
  }

  real_t Q(int set, int k) const {
    switch (set) {
      case 0:
        return P_[k];
      case 1:
        return P_[k + 1] * c1_[0];
      case 2:
        return P_[k + 1] * c1_[1];
      default:
        return P_[k + 2] * c1_[0] * c1_[1] + P_[k + 1] * c2_;
    }
  }

  FluidOnMesh fields_;
  real_t P_[4] = {0.0, 0.0, 0.0, 0.0}, J_ = 1.0, d_[4] = {1.0, 0.0, 0.0, 0.0};
  real_t c1_[2] = {0.0, 0.0}, c2_ = 0.0;
  bool applied_ = false;
  DenseMatrix Finv_, G_, K_[2], K01_, K10_, Dd_[4], L_;
  // The applied potential's jets by the sets of directions.
  Vector x_, V_[2], in_place_[4], in_rate_[4];
};

class FluidOnPotentialCoefficient : public Coefficient {
 public:
  explicit FluidOnPotentialCoefficient(const FluidOnMesh& fields)
      : at_(fields) {}
  real_t Eval(ElementTransformation& T, const IntegrationPoint& ip) override {
    held_ = at_.Set(T, ip);
    return held_ ? at_.OnPotential() : real_t{0};
  }
  // At the point of the last Eval(): added to six numbers with a weight.
  void AddOnParameters(real_t weight, real_t* six) const {
    if (held_) {
      real_t at_point[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
      at_.OnParameters(at_point);
      for (auto k = 0; k < 6; k++) {
        six[k] += weight * at_point[k];
      }
    }
  }

 private:
  FluidVariationAtPoint at_;
  bool held_ = false;
};

class FluidOnValueCoefficient : public VectorCoefficient {
 public:
  FluidOnValueCoefficient(int dim, const FluidOnMesh& fields)
      : VectorCoefficient(dim), at_(fields) {}
  void Eval(Vector& f, ElementTransformation& T,
            const IntegrationPoint& ip) override {
    if (at_.Set(T, ip)) {
      at_.OnValue(f);
    } else {
      f.SetSize(vdim);
      f = 0.0;
    }
  }

 private:
  FluidVariationAtPoint at_;
};

class FluidOnGradientCoefficient : public MatrixCoefficient {
 public:
  FluidOnGradientCoefficient(int dim, const FluidOnMesh& fields)
      : MatrixCoefficient(dim), at_(fields) {}
  void Eval(DenseMatrix& M, ElementTransformation& T,
            const IntegrationPoint& ip) override {
    if (at_.Set(T, ip)) {
      at_.OnGradient(M);
    } else {
      M.SetSize(height);
      M = 0.0;
    }
  }

 private:
  FluidVariationAtPoint at_;
};

// The variations of a mass in an applied potential, weight psi(x) at
// the point's place, along one or two directions, on a test
// displacement's value: the weight times the potential's jet along
// them. With the rate and the centre as unknowns, the same on their
// test changes (AddOnParameters()).
class AppliedVariationCoefficient : public VectorCoefficient {
 public:
  AppliedVariationCoefficient(int dim, const SpatialPotential& psi,
                              const CentrifugalSpatialPotential* spin,
                              Diffeomorphism* map, Coefficient& weight,
                              const GridFunction* const* u,
                              const Vector* const* rate,
                              const Vector* const* centre, int n)
      : VectorCoefficient(dim),
        psi_(&psi),
        spin_(spin),
        map_(map),
        weight_(&weight),
        n_(n) {
    for (auto i = 0; i < 2; i++) {
      u_[i] = i < n ? u[i] : nullptr;
      rate_[i] = i < n && rate ? rate[i] : nullptr;
      centre_[i] = i < n && centre ? centre[i] : nullptr;
    }
  }
  void Eval(Vector& f, ElementTransformation& T,
            const IntegrationPoint& ip) override {
    MappedPosition(map_, T, ip, x_);
    const Vector* V[2] = {&V_[0], &V_[1]};
    for (auto i = 0; i < n_; i++) {
      T.SetIntPoint(&ip);
      u_[i]->GetVectorValue(T, ip, V_[i]);
    }
    PotentialJet(*psi_, spin_, x_, n_, V, rate_, centre_, f, in_rate_);
    T.SetIntPoint(&ip);
    weight_at_ = weight_->Eval(T, ip);
    T.SetIntPoint(&ip);
    in_place_ = f;
    f *= weight_at_;
  }
  // At the point of the last Eval(): added to six numbers with a weight.
  void AddOnParameters(real_t weight, real_t* six) const {
    for (auto k = 0; k < 3; k++) {
      six[k] += weight * weight_at_ * in_rate_(k);
      six[3 + k] -= weight * weight_at_ * in_place_(k);
    }
  }

 private:
  const SpatialPotential* psi_;
  const CentrifugalSpatialPotential* spin_;
  Diffeomorphism* map_;
  Coefficient* weight_;
  const GridFunction* u_[2];
  const Vector* rate_[2];
  const Vector* centre_[2];
  int n_;
  real_t weight_at_ = 0.0;
  Vector x_, V_[2], in_place_, in_rate_;
};

// On the body's surface: the ocean's quantities at the state (the
// column's change from the reference, the water's weight where the
// place is wet, the reference's column), the applied potential, and of
// each of one or two directions the displacement, the potential (on
// the body's mesh) and the changes of the sea surface's level and,
// with the rate and the centre as unknowns, of those.
struct OceanOnSurface {
  Coefficient* change = nullptr;
  Coefficient* weight = nullptr;
  Coefficient* reference_column = nullptr;
  const SpatialPotential* applied = nullptr;
  const CentrifugalSpatialPotential* spin = nullptr;
  Diffeomorphism* map = nullptr;
  const GridFunction* u[2] = {nullptr, nullptr};
  const GridFunction* potential[2] = {nullptr, nullptr};
  real_t sea[2] = {0.0, 0.0};
  const Vector* rate[2] = {nullptr, nullptr};
  const Vector* centre[2] = {nullptr, nullptr};
  int n = 0;
};

// The variations of the ocean's term, gamma_w m - int [N(y) - column0
// psi(x)] over the surface, y = gamma_w - zeta - psi(x) the sea
// surface's level against the potential at the particle, along one or
// two directions of the state. N' is the column's change from the
// reference, N'' the water's weight (rho_w / g) where the place is wet,
// and there is nothing further where no shore is: the ocean's function
// is the state's. With P = -N, the variations y[i] = dgamma_i - eta_i -
// D psi[Z_i], y[ij] = -D^2 psi[Z_i, Z_j], and Q_1 as the fluid's has it
// (P'; P'' y[i]; P'' y[ij]), the derivative along the directions D and a
// test direction is sum over B in D of y[B + t] Q_1(D - B), so:
//   on the test level of the sea:  Q_1(D);
//   on the test potential's value:  -Q_1(D);
//   on the test displacement's value, and on the test changes of the
//   rate and the centre:  -sum over B of Q_1(D - B) (the potential's jet
//   along B), with the reference's column as a mass in the potential,
//   column0 times the jet along D.
class OceanVariationAtPoint {
 public:
  explicit OceanVariationAtPoint(const OceanOnSurface& fields)
      : fields_(fields) {}

  void Set(ElementTransformation& T, const IntegrationPoint& ip) {
    const auto n = fields_.n;
    T.SetIntPoint(&ip);
    P_[1] = -fields_.change->Eval(T, ip);
    T.SetIntPoint(&ip);
    P_[2] = -fields_.weight->Eval(T, ip);
    T.SetIntPoint(&ip);
    column0_ = fields_.reference_column->Eval(T, ip);
    applied_ = fields_.applied != nullptr;
    if (applied_) {
      MappedPosition(fields_.map, T, ip, x_);
      PotentialJet(*fields_.applied, fields_.spin, x_, 0, nullptr, nullptr,
                   nullptr, in_place_[0], in_rate_[0]);
    }
    const auto on = [&](int set, int i) {
      auto sum = in_place_[set] * V_[i];
      if (fields_.spin) {
        if (fields_.rate[i]) {
          sum += in_rate_[set] * *fields_.rate[i];
        }
        if (fields_.centre[i]) {
          sum -= in_place_[set] * *fields_.centre[i];
        }
      }
      return sum;
    };
    for (auto i = 0; i < n; i++) {
      T.SetIntPoint(&ip);
      y1_[i] = fields_.sea[i] - fields_.potential[i]->GetValue(T, ip);
      if (applied_) {
        T.SetIntPoint(&ip);
        fields_.u[i]->GetVectorValue(T, ip, V_[i]);
        y1_[i] -= on(0, i);
        const Vector* V[1] = {&V_[i]};
        PotentialJet(*fields_.applied, fields_.spin, x_, 1, V, &fields_.rate[i],
                     &fields_.centre[i], in_place_[1 << i], in_rate_[1 << i]);
      }
    }
    y2_ = 0.0;
    if (n == 2 && applied_) {
      y2_ = -on(1, 1);
      const Vector* V[2] = {&V_[0], &V_[1]};
      PotentialJet(*fields_.applied, fields_.spin, x_, 2, V, fields_.rate,
                   fields_.centre, in_place_[3], in_rate_[3]);
    }
    T.SetIntPoint(&ip);
  }

  // On the test level of the sea; minus it on the test potential.
  real_t OnSea() const { return Q((1 << fields_.n) - 1); }

  bool HasPotential() const { return applied_; }

  // On the test displacement's value.
  void OnValue(Vector& f) const {
    const auto all = (1 << fields_.n) - 1;
    f.SetSize(x_.Size());
    f = 0.0;
    for (auto in = all;; in = (in - 1) & all) {
      f.Add(-Q(all & ~in), in_place_[in]);
      if (in == 0) {
        break;
      }
    }
    f.Add(column0_, in_place_[all]);
  }

  // On the test changes of the rate and of the centre.
  void AddOnParameters(real_t weight, real_t* six) const {
    const auto all = (1 << fields_.n) - 1;
    for (auto in = all;; in = (in - 1) & all) {
      const auto q = weight * ((in == all ? column0_ : real_t{0}) - Q(all & ~in));
      for (auto k = 0; k < 3; k++) {
        six[k] += q * in_rate_[in](k);
        six[3 + k] -= q * in_place_[in](k);
      }
      if (in == 0) {
        break;
      }
    }
  }

 private:
  real_t Q(int set) const {
    switch (set) {
      case 0:
        return P_[1];
      case 1:
        return P_[2] * y1_[0];
      case 2:
        return P_[2] * y1_[1];
      default:
        return P_[2] * y2_;
    }
  }

  OceanOnSurface fields_;
  real_t P_[3] = {0.0, 0.0, 0.0}, column0_ = 0.0;
  real_t y1_[2] = {0.0, 0.0}, y2_ = 0.0;
  bool applied_ = false;
  Vector x_, V_[2], in_place_[4], in_rate_[4];
};

class OceanOnPotentialCoefficient : public Coefficient {
 public:
  explicit OceanOnPotentialCoefficient(const OceanOnSurface& fields)
      : at_(fields) {}
  real_t Eval(ElementTransformation& T, const IntegrationPoint& ip) override {
    at_.Set(T, ip);
    return -at_.OnSea();
  }
  // At the point of the last Eval().
  const OceanVariationAtPoint& At() const { return at_; }

 private:
  OceanVariationAtPoint at_;
};

class OceanOnValueCoefficient : public VectorCoefficient {
 public:
  OceanOnValueCoefficient(int dim, const OceanOnSurface& fields)
      : VectorCoefficient(dim), at_(fields) {}
  void Eval(Vector& f, ElementTransformation& T,
            const IntegrationPoint& ip) override {
    at_.Set(T, ip);
    at_.OnValue(f);
  }

 private:
  OceanVariationAtPoint at_;
};

// On the body's surface: minus a mask times the applied potential's
// second derivative on two directions of the state (their
// displacements at the point's place and, with the rate and the centre
// as unknowns, their changes of those): the derivative along one of
// the level's variation along the other.
class LevelSecondVariationCoefficient : public Coefficient {
 public:
  LevelSecondVariationCoefficient(std::unique_ptr<GridFunction> first,
                                  std::unique_ptr<GridFunction> second,
                                  const Vector& first_omega,
                                  const Vector& second_omega,
                                  const SpatialPotential* applied,
                                  const CentrifugalSpatialPotential* spin,
                                  Diffeomorphism* map,
                                  std::unique_ptr<Coefficient> mask)
      : applied_(applied), spin_(spin), map_(map), mask_(std::move(mask)) {
    u_[0] = std::move(first);
    u_[1] = std::move(second);
    const Vector* omega[2] = {&first_omega, &second_omega};
    for (auto i = 0; i < 2; i++) {
      rate_[i].SetSize(3);
      rate_[i] = 0.0;
      centre_[i].SetSize(3);
      centre_[i] = 0.0;
      for (auto c = 0; c < omega[i]->Size(); c++) {
        (c < 3 ? rate_[i](c) : centre_[i](c - 3)) = (*omega[i])(c);
      }
    }
  }
  real_t Eval(ElementTransformation& T, const IntegrationPoint& ip) override {
    if (!applied_) {
      return 0.0;
    }
    auto mask = real_t{1};
    if (mask_) {
      T.SetIntPoint(&ip);
      mask = mask_->Eval(T, ip);
      if (mask == 0.0) {
        return 0.0;
      }
    }
    MappedPosition(map_, T, ip, x_);
    for (auto i = 0; i < 2; i++) {
      T.SetIntPoint(&ip);
      u_[i]->GetVectorValue(T, ip, V_[i]);
    }
    T.SetIntPoint(&ip);
    const Vector* V[1] = {&V_[0]};
    const Vector* rate[1] = {&rate_[0]};
    const Vector* centre[1] = {&centre_[0]};
    PotentialJet(*applied_, spin_, x_, 1, V, rate, centre, in_place_, in_rate_);
    auto value = in_place_ * V_[1];
    if (spin_) {
      value += in_rate_ * rate_[1] - in_place_ * centre_[1];
    }
    return -mask * value;
  }

 private:
  std::unique_ptr<GridFunction> u_[2];
  Vector rate_[2], centre_[2];
  const SpatialPotential* applied_;
  const CentrifugalSpatialPotential* spin_;
  Diffeomorphism* map_;
  std::unique_ptr<Coefficient> mask_;
  Vector x_, V_[2], in_place_, in_rate_;
};

class GravityPotentialRowCoefficient : public VectorCoefficient {
 public:
  GravityPotentialRowCoefficient(int dim, Diffeomorphism& map,
                                 const GravityOnMesh& fields, real_t four_pi_G)
      : VectorCoefficient(dim), at_(map, fields, four_pi_G) {}
  void Eval(Vector& q, ElementTransformation& T,
            const IntegrationPoint& ip) override {
    at_.Set(T, ip);
    at_.PotentialRow(q);
  }

 private:
  GravityVariationAtPoint at_;
};

class GravityDisplacementRowCoefficient : public MatrixCoefficient {
 public:
  GravityDisplacementRowCoefficient(int dim, Diffeomorphism& map,
                                    const GravityOnMesh& fields,
                                    real_t four_pi_G)
      : MatrixCoefficient(dim), at_(map, fields, four_pi_G) {}
  void Eval(DenseMatrix& M, ElementTransformation& T,
            const IntegrationPoint& ip) override {
    at_.Set(T, ip);
    at_.DisplacementRow(M);
  }

 private:
  GravityVariationAtPoint at_;
};

// The slope (order 1) or the second derivative (order 2) of a matrix at
// a point in a coefficient of a law that the caller moves uniformly, by
// central differences; times a weight where one is given.
class SlopeInCoefficient : public MatrixCoefficient {
 public:
  SlopeInCoefficient(MatrixCoefficient& inner,
                     const std::function<void(real_t)>& move, real_t step,
                     int order = 1, Coefficient* weight = nullptr)
      : MatrixCoefficient(inner.GetHeight(), inner.GetWidth()),
        inner_(&inner),
        move_(&move),
        step_(step),
        order_(order),
        weight_(weight) {}

  void Eval(DenseMatrix& M, ElementTransformation& T,
            const IntegrationPoint& ip) override {
    (*move_)(step_);
    T.SetIntPoint(&ip);
    inner_->Eval(M, T, ip);
    (*move_)(-step_);
    T.SetIntPoint(&ip);
    inner_->Eval(minus_, T, ip);
    (*move_)(0.0);
    if (order_ == 1) {
      M -= minus_;
      M *= 0.5 / step_;
    } else {
      M += minus_;
      T.SetIntPoint(&ip);
      inner_->Eval(minus_, T, ip);
      M.Add(-2.0, minus_);
      M *= 1.0 / (step_ * step_);
    }
    if (weight_) {
      T.SetIntPoint(&ip);
      M *= weight_->Eval(T, ip);
    }
    T.SetIntPoint(&ip);
  }

 private:
  MatrixCoefficient* inner_;
  const std::function<void(real_t)>* move_;
  real_t step_;
  int order_;
  Coefficient* weight_;
  DenseMatrix minus_;
};

// At the points of a rule: minus a matrix on the gradient of a field.
void MinusOnGradientAtPoints(QuadratureSpace& space, FiniteElementSpace& fes,
                             MatrixCoefficient& matrix,
                             const GridFunction& field,
                             QuadratureFunction& out) {
  out.SetSpace(&space, 1);
  auto* mesh = fes.GetMesh();
  auto gradient = DenseMatrix(), M = DenseMatrix();
  auto point = 0;
  for (auto element = 0; element < mesh->GetNE(); element++) {
    auto* T = mesh->GetElementTransformation(element);
    const auto& rule = space.GetIntRule(element);
    for (auto q = 0; q < rule.GetNPoints(); q++, point++) {
      const auto& ip = rule.IntPoint(q);
      T->SetIntPoint(&ip);
      matrix.Eval(M, *T, ip);
      T->SetIntPoint(&ip);
      field.GetVectorGradient(*T, gradient);
      auto sum = real_t{0};
      for (auto k = 0; k < M.Height() * M.Width(); k++) {
        sum += M.GetData()[k] * gradient.GetData()[k];
      }
      out(point) = -sum;
    }
  }
}

// The linear form of a matrix on the gradient of a test function, on a
// rule; on the dofs, each rank's part.
void OnGradientForm(FiniteElementSpace& fes, MatrixCoefficient& matrix,
                    const IntegrationRule* rule, Vector& out) {
  auto form = detail::MakeLinearForm(&fes);
  form->AddDomainIntegrator(
      new DomainLFDeformationGradientIntegrator(matrix, rule));
  form->Assemble();
  out = *form;
}

// The integral over the mesh of a field at the points of a rule against
// a coefficient, on that rule, summed over the ranks.
real_t IntegralAtPoints(QuadratureSpace& space, FiniteElementSpace& fes,
                        const QuadratureFunction& field, Coefficient& against,
                        const char* where) {
  MFEM_VERIFY(field.Size() == space.GetSize(),
              where << ": a field at the law's points.");
  auto* mesh = fes.GetMesh();
  auto sum = real_t{0};
  auto point = 0;
  for (auto element = 0; element < mesh->GetNE(); element++) {
    auto* T = mesh->GetElementTransformation(element);
    const auto& rule = space.GetIntRule(element);
    for (auto q = 0; q < rule.GetNPoints(); q++, point++) {
      const auto& ip = rule.IntPoint(q);
      T->SetIntPoint(&ip);
      const auto value = against.Eval(*T, ip);
      T->SetIntPoint(&ip);
      sum += ip.weight * T->Weight() * field(point) * value;
    }
  }
#ifdef MFEM_USE_MPI
  if (auto* pfes = dynamic_cast<ParFiniteElementSpace*>(&fes)) {
    MPI_Allreduce(MPI_IN_PLACE, &sum, 1, MPITypeMap<real_t>::mpi_type, MPI_SUM,
                  pfes->GetComm());
  }
#endif
  return sum;
}

// The diagonal of the box about a mesh, the whole mesh's.
real_t SizeOfMesh(Mesh& mesh) {
  auto low = Vector(), high = Vector();
#ifdef MFEM_USE_MPI
  if (auto* pmesh = dynamic_cast<ParMesh*>(&mesh)) {
    pmesh->GetBoundingBox(low, high, 1);
    high -= low;
    return high.Norml2();
  }
#endif
  mesh.GetBoundingBox(low, high, 1);
  high -= low;
  return high.Norml2();
}

// The greatest size of a vector's entries, over the ranks.
real_t Greatest(const FiniteElementSpace& fes, const Vector& v) {
  auto most = v.Size() > 0 ? v.Normlinf() : real_t{0};
#ifdef MFEM_USE_MPI
  if (const auto* pfes = dynamic_cast<const ParFiniteElementSpace*>(&fes)) {
    MPI_Allreduce(MPI_IN_PLACE, &most, 1, MPITypeMap<real_t>::mpi_type, MPI_MAX,
                  pfes->GetComm());
  }
#endif
  (void)fes;
  return most;
}

// The pairing of a dual vector assembled as a linear form with a field.
real_t Pair(LinearForm& b, GridFunction& u) {
#ifdef MFEM_USE_MPI
  if (auto* pb = dynamic_cast<ParLinearForm*>(&b)) {
    return (*pb)(*static_cast<ParGridFunction*>(&u));
  }
#endif
  return b(u);
}

}  // namespace

QuasiStaticClampedProblem::QuasiStaticClampedProblem(
    FiniteElementSpace* fes, MaterialLaw& law, const Array<int>& ess_bdr,
    VectorCoefficient& traction, const Array<int>& traction_marker,
    VectorCoefficient* dirichlet, Diffeomorphism* equilibrium)
    : fes_(fes),
      law_(&law),
      ess_bdr_(ess_bdr),
      traction_marker_(traction_marker),
      traction_(&traction),
      dirichlet_(dirichlet) {
  const auto dim = fes->GetMesh()->SpaceDimension();
  MFEM_VERIFY(fes->GetVDim() == dim && law.SpaceDim() == dim,
              "QuasiStaticClampedProblem: the space and the law must have the "
              "dimension of the mesh.");
  u_ = detail::MakeGridFunction(fes);
  *u_ = 0.0;
  // The configuration is the equilibrium mapping displaced by u, and the
  // law one about the mesh.
  identity_ = std::make_unique<IdentityDiffeomorphism>(dim);
  auto& base = equilibrium ? *equilibrium : *identity_;
  auto* about_mesh = &law;
  if (!base.IsIdentity()) {
    mapped_law_ = std::make_unique<MappedMaterialLaw>(law, base);
    about_mesh = mapped_law_.get();
  }
  map_ = std::make_unique<DisplacedDiffeomorphism>(base);
  map_->AddField(*u_);
  energy_c_ = std::make_unique<StrainEnergyDensityCoefficient>(
      *about_mesh, *map_, &base);
  stress_c_ = std::make_unique<FirstPiolaKirchhoffStressCoefficient>(
      *about_mesh, *map_, &base);
  tangent_stress_c_ = std::make_unique<SecondPiolaKirchhoffStressCoefficient>(
      *about_mesh, *map_);
  tangent_c_ =
      std::make_unique<MaterialTangentCoefficient>(*about_mesh, *map_);
  about_mesh_ = about_mesh;
  base_ = &base;
  rheology_ = std::make_unique<ReferentialElasticRheology>(
      dim, *tangent_c_, *tangent_stress_c_, *map_, law.SymmetricTangent());
  auto none = Vector(dim);
  none = 0.0;
  zero_ = std::make_unique<VectorConstantCoefficient>(none);
  // The tangent problem solves for corrections: no loads of its own, and
  // on the clamped part what the displacement still lacks of its
  // prescribed value. That is the whole of the prescribed value at a
  // first iteration from the reference, where the tangent then carries
  // the boundary data into the body, and zero afterwards.
  state_c_ = std::make_unique<VectorGridFunctionCoefficient>(u_.get());
  lacking_c_ = std::make_unique<VectorSumCoefficient>(
      dirichlet_ ? *dirichlet_ : *zero_, *state_c_, 1.0, -1.0);
  tangent_ = std::make_unique<LinearQuasiStaticClampedProblem>(
      fes, *rheology_, ess_bdr_, *zero_, traction_marker_, lacking_c_.get());

  // The stiffness is integrated with the rule of the residual, where one
  // rule serves every element, so that the tangent is the derivative of
  // the residual as assembled.
  auto* mesh = fes->GetMesh();
  const auto generator = mesh->MeshGenerator();
  if (mesh->GetNE() > 0 && (generator == 1 || generator == 2)) {
    auto* T = mesh->GetElementTransformation(0);
    const auto* fe = fes->GetFE(0);
    const auto& rule =
        IntRules.Get(fe->GetGeomType(), QuadratureOrder(*fe, *T));
    auto& integrators = *tangent_->StiffnessIntegrators().GetDBFI();
    for (auto* integrator : integrators) {
      integrator->SetIntRule(&rule);
    }
  }

  internal_ = detail::MakeLinearForm(fes);
  internal_->AddDomainIntegrator(
      new DomainLFDeformationGradientIntegrator(*stress_c_));
  load_ = detail::MakeLinearForm(fes);
  load_->AddBoundaryIntegrator(new VectorBoundaryLFIntegrator(*traction_),
                               traction_marker_);
}

QuasiStaticClampedProblem::~QuasiStaticClampedProblem() = default;

void QuasiStaticClampedProblem::SetBodyForce(VectorCoefficient& force) {
  MFEM_VERIFY(!body_force_ && !load_assembled_,
              "QuasiStaticClampedProblem::SetBodyForce: set the body force "
              "once, before the first evaluation.");
  body_force_ = &force;
  load_->AddDomainIntegrator(new VectorDomainLFIntegrator(force));
}

void QuasiStaticClampedProblem::SetStressLoad(MatrixCoefficient& stress) {
  MFEM_VERIFY(!stress_load_ && !load_assembled_,
              "QuasiStaticClampedProblem::SetStressLoad: set the load once, "
              "before the first evaluation.");
  stress_load_ = &stress;
  load_->AddDomainIntegrator(
      new DomainLFDeformationGradientIntegrator(stress));
}

bool QuasiStaticClampedProblem::IsParallel() const {
  return detail::IsParallel(*fes_);
}

void QuasiStaticClampedProblem::SetTime(real_t t) {
  traction_->SetTime(t);
  if (dirichlet_) {
    dirichlet_->SetTime(t);
  }
  if (body_force_) {
    body_force_->SetTime(t);
  }
  if (stress_load_) {
    stress_load_->SetTime(t);
  }
  time_ = t;
  load_assembled_ = false;
}

QuadratureSpace& QuasiStaticClampedProblem::LawSpace() {
  if (!law_space_) {
    auto* mesh = fes_->GetMesh();
    const auto generator = mesh->MeshGenerator();
    MFEM_VERIFY(mesh->GetNE() == 0 || generator == 1 || generator == 2,
                "QuasiStaticClampedProblem::LawSpace: a mesh of one kind of "
                "element, so that one rule serves the residual and the "
                "tangent.");
    // The rule of the residual, the energy and the tangent.
    auto order = 0;
    if (mesh->GetNE() > 0) {
      order = QuadratureOrder(*fes_->GetFE(0),
                              *mesh->GetElementTransformation(0));
    }
    law_space_ = std::make_unique<QuadratureSpace>(mesh, order);
  }
  return *law_space_;
}

bool QuasiStaticClampedProblem::EvaluateLaw() {
  if (Points()) {
    return EvaluatePoints(false, false, "EvaluateLaw", false) == 0;
  }
  // The coefficients ask the law themselves: fields of this call's own.
  if (!read_points_) {
    read_points_ =
        std::make_unique<LawAtPoints>(*about_mesh_, *map_, base_, LawSpace());
  }
  auto failed = read_points_->Evaluate(false, false);
#ifdef MFEM_USE_MPI
  if (auto* pfes = dynamic_cast<ParFiniteElementSpace*>(fes_)) {
    auto local = failed;
    MPI_Allreduce(&local, &failed, 1, MPI_INT, MPI_SUM, pfes->GetComm());
  }
#endif
  return failed == 0;
}

void QuasiStaticClampedProblem::SetLawAtPoints(bool on) {
  law_at_points_ = on;
  if (!on) {
    energy_c_->UsePoints(nullptr);
    stress_c_->UsePoints(nullptr);
    tangent_stress_c_->UsePoints(nullptr);
    tangent_c_->UsePoints(nullptr);
    points_.reset();
  }
}

bool QuasiStaticClampedProblem::LawIsAtPoints() const {
  // (In parallel the generator is the whole mesh's.)
  const auto generator = fes_->GetMesh()->MeshGenerator();
  return law_at_points_ && generator != 3 && generator < 4;
}

LawAtPoints* QuasiStaticClampedProblem::Points() {
  if (!LawIsAtPoints()) {
    return nullptr;
  }
  if (!points_) {
    points_ =
        std::make_unique<LawAtPoints>(*about_mesh_, *map_, base_, LawSpace());
    energy_c_->UsePoints(points_.get());
    stress_c_->UsePoints(points_.get());
    tangent_stress_c_->UsePoints(points_.get());
    tangent_c_->UsePoints(points_.get());
  }
  return points_.get();
}

int QuasiStaticClampedProblem::EvaluatePoints(bool energy, bool tangent,
                                              const char* where,
                                              bool must_succeed) {
  auto* points = Points();
  if (!points) {
    return 0;
  }
  auto failed = points->Evaluate(energy, tangent);
#ifdef MFEM_USE_MPI
  if (auto* pfes = dynamic_cast<ParFiniteElementSpace*>(fes_)) {
    auto local = failed;
    MPI_Allreduce(&local, &failed, 1, MPI_INT, MPI_SUM, pfes->GetComm());
  }
#endif
  if (failed > 0) {
    points->Invalidate();
  }
  MFEM_VERIFY(!must_succeed || failed == 0,
              "QuasiStaticClampedProblem::"
                  << where << ": the law could not be evaluated at " << failed
                  << " of its points (a stage's solve at a point that did not "
                     "converge).");
  return failed;
}

int QuasiStaticClampedProblem::TangentAssemblies() const {
  return tangent_->NumAssemblies();
}

real_t QuasiStaticClampedProblem::Norm(const GridFunction& v) const {
  return v.ComputeL2Error(*zero_);
}

real_t QuasiStaticClampedProblem::Energy() {
  EvaluatePoints(true, true, "Energy", true);
  auto* mesh = fes_->GetMesh();
  auto energy = real_t{0};
  for (auto e = 0; e < mesh->GetNE(); e++) {
    auto* T = mesh->GetElementTransformation(e);
    const auto* fe = fes_->GetFE(e);
    const auto& rule =
        IntRules.Get(fe->GetGeomType(), QuadratureOrder(*fe, *T));
    for (auto q = 0; q < rule.GetNPoints(); q++) {
      const auto& ip = rule.IntPoint(q);
      T->SetIntPoint(&ip);
      energy += ip.weight * T->Weight() * energy_c_->Eval(*T, ip);
    }
  }
#ifdef MFEM_USE_MPI
  if (auto* pfes = dynamic_cast<ParFiniteElementSpace*>(fes_)) {
    auto local = energy;
    MPI_Allreduce(&local, &energy, 1, MPITypeMap<real_t>::mpi_type, MPI_SUM,
                  pfes->GetComm());
  }
#endif
  if (!load_assembled_) {
    load_->Assemble();
    load_assembled_ = true;
  }
  return energy - Pair(*load_, *u_);
}

void QuasiStaticClampedProblem::Residual(Vector& r) {
  // (With the tangent, so that a tangent marked for assembly at this
  // state before this call still finds its fields.)
  EvaluatePoints(false, true, "Residual", true);
  AssembleResidual(r);
}

void QuasiStaticClampedProblem::AssembleResidual(Vector& r) {
  if (!load_assembled_) {
    load_->Assemble();
    load_assembled_ = true;
  }
  internal_->Assemble();
  r.SetSize(internal_->Size());
  subtract(*internal_, *load_, r);
}

LinearQuasiStaticClampedProblem& QuasiStaticClampedProblem::Tangent() {
  EvaluatePoints(false, true, "Tangent", true);
  tangent_->MarkOperatorDirty();
  return *tangent_;
}

bool QuasiStaticClampedProblem::SolveTangent(const Vector& load,
                                             Vector& solution) {
  MFEM_VERIFY(load.Size() == fes_->GetVSize(),
              "SolveTangent: a load on the displacement's dofs, as "
              "Residual() gives the residual.");
  // As Solve() loads its linear problems, the load where minus the
  // residual goes; the tangent made at the state.
  auto& at = Tangent();
  at.AssembleForce(time_);
  at.AddForce(load);
  const auto solved = at.Solve();
  solution = at.Displacement();
  return solved;
}

real_t QuasiStaticClampedProblem::Pair(const Vector& dual,
                                       const Vector& field) const {
  MFEM_VERIFY(dual.Size() == fes_->GetVSize() && field.Size() == dual.Size(),
              "Pair: a dual and a field on the displacement's dofs.");
  // (A dual as assembled, each rank's part, on a field with its shared
  // values: the sum over the ranks is the pairing.)
  auto sum = dual * field;
#ifdef MFEM_USE_MPI
  if (auto* pfes = dynamic_cast<ParFiniteElementSpace*>(fes_)) {
    MPI_Allreduce(MPI_IN_PLACE, &sum, 1, MPITypeMap<real_t>::mpi_type, MPI_SUM,
                  pfes->GetComm());
  }
#endif
  return sum;
}

void QuasiStaticClampedProblem::LawKernel(
    const Vector& adjoint, const std::function<void(real_t)>& move, real_t step,
    QuadratureFunction& kernel) {
  MFEM_VERIFY(adjoint.Size() == fes_->GetVSize(),
              "LawKernel: an adjoint displacement on the displacement's dofs.");
  auto u = detail::MakeGridFunction(fes_);
  *u = adjoint;
  KernelOfTheLaw(*about_mesh_, *map_, base_, LawSpace(), *fes_, *u, move, step,
                 kernel, "LawKernel");
}

real_t QuasiStaticClampedProblem::LawIntegral(const QuadratureFunction& kernel,
                                              Coefficient& change) {
  return IntegralAtPoints(LawSpace(), *fes_, kernel, change, "LawIntegral");
}

void QuasiStaticClampedProblem::ApplyTangent(const Vector& x, Vector& y) {
  MFEM_VERIFY(x.Size() == fes_->GetVSize(),
              "ApplyTangent: a field on the displacement's dofs.");
  auto field = detail::MakeGridFunction(fes_);
  *field = x;
  StressVariationCoefficient first(*about_mesh_, *map_, *field);
  OnGradientForm(*fes_, first, nullptr, y);
}

void QuasiStaticClampedProblem::TangentDerivative(
    const Vector& direction, const Vector& on, Vector& out,
    const ThirdVariationOptions& options) {
  MFEM_VERIFY(direction.Size() == fes_->GetVSize() &&
                  on.Size() == direction.Size(),
              "TangentDerivative: fields on the displacement's dofs.");
  if (options.method == ThirdVariationOptions::Method::Exact) {
    auto a = detail::MakeGridFunction(fes_), b = detail::MakeGridFunction(fes_);
    *a = on;
    *b = direction;
    StressVariationCoefficient second(*about_mesh_, *map_, *a, b.get(),
                                      options.law_by_differences);
    OnGradientForm(*fes_, second, nullptr, out);
    return;
  }
  // The tangent on the field at the state moved either way.
  const auto most = Greatest(*fes_, direction);
  out.SetSize(direction.Size());
  out = 0.0;
  if (!(most > 0.0)) {
    return;
  }
  MFEM_VERIFY(options.step > 0.0, "TangentDerivative: a positive step.");
  const auto h = options.step * SizeOfMesh(*fes_->GetMesh()) / most;
  const auto kept = Vector(*u_);
  const auto central = [&](real_t distance, Vector& slope) {
    auto minus = Vector();
    u_->Add(distance, direction);
    ApplyTangent(on, slope);
    *u_ = kept;
    u_->Add(-distance, direction);
    ApplyTangent(on, minus);
    *u_ = kept;
    slope -= minus;
    slope *= 0.5 / distance;
  };
  central(h, out);
  if (options.extrapolate) {
    auto half = Vector();
    central(0.5 * h, half);
    out *= -1.0 / 3.0;
    out.Add(4.0 / 3.0, half);
  }
}

void QuasiStaticClampedProblem::LawKernelDerivative(
    const Vector& adjoint, const Vector& direction,
    const std::function<void(real_t)>& move, real_t step,
    QuadratureFunction& kernel) {
  MFEM_VERIFY(adjoint.Size() == fes_->GetVSize() &&
                  direction.Size() == adjoint.Size() && step > 0.0,
              "LawKernelDerivative: fields on the displacement's dofs, and a "
              "positive step.");
  auto u = detail::MakeGridFunction(fes_), d = detail::MakeGridFunction(fes_);
  *u = adjoint;
  *d = direction;
  StressVariationCoefficient first(*about_mesh_, *map_, *d);
  SlopeInCoefficient slope(first, move, step);
  MinusOnGradientAtPoints(LawSpace(), *fes_, slope, *u, kernel);
}

void QuasiStaticClampedProblem::LawKernelCurvature(
    const Vector& adjoint, const std::function<void(real_t)>& move, real_t step,
    QuadratureFunction& kernel) {
  MFEM_VERIFY(adjoint.Size() == fes_->GetVSize() && step > 0.0,
              "LawKernelCurvature: an adjoint displacement on the "
              "displacement's dofs, and a positive step.");
  auto u = detail::MakeGridFunction(fes_);
  *u = adjoint;
  FirstPiolaKirchhoffStressCoefficient stress(*about_mesh_, *map_, base_);
  SlopeInCoefficient second(stress, move, step, 2);
  MinusOnGradientAtPoints(LawSpace(), *fes_, second, *u, kernel);
}

void QuasiStaticClampedProblem::LawLoad(const std::function<void(real_t)>& move,
                                        real_t step, Coefficient& change,
                                        Vector& out) {
  MFEM_VERIFY(step > 0.0, "LawLoad: a positive step.");
  FirstPiolaKirchhoffStressCoefficient stress(*about_mesh_, *map_, base_);
  SlopeInCoefficient slope(stress, move, step, 1, &change);
  OnGradientForm(*fes_, slope, nullptr, out);
}

void QuasiStaticClampedProblem::LawTangentLoad(
    const Vector& on, const std::function<void(real_t)>& move, real_t step,
    Coefficient& change, Vector& out) {
  MFEM_VERIFY(on.Size() == fes_->GetVSize() && step > 0.0,
              "LawTangentLoad: a field on the displacement's dofs, and a "
              "positive step.");
  auto field = detail::MakeGridFunction(fes_);
  *field = on;
  StressVariationCoefficient first(*about_mesh_, *map_, *field);
  SlopeInCoefficient slope(first, move, step, 1, &change);
  OnGradientForm(*fes_, slope, nullptr, out);
}

real_t QuasiStaticClampedProblem::FreeNorm(const Vector& residual) {
  if (!clamped_tdofs_made_) {
    fes_->GetEssentialTrueDofs(ess_bdr_, clamped_tdofs_);
    clamped_tdofs_made_ = true;
  }
  auto on_true = Vector();
  if (const auto* P = fes_->GetProlongationMatrix()) {
    on_true.SetSize(P->Width());
    P->MultTranspose(residual, on_true);
  } else {
    on_true = residual;
  }
  on_true.SetSubVector(clamped_tdofs_, 0.0);
#ifdef MFEM_USE_MPI
  if (auto* pfes = dynamic_cast<ParFiniteElementSpace*>(fes_)) {
    return std::sqrt(InnerProduct(pfes->GetComm(), on_true, on_true));
  }
#endif
  return on_true.Norml2();
}

bool QuasiStaticClampedProblem::Solve() {
  corrections_.clear();
  steps_.clear();
  at_floor_ = false;
  tangent_->SetRelTol(options_.linear_rel_tol);
  const auto print = options_.print && Root(*fes_);
  auto residual = Vector();
  // The tangent is assembled at the first iteration, and at every one
  // when the method is Newton's proper.
  auto newton = options_.refresh_contraction <= 0.0;
  auto refresh = true;
  auto previous = real_t{0};
  // A law that cannot be evaluated at a state (a stage's solve at a
  // point that does not converge) ends the solve as failed.
  const auto law_failed = [&](int points) {
    if (print) {
      std::cout << "QuasiStaticClampedProblem: the law could not be evaluated "
                   "at "
                << points << " of its points.\n";
    }
    return false;
  };
  for (auto it = 0; it < options_.max_iterations; it++) {
    // The law at the state, once for the residual and the tangent.
    if (const auto failed = EvaluatePoints(false, refresh, "Solve", false)) {
      return law_failed(failed);
    }
    AssembleResidual(residual);
    residual.Neg();
    if (refresh) {
      tangent_->MarkOperatorDirty();
    }
    // At the loads' time: the tangent sets it on the prescribed
    // displacement, which it reads for what the state lacks of it.
    tangent_->AssembleForce(time_);
    tangent_->AddForce(residual);
    if (!tangent_->Solve()) {
      if (print) {
        std::cout << "QuasiStaticClampedProblem: the linear solve of iteration "
                  << it + 1 << " did not converge.\n";
      }
      return false;
    }
    const auto& correction = tangent_->Displacement();
    const auto size = Norm(correction);
    if (!refresh && size > options_.refresh_contraction * previous) {
      // The kept tangent has stopped serving: its correction is not
      // taken, and the rest of the solve is Newton's method proper.
      if (print) {
        std::cout << "  Newton " << std::setw(2) << it + 1 << ": correction "
                  << std::scientific << std::setprecision(3) << size
                  << " of the kept tangent not taken\n"
                  << std::defaultfloat;
      }
      newton = true;
      refresh = true;
      continue;
    }
    auto step = real_t{1};
    if (options_.backtracking > 0 &&
        size > std::max(options_.rel_tol * Norm(*u_), options_.abs_tol)) {
      // The first of the lengths 1, 1/2, ... at which the residual's
      // norm falls; the whole correction where none does.
      const auto before = FreeNorm(residual);
      const auto start = Vector(*u_);
      auto trial = Vector();
      auto found = false;
      for (auto k = 0; k <= options_.backtracking && !found; k++) {
        step = std::ldexp(real_t{1}, -k);
        *u_ = start;
        u_->Add(step, correction);
        // A length at which the law cannot be evaluated is not taken.
        if (EvaluatePoints(false, false, "Solve", false) > 0) {
          continue;
        }
        AssembleResidual(trial);
        found = FreeNorm(trial) <= (1.0 - 1e-4 * step) * before;
      }
      if (!found) {
        step = 1.0;
        *u_ = start;
        *u_ += correction;
        if (points_) {
          points_->Invalidate();
        }
      }
    } else {
      *u_ += correction;
      if (points_) {
        // The state has moved: the law's fields are of the one before.
        points_->Invalidate();
      }
    }
    const auto scale = Norm(*u_);
    corrections_.push_back(size);
    steps_.push_back(step);
    if (print) {
      std::cout << "  Newton " << std::setw(2) << it + 1 << ": correction "
                << std::scientific << std::setprecision(3) << size
                << ", displacement " << scale
                << (refresh ? ", tangent assembled" : "") << std::defaultfloat;
      if (step < 1.0) {
        std::cout << ", taken by " << step;
      }
      std::cout << "\n";
    }
    if (size <= std::max(options_.rel_tol * scale, options_.abs_tol)) {
      return true;
    }
    // The floor of rounding: a correction of Newton's method proper (a
    // kept tangent's may fall slowly for its own reasons) that has
    // stopped falling and is small against the displacement.
    if (options_.floor_tol > 0.0 && refresh && previous > 0.0 &&
        size >= 0.5 * previous && size <= options_.floor_tol * scale) {
      if (print) {
        std::cout << "  Newton: stopped at the floor of rounding\n";
      }
      at_floor_ = true;
      return true;
    }
    refresh = newton;
    previous = size;
  }
  return false;
}

// ---------------------------------------------------------------------------
// QuasiStaticSelfGravitatingProblem

QuasiStaticSelfGravitatingProblem::QuasiStaticSelfGravitatingProblem(
    FiniteElementSpace* fes_u, FiniteElementSpace* fes_zeta,
    FiniteElementSpace* fes_buffer, const SparseMatrix& extension,
    MaterialLaw& law, Coefficient& density, real_t gravitational_constant,
    int dtn_degree, Diffeomorphism* equilibrium)
    : fes_u_(fes_u),
      fes_zeta_(fes_zeta),
      fes_buffer_(fes_buffer),
      extension_(&extension),
      law_(&law),
      rho_(&density),
      G_(gravitational_constant),
      dtn_degree_(dtn_degree) {
  MFEM_VERIFY(!detail::IsParallel(*fes_u),
              "QuasiStaticSelfGravitatingProblem: parallel spaces take the "
              "extension on true dofs.");
  Initialise(equilibrium);
}

#ifdef MFEM_USE_MPI
QuasiStaticSelfGravitatingProblem::QuasiStaticSelfGravitatingProblem(
    ParFiniteElementSpace* fes_u, ParFiniteElementSpace* fes_zeta,
    ParFiniteElementSpace* fes_buffer, const HypreParMatrix& extension,
    MaterialLaw& law, Coefficient& density, real_t gravitational_constant,
    int dtn_degree, Diffeomorphism* equilibrium)
    : fes_u_(fes_u),
      fes_zeta_(fes_zeta),
      fes_buffer_(fes_buffer),
      pextension_(&extension),
      law_(&law),
      rho_(&density),
      G_(gravitational_constant),
      dtn_degree_(dtn_degree) {
  Initialise(equilibrium);
}
#endif

// The exterior potential's harmonics on the outer sphere, and what a
// rigid motion of the reference does to them there: made once.
// Rows of the state as fields on the meshes the forms are on: the
// displacement on the body, continued in the complement, and the two on
// the ball; the potential on the ball, on the body and on the
// complement.
struct QuasiStaticSelfGravitatingProblem::RowsOnMeshes {
  std::unique_ptr<GridFunction> u, u_complement, u_ball;
  std::unique_ptr<GridFunction> zeta, zeta_body, zeta_complement;
};

struct QuasiStaticSelfGravitatingProblem::ExteriorHarmonics {
  std::unique_ptr<BoundaryHarmonicCoefficients> analysis;
  Vector reference;          // the reference potential's coefficients
  DenseMatrix translation;   // coefficients of d zeta0 / d x_k, by k
  DenseMatrix rotation;      // coefficients of (e_k x y) . grad zeta0, by k
  DenseMatrix centre_block;  // the degree-one block of `translation`
  int first[3];              // the indices of degree one
};

QuasiStaticSelfGravitatingProblem::~QuasiStaticSelfGravitatingProblem() =
    default;

void QuasiStaticSelfGravitatingProblem::Initialise(
    Diffeomorphism* equilibrium) {
  const auto dim = fes_u_->GetMesh()->SpaceDimension();
  MFEM_VERIFY(fes_u_->GetVDim() == dim && law_->SpaceDim() == dim &&
                  fes_buffer_->GetVDim() == dim && fes_zeta_->GetVDim() == 1,
              "QuasiStaticSelfGravitatingProblem: vector spaces of the mesh's "
              "dimension for the displacement and its extension, a scalar "
              "one for the potential, and a law of that dimension.");
  identity_ = std::make_unique<IdentityDiffeomorphism>(dim);
  auto& base = equilibrium ? *equilibrium : *identity_;
  auto* about_mesh = law_;
  if (!base.IsIdentity()) {
    mapped_law_ = std::make_unique<MappedMaterialLaw>(*law_, base);
    about_mesh = mapped_law_.get();
  }

  // The displacement on the body, in the buffer and on the ball.
#ifdef MFEM_USE_MPI
  if (auto* pzeta = dynamic_cast<ParFiniteElementSpace*>(fes_zeta_)) {
    fes_ball_ = std::make_unique<ParFiniteElementSpace>(
        pzeta->GetParMesh(), fes_u_->FEColl(), dim);
  } else
#endif
  {
    fes_ball_ = std::make_unique<FiniteElementSpace>(fes_zeta_->GetMesh(),
                                                     fes_u_->FEColl(), dim);
  }
  u_ = detail::MakeGridFunction(fes_u_);
  u_buffer_ = detail::MakeGridFunction(fes_buffer_);
  u_ball_ = detail::MakeGridFunction(fes_ball_.get());
  zeta_ = detail::MakeGridFunction(fes_zeta_);
  zeta0_ = detail::MakeGridFunction(fes_zeta_);
  *u_ = 0.0;
  *u_buffer_ = 0.0;
  *u_ball_ = 0.0;
  *zeta_ = 0.0;
  *zeta0_ = 0.0;
  map_ = std::make_unique<DisplacedDiffeomorphism>(base);
  map_->AddField(*u_);
  map_->AddField(*u_buffer_);
  map_->AddField(*u_ball_);
  base_map_ = base.IsIdentity() ? nullptr : &base;

  energy_c_ = std::make_unique<StrainEnergyDensityCoefficient>(
      *about_mesh, *map_, &base);
  stress_c_ = std::make_unique<FirstPiolaKirchhoffStressCoefficient>(
      *about_mesh, *map_, &base);
  tangent_stress_c_ = std::make_unique<SecondPiolaKirchhoffStressCoefficient>(
      *about_mesh, *map_);
  tangent_c_ =
      std::make_unique<MaterialTangentCoefficient>(*about_mesh, *map_);
  about_mesh_ = about_mesh;
  law_base_ = &base;
  rheology_ = std::make_unique<ReferentialElasticRheology>(
      dim, *tangent_c_, *tangent_stress_c_, *map_, law_->SymmetricTangent());
  zeta_c_ = std::make_unique<GridFunctionCoefficient>(zeta_.get());
  auto none = Vector(dim);
  none = 0.0;
  zero_ = std::make_unique<VectorConstantCoefficient>(none);

  // The rule: of an order for the displacement's and the potential's
  // elements both, on a mesh of one element type. It is the same on
  // every rank, those that hold no element of the body among them: the
  // linear problems are made with it by all the ranks together.
  auto* mesh = fes_u_->GetMesh();
  const auto generator = mesh->MeshGenerator();
  MFEM_VERIFY(generator == 1 || generator == 2,
              "QuasiStaticSelfGravitatingProblem: a mesh of one element type.");
  auto weight_order =
      mesh->GetNE() > 0 ? mesh->GetElementTransformation(0)->OrderW() : -1;
#ifdef MFEM_USE_MPI
  if (auto* pfes = dynamic_cast<ParFiniteElementSpace*>(fes_u_)) {
    MPI_Allreduce(MPI_IN_PLACE, &weight_order, 1, MPI_INT, MPI_MAX,
                  pfes->GetComm());
  }
#endif
  MFEM_VERIFY(weight_order >= 0,
              "QuasiStaticSelfGravitatingProblem: the body has no elements.");
  const auto geometry =
      generator == 1 ? (dim == 2 ? Geometry::TRIANGLE : Geometry::TETRAHEDRON)
                     : (dim == 2 ? Geometry::SQUARE : Geometry::CUBE);
  rule_order_ = 2 * std::max(fes_u_->GetMaxElementOrder(),
                             fes_zeta_->GetMaxElementOrder()) +
                weight_order;
  rule_ = &IntRules.Get(geometry, rule_order_);

  internal_ = detail::MakeLinearForm(fes_u_);
  auto* stress = new DomainLFDeformationGradientIntegrator(*stress_c_);
  if (rule_) {
    stress->SetIntRule(rule_);
  }
  internal_->AddDomainIntegrator(stress);
}

void QuasiStaticSelfGravitatingProblem::SetSurfaceLoad(
    Coefficient& sigma, const Array<int>& marker) {
  MFEM_VERIFY(!sigma_ && !reference_ready_,
              "QuasiStaticSelfGravitatingProblem::SetSurfaceLoad: set the "
              "load once, before the first evaluation.");
  sigma_ = &sigma;
  surface_marker_ = marker;
  // One rule for the load's forms in an applied potential, in the
  // energy, the residual, the moments and the tangent.
  auto* body = fes_u_->GetMesh();
  surface_rule_ = nullptr;
  for (int be = 0; be < body->GetNBE(); be++) {
    if (marker[body->GetBdrAttribute(be) - 1]) {
      surface_rule_ = &IntRules.Get(body->GetBdrElementGeometry(be),
                                    2 * fes_u_->GetMaxElementOrder() + 2);
      break;
    }
  }
  if (!surface_rule_) {
    // A rank with none of the surface: any rule, never used.
    surface_rule_ = &IntRules.Get(Geometry::TRIANGLE, 2);
  }
}

void QuasiStaticSelfGravitatingProblem::SetBodyLoad(VectorCoefficient* force,
                                                    MatrixCoefficient* stress) {
  MFEM_VERIFY(!body_force_ && !stress_load_ && !reference_ready_,
              "QuasiStaticSelfGravitatingProblem::SetBodyLoad: set the load "
              "once, before the first evaluation.");
  body_force_ = force;
  stress_load_ = stress;
}

void QuasiStaticSelfGravitatingProblem::SetPotentialLoad(
    Coefficient* source, VectorCoefficient* flux) {
  MFEM_VERIFY(!potential_source_ && !potential_flux_ && !reference_ready_,
              "QuasiStaticSelfGravitatingProblem::SetPotentialLoad: set the "
              "load once, before the first evaluation.");
  potential_source_ = source;
  potential_flux_ = flux;
}

namespace {

// The column of ice and water over a point of the surface, at a state.
// With b the depth of the sea floor below the reference's sea level, g
// the normal gravity, sigma0 and sigma the ice's mass per unit area in
// the reference and now, and
//   s = (dgamma - dzeta - dpsi) / g
// the rise of the sea surface against the solid's (dpsi the change of
// an applied potential at the particle's place, from the reference's
// at the reference's), the depth is d = b + s and the ice floats where
// rho_w d > sigma. The column's mass is the heavier of the ice and of
// water of the whole depth,
//   lambda = max(sigma, rho_w d_+),    lambda0 = max(sigma0, rho_w b_+).
//   Change           lambda - lambda0      the load, and the mass's row
//   Weight           rho_w / g where the column holds water, else 0
//   Function         1 where the column holds water, else 0
//   Column           lambda
//   ReferenceColumn  lambda0
//   Rise             s, the sea surface's rise against the solid's
//   Energy           Lambda(d; sigma) - Lambda(b; sigma0) - lambda0 g s
//                    - lambda0 [dpsi - grad psi0 . u],
//                    Lambda(d; sigma) = g [sigma d
//                                          + rho_w (d - sigma / rho_w)_+^2 / 2]
// On the body's boundary elements; the potential by the element's own
// dofs.
struct OceanData {
  Coefficient* depth = nullptr;
  Coefficient* gravity = nullptr;
  Coefficient* ice_reference = nullptr;
  Coefficient* ice = nullptr;
  real_t rho_w = 0.0;
  const GridFunction* zeta = nullptr;
  const GridFunction* zeta0 = nullptr;
  const real_t* gamma = nullptr;
  const SpatialPotential* applied = nullptr;
  const SpatialPotential* applied_reference = nullptr;
  Diffeomorphism* map = nullptr;
  Diffeomorphism* base_map = nullptr;
};

class OceanCoefficient : public Coefficient {
 public:
  enum class Kind {
    Change,
    Weight,
    Energy,
    Function,
    Column,
    ReferenceColumn,
    Rise
  };
  OceanCoefficient(Kind kind, const OceanData& data)
      : kind_(kind), data_(data) {}
  real_t Eval(ElementTransformation& T, const IntegrationPoint& ip) override {
    const OceanData& o = data_;
    MFEM_VERIFY(T.mesh == o.zeta->FESpace()->GetMesh() &&
                    T.ElementType == ElementTransformation::BDR_ELEMENT,
                "The ocean's coefficient: on the body's boundary elements.");
    T.SetIntPoint(&ip);
    const real_t b = o.depth->Eval(T, ip);
    T.SetIntPoint(&ip);
    const real_t g = o.gravity->Eval(T, ip);
    real_t sigma0 = 0.0, sigma = 0.0;
    if (o.ice_reference) {
      T.SetIntPoint(&ip);
      sigma0 = o.ice_reference->Eval(T, ip);
    }
    if (o.ice) {
      T.SetIntPoint(&ip);
      sigma = o.ice->Eval(T, ip);
    }
    MFEM_VERIFY(sigma0 >= 0.0 && sigma >= 0.0,
                "The ocean's ice is a mass per unit area, the ice that is "
                "there and not a change of it: not negative.");
    const real_t column0 = std::max(sigma0, o.rho_w * std::max(b, real_t(0)));
    if (kind_ == Kind::ReferenceColumn) {
      return column0;
    }
    const FiniteElementSpace& fes = *o.zeta->FESpace();
    const FiniteElement* fe = fes.GetBE(T.ElementNo);
    fes.GetBdrElementDofs(T.ElementNo, dofs_);
    shape_.SetSize(dofs_.Size());
    fe->CalcShape(ip, shape_);
    real_t change = 0.0;
    for (int i = 0; i < dofs_.Size(); i++) {
      change += shape_(i) * ((*o.zeta)(dofs_[i]) - (*o.zeta0)(dofs_[i]));
    }
    real_t dpsi = 0.0, linear = 0.0;
    if (o.applied) {
      MappedPosition(o.map, T, ip, x_);
      MappedPosition(o.base_map, T, ip, x0_);
      dpsi = o.applied->Value(x_) - o.applied_reference->Value(x0_);
      if (kind_ == Kind::Energy) {
        o.applied_reference->Gradient(x0_, p0_);
        x_ -= x0_;
        linear = p0_ * x_;
      }
      T.SetIntPoint(&ip);
    }
    const real_t s = (*o.gamma - change - dpsi) / g;
    if (kind_ == Kind::Rise) {
      return s;
    }
    const real_t d = b + s;
    const bool wet = o.rho_w * d > sigma && d > 0.0;
    const real_t column = wet ? o.rho_w * d : sigma;
    switch (kind_) {
      case Kind::Change:
        return column - column0;
      case Kind::Weight:
        return wet ? o.rho_w / g : 0.0;
      case Kind::Function:
        return wet ? 1.0 : 0.0;
      case Kind::Column:
        return column;
      default: {
        auto primitive = [&](real_t depth, real_t ice) {
          const real_t q = std::max(depth - ice / o.rho_w, real_t(0));
          return g * (ice * depth + 0.5 * o.rho_w * q * q);
        };
        return primitive(d, sigma) - primitive(b, sigma0) - column0 * g * s -
               column0 * (dpsi - linear);
      }
    }
  }

 private:
  Kind kind_;
  OceanData data_;
  Array<int> dofs_;
  Vector shape_, x_, x0_, p0_;
};

// The variation of the sea surface's level against the potential at the
// particle along rows of the state (an adjoint state's, say):
//   gamma_w' - zeta' - grad psi . u' - psi_a omega_a',
// at the surface's particles, times a mask where one is given. Over g it
// is the variation of the sea's rise. On the body's boundary elements.
class LevelVariationCoefficient : public Coefficient {
 public:
  LevelVariationCoefficient(std::unique_ptr<GridFunction> u,
                            std::unique_ptr<GridFunction> zeta_body,
                            const Vector& omega, real_t sea,
                            const SpatialPotential* applied,
                            const CentrifugalSpatialPotential* spin,
                            Diffeomorphism* map,
                            std::unique_ptr<Coefficient> mask)
      : u_(std::move(u)),
        zeta_(std::move(zeta_body)),
        omega_(omega),
        sea_(sea),
        applied_(applied),
        spin_(spin),
        map_(map),
        mask_(std::move(mask)) {}
  real_t Eval(ElementTransformation& T, const IntegrationPoint& ip) override {
    MFEM_VERIFY(T.mesh == zeta_->FESpace()->GetMesh() &&
                    T.ElementType == ElementTransformation::BDR_ELEMENT,
                "The level's variation: on the body's boundary elements.");
    real_t mask = 1.0;
    if (mask_) {
      T.SetIntPoint(&ip);
      mask = mask_->Eval(T, ip);
      if (mask == 0.0) {
        return 0.0;
      }
    }
    const FiniteElementSpace& fes = *zeta_->FESpace();
    const FiniteElement* fe = fes.GetBE(T.ElementNo);
    fes.GetBdrElementDofs(T.ElementNo, dofs_);
    shape_.SetSize(dofs_.Size());
    fe->CalcShape(ip, shape_);
    real_t value = sea_;
    for (int i = 0; i < dofs_.Size(); i++) {
      value -= shape_(i) * (*zeta_)(dofs_[i]);
    }
    if (applied_) {
      MappedPosition(map_, T, ip, x_);
      applied_->Gradient(x_, g_);
      T.SetIntPoint(&ip);
      u_->GetVectorValue(T, ip, v_);
      value -= g_ * v_;
      for (int k = 0; spin_ && k < omega_.Size(); k++) {
        value -= omega_(k) * (k < 3 ? spin_->RateDerivative(k)
                                    : spin_->CentreDerivative(k - 3))
                                 .Value(x_);
      }
    }
    return mask * value;
  }

 private:
  std::unique_ptr<GridFunction> u_, zeta_;
  Vector omega_;
  real_t sea_;
  const SpatialPotential* applied_;
  const CentrifugalSpatialPotential* spin_;
  Diffeomorphism* map_;
  std::unique_ptr<Coefficient> mask_;
  Array<int> dofs_;
  Vector shape_, x_, g_, v_;
};

// One less a coefficient: where the other is the ocean's function, the
// land and the ice aground.
class ComplementCoefficient : public Coefficient {
 public:
  explicit ComplementCoefficient(Coefficient& of) : of_(&of) {}
  real_t Eval(ElementTransformation& T, const IntegrationPoint& ip) override {
    return 1.0 - of_->Eval(T, ip);
  }

 private:
  Coefficient* of_;
};

// On a sphere about the origin outside the body, a component of the
// gradient of the exterior potential whose values on that sphere are
// sum_i c_i Y_i (so that outside it is sum_i c_i Y_i (b / r)^(l_i + 1)):
// along a coordinate axis, or of the rotation about one, (e_k x y) . grad.
class ExteriorGradientCoefficient : public Coefficient {
 public:
  ExteriorGradientCoefficient(const SurfaceHarmonics& basis, const Vector& c,
                              int axis, bool rotation)
      : basis_(&basis), c_(c), axis_(axis), rotation_(rotation) {}
  real_t Eval(ElementTransformation& T, const IntegrationPoint& ip) override {
    T.Transform(ip, x_);
    const real_t r = x_.Norml2();
    basis_->EvalWithGradient(x_, Y_, gradY_);
    g_.SetSize(3);
    g_ = 0.0;
    for (int i = 0; i < c_.Size(); i++) {
      const real_t radial = -(basis_->Degree(i) + 1) * Y_(i) / r;
      for (int k = 0; k < 3; k++) {
        g_(k) += c_(i) * (radial * x_(k) / r + gradY_(k, i) / r);
      }
    }
    if (!rotation_) {
      return g_(axis_);
    }
    // (e x y) . g = e . (y x g).
    x_.cross3D(g_, turned_);
    return turned_(axis_);
  }

 private:
  const SurfaceHarmonics* basis_;
  Vector c_;
  int axis_;
  bool rotation_;
  Vector x_, Y_, g_, turned_;
  DenseMatrix gradY_;
};

// (R - 1) y + t at the mapping's image y: what the displacement gains
// when the configuration is turned by the rotation of vector theta and
// shifted by t.
class RigidMoveCoefficient : public VectorCoefficient {
 public:
  RigidMoveCoefficient(Diffeomorphism& map, const Vector& theta,
                       const Vector& shift)
      : VectorCoefficient(3), map_(&map), axis_(theta), shift_(shift) {
    const real_t angle = theta.Norml2();
    if (angle > 0.0) {
      axis_ /= angle;
    }
    sine_ = std::sin(angle);
    const real_t half = std::sin(0.5 * angle);
    versine_ = 2.0 * half * half;
  }
  /// R v - v, by Rodrigues' formula.
  void Turn(const Vector& v, Vector& change) {
    axis_.cross3D(v, a_);
    axis_.cross3D(a_, b_);
    change.SetSize(3);
    for (int i = 0; i < 3; i++) {
      change(i) = sine_ * a_(i) + versine_ * b_(i);
    }
  }
  void Eval(Vector& V, ElementTransformation& T,
            const IntegrationPoint& ip) override {
    map_->Eval(y_, T, ip);
    Turn(y_, V);
    V += shift_;
  }

 private:
  Diffeomorphism* map_;
  Vector axis_, shift_, y_, a_, b_;
  real_t sine_ = 0.0, versine_ = 0.0;
};

}  // namespace

void QuasiStaticSelfGravitatingProblem::SetOcean(
    Coefficient& depth, Coefficient& gravity, real_t water_density,
    const Array<int>& surface_marker, bool balance_load, real_t added_mass) {
  Mesh* body = fes_u_->GetMesh();
  MFEM_VERIFY(body->SpaceDimension() == 3,
              "QuasiStaticSelfGravitatingProblem::SetOcean: three dimensions.");
  MFEM_VERIFY(!ocean_ && !reference_ready_,
              "QuasiStaticSelfGravitatingProblem::SetOcean: once, before the "
              "first evaluation.");
  MFEM_VERIFY(surface_marker.Size() == body->bdr_attributes.Max(),
              "SetOcean: the marker is sized to the body's boundary "
              "attributes.");
  ocean_ = true;
  ocean_depth_ = &depth;
  ocean_gravity_ = &gravity;
  rho_w_ = water_density;
  ocean_balance_ = balance_load;
  ocean_added_ = added_mass;
  ocean_marker_ = surface_marker;
  // One rule for the ocean's forms, here and in the tangent: the
  // integrand has a kink at the shoreline, and the tangent is the
  // residual's derivative where the two sample it alike.
  ocean_rule_ = nullptr;
  for (int be = 0; be < body->GetNBE(); be++) {
    if (surface_marker[body->GetBdrAttribute(be) - 1]) {
      ocean_rule_ = &IntRules.Get(body->GetBdrElementGeometry(be),
                                  2 * fes_zeta_->GetMaxElementOrder() + 2);
      break;
    }
  }
  if (!ocean_rule_) {
    // A rank with none of the surface: any rule, never used.
    ocean_rule_ = &IntRules.Get(Geometry::TRIANGLE, 2);
  }
  // The potential on the body's mesh, where the ocean's forms are: on
  // the ball's the surface is an interior face.
#ifdef MFEM_USE_MPI
  if (auto* pzeta = dynamic_cast<ParFiniteElementSpace*>(fes_zeta_)) {
    auto* sub = dynamic_cast<ParSubMesh*>(body);
    MFEM_VERIFY(sub, "SetOcean: the body's mesh is a ParSubMesh of the ball's.");
    fes_zeta_body_ = SubMeshDofInjection::MakeShadowSpace(*pzeta, *sub);
  } else
#endif
  {
    auto* sub = dynamic_cast<SubMesh*>(body);
    MFEM_VERIFY(sub, "SetOcean: the body's mesh is a SubMesh of the ball's.");
    fes_zeta_body_ = SubMeshDofInjection::MakeShadowSpace(*fes_zeta_, *sub);
  }
  ocean_injection_ =
      std::make_unique<SubMeshDofInjection>(*fes_zeta_body_, *fes_zeta_);
  zeta_body_ = detail::MakeGridFunction(fes_zeta_body_.get());
  zeta0_body_ = detail::MakeGridFunction(fes_zeta_body_.get());
  *zeta_body_ = 0.0;
  *zeta0_body_ = 0.0;
  ocean_none_ = std::make_unique<ConstantCoefficient>(0.0);
  MakeOceanCoefficients();
}

void QuasiStaticSelfGravitatingProblem::SetIce(Coefficient& reference,
                                               Coefficient& now) {
  MFEM_VERIFY(ocean_ && !reference_ready_ && !ice_,
              "QuasiStaticSelfGravitatingProblem::SetIce: once, after SetOcean "
              "and before the first evaluation.");
  ice_reference_ = &reference;
  ice_ = &now;
  MakeOceanCoefficients();
}

void QuasiStaticSelfGravitatingProblem::MakeOceanCoefficients() {
  OceanData data;
  data.depth = ocean_depth_;
  data.gravity = ocean_gravity_;
  data.ice_reference = ice_reference_;
  data.ice = ice_;
  data.rho_w = rho_w_;
  data.zeta = zeta_body_.get();
  data.zeta0 = zeta0_body_.get();
  data.gamma = &gamma_w_;
  data.applied = applied_;
  data.applied_reference = applied_reference_;
  data.map = map_.get();
  data.base_map = base_map_;
  auto make = [&](OceanCoefficient::Kind kind) {
    return std::make_unique<OceanCoefficient>(kind, data);
  };
  ocean_change_ = make(OceanCoefficient::Kind::Change);
  ocean_weight_ = make(OceanCoefficient::Kind::Weight);
  ocean_energy_ = make(OceanCoefficient::Kind::Energy);
  ocean_function_ = make(OceanCoefficient::Kind::Function);
  ocean_column_ = make(OceanCoefficient::Kind::Column);
  ocean_reference_column_ = make(OceanCoefficient::Kind::ReferenceColumn);
  ocean_rise_ = make(OceanCoefficient::Kind::Rise);
}

// The integral of a density over the surface, on the ocean's rule, by
// the body's boundary elements.
real_t QuasiStaticSelfGravitatingProblem::OceanIntegral(Coefficient& density) {
  Mesh* body = fes_u_->GetMesh();
  real_t sum = 0.0;
  for (int be = 0; be < body->GetNBE(); be++) {
    if (!ocean_marker_[body->GetBdrAttribute(be) - 1]) {
      continue;
    }
    auto* T = body->GetBdrElementTransformation(be);
    for (int q = 0; q < ocean_rule_->GetNPoints(); q++) {
      const IntegrationPoint& ip = ocean_rule_->IntPoint(q);
      T->SetIntPoint(&ip);
      const real_t value = density.Eval(*T, ip);
      T->SetIntPoint(&ip);
      sum += ip.weight * T->Weight() * value;
    }
  }
#ifdef MFEM_USE_MPI
  if (auto* pfes = dynamic_cast<ParFiniteElementSpace*>(fes_zeta_)) {
    MPI_Allreduce(MPI_IN_PLACE, &sum, 1, MPITypeMap<real_t>::mpi_type, MPI_SUM,
                  pfes->GetComm());
  }
#endif
  return sum;
}

real_t QuasiStaticSelfGravitatingProblem::OceanArea() {
  MFEM_VERIFY(ocean_, "OceanArea: SetOcean first.");
  EnsureReference();
  SyncFields();
  return OceanIntegral(*ocean_function_);
}

void QuasiStaticSelfGravitatingProblem::SetAppliedPotential(
    const SpatialPotential& psi) {
  MFEM_VERIFY(!ocean_, "SetAppliedPotential: before SetOcean.");
  MFEM_VERIFY(!applied_ && !reference_ready_ && fluids_.empty(),
              "QuasiStaticSelfGravitatingProblem::SetAppliedPotential: once, "
              "before SetProfileFluid and the first evaluation.");
  applied_ = &psi;
  applied_reference_ = &psi;
}

void QuasiStaticSelfGravitatingProblem::SetRotation(
    const Vector& angular_velocity, bool free_centre) {
  const int dim = fes_u_->GetMesh()->SpaceDimension();
  MFEM_VERIFY(dim == 3 && angular_velocity.Size() == 3,
              "QuasiStaticSelfGravitatingProblem::SetRotation: three "
              "dimensions.");
  MFEM_VERIFY(!ocean_, "SetRotation: before SetOcean.");
  MFEM_VERIFY(!applied_ && !reference_ready_ && fluids_.empty(),
              "QuasiStaticSelfGravitatingProblem::SetRotation: once, in place "
              "of SetAppliedPotential, before SetProfileFluid and the first "
              "evaluation.");
  spin_psi_ =
      std::make_unique<CentrifugalSpatialPotential>(dim, angular_velocity);
  spin_reference_ =
      std::make_unique<CentrifugalSpatialPotential>(dim, angular_velocity);
  applied_ = spin_psi_.get();
  applied_reference_ = spin_reference_.get();
  Omega_ = angular_velocity;
  centre_.SetSize(3);
  centre_ = 0.0;
  free_centre_ = free_centre;
  spin_ = true;
}

real_t QuasiStaticSelfGravitatingProblem::AngularMomentum() {
  MFEM_VERIFY(spin_, "AngularMomentum: SetRotation first.");
  EnsureReference();
  return spin_h_;
}

real_t QuasiStaticSelfGravitatingProblem::ReferenceAxisTilt() {
  MFEM_VERIFY(spin_, "ReferenceAxisTilt: SetRotation first.");
  EnsureReference();
  return spin_tilt_;
}

real_t QuasiStaticSelfGravitatingProblem::ReferenceImbalance() {
  EnsureReference();
  return reference_imbalance_;
}

void QuasiStaticSelfGravitatingProblem::MoveToFrame(
    const Array<int>& solid_attributes, Vector* theta_out, Vector* shift_out) {
  MFEM_VERIFY(spin_, "MoveToFrame: SetRotation first.");
  Mesh* mesh = fes_u_->GetMesh();
  Array<int> marker(mesh->attributes.Max());
  marker = 0;
  for (const int a : solid_attributes) {
    MFEM_VERIFY(a >= 1 && a <= marker.Size(),
                "MoveToFrame: no such attribute of the body's mesh.");
    marker[a - 1] = 1;
  }
  Vector theta_total(3), shift_total(3);
  theta_total = 0.0;
  shift_total = 0.0;
  // The condition is on the state; the move is the linearised one,
  // repeated until it is met (twice is enough for a small rotation).
  for (int pass = 0; pass < 4; pass++) {
    SyncFields();
    // The part's mass, the inertia of its reference about the origin,
    // and its displacement's momentum and angular momentum.
    Vector sums(16);
    sums = 0.0;
    Vector x0, x;
    for (int e = 0; e < mesh->GetNE(); e++) {
      if (!marker[mesh->GetAttribute(e) - 1]) {
        continue;
      }
      auto* T = mesh->GetElementTransformation(e);
      const auto& rule =
          rule_ ? *rule_
                : IntRules.Get(T->GetGeometryType(),
                               2 * fes_u_->GetMaxElementOrder() + 2);
      for (int q = 0; q < rule.GetNPoints(); q++) {
        const auto& ip = rule.IntPoint(q);
        MappedPosition(base_map_, *T, ip, x0);
        MappedPosition(map_.get(), *T, ip, x);
        x -= x0;  // the displacement
        T->SetIntPoint(&ip);
        const real_t w = ip.weight * T->Weight() * rho_->Eval(*T, ip);
        const real_t r2 = x0 * x0;
        for (int i = 0; i < 3; i++) {
          sums(4 * i) += w * r2;
          for (int j = 0; j < 3; j++) {
            sums(3 * i + j) -= w * x0(i) * x0(j);
          }
          sums(12 + i) += w * x(i);
        }
        sums(9) += w * (x0(1) * x(2) - x0(2) * x(1));
        sums(10) += w * (x0(2) * x(0) - x0(0) * x(2));
        sums(11) += w * (x0(0) * x(1) - x0(1) * x(0));
        sums(15) += w;
      }
    }
#ifdef MFEM_USE_MPI
    if (auto* pfes = dynamic_cast<ParFiniteElementSpace*>(fes_u_)) {
      MPI_Allreduce(MPI_IN_PLACE, sums.GetData(), 16,
                    MPITypeMap<real_t>::mpi_type, MPI_SUM, pfes->GetComm());
    }
#endif
    DenseMatrix inertia(3);
    Vector momentum(3), theta(3), shift(3);
    for (int i = 0; i < 3; i++) {
      momentum(i) = -sums(9 + i);
      shift(i) = free_centre_ ? -sums(12 + i) / sums(15) : 0.0;
      for (int j = 0; j < 3; j++) {
        inertia(i, j) = sums(3 * i + j);
      }
    }
    inertia.Invert();
    inertia.Mult(momentum, theta);
    theta_total += theta;
    shift_total += shift;
    // The configuration turned and shifted, R phi + t, with the rate and
    // the centre: a rotation proper, with no strain of its own. The
    // angle is the linearised condition's, and the passes take it to
    // the frame. The potential moves with them where the continuation
    // does not turn with the body (the buffer, a fluid's cavity), by the
    // potential's part of the rigid motion, at the move's first order:
    // so the move is for a small one.
    MFEM_VERIFY(theta_total.Norml2() < 1e-2,
                "MoveToFrame: the rotation to the frame is not a small one ("
                    << theta_total.Norml2()
                    << "), and the potential outside the body is moved with "
                       "it at first order alone.");
    const bool moves = theta.Norml2() >= 1e-14 || shift.Norml2() >= 1e-14;
    // The tangent at the state, made before the state is moved.
    std::unique_ptr<LinearQuasiStaticReferentialSelfGravitatingProblem> at;
    if (moves) {
      at = NewLinear(false, !fluids_.empty(), ocean_);
      at->SystemMatrix();
    }
    RigidMoveCoefficient move(*map_, theta, shift);
    auto change = detail::MakeGridFunction(fes_u_);
    change->ProjectCoefficient(move);
    *u_ += *change;
    if (points_) {
      points_->Invalidate();
    }
    Vector rate_change(3), centre_change(3);
    move.Turn(Omega_, rate_change);
    Omega_ += rate_change;
    // The point the axis passes through is turned with the body and
    // shifted with it across the axis. Along the axis it is held (the
    // functional's term in c . Omega), and a translation of the body
    // along the axis is a null vector without it.
    move.Turn(centre_, centre_change);
    centre_change += shift;
    centre_change.Add(-(shift * Omega_) / (Omega_ * Omega_), Omega_);
    centre_ += centre_change;
    if (!moves) {
      break;
    }
    // The potential's row of the tangent solved for the move, with the
    // rate's columns on the rate's and the centre's change.
    Vector du, row(fes_zeta_->GetTrueVSize()), dzeta;
    change->GetTrueDofs(du);
    row = 0.0;
    for (int k = 0; k < 3; k++) {
      row.Add(rate_change(k), at->SpinColumnZeta(k));
      if (free_centre_) {
        row.Add(centre_change(k), at->SpinColumnZeta(3 + k));
      }
    }
    at->PotentialPartner(du, &row, dzeta);
    auto potential_change = detail::MakeGridFunction(fes_zeta_);
    potential_change->SetFromTrueDofs(dzeta);
    *zeta_ += *potential_change;
  }
  SyncFields();
  if (theta_out) {
    *theta_out = theta_total;
  }
  if (shift_out) {
    *shift_out = shift_total;
  }
}

// S_a = int rho psi_a(phi) [+ int sigma psi_a(phi) dS] + int rho^ J psi_a,
// psi_a the derivatives of the centrifugal potential in the rate's three
// components and (with a free centre) the centre's three: minus the
// angular momentum of the body at rest in the frame, and A on the first
// moment of its mass about the centre. And the mass.
void QuasiStaticSelfGravitatingProblem::SpinMoments(Vector& S, bool with_load,
                                                    real_t* mass,
                                                    DenseMatrix* inertia) {
  std::vector<QuadraticSpatialPotential> first;
  for (int k = 0; k < 3; k++) {
    first.push_back(spin_psi_->RateDerivative(k));
  }
  if (free_centre_) {
    for (int k = 0; k < 3; k++) {
      first.push_back(spin_psi_->CentreDerivative(k));
    }
  }
  const int nq = static_cast<int>(first.size());
  Vector sums(nq + 1 + (inertia ? 9 : 0));
  sums = 0.0;
  auto* mesh = fes_u_->GetMesh();
  Vector x;
  auto add = [&](real_t w) {
    for (int a = 0; a < nq; a++) {
      sums(a) += w * first[a].Value(x);
    }
    sums(nq) += w;
    if (inertia) {
      // The inertia about the origin.
      const real_t r2 = x * x;
      for (int i = 0; i < 3; i++) {
        sums(nq + 1 + 4 * i) += w * r2;
        for (int j = 0; j < 3; j++) {
          sums(nq + 1 + 3 * i + j) -= w * x(i) * x(j);
        }
      }
    }
  };
  for (auto e = 0; e < mesh->GetNE(); e++) {
    auto* T = mesh->GetElementTransformation(e);
    for (auto q = 0; q < rule_->GetNPoints(); q++) {
      const auto& ip = rule_->IntPoint(q);
      MappedPosition(map_.get(), *T, ip, x);
      add(ip.weight * T->Weight() * rho_->Eval(*T, ip));
    }
  }
  if (with_load && sigma_) {
    for (auto be = 0; be < mesh->GetNBE(); be++) {
      if (!surface_marker_[mesh->GetBdrAttribute(be) - 1]) {
        continue;
      }
      auto* T = mesh->GetBdrElementTransformation(be);
      const auto& rule = *surface_rule_;
      for (auto q = 0; q < rule.GetNPoints(); q++) {
        const auto& ip = rule.IntPoint(q);
        MappedPosition(map_.get(), *T, ip, x);
        add(ip.weight * T->Weight() * sigma_->Eval(*T, ip));
      }
    }
  }
  if (ocean_) {
    // The column of ice and water, by its whole mass: the state's with
    // the load, the reference's without.
    Coefficient& column = with_load && !ocean_at_reference_
                              ? *ocean_column_
                              : *ocean_reference_column_;
    for (auto be = 0; be < mesh->GetNBE(); be++) {
      if (!ocean_marker_[mesh->GetBdrAttribute(be) - 1]) {
        continue;
      }
      auto* T = mesh->GetBdrElementTransformation(be);
      for (auto q = 0; q < ocean_rule_->GetNPoints(); q++) {
        const auto& ip = ocean_rule_->IntPoint(q);
        T->SetIntPoint(&ip);
        const real_t held = column.Eval(*T, ip);
        MappedPosition(map_.get(), *T, ip, x);
        T->SetIntPoint(&ip);
        add(ip.weight * T->Weight() * held);
      }
    }
  }
  Mesh* ball = fes_zeta_->GetMesh();
  for (int r = 0; r < static_cast<int>(fluids_.size()); r++) {
    const StratifiedProfile* stratified = fluid_stratified_[r].profile.get();
    ProfileFluidState on_b;
    on_b.profile = stratified ? stratified : fluids_[r].profile;
    on_b.potential = zeta_.get();
    on_b.gamma = stratified ? nullptr : &gamma_[fluid_offsets_[r]];
    on_b.map = map_.get();
    on_b.attributes = &fluid_ball_markers_[r];
    on_b.applied = applied_;
    ProfileFluidCoefficient density(on_b, ProfileFluidCoefficient::Kind::Mass);
    for (int e = 0; e < ball->GetNE(); e++) {
      if (!fluid_ball_markers_[r][ball->GetAttribute(e) - 1]) {
        continue;
      }
      auto* T = ball->GetElementTransformation(e);
      for (int q = 0; q < rule_->GetNPoints(); q++) {
        const IntegrationPoint& ip = rule_->IntPoint(q);
        T->SetIntPoint(&ip);
        const real_t w = ip.weight * T->Weight() * density.Eval(*T, ip);
        MappedPosition(map_.get(), *T, ip, x);
        add(w);
      }
    }
  }
#ifdef MFEM_USE_MPI
  if (auto* pfes = dynamic_cast<ParFiniteElementSpace*>(fes_u_)) {
    MPI_Allreduce(MPI_IN_PLACE, sums.GetData(), sums.Size(),
                  MPITypeMap<real_t>::mpi_type, MPI_SUM, pfes->GetComm());
  }
#endif
  S.SetSize(nq);
  for (int a = 0; a < nq; a++) {
    S(a) = sums(a);
  }
  if (mass) {
    *mass = sums(nq);
  }
  if (inertia) {
    inertia->SetSize(3);
    for (int i = 0; i < 3; i++) {
      for (int j = 0; j < 3; j++) {
        (*inertia)(i, j) = sums(nq + 1 + 3 * i + j);
      }
    }
  }
}

// At the reference (nothing displaced, its potential, no shift, no
// load): h the size of its angular momentum, and what is left of the
// rate's rows there, which is dropped with the reference's other terms.
void QuasiStaticSelfGravitatingProblem::ReferenceSpin() {
  const Vector kept(Omega_), kept_centre(centre_);
  ocean_at_reference_ = true;
  Omega_ = spin_reference_->AngularVelocity();
  centre_ = 0.0;
  spin_psi_->SetAngularVelocity(Omega_);
  spin_psi_->SetCentre(centre_);
  Vector S;
  DenseMatrix inertia;
  SpinMoments(S, false, nullptr, &inertia);
  Vector rate(S.GetData(), 3);
  spin_h_ = rate.Norml2();
  spin_c0_ = rate;
  spin_c0_.Add(spin_h_ / Omega_.Norml2(), Omega_);
  // The part of I Omega off the axis is at most half the spread of the
  // principal moments times the rate, whatever the axis, so it is
  // measured against that spread: over it, it is the angle between the
  // axis and a principal one.
  real_t moments[3], axes[9];
  inertia.CalcEigenvalues(moments, axes);
  const real_t spread =
      std::max({moments[0], moments[1], moments[2]}) -
      std::min({moments[0], moments[1], moments[2]});
  spin_tilt_ = spin_c0_.Norml2() / (spread * Omega_.Norml2());
  MFEM_VERIFY(spin_tilt_ < 1e-2,
              "QuasiStaticSelfGravitatingProblem::SetRotation: the angular "
              "velocity is not along a principal axis of the reference: I "
              "Omega is off it by "
                  << spin_tilt_
                  << " of the rate times the spread of the principal "
                     "moments, which is the angle between the two (a "
                     "reference with no bulge has no such axis).");
  // The centre's rows at the reference (its centre of mass is at the
  // origin to the mesh's error only), dropped with the rest; and the
  // mass, the body's and the load's.
  spin_cc0_.SetSize(3);
  spin_cc0_ = 0.0;
  if (free_centre_) {
    for (int k = 0; k < 3; k++) {
      spin_cc0_(k) = S(3 + k);
    }
  }
  Vector unused;
  SpinMoments(unused, true, &spin_mass_);
  ocean_at_reference_ = false;
  Omega_ = kept;
  centre_ = kept_centre;
  spin_psi_->SetAngularVelocity(Omega_);
  spin_psi_->SetCentre(centre_);
}

// The solid's and the surface mass's terms of an applied potential, less
// the reference's (which the reference's stress balances):
//   energy  int rho [psi(phi) - psi(phi_e) - grad psi(phi_e) . u]
//           + int sigma [psi(phi) - psi(phi_e)],
//   r_u     int rho [grad psi(phi) - grad psi(phi_e)] . v
//           + int sigma grad psi(phi) . v.
void QuasiStaticSelfGravitatingProblem::AppliedTerms(Vector& r_u,
                                                     real_t* energy) {
  const int dim = fes_u_->GetMesh()->SpaceDimension();
  SpatialPotentialGradientCoefficient at_state(dim, *applied_, map_.get(),
                                               rho_);
  SpatialPotentialGradientCoefficient at_reference(dim, *applied_reference_,
                                                   base_map_, rho_);
  VectorSumCoefficient change(at_state, at_reference, 1.0, -1.0);
  auto form = detail::MakeLinearForm(fes_u_);
  auto* body = new VectorDomainLFIntegrator(change);
  if (rule_) {
    body->SetIntRule(rule_);
  }
  form->AddDomainIntegrator(body);
  std::unique_ptr<SpatialPotentialGradientCoefficient> weight;
  if (sigma_) {
    weight = std::make_unique<SpatialPotentialGradientCoefficient>(
        dim, *applied_, map_.get(), sigma_);
    auto* pull = new VectorBoundaryLFIntegrator(*weight);
    pull->SetIntRule(surface_rule_);
    form->AddBoundaryIntegrator(pull, surface_marker_);
  }
  form->Assemble();
  auto on_true = Vector(fes_u_->GetTrueVSize());
  if (const auto* P = fes_u_->GetProlongationMatrix()) {
    P->MultTranspose(*form, on_true);
  } else {
    on_true = *form;
  }
  r_u += on_true;
  if (!energy) {
    return;
  }
  auto* mesh = fes_u_->GetMesh();
  auto sum = real_t{0};
  Vector x, x0, g0, u;
  for (auto e = 0; e < mesh->GetNE(); e++) {
    auto* T = mesh->GetElementTransformation(e);
    const auto& rule =
        rule_ ? *rule_
              : IntRules.Get(T->GetGeometryType(),
                             2 * fes_u_->GetMaxElementOrder() + 2);
    for (auto q = 0; q < rule.GetNPoints(); q++) {
      const auto& ip = rule.IntPoint(q);
      MappedPosition(map_.get(), *T, ip, x);
      MappedPosition(base_map_, *T, ip, x0);
      applied_reference_->Gradient(x0, g0);
      u = x;
      u -= x0;
      T->SetIntPoint(&ip);
      sum += ip.weight * T->Weight() * rho_->Eval(*T, ip) *
             (applied_->Value(x) - applied_reference_->Value(x0) - g0 * u);
    }
  }
  if (sigma_) {
    for (auto be = 0; be < mesh->GetNBE(); be++) {
      if (!surface_marker_[mesh->GetBdrAttribute(be) - 1]) {
        continue;
      }
      auto* T = mesh->GetBdrElementTransformation(be);
      const auto& rule = *surface_rule_;
      for (auto q = 0; q < rule.GetNPoints(); q++) {
        const auto& ip = rule.IntPoint(q);
        MappedPosition(map_.get(), *T, ip, x);
        MappedPosition(base_map_, *T, ip, x0);
        T->SetIntPoint(&ip);
        sum += ip.weight * T->Weight() * sigma_->Eval(*T, ip) *
               (applied_->Value(x) - applied_reference_->Value(x0));
      }
    }
  }
#ifdef MFEM_USE_MPI
  if (auto* pfes = dynamic_cast<ParFiniteElementSpace*>(fes_u_)) {
    MPI_Allreduce(MPI_IN_PLACE, &sum, 1, MPITypeMap<real_t>::mpi_type,
                  MPI_SUM, pfes->GetComm());
  }
#endif
  *energy += sum;
}

void QuasiStaticSelfGravitatingProblem::SetProfileFluid(
    std::vector<ProfileRegion> fluids,
    const GridFunction& reference_potential) {
  MFEM_VERIFY(fluids_.empty() && !reference_ready_,
              "QuasiStaticSelfGravitatingProblem::SetProfileFluid: once, "
              "before the first evaluation.");
  MFEM_VERIFY(!fluids.empty(), "SetProfileFluid: no regions.");
  MFEM_VERIFY(reference_potential.Size() == zeta0_->Size(),
              "SetProfileFluid: the reference potential on the potential's "
              "space.");
  fluids_ = std::move(fluids);
  const int regions = static_cast<int>(fluids_.size());
  Mesh* ball = fes_zeta_->GetMesh();
  Mesh* complement = fes_buffer_->GetMesh();
  const int ball_attributes = ball->attributes.Max();
  const int complement_attributes =
      complement->attributes.Size() ? complement->attributes.Max() : 0;
  fluid_ball_markers_.assign(regions, Array<int>());
  fluid_complement_markers_.assign(regions, Array<int>());
  for (int k = 0; k < regions; k++) {
    MFEM_VERIFY(fluids_[k].profile, "SetProfileFluid: a region with no "
                                    "profile.");
    MFEM_VERIFY(fluids_[k].degree >= 0,
                "SetProfileFluid: a region's degree is not negative.");
    fluid_ball_markers_[k].SetSize(ball_attributes);
    fluid_ball_markers_[k] = 0;
    fluid_complement_markers_[k].SetSize(complement_attributes);
    fluid_complement_markers_[k] = 0;
    for (const int a : fluids_[k].attributes) {
      MFEM_VERIFY(a >= 1 && a <= ball_attributes,
                  "SetProfileFluid: no attribute " << a << ".");
      fluid_ball_markers_[k][a - 1] = 1;
      if (a <= complement_attributes) {
        fluid_complement_markers_[k][a - 1] = 1;
      }
    }
  }
  // The stratified regions: the labels are the levels of the reference
  // state in the region, at its nodes and at the points of the rule
  // (every point at which a form is evaluated must have its level among
  // them: one outside would take the extreme label, and the border lose
  // its part there). A region of degree zero without breaks is neutral.
  fluid_stratified_.clear();
  fluid_stratified_.resize(regions);
  fluid_offsets_.SetSize(regions + 1);
  fluid_offsets_[0] = 0;
  for (int k = 0; k < regions; k++) {
    const ProfileRegion& region = fluids_[k];
    if (!region.Stratified()) {
      fluid_offsets_[k + 1] = fluid_offsets_[k] + 1;
      continue;
    }
    real_t lo = std::numeric_limits<real_t>::infinity(), hi = -lo;
    Array<int> dofs;
    Vector values;
    for (int e = 0; e < ball->GetNE(); e++) {
      if (!fluid_ball_markers_[k][ball->GetAttribute(e) - 1]) {
        continue;
      }
      if (!applied_) {
        fes_zeta_->GetElementDofs(e, dofs);
        reference_potential.GetSubVector(dofs, values);
        lo = std::min(lo, values.Min());
        hi = std::max(hi, values.Max());
      }
      auto* T = ball->GetElementTransformation(e);
      Vector x;
      for (int q = 0; q < rule_->GetNPoints(); q++) {
        real_t c = reference_potential.GetValue(*T, rule_->IntPoint(q));
        if (applied_) {
          // The level is the geopotential's, at the point's place.
          MappedPosition(base_map_, *T, rule_->IntPoint(q), x);
          c += applied_->Value(x);
        }
        lo = std::min(lo, c);
        hi = std::max(hi, c);
      }
    }
#ifdef MFEM_USE_MPI
    if (auto* pfes = dynamic_cast<ParFiniteElementSpace*>(fes_zeta_)) {
      MPI_Allreduce(MPI_IN_PLACE, &lo, 1, MPITypeMap<real_t>::mpi_type,
                    MPI_MIN, pfes->GetComm());
      MPI_Allreduce(MPI_IN_PLACE, &hi, 1, MPITypeMap<real_t>::mpi_type,
                    MPI_MAX, pfes->GetComm());
    }
#endif
    MFEM_VERIFY(hi > lo, "SetProfileFluid: region " << k << " is empty.");
    const real_t margin = 1e-9 * (hi - lo);  // for rounding
    fluid_stratified_[k] =
        MakeStratifiedRegion(region, lo - margin, hi + margin, k);
    fluid_offsets_[k + 1] =
        fluid_offsets_[k] + fluid_stratified_[k].basis->Size();
  }
  gamma_.SetSize(fluid_offsets_[regions]);
  gamma_ = 0.0;
  // The potential on the complement's mesh, where the fluid's forms on
  // the continued displacement read it.
  fes_zeta_complement_ = detail::MakeFESpace(
      *fes_buffer_,
      const_cast<FiniteElementCollection*>(fes_zeta_->FEColl()));
  zeta_complement_ = detail::MakeGridFunction(fes_zeta_complement_.get());
  *zeta0_ = reference_potential;
  *zeta_ = *zeta0_;
  zeta0_c_ = std::make_unique<GridFunctionCoefficient>(zeta0_.get());
}

const Vector& QuasiStaticSelfGravitatingProblem::FluidMasses() {
  EnsureReference();
  return masses_;
}

// The stratified regions' profiles at the state's coefficients.
void QuasiStaticSelfGravitatingProblem::SyncFluids() {
  for (size_t k = 0; k < fluid_stratified_.size(); k++) {
    if (fluid_stratified_[k].profile) {
      const int n = fluid_offsets_[k + 1] - fluid_offsets_[k];
      Vector gamma(gamma_.GetData() + fluid_offsets_[k], n);
      fluid_stratified_[k].profile->SetCoefficients(gamma);
    }
  }
}

std::vector<BernoulliLayer> QuasiStaticSelfGravitatingProblem::FluidLayers(
    int region) const {
  MFEM_VERIFY(region >= 0 && region < static_cast<int>(fluids_.size()),
              "FluidLayers: no such region.");
  return fluid_stratified_[region].basis
             ? fluid_stratified_[region].basis->Layers()
             : std::vector<BernoulliLayer>{};
}

const StratifiedProfile* QuasiStaticSelfGravitatingProblem::StratifiedFluid(
    int region) {
  MFEM_VERIFY(region >= 0 && region < static_cast<int>(fluids_.size()),
              "StratifiedFluid: no such region.");
  SyncFluids();
  return fluid_stratified_[region].profile.get();
}

void QuasiStaticSelfGravitatingProblem::ToTrue(FiniteElementSpace& fes,
                                               const Vector& on_dofs,
                                               Vector& on_true) const {
  on_true.SetSize(fes.GetTrueVSize());
  if (const auto* P = fes.GetProlongationMatrix()) {
    P->MultTranspose(on_dofs, on_true);
  } else {
    on_true = on_dofs;
  }
}

void QuasiStaticSelfGravitatingProblem::FluidTerms(Vector& r_u, Vector& r_zeta,
                                                   Vector& held,
                                                   real_t* energy) {
  const int regions = static_cast<int>(fluids_.size());
  const int dim = fes_u_->GetMesh()->SpaceDimension();
  auto on_complement = detail::MakeLinearForm(fes_buffer_);
  auto on_ball = detail::MakeLinearForm(fes_zeta_);
  std::vector<std::unique_ptr<ProfileFluidStressCoefficient>> pressures;
  std::vector<std::unique_ptr<ProfileFluidCoefficient>> masses;
  std::vector<std::unique_ptr<ProfileFluidAppliedForceCoefficient>> weights;
  held.SetSize(gamma_.Size());
  held = 0.0;
  if (energy) {
    *energy = 0.0;
  }
  SyncFluids();
  Mesh* ball = fes_zeta_->GetMesh();
  for (int k = 0; k < regions; k++) {
    // A neutral region is its profile moved in level by its one number;
    // a stratified one is a profile that holds its own coefficients.
    const StratifiedProfile* stratified = fluid_stratified_[k].profile.get();
    const int off = fluid_offsets_[k], n = fluid_offsets_[k + 1] - off;
    ProfileFluidState on_c;
    on_c.profile = stratified ? stratified : fluids_[k].profile;
    on_c.potential = zeta_complement_.get();
    on_c.gamma = stratified ? nullptr : &gamma_[off];
    on_c.map = map_.get();
    on_c.attributes = &fluid_complement_markers_[k];
    on_c.applied = applied_;
    ProfileFluidState on_b(on_c);
    on_b.potential = zeta_.get();
    on_b.attributes = &fluid_ball_markers_[k];

    // r_u: -int Pi J tr H_V, on the continued displacement.
    pressures.push_back(std::make_unique<ProfileFluidStressCoefficient>(
        dim, on_c, ProfileFluidStressCoefficient::Kind::Pressure));
    on_complement->AddDomainIntegrator(
        new DomainLFDeformationGradientIntegrator(*pressures.back(), rule_),
        fluid_complement_markers_[k]);
    if (applied_) {
      // + int rho^ J grad psi . V: the fluid's weight in the applied
      // potential, on the continued displacement.
      weights.push_back(std::make_unique<ProfileFluidAppliedForceCoefficient>(
          dim, on_c, ProfileFluidAppliedForceCoefficient::Kind::Mass));
      auto* force = new VectorDomainLFIntegrator(*weights.back());
      force->SetIntRule(rule_);
      on_complement->AddDomainIntegrator(force, fluid_complement_markers_[k]);
    }
    // r_zeta: int rho^ J eta.
    masses.push_back(std::make_unique<ProfileFluidCoefficient>(
        on_b, ProfileFluidCoefficient::Kind::Mass));
    auto* source = new DomainLFIntegrator(*masses.back());
    source->SetIntRule(rule_);
    on_ball->AddDomainIntegrator(source, fluid_ball_markers_[k]);

    // What is held (the mass, int rho^ J; for a stratified region the
    // moments int d_k Pi J), and the energy -int Pi J.
    ProfileFluidCoefficient mass(on_b, ProfileFluidCoefficient::Kind::Mass);
    ProfileFluidCoefficient pi(on_b, ProfileFluidCoefficient::Kind::Energy);
    Vector sums(n + 1);
    sums = 0.0;
    for (int e = 0; e < ball->GetNE(); e++) {
      if (!fluid_ball_markers_[k][ball->GetAttribute(e) - 1]) {
        continue;
      }
      auto* T = ball->GetElementTransformation(e);
      for (int q = 0; q < rule_->GetNPoints(); q++) {
        const IntegrationPoint& ip = rule_->IntPoint(q);
        T->SetIntPoint(&ip);
        const real_t w = ip.weight * T->Weight();
        if (stratified) {
          const real_t c = on_b.Potential(*T, ip);
          const real_t J = map_ ? map_->Jacobian(*T, ip) : 1.0;
          const StratifiedPressureValue& v = stratified->At(c);
          for (int i = 0; i < n; i++) {
            sums[i] += w * J * v.d_gamma[i];
          }
          sums[n] -= w * J * v.pressure;
          continue;
        }
        sums[0] += w * mass.Eval(*T, ip);
        if (energy) {
          T->SetIntPoint(&ip);
          sums[1] += w * pi.Eval(*T, ip);
        }
      }
    }
#ifdef MFEM_USE_MPI
    if (auto* pfes = dynamic_cast<ParFiniteElementSpace*>(fes_zeta_)) {
      MPI_Allreduce(MPI_IN_PLACE, sums.GetData(), n + 1,
                    MPITypeMap<real_t>::mpi_type, MPI_SUM, pfes->GetComm());
    }
#endif
    for (int i = 0; i < n; i++) {
      held(off + i) = sums[i];
    }
    if (energy) {
      *energy += sums[n];
    }
  }
  on_complement->Assemble();
  on_ball->Assemble();
  Vector on_true;
  ToTrue(*fes_buffer_, *on_complement, on_true);
  r_u.SetSize(fes_u_->GetTrueVSize());
#ifdef MFEM_USE_MPI
  if (pextension_) {
    pextension_->MultTranspose(on_true, r_u);
  } else
#endif
  {
    extension_->MultTranspose(on_true, r_u);
  }
  ToTrue(*fes_zeta_, *on_ball, r_zeta);
}

bool QuasiStaticSelfGravitatingProblem::IsParallel() const {
  return detail::IsParallel(*fes_u_);
}

GridFunction& QuasiStaticSelfGravitatingProblem::Displacement() {
  EnsureReference();
  return *u_;
}

GridFunction& QuasiStaticSelfGravitatingProblem::Potential() {
  EnsureReference();
  return *zeta_;
}

const GridFunction& QuasiStaticSelfGravitatingProblem::ReferencePotential() {
  EnsureReference();
  return *zeta0_;
}

real_t QuasiStaticSelfGravitatingProblem::Dot(const Vector& a,
                                              const Vector& b) const {
#ifdef MFEM_USE_MPI
  if (auto* pfes = dynamic_cast<ParFiniteElementSpace*>(fes_u_)) {
    return InnerProduct(pfes->GetComm(), a, b);
  }
#endif
  return a * b;
}

real_t QuasiStaticSelfGravitatingProblem::Norm(const GridFunction& v) const {
  return v.ComputeL2Error(*zero_);
}

void QuasiStaticSelfGravitatingProblem::SyncFields() {
  if (spin_) {
    spin_psi_->SetAngularVelocity(Omega_);
    spin_psi_->SetCentre(centre_);
  }
#ifdef MFEM_USE_MPI
  if (pextension_) {
    auto& u = static_cast<ParGridFunction&>(*u_);
    auto& buffer = static_cast<ParGridFunction&>(*u_buffer_);
    auto& ball = static_cast<ParGridFunction&>(*u_ball_);
    auto on_body = Vector(pextension_->Width());
    auto on_buffer = Vector(pextension_->Height());
    u.GetTrueDofs(on_body);
    pextension_->Mult(on_body, on_buffer);
    buffer.SetFromTrueDofs(on_buffer);
    ball = 0.0;
    ParSubMesh::Transfer(buffer, ball);
    ParSubMesh::Transfer(u, ball);
    if (zeta_complement_) {
      ParSubMesh::Transfer(static_cast<ParGridFunction&>(*zeta_),
                           static_cast<ParGridFunction&>(*zeta_complement_));
    }
    if (ocean_) {
      ocean_injection_->MultTranspose(*zeta_, *zeta_body_);
      ocean_injection_->MultTranspose(*zeta0_, *zeta0_body_);
    }
    return;
  }
#endif
  extension_->Mult(*u_, *u_buffer_);
  *u_ball_ = 0.0;
  SubMesh::Transfer(*u_buffer_, *u_ball_);
  SubMesh::Transfer(*u_, *u_ball_);
  if (zeta_complement_) {
    SubMesh::Transfer(*zeta_, *zeta_complement_);
  }
  if (ocean_) {
    ocean_injection_->MultTranspose(*zeta_, *zeta_body_);
    ocean_injection_->MultTranspose(*zeta0_, *zeta0_body_);
  }
}

std::unique_ptr<LinearQuasiStaticReferentialSelfGravitatingProblem>
QuasiStaticSelfGravitatingProblem::NewLinear(bool reference, bool with_fluid,
                                             bool with_ocean) {
  // With fluids the reference's potential is the one given; without, the
  // linear class's own.
  Coefficient* background =
      reference ? (fluids_.empty() ? nullptr : zeta0_c_.get()) : zeta_c_.get();
  auto linear =
      std::make_unique<LinearQuasiStaticReferentialSelfGravitatingProblem>(
          fes_u_, fes_zeta_, *rheology_, *rho_, G_, dtn_degree_, background,
          std::vector<FluidRegion>{}, rule_);
  // One rule for every gravity form, given above, and for the elastic
  // stiffness: the rule of the elastic residual and energy. The operator
  // is then the second variation of the energy as that rule integrates
  // it, and the gravity terms of the residual, read from the operator,
  // its first.
  if (rule_) {
    for (auto* integrator : *linear->StiffnessIntegrators().GetDBFI()) {
      if (dynamic_cast<MaterialStiffnessIntegrator*>(integrator) ||
          dynamic_cast<GeometricStiffnessIntegrator*>(integrator)) {
        integrator->SetIntRule(rule_);
      }
    }
  }
  if (applied_ && !reference) {
    // The tangent at a state: the applied potential at the state's
    // configuration, with the surface mass's second variation; and with
    // the rate an unknown, its border.
    if (spin_) {
      linear->SetSpin(*spin_psi_, spin_h_, free_centre_, spin_mass_);
    } else {
      linear->SetAppliedPotential(*applied_);
    }
    if (ocean_) {
      // The column of ice and water is a mass on the surface, with the
      // load where there is one, on the ocean's rule.
      if (sigma_ && !ocean_surface_mass_) {
        for (int a = 0; a < ocean_marker_.Size(); a++) {
          MFEM_VERIFY(ocean_marker_[a] == surface_marker_[a],
                      "With an applied potential the surface load and the "
                      "ocean are on the same boundary.");
        }
        ocean_surface_mass_ =
            std::make_unique<SumCoefficient>(*sigma_, *ocean_column_);
      }
      linear->SetAppliedPotentialSurfaceMass(
          ocean_surface_mass_ ? *ocean_surface_mass_ : *ocean_column_,
          ocean_marker_, ocean_rule_);
    } else if (sigma_) {
      linear->SetAppliedPotentialSurfaceMass(*sigma_, surface_marker_,
                                             surface_rule_);
    }
  }
  if (with_fluid) {
    // A neutral region with its shift; a stratified one as the profile
    // it is at the state's coefficients, from whose derivatives the
    // linear class makes its border.
    SyncFluids();
    const int regions = static_cast<int>(fluids_.size());
    Vector shifts(regions);
    std::vector<ProfileRegion> at_state(fluids_);
    for (int k = 0; k < regions; k++) {
      shifts[k] = fluid_stratified_[k].profile ? 0.0 : gamma_[fluid_offsets_[k]];
      if (fluid_stratified_[k].profile) {
        at_state[k].profile = fluid_stratified_[k].profile.get();
      }
    }
    linear->SetProfileFluidState(shifts);
    linear->SetProfileFluidCondensation(options_.eliminate_fluid_border);
#ifdef MFEM_USE_MPI
    if (pextension_) {
      linear->SetProfileFluid(
          *static_cast<ParFiniteElementSpace*>(fes_buffer_), *pextension_,
          at_state);
    } else
#endif
    {
      linear->SetProfileFluid(*fes_buffer_, *extension_, at_state);
    }
    for (const auto& region : free_rotations_) {
      linear->AddRegionRotations(region);
    }
    for (const auto& region : soft_regions_) {
      linear->AddSoftRegionMotions(region);
    }
    if (with_ocean) {
      // The ocean's second variation: the water load at the state's
      // ocean function, on the ocean's rule.
      linear->SetWaterRule(ocean_rule_);
      linear->SetWaterOnBody();
      linear->SetWaterLoad(*ocean_weight_, *ocean_none_, ocean_marker_);
    }
    linear->SetRelTol(options_.linear_rel_tol);
    linear->SetRigidPartnerTolerance(partner_tol_);
    if (rigid_partners_) {
      linear->SetRigidPartners(true);
      linear->SetRigidPartnerStart(partners_kept_);
    }
    return linear;
  }
#ifdef MFEM_USE_MPI
  if (pextension_) {
    linear->SetPrescribedVacuumExtension(
        *static_cast<ParFiniteElementSpace*>(fes_buffer_), *pextension_);
  } else
#endif
  {
    linear->SetPrescribedVacuumExtension(*fes_buffer_, *extension_);
  }
  if (with_ocean) {
    linear->SetWaterRule(ocean_rule_);
    linear->SetWaterOnBody();
    linear->SetWaterLoad(*ocean_weight_, *ocean_none_, ocean_marker_);
  }
  linear->SetRelTol(options_.linear_rel_tol);
  linear->SetRigidPartnerTolerance(partner_tol_);
  if (rigid_partners_) {
    linear->SetRigidPartners(true);
    linear->SetRigidPartnerStart(partners_kept_);
  }
  return linear;
}

void QuasiStaticSelfGravitatingProblem::SetTime(real_t t) {
  time_ = t;
  if (sigma_) {
    sigma_->SetTime(t);
  }
  if (body_force_) {
    body_force_->SetTime(t);
  }
  if (stress_load_) {
    stress_load_->SetTime(t);
  }
  if (potential_source_) {
    potential_source_->SetTime(t);
  }
  if (potential_flux_) {
    potential_flux_->SetTime(t);
  }
  if (ice_) {
    ice_->SetTime(t);
  }
  loads_ready_ = false;
}

QuadratureSpace& QuasiStaticSelfGravitatingProblem::LawSpace() {
  if (!law_space_) {
    law_space_ =
        std::make_unique<QuadratureSpace>(fes_u_->GetMesh(), rule_order_);
  }
  return *law_space_;
}

bool QuasiStaticSelfGravitatingProblem::EvaluateLaw() {
  EnsureReference();
  SyncFields();
  if (Points()) {
    const auto tangent = points_tangent_, must = points_must_succeed_;
    points_tangent_ = false;
    points_must_succeed_ = false;
    EvaluatePoints("EvaluateLaw");
    points_tangent_ = tangent;
    points_must_succeed_ = must;
    return points_failed_ == 0;
  }
  // The coefficients ask the law themselves: fields of this call's own.
  if (!read_points_) {
    read_points_ = std::make_unique<LawAtPoints>(*about_mesh_, *map_, law_base_,
                                                 LawSpace());
  }
  auto failed = read_points_->Evaluate(false, false);
#ifdef MFEM_USE_MPI
  if (auto* pfes = dynamic_cast<ParFiniteElementSpace*>(fes_u_)) {
    auto local = failed;
    MPI_Allreduce(&local, &failed, 1, MPI_INT, MPI_SUM, pfes->GetComm());
  }
#endif
  return failed == 0;
}

void QuasiStaticSelfGravitatingProblem::SetLawAtPoints(bool on) {
  law_at_points_ = on;
  if (!on) {
    energy_c_->UsePoints(nullptr);
    stress_c_->UsePoints(nullptr);
    tangent_stress_c_->UsePoints(nullptr);
    tangent_c_->UsePoints(nullptr);
    points_.reset();
  }
}

LawAtPoints* QuasiStaticSelfGravitatingProblem::Points() {
  if (!law_at_points_) {
    return nullptr;
  }
  if (!points_) {
    points_ = std::make_unique<LawAtPoints>(*about_mesh_, *map_, law_base_,
                                            LawSpace());
    energy_c_->UsePoints(points_.get());
    stress_c_->UsePoints(points_.get());
    tangent_stress_c_->UsePoints(points_.get());
    tangent_c_->UsePoints(points_.get());
  }
  return points_.get();
}

void QuasiStaticSelfGravitatingProblem::EvaluatePoints(const char* where) {
  points_failed_ = 0;
  auto* points = Points();
  if (!points) {
    return;
  }
  points_failed_ = points->Evaluate(points_energy_, points_tangent_);
#ifdef MFEM_USE_MPI
  if (auto* pfes = dynamic_cast<ParFiniteElementSpace*>(fes_u_)) {
    auto local = points_failed_;
    MPI_Allreduce(&local, &points_failed_, 1, MPI_INT, MPI_SUM,
                  pfes->GetComm());
  }
#endif
  if (points_failed_ > 0) {
    points->Invalidate();
  }
  MFEM_VERIFY(!points_must_succeed_ || points_failed_ == 0,
              "QuasiStaticSelfGravitatingProblem::"
                  << where << ": the law could not be evaluated at "
                  << points_failed_
                  << " of its points (a stage's solve at a point that did not "
                     "converge).");
}

void QuasiStaticSelfGravitatingProblem::EnsureReference() {
  if (reference_ready_ && loads_ready_) {
    return;
  }
  if (points_) {
    // (The state is set aside and put back below.)
    points_->Invalidate();
  }
  // The reference, with nothing displaced: its discrete potential, the
  // gravity parts of its residual, and the load of the potential's row.
  // The loads are made here at the first evaluation and again after
  // SetTime(); the rest once.
  const auto u_kept = Vector(*u_);
  *u_ = 0.0;
  SyncFields();
  auto reference = NewLinear(true);
  if (sigma_) {
    reference->SetSurfaceLoad(*sigma_, surface_marker_);
  }
  reference->AssembleForce(time_);
  load_zeta_ = reference->PotentialForce();
  if (ocean_) {
    // What the water gains: what the load takes from it, as the load's
    // own assembly integrates it (the load's vector is -int sigma chi,
    // and the shape functions sum to one); or what is given.
    ocean_mass_ = ocean_added_;
    if (ocean_balance_ && sigma_) {
      auto one = detail::MakeGridFunction(fes_zeta_);
      *one = 1.0;
      auto ones = Vector(fes_zeta_->GetTrueVSize());
      one->GetTrueDofs(ones);
      ocean_mass_ = Dot(ones, load_zeta_);
    }
  }
  if (potential_source_ || potential_flux_) {
    auto load = detail::MakeLinearForm(fes_zeta_);
    if (potential_source_) {
      load->AddDomainIntegrator(new DomainLFIntegrator(*potential_source_));
    }
    if (potential_flux_) {
      load->AddDomainIntegrator(new DomainLFGradIntegrator(*potential_flux_));
    }
    load->Assemble();
    auto on_true = Vector(fes_zeta_->GetTrueVSize());
    if (const auto* P = fes_zeta_->GetProlongationMatrix()) {
      P->MultTranspose(*load, on_true);
    } else {
      on_true = *load;
    }
    load_zeta_ += on_true;
  }
  load_u_.SetSize(fes_u_->GetTrueVSize());
  load_u_ = 0.0;
  if (body_force_ || stress_load_) {
    auto load = detail::MakeLinearForm(fes_u_);
    if (body_force_) {
      load->AddDomainIntegrator(new VectorDomainLFIntegrator(*body_force_));
    }
    if (stress_load_) {
      load->AddDomainIntegrator(
          new DomainLFDeformationGradientIntegrator(*stress_load_));
    }
    load->Assemble();
    if (const auto* P = fes_u_->GetProlongationMatrix()) {
      P->MultTranspose(*load, load_u_);
    } else {
      load_u_ = *load;
    }
  }
  loads_ready_ = true;
  if (reference_ready_) {
    *u_ = u_kept;
    SyncFields();
    return;
  }
  const auto zeta_kept = Vector(*zeta_);
  if (fluids_.empty()) {
    *zeta0_ = reference->BackgroundPotential();
  }
  *zeta_ = *zeta0_;
  auto zeta0 = Vector(fes_zeta_->GetTrueVSize());
  zeta0_->GetTrueDofs(zeta0);
  reference->ApplyPotentialColumn(zeta0, reference_u_, reference_zeta_);
  reference_u_ *= 0.5;
  const Vector gravity_u(reference_u_);
  if (!fluids_.empty()) {
    // The fluids at the reference: each region's mass is the one it
    // holds there on this rule, so that the conservation's residual is
    // zero at the reference identically; the other rows' fluid terms
    // join the reference's residual.
    const auto gamma_kept = Vector(gamma_);
    gamma_ = 0.0;
    SyncFields();
    Vector fluid_u, fluid_zeta;
    FluidTerms(fluid_u, fluid_zeta, masses_, nullptr);
    reference_u_ += fluid_u;
    reference_zeta_ += fluid_zeta;
    if (spin_) {
      ReferenceSpin();
    }
    gamma_ = gamma_kept;
    // The state as it was, where one was set before the first
    // evaluation.
    *zeta_ = zeta_kept;
  } else if (spin_) {
    ReferenceSpin();
  }
  {
    // What the reference leaves of the displacement's rows, which every
    // evaluation takes off: its stress's term with the gravity, the
    // fluids' and an applied potential's, against the larger of the
    // stress's and the gravity's.
    const int dim = fes_u_->GetMesh()->SpaceDimension();
    // (Of the law's reference law: a law that holds a history has the
    // history's stress beside the reference's.)
    MaterialLaw* about = mapped_law_ ? mapped_law_.get() : law_;
    FirstPiolaKirchhoffStressCoefficient stress(about->ReferenceLaw(), *map_);
    auto form = detail::MakeLinearForm(fes_u_);
    auto* internal = new DomainLFDeformationGradientIntegrator(stress);
    if (rule_) {
      internal->SetIntRule(rule_);
    }
    form->AddDomainIntegrator(internal);
    form->Assemble();
    Vector elastic, left;
    ToTrue(*fes_u_, *form, elastic);
    left = elastic;
    left += reference_u_;
    if (applied_) {
      SpatialPotentialGradientCoefficient pull(dim, *applied_reference_,
                                               base_map_, rho_);
      auto weight = detail::MakeLinearForm(fes_u_);
      auto* body = new VectorDomainLFIntegrator(pull);
      if (rule_) {
        body->SetIntRule(rule_);
      }
      weight->AddDomainIntegrator(body);
      weight->Assemble();
      Vector on_true;
      ToTrue(*fes_u_, *weight, on_true);
      left += on_true;
    }
    const real_t size = std::sqrt(
        std::max(Dot(elastic, elastic), Dot(gravity_u, gravity_u)));
    reference_imbalance_ =
        size > 0.0 ? std::sqrt(Dot(left, left)) / size : 0.0;
  }
  *u_ = u_kept;
  reference_ready_ = true;
}

void QuasiStaticSelfGravitatingProblem::StateResidual(
    LinearQuasiStaticReferentialSelfGravitatingProblem& at, Vector& r_u,
    Vector& r_zeta, Vector* a_zeta, Vector* r_gamma, Vector* r_omega) {
  if (spin_ && r_omega) {
    // -I Omega + h Omega / |Omega|, less what the reference leaves; with
    // a free centre A on the first moment about it, and the term that
    // holds the centre along the axis, of -M (c . Omega)^2 / 2.
    SpinMoments(*r_omega, true);
    const real_t along = centre_ * Omega_;
    for (int k = 0; k < 3; k++) {
      (*r_omega)(k) += spin_h_ / Omega_.Norml2() * Omega_(k) - spin_c0_(k);
      if (free_centre_) {
        (*r_omega)(k) -= spin_mass_ * along * centre_(k);
        (*r_omega)(3 + k) -=
            spin_cc0_(k) + spin_mass_ * along * Omega_(k);
      }
    }
  }
  // The gravity terms from the operator at the state: its coupling
  // applied to the potential is twice the first variation of the gravity
  // energy in the displacement, and its potential row applied to the
  // potential the first variation in the potential.
  auto zeta = Vector(fes_zeta_->GetTrueVSize());
  zeta_->GetTrueDofs(zeta);
  auto coupling = Vector();
  at.ApplyPotentialColumn(zeta, coupling, r_zeta);
  if (a_zeta) {
    *a_zeta = r_zeta;
  }
  r_zeta -= reference_zeta_;
  r_zeta -= load_zeta_;

  // The law at the state, once for this residual and for a tangent
  // made at the state.
  EvaluatePoints("the residual");
  if (points_failed_ > 0) {
    // (In a solve, which reads this and gives the residual up.)
    return;
  }
  internal_->Assemble();
  r_u.SetSize(fes_u_->GetTrueVSize());
  if (const auto* P = fes_u_->GetProlongationMatrix()) {
    P->MultTranspose(*internal_, r_u);
  } else {
    r_u = *internal_;
  }
  r_u.Add(0.5, coupling);
  r_u -= reference_u_;
  r_u -= load_u_;
  if (applied_) {
    AppliedTerms(r_u, nullptr);
  }
  if (!fluids_.empty()) {
    Vector fluid_u, fluid_zeta, held;
    FluidTerms(fluid_u, fluid_zeta, held, nullptr);
    r_u += fluid_u;
    r_zeta += fluid_zeta;
    if (r_gamma) {
      *r_gamma = masses_;
      *r_gamma -= held;
    }
  } else if (r_gamma) {
    r_gamma->SetSize(0);
  }
  if (ocean_) {
    // The water's change as a mass on the surface, on the potential's
    // row; and the water's own row, its mass conserved.
    auto change = detail::MakeLinearForm(fes_zeta_body_.get());
    auto* integrator = new BoundaryLFIntegrator(*ocean_change_);
    integrator->SetIntRule(ocean_rule_);
    change->AddBoundaryIntegrator(integrator, ocean_marker_);
    change->Assemble();
    Vector on_ball(fes_zeta_->GetVSize()), on_true;
    ocean_injection_->Mult(*change, on_ball);
    ToTrue(*fes_zeta_, on_ball, on_true);
    r_zeta += on_true;
    sea_residual_ = ocean_mass_ - OceanIntegral(*ocean_change_);
    if (applied_) {
      // The column's weight in the applied potential, at its place,
      // less the reference's at the reference's.
      const int dim = fes_u_->GetMesh()->SpaceDimension();
      SpatialPotentialGradientCoefficient at_state(
          dim, *applied_, map_.get(), ocean_column_.get());
      SpatialPotentialGradientCoefficient at_reference(
          dim, *applied_reference_, base_map_, ocean_reference_column_.get());
      VectorSumCoefficient weight(at_state, at_reference, 1.0, -1.0);
      auto form = detail::MakeLinearForm(fes_u_);
      auto* pull = new VectorBoundaryLFIntegrator(weight);
      pull->SetIntRule(ocean_rule_);
      form->AddBoundaryIntegrator(pull, ocean_marker_);
      form->Assemble();
      Vector on_u;
      ToTrue(*fes_u_, *form, on_u);
      r_u += on_u;
    }
  }
}

void QuasiStaticSelfGravitatingProblem::Residual(Vector& r_u, Vector& r_zeta) {
  EnsureReference();
  SyncFields();
  auto at = NewLinear(false);
  StateResidual(*at, r_u, r_zeta);
}

void QuasiStaticSelfGravitatingProblem::Residual(Vector& r_u, Vector& r_zeta,
                                                 Vector& r_gamma) {
  EnsureReference();
  SyncFields();
  auto at = NewLinear(false);
  StateResidual(*at, r_u, r_zeta, nullptr, &r_gamma);
}

void QuasiStaticSelfGravitatingProblem::Residual(Vector& r_u, Vector& r_zeta,
                                                 Vector& r_gamma,
                                                 Vector& r_omega) {
  MFEM_VERIFY(spin_, "Residual: the rate's rows are SetRotation's.");
  EnsureReference();
  SyncFields();
  auto at = NewLinear(false);
  StateResidual(*at, r_u, r_zeta, nullptr, &r_gamma, &r_omega);
}

real_t QuasiStaticSelfGravitatingProblem::Energy() {
  EnsureReference();
  SyncFields();
  auto at = NewLinear(false);
  auto r_u = Vector(), r_zeta = Vector(), a_zeta = Vector();
  points_energy_ = true;
  StateResidual(*at, r_u, r_zeta, &a_zeta);
  points_energy_ = false;

  auto* mesh = fes_u_->GetMesh();
  auto energy = real_t{0};
  for (auto e = 0; e < mesh->GetNE(); e++) {
    auto* T = mesh->GetElementTransformation(e);
    const auto& rule = *rule_;
    for (auto q = 0; q < rule.GetNPoints(); q++) {
      const auto& ip = rule.IntPoint(q);
      T->SetIntPoint(&ip);
      energy += ip.weight * T->Weight() * energy_c_->Eval(*T, ip);
    }
  }
#ifdef MFEM_USE_MPI
  if (auto* pfes = dynamic_cast<ParFiniteElementSpace*>(fes_u_)) {
    auto local = energy;
    MPI_Allreduce(&local, &energy, 1, MPITypeMap<real_t>::mpi_type, MPI_SUM,
                  pfes->GetComm());
  }
#endif
  if (!fluids_.empty()) {
    // -int Pi(zeta - gamma) J + gamma m.
    Vector fluid_u, fluid_zeta, held;
    auto fluid = real_t{0};
    FluidTerms(fluid_u, fluid_zeta, held, &fluid);
    energy += fluid + gamma_ * masses_;
  }
  if (applied_) {
    auto unused = Vector(fes_u_->GetTrueVSize());
    unused = 0.0;
    AppliedTerms(unused, &energy);
  }
  if (ocean_) {
    energy += gamma_w_ * ocean_mass_ - OceanIntegral(*ocean_energy_);
  }
  if (spin_) {
    // h |Omega|, with what the reference leaves of the rate's rows and
    // of the centre's, and the term that holds the centre along the
    // axis.
    energy += spin_h_ * Omega_.Norml2() - (spin_c0_ * Omega_);
    if (free_centre_) {
      const real_t along = centre_ * Omega_;
      energy -= (spin_cc0_ * centre_) + 0.5 * spin_mass_ * along * along;
    }
  }
  auto u = Vector(fes_u_->GetTrueVSize());
  u_->GetTrueDofs(u);
  auto zeta = Vector(fes_zeta_->GetTrueVSize());
  zeta_->GetTrueDofs(zeta);
  return energy + 0.5 * Dot(zeta, a_zeta) - Dot(zeta, reference_zeta_) -
         Dot(zeta, load_zeta_) - Dot(u, reference_u_) - Dot(u, load_u_);
}

LinearQuasiStaticReferentialSelfGravitatingProblem&
QuasiStaticSelfGravitatingProblem::Tangent() {
  EnsureReference();
  SyncFields();
  EvaluatePoints("Tangent");
  tangent_ = NewLinear(false, !fluids_.empty(), ocean_);
  return *tangent_;
}

void QuasiStaticSelfGravitatingProblem::GetState(StateRows& state) {
  EnsureReference();
  u_->GetTrueDofs(state.u);
  zeta_->GetTrueDofs(state.zeta);
  state.gamma = gamma_;
  state.omega.SetSize(!spin_ ? 0 : free_centre_ ? 6 : 3);
  for (int k = 0; k < state.omega.Size(); k++) {
    state.omega(k) = k < 3 ? Omega_(k) : centre_(k - 3);
  }
  state.sea = ocean_ ? gamma_w_ : real_t{0};
}

void QuasiStaticSelfGravitatingProblem::SetState(const StateRows& state) {
  EnsureReference();
  MFEM_VERIFY(state.u.Size() == fes_u_->GetTrueVSize() &&
                  state.zeta.Size() == fes_zeta_->GetTrueVSize() &&
                  state.gamma.Size() == gamma_.Size() &&
                  state.omega.Size() == (!spin_ ? 0 : free_centre_ ? 6 : 3),
              "SetState: a state of this problem's rows.");
  u_->SetFromTrueDofs(state.u);
  zeta_->SetFromTrueDofs(state.zeta);
  gamma_ = state.gamma;
  for (int k = 0; k < state.omega.Size(); k++) {
    (k < 3 ? Omega_(k) : centre_(k - 3)) = state.omega(k);
  }
  if (ocean_) {
    gamma_w_ = state.sea;
  }
  if (points_) {
    points_->Invalidate();
  }
  SyncFields();
}

void QuasiStaticSelfGravitatingProblem::Residual(StateRows& residual) {
  EnsureReference();
  SyncFields();
  auto at = NewLinear(false);
  residual.gamma.SetSize(0);
  residual.omega.SetSize(0);
  StateResidual(*at, residual.u, residual.zeta, nullptr,
                fluids_.empty() ? nullptr : &residual.gamma,
                spin_ ? &residual.omega : nullptr);
  residual.sea = ocean_ ? sea_residual_ : real_t{0};
}

real_t QuasiStaticSelfGravitatingProblem::Pair(const StateRows& a,
                                               const StateRows& b) const {
  MFEM_VERIFY(a.u.Size() == b.u.Size() && a.zeta.Size() == b.zeta.Size() &&
                  a.gamma.Size() == b.gamma.Size() &&
                  a.omega.Size() == b.omega.Size(),
              "Pair: rows of one problem.");
  auto sum = Dot(a.u, b.u) + Dot(a.zeta, b.zeta);
  // (The borders' rows are the same numbers on every rank.)
  if (a.gamma.Size() > 0) {
    sum += a.gamma * b.gamma;
  }
  if (a.omega.Size() > 0) {
    sum += a.omega * b.omega;
  }
  return sum + a.sea * b.sea;
}

bool QuasiStaticSelfGravitatingProblem::SolveTangent(const StateRows& load,
                                                     StateRows& solution) {
  const auto with_fluid = !fluids_.empty();
  const auto rate_rows = !spin_ ? 0 : free_centre_ ? 6 : 3;
  MFEM_VERIFY(load.u.Size() == fes_u_->GetTrueVSize() &&
                  load.zeta.Size() == fes_zeta_->GetTrueVSize() &&
                  load.gamma.Size() == (with_fluid ? gamma_.Size() : 0) &&
                  load.omega.Size() == rate_rows,
              "SolveTangent: a load of this problem's rows.");
  auto& at = Tangent();
  // As Solve() loads its linear problems, the load where minus the
  // residual goes.
  if (with_fluid) {
    at.SetProfileFluidBorderLoad(load.gamma);
  }
  if (spin_) {
    at.SetSpinBorderLoad(load.omega);
  }
  auto force = Vector(fes_u_->GetVSize());
  if (const auto* R = fes_u_->GetRestrictionMatrix()) {
    R->MultTranspose(load.u, force);
  } else {
    force = load.u;
  }
  at.ResetSolution();
  at.AssembleForce(time_);
  if (ocean_) {
    at.SetWaterBorderLoad(load.sea);
  }
  at.AddForce(force);
  at.AddPotentialForce(load.zeta);
  const auto solved = at.Solve();
  at.Displacement().GetTrueDofs(solution.u);
  at.Potential().GetTrueDofs(solution.zeta);
  solution.gamma.SetSize(0);
  if (with_fluid) {
    solution.gamma = at.ProfileFluidShifts();
  }
  solution.omega.SetSize(rate_rows);
  for (int k = 0; k < rate_rows; k++) {
    solution.omega(k) =
        k < 3 ? at.SpinChange()(k) : at.SpinCentreChange()(k - 3);
  }
  solution.sea = ocean_ ? at.UniformPotentialTerm() : real_t{0};

  // The tangent on the solution less the load: what the solve projected
  // out of the load is left there. The borders in the linear class's
  // order: the fluids', the rate's and the centre's, the water's.
  const auto borders = load.gamma.Size() + rate_rows + (ocean_ ? 1 : 0);
  auto x_border = Vector(borders), b_border = Vector(borders);
  auto next = 0;
  for (int k = 0; k < load.gamma.Size(); k++, next++) {
    x_border(next) = solution.gamma(k);
    b_border(next) = load.gamma(k);
  }
  for (int k = 0; k < rate_rows; k++, next++) {
    x_border(next) = solution.omega(k);
    b_border(next) = load.omega(k);
  }
  if (ocean_) {
    x_border(next) = solution.sea;
    b_border(next) = load.sea;
  }
  auto k_u = Vector(), k_zeta = Vector(), k_border = Vector();
  at.ApplyBorderedOperator(solution.u, solution.zeta, x_border, k_u, k_zeta,
                           k_border);
  k_u -= load.u;
  k_zeta -= load.zeta;
  k_border -= b_border;
  const auto size = std::sqrt(Dot(load.u, load.u) + Dot(load.zeta, load.zeta) +
                              b_border * b_border);
  tangent_defect_ = TangentDefect{};
  if (size > 0.0) {
    tangent_defect_.u = std::sqrt(Dot(k_u, k_u)) / size;
    tangent_defect_.zeta = std::sqrt(Dot(k_zeta, k_zeta)) / size;
    tangent_defect_.borders = k_border.Norml2() / size;
  }
  const auto compatible =
      tangent_defect_.zeta <= 1e-6 && tangent_defect_.borders <= 1e-6;
  if (solved && !compatible && Root(*fes_u_)) {
    std::cout << "QuasiStaticSelfGravitatingProblem::SolveTangent: the load "
                 "is not compatible with the tangent's null vectors (the "
                 "tangent on the solution is off the load by "
              << tangent_defect_.zeta << " of its size in the potential's "
              << "row and " << tangent_defect_.borders
              << " in the borders'): an objective must be invariant under "
                 "the rigid motions of the whole and, in two dimensions "
                 "with fluids, under a constant added to the potential and "
                 "the shifts.\n";
  }
  return solved && compatible;
}

real_t QuasiStaticSelfGravitatingProblem::SeaRise(Coefficient& density) {
  MFEM_VERIFY(ocean_, "SeaRise: SetOcean first.");
  EnsureReference();
  SyncFields();
  ProductCoefficient weighted(density, *ocean_rise_);
  return OceanIntegral(weighted);
}

void QuasiStaticSelfGravitatingProblem::SeaRiseDerivative(
    Coefficient& density, StateRows& derivative) {
  MFEM_VERIFY(ocean_, "SeaRiseDerivative: SetOcean first.");
  EnsureReference();
  SyncFields();
  // The rise is (the level's change - the potential's at the particle -
  // the applied potential's at its place) / g: the density over g on the
  // water's row, and minus it against each of the others' variations.
  RatioCoefficient over_gravity(density, *ocean_gravity_);
  ProductCoefficient minus(-1.0, over_gravity);
  derivative.sea = OceanIntegral(over_gravity);
  derivative.gamma.SetSize(gamma_.Size());
  derivative.gamma = 0.0;
  {
    // As the water's change is put on the potential's row.
    auto form = detail::MakeLinearForm(fes_zeta_body_.get());
    auto* integrator = new BoundaryLFIntegrator(minus);
    integrator->SetIntRule(ocean_rule_);
    form->AddBoundaryIntegrator(integrator, ocean_marker_);
    form->Assemble();
    Vector on_ball(fes_zeta_->GetVSize());
    ocean_injection_->Mult(*form, on_ball);
    ToTrue(*fes_zeta_, on_ball, derivative.zeta);
  }
  derivative.u.SetSize(fes_u_->GetTrueVSize());
  derivative.u = 0.0;
  if (applied_) {
    // The applied potential at the particle's place moves with the
    // displacement by its gradient there.
    const int dim = fes_u_->GetMesh()->SpaceDimension();
    SpatialPotentialGradientCoefficient gradient(dim, *applied_, map_.get(),
                                                 &minus);
    auto form = detail::MakeLinearForm(fes_u_);
    auto* integrator = new VectorBoundaryLFIntegrator(gradient);
    integrator->SetIntRule(ocean_rule_);
    form->AddBoundaryIntegrator(integrator, ocean_marker_);
    form->Assemble();
    ToTrue(*fes_u_, *form, derivative.u);
  }
  derivative.omega.SetSize(!spin_ ? 0 : free_centre_ ? 6 : 3);
  for (int k = 0; k < derivative.omega.Size(); k++) {
    // And with the rate and the centre, by its derivatives in them.
    const QuadraticSpatialPotential in_parameter =
        k < 3 ? spin_psi_->RateDerivative(k) : spin_psi_->CentreDerivative(k - 3);
    SpatialPotentialCoefficient at_place(in_parameter, map_.get());
    ProductCoefficient weighted(minus, at_place);
    derivative.omega(k) = OceanIntegral(weighted);
  }
}

void QuasiStaticSelfGravitatingProblem::LawKernel(
    const StateRows& adjoint, const std::function<void(real_t)>& move,
    real_t step, QuadratureFunction& kernel) {
  MFEM_VERIFY(adjoint.u.Size() == fes_u_->GetTrueVSize(),
              "LawKernel: rows of this problem's state.");
  EnsureReference();
  SyncFields();
  auto u = detail::MakeGridFunction(fes_u_);
  u->SetFromTrueDofs(adjoint.u);
  // (Nothing else of the residual has the law in it.)
  KernelOfTheLaw(*about_mesh_, *map_, law_base_, LawSpace(), *fes_u_, *u, move,
                 step, kernel, "LawKernel");
}

real_t QuasiStaticSelfGravitatingProblem::LawIntegral(
    const QuadratureFunction& kernel, Coefficient& change) {
  return IntegralAtPoints(LawSpace(), *fes_u_, kernel, change, "LawIntegral");
}

void QuasiStaticSelfGravitatingProblem::CheckRows(const StateRows& rows,
                                                  const char* where) const {
  MFEM_VERIFY(rows.u.Size() == fes_u_->GetTrueVSize() &&
                  rows.zeta.Size() == fes_zeta_->GetTrueVSize() &&
                  rows.gamma.Size() == (fluids_.empty() ? 0 : gamma_.Size()) &&
                  rows.omega.Size() == (!spin_ ? 0 : free_centre_ ? 6 : 3),
              where << ": rows of this problem's state.");
}

void QuasiStaticSelfGravitatingProblem::NoRows(StateRows& rows) const {
  rows.u.SetSize(fes_u_->GetTrueVSize());
  rows.u = 0.0;
  rows.zeta.SetSize(fes_zeta_->GetTrueVSize());
  rows.zeta = 0.0;
  rows.gamma.SetSize(fluids_.empty() ? 0 : gamma_.Size());
  rows.gamma = 0.0;
  rows.omega.SetSize(!spin_ ? 0 : free_centre_ ? 6 : 3);
  rows.omega = 0.0;
  rows.sea = 0.0;
}

void QuasiStaticSelfGravitatingProblem::ApplyTangent(const StateRows& x,
                                                     StateRows& y) {
  CheckRows(x, "ApplyTangent");
  auto& at = Tangent();
  // The borders in the linear class's order: the fluids', the rate's
  // and the centre's, the water's.
  const auto nf = x.gamma.Size(), nq = x.omega.Size();
  auto border = Vector(nf + nq + (ocean_ ? 1 : 0)), on_border = Vector();
  for (int k = 0; k < nf; k++) {
    border(k) = x.gamma(k);
  }
  for (int k = 0; k < nq; k++) {
    border(nf + k) = x.omega(k);
  }
  if (ocean_) {
    border(nf + nq) = x.sea;
  }
  at.ApplyBorderedOperator(x.u, x.zeta, border, y.u, y.zeta, on_border);
  y.gamma.SetSize(nf);
  for (int k = 0; k < nf; k++) {
    y.gamma(k) = on_border(k);
  }
  y.omega.SetSize(nq);
  for (int k = 0; k < nq; k++) {
    y.omega(k) = on_border(nf + k);
  }
  y.sea = ocean_ ? on_border(nf + nq) : real_t{0};
}

void QuasiStaticSelfGravitatingProblem::EnsureParts() {
  if (!part_fes_zeta_body_) {
    // The potential's space on the body's mesh and on the complement's.
    const auto shadow = [&](Mesh* mesh) {
#ifdef MFEM_USE_MPI
      if (auto* pzeta = dynamic_cast<ParFiniteElementSpace*>(fes_zeta_)) {
        auto* sub = dynamic_cast<ParSubMesh*>(mesh);
        MFEM_VERIFY(sub, "The body's mesh and the complement's are "
                         "ParSubMeshes of the ball's.");
        return std::unique_ptr<FiniteElementSpace>(
            SubMeshDofInjection::MakeShadowSpace(*pzeta, *sub));
      }
#endif
      auto* sub = dynamic_cast<SubMesh*>(mesh);
      MFEM_VERIFY(sub, "The body's mesh and the complement's are SubMeshes "
                       "of the ball's.");
      return SubMeshDofInjection::MakeShadowSpace(*fes_zeta_, *sub);
    };
    part_fes_zeta_body_ = shadow(fes_u_->GetMesh());
    part_fes_zeta_complement_ = shadow(fes_buffer_->GetMesh());
    part_inject_body_ = std::make_unique<SubMeshDofInjection>(
        *part_fes_zeta_body_, *fes_zeta_);
    part_inject_complement_ = std::make_unique<SubMeshDofInjection>(
        *part_fes_zeta_complement_, *fes_zeta_);
  }
}

void QuasiStaticSelfGravitatingProblem::PotentialOnParts(
    const GridFunction& on_ball, GridFunction& on_body,
    GridFunction& on_complement) {
  EnsureParts();
  part_inject_body_->MultTranspose(on_ball, on_body);
  part_inject_complement_->MultTranspose(on_ball, on_complement);
}

void QuasiStaticSelfGravitatingProblem::Spread(const StateRows& rows,
                                               RowsOnMeshes& fields) {
  fields.u = detail::MakeGridFunction(fes_u_);
  fields.u_complement = detail::MakeGridFunction(fes_buffer_);
  fields.u_ball = detail::MakeGridFunction(fes_ball_.get());
  fields.u->SetFromTrueDofs(rows.u);
  *fields.u_ball = 0.0;
  // (As SyncFields() spreads the state's displacement.)
#ifdef MFEM_USE_MPI
  if (pextension_) {
    auto& u = static_cast<ParGridFunction&>(*fields.u);
    auto& complement = static_cast<ParGridFunction&>(*fields.u_complement);
    auto& ball = static_cast<ParGridFunction&>(*fields.u_ball);
    auto continued = Vector(pextension_->Height());
    pextension_->Mult(rows.u, continued);
    complement.SetFromTrueDofs(continued);
    ParSubMesh::Transfer(complement, ball);
    ParSubMesh::Transfer(u, ball);
  } else
#endif
  {
    extension_->Mult(*fields.u, *fields.u_complement);
    SubMesh::Transfer(*fields.u_complement, *fields.u_ball);
    SubMesh::Transfer(*fields.u, *fields.u_ball);
  }
  fields.zeta = detail::MakeGridFunction(fes_zeta_);
  fields.zeta->SetFromTrueDofs(rows.zeta);
  EnsureParts();
  fields.zeta_body = detail::MakeGridFunction(part_fes_zeta_body_.get());
  fields.zeta_complement =
      detail::MakeGridFunction(part_fes_zeta_complement_.get());
  PotentialOnParts(*fields.zeta, *fields.zeta_body, *fields.zeta_complement);
}

void QuasiStaticSelfGravitatingProblem::GravityVariation(
    const RowsOnMeshes* const* directions, int n, StateRows& out) {
  MFEM_VERIFY(n == 1 || n == 2, "GravityVariation: one direction or two.");
  const auto dim = fes_u_->GetMesh()->SpaceDimension();
  const auto four_pi_G = 4.0 * std::numbers::pi_v<real_t> * G_;
  // The state's potential on the parts.
  EnsureParts();
  auto zeta_body = detail::MakeGridFunction(part_fes_zeta_body_.get());
  auto zeta_complement =
      detail::MakeGridFunction(part_fes_zeta_complement_.get());
  PotentialOnParts(*zeta_, *zeta_body, *zeta_complement);
  GravityOnMesh ball, body, complement;
  ball.n = body.n = complement.n = n;
  ball.zeta = zeta_.get();
  body.zeta = zeta_body.get();
  complement.zeta = zeta_complement.get();
  for (auto i = 0; i < n; i++) {
    ball.u[i] = directions[i]->u_ball.get();
    ball.potential[i] = directions[i]->zeta.get();
    body.u[i] = directions[i]->u.get();
    body.potential[i] = directions[i]->zeta_body.get();
    complement.u[i] = directions[i]->u_complement.get();
    complement.potential[i] = directions[i]->zeta_complement.get();
  }
  // The potential's row, on the ball.
  {
    GravityPotentialRowCoefficient row(dim, *map_, ball, four_pi_G);
    auto form = detail::MakeLinearForm(fes_zeta_);
    form->AddDomainIntegrator(new DomainLFGradIntegrator(row, rule_));
    form->Assemble();
    auto on_true = Vector();
    ToTrue(*fes_zeta_, *form, on_true);
    out.zeta += on_true;
  }
  // The displacement's row: on the body, and on the complement through
  // the continuation.
  {
    GravityDisplacementRowCoefficient row(dim, *map_, body, four_pi_G);
    auto on_dofs = Vector(), on_true = Vector();
    OnGradientForm(*fes_u_, row, rule_, on_dofs);
    ToTrue(*fes_u_, on_dofs, on_true);
    out.u += on_true;
  }
  {
    GravityDisplacementRowCoefficient row(dim, *map_, complement, four_pi_G);
    auto on_dofs = Vector(), on_true = Vector();
    OnGradientForm(*fes_buffer_, row, rule_, on_dofs);
    ToTrue(*fes_buffer_, on_dofs, on_true);
    auto on_body = Vector(fes_u_->GetTrueVSize());
#ifdef MFEM_USE_MPI
    if (pextension_) {
      pextension_->MultTranspose(on_true, on_body);
    } else
#endif
    {
      extension_->MultTranspose(on_true, on_body);
    }
    out.u += on_body;
  }
}

bool QuasiStaticSelfGravitatingProblem::ThirdVariationIsWhole() const {
  return FluidsHaveThirdVariation();
}

bool QuasiStaticSelfGravitatingProblem::FluidsHaveThirdVariation() const {
  for (const auto& region : fluid_stratified_) {
    if (region.profile) {
      return false;
    }
  }
  return true;
}

void QuasiStaticSelfGravitatingProblem::FluidVariation(
    const StateRows* const* rows, const RowsOnMeshes* const* directions, int n,
    StateRows& out) {
  const auto dim = fes_u_->GetMesh()->SpaceDimension();
  const auto regions = static_cast<int>(fluids_.size());
  auto* ball = fes_zeta_->GetMesh();
  auto on_complement = detail::MakeLinearForm(fes_buffer_);
  auto on_ball = detail::MakeLinearForm(fes_zeta_);
  std::vector<std::unique_ptr<FluidOnPotentialCoefficient>> scalars;
  std::vector<std::unique_ptr<VectorCoefficient>> vectors;
  std::vector<std::unique_ptr<MatrixCoefficient>> matrices;
  // With the rate and the centre as unknowns: the directions' changes
  // of them, and their rows' sums.
  Vector rate[2], centre[2];
  real_t six[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  if (spin_) {
    for (auto i = 0; i < n; i++) {
      rate[i].SetSize(3);
      centre[i].SetSize(3);
      centre[i] = 0.0;
      for (auto c = 0; c < rows[i]->omega.Size(); c++) {
        (c < 3 ? rate[i](c) : centre[i](c - 3)) = rows[i]->omega(c);
      }
    }
  }
  for (auto k = 0; k < regions; k++) {
    const auto off = fluid_offsets_[k];
    FluidOnMesh in_complement, in_ball;
    in_complement.n = in_ball.n = n;
    if (spin_) {
      in_complement.spin = spin_psi_.get();
      for (auto i = 0; i < n; i++) {
        in_complement.rate[i] = &rate[i];
        in_complement.centre[i] = &centre[i];
      }
    }
    in_complement.state.profile = fluids_[k].profile;
    in_complement.state.potential = zeta_complement_.get();
    in_complement.state.gamma = &gamma_[off];
    in_complement.state.map = map_.get();
    in_complement.state.attributes = &fluid_complement_markers_[k];
    in_complement.state.applied = applied_;
    for (auto i = 0; i < n; i++) {
      in_complement.u[i] = directions[i]->u_complement.get();
      in_complement.potential[i] = directions[i]->zeta_complement.get();
      in_complement.shift[i] = rows[i]->gamma(off);
    }
    in_ball = in_complement;
    in_ball.state.potential = zeta_.get();
    in_ball.state.attributes = &fluid_ball_markers_[k];
    for (auto i = 0; i < n; i++) {
      in_ball.u[i] = directions[i]->u_ball.get();
      in_ball.potential[i] = directions[i]->zeta.get();
    }
    // The displacement's row, on the continued displacement.
    matrices.push_back(
        std::make_unique<FluidOnGradientCoefficient>(dim, in_complement));
    on_complement->AddDomainIntegrator(
        new DomainLFDeformationGradientIntegrator(*matrices.back(), rule_),
        fluid_complement_markers_[k]);
    if (applied_) {
      vectors.push_back(
          std::make_unique<FluidOnValueCoefficient>(dim, in_complement));
      auto* force = new VectorDomainLFIntegrator(*vectors.back());
      force->SetIntRule(rule_);
      on_complement->AddDomainIntegrator(force, fluid_complement_markers_[k]);
    }
    // The potential's row; and the shift's, minus the same integrated.
    scalars.push_back(std::make_unique<FluidOnPotentialCoefficient>(in_ball));
    auto* source = new DomainLFIntegrator(*scalars.back());
    source->SetIntRule(rule_);
    on_ball->AddDomainIntegrator(source, fluid_ball_markers_[k]);
    auto sum = real_t{0};
    for (auto e = 0; e < ball->GetNE(); e++) {
      if (!fluid_ball_markers_[k][ball->GetAttribute(e) - 1]) {
        continue;
      }
      auto* T = ball->GetElementTransformation(e);
      for (auto q = 0; q < rule_->GetNPoints(); q++) {
        const auto& ip = rule_->IntPoint(q);
        T->SetIntPoint(&ip);
        const auto value = scalars.back()->Eval(*T, ip);
        T->SetIntPoint(&ip);
        const auto w = ip.weight * T->Weight();
        sum += w * value;
        if (spin_) {
          scalars.back()->AddOnParameters(w, six);
        }
      }
    }
#ifdef MFEM_USE_MPI
    if (auto* pfes = dynamic_cast<ParFiniteElementSpace*>(fes_zeta_)) {
      MPI_Allreduce(MPI_IN_PLACE, &sum, 1, MPITypeMap<real_t>::mpi_type,
                    MPI_SUM, pfes->GetComm());
    }
#endif
    out.gamma(off) -= sum;
  }
  if (spin_) {
#ifdef MFEM_USE_MPI
    if (auto* pfes = dynamic_cast<ParFiniteElementSpace*>(fes_zeta_)) {
      MPI_Allreduce(MPI_IN_PLACE, six, 6, MPITypeMap<real_t>::mpi_type, MPI_SUM,
                    pfes->GetComm());
    }
#endif
    for (auto c = 0; c < out.omega.Size(); c++) {
      out.omega(c) += six[c];
    }
  }
  on_complement->Assemble();
  on_ball->Assemble();
  auto on_true = Vector(), on_body = Vector(fes_u_->GetTrueVSize());
  ToTrue(*fes_buffer_, *on_complement, on_true);
#ifdef MFEM_USE_MPI
  if (pextension_) {
    pextension_->MultTranspose(on_true, on_body);
  } else
#endif
  {
    extension_->MultTranspose(on_true, on_body);
  }
  out.u += on_body;
  ToTrue(*fes_zeta_, *on_ball, on_true);
  out.zeta += on_true;
}

void QuasiStaticSelfGravitatingProblem::AppliedVariation(
    const StateRows* const* rows, const RowsOnMeshes* const* directions, int n,
    StateRows& out) {
  const auto dim = fes_u_->GetMesh()->SpaceDimension();
  const GridFunction* u[2] = {directions[0]->u.get(),
                              n == 2 ? directions[1]->u.get() : nullptr};
  Vector rate[2], centre[2];
  const Vector* rates[2] = {nullptr, nullptr};
  const Vector* centres[2] = {nullptr, nullptr};
  if (spin_) {
    for (auto i = 0; i < n; i++) {
      rate[i].SetSize(3);
      centre[i].SetSize(3);
      centre[i] = 0.0;
      for (auto c = 0; c < rows[i]->omega.Size(); c++) {
        (c < 3 ? rate[i](c) : centre[i](c - 3)) = rows[i]->omega(c);
      }
      rates[i] = &rate[i];
      centres[i] = &centre[i];
    }
  }
  auto* mesh = fes_u_->GetMesh();
  AppliedVariationCoefficient body(dim, *applied_, spin_psi_.get(), map_.get(),
                                   *rho_, u, rates, centres, n);
  auto form = detail::MakeLinearForm(fes_u_);
  auto* weight = new VectorDomainLFIntegrator(body);
  weight->SetIntRule(rule_);
  form->AddDomainIntegrator(weight);
  auto surface = std::unique_ptr<AppliedVariationCoefficient>();
  if (sigma_) {
    surface = std::make_unique<AppliedVariationCoefficient>(
        dim, *applied_, spin_psi_.get(), map_.get(), *sigma_, u, rates, centres,
        n);
    auto* pull = new VectorBoundaryLFIntegrator(*surface);
    pull->SetIntRule(surface_rule_);
    form->AddBoundaryIntegrator(pull, surface_marker_);
  }
  form->Assemble();
  auto on_true = Vector();
  ToTrue(*fes_u_, *form, on_true);
  out.u += on_true;
  if (!spin_) {
    return;
  }
  // The rate's rows and the centre's: the same against the jets'
  // gradients in them, integrated.
  real_t six[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  auto at = Vector();
  for (auto e = 0; e < mesh->GetNE(); e++) {
    auto* T = mesh->GetElementTransformation(e);
    for (auto q = 0; q < rule_->GetNPoints(); q++) {
      const auto& ip = rule_->IntPoint(q);
      T->SetIntPoint(&ip);
      body.Eval(at, *T, ip);
      T->SetIntPoint(&ip);
      body.AddOnParameters(ip.weight * T->Weight(), six);
    }
  }
  if (sigma_) {
    for (auto be = 0; be < mesh->GetNBE(); be++) {
      if (!surface_marker_[mesh->GetBdrAttribute(be) - 1]) {
        continue;
      }
      auto* T = mesh->GetBdrElementTransformation(be);
      for (auto q = 0; q < surface_rule_->GetNPoints(); q++) {
        const auto& ip = surface_rule_->IntPoint(q);
        T->SetIntPoint(&ip);
        surface->Eval(at, *T, ip);
        T->SetIntPoint(&ip);
        surface->AddOnParameters(ip.weight * T->Weight(), six);
      }
    }
  }
#ifdef MFEM_USE_MPI
  if (auto* pfes = dynamic_cast<ParFiniteElementSpace*>(fes_u_)) {
    MPI_Allreduce(MPI_IN_PLACE, six, 6, MPITypeMap<real_t>::mpi_type, MPI_SUM,
                  pfes->GetComm());
  }
#endif
  for (auto c = 0; c < out.omega.Size(); c++) {
    out.omega(c) += six[c];
  }
}

void QuasiStaticSelfGravitatingProblem::OceanVariation(
    const StateRows* const* rows, const RowsOnMeshes* const* directions, int n,
    StateRows& out) {
  const auto dim = fes_u_->GetMesh()->SpaceDimension();
  auto* mesh = fes_u_->GetMesh();
  Vector rate[2], centre[2];
  OceanOnSurface fields;
  fields.n = n;
  fields.change = ocean_change_.get();
  fields.weight = ocean_weight_.get();
  fields.reference_column = ocean_reference_column_.get();
  fields.applied = applied_;
  fields.spin = spin_ ? spin_psi_.get() : nullptr;
  fields.map = map_.get();
  for (auto i = 0; i < n; i++) {
    fields.u[i] = directions[i]->u.get();
    fields.potential[i] = directions[i]->zeta_body.get();
    fields.sea[i] = rows[i]->sea;
    if (spin_) {
      rate[i].SetSize(3);
      centre[i].SetSize(3);
      centre[i] = 0.0;
      for (auto c = 0; c < rows[i]->omega.Size(); c++) {
        (c < 3 ? rate[i](c) : centre[i](c - 3)) = rows[i]->omega(c);
      }
      fields.rate[i] = &rate[i];
      fields.centre[i] = &centre[i];
    }
  }
  // The potential's row: on the body's mesh, where the surface is a
  // boundary, and from there to the ball's.
  OceanOnPotentialCoefficient on_potential(fields);
  {
    auto form = detail::MakeLinearForm(part_fes_zeta_body_.get());
    auto* integrator = new BoundaryLFIntegrator(on_potential);
    integrator->SetIntRule(ocean_rule_);
    form->AddBoundaryIntegrator(integrator, ocean_marker_);
    form->Assemble();
    auto on_ball = Vector(fes_zeta_->GetVSize()), on_true = Vector();
    part_inject_body_->Mult(*form, on_ball);
    ToTrue(*fes_zeta_, on_ball, on_true);
    out.zeta += on_true;
  }
  // The displacement's row, with an applied potential.
  if (applied_) {
    OceanOnValueCoefficient on_value(dim, fields);
    auto form = detail::MakeLinearForm(fes_u_);
    auto* integrator = new VectorBoundaryLFIntegrator(on_value);
    integrator->SetIntRule(ocean_rule_);
    form->AddBoundaryIntegrator(integrator, ocean_marker_);
    form->Assemble();
    auto on_true = Vector();
    ToTrue(*fes_u_, *form, on_true);
    out.u += on_true;
  }
  // The sea's row, and the rate's and the centre's.
  real_t sums[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  for (auto be = 0; be < mesh->GetNBE(); be++) {
    if (!ocean_marker_[mesh->GetBdrAttribute(be) - 1]) {
      continue;
    }
    auto* T = mesh->GetBdrElementTransformation(be);
    for (auto q = 0; q < ocean_rule_->GetNPoints(); q++) {
      const auto& ip = ocean_rule_->IntPoint(q);
      T->SetIntPoint(&ip);
      const auto on_sea = -on_potential.Eval(*T, ip);
      T->SetIntPoint(&ip);
      const auto w = ip.weight * T->Weight();
      sums[6] += w * on_sea;
      if (spin_) {
        on_potential.At().AddOnParameters(w, sums);
      }
    }
  }
#ifdef MFEM_USE_MPI
  if (auto* pfes = dynamic_cast<ParFiniteElementSpace*>(fes_zeta_)) {
    MPI_Allreduce(MPI_IN_PLACE, sums, 7, MPITypeMap<real_t>::mpi_type, MPI_SUM,
                  pfes->GetComm());
  }
#endif
  out.sea += sums[6];
  for (auto c = 0; c < out.omega.Size(); c++) {
    out.omega(c) += sums[c];
  }
}

// The rate's own terms, h |Omega| - M (c . Omega)^2 / 2 (what the
// reference leaves is linear and has no part here), along one direction
// or two, on the rate's rows and the centre's. With s = c . Omega and
// its variations s_i = dc_i . Omega + c . dOmega_i,
// s_ij = dc_i . dOmega_j + dc_j . dOmega_i:
//   one:  h (dOmega - n (n . dOmega)) / |Omega| - M (s_i c + s dc_i),
//         -M (s_i Omega + s dOmega_i);
//   two:  -h [(a . b) n + (n . a) b + (n . b) a - 3 (n . a)(n . b) n]
//         / |Omega|^2 - M (s_ij c + s_i dc_j + s_j dc_i),
//         -M (s_ij Omega + s_i dOmega_j + s_j dOmega_i),
// n the rate's direction and a, b the two changes of the rate.
void QuasiStaticSelfGravitatingProblem::SpinVariation(
    const StateRows* const* rows, int n, StateRows& out) {
  Vector rate[2], centre[2];
  for (auto i = 0; i < n; i++) {
    rate[i].SetSize(3);
    centre[i].SetSize(3);
    centre[i] = 0.0;
    for (auto c = 0; c < rows[i]->omega.Size(); c++) {
      (c < 3 ? rate[i](c) : centre[i](c - 3)) = rows[i]->omega(c);
    }
  }
  const auto size = Omega_.Norml2();
  auto along = Vector(Omega_);
  along /= size;
  const auto s = centre_ * Omega_;
  real_t s1[2] = {0.0, 0.0};
  for (auto i = 0; i < n; i++) {
    s1[i] = centre[i] * Omega_ + centre_ * rate[i];
  }
  auto on_rate = Vector(3), on_centre = Vector(3);
  on_rate = 0.0;
  on_centre = 0.0;
  if (n == 1) {
    on_rate.Add(spin_h_ / size, rate[0]);
    on_rate.Add(-spin_h_ / size * (along * rate[0]), along);
    on_rate.Add(-spin_mass_ * s1[0], centre_);
    on_rate.Add(-spin_mass_ * s, centre[0]);
    on_centre.Add(-spin_mass_ * s1[0], Omega_);
    on_centre.Add(-spin_mass_ * s, rate[0]);
  } else {
    const auto na = along * rate[0], nb = along * rate[1];
    const auto scale = -spin_h_ / (size * size);
    on_rate.Add(scale * (rate[0] * rate[1] - 3.0 * na * nb), along);
    on_rate.Add(scale * na, rate[1]);
    on_rate.Add(scale * nb, rate[0]);
    const auto s2 = centre[0] * rate[1] + centre[1] * rate[0];
    on_rate.Add(-spin_mass_ * s2, centre_);
    on_rate.Add(-spin_mass_ * s1[0], centre[1]);
    on_rate.Add(-spin_mass_ * s1[1], centre[0]);
    on_centre.Add(-spin_mass_ * s2, Omega_);
    on_centre.Add(-spin_mass_ * s1[0], rate[1]);
    on_centre.Add(-spin_mass_ * s1[1], rate[0]);
  }
  for (auto c = 0; c < out.omega.Size(); c++) {
    out.omega(c) += c < 3 ? on_rate(c) : on_centre(c - 3);
  }
}

void QuasiStaticSelfGravitatingProblem::ElasticVariation(
    const StateRows& on, const StateRows* direction, bool law_by_differences,
    Vector& out) {
  auto a = detail::MakeGridFunction(fes_u_);
  a->SetFromTrueDofs(on.u);
  auto b = std::unique_ptr<GridFunction>();
  if (direction) {
    b = detail::MakeGridFunction(fes_u_);
    b->SetFromTrueDofs(direction->u);
  }
  StressVariationCoefficient variation(*about_mesh_, *map_, *a, b.get(),
                                       law_by_differences);
  auto on_dofs = Vector();
  OnGradientForm(*fes_u_, variation, rule_, on_dofs);
  ToTrue(*fes_u_, on_dofs, out);
}

real_t QuasiStaticSelfGravitatingProblem::StepAlong(const StateRows& direction,
                                                    real_t step) {
  MFEM_VERIFY(step > 0.0, "TangentDerivative: a positive step.");
  // Each row's greatest value against the state's scale in that row: the
  // body's size, the reference potential's greatest value, the rate.
  const auto size = SizeOfMesh(*fes_u_->GetMesh());
  auto potential = Greatest(*fes_zeta_, *zeta0_);
  if (!(potential > 0.0)) {
    potential = 1.0;
  }
  auto ratio = std::max(Greatest(*fes_u_, direction.u) / size,
                        Greatest(*fes_zeta_, direction.zeta) / potential);
  if (direction.gamma.Size() > 0) {
    ratio = std::max(ratio, direction.gamma.Normlinf() / potential);
  }
  for (int k = 0; k < direction.omega.Size(); k++) {
    const auto scale = k < 3 ? Omega_.Norml2() : size;
    ratio = std::max(ratio, std::abs(direction.omega(k)) / scale);
  }
  ratio = std::max(ratio, std::abs(direction.sea) / potential);
  return ratio > 0.0 ? step / ratio : real_t{0};
}

void QuasiStaticSelfGravitatingProblem::TangentDerivative(
    const StateRows& direction, const StateRows& on, StateRows& out,
    const ThirdVariationOptions& options) {
  CheckRows(direction, "TangentDerivative");
  CheckRows(on, "TangentDerivative");
  EnsureReference();
  SyncFields();
  const auto exact = options.method == ThirdVariationOptions::Method::Exact;
  // With the exact route: the fields the rows are, on the meshes; and
  // whether any term is left to the differences.
  auto on_meshes = RowsOnMeshes(), direction_on_meshes = RowsOnMeshes();
  if (exact) {
    Spread(on, on_meshes);
    Spread(direction, direction_on_meshes);
  }
  const auto differenced = !exact || !ThirdVariationIsWhole();
  const auto h = StepAlong(direction, options.step);
  NoRows(out);
  if (!(h > 0.0)) {
    return;
  }
  if (differenced) {
    // The tangent on the rows at the state moved either way; with the
    // exact route, less the parts of it that are then put in exactly.
    auto kept = StateRows(), moved = StateRows(), minus = StateRows();
    GetState(kept);
    const auto at = [&](real_t distance, StateRows& rows) {
      moved = kept;
      moved.u.Add(distance, direction.u);
      moved.zeta.Add(distance, direction.zeta);
      if (moved.gamma.Size() > 0) {
        moved.gamma.Add(distance, direction.gamma);
      }
      if (moved.omega.Size() > 0) {
        moved.omega.Add(distance, direction.omega);
      }
      moved.sea += distance * direction.sea;
      SetState(moved);
      ApplyTangent(on, rows);
      if (exact) {
        auto own = StateRows();
        NoRows(own);
        ElasticVariation(on, nullptr, false, own.u);
        const RowsOnMeshes* one[1] = {&on_meshes};
        const StateRows* one_rows[1] = {&on};
        GravityVariation(one, 1, own);
        if (FluidsHaveThirdVariation()) {
          if (!fluids_.empty()) {
            FluidVariation(one_rows, one, 1, own);
          }
          if (applied_) {
            AppliedVariation(one_rows, one, 1, own);
          }
          if (spin_) {
            SpinVariation(one_rows, 1, own);
          }
          if (ocean_) {
            OceanVariation(one_rows, one, 1, own);
          }
        }
        rows.sea -= own.sea;
        rows.u -= own.u;
        rows.zeta -= own.zeta;
        if (rows.gamma.Size() > 0) {
          rows.gamma -= own.gamma;
        }
        if (rows.omega.Size() > 0) {
          rows.omega -= own.omega;
        }
      }
    };
    const auto combine = [](real_t a, StateRows& rows, real_t b,
                            const StateRows& other) {
      for (auto [row, with] :
           {std::pair<Vector*, const Vector*>{&rows.u, &other.u},
            {&rows.zeta, &other.zeta},
            {&rows.gamma, &other.gamma},
            {&rows.omega, &other.omega}}) {
        if (row->Size() > 0) {
          *row *= a;
          row->Add(b, *with);
        }
      }
      rows.sea = a * rows.sea + b * other.sea;
    };
    const auto central = [&](real_t distance, StateRows& slope) {
      at(distance, slope);
      at(-distance, minus);
      combine(0.5 / distance, slope, -0.5 / distance, minus);
    };
    central(h, out);
    if (options.extrapolate) {
      auto half = StateRows();
      central(0.5 * h, half);
      combine(-1.0 / 3.0, out, 4.0 / 3.0, half);
    }
    SetState(kept);
  }
  if (exact) {
    auto elastic = Vector();
    ElasticVariation(on, &direction, options.law_by_differences, elastic);
    out.u += elastic;
    const RowsOnMeshes* two[2] = {&on_meshes, &direction_on_meshes};
    const StateRows* two_rows[2] = {&on, &direction};
    GravityVariation(two, 2, out);
    if (FluidsHaveThirdVariation()) {
      if (!fluids_.empty()) {
        FluidVariation(two_rows, two, 2, out);
      }
      if (applied_) {
        AppliedVariation(two_rows, two, 2, out);
      }
      if (spin_) {
        SpinVariation(two_rows, 2, out);
      }
      if (ocean_) {
        OceanVariation(two_rows, two, 2, out);
      }
    }
  }
}

void QuasiStaticSelfGravitatingProblem::LawKernelDerivative(
    const StateRows& adjoint, const StateRows& direction,
    const std::function<void(real_t)>& move, real_t step,
    QuadratureFunction& kernel) {
  CheckRows(adjoint, "LawKernelDerivative");
  CheckRows(direction, "LawKernelDerivative");
  MFEM_VERIFY(step > 0.0, "LawKernelDerivative: a positive step.");
  EnsureReference();
  SyncFields();
  auto u = detail::MakeGridFunction(fes_u_), d = detail::MakeGridFunction(fes_u_);
  u->SetFromTrueDofs(adjoint.u);
  d->SetFromTrueDofs(direction.u);
  StressVariationCoefficient first(*about_mesh_, *map_, *d);
  SlopeInCoefficient slope(first, move, step);
  MinusOnGradientAtPoints(LawSpace(), *fes_u_, slope, *u, kernel);
}

void QuasiStaticSelfGravitatingProblem::LawKernelCurvature(
    const StateRows& adjoint, const std::function<void(real_t)>& move,
    real_t step, QuadratureFunction& kernel) {
  CheckRows(adjoint, "LawKernelCurvature");
  MFEM_VERIFY(step > 0.0, "LawKernelCurvature: a positive step.");
  EnsureReference();
  SyncFields();
  auto u = detail::MakeGridFunction(fes_u_);
  u->SetFromTrueDofs(adjoint.u);
  FirstPiolaKirchhoffStressCoefficient stress(*about_mesh_, *map_, law_base_);
  SlopeInCoefficient second(stress, move, step, 2);
  MinusOnGradientAtPoints(LawSpace(), *fes_u_, second, *u, kernel);
}

void QuasiStaticSelfGravitatingProblem::LawLoad(
    const std::function<void(real_t)>& move, real_t step, Coefficient& change,
    StateRows& out) {
  MFEM_VERIFY(step > 0.0, "LawLoad: a positive step.");
  EnsureReference();
  SyncFields();
  NoRows(out);
  FirstPiolaKirchhoffStressCoefficient stress(*about_mesh_, *map_, law_base_);
  SlopeInCoefficient slope(stress, move, step, 1, &change);
  auto on_dofs = Vector();
  OnGradientForm(*fes_u_, slope, rule_, on_dofs);
  ToTrue(*fes_u_, on_dofs, out.u);
}

void QuasiStaticSelfGravitatingProblem::LawTangentLoad(
    const StateRows& on, const std::function<void(real_t)>& move, real_t step,
    Coefficient& change, StateRows& out) {
  CheckRows(on, "LawTangentLoad");
  MFEM_VERIFY(step > 0.0, "LawTangentLoad: a positive step.");
  EnsureReference();
  SyncFields();
  NoRows(out);
  auto field = detail::MakeGridFunction(fes_u_);
  field->SetFromTrueDofs(on.u);
  StressVariationCoefficient first(*about_mesh_, *map_, *field);
  SlopeInCoefficient slope(first, move, step, 1, &change);
  auto on_dofs = Vector();
  OnGradientForm(*fes_u_, slope, rule_, on_dofs);
  ToTrue(*fes_u_, on_dofs, out.u);
}

real_t QuasiStaticSelfGravitatingProblem::SurfaceIntegral(Coefficient& density) {
  MFEM_VERIFY(ocean_, "SurfaceIntegral: SetOcean first.");
  EnsureReference();
  SyncFields();
  return OceanIntegral(density);
}

std::unique_ptr<Coefficient> QuasiStaticSelfGravitatingProblem::IceKernel(
    const StateRows& adjoint) {
  MFEM_VERIFY(ocean_, "IceKernel: SetOcean first.");
  MFEM_VERIFY(adjoint.u.Size() == fes_u_->GetTrueVSize() &&
                  adjoint.zeta.Size() == fes_zeta_->GetTrueVSize() &&
                  adjoint.omega.Size() == (!spin_ ? 0 : free_centre_ ? 6 : 3),
              "IceKernel: rows of this problem's state.");
  EnsureReference();
  SyncFields();
  auto u = detail::MakeGridFunction(fes_u_);
  u->SetFromTrueDofs(adjoint.u);
  auto on_ball = detail::MakeGridFunction(fes_zeta_);
  on_ball->SetFromTrueDofs(adjoint.zeta);
  auto on_body = detail::MakeGridFunction(fes_zeta_body_.get());
  ocean_injection_->MultTranspose(*on_ball, *on_body);
  // Where the ice is aground: floating ice has no part in the problem,
  // its column being the water's of the whole depth.
  return std::make_unique<LevelVariationCoefficient>(
      std::move(u), std::move(on_body), adjoint.omega, adjoint.sea, applied_,
      spin_ ? spin_psi_.get() : nullptr, map_.get(),
      std::make_unique<ComplementCoefficient>(*ocean_function_));
}

void QuasiStaticSelfGravitatingProblem::IceRows(Coefficient& change,
                                                const StateRows* on,
                                                StateRows& out) {
  MFEM_VERIFY(ocean_, "IceLoad, IceTangentLoad: SetOcean first.");
  EnsureReference();
  SyncFields();
  // The ice aground as a mass on the surface: the change where the
  // ocean's function is nothing.
  ComplementCoefficient aground(*ocean_function_);
  ProductCoefficient mass(aground, change);
  SurfaceMassRows(mass, on, out);
}

void QuasiStaticSelfGravitatingProblem::SeaRiseSecondDerivative(
    Coefficient& density, const StateRows& direction, StateRows& out) {
  MFEM_VERIFY(ocean_, "SeaRiseSecondDerivative: SetOcean first.");
  CheckRows(direction, "SeaRiseSecondDerivative");
  EnsureReference();
  SyncFields();
  // The rise has the applied potential at the particle's place in it,
  // over minus gravity: as a mass of minus the density over gravity in
  // that potential, differentiated along the direction.
  RatioCoefficient over_gravity(density, *ocean_gravity_);
  ProductCoefficient minus(-1.0, over_gravity);
  SurfaceMassRows(minus, &direction, out);
}

// A mass on the ocean's surface: its rows in the residual (the
// potential's, taken from the water in the sea's, and its weight in an
// applied potential at its place in the displacement's and the rate's),
// or with rows the derivative along them of that weight.
void QuasiStaticSelfGravitatingProblem::SurfaceMassRows(Coefficient& mass,
                                                        const StateRows* on,
                                                        StateRows& out) {
  EnsureParts();
  NoRows(out);
  const auto dim = fes_u_->GetMesh()->SpaceDimension();
  auto* mesh = fes_u_->GetMesh();
  if (!on) {
    // In the potential's row and, taken from the water, in the sea's.
    auto form = detail::MakeLinearForm(part_fes_zeta_body_.get());
    auto* integrator = new BoundaryLFIntegrator(mass);
    integrator->SetIntRule(ocean_rule_);
    form->AddBoundaryIntegrator(integrator, ocean_marker_);
    form->Assemble();
    auto on_ball = Vector(fes_zeta_->GetVSize());
    part_inject_body_->Mult(*form, on_ball);
    ToTrue(*fes_zeta_, on_ball, out.zeta);
    out.sea = -OceanIntegral(mass);
  }
  if (!applied_) {
    return;
  }
  // Its weight in the applied potential at its place, or that weight's
  // derivative along rows.
  auto fields = RowsOnMeshes();
  Vector rate, centre;
  const GridFunction* u[1] = {nullptr};
  const Vector* rates[1] = {nullptr};
  const Vector* centres[1] = {nullptr};
  if (on) {
    Spread(*on, fields);
    u[0] = fields.u.get();
    if (spin_) {
      rate.SetSize(3);
      centre.SetSize(3);
      centre = 0.0;
      for (auto c = 0; c < on->omega.Size(); c++) {
        (c < 3 ? rate(c) : centre(c - 3)) = on->omega(c);
      }
      rates[0] = &rate;
      centres[0] = &centre;
    }
  }
  AppliedVariationCoefficient weight(dim, *applied_,
                                     spin_ ? spin_psi_.get() : nullptr,
                                     map_.get(), mass, u, rates, centres,
                                     on ? 1 : 0);
  auto form = detail::MakeLinearForm(fes_u_);
  auto* pull = new VectorBoundaryLFIntegrator(weight);
  pull->SetIntRule(ocean_rule_);
  form->AddBoundaryIntegrator(pull, ocean_marker_);
  form->Assemble();
  ToTrue(*fes_u_, *form, out.u);
  if (!spin_) {
    return;
  }
  real_t six[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  auto at = Vector();
  for (auto be = 0; be < mesh->GetNBE(); be++) {
    if (!ocean_marker_[mesh->GetBdrAttribute(be) - 1]) {
      continue;
    }
    auto* T = mesh->GetBdrElementTransformation(be);
    for (auto q = 0; q < ocean_rule_->GetNPoints(); q++) {
      const auto& ip = ocean_rule_->IntPoint(q);
      T->SetIntPoint(&ip);
      weight.Eval(at, *T, ip);
      T->SetIntPoint(&ip);
      weight.AddOnParameters(ip.weight * T->Weight(), six);
    }
  }
#ifdef MFEM_USE_MPI
  if (auto* pfes = dynamic_cast<ParFiniteElementSpace*>(fes_u_)) {
    MPI_Allreduce(MPI_IN_PLACE, six, 6, MPITypeMap<real_t>::mpi_type, MPI_SUM,
                  pfes->GetComm());
  }
#endif
  for (auto c = 0; c < out.omega.Size(); c++) {
    out.omega(c) = six[c];
  }
}

void QuasiStaticSelfGravitatingProblem::IceLoad(Coefficient& change,
                                                StateRows& out) {
  IceRows(change, nullptr, out);
}

void QuasiStaticSelfGravitatingProblem::IceTangentLoad(const StateRows& on,
                                                       Coefficient& change,
                                                       StateRows& out) {
  CheckRows(on, "IceTangentLoad");
  IceRows(change, &on, out);
}

std::unique_ptr<Coefficient>
QuasiStaticSelfGravitatingProblem::IceKernelDerivative(
    const StateRows& adjoint, const StateRows& direction) {
  MFEM_VERIFY(ocean_, "IceKernelDerivative: SetOcean first.");
  CheckRows(adjoint, "IceKernelDerivative");
  CheckRows(direction, "IceKernelDerivative");
  EnsureReference();
  SyncFields();
  auto first = detail::MakeGridFunction(fes_u_);
  first->SetFromTrueDofs(direction.u);
  auto second = detail::MakeGridFunction(fes_u_);
  second->SetFromTrueDofs(adjoint.u);
  return std::make_unique<LevelSecondVariationCoefficient>(
      std::move(first), std::move(second), direction.omega, adjoint.omega,
      applied_, spin_ ? spin_psi_.get() : nullptr, map_.get(),
      std::make_unique<ComplementCoefficient>(*ocean_function_));
}

real_t QuasiStaticSelfGravitatingProblem::IceDerivative(
    const StateRows& adjoint, Coefficient& change) {
  auto kernel = IceKernel(adjoint);
  ProductCoefficient weighted(*kernel, change);
  return OceanIntegral(weighted);
}

std::unique_ptr<Coefficient>
QuasiStaticSelfGravitatingProblem::SurfaceLoadKernel(const StateRows& adjoint) {
  MFEM_VERIFY(ocean_ && sigma_,
              "SurfaceLoadKernel: with SetSurfaceLoad and SetOcean (the "
              "surface's forms here are the ocean's).");
  MFEM_VERIFY(adjoint.u.Size() == fes_u_->GetTrueVSize() &&
                  adjoint.zeta.Size() == fes_zeta_->GetTrueVSize() &&
                  adjoint.omega.Size() == (!spin_ ? 0 : free_centre_ ? 6 : 3),
              "SurfaceLoadKernel: rows of this problem's state.");
  EnsureReference();
  SyncFields();
  auto u = detail::MakeGridFunction(fes_u_);
  u->SetFromTrueDofs(adjoint.u);
  auto on_ball = detail::MakeGridFunction(fes_zeta_);
  on_ball->SetFromTrueDofs(adjoint.zeta);
  auto on_body = detail::MakeGridFunction(fes_zeta_body_.get());
  ocean_injection_->MultTranspose(*on_ball, *on_body);
  // A mass on the surface wherever it is put; drawn from the water where
  // the water's mass changes by what the load takes.
  return std::make_unique<LevelVariationCoefficient>(
      std::move(u), std::move(on_body), adjoint.omega,
      ocean_balance_ ? adjoint.sea : real_t{0}, applied_,
      spin_ ? spin_psi_.get() : nullptr, map_.get(), nullptr);
}

real_t QuasiStaticSelfGravitatingProblem::SurfaceLoadDerivative(
    const StateRows& adjoint, Coefficient& change) {
  auto kernel = SurfaceLoadKernel(adjoint);
  ProductCoefficient weighted(*kernel, change);
  return OceanIntegral(weighted);
}

namespace {

// Minus rho (c x x0) on the elements marked, x0 the particle's place in
// the reference; nothing elsewhere.
class PartRotationCoefficient : public VectorCoefficient {
 public:
  PartRotationCoefficient(Coefficient& rho, Diffeomorphism* base_map,
                          const Array<int>& marker, const Vector& c)
      : VectorCoefficient(3),
        rho_(&rho),
        base_map_(base_map),
        marker_(&marker),
        c_(c) {}
  void Eval(Vector& V, ElementTransformation& T,
            const IntegrationPoint& ip) override {
    V.SetSize(3);
    V = 0.0;
    if (!(*marker_)[T.Attribute - 1]) {
      return;
    }
    MappedPosition(base_map_, T, ip, x0_);
    T.SetIntPoint(&ip);
    c_.cross3D(x0_, V);
    V *= -rho_->Eval(T, ip);
  }

 private:
  Coefficient* rho_;
  Diffeomorphism* base_map_;
  const Array<int>* marker_;
  Vector c_, x0_;
};

}  // namespace

QuasiStaticSelfGravitatingProblem::ExteriorHarmonics&
QuasiStaticSelfGravitatingProblem::Exterior() {
  if (exterior_) {
    return *exterior_;
  }
  MFEM_VERIFY(fes_u_->GetMesh()->SpaceDimension() == 3,
              "The exterior potential's coefficients: three dimensions.");
  MFEM_VERIFY(dtn_degree_ >= 2,
              "The exterior potential's coefficients: an outer condition of "
              "degree two or more.");
  EnsureReference();
  exterior_ = std::make_unique<ExteriorHarmonics>();
  auto& e = *exterior_;
  auto* ball = fes_zeta_->GetMesh();
  Array<int> outer(ball->bdr_attributes.Max());
  outer = 0;
  outer[ball->bdr_attributes.Max() - 1] = 1;
  e.analysis = std::make_unique<BoundaryHarmonicCoefficients>(
      *fes_zeta_, outer, dtn_degree_,
      BoundaryHarmonicCoefficients::Component::Scalar);
  e.analysis->Coefficients(*zeta0_, e.reference);
  const auto& basis = e.analysis->Basis();
  const int n = basis.Size();
  e.translation.SetSize(n, 3);
  e.rotation.SetSize(n, 3);
  Vector c;
  for (int k = 0; k < 3; k++) {
    for (const bool turning : {false, true}) {
      ExteriorGradientCoefficient field(basis, e.reference, k, turning);
      e.analysis->Coefficients(field, c);
      (turning ? e.rotation : e.translation).SetCol(k, c);
    }
  }
  e.centre_block.SetSize(3);
  for (int j = 0; j < 3; j++) {
    e.first[j] = basis.Index(1, j - 1);
    for (int k = 0; k < 3; k++) {
      e.centre_block(j, k) = e.translation(e.first[j], k);
    }
  }
  return e;
}

void QuasiStaticSelfGravitatingProblem::ExteriorWeights(
    int l, int m, real_t reference_radius, Vector& on_potential,
    Vector& on_rotation, real_t& scale) {
  auto& e = Exterior();
  const auto& basis = e.analysis->Basis();
  MFEM_VERIFY(l >= 2 && l <= dtn_degree_ && std::abs(m) <= l,
              "The exterior potential's coefficients: a degree from two (in "
              "the centre of mass's frame degree one is nothing, and the "
              "mass is kept) to the outer condition's ("
                  << dtn_degree_
                  << "), above which the potential on the outer sphere is "
                     "not the exterior one; and an order within it.");
  const int i = basis.Index(l, m);
  // In the frame of the centre of mass: the coefficient, less what the
  // shift that takes the degree-one coefficients away does to it. With
  // p the degree-one coefficients, the shift is tau = -A^{-1} p (a
  // shift tau of the body changes the coefficients by -T tau), and the
  // coefficient in the frame is Phi_i + T_i . tau.
  Vector row(3), q(3);
  for (int k = 0; k < 3; k++) {
    row(k) = e.translation(i, k);
  }
  // q = A^{-T} T_i.
  DenseMatrix transposed(e.centre_block);
  transposed.Transpose();
  DenseMatrixInverse inverse(transposed);
  inverse.Mult(row, q);
  on_potential.SetSize(basis.Size());
  on_potential = 0.0;
  on_potential(i) = 1.0;
  for (int j = 0; j < 3; j++) {
    on_potential(e.first[j]) -= q(j);
  }
  // And the part's net rotation beta undone: Phi + R beta, everywhere
  // the coefficients enter.
  on_rotation.SetSize(3);
  for (int k = 0; k < 3; k++) {
    on_rotation(k) = 0.0;
    for (int j = 0; j < basis.Size(); j++) {
      on_rotation(k) += on_potential(j) * e.rotation(j, k);
    }
  }
  // As a Stokes coefficient: over the monopole's value on the sphere,
  // carried to the reference radius.
  Vector at_pole(3), Y;
  at_pole = 0.0;
  at_pole(2) = 1.0;
  basis.Eval(at_pole, Y);
  scale = std::pow(e.analysis->Radius() / reference_radius, l) /
          (e.reference(0) * Y(0));
}

real_t QuasiStaticSelfGravitatingProblem::ExteriorPotential(
    int l, int m, const Array<int>& solid_attributes,
    real_t reference_radius) {
  EnsureReference();
  SyncFields();
  Vector on_potential, on_rotation;
  real_t scale;
  ExteriorWeights(l, m, reference_radius, on_potential, on_rotation, scale);
  auto& e = Exterior();
  auto change = detail::MakeGridFunction(fes_zeta_);
  *change = *zeta_;
  *change -= *zeta0_;
  Vector c;
  e.analysis->Coefficients(*change, c);
  Array<int> marker;
  PartMarker(solid_attributes, marker, "ExteriorPotential");
  DenseMatrix inertia;
  Vector momentum, beta(3);
  PartInertia(marker, inertia, &momentum);
  inertia.Mult(momentum, beta);
  return scale * (on_potential * c + on_rotation * beta);
}

void QuasiStaticSelfGravitatingProblem::ExteriorPotentialDerivative(
    int l, int m, const Array<int>& solid_attributes, StateRows& derivative,
    real_t reference_radius) {
  EnsureReference();
  SyncFields();
  Vector on_potential, on_rotation;
  real_t scale;
  ExteriorWeights(l, m, reference_radius, on_potential, on_rotation, scale);
  auto& e = Exterior();
  // On the potential: the analysis's transpose on the weights.
  Vector load;
  on_potential *= scale;
  e.analysis->LoadVector(on_potential, load);
  load *= std::pow(e.analysis->Radius(), -2);
  ToTrue(*fes_zeta_, load, derivative.zeta);
  // On the displacement, through the part's net rotation
  // beta = I^{-1} int rho x0 x v: the form int rho (c x x0) . v with
  // c = I^{-1} (the weights on the rotation).
  Array<int> marker;
  PartMarker(solid_attributes, marker, "ExteriorPotentialDerivative");
  DenseMatrix inertia;
  PartInertia(marker, inertia, nullptr);
  Vector c(3);
  on_rotation *= -scale;
  inertia.Mult(on_rotation, c);
  PartRotationCoefficient weight(*rho_, base_map_, marker, c);
  auto form = detail::MakeLinearForm(fes_u_);
  auto* integrator = new VectorDomainLFIntegrator(weight);
  const IntegrationRule* rule =
      rule_ ? rule_
            : &IntRules.Get(fes_u_->GetMesh()->GetElementGeometry(0),
                            2 * fes_u_->GetMaxElementOrder() + 2);
  integrator->SetIntRule(rule);
  form->AddDomainIntegrator(integrator);
  form->Assemble();
  ToTrue(*fes_u_, *form, derivative.u);
  derivative.gamma.SetSize(gamma_.Size());
  derivative.gamma = 0.0;
  derivative.omega.SetSize(!spin_ ? 0 : free_centre_ ? 6 : 3);
  derivative.omega = 0.0;
  derivative.sea = 0.0;
}

void QuasiStaticSelfGravitatingProblem::PartMarker(
    const Array<int>& solid_attributes, Array<int>& marker, const char* where) {
  Mesh* mesh = fes_u_->GetMesh();
  marker.SetSize(mesh->attributes.Max());
  marker = 0;
  for (const int a : solid_attributes) {
    MFEM_VERIFY(a >= 1 && a <= marker.Size(),
                where << ": no such attribute of the body's mesh.");
    marker[a - 1] = 1;
  }
}

// The part's mass density's inertia about the origin in the reference,
// inverted, and (asked) the angular momentum of its displacement, on the
// rule MoveToFrame() has.
void QuasiStaticSelfGravitatingProblem::RateAgainstPartSecondDerivative(
    const Array<int>& solid_attributes, const Vector& direction,
    const StateRows& along, StateRows& out) {
  MFEM_VERIFY(spin_, "RateAgainstPartSecondDerivative: SetRotation first.");
  MFEM_VERIFY(direction.Size() == 3,
              "RateAgainstPartSecondDerivative: a direction of three "
              "components.");
  CheckRows(along, "RateAgainstPartSecondDerivative");
  EnsureReference();
  SyncFields();
  auto* mesh = fes_u_->GetMesh();
  auto marker = Array<int>();
  PartMarker(solid_attributes, marker, "RateAgainstPartSecondDerivative");
  auto inverse = DenseMatrix();
  PartInertia(marker, inverse, nullptr);
  // e . (Omega + theta x Omega) is bilinear in the rate and, through
  // theta = -I^{-1} int rho x0 x u, in the displacement. Along a
  // direction (u', Omega') its derivative's rows change by: in the
  // rate, e x theta(u'); in the displacement, the form of the first
  // derivative with Omega' for the rate, -int rho (c x x0) . v with
  // c = I^{-1} (Omega' x e).
  auto u = detail::MakeGridFunction(fes_u_);
  u->SetFromTrueDofs(along.u);
  real_t sums[3] = {0.0, 0.0, 0.0};
  auto x0 = Vector(), value = Vector();
  for (auto e = 0; e < mesh->GetNE(); e++) {
    if (!marker[mesh->GetAttribute(e) - 1]) {
      continue;
    }
    auto* T = mesh->GetElementTransformation(e);
    for (auto q = 0; q < rule_->GetNPoints(); q++) {
      const auto& ip = rule_->IntPoint(q);
      MappedPosition(base_map_, *T, ip, x0);
      T->SetIntPoint(&ip);
      u->GetVectorValue(*T, ip, value);
      T->SetIntPoint(&ip);
      const auto w = ip.weight * T->Weight() * rho_->Eval(*T, ip);
      sums[0] += w * (x0(1) * value(2) - x0(2) * value(1));
      sums[1] += w * (x0(2) * value(0) - x0(0) * value(2));
      sums[2] += w * (x0(0) * value(1) - x0(1) * value(0));
    }
  }
#ifdef MFEM_USE_MPI
  if (auto* pfes = dynamic_cast<ParFiniteElementSpace*>(fes_u_)) {
    MPI_Allreduce(MPI_IN_PLACE, sums, 3, MPITypeMap<real_t>::mpi_type, MPI_SUM,
                  pfes->GetComm());
  }
#endif
  auto momentum = Vector(sums, 3), theta = Vector(3), cross = Vector(3);
  inverse.Mult(momentum, theta);
  theta.Neg();
  NoRows(out);
  direction.cross3D(theta, cross);
  for (auto k = 0; k < 3; k++) {
    out.omega(k) = cross(k);
  }
  auto rate = Vector(3), c = Vector(3);
  for (auto k = 0; k < 3; k++) {
    rate(k) = along.omega(k);
  }
  rate.cross3D(direction, cross);
  inverse.Mult(cross, c);
  PartRotationCoefficient weight(*rho_, base_map_, marker, c);
  auto form = detail::MakeLinearForm(fes_u_);
  auto* integrator = new VectorDomainLFIntegrator(weight);
  integrator->SetIntRule(rule_);
  form->AddDomainIntegrator(integrator);
  form->Assemble();
  ToTrue(*fes_u_, *form, out.u);
}

void QuasiStaticSelfGravitatingProblem::PartInertia(
    const Array<int>& marker, DenseMatrix& inverse, Vector* momentum) {
  Mesh* mesh = fes_u_->GetMesh();
  Vector sums(12);
  sums = 0.0;
  Vector x0, x;
  for (int e = 0; e < mesh->GetNE(); e++) {
    if (!marker[mesh->GetAttribute(e) - 1]) {
      continue;
    }
    auto* T = mesh->GetElementTransformation(e);
    const auto& rule = rule_ ? *rule_
                             : IntRules.Get(T->GetGeometryType(),
                                            2 * fes_u_->GetMaxElementOrder() + 2);
    for (int q = 0; q < rule.GetNPoints(); q++) {
      const auto& ip = rule.IntPoint(q);
      MappedPosition(base_map_, *T, ip, x0);
      MappedPosition(map_.get(), *T, ip, x);
      x -= x0;  // the displacement
      T->SetIntPoint(&ip);
      const real_t w = ip.weight * T->Weight() * rho_->Eval(*T, ip);
      const real_t r2 = x0 * x0;
      for (int i = 0; i < 3; i++) {
        sums(4 * i) += w * r2;
        for (int j = 0; j < 3; j++) {
          sums(3 * i + j) -= w * x0(i) * x0(j);
        }
      }
      sums(9) += w * (x0(1) * x(2) - x0(2) * x(1));
      sums(10) += w * (x0(2) * x(0) - x0(0) * x(2));
      sums(11) += w * (x0(0) * x(1) - x0(1) * x(0));
    }
  }
#ifdef MFEM_USE_MPI
  if (auto* pfes = dynamic_cast<ParFiniteElementSpace*>(fes_u_)) {
    MPI_Allreduce(MPI_IN_PLACE, sums.GetData(), 12,
                  MPITypeMap<real_t>::mpi_type, MPI_SUM, pfes->GetComm());
  }
#endif
  inverse.SetSize(3);
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      inverse(i, j) = sums(3 * i + j);
    }
  }
  inverse.Invert();
  if (momentum) {
    momentum->SetSize(3);
    for (int i = 0; i < 3; i++) {
      (*momentum)(i) = sums(9 + i);
    }
  }
}

Vector QuasiStaticSelfGravitatingProblem::RateAgainstPart(
    const Array<int>& solid_attributes) {
  MFEM_VERIFY(spin_, "RateAgainstPart: SetRotation first.");
  EnsureReference();
  SyncFields();
  Mesh* mesh = fes_u_->GetMesh();
  Array<int> marker(mesh->attributes.Max());
  marker = 0;
  for (const int a : solid_attributes) {
    MFEM_VERIFY(a >= 1 && a <= marker.Size(),
                "RateAgainstPart: no such attribute of the body's mesh.");
    marker[a - 1] = 1;
  }
  DenseMatrix inverse;
  Vector momentum, theta(3), turned(3);
  PartInertia(marker, inverse, &momentum);
  inverse.Mult(momentum, theta);
  theta.Neg();
  theta.cross3D(Omega_, turned);
  Vector rate(Omega_);
  rate += turned;
  return rate;
}

void QuasiStaticSelfGravitatingProblem::RateAgainstPartDerivative(
    const Array<int>& solid_attributes, const Vector& direction,
    StateRows& derivative) {
  MFEM_VERIFY(spin_, "RateAgainstPartDerivative: SetRotation first.");
  MFEM_VERIFY(direction.Size() == 3,
              "RateAgainstPartDerivative: a direction of three components.");
  EnsureReference();
  SyncFields();
  Mesh* mesh = fes_u_->GetMesh();
  Array<int> marker(mesh->attributes.Max());
  marker = 0;
  for (const int a : solid_attributes) {
    MFEM_VERIFY(a >= 1 && a <= marker.Size(),
                "RateAgainstPartDerivative: no such attribute of the body's "
                "mesh.");
    marker[a - 1] = 1;
  }
  DenseMatrix inverse;
  Vector momentum, theta(3);
  PartInertia(marker, inverse, &momentum);
  inverse.Mult(momentum, theta);
  theta.Neg();
  // e . (Omega + theta x Omega): in the rate e + e x theta; in the
  // displacement, through theta = -I^{-1} int rho x0 x v, the form
  // -int rho (c x x0) . v with c = I^{-1} (Omega x e).
  derivative.omega.SetSize(free_centre_ ? 6 : 3);
  derivative.omega = 0.0;
  Vector cross(3);
  direction.cross3D(theta, cross);
  for (int k = 0; k < 3; k++) {
    derivative.omega(k) = direction(k) + cross(k);
  }
  Vector c(3);
  Omega_.cross3D(direction, cross);
  inverse.Mult(cross, c);
  PartRotationCoefficient weight(*rho_, base_map_, marker, c);
  auto form = detail::MakeLinearForm(fes_u_);
  auto* integrator = new VectorDomainLFIntegrator(weight);
  const IntegrationRule* rule =
      rule_ ? rule_
            : &IntRules.Get(mesh->GetElementGeometry(0),
                            2 * fes_u_->GetMaxElementOrder() + 2);
  integrator->SetIntRule(rule);
  form->AddDomainIntegrator(integrator);
  form->Assemble();
  ToTrue(*fes_u_, *form, derivative.u);
  derivative.zeta.SetSize(fes_zeta_->GetTrueVSize());
  derivative.zeta = 0.0;
  derivative.gamma.SetSize(gamma_.Size());
  derivative.gamma = 0.0;
  derivative.sea = 0.0;
}

bool QuasiStaticSelfGravitatingProblem::Solve() {
  EnsureReference();
  at_floor_ = false;
  corrections_.clear();
  steps_.clear();
  const auto print = options_.print && Root(*fes_u_);
  // In a solve a law that cannot be evaluated at a state (a stage's
  // solve at a point that does not converge) fails the solve, or turns
  // down a length of a search; outside one it is refused.
  struct Restore {
    QuasiStaticSelfGravitatingProblem* problem;
    ~Restore() {
      problem->points_must_succeed_ = true;
      problem->points_tangent_ = true;
    }
  } restore{this};
  points_must_succeed_ = false;
  const auto law_failed = [&] {
    if (print) {
      std::cout << "QuasiStaticSelfGravitatingProblem: the law could not be "
                   "evaluated at "
                << points_failed_ << " of its points.\n";
    }
    return false;
  };
  auto r_u = Vector(), r_zeta = Vector(), r_gamma = Vector();
  auto r_omega = Vector();
  auto force = Vector(fes_u_->GetVSize());
  const auto with_fluid = !fluids_.empty();
  // The tangent is made at the first iteration, and at every one when the
  // method is Newton's proper.
  auto newton = options_.refresh_contraction <= 0.0;
  auto refresh = true;
  auto previous = real_t{0};
  // Sizes for the stopping test on the unknowns beside the displacement:
  // the body's and the ball's measures, the body's radius, and the
  // reference's gravity (the root mean square of its potential's
  // gradient).
  const auto measure = [&](Mesh* mesh) {
    auto sum = real_t{0};
    for (auto e = 0; e < mesh->GetNE(); e++) {
      sum += mesh->GetElementVolume(e);
    }
#ifdef MFEM_USE_MPI
    if (auto* pfes = dynamic_cast<ParFiniteElementSpace*>(fes_u_)) {
      MPI_Allreduce(MPI_IN_PLACE, &sum, 1, MPITypeMap<real_t>::mpi_type,
                    MPI_SUM, pfes->GetComm());
    }
#endif
    return sum;
  };
  const auto body_measure = measure(fes_u_->GetMesh());
  const auto ball_measure = measure(fes_zeta_->GetMesh());
  const auto radius =
      std::pow(body_measure, 1.0 / fes_u_->GetMesh()->SpaceDimension());
  const auto gravity =
      zeta0_->ComputeGradError(zero_.get()) / std::sqrt(ball_measure);
  ConstantCoefficient no_potential(0.0);
  auto potential_change = detail::MakeGridFunction(fes_zeta_);
  // The residual's norm for NewtonOptions::backtracking: each kind of
  // row weighted by the size of its unknown.
  const auto rate = spin_ ? spin_reference_->AngularVelocity().Norml2()
                          : real_t{0};
  const auto residual_norm = [&](const Vector& a_u, const Vector& a_zeta,
                                 const Vector& a_gamma, const Vector& a_omega) {
    const auto level = gravity * radius;
    auto sum = radius * radius * Dot(a_u, a_u) + level * level * Dot(a_zeta, a_zeta);
    if (with_fluid) {
      sum += level * level * (a_gamma * a_gamma);
    }
    if (ocean_) {
      sum += level * level * sea_residual_ * sea_residual_;
    }
    if (spin_) {
      for (auto k = 0; k < a_omega.Size(); k++) {
        const auto weight = k < 3 ? rate : radius;
        sum += weight * weight * a_omega(k) * a_omega(k);
      }
    }
    return std::sqrt(sum);
  };
  // The residual of a length that a search accepted, with the linear
  // problem it was read from: the next iteration's.
  std::unique_ptr<LinearQuasiStaticReferentialSelfGravitatingProblem> carried;
  auto c_u = Vector(), c_zeta = Vector(), c_gamma = Vector(),
       c_omega = Vector();
  for (auto it = 0; it < options_.max_iterations; it++) {
    const auto started = std::chrono::steady_clock::now();
    SyncFields();
    auto at = std::move(carried);
    if (at) {
      r_u = c_u;
      r_zeta = c_zeta;
      r_gamma = c_gamma;
      r_omega = c_omega;
    } else {
      at = NewLinear(false);
      points_tangent_ = refresh;
      StateResidual(*at, r_u, r_zeta, nullptr, &r_gamma, &r_omega);
      if (points_failed_ > 0) {
        return law_failed();
      }
    }
    const auto before = options_.backtracking > 0
                            ? residual_norm(r_u, r_zeta, r_gamma, r_omega)
                            : real_t{0};
    const auto assembled = std::chrono::steady_clock::now();
    if (refresh) {
      // With fluids the tangent is a problem of its own, with their
      // terms; the residual's gravity parts are read from one without.
      tangent_ = with_fluid || ocean_ ? NewLinear(false, with_fluid, ocean_)
                                      : std::move(at);
      tangents_++;
    }
    r_u.Neg();
    r_zeta.Neg();
    if (with_fluid) {
      // Before the forces: the potential's right-hand side is balanced
      // with the border's.
      r_gamma.Neg();
      tangent_->SetProfileFluidBorderLoad(r_gamma);
    }
    if (spin_) {
      r_omega.Neg();
      tangent_->SetSpinBorderLoad(r_omega);
    }
    // A dual vector on true dofs in the layout the linear class takes.
    if (const auto* R = fes_u_->GetRestrictionMatrix()) {
      R->MultTranspose(r_u, force);
    } else {
      force = r_u;
    }
    tangent_->ResetSolution();
    // At the loads' time, which the tangent sets on what it reads of
    // them.
    tangent_->AssembleForce(time_);
    if (ocean_) {
      // After the assembly, which gives the row the data load's integral.
      tangent_->SetWaterBorderLoad(-sea_residual_);
    }
    tangent_->AddForce(force);
    tangent_->AddPotentialForce(r_zeta);
    if (!tangent_->Solve()) {
      if (print) {
        std::cout << "QuasiStaticSelfGravitatingProblem: the linear solve of "
                     "iteration "
                  << it + 1 << " did not converge.\n";
      }
      return false;
    }
    if (rigid_partners_) {
      // The next tangent's parts start from these.
      partners_kept_ = tangent_->RigidMotionPartners();
      partner_iterations_ = tangent_->RigidPartnerIterations();
    }
    const auto solved = std::chrono::steady_clock::now();
    const auto seconds = [](auto from, auto to) {
      return std::chrono::duration<double>(to - from).count();
    };
    const auto& correction = tangent_->Displacement();
    const auto size = Norm(correction);
    if (!refresh && size > options_.refresh_contraction * previous) {
      // The kept tangent has stopped serving: its correction is not
      // taken, and the rest of the solve is Newton's method proper.
      if (print) {
        std::cout << "  Newton " << std::setw(2) << it + 1 << ": correction "
                  << std::scientific << std::setprecision(3) << size
                  << " of the kept tangent not taken\n"
                  << std::defaultfloat;
      }
      newton = true;
      refresh = true;
      continue;
    }
    // The part `length` of the correction added to the state.
    const auto take = [&](real_t length) {
      u_->Add(length, correction);
      zeta_->Add(length, tangent_->Potential());
      if (with_fluid) {
        gamma_.Add(length, tangent_->ProfileFluidShifts());
      }
      if (ocean_) {
        gamma_w_ += length * tangent_->UniformPotentialTerm();
      }
      if (spin_) {
        Omega_.Add(length, tangent_->SpinChange());
        if (free_centre_) {
          centre_.Add(length, tangent_->SpinCentreChange());
        }
      }
      if (points_) {
        // The state has moved: the law's fields are of the one before.
        points_->Invalidate();
      }
    };
    auto step = real_t{1};
    if (options_.backtracking > 0 &&
        size > std::max(options_.rel_tol * Norm(*u_), options_.abs_tol)) {
      // The first of the lengths 1, 1/2, ... at which the residual's
      // norm falls; the whole correction where none does.
      const auto start_u = Vector(*u_), start_zeta = Vector(*zeta_);
      const auto start_gamma = Vector(gamma_), start_omega = Vector(Omega_),
                 start_centre = Vector(centre_);
      const auto start_sea = gamma_w_;
      const auto back = [&] {
        *u_ = start_u;
        *zeta_ = start_zeta;
        gamma_ = start_gamma;
        gamma_w_ = start_sea;
        Omega_ = start_omega;
        centre_ = start_centre;
      };
      auto found = false;
      for (auto k = 0; k <= options_.backtracking && !found; k++) {
        step = std::ldexp(real_t{1}, -k);
        back();
        take(step);
        SyncFields();
        carried = NewLinear(false);
        // (With the tangent where the next iteration makes one: a length
        // taken here is that iteration's state.)
        points_tangent_ = newton;
        StateResidual(*carried, c_u, c_zeta, nullptr, &c_gamma, &c_omega);
        if (points_failed_ > 0) {
          // A length at which the law cannot be evaluated is not taken.
          continue;
        }
        found = residual_norm(c_u, c_zeta, c_gamma, c_omega) <=
                (1.0 - 1e-4 * step) * before;
      }
      if (!found) {
        step = 1.0;
        back();
        take(step);
        carried.reset();
      }
    } else {
      take(step);
    }
    const auto scale = Norm(*u_);
    corrections_.push_back(size);
    steps_.push_back(step);
    // The other unknowns: each one's correction against its own change
    // from the reference, or, where it has not moved, against what the
    // displacement's tolerance comes to in its units: a length for the
    // centre, that length times the reference's gravity for the
    // potential, a fluid's levels and the sea surface's, and over the
    // radius times the rate for the rate.
    const auto allowed = std::max(options_.rel_tol * scale, options_.abs_tol);
    const auto length = allowed / std::sqrt(body_measure);
    // The same with NewtonOptions::floor_tol in the tolerance's place,
    // for a stop at the floor of rounding.
    const auto floor_allowed = options_.floor_tol * scale;
    const auto floor_length = floor_allowed / std::sqrt(body_measure);
    auto others = true, floor_others = true;
    // `unit` is what a length comes to in the unknown's units.
    const auto within = [&](real_t correction, real_t change, real_t unit) {
      others = others &&
               correction <= std::max(options_.rel_tol * change, unit * length);
      floor_others =
          floor_others && correction <= std::max(options_.floor_tol * change,
                                                 unit * floor_length);
    };
    *potential_change = *zeta_;
    *potential_change -= *zeta0_;
    within(tangent_->Potential().ComputeL2Error(no_potential),
           potential_change->ComputeL2Error(no_potential),
           gravity * std::sqrt(ball_measure));
    if (with_fluid) {
      within(tangent_->ProfileFluidShifts().Normlinf(), gamma_.Normlinf(),
             gravity);
    }
    if (ocean_) {
      within(std::abs(tangent_->UniformPotentialTerm()), std::abs(gamma_w_),
             gravity);
    }
    if (spin_) {
      const Vector& reference = spin_reference_->AngularVelocity();
      Vector moved(Omega_);
      moved -= reference;
      within(tangent_->SpinChange().Norml2(), moved.Norml2(),
             reference.Norml2() / radius);
      if (free_centre_) {
        within(tangent_->SpinCentreChange().Norml2(), centre_.Norml2(), 1.0);
      }
    }
    if (print) {
      std::cout << "  Newton " << std::setw(2) << it + 1 << ": correction "
                << std::scientific << std::setprecision(3) << size
                << ", displacement " << scale
                << (refresh ? ", tangent made" : "") << std::fixed
                << std::setprecision(2) << "; residual "
                << seconds(started, assembled) << " s, solve "
                << seconds(assembled, solved) << " s ("
                << tangent_->LastOuterIterations() << " iterations)"
                << (size <= allowed && !others
                        ? "; another unknown is not yet within the tolerance"
                        : "")
                << std::defaultfloat;
      if (step < 1.0) {
        std::cout << "; the correction taken by " << step;
      }
      std::cout << "\n";
    }
    if (size <= allowed && others) {
      SyncFields();
      return true;
    }
    // The floor of rounding: a correction of Newton's method proper (a
    // kept tangent's may fall slowly for its own reasons) to the
    // displacement that has stopped falling and is small against it,
    // the other unknowns' within the same rule.
    if (options_.floor_tol > 0.0 && refresh && previous > 0.0 &&
        size >= 0.5 * previous && size <= floor_allowed && floor_others) {
      if (print) {
        std::cout << "  Newton: stopped at the floor of rounding\n";
      }
      SyncFields();
      at_floor_ = true;
      return true;
    }
    refresh = newton;
    previous = size;
  }
  return false;
}

}  // namespace Calidore
