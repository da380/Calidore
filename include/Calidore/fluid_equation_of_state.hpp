/**
 * @file fluid_equation_of_state.hpp
 * @brief The equation of state of a stratified fluid region at finite
 * amplitude, and the pressure profile it gives under a change of the
 * region's Bernoulli function.
 *
 * A neutral fluid is one material, and its pressure profile is its
 * adiabat: under a deformation the profile moves in level by one number
 * (ShiftedProfile). A stably stratified fluid is a family of materials
 * ordered by level, and how each is compressed is not in its reference
 * profile. The label of a particle is its reference level @f$s@f$, and
 * the Bernoulli function of the reference state is zero; under a change
 * @f$\gamma(s)@f$ of the Bernoulli function the fluid's pressure at the
 * level @f$c@f$ is
 * @f[
 *   \Pi_\gamma(c) = \max_{s\in[s_-,s_+]} P\bigl(\gamma(s) - c,\ s\bigr),
 * @f]
 * with @f$P(b, s)@f$ the pressure of the label @f$s@f$ at the enthalpy
 * @f$b@f$: the equation of state. The density is @f$-\Pi_\gamma'@f$.
 *
 * - FluidEquationOfState is what the problem classes need of a fluid:
 *   @f$P@f$ with its first and second derivatives, and no more.
 * - HomotheticEquationOfState is the fluid's counterpart of the
 *   quadratic law of a solid (QuadraticMaterialLaw), which is given by
 *   a stress and an elastic tensor. The data are the fluid's
 *   equilibrium pressure and its bulk modulus as functions of the
 *   level: a PressureProfile. They fix the equation of state to second
 *   order about the reference state. Unlike a solid's, the fluid's law
 *   cannot stop there: the maximum over the label compares neighbouring
 *   materials, and their separate expansions cross. The completion here
 *   keeps them ordered by taking the bulk modulus to be a function of
 *   the pressure alone, so that the adiabats are one curve scaled in
 *   specific volume.
 * - BernoulliBasis is @f$\gamma@f$ as a combination of functions of the
 *   label, and StratifiedPressure() the maximum with its derivatives in
 *   the level and in the coefficients.
 * - StratifiedProfile is the fluid at given coefficients as a
 *   PressureProfile, which is what it then is: the forms of a profile
 *   fluid (fluid_forms.hpp) take it as they take any other.
 */

#pragma once

#include <memory>
#include <vector>

#include "mfem.hpp"
#include "Calidore/pressure_profile.hpp"

namespace Calidore {

/**
 * @brief The pressure @f$P(b, s)@f$ of the fluid labelled @f$s@f$ at
 * the enthalpy @f$b@f$, with its first and second derivatives.
 *
 * It agrees with a reference profile @f$\Pi_0@f$ of density
 * @f$\hat\rho_0@f$ when @f$P(-s, s) = \Pi_0(s)@f$ and
 * @f$\partial_b P(-s, s) = \hat\rho_0(s)@f$, with @f$s = c@f$ the
 * maximiser of @f$P(-c, s)@f$: the reference state is then
 * @f$\gamma = 0@f$. The adiabats of different labels must not cross.
 */
class FluidEquationOfState {
 public:
  struct Value {
    mfem::real_t p;                   ///< @f$P@f$
    mfem::real_t p_b, p_s;            ///< first derivatives
    mfem::real_t p_bb, p_bs, p_ss;    ///< second derivatives
  };
  virtual ~FluidEquationOfState() = default;
  /** @brief The interval of labels, the reference levels of the fluid. */
  virtual mfem::real_t LowestLabel() const = 0;
  virtual mfem::real_t HighestLabel() const = 0;
  /** @brief @f$P@f$ and its derivatives. Where the derivatives in the
   * label jump (at a label where the fluid's stratification does),
   * @p side says which are meant: below zero those from lower labels,
   * above zero those from higher; zero is either. */
  virtual Value Evaluate(mfem::real_t b, mfem::real_t s,
                         int side = 0) const = 0;
};

/**
 * @brief The equation of state made from a reference profile and its
 * bulk modulus, with the bulk modulus a function of the pressure alone.
 *
 * With @f$\beta = -(\hat\rho_0' + \hat\rho_0^2/\hat\kappa_0)@f$ the
 * stratification of the profile on its interval @f$[c_-, c_+]@f$ of
 * levels,
 * @f[
 *   \sigma(c) = \int_{c_-}^{c}\frac{\beta}{\hat\rho_0}\,dc', \qquad
 *   \omega(c) = -\int_{c_-}^{c} e^{-\sigma}\,dc', \qquad
 *   P_0\circ\omega = \Pi_0,
 * @f]
 * @f[
 *   P(b, s) = P_0\bigl((b + s)\,e^{-\sigma(s)} + \omega(s)\bigr).
 * @f]
 * @f$P_0@f$ is the adiabat of the lowest label as a function of its own
 * enthalpy, with @f$P_0' = \hat\rho_0 e^{\sigma}@f$ and
 * @f$P_0'' = P_0'^2/\hat\kappa_0@f$ at the pressure @f$\Pi_0(c)@f$; the
 * specific volume of the label @f$s@f$ at a pressure is
 * @f$e^{\sigma(s)}@f$ times that of the lowest. In the reference state
 * the family has the profile's pressure, density and bulk modulus;
 * @f$\sigma@f$ does not decrease when the profile is stable, and the
 * adiabats do not cross; where the profile is neutral @f$\sigma@f$ is
 * constant and the family is the profile itself, moved in level.
 *
 * Others would serve: they differ from this at second order in a load.
 *
 * **Beyond the reference's pressures.** A load compresses the lowest
 * fluid beyond any pressure of the reference state, and relieves the
 * highest below any. The adiabat there is not in the reference
 * profile, and the response at second order in the load depends on
 * it: it is data. @f$P_0@f$ is continued at each end with a bulk
 * modulus linear in the pressure, @f$\kappa = \kappa_e + b\,(p - p_e)@f$,
 * and @f$b@f$ at each end is an argument. Left at zero it is the
 * profile's own, the derivative of its bulk modulus along itself at
 * that end, kept within @f$[1.01, 10]@f$. (TabulatedProfile continues
 * itself in the same form: with its ContinuationLower() and
 * ContinuationUpper() here, a neutral table and this equation of state
 * are one fluid at every pressure.)
 *
 * The profile is not owned, and is read with its datum as it is when
 * the pressure is evaluated. @f$\sigma'@f$ is the cubic interpolant of
 * @f$\beta/\hat\rho_0@f$ on a grid of levels, @f$\sigma@f$ its exact
 * integral, and @f$P_0@f$ is read through the profile, so that
 * @f$P@f$ and its derivatives are derivatives of one another to
 * rounding wherever the profile's pressure, density and density's
 * derivative are.
 *
 * **Breaks.** Where the stratification of the profile jumps (between a
 * neutral layer and a stratified one, say) the level is given as a
 * break: the grid has a node there, and @f$\sigma'@f$ is interpolated
 * on each side by itself, from the profile's values just within.
 */
class HomotheticEquationOfState : public FluidEquationOfState {
 public:
  /**
   * @param profile The reference profile, with its bulk modulus.
   * @param lowest_level, highest_level Its interval of levels in the
   * reference state: the labels.
   * @param intervals Of the grid of levels (in all; each part between
   * breaks has two or more).
   * @param b_high_pressure, b_low_pressure The pressure derivative of
   * the bulk modulus beyond the reference's highest pressure (below its
   * lowest level) and beyond its lowest; zero takes the profile's own.
   * @param breaks Levels within the interval at which the profile's
   * stratification jumps; in any order.
   */
  HomotheticEquationOfState(const PressureProfile& profile,
                            mfem::real_t lowest_level,
                            mfem::real_t highest_level, int intervals = 400,
                            mfem::real_t b_high_pressure = 0.0,
                            mfem::real_t b_low_pressure = 0.0,
                            std::vector<mfem::real_t> breaks = {});

  mfem::real_t LowestLabel() const override { return c_.front(); }
  mfem::real_t HighestLabel() const override { return c_.back(); }
  Value Evaluate(mfem::real_t b, mfem::real_t s, int side = 0) const override;

  /** @brief @f$\sigma@f$ and its first two derivatives at a label of
   * the interval; at a break, from the side given. */
  void Sigma(mfem::real_t s, mfem::real_t& sigma, mfem::real_t& d,
             mfem::real_t& dd, int side = 0) const;
  mfem::real_t Omega(mfem::real_t s) const;
  /** @brief @f$P_0@f$ and its first two derivatives. */
  void Base(mfem::real_t y, mfem::real_t& p, mfem::real_t& dp,
            mfem::real_t& ddp) const;
  mfem::real_t ContinuationHighPressure() const { return b_[0]; }
  mfem::real_t ContinuationLowPressure() const { return b_[1]; }

 private:
  void Locate(mfem::real_t s, int side, int& i, mfem::real_t& t) const;
  void SigmaSlope(int i, mfem::real_t t, mfem::real_t& d,
                  mfem::real_t& dd) const;
  mfem::real_t SigmaIncrement(int i, mfem::real_t t) const;
  mfem::real_t OmegaIncrement(int i, mfem::real_t t) const;

  const PressureProfile* profile_;
  mfem::real_t b_[2];
  // The grid's nodes; on each interval sigma' and its slope at the two
  // ends (those of neighbours agree but at a break); sigma and omega at
  // the nodes.
  std::vector<mfem::real_t> c_;
  std::vector<mfem::real_t> ds_lo_, dds_lo_, ds_hi_, dds_hi_, sigma_, omega_;
  // The ends of the base adiabat (0: the lowest level): its variable,
  // its density and its bulk modulus there.
  mfem::real_t end_y_[2], end_dp_[2], end_kappa_[2], end_level_[2];
};

/**
 * @brief The change of the Bernoulli function as a combination of
 * functions of the label, @f$\gamma(s) = \sum_k\gamma_k b_k(s)@f$.
 *
 * The labels are a stack of layers, one or more: the functions are
 * smooth on each layer and continuous across them.
 */
class BernoulliBasis {
 public:
  virtual ~BernoulliBasis() = default;
  virtual int Size() const = 0;
  virtual int NumLayers() const { return 1; }
  /** @brief A layer's interval of labels. */
  virtual void LayerInterval(int layer, mfem::real_t& lowest,
                             mfem::real_t& highest) const = 0;
  /** @brief The functions and their first and second derivatives at a
   * label, as a layer has them (at a label where two layers meet the
   * derivatives are each layer's own). */
  virtual void EvalInLayer(int layer, mfem::real_t s, mfem::Vector& b,
                           mfem::Vector& db, mfem::Vector& ddb) const = 0;
  /** @brief The layer that holds a label (the lower one where two
   * meet; the end layers beyond the labels). */
  int LayerOf(mfem::real_t s) const;
  /** @brief The functions and their derivatives at a label, in
   * LayerOf() it. */
  void Eval(mfem::real_t s, mfem::Vector& b, mfem::Vector& db,
            mfem::Vector& ddb) const {
    EvalInLayer(LayerOf(s), s, b, db, ddb);
  }
  /** @brief The coefficients of the constant one. (A constant added to
   * the potential and to the change of the Bernoulli function leaves
   * the fluid as it was: where the potential's constant is free, in two
   * dimensions, this is the fluid's part of the null vector.) */
  virtual void Constant(mfem::Vector& coefficients) const = 0;
};

/**
 * @brief Polynomials on one layer @f$[s_-, s_+]@f$ of labels: the two
 * linear functions of its ends and the interior modes
 * @f$P_k - P_{k-2}@f$, @f$k = 2,\dots@f$, of the layer's coordinate, as
 * the profile border of the linear classes has them. Degree zero is the
 * one constant.
 */
class PolynomialBernoulliBasis : public BernoulliBasis {
 public:
  PolynomialBernoulliBasis(mfem::real_t lowest_label,
                           mfem::real_t highest_label, int degree)
      : lo_(lowest_label), hi_(highest_label), degree_(degree) {}
  int Size() const override { return degree_ + 1; }
  void LayerInterval(int, mfem::real_t& lowest,
                     mfem::real_t& highest) const override {
    lowest = lo_;
    highest = hi_;
  }
  void EvalInLayer(int layer, mfem::real_t s, mfem::Vector& b,
                   mfem::Vector& db, mfem::Vector& ddb) const override;
  void Constant(mfem::Vector& coefficients) const override;

 private:
  mfem::real_t lo_, hi_;
  int degree_;
};

/** @brief A layer of labels and the degree of the polynomial that the
 * change of the Bernoulli function is on it; zero is a constant, which
 * is the whole of it on a neutral layer. */
struct BernoulliLayer {
  mfem::real_t lowest = 0.0, highest = 0.0;
  int degree = 0;
};

/**
 * @brief A stack of layers: on each a polynomial of its degree, the
 * whole continuous. The coefficients are the values at the layers'
 * ends, lowest first (the two ends of a layer of degree zero are one),
 * then the interior modes @f$P_k - P_{k-2}@f$ of each layer of degree
 * two or more, in the layers' order.
 */
class LayeredBernoulliBasis : public BernoulliBasis {
 public:
  /** @param layers Lowest first, each beginning where the one before
   * ends. */
  explicit LayeredBernoulliBasis(std::vector<BernoulliLayer> layers);
  int Size() const override { return size_; }
  int NumLayers() const override { return static_cast<int>(layers_.size()); }
  void LayerInterval(int layer, mfem::real_t& lowest,
                     mfem::real_t& highest) const override {
    lowest = layers_[layer].lowest;
    highest = layers_[layer].highest;
  }
  void EvalInLayer(int layer, mfem::real_t s, mfem::Vector& b,
                   mfem::Vector& db, mfem::Vector& ddb) const override;
  void Constant(mfem::Vector& coefficients) const override;
  const std::vector<BernoulliLayer>& Layers() const { return layers_; }
  /** @brief The coefficient that is the value at a layer's lower end
   * (@p upper false) or upper end. */
  int EndCoefficient(int layer, bool upper) const {
    return upper ? v1_[layer] : v0_[layer];
  }

 private:
  std::vector<BernoulliLayer> layers_;
  std::vector<int> v0_, v1_, bubble_;
  int size_ = 0, ends_ = 0;
};

/** @brief @f$\Pi_\gamma@f$ at a level with its derivatives. */
struct StratifiedPressureValue {
  mfem::real_t pressure;            ///< @f$\Pi_\gamma@f$
  mfem::real_t density;             ///< @f$-\partial_c\Pi_\gamma@f$
  mfem::real_t density_derivative;  ///< @f$-\partial_c^2\Pi_\gamma@f$
  /// The bulk modulus of the fluid at the level, its maximising label's:
  /// @f$(\partial_b P)^2/\partial_b^2 P@f$. Not the neutral one of the
  /// profile, @f$-\hat\rho^2/\hat\rho'@f$, unless the fluid is neutral.
  mfem::real_t bulk_modulus;
  mfem::Vector d_gamma;             ///< @f$\partial_k\Pi_\gamma@f$
  mfem::Vector d_gamma_level;       ///< @f$\partial_k\partial_c\Pi_\gamma@f$
  mfem::DenseMatrix d_gamma_gamma;  ///< @f$\partial_k\partial_l\Pi_\gamma@f$
  mfem::real_t label;               ///< the maximising label
  /// The maximiser is at an end of the labels' interval: the extreme
  /// fluid has spread beyond its reference levels.
  bool at_end;
  /// The maximiser is held where two layers meet, the pressure rising
  /// to it from both.
  bool pinned;
  int layer;  ///< the maximiser's layer
  int iterations;  ///< of the inner solve
};

/**
 * @brief The fluid's pressure at the level @p c under the change
 * @p gamma of its Bernoulli function, with its derivatives in the level
 * and in the coefficients to second order.
 *
 * The maximising label is found by Newton's method from the reference
 * label @f$s = c@f$, kept within its layer and within a bracket of the
 * sign of the derivative, and followed into the next layer where it
 * leaves one. On a neutral layer every label is one material and the
 * function is flat. The gradient of a maximum is that of the
 * function at the maximiser, and its Hessian the Schur complement,
 * @f[
 *   \partial^2_{\theta\theta'}\max_s F = F_{\theta\theta'} -
 *   \frac{F_{s\theta}F_{s\theta'}}{F_{ss}},
 * @f]
 * at a maximiser within a layer with @f$F_{ss} < 0@f$; at an end of the
 * labels, where two layers meet and on a flat layer the last term is
 * not there. Where the maximiser passes from one of these to another
 * the pressure is once but not twice differentiable.
 *
 * At a solution @f$\gamma@f$ varies with the label only as the
 * stratification makes it, and the maximum is non-degenerate while
 * @f$\gamma''@f$ stays below @f$\sigma'@f$; a constant @f$\gamma@f$
 * moves the reference profile in level whatever the stratification.
 */
StratifiedPressureValue StratifiedPressure(const FluidEquationOfState& eos,
                                           const BernoulliBasis& basis,
                                           const mfem::Vector& gamma,
                                           mfem::real_t c);

/**
 * @brief A stratified fluid at a given change of its Bernoulli
 * function, as a pressure profile: @f$\Pi_\gamma(c)@f$, with the
 * density and the density's derivative its derivatives in the level.
 *
 * With every coefficient zero it is the reference profile of the
 * equation of state. Its pressure is the equation of state's (for
 * HomotheticEquationOfState, the reference profile's with that
 * profile's datum); it has no datum of its own to set.
 *
 * At() gives the derivatives in the coefficients as well. The value at
 * the last level asked is kept, so that the pressure, the density and
 * its derivative at one point cost one maximisation.
 *
 * The equation of state and the basis are not owned.
 */
class StratifiedProfile : public PressureProfile {
 public:
  StratifiedProfile(const FluidEquationOfState& eos,
                    const BernoulliBasis& basis);

  int Size() const { return gamma_.Size(); }
  const mfem::Vector& Coefficients() const { return gamma_; }
  void SetCoefficients(const mfem::Vector& gamma);
  const FluidEquationOfState& EquationOfState() const { return *eos_; }
  const BernoulliBasis& Basis() const { return *basis_; }

  /** @brief The pressure at a level with all its derivatives. */
  const StratifiedPressureValue& At(mfem::real_t c) const;

  mfem::real_t Pressure0(mfem::real_t c) const override {
    return At(c).pressure;
  }
  mfem::real_t Density(mfem::real_t c) const override { return At(c).density; }
  mfem::real_t DensityDerivative(mfem::real_t c) const override {
    return At(c).density_derivative;
  }
  /** @brief The fluid's own bulk modulus at the level, by its equation
   * of state. */
  mfem::real_t BulkModulus(mfem::real_t c) const override {
    return At(c).bulk_modulus;
  }

 private:
  const FluidEquationOfState* eos_;
  const BernoulliBasis* basis_;
  mfem::Vector gamma_;
  mutable bool held_ = false;
  mutable mfem::real_t held_level_ = 0.0;
  mutable StratifiedPressureValue value_;
};

}  // namespace Calidore
