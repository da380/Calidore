/**
 * @file pressure_profile.hpp
 * @brief The pressure profile of a hydrostatic fluid region: the fluid's
 * pressure, density and the derivative of its density as functions of the
 * level of the potential.
 *
 * In a fluid at rest the pressure and the density are constant on the
 * level surfaces of the potential @f$\Phi@f$, and with @f$c = \Phi@f$ the
 * level
 * @f[
 *   p = \Pi(c), \qquad \hat\rho(c) = -\Pi'(c), \qquad
 *   \hat\rho'(c) = -\Pi''(c).
 * @f]
 * A profile gives the three as exact derivatives of one another, so that
 * an energy, a residual and a tangent built on them are too. The density
 * is by level, not by position: the mass of the region is a result of
 * the equilibrium, and the additive constant of the pressure (the datum)
 * changes nothing else.
 */

#pragma once

#include <functional>
#include <memory>
#include <vector>

#include "mfem.hpp"

namespace Calidore {

/** @brief The pressure profile of a hydrostatic fluid region. */
class PressureProfile {
 public:
  virtual ~PressureProfile() = default;

  /** @brief The pressure at the level @p c without its datum. */
  virtual mfem::real_t Pressure0(mfem::real_t c) const = 0;
  /** @brief The density @f$\hat\rho = -d\Pi/dc@f$ at the level @p c. */
  virtual mfem::real_t Density(mfem::real_t c) const = 0;
  /** @brief @f$d\hat\rho/dc@f$ at the level @p c. */
  virtual mfem::real_t DensityDerivative(mfem::real_t c) const = 0;
  /** @brief @f$d^2\hat\rho/dc^2@f$ at the level @p c: what the third
   * variation of the fluid's term asks of a profile (the second order of
   * a derivative). A profile need not write it: here it is by central
   * differences of DensityDerivative(), over a thousandth of the span of
   * level in which the density changes by its own size (of one more
   * than the level's size where the density does not change). A profile
   * that has it in closed form overrides this. */
  virtual mfem::real_t DensitySecondDerivative(mfem::real_t c) const;

  /** @brief The fluid's bulk modulus @f$\hat\kappa@f$ at the level
   * @p c. The density's profile does not fix it. By default it is the
   * neutral one, @f$-\hat\rho^2/\hat\rho'@f$, with which the profile is
   * the fluid's own adiabat; a profile that is stably stratified has a
   * larger one. It does not enter the equilibrium state, only the
   * response. */
  virtual mfem::real_t BulkModulus(mfem::real_t c) const;
  /** @brief The stratification @f$\beta = -(\hat\rho' +
   * \hat\rho^2/\hat\kappa)@f$: zero for a neutral fluid, positive for a
   * stable one. */
  mfem::real_t Stratification(mfem::real_t c) const;
  /** @brief @f$\beta\hat\kappa/\hat\rho^2@f$, the excess of the Bullen
   * parameter over one. */
  mfem::real_t BullenExcess(mfem::real_t c) const;

  /** @brief The pressure at the level @p c. */
  mfem::real_t Pressure(mfem::real_t c) const { return Pressure0(c) + datum_; }
  /** @brief Sets the additive constant of the pressure. */
  void SetDatum(mfem::real_t datum) { datum_ = datum; }
  mfem::real_t Datum() const { return datum_; }

 private:
  mfem::real_t datum_ = 0.0;
};

/** @brief A homogeneous incompressible fluid: the pressure is linear in
 * the level, @f$\Pi_0 = -\rho\,(c - c_{\mathrm{ref}})@f$. */
class UniformDensityProfile : public PressureProfile {
 public:
  explicit UniformDensityProfile(mfem::real_t rho, mfem::real_t c_ref = 0.0)
      : rho_(rho), c_ref_(c_ref) {}
  mfem::real_t Pressure0(mfem::real_t c) const override {
    return -rho_ * (c - c_ref_);
  }
  mfem::real_t Density(mfem::real_t) const override { return rho_; }
  mfem::real_t DensityDerivative(mfem::real_t) const override { return 0.0; }
  mfem::real_t DensitySecondDerivative(mfem::real_t) const override {
    return 0.0;
  }

 private:
  mfem::real_t rho_, c_ref_;
};

/**
 * @brief A profile moved in level: @f$\Pi_a(c) = \Pi(c - a)@f$, the
 * density @f$\hat\rho(c - a)@f$.
 *
 * Moving a profile in level leaves the relation between the pressure
 * and the density as it was: it is the same fluid, with the one freedom
 * a fluid of a given equation of state has in a given potential. A
 * positive shift puts each density at a higher level, so that more of a
 * region is filled with denser fluid. The shift is what a given mass
 * fixes (SolveAtFixedMass()); with it a constant added to the level,
 * that of an applied potential for one, changes nothing.
 *
 * The base profile is not owned and is read without its datum; this
 * profile has its own.
 */
class ShiftedProfile : public PressureProfile {
 public:
  explicit ShiftedProfile(const PressureProfile& base, mfem::real_t shift = 0.0)
      : base_(&base), shift_(shift) {}
  void SetShift(mfem::real_t shift) { shift_ = shift; }
  mfem::real_t Shift() const { return shift_; }
  const PressureProfile& Base() const { return *base_; }

  mfem::real_t Pressure0(mfem::real_t c) const override {
    return base_->Pressure0(c - shift_);
  }
  mfem::real_t Density(mfem::real_t c) const override {
    return base_->Density(c - shift_);
  }
  mfem::real_t DensityDerivative(mfem::real_t c) const override {
    return base_->DensityDerivative(c - shift_);
  }
  mfem::real_t DensitySecondDerivative(mfem::real_t c) const override {
    return base_->DensitySecondDerivative(c - shift_);
  }
  mfem::real_t BulkModulus(mfem::real_t c) const override {
    return base_->BulkModulus(c - shift_);
  }

 private:
  const PressureProfile* base_;
  mfem::real_t shift_;
};

/**
 * @brief A table of the density against the level.
 *
 * Within the table the density is the @f$C^1@f$ piecewise cubic (Hermite)
 * through the table's values, the pressure its exact antiderivative (zero
 * at the lowest level of the table) and @f$\hat\rho'@f$ its exact
 * derivative.
 *
 * Beyond either end the profile is continued along the neutral adiabat
 * through the end point @f$(c_e, \rho_e, \hat\rho'_e)@f$ with a bulk
 * modulus linear in the pressure,
 * @f[
 *   \kappa = \kappa_e + b\,(p - p_e), \qquad
 *   \kappa_e = -\rho_e^2 / \hat\rho'_e,
 * @f]
 * for which, with @f$y = 1 - (b-1)\,\rho_e\,(c - c_e)/\kappa_e@f$,
 * @f[
 *   \hat\rho = \rho_e\, y^{1/(b-1)}, \qquad
 *   \Pi = \Pi_e + \frac{\kappa_e}{b}\bigl(y^{b/(b-1)} - 1\bigr),
 * @f]
 * and the density is zero where @f$y \le 0@f$: the continuation above
 * the table ends at a free surface of the fluid at a finite level. A
 * potential whose levels in the region are all above it leaves the
 * region empty (see EquilibriumPotential). The parameter @f$b@f$ at each
 * end is the one that fits @f$\hat\rho'@f$ over the last fiftieth of the
 * table, kept within @f$[1.01, 10]@f$, unless given by
 * SetContinuation(). Where @f$\hat\rho'_e \ge 0@f$ the density is
 * continued as a constant.
 *
 * A table made from a radial model is better sampled evenly in the
 * square of the radius than in the radius, the level being quadratic in
 * the radius at the centre.
 */
class TabulatedProfile : public PressureProfile {
 public:
  /** @brief From levels, strictly increasing, and the density at each;
   * the derivative at the nodes is by differences of the table. */
  TabulatedProfile(std::vector<mfem::real_t> levels,
                   std::vector<mfem::real_t> density);

  /** @brief With @f$d\hat\rho/dc@f$ given at the nodes. */
  TabulatedProfile(std::vector<mfem::real_t> levels,
                   std::vector<mfem::real_t> density,
                   std::vector<mfem::real_t> derivative);

  /** @brief Sets the pressure derivative of the bulk modulus of the
   * continuation below and above the table. Each must exceed one. */
  void SetContinuation(mfem::real_t b_lower, mfem::real_t b_upper);
  mfem::real_t ContinuationLower() const { return b_[0]; }
  mfem::real_t ContinuationUpper() const { return b_[1]; }

  mfem::real_t LowestLevel() const { return c_.front(); }
  mfem::real_t HighestLevel() const { return c_.back(); }
  /** @brief The level at and above which the density is zero: the free
   * surface of the continuation above the table; infinite when the
   * density is continued as a constant there. */
  mfem::real_t SurfaceLevel() const;

  /** @brief The excess of the Bullen parameter over one, uniform: the
   * bulk modulus is that much above the neutral one,
   * @f$\hat\kappa = -(1 + \delta)\,\hat\rho^2/\hat\rho'@f$. Zero (the
   * default) is a neutral fluid. */
  void SetBullenExcess(mfem::real_t excess);
  /** @brief The excess at each level of the table, linear between. */
  void SetBullenExcess(std::vector<mfem::real_t> excess);
  mfem::real_t BulkModulus(mfem::real_t c) const override;

  mfem::real_t Pressure0(mfem::real_t c) const override { return Eval(c, 0); }
  mfem::real_t Density(mfem::real_t c) const override { return Eval(c, 1); }
  mfem::real_t DensityDerivative(mfem::real_t c) const override {
    return Eval(c, 2);
  }
  /** @brief The cubic's own second derivative within the table (it
   * jumps at the table's levels, where the cubic's pieces meet with one
   * derivative), and the continuation's beyond. */
  mfem::real_t DensitySecondDerivative(mfem::real_t c) const override {
    return Eval(c, 3);
  }

 private:
  mfem::real_t EndDerivative(int i, int j, int k) const;
  void Finish();
  // which: 0 the pressure, 1 the density, 2 its derivative, 3 its
  // second derivative.
  mfem::real_t Eval(mfem::real_t c, int which) const;
  mfem::real_t Beyond(mfem::real_t c, int e, int end, int which) const;

  std::vector<mfem::real_t> c_, rho_, d_, I_, excess_;
  mfem::real_t b_[2] = {4.0, 4.0};
};

/**
 * @brief The profile of a fluid given by its inventory: its density as a
 * function of the volume of fluid beneath it.
 *
 * This is the closure in which what is known of the fluid is not its
 * density at each level but how much of it there is at each density: a
 * decreasing function @f$R@f$ on @f$[0, |\Omega|]@f$, with
 * @f$\hat\rho = R\circ V@f$ and @f$V(c)@f$ the volume of the region
 * below the level @f$c@f$. It fixes the fluid's mass and the
 * distribution of its volume over density, is exact for an
 * incompressible fluid labelled by its density, and is the natural one
 * when a reference model gives the density against the mean radius.
 * The profile in level is then slaved to the levels' geometry, and is
 * found with the potential (SolveAtFixedInventory()).
 *
 * The object holds the inventory and the profile in level made from it
 * for the levels last given (SetLevels()). Until levels are given it is
 * the uniform fluid of the inventory's mean density, which serves a
 * first solve.
 *
 * The bulk modulus is the neutral one of the profile held. The
 * equilibrium state does not read it; the response of an incompressible
 * fluid would.
 */
class InventoryProfile : public PressureProfile {
 public:
  /** @param volume Volumes beneath, increasing from zero to the region's
   * volume.
   * @param density The density at each: decreasing. */
  InventoryProfile(std::vector<mfem::real_t> volume,
                   std::vector<mfem::real_t> density);

  /** @brief The inventory of a ball (or disc) of the radius given whose
   * density is a function of the radius, tabulated evenly in the volume
   * beneath. */
  static InventoryProfile OfRadialDensity(
      int dim, mfem::real_t radius,
      const std::function<mfem::real_t(mfem::real_t)>& density,
      int table = 2000);

  /** @brief @f$R@f$ at a volume beneath, held at its ends beyond them. */
  mfem::real_t DensityAtVolume(mfem::real_t volume) const;
  /** @brief The region's volume and the fluid's mass, by the table. */
  mfem::real_t Volume() const { return volume_.back(); }
  mfem::real_t Mass() const { return mass_; }

  /** @brief Makes the profile in level: the density at each level is
   * @f$R@f$ at the volume beneath it.
   * @param levels Increasing.
   * @param volume_below The volume of the region below each. */
  void SetLevels(const std::vector<mfem::real_t>& levels,
                 const std::vector<mfem::real_t>& volume_below);
  bool HasLevels() const { return static_cast<bool>(by_level_); }
  /** @brief The profile in level held; SetLevels() first. */
  const TabulatedProfile& ByLevel() const { return *by_level_; }

  mfem::real_t Pressure0(mfem::real_t c) const override;
  mfem::real_t Density(mfem::real_t c) const override;
  mfem::real_t DensityDerivative(mfem::real_t c) const override;
  mfem::real_t DensitySecondDerivative(mfem::real_t c) const override;
  mfem::real_t BulkModulus(mfem::real_t c) const override;

 private:
  std::vector<mfem::real_t> volume_, density_, slope_;
  mfem::real_t mass_ = 0.0;
  std::unique_ptr<TabulatedProfile> by_level_;
};

}  // namespace Calidore
