/**
 * @file hydrostatic_figure.hpp
 * @brief The hydrostatic figure of a body treated as a fluid throughout:
 * the shape, as a mapping of a spherical reference body, in which every
 * surface of constant density is a level surface of the geopotential.
 *
 * The reference body is a ball (a disc in two dimensions) whose density
 * @f$\rho_0@f$ is a function of the radius, with jumps at the boundaries
 * of its layers, and the body is its image under a radial mapping
 * @f[
 *   \boldsymbol\xi(\mathbf x) = \bigl(r + h(r, \hat{\mathbf x})\bigr)\,
 *   \hat{\mathbf x},
 * @f]
 * each particle keeping its density. The body is hydrostatic when the
 * geopotential pulled back to the reference, the gravitational potential
 * of the mapped body and an applied one (the centrifugal potential of a
 * rotating body, a tidal potential),
 * @f$U = \zeta + \psi\circ\boldsymbol\xi@f$, is a function of the radius
 * alone. That leaves the part of @f$h@f$ that is constant on each sphere
 * free, and the closure fixes it: here each sphere keeps the volume
 * within it, so that the mapping moves no mass between the surfaces of
 * constant density (the inventory of the fluid is the reference's; for a
 * shape that is nearly a sphere this is, to first order, each surface
 * keeping its mean radius).
 *
 * **The mapping.** @f$h = \sum_i c_i(r)\,Y_i(\hat{\mathbf x})@f$ over
 * surface harmonics, each @f$c_i@f$ a polynomial in the radius on each
 * layer (by its values at the layer's Chebyshev points, the ends shared
 * between layers: continuous, with a slope that may jump where the
 * density does; on the innermost layer the points crowd towards its top
 * only, not towards the centre), zero at the centre, and tapered
 * linearly to nothing
 * across the buffer outside the body. Its deformation gradient is exact.
 *
 * **Level matching.** With the mapping given, the gravitational
 * potential is one linear solve on the mapped body
 * (EquilibriumPotential with the mapping). Its harmonic parts on the
 * reference spheres, @f$U_i(r)@f$, are found by projection, and each
 * @f$c_i@f$, @f$i \ne 0@f$, is moved by @f$-U_i/g@f$, with @f$g@f$ the
 * gravity of the reference (of the mass within each sphere, with the
 * mean radial derivative of the applied potential): every point is
 * moved along the radius to where its sphere's mean level is, to first
 * order. The gravity only sizes the step, and the reference's is smooth
 * where a derivative of the computed potential is not. Then each
 * sphere's volume is restored by the part that is constant on it.
 * Where the density is uniform through a layer only its boundaries are
 * matched (HydrostaticFigureOptions::uniform_layers). The
 * step ignores the change of the potential that the new shape makes,
 * so the iteration converges linearly, by about one half for an
 * Earth-like body, and is accelerated by Anderson's mixing. Its fixed
 * point solves the equations of a radial mapping, Poisson's equation on
 * the mapped body and the level condition, as the mapping's basis can
 * state the second: the level's projection on the radial polynomials
 * and the harmonics kept has no part that varies over a matched sphere.
 * What is left of the level's variation is the discretisation's error,
 * and falls with the mesh; harmonics that are not kept are not seen.
 */

#pragma once

#include <functional>
#include <memory>
#include <vector>

#include "mfem.hpp"
#include "Calidore/equilibrium_potential.hpp"
#include "Calidore/mappings.hpp"
#include "Calidore/spherical_harmonics.hpp"

namespace Calidore {

/**
 * @brief A radial mapping of a layered ball by surface harmonics:
 * @f$\boldsymbol\xi = (r + h)\,\hat{\mathbf x}@f$,
 * @f$h = \sum_i c_i(r)\,Y_i(\hat{\mathbf x})@f$. See the file's
 * description.
 */
class RadialHarmonicMapping : public Diffeomorphism {
 public:
  /**
   * @param dim Two or three.
   * @param boundaries The layers' boundaries, from zero to the body's
   * radius.
   * @param r_outer The radius at and beyond which the mapping is the
   * identity; above the body's.
   * @param max_degree Of the surface harmonics.
   * @param harmonics The harmonics that take part, by their indices in
   * SurfaceHarmonics(dim, max_degree); empty is all of them. The
   * constant one is always included.
   * @param radial_degree The degree of the polynomial in the radius on
   * each layer.
   */
  RadialHarmonicMapping(int dim, std::vector<mfem::real_t> boundaries,
                        mfem::real_t r_outer, int max_degree,
                        std::vector<int> harmonics = {},
                        int radial_degree = 6);

  /** @brief The layer of each domain attribute (from zero; a negative
   * entry is the buffer). With it a point's layer is its element's, which
   * a quadrature point a hair across a curved interface cannot get
   * wrong; without it the layer is by the radius. */
  void SetLayerOfAttribute(const mfem::Array<int>& layer_of_attribute);

  int Layers() const { return static_cast<int>(boundaries_.size()) - 1; }
  int RadialDegree() const { return degree_; }
  /** @brief The radial nodes: Layers() * RadialDegree() + 1 of them. */
  const std::vector<mfem::real_t>& Nodes() const { return nodes_; }
  /** @brief The harmonics taking part, as indices of Harmonics(). */
  const std::vector<int>& Active() const { return active_; }
  const SurfaceHarmonics& Harmonics() const { return basis_; }
  mfem::real_t BodyRadius() const { return boundaries_.back(); }
  mfem::real_t OuterRadius() const { return r_outer_; }

  /** @brief The coefficients: node by active harmonic. */
  mfem::DenseMatrix& Coefficients() { return c_; }
  const mfem::DenseMatrix& Coefficients() const { return c_; }

  /** @brief @f$h@f$ at a radius in the body and a direction. */
  mfem::real_t Shift(mfem::real_t r, const mfem::Vector& direction) const;

  /** @brief The values at a radius of the Lagrange polynomials of the
   * layer's nodes, and the index of the layer's first node. */
  int RadialBasis(mfem::real_t r, int layer, mfem::Vector& values,
                  mfem::Vector* derivatives = nullptr) const;
  /** @brief The layer of a radius in the body; the outer layer beyond. */
  int LayerOf(mfem::real_t r) const;
  /** @brief The layer of an element, by its attribute when the table was
   * given and its radius otherwise; negative in the buffer. */
  int LayerOf(mfem::ElementTransformation& T, mfem::real_t r) const;

  /** @brief The derivative in the radius of a function given at the
   * nodes, at the nodes: one-sided on each layer and averaged where two
   * layers meet. */
  void NodalDerivative(const mfem::Vector& values, mfem::Vector& d) const;

  void Eval(mfem::Vector& V, mfem::ElementTransformation& T,
            const mfem::IntegrationPoint& ip) override;
  void EvalGradient(mfem::DenseMatrix& F, mfem::ElementTransformation& T,
                    const mfem::IntegrationPoint& ip) override;

 private:
  // h, its radial derivative and its surface gradient (over the radius)
  // at a point of the mesh.
  void At(const mfem::Vector& x, int layer, mfem::real_t& h, mfem::real_t* dh,
          mfem::Vector* tangential) const;

  int dim_;
  std::vector<mfem::real_t> boundaries_;
  mfem::real_t r_outer_;
  SurfaceHarmonics basis_;
  std::vector<int> active_;
  int degree_;
  std::vector<mfem::real_t> nodes_, weights_;
  mfem::Array<int> layer_of_attribute_;
  mfem::DenseMatrix c_;
  mutable mfem::Vector x_, Y_, radial_, radial_d_, at_;
  mutable mfem::DenseMatrix gradY_;
};

/** @brief Options of a HydrostaticFigure. */
struct HydrostaticFigureOptions {
  /// The degree of the surface harmonics of the shape.
  int max_degree = 4;
  /// The harmonics taking part, by index in SurfaceHarmonics(dim,
  /// max_degree); empty is all. A rotation about the last axis moves the
  /// zonal ones of even degree only.
  std::vector<int> harmonics;
  /// The degree of the shape's polynomials in the radius on each layer.
  /// The shape cannot be found more finely than the mesh carries the
  /// potential: no more than about the number of elements across a layer.
  int radial_degree = 6;
  /// The layers whose density is uniform, one entry for each layer
  /// (empty: none). Inside such a layer no surface carries a density of
  /// its own, its levels do not matter, and the shape there is a gauge:
  /// only the layer's boundaries are matched to levels, and between them
  /// the shape is their linear blend in the radius. This spares the
  /// iteration the levels it cannot find well and need not.
  std::vector<int> uniform_layers;
  /// The iteration stops when the shape changes by less than this, as a
  /// fraction of the body's radius.
  mfem::real_t rel_tol = 1e-10;
  int max_iterations = 60;
  int anderson_depth = 6;
  /// The degree of the DtN operator of the potential's solve.
  int dtn_degree = 8;
  /// 1 prints each iteration on the root.
  int print_level = 0;
};

/** @brief The record of HydrostaticFigure::Solve(). */
struct HydrostaticFigureReport {
  bool converged = false;
  int iterations = 0;
  /// The shape's change at each iteration, over the body's radius.
  std::vector<mfem::real_t> changes;
  /// The level misfit before each iteration: the greatest distance, over
  /// the nodes and the harmonics, by which a sphere's image is off its
  /// mean level, over the body's radius.
  std::vector<mfem::real_t> misfits;
};

/**
 * @brief The hydrostatic figure of a layered fluid body under an applied
 * potential, by level matching. See the file's description.
 *
 * Serial or parallel by the space given.
 */
class HydrostaticFigure {
 public:
  /**
   * @param fes The potential's space, on a mesh of the reference ball
   * and its buffer, with a spherical outer boundary and the layers'
   * boundaries on element faces.
   * @param rho0 The density on the reference, a function of the radius
   * on each layer and zero in the buffer; not owned.
   * @param boundaries The layers' boundaries, from zero to the body's
   * radius.
   * @param layer_of_attribute The layer of each domain attribute (from
   * zero); negative for the buffer.
   * @param r_outer The radius of the outer sphere.
   */
  HydrostaticFigure(mfem::FiniteElementSpace& fes, mfem::Coefficient& rho0,
                    std::vector<mfem::real_t> boundaries,
                    const mfem::Array<int>& layer_of_attribute,
                    mfem::real_t r_outer, mfem::real_t G,
                    HydrostaticFigureOptions options = {});
  ~HydrostaticFigure();

  /** @brief The applied potential, a function of the position in space:
   * the centrifugal potential @f$-\Omega^2 s^2/2@f$ of a rotating body.
   * Before the solve. */
  void SetAppliedPotential(std::function<mfem::real_t(const mfem::Vector&)> psi);

  /** @brief The iteration, from the shape held (the sphere at first).
   * True when it converged. */
  [[nodiscard]] bool Solve();
  const HydrostaticFigureReport& Report() const { return report_; }

  /** @brief The shape. */
  RadialHarmonicMapping& Mapping() { return *map_; }
  /** @brief The gravitational potential of the mapped body, held on the
   * mesh: of the last solve. */
  const mfem::GridFunction& Potential() const;
  /** @brief The mean geopotential at the radial nodes, of the last
   * solve: the level of each reference sphere. */
  const mfem::Vector& Levels() const { return levels_; }
  /** @brief The level of the reference sphere of a radius in the body:
   * the interpolant of Levels(). */
  mfem::real_t Level(mfem::real_t r) const;
  /** @brief The profile of a layer as a fluid's: the density given, a
   * function of the reference radius, against the level of each sphere,
   * tabulated evenly in the square of the radius. It is what the layer
   * hands to the classes that take a fluid by its profile
   * (EquilibriumPotential), with which the figure is their equilibrium
   * state. The level must rise through the layer. */
  TabulatedProfile Profile(
      int layer, const std::function<mfem::real_t(mfem::real_t)>& density,
      int table = 400) const;
  /** @brief The gravity that sizes the steps, at the radial nodes: the
   * reference's, with the applied potential's mean radial derivative. */
  const mfem::Vector& Gravity() const { return gravity_; }

 private:
  // One sweep: from the shape's coefficients, the level-matched ones.
  void Sweep(const mfem::Vector& shape, mfem::Vector& matched,
             mfem::real_t& misfit);
  void SolvePotential();
  void AssembleMass();
  void ReferenceGravity();
  void RestoreVolumes();

  mfem::FiniteElementSpace* fes_;
  mfem::Coefficient* rho0_;
  mfem::Array<int> layer_of_attribute_;
  mfem::real_t G_;
  HydrostaticFigureOptions options_;
  HydrostaticFigureReport report_;
  int dim_;
  std::unique_ptr<RadialHarmonicMapping> map_;
  std::unique_ptr<JacobianCoefficient> jacobian_;
  std::unique_ptr<mfem::ProductCoefficient> rho_mesh_;
  std::function<mfem::real_t(const mfem::Vector&)> psi_;
  std::unique_ptr<EquilibriumPotential> potential_;
  std::unique_ptr<mfem::DenseMatrixInverse> mass_inverse_;
  mfem::DenseMatrix mass_;
  mfem::Vector levels_, gravity_;
  // Directions and weights of the rule on the unit sphere, and the
  // harmonics there.
  mfem::DenseMatrix directions_, sphere_Y_;
  mfem::Vector sphere_weights_;
};

}  // namespace Calidore
