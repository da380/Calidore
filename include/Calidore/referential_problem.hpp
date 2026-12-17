/**
 * @file referential_problem.hpp
 * @brief The general linearised referential problem: quasi-static
 * elasticity about an arbitrarily pre-stressed equilibrium of a general
 * reference body, with referential self-gravity.
 */

#pragma once

#include <array>
#include <list>
#include <memory>
#include <vector>

#include "mfem.hpp"
#include "Calidore/bilininteg.hpp"
#include "Calidore/bordered.hpp"
#include "Calidore/centrifugal.hpp"
#include "Calidore/coefficient.hpp"
#include "Calidore/fluid_forms.hpp"
#include "Calidore/level_border.hpp"
#include "Calidore/mappings.hpp"
#include "Calidore/null_space.hpp"
#include "Calidore/poisson.hpp"
#include "Calidore/quasi_static_problem.hpp"
#include "Calidore/equilibrium_potential.hpp"
#include "Calidore/rheology.hpp"
#include "Calidore/submesh.hpp"

namespace Calidore {

/**
 * @brief A prescribed radial vacuum-extension operator @f$E@f$: buffer
 * displacement vdofs from body displacement vdofs.
 *
 * Buffer dofs shared with the body (the @f$\partial B@f$ trace) copy their
 * body values exactly (through the SubMesh dof pairing), so
 * @f$u_{\mathrm{ext}}|_{\partial B} = u|_{\partial B}@f$ holds to
 * round-off. Interior buffer nodes at radius @f$r@f$ take the tapered
 * radial interpolation @f$t(r)\,u(x_s)@f$ with
 * @f$t = ((r_{\mathrm{out}} - r)/(r_{\mathrm{out}} - r_b))^p\,
 * (r/r_b)^q@f$, @f$p@f$ = @p taper_power (default 1) and @f$q@f$ =
 * @p radial_power (default 0), and @f$x_s@f$ the radial projection onto
 * the body
 * surface (pulled inside by @p pullback for robust point location; the
 * interior rule is a gauge choice, so the pull-back is harmless). Any
 * other smooth extension is an equally valid gauge: agreement of
 * observables between two @f$E@f$s is a gauge-invariance test.
 *
 * The taper is a gauge in the continuum and a matter of accuracy on a
 * mesh. The referential potential in the buffer carries
 * @f$\mathbf U\cdot\nabla\Phi_0@f$, the taper times the background
 * gravity, which falls as @f$r^{-(d-1)}@f$; a buffer that is one element
 * across, as a thin one is however fine the mesh on the surface, must
 * represent that product. With @f$p = 2@f$ (once the default) its third
 * derivative is about @f$12/T^2@f$ for a buffer of thickness @f$T@f$, and
 * the load Love numbers of a homogeneous ball at order 2 carried an error
 * of 1e-2 that the mesh did not reduce; with @f$p = 1@f$, 1e-3. With
 * @f$p = 1@f$ and @f$q = d - 1@f$ the product is linear in the radius.
 * For @f$p > 1@f$ the slope @f$t'@f$ vanishes at the outer (DtN) sphere
 * as well, and the pulled-back Laplacian is the plain one there
 * (@f$a = 1@f$): the linear problems do not need it, their natural flux
 * at the sphere being the physical one for any taper that vanishes
 * there.
 *
 * Both spaces must share the body space's FiniteElementCollection object
 * and live on SubMeshes of one parent. Serial.
 */
std::unique_ptr<mfem::SparseMatrix> NewRadialVacuumExtension(
    mfem::FiniteElementSpace& body_fes, mfem::FiniteElementSpace& buffer_fes,
    mfem::real_t r_body, mfem::real_t r_outer, mfem::real_t taper_power = 1.0,
    mfem::real_t pullback = 0.999, mfem::real_t radial_power = 0.0);

#ifdef MFEM_USE_MPI
/**
 * @brief Parallel radial vacuum extension on true dofs: trace rows through
 * NewSubMeshPairingTrueDofMatrix (cross-rank), interior rows through a
 * query–reply exchange (surface projections gathered to every rank, each
 * locating what its local body elements contain and replying with
 * global-column interpolation rows; unresolved points retry at smaller
 * radii, as in serial). Semantics as the serial overload.
 */
std::unique_ptr<mfem::HypreParMatrix> NewRadialVacuumExtension(
    mfem::ParFiniteElementSpace& body_fes,
    mfem::ParFiniteElementSpace& buffer_fes, mfem::real_t r_body,
    mfem::real_t r_outer, mfem::real_t taper_power = 1.0,
    mfem::real_t pullback = 0.999, mfem::real_t radial_power = 0.0);
#endif

/**
 * @brief A prescribed radial fluid-extension operator @f$E@f$: fluid
 * displacement vdofs from solid displacement vdofs — the smooth
 * solid-side extension @f$\tilde v@f$ of the gauged gravity treatment
 * for slipping interfaces, for a fluid CORE inside a solid
 * shell.
 *
 * Fluid dofs shared with the solid (the interface trace @f$\Sigma@f$)
 * copy their solid values exactly through the SubMesh dof pairing, so
 * @f$\tilde v|_\Sigma = v_s|_\Sigma@f$ holds to round-off — the property
 * the mismatch @f$w = v_f - \tilde v@f$ and the vanishing lemmas rely
 * on. Interior fluid nodes at radius @f$r@f$ take
 * @f$t(r)\,v_s(x_\Sigma)@f$ with @f$t = (r/r_c)^p@f$, @f$p@f$ =
 * @p taper_power (vanishing at the centre, where the radial direction is
 * undefined; centre nodes keep zero rows) and @f$x_\Sigma@f$
 * the radial projection onto the interface, pushed slightly outward
 * into the solid by @p pushout for robust point location. The interior
 * rule is a gauge choice: agreement of observables between two
 * @f$E@f$s is a gauge-invariance test. The extension is one-sided:
 * with @p r_inner above zero the taper is
 * @f$((r - r_i)/(r_c - r_i))^p@f$, vanishing at an inner sphere, which
 * is the outer wall's part of a fluid shell's continuation
 * (NewRadialContinuation() with
 * RadialContinuationOptions::inner_wall_radius adds the inner wall's).
 *
 * Both spaces must share the solid space's FiniteElementCollection
 * object and live on SubMeshes of one parent. Returns fluid vsize by
 * solid vsize. Serial.
 */
std::unique_ptr<mfem::SparseMatrix> NewRadialFluidExtension(
    mfem::FiniteElementSpace& solid_fes, mfem::FiniteElementSpace& fluid_fes,
    mfem::real_t r_interface, mfem::real_t taper_power = 2.0,
    mfem::real_t pushout = 1.001, mfem::real_t r_inner = 0.0);

#ifdef MFEM_USE_MPI
/**
 * @brief Parallel radial fluid extension on true dofs: trace rows through
 * NewSubMeshPairingTrueDofMatrix (cross-rank), interior rows through the
 * same query–reply exchange as the parallel vacuum extension, with the
 * interface projections pushed *outward* into the solid (retry factors
 * above one, mirroring the serial overload). Semantics as the serial
 * overload; returns fluid true dofs by solid true dofs.
 */
std::unique_ptr<mfem::HypreParMatrix> NewRadialFluidExtension(
    mfem::ParFiniteElementSpace& solid_fes,
    mfem::ParFiniteElementSpace& fluid_fes, mfem::real_t r_interface,
    mfem::real_t taper_power = 2.0, mfem::real_t pushout = 1.001,
    mfem::real_t r_inner = 0.0);
#endif

/** @brief Options of NewRadialContinuation(). */
struct RadialContinuationOptions {
  /// The power of the buffer's taper, as NewRadialVacuumExtension()'s.
  mfem::real_t taper_power = 1.0;
  /// The buffer's taper times this power of the radius over the body's,
  /// as NewRadialVacuumExtension()'s: the space dimension less one
  /// matches the background gravity's fall across the buffer.
  mfem::real_t radial_power = 0.0;
  /// The power of the cavity's taper, as NewRadialFluidExtension()'s: it
  /// vanishes at the centre, where a power below two leaves the
  /// continued field with a kink.
  mfem::real_t cavity_taper_power = 2.0;
  /// As NewRadialVacuumExtension()'s, for the buffer.
  mfem::real_t pullback = 0.999;
  /// As NewRadialFluidExtension()'s, for the cavity.
  mfem::real_t pushout = 1.001;
  /// Continue the wall's rigid motion rigidly through the cavity and
  /// taper only the rest: with @f$R[u]@f$ the rigid motion nearest the
  /// wall's nodal values (least squares over the wall's nodes),
  /// @f$E u = R[u] + E_0(u - R[u])@f$ in the cavity, @f$E_0@f$ the
  /// tapered rule. A translation of the wall then moves the cavity with
  /// it and does not squeeze its centre. The rows of the cavity's nodes
  /// are dense in the wall's dofs: every one of them holds every wall
  /// dof.
  bool rigid_cavity = false;
  /// The cavity is a shell between two walls of the body, this the
  /// radius of the inner one (zero: an enclosed cavity). A node of the
  /// shell then takes the two walls' displacements at its radial
  /// projections onto them, weighted linearly in the radius between
  /// them:
  /// @f$E u = a\,u(x_c) + (1 - a)\,u(x_i)@f$,
  /// @f$a = (r - r_i)/(r_c - r_i)@f$. A rigid motion common to the two
  /// walls is continued rigidly (a rotation to the projections' small
  /// push into the solids). Not with rigid_cavity; the cavity's taper
  /// power is not used.
  mfem::real_t inner_wall_radius = 0.0;
};

/**
 * @brief One prescribed continuation @f$E@f$ of the displacement over
 * everything that is not the body: an enclosed cavity inside a wall of
 * radius @p r_wall and the buffer outside the surface of radius
 * @p r_body, as one operator from the body's vdofs to those of a space on
 * the SubMesh of the cavity's and the buffer's attributes together.
 *
 * A node of the buffer follows NewRadialVacuumExtension()'s rule and a
 * node of the cavity NewRadialFluidExtension()'s (or the rigid rule of
 * RadialContinuationOptions::rigid_cavity); the trace on the wall and on
 * the surface is copied. The classes that take a prescribed continuation
 * over a buffer take this one in its place and then carry the field
 * energy of the cavity and the buffer together, a cavity being a region
 * that, like the buffer, has no displacement of its own. The interior
 * rules are a gauge, as for the two builders this is made of.
 *
 * @param cavity_attributes The parent's domain attributes of the cavity;
 * the complement's others are the buffer.
 *
 * Both spaces must share the body space's FiniteElementCollection object
 * and live on SubMeshes of one parent. Returns complement vsize by body
 * vsize. Serial.
 */
std::unique_ptr<mfem::SparseMatrix> NewRadialContinuation(
    mfem::FiniteElementSpace& body_fes,
    mfem::FiniteElementSpace& complement_fes,
    const mfem::Array<int>& cavity_attributes, mfem::real_t r_wall,
    mfem::real_t r_body, mfem::real_t r_outer,
    const RadialContinuationOptions& options = {});

#ifdef MFEM_USE_MPI
/** @brief Parallel overload on true dofs; semantics as in serial. */
std::unique_ptr<mfem::HypreParMatrix> NewRadialContinuation(
    mfem::ParFiniteElementSpace& body_fes,
    mfem::ParFiniteElementSpace& complement_fes,
    const mfem::Array<int>& cavity_attributes, mfem::real_t r_wall,
    mfem::real_t r_body, mfem::real_t r_outer,
    const RadialContinuationOptions& options = {});
#endif

/**
 * @brief The symmetrised slip-interface pressure blocks: with @f$G@f$ the
 * one-sided kernel of SlipInterfacePressureIntegrator assembled on the solid
 * side, the pairing @f$J@f$, the sum map @f$S = [I, J]@f$ and the jump
 * map @f$D = [I, -J]@f$, the interface bilinear form on the broken pair
 * @f$(u_s, u_f)@f$ is
 * @f[
 *   B_\Sigma = -\tfrac12\,(S^T G D + D^T G^T S),
 * @f]
 * the minus because @f$G@f$ is assembled with the SOLID submesh's
 * outward boundary normal, which is @f$-N@f$ of the derivation
 * (@f$N@f$ out of the fluid) — pinned by the discrete-vs-quadrature
 * cross-check of TestSlipInterface. Returned as four blocks in the
 * (solid, fluid) ordering; @f$B@f$ is symmetric, and it annihilates
 * welded pairs in the quadratic-form sense.
 */
struct SlipInterfaceBlocks {
  std::unique_ptr<mfem::SparseMatrix> ss, sf, fs, ff;
};

/**
 * @param fes_s The solid-side shadow space (SubMeshDofInjection).
 * @param J The dof pairing (solid vdofs x fluid vdofs,
 * NewSubMeshPairingMatrix).
 * @param interface_marker Boundary attributes of @f$\Sigma@f$ on the
 * solid SubMesh.
 * @param pi The referential pressure on the interface.
 * @param map The equilibrium mapping (Nanson normal); pass an
 * IdentityDiffeomorphism at @f$\varphi_e = \mathrm{id}@f$. Serial.
 */
SlipInterfaceBlocks NewSlipInterfaceMatrix(
    mfem::FiniteElementSpace& fes_s, const mfem::SparseMatrix& J,
    const mfem::Array<int>& interface_marker, mfem::Coefficient& pi,
    Diffeomorphism& map);

#ifdef MFEM_USE_MPI
/** @brief The slip-interface blocks on true dofs. */
struct ParSlipInterfaceBlocks {
  std::unique_ptr<mfem::HypreParMatrix> ss, sf, fs, ff;
};

/**
 * @brief Parallel overload of NewSlipInterfaceMatrix: the one-sided
 * kernel is assembled by a ParBilinearForm on the solid side and the
 * blocks are formed by hypre products with the true-dof pairing
 * @p J (NewSubMeshPairingTrueDofMatrix, solid x fluid). Semantics and
 * the normal-convention minus as the serial builder.
 */
ParSlipInterfaceBlocks NewSlipInterfaceMatrix(
    mfem::ParFiniteElementSpace& fes_s, const mfem::HypreParMatrix& J,
    const mfem::Array<int>& interface_marker, mfem::Coefficient& pi,
    Diffeomorphism& map);
#endif

/**
 * @brief The symmetrised broken-@f$\zeta@f$ gravity interface blocks.
 * With @f$G_A@f$ the one-sided
 * vector kernel of
 * SlipInterfaceGravityIntegrator and @f$M_q@f$ the one-sided
 * scalar--vector kernel of SlipInterfaceGravityScalarIntegrator, both
 * assembled on the solid side, the polarised form on the broken pairs
 * @f$(u_s, u_f)@f$, @f$(\zeta_s, \zeta_f)@f$ is
 * @f[
 *   G_\Sigma = \tfrac12\,(S^T G_A D + D^T G_A^T S)
 *   \;+\; \Bigl[\tfrac12\,D^T M_q S_\zeta + \text{transpose}\Bigr],
 * @f]
 * with @f$S = [I, J]@f$, @f$D = [I, -J]@f$ on the vector pairing and
 * @f$S_\zeta = [I, J_\zeta]@f$ on the scalar pairing. The signs are
 * PLUS here (against B_Sigma's minus): the solid-side normal is
 * @f$-N@f$ of the derivation and both @f$\boldsymbol{\nu}@f$-linear
 * coefficients flip with it, cancelling the slip-slot minus of
 * @f$\mathbf{s} = -F_e^{-1}\jump{\mathbf{v}}@f$ — pinned by the
 * discrete-vs-quadrature cross-check of TestSlipInterface.
 *
 * Vector–vector blocks in the (solid, fluid) ordering; the vz blocks
 * are the (vector-row, scalar-column) rectangles, the (scalar, vector)
 * blocks being their transposes. The full quadratic form on
 * @f$(v, \zeta)@f$ is @f$v^T [vv] v + 2\, v^T [vz] \zeta@f$.
 */
struct SlipGravityInterfaceBlocks {
  std::unique_ptr<mfem::SparseMatrix> ss, sf, fs, ff;
  std::unique_ptr<mfem::SparseMatrix> vz_ss, vz_sf, vz_fs, vz_ff;
};

/**
 * @param fes_s The solid-side vector shadow space.
 * @param fes_zs The solid-side scalar space (same mesh and collection).
 * @param J The vector dof pairing (solid vdofs x fluid vdofs).
 * @param Jz The scalar dof pairing (solid dofs x fluid dofs).
 * @param interface_marker Boundary attributes of @f$\Sigma@f$ on the
 * solid SubMesh.
 * @param grad_zeta0 The referential @f$\nabla\zeta^0@f$ on the
 * interface.
 * @param G The gravitational constant.
 * @param map The equilibrium mapping. Serial.
 */
SlipGravityInterfaceBlocks NewSlipGravityInterfaceMatrix(
    mfem::FiniteElementSpace& fes_s, mfem::FiniteElementSpace& fes_zs,
    const mfem::SparseMatrix& J, const mfem::SparseMatrix& Jz,
    const mfem::Array<int>& interface_marker,
    mfem::VectorCoefficient& grad_zeta0, mfem::real_t G, Diffeomorphism& map);

#ifdef MFEM_USE_MPI
/** @brief The broken-@f$\zeta@f$ gravity interface blocks on true dofs. */
struct ParSlipGravityInterfaceBlocks {
  std::unique_ptr<mfem::HypreParMatrix> ss, sf, fs, ff;
  std::unique_ptr<mfem::HypreParMatrix> vz_ss, vz_sf, vz_fs, vz_ff;
};

/**
 * @brief Parallel overload of NewSlipGravityInterfaceMatrix: kernels
 * assembled by Par(Mixed)BilinearForm on the solid side, blocks formed
 * by hypre products with the true-dof pairings. Semantics and sign
 * conventions as the serial builder.
 */
ParSlipGravityInterfaceBlocks NewSlipGravityInterfaceMatrix(
    mfem::ParFiniteElementSpace& fes_s, mfem::ParFiniteElementSpace& fes_zs,
    const mfem::HypreParMatrix& J, const mfem::HypreParMatrix& Jz,
    const mfem::Array<int>& interface_marker,
    mfem::VectorCoefficient& grad_zeta0, mfem::real_t G, Diffeomorphism& map);
#endif

/**
 * @brief The constitutive state of the linearised referential problem as a
 * Rheology: the second elastic tensor @f$\hat C@f$ at equilibrium (Mandel,
 * classical symmetries), the second Piola–Kirchhoff equilibrium stress
 * @f$\mathbf{S}_e@f$, and the equilibrium mapping @f$\varphi_e@f$. Its
 * stiffness is the total-Lagrangian split
 * MaterialStiffnessIntegrator + GeometricStiffnessIntegrator.
 * No branches: the rheology is
 * purely elastic and relaxation weights are no-ops.
 *
 * All inputs are non-owning and must outlive the rheology. Remember the
 * moduli convention: @f$\hat C@f$ is the *bare* tensor
 * (BareElasticTensorCoefficient converts seismological moduli).
 *
 * The tensor may be given without its major symmetry (@p symmetric
 * false), as the tangent of a law whose stress has no energy is: the
 * stiffness is then assembled as it is, rows the test function's, and
 * SymmetricStiffness() says so to the problem that solves with it.
 */
class ReferentialElasticRheology : public Rheology {
 public:
  ReferentialElasticRheology(int dim, mfem::MatrixCoefficient& C,
                             mfem::MatrixCoefficient& S_e,
                             Diffeomorphism& phi_e, bool symmetric = true);

  int SpaceDim() const override { return dim_; }
  int NumBranches() const override { return 0; }
  mfem::Coefficient& RelaxationTime(int k) const override;
  const RelaxationLaw* Law(int k) const override;
  bool TraceFreeInternalVariables() const override { return true; }
  void BranchModulus(int k, mfem::ElementTransformation& T,
                     const mfem::IntegrationPoint& ip,
                     mfem::DenseMatrix& Ck) const override;
  /** @brief The Mandel tensor @f$\hat C@f$ (the equilibrium-mapping
   * weighting is the integrator's business, not the modulus'). */
  void UnrelaxedModulus(mfem::ElementTransformation& T,
                        const mfem::IntegrationPoint& ip,
                        mfem::DenseMatrix& CU) const override;
  std::unique_ptr<ElasticStiffness> MakeStiffness() const override;

  mfem::MatrixCoefficient& ElasticTensor() const { return *C_; }
  mfem::MatrixCoefficient& EquilibriumStress() const { return *S_; }
  /** @brief Never null here: the rheology always carries a mapping
   * (identity for a natural reference state). */
  Diffeomorphism* EquilibriumMapping() const override { return map_; }
  bool SymmetricStiffness() const override { return symmetric_; }

 private:
  int dim_;
  mfem::MatrixCoefficient* C_;
  mfem::MatrixCoefficient* S_;
  Diffeomorphism* map_;
  bool symmetric_;
};

/**
 * @brief The linearised quasi-static problem of a self-gravitating,
 * arbitrarily pre-stressed elastic body in the fully referential
 * formulation: both the displacement and
 * the potential perturbation @f$\zeta^1@f$ are referential fields on the
 * fixed reference body.
 *
 * **Reference state.** The class takes the general constitutive state
 * @f$(\hat C, \mathbf{S}_e, \varphi_e)@f$ through its
 * ReferentialElasticRheology: hydrostatic (@f$\mathbf{S}_e = -p_0 I@f$)
 * and natural (@f$\varphi_e = \mathrm{id}@f$; Al-Attar & Crawford 2016)
 * reference states are special *values*, not special cases of the code.
 * The mixed formulation (mixed_problem.hpp) requires both restrictions;
 * this class is where they are lifted.
 *
 * **Geometry.** As for LinearQuasiStaticMixedSelfGravitatingProblem: the body
 * on a (Par)SubMesh of a ball whose outer boundary carries the DtN
 * condition; the displacement @f$u@f$ on the SubMesh, the *referential*
 * potential perturbation @f$\zeta^1@f$ on the ball. The reference body is
 * fixed; the physics of shape lives in the equilibrium mapping
 * @f$\varphi_e@f$ (a Diffeomorphism on the ball, tapering to the identity
 * at the DtN sphere — assumed, not checked) and the referential fields.
 *
 * **Fluid regions.** Eliminated hydrostatic fluid regions (FluidRegion,
 * Treatment::Full only) are taken on the mixed class's geometry: parent
 * attributes outside the displacement SubMesh, the referential fluid
 * density on the parent. They source the background potential
 * @f$\zeta^0@f$. Their perturbation terms — the fluid mass term F1 in
 * @f$\phi^1 = \zeta^1 - (Eu)\cdot\nabla\Phi_0@f$ through the prescribed
 * radial extension, the wall terms F2/F3, the follower load at
 * @f$\pi = p^0@f$ and the level border — are the construction steps of
 * the referential closure, and Solve() refuses a fluid
 * problem until they are assembled.
 *
 * **Weak form** (with
 * @f$a_e = J_e F_e^{-1} F_e^{-T}@f$, @f$\mathbf{g}_0 = \nabla\zeta^0@f$):
 * @f[
 *   \int_B \langle \hat C\,\widehat{\mathrm{sym}(F_e^TDu)},
 *     \widehat{\mathrm{sym}(F_e^TDv)}\rangle
 *   + \mathbf{S}_e : (Du^T Dv)
 *   + \tfrac{1}{8\pi G}\langle a''(u,v)\mathbf{g}_0, \mathbf{g}_0\rangle\,dV
 *   + c(\zeta^1, v) = \ell_u(v),
 * @f]
 * @f[
 *   \tfrac{1}{4\pi G}\Bigl[\int_{B_R} \langle a_e\nabla\zeta^1,
 *     \nabla\chi\rangle + \mathrm{DtN}(\zeta^1,\chi)\Bigr]
 *   + c(\chi, u) = \ell_\zeta(\chi),
 * @f]
 * with the coupling @f$c(\zeta^1, v) = \tfrac{1}{4\pi G}\int_B
 * \langle a'(v)\mathbf{g}_0, \nabla\zeta^1\rangle@f$. The background
 * @f$\zeta^0@f$ solves the referential Poisson equation with the fixed
 * referential density (solved at construction unless supplied).
 *
 * **Loads.** A surface mass load @f$\sigma@f$ (mass per unit *referential*
 * area) loads the potential row alone,
 * @f$\ell_\zeta(\chi) = -\int_{\partial B}\sigma\chi\,dS@f$: the Eulerian
 * form's @f$-\int\sigma\nabla\Phi_0\cdot v@f$ is absorbed by the change of
 * variables. Further loads via
 * ExternalLoad() /
 * ExternalPotentialLoad() / AddForce().
 *
 * **Null space.** A rigid motion @f$z@f$ of the whole is a null vector as
 * a pair: the displacement @f$z@f$ on the body with a part in the
 * potential wherever the continuation of the displacement does not
 * reproduce the rigid motion (a prescribed vacuum extension that tapers
 * in the buffer, a fluid's cavity), @f$\zeta^z = (V_z - z)\cdot\nabla
 * \Phi@f$ with @f$V_z@f$ the continuation of @f$z@f$. Without a
 * prescribed extension, or with one that carries rigid motions, that
 * part is zero and @f$(t, 0)@f$, @f$(W\varphi_e, 0)@f$ are the null
 * vectors. The part is the potential's row of the operator solved for
 * the displacement (PotentialPartner()), and with the rate of rotation
 * an unknown the null vector has a part in the rate and the centre too.
 * By default the displacement's parts alone are projected, in the
 * true-dof inner product, which with a tapered extension removes
 * vectors that are null to the mesh's error only; SetRigidPartners()
 * projects the pairs. (2-D: the potential's constant is handled as in
 * the Eulerian class.)
 *
 * **Solver**: FGMRES on the symmetric block system by default (block
 * MINRES with SetBlockGMRES(false)), with the projected block-diagonal
 * preconditioner (AMG/GS on the displacement block and on the shifted
 * mapped Laplacian). With a rheology whose stiffness is not symmetric
 * (ReferentialElasticRheology) the displacement's block is not, the
 * rest as before: FGMRES solves it as it is, and MINRES is refused.
 * Serial and parallel in one class, as throughout.
 */
class LinearQuasiStaticReferentialSelfGravitatingProblem
    : public LinearQuasiStaticProblemBase {
 public:
  /**
   * @param fes_u Displacement space (vdim = dim), not owned: either on a
   * (Par)SubMesh of the ball (the buffer terms then need a prescribed
   * extension; see SetVacuumExtension for the alternative), or on the
   * ball itself ("ball-wide" mode): the displacement carries the gauge
   * vacuum-extension field through the buffer, the constitutive
   * coefficients must vanish there, and SetVacuumExtension() supplies its
   * regularisation.
   * @param fes_zeta Scalar referential-potential space on the parent
   * (Par)Mesh; not owned.
   * @param rheology The constitutive state (C, S_e, phi_e); must outlive
   * the problem. Its equilibrium mapping must extend over the ball and be
   * the identity at the DtN sphere.
   * @param density Referential density on the body (SubMesh); not owned.
   * @param gravitational_constant @f$G@f$ in the units of the problem.
   * @param dtn_degree Truncation degree of the DtN expansion.
   * @param background_zeta0 Optional @f$\zeta^0@f$ (projected onto
   * @p fes_zeta); solved from the densities when null.
   * @param fluids Eliminated hydrostatic fluid regions (copied; their
   * coefficients must outlive the problem), on the mixed class's
   * geometry: parent-mesh attributes outside the displacement SubMesh,
   * with the *referential* fluid density on the parent (equal to the
   * physical density at a natural reference state). Treatment::Full
   * only — the CMB-approximation ladder lives on the mixed class — and
   * SubMesh mode only (no ball-wide displacement). The regions source
   * the background potential; their perturbation terms — F1, F2, the
   * fluid halves of F3, the follower load and the level border
   * — are assembled by SetFluidPotentialGlue() and
   * SetLevelBorder(); Solve() refuses a fluid region without the glue.
   * Empty for a solid body.
   * @param gravity_rule One quadrature rule for every gravity form of
   * the class (the mapped Laplacian of the potential, the coupling and
   * the gravity-gravity term of the displacement block, on the body and
   * in the buffer) in place of each integrator's own; null keeps their
   * own. The three are the second variations of one energy,
   * @f$(1/8\pi G)\int\langle a(F)\nabla\zeta,\nabla\zeta\rangle@f$,
   * in which @f$a@f$ is a rational function of the mapping's gradient:
   * on a mapped body no rule integrates them exactly, and with one rule
   * for all of them the assembled blocks are the second variations of
   * the energy as that rule integrates it, which the finite-strain
   * problem, whose residual is read from these blocks, needs. For a mesh
   * of one element type; not built with fluid regions; not owned.
   */
  LinearQuasiStaticReferentialSelfGravitatingProblem(
      mfem::FiniteElementSpace* fes_u, mfem::FiniteElementSpace* fes_zeta,
      const ReferentialElasticRheology& rheology, mfem::Coefficient& density,
      mfem::real_t gravitational_constant, int dtn_degree,
      mfem::Coefficient* background_zeta0 = nullptr,
      const std::vector<FluidRegion>& fluids = {},
      const mfem::IntegrationRule* gravity_rule = nullptr);

  /** @brief Surface mass load @f$\sigma@f$ per referential area
   * (registered as time-dependent) on the marked boundary attributes of
   * the displacement mesh: a potential-row load only (see the class
   * notes). */
  void SetSurfaceLoad(mfem::Coefficient& sigma,
                      const mfem::Array<int>& bdr_marker);

  /**
   * @brief Tidal (applied-potential) load from the PHYSICAL gradient
   * @f$\nabla\psi@f$ of an external potential, evaluated at the
   * equilibrium-mapped position: a displacement-row load only,
   * @f$\ell_u(v) = -\int_B \tilde\rho\,(\nabla\psi\circ\varphi_e)
   * \cdot v\,dV@f$ with @f$\tilde\rho@f$ the referential density.
   * This is the whole referential statement: by the chain rule
   * @f$F_e^{-T}\nabla_X(\psi\circ\varphi_e) = (\nabla\psi)\circ
   * \varphi_e@f$, so composing analytic physical data with the mapping
   * (HarmonicExpansionGradientCoefficient takes the mapping directly) is
   * the same as differentiating the referential tidal potential — and
   * unlike the Eulerian classes nothing loads the potential row, whose
   * fluid term belongs to the mixed formulation's fluid-density unknown.
   * The centrifugal potential's force fits the same door (its
   * degree-zero @f$r^2@f$ part is not an interior harmonic, so pass its
   * gradient as plain analytic data). Registered as
   * time-dependent; call before the first AssembleForce().
   *
   * For a body that is solid throughout. Refused with an eliminated
   * FluidRegion and with a profile fluid: the potential also loads a
   * fluid, through its level, and those terms are not assembled.
   */
  void SetTidalLoad(mfem::VectorCoefficient& grad_psi);

  /**
   * @brief A potential given in space that acts on the body's matter
   * where it is: the centrifugal potential of a frame turning steadily
   * at a given rate (CentrifugalSpatialPotential), with which the
   * problem is that of a body at rest in that frame.
   *
   * The reference must be the equilibrium of that frame: the
   * background potential the equilibrium potential solved with the
   * applied one (EquilibriumPotential::SetAppliedPotential), the
   * solid's stress the equilibrium stress under it. The operator then
   * has, at the equilibrium mapping's image, the solid's
   * @f$\int\tilde\rho\,\mathbf u\cdot\nabla\nabla\psi\,\mathbf v@f$,
   * the profile fluids' terms with the level the geopotential's
   * (fluid_forms.hpp), and a surface load's weight in the potential as
   * a force, @f$-\int\sigma\,\nabla\psi\cdot\mathbf v\,dS@f$.
   *
   * The body's rigid motions are removed as without it. Under a
   * potential fixed in space they are not all null vectors (a body
   * moved off the axis, or tilted, is not in the same state), and what
   * the removal then does is hold the body in its frame: the response
   * is that at the given rate about the given axis, with no change of
   * the rotation. The change of the rotation is the rotation border's
   * business.
   *
   * Before SetProfileFluid(), SetSurfaceLoad() and the first Solve().
   * Not owned.
   */
  void SetAppliedPotential(const SpatialPotential& psi);

  /**
   * @brief With an applied potential, for a problem that is the tangent
   * of a nonlinear one: the second variation of a surface mass's
   * energy in it, @f$\int\sigma\,\mathbf u\cdot\nabla\nabla\psi\,
   * \mathbf v\,dS@f$, which is of second order in the load and no part
   * of the linear problem. After SetAppliedPotential(). With @p rule
   * the surface mass's forms are on that rule (not owned), and not on
   * each one's own: for a mass that is not smooth, an ocean's.
   */
  void SetAppliedPotentialSurfaceMass(
      mfem::Coefficient& sigma, const mfem::Array<int>& bdr_marker,
      const mfem::IntegrationRule* rule = nullptr);

  /**
   * @brief The rate of rotation as an unknown: the body free of torque,
   * its angular momentum conserved (three dimensions).
   *
   * With @f$E_\Omega@f$ the energy in a frame turning at
   * @f$\boldsymbol\Omega@f$ (SetAppliedPotential() with the centrifugal
   * potential) and @f$h@f$ the size of the angular momentum, the
   * equilibria are the stationary points of @f$E_\Omega + h|
   * \boldsymbol\Omega|@f$ in the fields and in
   * @f$\boldsymbol\Omega@f$: the rotation is then about a principal
   * axis, at @f$h@f$ over that axis's moment. This is that function's
   * second variation: the three columns of a change of
   * @f$\boldsymbol\Omega@f$ (the centrifugal loads on the solid and on
   * a profile fluid, through its level), their cross block with the
   * fluids' own border, and the block @f$-\mathbf I + (h/\Omega)(\mathbf
   * 1 - \mathbf n\otimes\mathbf n)@f$, which about a principal axis is
   * @f$\operatorname{diag}(C_3 - C_1, C_3 - C_2, -C_3)@f$: the secular
   * balance of Maitra & Al-Attar (2024), with the body's own inertia,
   * its fluids' included by their density at their levels. A surface
   * load's own inertia is the rows' data. With a profile fluid the
   * block has one more term, the change of the fluid's density with its
   * level under the change of the rate,
   * @f$\int\hat\rho'\,J\,\psi_k\psi_l@f$ (not positive), and the
   * diagonal form is that of the rest.
   *
   * The body's rigid motions are removed from the displacement as
   * before. With the rate an unknown that is a choice of frame: the
   * operator is unchanged when the configuration and
   * @f$\boldsymbol\Omega@f$ are turned together, and the solution in
   * another frame differs by such a pair. The axis is through the
   * origin unless its point is free (below).
   *
   * Calls SetAppliedPotential(); the same order of calls. Not with the
   * older rotation borders. The water load goes with it (SetWaterLoad(),
   * after this), the water's column then in the rate's rows.
   *
   * **The centre.** A body free of forces turns about an axis through
   * its centre of mass, and a load, an inner core or a fluid may move
   * that centre in the frame the displacement is given in. With
   * @p free_centre the point @f$\mathbf c@f$ the axis passes through
   * is three more unknowns (the centre of Maitra & Al-Attar's frame):
   * the function is then stationary in it as well, which puts the axis
   * through the centre of mass, @f$\mathbf A(\bar{\mathbf x} -
   * \mathbf c) = 0@f$. The potential does not hold the centre's part
   * along the axis; @f$-\tfrac12 M(\mathbf c\cdot\boldsymbol
   * \Omega)^2@f$ is added to the function to hold it at nothing.
   * Without it the axis stays where the potential has it, and a load
   * with a part of degree one is met with a centrifugal force that is
   * off by the centre's shift.
   *
   * @param psi The centrifugal potential at the reference's rate and
   * centre; not owned, and read as it is when the solver is set up.
   * @param angular_momentum @f$h@f$; zero or less takes the size of the
   * reference's own, as the mesh integrates it.
   * @param free_centre The centre as unknowns.
   * @param mass @f$M@f$ of the term that holds the centre along the
   * axis; zero or less takes the body's as the mesh integrates it.
   */
  void SetSpin(const CentrifugalSpatialPotential& psi,
               mfem::real_t angular_momentum = 0.0, bool free_centre = true,
               mfem::real_t mass = 0.0);
  /** @brief The change of the point the axis passes through, of the
   * last solve (zero without a free centre). */
  const mfem::Vector& SpinCentreChange() const { return spin_centre_; }

  /**
   * @brief The rate of rotation as an unknown in the usual theory's
   * form: a model that does not turn, with inertia given as data.
   *
   * For a spherical model, whose own inertia holds no axis, and for
   * comparison with codes that have the theory in this form. The
   * reference is the body at rest: no centrifugal potential is in the
   * operator, in a fluid's level or in a load's weight. The rate's
   * change enters as in SetSpin(), through the centrifugal loads of
   * its own change on the solid and on the profile fluids and the
   * loads' own inertia on its rows, and its block is
   * @f$\operatorname{diag}(C_3 - C_1, C_3 - C_2, -C_3)@f$ of the
   * moments given (with a profile fluid's own change of density under
   * the change of the potential). The two-model split of that theory
   * is then in the block alone. On a model that is not spherical the
   * balance of forces has a net torque and this form has no meaning
   * (use SetSpin()).
   *
   * @param psi The centrifugal potential at the rate, about the third
   * axis; not owned.
   * @param principal_moments @f$(C_1, C_2, C_3)@f$, data.
   *
   * With the water load (SetWaterLoad(), after this) the sea surface
   * follows the perturbation of the centrifugal potential and the
   * water moved is in the inertia: the usual rotational feedback on
   * sea level.
   *
   * In this form the model does not turn, and a rotation of the
   * displacement is a null vector by itself, with no change of the
   * rate to go with it: the rate's change is the same whatever frame
   * the displacement is solved in, and SpinSolutionToFrame() moves the
   * displacement and leaves it.
   */
  void SetSpinFromData(const CentrifugalSpatialPotential& psi,
                       const mfem::Vector& principal_moments);

  /** @brief The change of @f$\boldsymbol\Omega@f$ of the last solve. */
  const mfem::Vector& SpinChange() const { return spin_omega_; }
  /** @brief The data of the rate's rows (and after them the centre's,
   * with a free centre), in place of the surface loads' (for a problem
   * that is the tangent of a nonlinear one). */
  void SetSpinBorderLoad(const mfem::Vector& load) { spin_load_ = load; }
  /** @brief The rate's border as assembled (after the solver is set
   * up): its columns on the true dofs of the displacement and of the
   * potential, its own block, and its block against the profile
   * fluids' border (by their number of coefficients). The rate's three
   * come first, then with a free centre the centre's three. */
  const mfem::Vector& SpinColumnU(int k) { BuildSpinBorder(); return spin_col_u_[k]; }
  const mfem::Vector& SpinColumnZeta(int k) { BuildSpinBorder(); return spin_col_z_[k]; }
  const mfem::DenseMatrix& SpinBlock() { BuildSpinBorder(); return spin_D_; }
  const mfem::DenseMatrix& SpinProfileBlock() { BuildSpinBorder(); return spin_cross_; }
  /** @brief @f$\mathbf I\boldsymbol\Omega@f$ of the body as the mesh
   * integrates it, the solid's and the profile fluids' (no load's):
   * the angular momentum of the body at rest in the frame. */
  mfem::Vector ModelAngularMomentum();
  /**
   * @brief The last solution in the Tisserand frame of a part of the
   * solid: the frame in which that part's displacement has no net
   * rotation, @f$\int\tilde\rho\,\boldsymbol\varphi_e\times\mathbf
   * u = 0@f$ over it. For the mantle of a body with a fluid core and
   * an inner core this is the mantle's frame of Earth-rotation theory.
   *
   * The solution is moved along the null vectors: the displacement by
   * the rotation @f$\boldsymbol\theta\times\boldsymbol\varphi_e@f$
   * and the change of the rate by @f$\boldsymbol\theta\times
   * \boldsymbol\Omega@f$, whose axial part is the same in every
   * frame. With the usual theory's form (SetSpinFromData()) the null
   * vector is the displacement's rotation alone, and the change of the
   * rate is left. The potential is moved with them: where the
   * continuation does not turn with the body (the buffer, a fluid's
   * cavity) the null vector has a part in it, made by
   * PotentialPartner() from the move. After Solve(); the displacement,
   * the potential and SpinChange() are changed in place.
   *
   * @param solid_attributes The part, by the body's domain attributes.
   * @return @f$\boldsymbol\theta@f$.
   */
  mfem::Vector SpinSolutionToFrame(const mfem::Array<int>& solid_attributes);

  /**
   * @brief The monolithic sea-level solve, referential form: in the
   * referential variables the water feedback collapses to a single
   * boundary mass @f$-\int w\,\zeta'\zeta\,J_\Sigma\,dS@f$ on the
   * @f$\zeta\zeta@f$ block, plus the rank-one
   * @f$\Phi_g@f$ border with the mass-conservation row; the border is
   * eliminated by the shared engine (bordered.hpp). 3-D only.
   *
   * @param ocean_weight @f$w = \rho_w \tilde C/\tilde g@f$ on the
   * surface, pointwise (never projected); must outlive the problem.
   * @param sigma_data The data load (ice and initial-state terms), per
   * referential area; registered time-dependent through the ordinary
   * surface-load slot.
   * @param surface_marker Boundary attributes of the outer surface,
   * sized as in SetSurfaceLoad().
   * @param surface_jacobian Optional @f$J_\Sigma =
   * J_e|F_e^{-T}\hat n|@f$ of the equilibrium mapping on the surface;
   * null for mappings that are the identity at the surface (every
   * current model). The feedback operator and the border carry it; the
   * data loads are per referential area and do not.
   */
  void SetWaterLoad(mfem::Coefficient& ocean_weight,
                    mfem::Coefficient& sigma_data,
                    const mfem::Array<int>& surface_marker,
                    mfem::Coefficient* surface_jacobian = nullptr);

  /** @brief Rebuild the water pieces that depend on the CURRENT values
   * of the ocean-weight coefficient (the @f$\zeta\zeta@f$ boundary
   * mass, the @f$\Phi_g@f$ border): shoreline migration's hook, as on
   * the mixed class. */
  void RefreshWaterLoad();

  /** @brief @f$\Phi_g@f$, the uniform potential term of the last
   * bordered Solve() (mass conservation). */
  mfem::real_t UniformPotentialTerm() const { return phi_g_; }
  /** @brief The data of the water's row (the conservation of its
   * mass), in place of the data load's integral: for a problem that is
   * the tangent of a nonlinear one. */
  void SetWaterBorderLoad(mfem::real_t load) {
    sea_load_ = load;
    sea_load_set_ = true;
  }
  /** @brief One quadrature rule for the water's forms (its boundary
   * mass and its border), in place of each integrator's own: so that a
   * nonlinear problem's ocean term, on that rule, has these as its
   * derivatives. Before SetWaterLoad(). Not owned. */
  void SetWaterRule(const mfem::IntegrationRule* rule) { sea_rule_ = rule; }
  /** @brief The water's boundary mass assembled on the body's boundary
   * and carried to the potential's space, in place of the ball's
   * interior faces: the same integral, for an ocean's weight that
   * cannot be evaluated on those faces (one that reads a field or a
   * mapping there). The SubMesh mode. Before SetWaterLoad(). */
  void SetWaterOnBody(bool on = true) { sea_on_body_ = on; }
  /** @brief The water's border as assembled: its column on the
   * potential's true dofs, @f$\int w\,\chi\,dS@f$, and its block,
   * @f$-\int w\,dS@f$. With an applied potential the column has a
   * part on the displacement, @f$\int w\,\nabla\psi\cdot\mathbf v\,
   * dS@f$ (empty without); and with the rate of rotation an unknown
   * the water's border has a block against the rate's,
   * @f$\int w\,\psi_a\,dS@f$. */
  const mfem::Vector& WaterColumnZeta() const { return sea_czeta_; }
  const mfem::Vector& WaterColumnU() const { return sea_cu_; }
  const mfem::Vector& WaterSpinBlock() {
    if (spin_enabled_) {
      BuildSpinBorder();
    }
    return sea_spin_cross_;
  }
  mfem::real_t WaterBlock() const { return -sea_m_; }

  /**
   * @brief The TRADITIONAL rotational-feedback border, referential
   * form. The traditional @f$\omega@f$ equation is well defined only
   * when the model's inertia tensor is isotropic (Yu et al. 2025,
   * \S 2.4). The @f$\omega@f$ columns are the centrifugal volume loads
   * @f$\int\tilde\rho\,\nabla\psi_k\cdot v\,dV@f$ (analytic gradients
   * at @f$\varphi_e = \mathrm{id}@f$; the mapped composition is the
   * generalised leg's business), the water cross data collapse to the
   * @f$\zeta@f$ row, and the elimination runs on the shared engine.
   * 3-D only; composable with SetWaterLoad().
   *
   * @param Omega The equilibrium rotation rate (about @f$e_3@f$).
   * @param principal_moments The OBSERVED principal moments
   * @f$(C_1, C_2, C_3)@f$ — data, not model-derived (paper §2.4).
   */
  void SetRotation(mfem::real_t Omega,
                   const mfem::Vector& principal_moments);

  /** @brief @f$\omega@f$ of the last bordered Solve(). */
  const mfem::Vector& AngularVelocity() const { return omega_; }

  /** @brief @f$\psi(\omega)@f$ at the last solve's amplitudes
   * (CentrifugalPotential), for the sea-level postprocessing. */
  mfem::Coefficient& SolutionCentrifugalPotential();

  /**
   * @brief The GENERALISED rotational door: the traditional border
   * with D built from the model's own (or input) principal moments,
   * the displacement pinned by the Tisserand gauge (mass-weighted,
   * solid-restricted with fluids) and @f$\Omega@f$ along a principal
   * axis (Maitra & Al-Attar 2024, \S 3.8). The mapped-rotation null
   * basis makes the
   * mass-weighted representative exactly
   * @f$\int\tilde\rho\,\varphi_e\times u\,dV = 0@f$. This overload
   * assembles ModelInertiaTensor(), verifies the principal-axis and
   * non-degeneracy conditions (a near-spherical model has no finite
   * wander response of its own — use the input-moments overload, the
   * inertia-data option, whose uniqueness the gauge supplies equally),
   * enables SetTisserandGauge() and dispatches to the same border.
   */
  void SetRotation(mfem::real_t Omega);

  /** @brief The model's inertia tensor
   * @f$\int\tilde\rho\,(|\varphi_e|^2\mathbf 1 -
   * \varphi_e\otimes\varphi_e)\,dV@f$ over the displacement mesh
   * (3-D). */
  mfem::DenseMatrix ModelInertiaTensor();

  /** @brief Pin the rigid representative by the Tisserand condition
   * (zero @f$\tilde\rho@f$-weighted momentum and angular momentum):
   * the mass-weighted gauge on the block solver. Enabled by the
   * model-inertia SetRotation(); available separately so the
   * input-moments door can carry it too. On a model with fluid
   * regions the condition restricts to the SOLID attributes — the
   * mantle Tisserand frame — because a fluid region's relative
   * angular momentum is pure relabelling gauge, while the
   * @f$\omega@f$-row integrals are relabelling-invariant and stay
   * whole-body. The metric is assembled at solver setup,
   * after all SetFluid() configuration. */
  void SetTisserandGauge(bool on);

  /**
   * @brief Remove the rotations of a solid region enclosed by fluid (an
   * inner core) from the displacement, with the body's rigid motions.
   *
   * On a spherically symmetric model a solid that only a fluid touches
   * can turn within it at no cost: its rotations about the centre are
   * null vectors of the operator. Its translations are not (gravity
   * restores them) and stay. Before the first Solve().
   *
   * @param solid_attributes The region's domain attributes on the
   * body's (Sub)Mesh.
   */
  void AddRegionRotations(const mfem::Array<int>& solid_attributes);

  /**
   * @brief The rigid motions of a solid region enclosed by fluid (an
   * inner core) as soft modes of the solve: kept in the problem, and
   * given to the preconditioner as a coarse space.
   *
   * Such a region is held in place by the fluid's buoyancy and, on a
   * body that is not a sphere, in orientation by its figure against the
   * rest's: weakly, beside elasticity. Its translations and rotations
   * are then vectors of the operator with very small stiffness, which
   * a Krylov solve resolves slowly. Unlike AddRegionRotations(), which
   * removes rotations that cost nothing on a spherical body, nothing
   * is removed here: the motions are physical and the solve finds
   * them. Each is paired with the potential's response to it (one
   * solve of the potential's block for each, when the solver is set
   * up), and the preconditioner is corrected on their span,
   * @f$M^{-1} + W(W^TKW)^{-1}W^T@f$. Where @f$W^TKW@f$ is not positive
   * definite (the region is not stably held) the correction is left
   * out, and SoftModeStiffness() shows it.
   *
   * @param solid_attributes The region's domain attributes on the
   * body's (Sub)Mesh.
   */
  void AddSoftRegionMotions(const mfem::Array<int>& solid_attributes,
                            bool rotations = true, bool translations = true);

  /** @brief @f$W^TKW@f$ of the soft modes at the last set-up of the
   * solver (empty before it), and whether the coarse correction is in
   * use. */
  const mfem::DenseMatrix& SoftModeStiffness() const { return soft_E_; }
  bool SoftModesDeflated() const { return soft_prec_ != nullptr; }

  /**
   * @brief Ball-wide mode: regularise the pure-gauge vacuum-extension
   * field with the harmonic penalty @f$\epsilon\mu_g\int \nabla u :
   * \nabla v@f$ on the marked (buffer) attributes, through the fluid
   * engine's Harmonic form with @p refinements Tikhonov
   * refinements. Unlike the gauged fluid, the refinement is not reliable
   * here: the buffer carries no physical stiffness, the generalised
   * spectrum of the (operator, penalty) pair degenerates like @f$h^2@f$,
   * and the refinement diverges under mesh and order refinement.
   * Use @p refinements = 0 (a single biased solve, with an
   * @f$O(\epsilon)@f$ error in the observables), or the prescribed
   * extension of SetPrescribedVacuumExtension(), which is exact. Call
   * before the first Solve().
   */
  void SetVacuumExtension(const mfem::Array<int>& buffer_marker,
                          mfem::Coefficient& mu_gauge, mfem::real_t epsilon,
                          int refinements = 0);

  /** @brief As the base, but the Deviatoric form is assembled
   * covariantly through the rheology's equilibrium mapping when the
   * caller passes no map of its own, so that a relabelled problem's
   * penalty is the exact pull-back of the unmapped one. */
  void ConfigureFluidOperator(const mfem::Array<int>& marker,
                              mfem::Coefficient& mu, mfem::real_t epsilon,
                              GaugePenalty form,
                              Diffeomorphism* map) override;

  /**
   * @brief SubMesh mode: supply the buffer's gravity terms through a
   * *prescribed* extension @f$u_{\mathrm{ext}} = E\,u@f$ on a buffer
   * displacement space (option (b), the accurate route): the buffer's
   * gravity-gravity block and coupling are assembled on @p fes_buffer and
   * folded through @f$E@f$.
   * Exact for any smooth extension (the choice is
   * gauge); no extra unknowns and no penalty. @p fes_buffer must live on
   * a (Sub)Mesh of the ball sharing this space's collection; @p E maps
   * body vdofs to buffer vdofs (NewRadialVacuumExtension). Serial. Call
   * once, before the first Solve(). The folds @f$E^TG_VE@f$ and
   * @f$C + E^TC_V@f$ are applied as the products of their factors, and
   * assembled only where a matrix is needed (the eliminated fluid's
   * glue, the slipping subclass). The buffer's gravity-gravity block is
   * assembled when the solver is first set up, so @p fes_buffer is kept
   * and must outlive the problem.
   */
  void SetPrescribedVacuumExtension(mfem::FiniteElementSpace& fes_buffer,
                                    const mfem::SparseMatrix& E);

#ifdef MFEM_USE_MPI
  /** @brief Parallel overload: @p E on true dofs
   * (NewRadialVacuumExtension parallel overload). As in serial; the
   * matrices, where needed (also for a preconditioner on the fold), are
   * hypre's RAP and ParMult. */
  void SetPrescribedVacuumExtension(mfem::ParFiniteElementSpace& fes_buffer,
                                    const mfem::HypreParMatrix& E);
#endif

  /**
   * @brief The eliminated-fluid potential glue — steps (ii) and (iii) of
   * the referential closure: a DISCRETE change of variables. The fluid
   * region's perturbation terms are assembled as the Eulerian forms of
   * the mixed class — the fluid mass term F1, the wall buoyancy term F2
   * (normal-normal), the interface potential coupling F3 — and
   * conjugated algebraically
   * by @f$T = [I, 0; -S, I]@f$, where the sparse nodal glue @f$S@f$ maps
   * solid displacement true dofs to fluid-region potential dofs
   * representing @f$(Eu)\cdot\nabla\Phi_0@f$: on the fluid region the
   * potential unknown @f$\zeta@f$ stays continuous and the Eulerian
   * perturbation is @f$\phi = \zeta - S u@f$. The nodal evaluation of the
   * discontinuous discrete @f$\nabla\Phi_0@f$ is a gauge choice, touching
   * only the interpretation of @f$\zeta@f$ inside the fluid. The wall
   * follower load — the @f$-p^0@f$ times the perturbed area element that
   * the mixed class's symmetrised advective form absorbs — is assembled
   * separately on the solid side (the one-sided
   * SlipInterfacePressureIntegrator kernel at @f$\pi = p^0@f$,
   * symmetrised; on a level wall it is symmetric by itself).
   *
   * Requirements: exactly one fluid region (a core; the radial fluid
   * extension is one-sided); the equilibrium mapping the identity (the
   * mapped variant pulls the Eulerian forms back with Jacobians — not
   * built); SetPrescribedVacuumExtension() already called (the folds
   * compose); no water, rotation or tidal loads. The level border
   * (step (iv)) is separate.
   *
   * @param fes_fluid Displacement-type space on a (Par)SubMesh of the
   * fluid region (same collection and order as the solid space); hosts
   * the extension field. Not owned.
   * @param E The prescribed radial fluid extension
   * (NewRadialFluidExtension): solid vdofs to fluid vdofs in serial,
   * true dofs in parallel. Copied into the folds; may be discarded.
   * @param wall_pressure @f$p^0@f$ on the wall (the SubMesh boundary
   * elements of the interface), consistent with the rheology's
   * @f$\Se = -p^0 I@f$ there; must outlive the problem.
   */
  void SetFluidPotentialGlue(mfem::FiniteElementSpace& fes_fluid,
                             const mfem::SparseMatrix& E,
                             mfem::Coefficient& wall_pressure);
#ifdef MFEM_USE_MPI
  /** @brief Parallel overload: @p E on true dofs. */
  void SetFluidPotentialGlue(mfem::ParFiniteElementSpace& fes_fluid,
                             const mfem::HypreParMatrix& E,
                             mfem::Coefficient& wall_pressure);
#endif

  /** @brief True once SetFluidPotentialGlue() has been called. */
  bool HasFluidPotentialGlue() const { return glue_set_; }

  /** @brief The wall-admissibility residual measured by the glue (step
   * (v) of the referential closure): the relative wall misfit
   * @f$(\oint_\Sigma|\Se\hat{\bnu}_s + p^0\hat{\bnu}_s|^2 /
   * \oint_\Sigma |p^0|^2)^{1/2}@f$. The closure's wall seam assumes the
   * pre-stress carries the fluid's normal traction and no shear on the
   * wall; the glue refuses above @f$10^{-3}@f$. */
  mfem::real_t WallTractionResidual() const { return wall_traction_res_; }

  /**
   * @brief Close the eliminated fluid's degree-0 freedom with the level
   * border (step (iv) of the referential closure): the shared builder's
   * border (level_border.hpp) with its @f$\nu@f$ columns CONJUGATED
   * through the potential glue — in the referential variables a mixed
   * column @f$(b_u, b_\phi)@f$ becomes @f$(b_u - S^T b_\phi, b_\phi)@f$,
   * while the wall columns, already in @f$u_s@f$, are unchanged — and
   * eliminated by the shared engine with its version-keyed column
   * cache. Requires SetFluidPotentialGlue() (the glue supplies S and
   * the wall physics) and every region's FluidRegion::bulk_modulus.
   * @param levels Nodes of the 1-D grid per fluid region; the
   * mixed class's default and node-count guidance apply.
   */
  void SetLevelBorder(int levels = 16);

  bool HasLevelBorder() const { return level_enabled_; }

  /** @brief The last solve's border unknowns of region @p region on its
   * grid, as the mixed class's accessor. */
  void LevelBorderSolution(int region, mfem::Vector& c, mfem::Vector& U,
                           mfem::Vector& s, mfem::Vector& nu,
                           mfem::Vector& lambda) const;

  /** @brief The border's fluid-block energy of region @p region, as the
   * mixed class's accessor (LevelBorder::FluidBlockMinEigenvalue; the
   * glue conjugation leaves the dense block untouched). */
  mfem::real_t LevelBorderFluidBlockMinEigenvalue(
      int region, mfem::Vector* eigenvalues = nullptr) const;

  /**
   * @brief Fluid regions given by their pressure profiles (PressureProfile),
   * in the dual form of the closure: each region enters the problem's
   * functional as @f$-\int_\Omega\Pi(\zeta - \gamma)\,J\,dX +
   * \gamma\,m_0@f$, with the solid's displacement continued into it and
   * one number @f$\gamma@f$ for a neutral region, conjugate to its mass
   * (fluid_forms.hpp). The follower load on the wall, the wall's
   * buoyancy, the fluid's source of gravity and the conservation of its
   * mass are the second derivatives of that term at the reference; none
   * is coded as such, and the wall is not classified. This is the other
   * treatment of an eliminated fluid from SetFluidPotentialGlue() with
   * SetLevelBorder(), with which it must agree on a neutral region with
   * a level wall, and the one that the problem at finite strain takes.
   *
   * The call sets the continuation as SetPrescribedVacuumExtension()
   * does, over the fluid regions and the buffer together
   * (NewRadialContinuation()), and adds the fluid's terms: the
   * pressure's geometric stiffness and the density's coupling over the
   * fluid's elements of the complement, folded by @f$E@f$; the term
   * @f$\int\hat\rho'\eta\eta'@f$ of the potential's block; and one
   * border row and column for each coefficient of each region's
   * @f$\gamma@f$, eliminated by the shared engine.
   *
   * A neutral region (ProfileRegion::degree zero) has one coefficient.
   * A stably stratified one (PressureProfile::BulkModulus() above the
   * neutral value, and a degree above zero) is the linear theory of
   * the stratified fluid of fluid_equation_of_state.hpp about its
   * reference state: the fluid as a StratifiedProfile at no change of
   * its Bernoulli function, made here of the region
   * (MakeStratifiedRegion()), with @f$\gamma@f$ a polynomial of the
   * degree in the label and the border the derivatives of the fluid's
   * pressure in its coefficients (fluid_forms.hpp): columns
   * @f$-\int\partial_k\Pi\,J\operatorname{tr}\mathbf H_V@f$ and
   * @f$-\int\partial_k\partial_c\Pi\,J\,\eta@f$, block
   * @f$-\int\partial_k\partial_l\Pi\,J@f$. At the reference these
   * are, with @f$\varpi_k = \hat\rho\,b_k@f$,
   * @f$-\int\varpi_k\operatorname{div}\mathbf V@f$,
   * @f$-\int(d\varpi_k/dc)\,\eta@f$ and
   * @f$-\int[\varpi_k\varpi_l/\hat\kappa +
   * \partial_a\varpi_k\partial_a\varpi_l/\beta]@f$. With breaks
   * (ProfileRegion::breaks) the region is a stack of layers, neutral
   * and stratified, and a layer whose stratification is within the
   * region's tolerance of none is neutral whatever the degree.
   *
   * The background potential of the problem must be the discrete
   * equilibrium potential of the same fluids (EquilibriumPotential, given
   * to the constructor as its background on the same space): the fluid's
   * density is read from the profile at its level. Each profile's datum
   * must be the pressure's (ReferenceEquilibriumStress): the geometric
   * stiffness is weighted by the pressure itself.
   *
   * **Away from the reference.** A problem that is the tangent of a
   * nonlinear one (QuasiStaticSelfGravitatingProblem) has the current
   * configuration as its equilibrium mapping, the current potential as
   * its background and each neutral region's level shifted
   * (SetProfileFluidState()). The terms are then those of the fluid's
   * forms at that state: the level is the background potential less the
   * shift, and @f$J@f$ and @f$\mathbf F^{-T}@f$ of the mapping enter as
   * in fluid_forms.hpp. A stratified region is there given as the
   * StratifiedProfile it is at that state, which holds its own
   * coefficients.
   *
   * With an applied potential (SetAppliedPotential(), before this) the
   * fluid's level is the potential with the applied one at the point's
   * place, and the displacement enters the fluid's terms through it as
   * well (fluid_forms.hpp).
   *
   * Requirements: the SubMesh mode; no FluidRegion or rotation. The
   * water load (SetWaterLoad()) is set after this: its boundary mass
   * is then on the potential's block with the fluids' term, and its
   * border beside theirs in the one elimination.
   * Once, before the first Solve().
   *
   * @param fes_complement A displacement space on the (Par)SubMesh of
   * everything that is not the body. Kept; must outlive the problem.
   * @param E The continuation, body to complement: vdofs in serial.
   * @param fluids The regions, by the ball's attributes; the profiles
   * are not owned.
   */
  void SetProfileFluid(mfem::FiniteElementSpace& fes_complement,
                       const mfem::SparseMatrix& E,
                       std::vector<ProfileRegion> fluids);
#ifdef MFEM_USE_MPI
  /** @brief Parallel overload: @p E on true dofs. */
  void SetProfileFluid(mfem::ParFiniteElementSpace& fes_complement,
                       const mfem::HypreParMatrix& E,
                       std::vector<ProfileRegion> fluids);
#endif

  /** @brief The level shift of each profile region at which its terms
   * are taken (zero when not called): one number for each region, in
   * the order of SetProfileFluid()'s regions. Before SetProfileFluid(). */
  void SetProfileFluidState(const mfem::Vector& shifts);
  /** @brief The right-hand side of the profile fluids' border rows, one
   * for each coefficient (zero when not called): for a Newton step,
   * minus the residual of each region's conservation of mass. */
  void SetProfileFluidBorderLoad(const mfem::Vector& load);

  bool HasProfileFluid() const { return profile_enabled_; }

  /** @brief The coefficients of @f$\gamma@f$ of the profile fluids from
   * the last solve, region after region (ProfileFluidOffset()): of a
   * stratified region, the change of its Bernoulli function in the
   * basis of its layers (LayeredBernoulliBasis: the values at the
   * layers' ends, then the interior modes). A neutral region has one,
   * the shift of its levels by which its mass is kept. */
  const mfem::Vector& ProfileFluidShifts() const { return profile_gamma_; }
  /** @brief Where region @p region's coefficients begin. */
  int ProfileFluidOffset(int region) const { return profile_offsets_[region]; }

  /** @brief The border of the profile fluids: column @p i's parts on the
   * true dofs of the displacement and of the potential, and the dense
   * block of all the coefficients. The rows' combination by
   * ProfileFluidConstant() (for a neutral region, its one row) is the
   * linearised conservation of each region's mass: the columns'
   * pairing with @f$(u, \zeta)@f$ plus the block's rows times the
   * coefficients vanishes at a solution. */
  const mfem::Vector& ProfileFluidColumnU(int i) const {
    return profile_col_u_[i];
  }
  /** @brief The coefficients of the constant one in each region's
   * basis: one for a neutral region; for a stratified one, one at its
   * layers' end values. */
  const mfem::Vector& ProfileFluidConstant() const { return profile_constant_; }
  const mfem::Vector& ProfileFluidColumnZeta(int i) const {
    return profile_col_z_[i];
  }
  const mfem::DenseMatrix& ProfileFluidBlock() const { return profile_Db_; }

  /** @brief True when the displacement lives on the ball itself. */
  bool BallWide() const { return ball_wide_; }

  bool HasFluidRegions() const { return !fluids_.empty(); }
  const std::vector<FluidRegion>& FluidRegions() const { return fluids_; }

  /**
   * @brief Zero the stored solution iterate. The block solvers
   * warm-start from the previous Solve(), and the gauge refinement's
   * right-hand side deliberately carries the previous solution's
   * fluid-gauge component forward — right within a continuation, wrong
   * across INDEPENDENT forcings (a benchmark sweeping degrees), where
   * the carried gauge component accumulates. Call between independent
   * solves.
   */
  virtual void ResetSolution();

  /** @brief Potential-row load as a linear form on the shadow of the
   * potential space; add integrators before the first AssembleForce(). */
  mfem::LinearForm& ExternalPotentialLoad() { return *b_zeta_; }

  mfem::FiniteElementSpace& PotentialSpace() { return *fes_zeta_; }

  /** @brief Referential potential perturbation @f$\zeta^1@f$ on the
   * ball. */
  const mfem::GridFunction& Potential() const { return *zeta_; }
  const mfem::GridFunction& PotentialOnBody() const {
    return ball_wide_ ? *zeta_ : *zeta_shadow_;
  }
  mfem::FiniteElementSpace& PotentialSpaceOnBody() { return *shadow_zeta_; }

  const mfem::GridFunction& BackgroundPotential() const { return *zeta0_; }
  const mfem::GridFunction& BackgroundPotentialOnBody() const {
    return ball_wide_ ? *zeta0_ : *zeta0_shadow_;
  }

  /** @brief @f$\nabla\zeta^0@f$ on the body, as used in the operator. */
  mfem::VectorCoefficient& BackgroundGravity() const {
    return *grad_zeta0_shadow_;
  }

  const PoissonDtNOperator& DtN() const { return *dtn_; }
  mfem::real_t GravitationalConstant() const { return G_; }

  /** @brief The load of the potential row as AssembleForce() and
   * AddPotentialForce() left it, on the potential's true dofs. */
  const mfem::Vector& PotentialForce() const { return B_zeta_; }

  /** @brief Superpose a dual vector on the potential row, on the
   * potential's true dofs; after AssembleForce(), which resets it. */
  void AddPotentialForce(const mfem::Vector& f);

  /** @brief Iterations of the outer solver in the last Solve(). */
  int LastOuterIterations() const { return outer_its_; }

  /**
   * @brief Precondition the block solve through the change of variables
   * to the Eulerian potential (on by default).
   *
   * The referential potential increment and the Eulerian one are related
   * by @f$\zeta = \phi\circ\varphi_e + u\cdot\nabla_x\Phi_0@f$, with
   * @f$\nabla_x\Phi_0 = F_e^{-T}\nabla\zeta^0@f$. In @f$(u, \zeta)@f$
   * the coupling of the two unknowns pairs first derivatives with first
   * derivatives; in @f$(u, \phi)@f$ it is of lower order, and a block
   * diagonal preconditioner is the better for it. With @f$G@f$ the
   * nodal map @f$u \mapsto u_{\mathrm{ext}}\cdot\nabla_x\Phi_0@f$
   * on the potential's nodes (the body's own, the buffer's through the
   * prescribed vacuum extension, an eliminated fluid's through the
   * potential glue) and @f$S = [I\ 0;\ G\ I]@f$, the preconditioner
   * applied is @f$S\,D^{-1}S^T@f$, @f$D@f$ the block diagonal of the
   * displacement and potential preconditioners. Off, @f$D^{-1}@f$ alone
   * is applied. The operator and the solution are the same either way.
   *
   * The slipping subclass has its own solvers and does not use it.
   */
  void SetEulerianPotentialPreconditioner(bool on = true);
  bool EulerianPotentialPreconditioner() const { return eulerian_prec_; }

  /**
   * @brief Build the displacement block's preconditioner on the block
   * with the folds of the vacuum extension and of an eliminated fluid
   * (off by default: it is built on the block without them, which is a
   * fraction of the size and as good a preconditioner). The Krylov
   * operator carries the folds either way.
   */
  void SetPreconditionerOnFold(bool on = true);
  bool PreconditionerOnFold() const { return prec_on_fold_; }

  /**
   * @brief Solve the system with the profile fluids' border by
   * eliminating the border and not the fields (off by default).
   *
   * The bordered system is @f$K x + B y = b@f$, @f$B^T x + D y = r@f$,
   * with @f$y@f$ the fluids' coefficients. By default the fields are
   * eliminated: one solve with @f$K@f$ for each column of @f$B@f$ and
   * one for the load. @f$K@f$ is the body with the fluid at a fixed
   * profile, which neither keeps the fluid's mass nor resists a change
   * of the cavity's volume; its radial sector has a nearly neutral mode
   * that the border is there to fix, and a right-hand side with a
   * radial part (every column is one) is slow.
   *
   * On, the border is eliminated instead, its block @f$D@f$ being a
   * small matrix with an inverse (it is definite for a compressible
   * fluid): one solve of
   * @f[
   *   (K - B D^{-1} B^T)\,x = b - B D^{-1} r ,
   * @f]
   * the operator applied as @f$K@f$ and a term of the border's rank,
   * with the same preconditioner. That operator is the body with a
   * fluid that keeps its mass. No columns are solved, whatever their
   * number. Where @f$D@f$ has no inverse to rounding (an incompressible
   * neutral fluid) the default elimination is used.
   *
   * The rate of rotation as an unknown (SetSpin(), SetSpinFromData())
   * and the water load's uniform potential term (SetWaterLoad()) are
   * eliminated with it, their unknowns joining the fluids' in one
   * small block. Not with the level border, the older rotation borders
   * or the Tisserand gauge, where the option is ignored.
   */
  void SetProfileFluidCondensation(bool on = true) { profile_condense_ = on; }
  bool ProfileFluidCondensation() const { return profile_condense_; }

  /** @brief Rigid-body modes (orthonormal, true dofs): translations, then
   * rotations of the *mapped* positions @f$W\varphi_e@f$. */
  const NullSpaceProjector& RigidModes() const { return *projector_u_; }

  /**
   * @brief Diagnostic: @f$\|A_{\mathrm{blk}}(u, 0)\| /
   * (\|A\|_{\max}\,\|u\|)@f$ for an arbitrary candidate null pair
   * @f$(u, 0)@f$ (true dofs) under the full block operator. Assembles
   * if needed. The sharp test of the tensor dictionary: rigid modes,
   * and in fluid regions linearised relabellings (where the material
   * @f$\mu_b = p^0@f$ term, the geometric @f$-p^0@f$ term and the
   * gravity terms must annihilate the direction jointly, through the
   * equilibrium condition).
   */
  mfem::real_t NullPairResidual(const mfem::Vector& u_true);

  /** @brief Diagnostic: the assembled block operator applied to a
   * (u, zeta) true-dof pair — for entrywise cross-checks between two
   * problems sharing a dof layout (the relabelled identity's probes). */
  void ApplyBlockOperator(const mfem::Vector& u_true,
                          const mfem::Vector& z_true, mfem::Vector& r_u,
                          mfem::Vector& r_z);

  /** @brief The potential's column of the block operator applied to a
   * potential (true dofs): the coupling, into the displacement's row,
   * and the potential's own block. The displacement's block is not
   * assembled for it, nor a solver set up. On a problem with the
   * prescribed vacuum extension the coupling is the folded one. Not
   * built with the water load, rotation, a level border or an
   * eliminated fluid's glue. */
  void ApplyPotentialColumn(const mfem::Vector& z_true, mfem::Vector& r_u,
                            mfem::Vector& r_z) const;

  /**
   * @brief Diagnostic: @f$\|A_{\mathrm{blk}} n\| / \|A\|_{\max}@f$ for
   * each rigid null pair @f$(u_r, 0)@f$ under the full block operator.
   * Without a vacuum extension, or with one that carries the body's rigid
   * motions into the buffer, translations are exact discrete null vectors
   * (round-off); the tapered NewRadialVacuumExtension does not, and makes
   * them near-null. Rotations are near-null, decreasing with refinement.
   * Assembles if needed.
   */
  std::vector<mfem::real_t> RigidPairResiduals();

  /**
   * @brief The potential's part of a null vector whose displacement is
   * @p u_true: the potential's row of the block operator solved,
   * @f$\zeta = -A_{\zeta\zeta}^{-1}(A_{\zeta u}u + r)@f$, with @p row
   * (or nothing) the part @f$r@f$ of that row that a border's unknowns
   * give (the rate's columns times the rate's change, where the rate is
   * an unknown). The row is the operator's as assembled, with whatever
   * the configuration puts in it (a fluid's mass term, the water's). A
   * @p zeta_true of the potential's size on entry is the solve's start.
   * In two dimensions, where the potential's constant is null for the
   * row, the part without a constant.
   */
  void PotentialPartner(const mfem::Vector& u_true, const mfem::Vector* row,
                        mfem::Vector& zeta_true);
  /** @brief Iterations of the last PotentialPartner(), and of all those
   * of the last time the rigid motions' parts were made. */
  int LastPartnerIterations() const { return partner_iterations_; }
  int RigidPartnerIterations() const { return partner_iterations_total_; }

  /**
   * @brief Project the rigid motions as pairs with their potential's
   * parts (see the class's notes on the null space); off by default.
   *
   * The parts are made at the first solve with an operator: one solve
   * of the potential's block for each rigid motion, from the parts of
   * the operator before (or SetRigidPartnerStart()'s) where there are
   * any. The solution is the one whose displacement has no rigid part,
   * as without this, reached by taking pairs out and not the
   * displacement alone; with SetTisserandGauge() the weighted one
   * likewise. Not built with the older rotation borders
   * (SetRotation()) or with deflated soft modes
   * (AddSoftRegionMotions()), where it is refused.
   *
   * The solution then satisfies the projected system only to the mesh's
   * error in the pairs: taking a pair out of the solution adds the
   * operator on the pair to the residual. With the displacements
   * projected the vectors taken out of the load and out of the solution
   * are the same, and the projected system is solved to the solve's
   * tolerance.
   */
  void SetRigidPartners(bool on);
  bool RigidPartners() const { return rigid_partners_; }

  /**
   * @brief The tolerance of the solves of the potential's row that make
   * a part (PotentialPartner(): the rigid motions' parts, a frame
   * move's): of the row's load, in the norm of the preconditioned
   * residual; 1e-11 unless set. A pair is null in the displacement's row
   * to the mesh's error whatever this is; it sets how near null the pair
   * is in the potential's row. With parts made already, they are made
   * again from those at the next use.
   */
  void SetRigidPartnerTolerance(mfem::real_t tol);
  mfem::real_t RigidPartnerTolerance() const { return partner_tol_; }

  /** @brief The rigid motions the class projects, as made: the
   * translations along the axes, the rotations about them (of the
   * mapped body), and a region's rotations where they were added.
   * Their displacements on true dofs, not normalised. */
  int NumRigidMotions() const {
    return static_cast<int>(rigid_motions_.size());
  }
  const mfem::Vector& RigidMotion(int j) const { return rigid_motions_[j].u; }
  /** @brief A rigid motion's part in the rate's border, with the rate an
   * unknown (SetSpin()): the rate's change @f$\theta\times\Omega@f$ and,
   * with a free centre, the centre's (@f$\theta\times x_c@f$ for a
   * rotation, the shift's part across the axis for a translation). Of
   * no size without the rate. */
  const mfem::Vector& RigidMotionBorder(int j);
  /** @brief A rigid motion's part in the potential, made for the
   * operator as it is (whether or not the pairs are projected). */
  const mfem::Vector& RigidMotionPartner(int j);
  const std::vector<mfem::Vector>& RigidMotionPartners();
  /** @brief Parts in the potential to start the next making from (those
   * of a problem nearby: the last tangent's). */
  void SetRigidPartnerStart(const std::vector<mfem::Vector>& partners) {
    rigid_partner_ = partners;
    rigid_partner_version_ = -1;
  }
  /**
   * @brief Diagnostic: how near null a rigid motion is, alone and with
   * its part in the potential: the norm of the operator's two rows on
   * it, with the rate's columns on its part in the rate where there is
   * one, over @f$\|A\|_{\max}\|u\|@f$ as NullPairResidual() has it.
   */
  void RigidMotionResidual(int j, mfem::real_t& alone,
                           mfem::real_t& with_partner);

  /**
   * @brief Diagnostic: the linear system's operator with its borders on
   * a vector. The block operator's two rows on (@p u_true, @p z_true)
   * with the borders' columns on @p border, and the borders' own rows.
   * The borders are those eliminated about the block solve, in the
   * order: the profile fluids' coefficients (ProfileFluidShifts()); the
   * rate's three (SpinChange()) and, with a free centre, the centre's
   * three (SpinCentreChange()); the water's (UniformPotentialTerm()).
   * On the difference of two solutions of one load it is of the solves'
   * tolerance, and on a null vector of the mesh's error: so a solution
   * moved to another frame (SpinSolutionToFrame()) is measured by it on
   * the move. Not built with the older rotation borders (SetRotation())
   * or a level border.
   */
  void ApplyBorderedOperator(const mfem::Vector& u_true,
                             const mfem::Vector& z_true,
                             const mfem::Vector& border, mfem::Vector& r_u,
                             mfem::Vector& r_z, mfem::Vector& r_border);
  /** @brief The borders' unknowns of the solution as it stands, in
   * ApplyBorderedOperator()'s order. */
  mfem::Vector BorderUnknowns() const;

  void AssembleForce(mfem::real_t t) override;
  void RegisterFields(mfem::DataCollection& dc) override;

 protected:
  void SetupSolver(mfem::OperatorHandle& A) override;
  bool SolveLinearSystem(const mfem::Vector& B, mfem::Vector& X) override;
  /** @brief The plain block solve (the plain block solve without
   * borders); the bordered wrap and its column solves call it. */
  bool SolveUnbordered(const mfem::Vector& B, mfem::Vector& X);
  /** @brief SetProfileFluidCondensation()'s solve; @p done is false
   * where the border's block has no inverse and nothing was solved. */
  bool SolveCondensedProfileBorder(const mfem::Vector& B, mfem::Vector& X,
                                   bool& done);
  /** @brief The borders eliminated about the block solve, in the order
   * of ApplyBorderedOperator(): their columns (references to the
   * class's; @p no_u stands for a column without a displacement's part
   * and must outlive them), their block and their rows' data. */
  void EliminatedBorders(std::vector<mfem::Vector>& cols_u,
                         std::vector<mfem::Vector>& cols_z,
                         mfem::DenseMatrix& D, mfem::Vector& data,
                         mfem::Vector& no_u);

 protected:
  // Protected (not private) so that the slip-interface subclass can reuse
  // the potential machinery, the coupling and the extension folds.
  void SetupPotentialOperators();
  void SetupCoupling();
  /** @brief The solid-side wall terms of the eliminated-fluid glue (the
   * F2 normal-normal term, the follower kernel at pi = p0) and the
   * zeta-zeta composition; shared by the serial and parallel
   * SetFluidPotentialGlue(). */
  void SetupFluidWallIntegrators(mfem::Coefficient& wall_pressure);
  void SetupGravityIntegrators();
  void SetupRigidModes();
  void ComputeBackgroundPotential(mfem::Coefficient* zeta0);
  void ToTrueDofs(const mfem::FiniteElementSpace& fes, const mfem::Vector& L,
                  mfem::Vector& T) const;
  /** @brief In two dimensions, balances a right-hand side of the
   * potential's row by a uniform flux through the outer circle. With
   * @p with_border the profile fluids' border data are counted with the
   * row's mass (the problem's own right-hand side). */
  void MakeCompatible(mfem::Vector& B_zeta, bool with_border = false) const;
  void DistributePotential(const mfem::Vector& Z);
  bool ParallelPotential() const;

  // geometry and spaces
  bool ball_wide_ = false;
  int dim_;
  mfem::FiniteElementSpace* fes_zeta_;
#ifdef MFEM_USE_MPI
  mfem::ParFiniteElementSpace* pfes_zeta_ = nullptr;
#endif
  std::unique_ptr<mfem::FiniteElementSpace> shadow_zeta_;
  std::unique_ptr<SubMeshDofInjection> injection_;

  // physics
  const ReferentialElasticRheology* ref_rheology_;
  mfem::Coefficient* rho_;

  // eliminated fluid regions (constructor): geometry and background
  // sources; the perturbation terms come through the potential glue
  // (SetFluidPotentialGlue) and the level border (SetLevelBorder).
  std::vector<FluidRegion> fluids_;
  std::list<mfem::Array<int>> fluid_markers_;  ///< parent-attribute markers

  // The eliminated-fluid potential glue (SetFluidPotentialGlue): the
  // conjugated Eulerian fluid blocks. The uu part folds into
  // (p)ext_EtGE_ (one fold, one SetupSolver path); the coupling part
  // into (p)ext_C(t)_total_; the zeta-zeta part is the fluid mass term
  // alone (the fluid Laplacian is already inside K_zeta_), composed as
  // A_zeta_glue_ at solver setup. The glue matrix S is kept for
  // diagnostics and the border's column conjugation.
  bool glue_set_ = false;
  std::unique_ptr<mfem::FiniteElementSpace> shadow_zeta_fluid_;
  std::unique_ptr<mfem::GridFunction> zeta0_fluid_;
  std::vector<std::unique_ptr<mfem::Coefficient>> fluid_coefs_;
  std::unique_ptr<mfem::L2_FECollection> l2_fec_;
  std::unique_ptr<mfem::FiniteElementSpace> l2_fes_;
  std::unique_ptr<mfem::GridFunction> rho_fluid_l2_;
  std::unique_ptr<BoundaryNormalDotCoefficient> m_dot_grad_zeta0_;
  std::unique_ptr<mfem::BilinearForm> m_fluid_form_;
  mfem::OperatorHandle M_fluid_;
  std::unique_ptr<mfem::SumOperator> A_zeta_glue_;
  std::unique_ptr<mfem::SparseMatrix> glue_S_;
#ifdef MFEM_USE_MPI
  std::unique_ptr<mfem::HypreParMatrix> pglue_S_;
#endif
  std::vector<mfem::Coefficient*> glue_rho_prime_;  ///< per region
  mfem::real_t wall_traction_res_ = 0.0;
  /** @brief Step (v): measure the wall misfit |S_e n + p0 n| on the
   * region's interfaces and refuse an inadmissible pre-stress. */
  void CheckWallTraction(mfem::Coefficient& wall_pressure);

  // The level border (SetLevelBorder): the shared builder's borders
  // with glue-conjugated nu columns, eliminated with the sea/rotation
  // machinery's engine.
  bool level_enabled_ = false;
  int level_n_ = 0;
  std::vector<LevelBorder> level_;
  std::vector<std::unique_ptr<mfem::Coefficient>> level_coefs_;
  std::unique_ptr<mfem::GradientGridFunctionCoefficient> grad_zeta0_;

  std::vector<std::unique_ptr<mfem::Coefficient>> tidal_scalar_coefs_;
  std::vector<std::unique_ptr<mfem::VectorCoefficient>> tidal_coefs_;
  mfem::real_t G_, four_pi_G_;
  int dtn_degree_;
  mfem::ConstantCoefficient one_, inv_four_pi_G_, shift_coef_;

  // potential fields
  std::unique_ptr<mfem::GridFunction> zeta0_, zeta0_shadow_, zeta_,
      zeta_shadow_;
  std::unique_ptr<ElementGradientCoefficient> grad_zeta0_shadow_;
  mfem::Vector Zeta_true_;

  // potential operators: A_zeta = (K_a + DtN)/4piG
  std::unique_ptr<PoissonDtNOperator> dtn_;
#ifdef MFEM_USE_MPI
  std::unique_ptr<mfem::RAPOperator> dtn_rap_;
#endif
  const mfem::Operator* dtn_op_ = nullptr;
  std::unique_ptr<mfem::BilinearForm> k_zeta_form_, k_shift_form_;
  mfem::OperatorHandle K_zeta_, K_shift_;
  std::unique_ptr<mfem::SumOperator> A_zeta_op_;
  const mfem::Operator* A_zeta_ = nullptr;
  std::unique_ptr<mfem::Solver> prec_zeta_;  // made when first applied
  std::unique_ptr<mfem::Solver> MakePotentialPreconditioner();
  std::unique_ptr<mfem::CGSolver> cg_zeta_;
  std::unique_ptr<NullSpaceProjector> projector_c_;
  std::unique_ptr<ProjectedOperator> projected_zeta_op_;
  std::unique_ptr<ProjectedSolver> projected_zeta_, projected_prec_zeta_;
  mfem::Solver* zeta_solver_ = nullptr;

  // coupling (trial zeta on the ball, test u on the body), true dofs
  std::unique_ptr<mfem::MixedBilinearForm> c_form_;
  mfem::OperatorHandle C_;
  std::unique_ptr<mfem::Operator> Ct_owned_;
  const mfem::Operator* C_op_ = nullptr;
  const mfem::Operator* Ct_op_ = nullptr;

  // prescribed vacuum extension (SubMesh mode, serial)
  std::unique_ptr<mfem::FiniteElementSpace> shadow_zeta_buffer_;
  std::unique_ptr<mfem::GridFunction> zeta0_buffer_;
  std::unique_ptr<ElementGradientCoefficient> grad_zeta0_buffer_;
  std::unique_ptr<mfem::SparseMatrix> ext_EtGE_, ext_C_total_, ext_Ct_total_;
#ifdef MFEM_USE_MPI
  std::unique_ptr<mfem::HypreParMatrix> pext_EtGE_, pext_C_total_,
      pext_Ct_total_;
#endif
  // The fold E^T G_V E of the extension's gravity-gravity block, kept as
  // its factors; (p)ext_EtGE_ above holds the product once
  // AssembleExtensionFold() has been asked for it (the eliminated
  // fluid's glue, a preconditioner on the fold, the slipping subclass).
  // Otherwise the solver takes it as an operator. The folded coupling
  // C + E^T C_V is kept and assembled in the same way.
  bool ext_set_ = false;
  std::unique_ptr<mfem::SparseMatrix> ext_Gv_, ext_Cv_, ext_E_;
#ifdef MFEM_USE_MPI
  // In parallel G_V and C_V are held as each rank's own matrix, applied
  // between the spaces' prolongations.
  std::unique_ptr<mfem::HypreParMatrix> pext_E_;
  std::unique_ptr<mfem::SparseMatrix> pext_Gv_local_, pext_Cv_local_;
  std::unique_ptr<mfem::Operator> pext_Gv_op_;
  mfem::ParFiniteElementSpace* pext_buffer_fes_ = nullptr;
#endif
  // The operators of C + E^T C_V and its transpose, from the factors.
  std::vector<std::unique_ptr<mfem::Operator>> ext_C_ops_;
  std::unique_ptr<mfem::Operator> ext_fold_op_;
  std::unique_ptr<mfem::SumOperator> A_fold_op_;
  void AssembleExtensionFold();
  // G_V, the buffer's gravity-gravity block: assembled once, when the
  // solver is set up or the fold is asked for as a matrix.
  void AssembleExtensionGravity();

  // The profile fluids (SetProfileFluid): the regions, their markers by
  // attribute, their states on the complement and on the ball, the
  // potential block's term, and each region's border.
  void MakeProfileMarkers();
  void MakeProfileStates();
  void SetupProfileFluid();
  bool profile_enabled_ = false;
  std::vector<ProfileRegion> profile_fluids_;
  std::vector<mfem::Array<int>> profile_markers_;
  std::vector<ProfileFluidState> profile_states_c_, profile_states_ball_;
  // The water's row's data given (SetWaterBorderLoad()), and the rule of
  // its forms (SetWaterRule()).
  mfem::real_t sea_load_ = 0.0;
  bool sea_load_set_ = false;
  const mfem::IntegrationRule* sea_rule_ = nullptr;
  // The rate of rotation as an unknown (SetSpin()).
  bool spin_enabled_ = false;
  const CentrifugalSpatialPotential* spin_psi_ = nullptr;
  mfem::real_t spin_h_ = 0.0;
  mfem::Vector spin_moments_;  // given as data (SetSpinFromData()), or empty
  std::vector<mfem::Vector> spin_col_u_, spin_col_z_;
  mfem::DenseMatrix spin_D_, spin_cross_;
  mfem::Vector spin_r_, spin_load_, spin_omega_, spin_centre_;
  bool spin_free_centre_ = false;
  mfem::real_t spin_mass_ = 0.0;
  std::vector<QuadraticSpatialPotential> SpinPotentials() const;
  long spin_version_ = -1;
  mfem::Coefficient* applied_sigma_ = nullptr;  // the tangent's surface mass
  mfem::Array<int> applied_sigma_marker_;
  const mfem::IntegrationRule* applied_sigma_rule_ = nullptr;
  // The surface loads, as (minus sigma, marker): the rows' data.
  std::vector<std::pair<mfem::Coefficient*, mfem::Array<int>>> spin_loads_;
  void BuildSpinBorder();
  void SpinMoments(mfem::Vector& S);
  // The soft modes (AddSoftRegionMotions()): the displacements on true
  // dofs, their stiffness and the corrected preconditioner.
  std::vector<mfem::Vector> soft_u_;
  mfem::DenseMatrix soft_E_;
  std::unique_ptr<mfem::Solver> soft_prec_;
  void BuildSoftModeCorrection(mfem::Solver& base);
  // The applied potential (SetAppliedPotential()), and what is made of
  // it.
  const SpatialPotential* applied_ = nullptr;
  std::vector<std::unique_ptr<mfem::Coefficient>> applied_scalars_;
  std::vector<std::unique_ptr<mfem::VectorCoefficient>> applied_vectors_;
  std::vector<std::unique_ptr<mfem::MatrixCoefficient>> applied_matrices_;
  std::vector<std::unique_ptr<ProfileFluidCoefficient>> profile_dmass_;
  std::unique_ptr<mfem::BilinearForm> profile_mass_form_;
  mfem::OperatorHandle profile_M_;
  std::unique_ptr<mfem::SumOperator> A_zeta_profile_;
  std::vector<mfem::Vector> profile_col_u_, profile_col_z_;
  mfem::DenseMatrix profile_Db_;
  mfem::Array<int> profile_offsets_;
  mfem::Vector profile_gamma_, profile_shifts_, profile_border_load_;
  // The coefficients of the constant one in the regions' bases.
  mfem::Vector profile_constant_;
  // The stratified regions made here of ordinary profiles (empty for
  // the others).
  std::vector<StratifiedRegion> profile_stratified_;
  void MakeStratifiedRegions();
  mfem::FiniteElementSpace* ext_buffer_fes_ = nullptr;
  mfem::OperatorHandle A_aug_;
  mfem::OperatorHandle A_aug_clean_;  // clean-A augmentation of the
                                      // SetGaugePreconditionerOnly mode
  // Keep-alive: the fold matrix the REUSED preconditioner was built on
  // (SetupSolver rebuilds A_aug_ on every call; without the capture a
  // reused AMG would reference the freed previous one).
  mfem::OperatorHandle prec_A_aug_;
  // Flavour-cache hooks: the fold derives from the assembled
  // displacement operator, so it travels with the cached modulus
  // flavour; the shared (reused) preconditioner may have been built on
  // a slotted fold, which the release hook moves into prec_A_aug_
  // instead of destroying.
  void OnFlavorStash(int which) override;
  void OnFlavorRestore(int which) override;
  void OnFlavorRelease(int which, bool prec_referent) override;
  mfem::OperatorHandle flavor_A_aug_[2];

  // loads
  std::unique_ptr<mfem::LinearForm> b_zeta_;
  mfem::Vector B_zeta_;
  std::list<mfem::Array<int>> load_markers_;
  std::vector<std::unique_ptr<mfem::Coefficient>> load_coefs_;

  // The sea-level terms (SetWaterLoad; quasi_static_models.tex, the
  // referential sea-level subsection): the zeta-zeta boundary mass,
  // summed onto the potential block, and the Phi_g border eliminated
  // by the shared engine.
  bool sea_enabled_ = false;
  mfem::Coefficient* sea_w_ = nullptr;
  mfem::Coefficient* sea_sigma_data_ = nullptr;
  mfem::Coefficient* sea_jac_ = nullptr;
  mfem::Array<int> sea_marker_;
  std::unique_ptr<mfem::BilinearForm> sea_zz_form_;
  mfem::OperatorHandle S_sea_;
  std::unique_ptr<mfem::SumOperator> A_zeta_sea_;
  std::vector<std::unique_ptr<mfem::Coefficient>> sea_coefs_;
  mfem::Vector sea_czeta_;
  // The water's forms on the body (SetWaterOnBody()); and with an
  // applied potential, where the sea surface is a level of the
  // geopotential at the particle's place: the water's column on the
  // displacement, its coupling of the displacement to the potential,
  // and its block against the rate's border.
  bool sea_on_body_ = false;
  std::unique_ptr<mfem::BilinearForm> sea_body_form_;
  std::unique_ptr<mfem::Operator> sea_body_op_;
  mfem::Vector sea_cu_, sea_spin_cross_;
  std::unique_ptr<mfem::MixedBilinearForm> sea_c_form_;
  mfem::OperatorHandle sea_C_;
  std::unique_ptr<mfem::Operator> sea_Ct_;
  std::unique_ptr<mfem::SumOperator> sea_C_total_, sea_Ct_total_;
  std::vector<std::unique_ptr<mfem::MatrixCoefficient>> sea_matrices_;
  void BuildWaterAppliedTerms();
  // Time-invariant true-dof ones of the zeta space (set by
  // BuildWaterBorder) and the mass-row data form, reassembled per
  // AssembleForce.
  mfem::Vector sea_ones_;
  std::unique_ptr<mfem::LinearForm> sea_sd_form_;
  mfem::real_t sea_m_ = 0.0, sea_Sd_ = 0.0, phi_g_ = 0.0;
  std::unique_ptr<BorderedElimination> border_elim_;
  void BuildWaterZetaMass();
  void BuildWaterBorder();

  // The traditional rotation border (SetRotation): unit centrifugal
  // potentials and their analytic gradients, the u-row columns, the
  // water cross data on the zeta row, the omega-row data read off the
  // raw surface loads.
  bool rot_enabled_ = false;
  mfem::real_t rot_Omega_ = 0.0;
  mfem::DenseMatrix rot_D_;
  std::vector<std::unique_ptr<mfem::Coefficient>> rot_psi_;
  std::vector<std::unique_ptr<mfem::VectorCoefficient>> rot_grad_psi_;
  // True-dof interpolants of the unit potentials (time-invariant;
  // filled on first use by AssembleForce).
  std::vector<mfem::Vector> rot_psi_true_;
  std::vector<mfem::Vector> rot_tcol_;       // u columns (+rho grad psi_k)
  std::vector<mfem::Vector> rot_cpsi_zeta_;  // water psi columns (zeta row)
  mfem::Vector rot_mpsi_, rot_r_, omega_;
  mfem::DenseMatrix rot_Pw_;
  std::unique_ptr<mfem::Coefficient> rot_psi_total_;
  void BuildRotationColumns();
  void BuildRotationCrossData();

  // The Tisserand gauge (the generalised door): the rho-weighted
  // vector mass, block-embedded for the solver's gauge representative.
  bool tisserand_gauge_ = false;
  mfem::OperatorHandle rot_gauge_M_;
  std::unique_ptr<mfem::BilinearForm> rot_gauge_form_;
  std::unique_ptr<mfem::BlockOperator> rot_gauge_block_;
  // Solid-attribute restriction of the gauge metric on fluid models
  // (the mantle Tisserand frame); the coefficient references the
  // marker, so both persist together.
  mfem::Array<int> rot_gauge_marker_;
  std::unique_ptr<mfem::RestrictedCoefficient> rot_gauge_rho_;

  // 2-D compatibility (as in the Eulerian class)
  mfem::Vector ones_, L_outer_;
  mfem::real_t outer_length_ = 0.0;

  // The one rule of the gravity forms, where the constructor was given
  // one.
  const mfem::IntegrationRule* gravity_rule_ = nullptr;
  template <class Integrator>
  Integrator* WithGravityRule(Integrator* integrator) const {
    if (gravity_rule_) {
      integrator->SetIntRule(gravity_rule_);
    }
    return integrator;
  }

  // The Eulerian-potential preconditioner
  // (SetEulerianPotentialPreconditioner): the nodal map G on the
  // potential's dofs, the buffer's rows of it kept from
  // SetPrescribedVacuumExtension(), and the solver S D^-1 S^T.
  bool eulerian_prec_ = true;
  bool prec_on_fold_ = false;
  bool profile_condense_ = false;
  std::unique_ptr<mfem::SparseMatrix> cov_G_, cov_G_buffer_;
#ifdef MFEM_USE_MPI
  std::unique_ptr<mfem::HypreParMatrix> pcov_G_, pcov_G_buffer_;
#endif
  std::unique_ptr<mfem::Solver> cov_prec_;
  /** @brief The map G, assembled at first use. */
  const mfem::Operator& PotentialChangeOfVariables();

  // null space and solver
  std::unique_ptr<NullSpaceProjector> projector_u_, projector_block_;
  // The rigid motions as made (kind 0 a translation, 1 a rotation, 2 a
  // region's rotation), their parts in the rate's border and in the
  // potential, and the operator's version the last were made for.
  struct RigidMotionData {
    mfem::Vector u;
    int kind;
    int axis;
  };
  std::vector<RigidMotionData> rigid_motions_;
  std::vector<mfem::Vector> rigid_border_, rigid_partner_;
  int rigid_partner_version_ = -1, rigid_pairs_version_ = -1;
  bool rigid_partners_ = false, block_projector_pairs_ = false;
  int partner_iterations_ = 0, partner_iterations_total_ = 0;
  mfem::real_t partner_tol_ = 1e-11;
  std::unique_ptr<mfem::IdentityOperator> disp_identity_;
  std::unique_ptr<mfem::BlockOperator> disp_gauge_block_;
  void RigidBorderPart(int j, mfem::Vector& n) const;
  void ComputeRigidPartners();
  // The block projector on the displacements alone, or on the pairs.
  void ResetBlockProjector(bool pairs);
  // Before a solve: the pairs for the operator as it is, where they are
  // projected, and the representative's rule with them.
  void EnsureRigidPairs();
  mfem::Array<int> offsets_;
  std::unique_ptr<mfem::BlockOperator> block_op_;
  std::unique_ptr<mfem::BlockDiagonalPreconditioner> block_prec_;
  std::unique_ptr<ProjectedOperator> projected_op_;
  std::unique_ptr<ProjectedSolver> projected_, projected_prec_;
  std::unique_ptr<mfem::IterativeSolver> minres_;  ///< MINRES or FGMRES
  std::unique_ptr<mfem::BlockVector> X_block_, B_block_;
  mfem::real_t shift_ = 1e-3;
  int outer_its_ = 0;
};

/**
 * @brief The linearised quasi-static problem with a genuinely *slipping*
 * fluid–solid interface in the referential formulation:
 * the broken displacement pair
 * @f$(u_s, u_f)@f$ on solid and fluid SubMeshes of the ball and the
 * single-valued referential potential @f$\zeta^1@f$ on the ball — the
 * three-block system.
 * EnableBrokenZeta() switches to the four-block broken-@f$\zeta@f$
 * organisation.
 *
 * **Blocks.**
 * - Solid row: the base class's material + geometric + referential-gravity
 *   operators on @f$u_s@f$ and the prescribed vacuum-extension folds,
 *   *plus* the fluid-region gravity assembled with the extension field
 *   @f$\tilde v = E_f u_s@f$ (the @f$a''@f$ and @f$a'@f$ forms folded
 *   through @f$E_f@f$) and the mismatch folds.
 * - Fluid row: the fluid's own material + geometric stiffness (the
 *   dictionary @f$\mu_b = \pi@f$ is the rheology's/background module's
 *   business, the note's @f$\mu_b = \pi@f$ lemma) and the mismatch
 *   gravity pieces in
 *   @f$w = u_f - E_f u_s@f$: the @f$\rho\,\mathrm{sym}(D\mathbf{g}_0)@f$
 *   mass term, the compensated @f$\tilde v@f$-coupling @f$G - M@f$, and
 *   the mismatch–potential coupling @f$\int\rho\,w\cdot\nabla\zeta^1@f$.
 * - Potential row: the base class's mapped Poisson + DtN block.
 * - Interface: the pressure form @f$B_\Sigma@f$ (NewSlipInterfaceMatrix)
 *   plus the penalty @f$\theta[B_n, -B_nJ; -J^TB_n, J^TB_nJ]@f$ on the
 *   normal-jump constraint @f$\nu\cdot[\![u]\!] = 0@f$, with
 *   augmented-Lagrangian iterations driving the jump to zero (or a
 *   multiplier block, EnableKKT()), interleaved with the Tikhonov
 *   refinement of the fluid gauge penalty (the fluid displacement is
 *   determined only up to linearised relabellings, exactly as in the
 *   welded gauged formulation).
 *
 * **Null space**: common translations @f$(t, t, 0)@f$ and *independent*
 * mapped rotations of shell and core (a frictionless axisymmetric
 * interface transmits no torque), plus the 2-D potential constant. With
 * the tapered extensions the translations are near-null rather than
 * exact (as for the vacuum extension).
 *
 * Serial and parallel in one class, as throughout: in parallel the
 * blocks are hypre products on true dofs with the cross-rank pairing
 * and extension operators.
 *
 * **Limitations**: the single-valued organisation assembles its
 * *mismatch* gravity pieces at @f$\varphi_e = \mathrm{id}@f$ only and
 * refuses a non-identity equilibrium mapping
 * (Diffeomorphism::IsIdentity); its elastic, @f$B_\Sigma@f$ and
 * referential gravity terms are fully mapped. Mapped and aspherical
 * backgrounds use the broken-@f$\zeta@f$ organisation
 * (EnableBrokenZeta()), assembled mapped throughout. One fluid region
 * inside a solid shell (the radial fluid extension is one-sided).
 */
class LinearQuasiStaticReferentialSelfGravitatingSlipProblem
    : public LinearQuasiStaticReferentialSelfGravitatingProblem {
 public:
  /** @brief Refused: the slipping classes do not yet carry the tidal
   * body force on the fluid displacement row, and a solid-row-only
   * load under-drives a fluid core by tens of percent. Welded
   * referential and maxwell solve tides (the base class). */
  // Deliberately hides the (non-virtual) base method: the slip classes
  // refuse tidal loads, and the front door aborts.
  void SetTidalLoad(mfem::VectorCoefficient&) {
    MFEM_ABORT(
        "SetTidalLoad: not yet supported by the slipping classes (the "
        "fluid row carries no tidal force); use the welded referential "
        "or maxwell treatment for tides.");
  }

  /**
   * @param fes_s Solid displacement space on a SubMesh of the ball; the
   * base class's displacement space.
   * @param fes_f Fluid displacement space on a SubMesh of the ball,
   * sharing @p fes_s's FiniteElementCollection.
   * @param fes_zeta Scalar potential space on the ball.
   * @param rheology The constitutive state, position-based coefficients
   * valid on *both* regions (a fluid region carries @f$\mu_b = \pi@f$
   * automatically through the bare conversion; RadialHydrostaticBackground
   * supplies exactly this).
   * @param density Referential density on both regions.
   * @param interface_pressure The referential pressure @f$\pi@f$ on
   * @f$\Sigma@f$ (the background's pressure field).
   * @param interface_marker Boundary attributes of @f$\Sigma@f$ on the
   * *solid* SubMesh.
   * @param gravitational_constant @f$G@f$ in the units of the problem.
   * @param dtn_degree Truncation degree of the DtN expansion.
   * @param background_zeta0 Optional @f$\zeta^0@f$; when null it is
   * solved from the density over solid *and* fluid.
   */
  LinearQuasiStaticReferentialSelfGravitatingSlipProblem(
      mfem::FiniteElementSpace* fes_s, mfem::FiniteElementSpace* fes_f,
      mfem::FiniteElementSpace* fes_zeta,
      const ReferentialElasticRheology& rheology, mfem::Coefficient& density,
      mfem::Coefficient& interface_pressure,
      const mfem::Array<int>& interface_marker,
      mfem::real_t gravitational_constant, int dtn_degree,
      mfem::Coefficient* background_zeta0 = nullptr);

  /**
   * @brief The prescribed fluid extension @f$\tilde v = E\,u_s@f$
   * (NewRadialFluidExtension): fluid vdofs from solid vdofs, interface
   * trace exact. Required before the first Solve(); the interior rule is
   * gauge, and agreement of observables between two @f$E@f$s is the
   * built-in invariance test. Copied.
   */
  void SetFluidExtension(const mfem::SparseMatrix& E);

#ifdef MFEM_USE_MPI
  /** @brief Parallel overload: @p E on true dofs
   * (NewRadialFluidExtension parallel overload). */
  void SetFluidExtension(const mfem::HypreParMatrix& E);
#endif

  /**
   * @brief The fluid gauge penalty @f$\epsilon\,2\mu_g\,\mathrm{dev}\,
   * \varepsilon(u_f):\mathrm{dev}\,\varepsilon(u_f')@f$ on the whole
   * fluid space (solver operator only; the interleaved refinement removes
   * the @f$O(\epsilon)@f$ bias). Assembled covariantly as
   * ElasticTensorIntegrator(C, map) with the deviatoric tensor and the
   * rheology's equilibrium mapping, so that a relabelled problem's
   * penalty is the pull-back of the unmapped one. Required before the
   * first Solve().
   */
  void SetFluidGauge(mfem::Coefficient& mu_gauge, mfem::real_t epsilon);

  /** @brief Solid-everywhere preconditioner mode for the
   * slipping organisations: the Krylov operator keeps the CLEAN fluid
   * block (physics + the AL constraint penalty, no gauge term) while
   * the fluid-block preconditioner stays on the
   * @f$+\epsilon_{\mathrm{prec}} Q_f@f$ matrix, and the per-sweep
   * Tikhonov term @f$\epsilon Q u_f@f$ of the AL right-hand side is
   * dropped (no operator bias to remove). @p eps_prec replaces the
   * SetFluidGauge() epsilon for the preconditioner matrix. AL paths
   * only (EnableKKT refuses the mode); combine with
   * SetGaugePlateauStop() for the per-sweep stagnation stop. */
  void SetGaugePreconditionerOnly(mfem::real_t eps_prec) override;

  /** @brief Constraint penalty @f$\theta@f$ (default 100) and the number
   * of augmented-Lagrangian iterations per Solve() (default 8; each
   * interleaves one Tikhonov refinement of the fluid gauge). On the KKT
   * path the count is the number of gauge-refinement solves, and
   * @f$\theta@f$ the augmentation of the displacement blocks. */
  void SetConstraint(mfem::real_t theta, int al_iterations);

  /**
   * @brief KKT (monolithic saddle-point) enforcement of the normal-jump
   * constraint, replacing the penalty + augmented-Lagrangian iterations
   * of the single-valued organisation: a multiplier @f$\lambda@f$ on the
   * interface trace joins the unknowns, the constraint row is the
   * Nanson-exact flux kernel @f$\oint \lambda\,(\nu\cdot
   * [\![\mathbf{v}]\!])\,dS@f$ (BoundaryNormalScalarIntegrator — exact
   * under mappings, all area factors cancelling), and one MINRES solves
   * @f$[S, C^T; C, 0]@f$ with the @f$\theta@f$-augmented blocks kept in
   * @f$S@f$ (Golub–Greif) and the @f$1/\theta@f$-scaled lumped interface
   * mass preconditioning the multiplier block. The outer loop shrinks to
   * the gauge refinements (no multiplier updates); SetConstraint()'s
   * iteration count sets the number of those refinement solves, all of
   * which run. Single-valued organisation only (EnableBrokenZeta() and
   * EnableKKT() are mutually exclusive).
   *
   * @param fes_scalar_solid Scalar space on the solid SubMesh; the
   * multiplier is its restriction to the interface boundary dofs. Equal
   * order with the displacement is the strictest constraint space (used
   * by the serial cross-check test). One order below is the mortar-style
   * choice: cheaper at an endpoint shift well below the mesh error, and
   * the recommended setting in 3-D, but not robust everywhere — with
   * quadratic displacements in 2-D it can make the gauge refinements
   * diverge. With a lower-order multiplier, check that
   * NormalJumpHistory() decreases. Not owned.
   */
  void EnableKKT(mfem::FiniteElementSpace* fes_scalar_solid);

  /** @brief Whether KKT enforcement is active. */
  bool KKTEnabled() const { return kkt_; }

  /** @brief The multiplier (interface normal-traction perturbation
   * paired with @f$\nu@f$) of the last KKT Solve(), on the interface
   * dofs of the space passed to EnableKKT(). */
  const mfem::Vector& KKTMultiplier() const { return lambda_; }

  /**
   * @brief Inexact sweeps (the AL sweeps of both organisations and the
   * KKT path's gauge refinements): the inner tolerance of the early
   * sweeps is relaxed to @p loose_rel and tightens geometrically to the
   * solver's relative tolerance, the final sweep always running at full
   * tolerance. Roughly
   * halves the cost on the 3-D benchmarks at a solver-endpoint shift an
   * order below the mesh error. The default @p loose_rel = 0 keeps every sweep
   * at full tolerance — the reproducible-endpoint mode that strict
   * comparisons and finite-difference studies must use.
   */
  void SetSweepTolerance(mfem::real_t loose_rel) {
    sweep_loose_rel_ = loose_rel;
  }

  /**
   * @brief Switch to the broken-@f$\zeta@f$ organisation:
   * the potential is composed
   * region-wise, @f$(\zeta_o, \zeta_f)@f$ on the outer (solid + buffer)
   * and fluid regions, the gravity sources are exact — the fluid
   * extension and every mismatch term drop, so SetFluidExtension() is
   * not required — and their place is taken by the interface form
   * @f$G_\Sigma@f$ (NewSlipGravityInterfaceMatrix) and the scalar-jump
   * constraint @f$\jump{\zeta^1} = \mathbf{b}\cdot\jump{\mathbf{v}}@f$,
   * imposed by penalty + augmented Lagrangian alongside the normal-jump
   * constraint. The vacuum extension (the outer region's own buffer
   * continuation) is still required. The DtN stays on the ball space
   * and is folded through the outer injection.
   *
   * @param fes_zeta_outer Scalar space on a SubMesh of the ball
   * covering every attribute EXCEPT the fluid (solid + buffer), sharing
   * @c fes_zeta's FiniteElementCollection (a shadow space,
   * SubMeshDofInjection::MakeShadowSpace).
   * @param theta_zeta Penalty for the scalar-jump constraint; the AL
   * iteration count is shared with SetConstraint().
   */
  void EnableBrokenZeta(mfem::FiniteElementSpace* fes_zeta_outer,
                        mfem::real_t theta_zeta);

  /** @brief Whether the broken-@f$\zeta@f$ organisation is active. */
  bool BrokenZetaEnabled() const { return broken_zeta_; }

  /**
   * @brief Diagnostic: override the field
   * @f$\mathbf{b} = F^{-T}\nabla\zeta^0@f$ used in the broken-@f$\zeta@f$
   * scalar-jump constraint kernels (Kvz, Pb) by an externally supplied
   * coefficient — e.g. the analytically composed physical gravity,
   * which is continuous across @f$\Sigma@f$ even when @f$F@f$ jumps
   * there, where the default's one-sided discrete composition is not.
   * Null restores the default. Call before the first Solve(); not
   * owned.
   */
  void SetBrokenConstraintGravity(mfem::VectorCoefficient* b) {
    b_override_ = b;
  }

  /** @brief Diagnostic: scale the whole
   * @f$G_\Sigma@f$ gravity-interface block family by @p s (0 drops it
   * symmetrically — the solve then targets a DIFFERENT physical
   * problem; only solver-structure comparisons are meaningful). */
  void ScaleBrokenGravityInterface(mfem::real_t s) { gs_scale_ = s; }

  /** @brief Scalar-jump energies @f$\sqrt{(c, c)_\Sigma}@f$,
   * @f$c = \jump{\zeta^1} - \mathbf{b}\cdot\jump{\mathbf{v}}@f$, at the end of
   * each AL iteration of the last broken-@f$\zeta@f$ Solve(). */
  const std::vector<mfem::real_t>& ZetaJumpHistory() const {
    return zeta_jump_history_;
  }

  /** @brief The outer-region potential @f$\zeta_o^1@f$ (broken mode). */
  const mfem::GridFunction& OuterPotential() const { return *zeta_o_gf_; }
  /** @brief The fluid-region potential @f$\zeta_f^1@f$ (broken mode). */
  const mfem::GridFunction& FluidPotential() const { return *zeta_f_gf_; }

  const mfem::GridFunction& FluidDisplacement() const { return *u_f_; }
  mfem::FiniteElementSpace& FluidSpace() { return *fes_f_; }

  void ResetSolution() override;

  /** @brief Normal-jump energies @f$\sqrt{j^T B_n j}@f$,
   * @f$j = u_s - J u_f@f$, at the end of each AL iteration of the last
   * Solve(). */
  const std::vector<mfem::real_t>& NormalJumpHistory() const {
    return jump_history_;
  }

  /** @brief The accumulated AL multiplier (dual vector on the
   * @f$(u_s, u_f)@f$ blocks): the discrete constraint reaction, i.e. the
   * interface normal-traction *perturbation* paired with @f$\nu@f$. */
  const mfem::BlockVector& ConstraintMultiplier() const { return *w_al_; }

  /**
   * @brief Diagnostic: @f$\|A_{\mathrm{blk}}(u_s, u_f, 0)\| /
   * (\|A\|_{\max}\|(u_s,u_f)\|)@f$ under the full three-block operator
   * (physical interface form included, penalty and gauge penalty
   * excluded). Assembles if needed. Single-valued organisation only.
   */
  mfem::real_t BlockNullPairResidual(const mfem::Vector& us_true,
                                     const mfem::Vector& uf_true);

  /** @brief Residuals of the slip null pairs: common translations, then
   * the independent solid and fluid mapped rotations. Single-valued
   * organisation: BlockNullPairResidual() (penalties excluded);
   * broken-@f$\zeta@f$ organisation: the full four-block solver operator,
   * constraint penalties included, normalised by its largest entry. */
  std::vector<mfem::real_t> SlipRigidPairResiduals();

  /** @brief Diagnostic (broken mode, after a Solve): the assembled
   * broken solver block @f$(i, j)@f$ applied to a true-dof vector —
   * per-block probes for localising a
   * non-covariant assembly term to its block. Slots: 0 the solid
   * displacement, 1 the fluid displacement, 2 @f$\zeta_o@f$, 3
   * @f$\zeta_f@f$. The blocks carry the constraint penalties
   * (@f$\theta@f$, @f$\theta_\zeta@f$) folded in, as the solver sees
   * them; the (2,2) block EXCLUDES the DtN fold, which differs between
   * a relabelled pair by the mesh-centroid centring alone. Serial and
   * parallel. */
  void ApplyBrokenBlock(int i, int j, const mfem::Vector& x,
                        mfem::Vector& y);

  /** @brief The space of broken slot @p i, for building probe fields
   * (see ApplyBrokenBlock). */
  mfem::FiniteElementSpace& BrokenSpace(int i);

  /** @brief Diagnostic (broken mode, after a Solve): one stored
   * interface kernel applied to a true-dof vector — the second level of
   * the per-block probes, separating the constraint kernels by their mapping ingredients. Kernels: "Bn" the normal-jump
   * @f$\nu\cdot\,\cdot\;\nu\cdot\,\cdot@f$ (solid u slot; the Nanson
   * @f$\nu@f$ alone), "Pb" the scalar-jump @f$b\otimes b@f$ mass (solid
   * u slot; the mapped @f$b = F^{-T}\nabla\zeta^0@f$), "Kvz" the mixed
   * @f$b@f$-kernel (zeta_s trial, solid u test), and "Mz" the plain
   * interface scalar mass (zeta_s slot; no mapping ingredient); "KvzT"
   * applies the transpose of "Kvz". */
  void ApplyBrokenKernel(const std::string& kernel, const mfem::Vector& x,
                         mfem::Vector& y);

  /** @brief The base-class fluid treatments are not meaningful here
   * (the fluid has its own space); use SetFluidGauge(). */
  void ConfigureFluidOperator(const mfem::Array<int>&, mfem::Coefficient&,
                              mfem::real_t, GaugePenalty,
                              Diffeomorphism*) override;

  void RegisterFields(mfem::DataCollection& dc) override;

 protected:
  void SetupSolver(mfem::OperatorHandle& A) override;
  bool SolveLinearSystem(const mfem::Vector& B, mfem::Vector& X) override;

 private:
  void RecomputeBackgroundPotential();
  void SetupSlipRigidModes();
  void AssembleSlipBlocks(mfem::OperatorHandle& A);
#ifdef MFEM_USE_MPI
  void AssembleSlipBlocksPar(mfem::OperatorHandle& A);
#endif

  // Broken-zeta organisation (EnableBrokenZeta).
  void AssembleBrokenBlocks(mfem::OperatorHandle& A);
#ifdef MFEM_USE_MPI
  void AssembleBrokenBlocksPar(mfem::OperatorHandle& A);
#endif
  void SetupSolverBroken(mfem::OperatorHandle& A);
  bool SolveLinearSystemBroken(const mfem::Vector& B, mfem::Vector& X);
  void SetupBrokenRigidModes();
  void DistributeBrokenPotential();

  mfem::FiniteElementSpace* fes_f_;
#ifdef MFEM_USE_MPI
  mfem::ParFiniteElementSpace* pfes_f_ = nullptr;
#endif
  mfem::Coefficient* pi_;
  mfem::Array<int> interface_marker_;
  std::unique_ptr<mfem::GridFunction> u_f_;

  // interface pairing (solid x fluid; vdofs in serial, true dofs in
  // parallel) and its transpose
  std::unique_ptr<mfem::SparseMatrix> J_, Jt_;
#ifdef MFEM_USE_MPI
  std::unique_ptr<mfem::HypreParMatrix> pJ_, pJt_;
#endif

  // fluid shadow of the potential space, zeta0 and g0 on the fluid
  std::unique_ptr<mfem::FiniteElementSpace> shadow_zeta_fluid_;
  std::unique_ptr<SubMeshDofInjection> injection_fluid_;
  std::unique_ptr<mfem::GridFunction> zeta0_fluid_;
  std::unique_ptr<mfem::GradientGridFunctionCoefficient> grad_zeta0_fluid_;
  std::unique_ptr<mfem::GridFunction> g0_fluid_gf_;

  // fluid extension, gauge and constraint parameters
  std::unique_ptr<mfem::SparseMatrix> Ef_;
#ifdef MFEM_USE_MPI
  std::unique_ptr<mfem::HypreParMatrix> pEf_;
#endif
  mfem::Coefficient* fluid_mu_gauge_ = nullptr;
  mfem::real_t fluid_gauge_eps_ = 0.0;
  // The gauge-free (1,1) solver block of SetGaugePreconditionerOnly:
  // physics + constraint penalty, no eps Q_f (the Krylov operator's
  // fluid block; the preconditioner keeps the +Q_f matrix).
  std::unique_ptr<mfem::SparseMatrix> S11_noq_;
#ifdef MFEM_USE_MPI
  std::unique_ptr<mfem::HypreParMatrix> pS11_noq_;
#endif
  mfem::real_t theta_ = 1.0e2;
  int al_iterations_ = 8;
  mfem::real_t sweep_loose_rel_ = 0.0;  ///< 0: every sweep at full tol

  // assembled physical blocks, the solver blocks with the constraint
  // penalty folded in (S**, A11_solve_), the penalty kernel Bn and the
  // fluid gauge penalty eps Q; serial sparse or hypre per the spaces,
  // with type-generic views (op_*) for the solver and diagnostics
  std::unique_ptr<mfem::SparseMatrix> A00_, A01_, A10_, A11_, A02_, A20_,
      A12_, A21_, S00_, S01_, S10_, A11_solve_, Qf_, Bn_;
#ifdef MFEM_USE_MPI
  std::unique_ptr<mfem::HypreParMatrix> pA00_, pA01_, pA10_, pA11_, pA02_,
      pA20_, pA12_, pA21_, pS00_, pS01_, pS10_, pA11_solve_, pQf_, pBn_;
#endif
  const mfem::Operator *op_A00_ = nullptr, *op_A01_ = nullptr,
                       *op_A10_ = nullptr, *op_A11_ = nullptr,
                       *op_A02_ = nullptr, *op_A20_ = nullptr,
                       *op_A12_ = nullptr, *op_A21_ = nullptr,
                       *op_S00_ = nullptr, *op_S01_ = nullptr,
                       *op_S10_ = nullptr, *op_S11_ = nullptr,
                       *op_Qf_ = nullptr, *op_Bn_ = nullptr,
                       *op_J_ = nullptr, *op_Jt_ = nullptr;

  // ---- KKT enforcement (EnableKKT) ----
  bool kkt_ = false;
  mfem::FiniteElementSpace* fes_lam_ = nullptr;
  mfem::Array<int> lam_dofs_;  ///< interface true dofs of fes_lam_
  // Constraint kernel N (u test x scalar trial) on true dofs; the
  // constraint row is its transpose restricted to lam_dofs_.
  std::unique_ptr<mfem::SparseMatrix> Nlam_;
#ifdef MFEM_USE_MPI
  std::unique_ptr<mfem::HypreParMatrix> pNlam_;
#endif
  const mfem::Operator* op_Nlam_ = nullptr;
  mfem::Vector lambda_, lam_mass_diag_;
  // Consistent theta-augmentation of the KKT solver blocks: theta *
  // N Mhat^{-1} N^T replaces theta * Bn (same kernel as the constraint
  // row, clustering the Schur complement at M_lam / theta).
  std::unique_ptr<mfem::SparseMatrix> SK00_, SK01_, SK10_, SK11_;
#ifdef MFEM_USE_MPI
  std::unique_ptr<mfem::HypreParMatrix> pSK00_, pSK01_, pSK10_, pSK11_;
#endif
  std::unique_ptr<mfem::Solver> prec11_kkt_;
  mfem::Array<int> offsets_kkt_;
  std::unique_ptr<NullSpaceProjector> projector_kkt_;
  std::unique_ptr<mfem::BlockOperator> block_op_kkt_;
  std::unique_ptr<mfem::BlockDiagonalPreconditioner> block_prec_kkt_;
  std::unique_ptr<mfem::Solver> prec_lam_;
  std::vector<std::unique_ptr<mfem::Operator>> kkt_ops_;
  std::unique_ptr<ProjectedOperator> projected_op_kkt_;
  std::unique_ptr<ProjectedSolver> projected_kkt_, projected_prec_kkt_;
  std::unique_ptr<mfem::MINRESSolver> minres_kkt_;
  std::unique_ptr<mfem::BlockVector> Xk_, Bk_;
  void SetupSolverKKT(mfem::OperatorHandle& A);
  bool SolveLinearSystemKKT(const mfem::Vector& B, mfem::Vector& X);

  // three-block solver
  mfem::Array<int> offsets3_;
  std::unique_ptr<NullSpaceProjector> projector3_;
  std::unique_ptr<mfem::BlockOperator> block_op3_;
  std::unique_ptr<mfem::BlockDiagonalPreconditioner> block_prec3_;
  std::unique_ptr<mfem::Solver> prec11_;
  std::unique_ptr<ProjectedOperator> projected_op3_;
  std::unique_ptr<ProjectedSolver> projected3_, projected_prec3_;
  std::unique_ptr<mfem::MINRESSolver> minres3_;
  std::unique_ptr<mfem::BlockVector> X3_, B3_, w_al_;
  std::vector<mfem::real_t> jump_history_;

  // ---- broken-zeta organisation (EnableBrokenZeta) ----
  bool broken_zeta_ = false;
  mfem::real_t theta_zeta_ = 0.0;
  mfem::FiniteElementSpace* fes_zo_ = nullptr;
  mfem::VectorCoefficient* b_override_ = nullptr;
  mfem::real_t gs_scale_ = 1.0;
#ifdef MFEM_USE_MPI
  mfem::ParFiniteElementSpace* pfes_zo_ = nullptr;
  std::unique_ptr<mfem::ParFiniteElementSpace> pfes_zs_solid_;
#endif
  std::unique_ptr<mfem::FiniteElementSpace> fes_zs_solid_;
  std::unique_ptr<mfem::GridFunction> zeta_o_gf_, zeta_f_gf_;
  std::vector<mfem::real_t> zeta_jump_history_;

  // transfers: Pzo (ball x outer injection), Pos (solid-scalar x
  // outer-scalar pairing over the whole solid), Jzsf (solid-scalar x
  // fluid-scalar pairing at Sigma); serial sparse or hypre true-dof.
  std::unique_ptr<mfem::SparseMatrix> Pzo_, Pos_, Jzsf_, PosT_, JzsfT_;
#ifdef MFEM_USE_MPI
  std::unique_ptr<mfem::HypreParMatrix> pPzo_, pPos_, pJzsf_, pPosT_,
      pJzsfT_;
#endif
  const mfem::Operator *op_Pzo_ = nullptr, *op_Pos_ = nullptr,
                       *op_PosT_ = nullptr, *op_Jzsf_ = nullptr,
                       *op_JzsfT_ = nullptr;

  // solver blocks (physical + both penalties + eps Q folded), row-major
  // 4x4; the (2,2) entry is the sparse part, completed by the DtN fold.
  std::array<std::unique_ptr<mfem::SparseMatrix>, 16> bzS_;
#ifdef MFEM_USE_MPI
  std::array<std::unique_ptr<mfem::HypreParMatrix>, 16> pbzS_;
#endif
  // constraint kernels on the solid side: scalar boundary mass Mz,
  // the (vector x scalar) coupling Kvz = oint (b.u) zeta, and the
  // (b x b) vector boundary mass Pb.
  std::unique_ptr<mfem::SparseMatrix> Mz_, Kvz_, Pb_;
#ifdef MFEM_USE_MPI
  std::unique_ptr<mfem::HypreParMatrix> pMz_, pKvz_, pPb_;
#endif
  const mfem::Operator *op_Mz_ = nullptr, *op_Kvz_ = nullptr,
                       *op_Pb_ = nullptr;

  // zeta_o solver block: sparse part + DtN folded through Pzo.
  std::unique_ptr<mfem::Operator> dtn_fold_;
  std::unique_ptr<mfem::SumOperator> S22_op_;
  std::unique_ptr<mfem::Solver> prec22_, prec33_;
  std::unique_ptr<mfem::SparseMatrix> prec22_mat_, prec33_mat_;
#ifdef MFEM_USE_MPI
  std::unique_ptr<mfem::HypreParMatrix> pprec22_mat_, pprec33_mat_;
#endif
  mfem::Vector ones_o_, ones_f_, L_outer_o_;
  mfem::real_t outer_length_o_ = 0.0;

  // four-block solver
  mfem::Array<int> offsets4_;
  std::unique_ptr<NullSpaceProjector> projector4_;
  std::unique_ptr<mfem::BlockOperator> block_op4_;
  std::unique_ptr<mfem::BlockDiagonalPreconditioner> block_prec4_;
  std::unique_ptr<ProjectedOperator> projected_op4_;
  std::unique_ptr<ProjectedSolver> projected4_, projected_prec4_;
  std::unique_ptr<mfem::MINRESSolver> minres4_;
  std::unique_ptr<mfem::BlockVector> X4_, B4_, w_al4_;
};

}  // namespace Calidore
