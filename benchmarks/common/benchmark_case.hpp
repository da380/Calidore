// ============================================================================
// benchmark_case.hpp
//
// What the drivers of the Love-number benchmark share: a case read from its
// manifest and set up for the formulation chosen by -method (the Eulerian
// LinearQuasiStaticMixedSelfGravitatingProblem for 'dahlen' and 'gauged',
// the referential and slipping classes for the others), the harmonic
// analysis of its solution on the interfaces of the solid, the translation
// that takes a solution to the centre-of-mass frame, and the writing of
// numbers as JSON.
//
// A case is what make_case.py writes: the mesh of the body and its buffer
// shell, the density and the bulk and shear moduli as L2 GridFunctions on
// it, and the manifest saying which layers are solid and which fluid, where
// the interfaces are and what G is in the model's units.
// ============================================================================

#pragma once

#include <mpi.h>

#include <chrono>
#include <cmath>
#include <functional>
#include <optional>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numbers>
#include <sstream>
#include <string>
#include <vector>

#include "Calidore.hpp"
#include "relabelling.hpp"

namespace benchmark {

using namespace mfem;
using namespace Calidore;

inline constexpr real_t kPi = std::numbers::pi_v<real_t>;

using Clock = std::chrono::steady_clock;
using BHC = BoundaryHarmonicCoefficients;
using Problem = LinearQuasiStaticMixedSelfGravitatingProblem;

// The fields of the model a case holds.
inline constexpr const char* kFields[] = {"rho", "kappa", "mu"};

// The field of the case's model file in which a fluid layer states its
// stratification: the excess of its Bullen parameter over one.
inline constexpr const char* kStratification = "bullen_excess";

// Where the parts of a case for a number of ranks are (partition_case.cpp).
inline std::string PartsDirectory(const planetmodel::MeshManifest& manifest,
                                  int ranks) {
  return (manifest.Path().parent_path() / ("parts_" + std::to_string(ranks)))
      .string();
}

// The radii inside a fluid layer at which the model's stratification
// changes: the edges of the layer's radial elements in the model file
// (a field's breakpoints are element edges there) across which the
// excess of the Bullen parameter goes from zero throughout one element
// to positive in the next, or jumps. They are the ends of the layers of
// the profile border.
inline std::vector<double> StratificationChanges(
    const planetmodel::ModelFile& file, int layer) {
  std::vector<double> radii;
  const auto excess = file.FieldOn(layer, kStratification).AsScalar();
  for (const auto& part : file.Parts()) {
    if (std::ranges::find(part.layers, layer) == part.layers.end()) {
      continue;
    }
    const auto [first, last] = part.Elements(layer);
    auto lower = [&](std::size_t e) { return part.element_bounds[2 * e]; };
    auto upper = [&](std::size_t e) { return part.element_bounds[2 * e + 1]; };
    auto at = [&](std::size_t e, double t) {
      return excess.Value(lower(e) + t * (upper(e) - lower(e)), 0.0, 0.0);
    };
    auto stratified = [&](std::size_t e) {
      for (const double t : {0.1, 0.3, 0.5, 0.7, 0.9}) {
        if (at(e, t) > 1e-12) {
          return true;
        }
      }
      return false;
    };
    for (auto e = first; e + 1 < last; e++) {
      const double below = at(e, 1.0 - 1e-6), above = at(e + 1, 1e-6);
      const bool jump = std::abs(above - below) >
                        1e-3 * std::max(std::abs(above), std::abs(below));
      if (stratified(e) != stratified(e + 1) || jump) {
        radii.push_back(upper(e));
      }
    }
  }
  return radii;
}

inline double Seconds(Clock::time_point since) {
  return std::chrono::duration<double>(Clock::now() - since).count();
}

// A number as JSON: null when not finite. 17 significant digits make the
// double round-trip exact, so differencing scripts see the solver's
// numbers, not 1-ulp reading noise.
inline std::string Num(real_t x) {
  if (!std::isfinite(x)) {
    return "null";
  }
  std::ostringstream os;
  os << std::setprecision(17) << x;
  return os.str();
}

template <class V>
std::string List(const V& v) {
  std::string s = "[";
  for (int i = 0; i < static_cast<int>(v.size()); i++) {
    s += (i ? ", " : "") + Num(v[i]);
  }
  return s + "]";
}

inline std::string List(const Vector& v) {
  return List(std::vector<real_t>(v.begin(), v.end()));
}

// The density on the fluid side of each interface, from the manifest's
// one-sided values: entry b - 1 for the boundary attribute b, zero for a
// boundary that is not a fluid-solid interface. The interface terms of the
// weak form want the fluid's density on boundary elements of the solid,
// which hold no fluid element to ask; the manifest holds the model's exact
// value there.
inline Vector FluidSideDensity(const planetmodel::MeshManifest& manifest,
                               int size) {
  Vector rho(size);
  rho = 0.0;
  const int first = manifest.Interfaces().front().attribute;
  for (const int fluid : manifest.FluidAttributes()) {
    for (const int b : manifest.FluidSolidInterfaces(fluid)) {
      rho[b - 1] = manifest.Interfaces()[b - first].ValueBeside("rho", fluid);
    }
  }
  return rho;
}

// A scalar field carried on two SubMeshes at once: the slipping methods
// evaluate one set of constitutive coefficients on both the solid and
// the fluid spaces, and a GridFunctionCoefficient is bound to one mesh.
// Dispatched on the mesh of the transformation.
class TwoRegionCoefficient : public Coefficient {
 public:
  TwoRegionCoefficient(GridFunction& a, GridFunction& b)
      : a_(&a), ca_(&a), cb_(&b) {}
  real_t Eval(ElementTransformation& T, const IntegrationPoint& ip) override {
    return T.mesh == a_->FESpace()->GetMesh() ? ca_.Eval(T, ip)
                                              : cb_.Eval(T, ip);
  }

 private:
  GridFunction* a_;
  GridFunctionCoefficient ca_, cb_;
};

// The radial functions of one harmonic in one layer: for a field f and the
// harmonic Y_i, the polynomial a(r) of degree modes - 1 that is closest to
// the field in the layer,
//
//   scalar      minimising int (f - a Y_i)^2 dV
//   radial      minimising int (f . x^ - a Y_i)^2 dV
//   tangential  minimising int |f - (f . x^) x^ - a grad_1 Y_i|^2 dV
//
// over the elements of the given attribute. The polynomial is a sum of
// Chebyshev polynomials in the radius taken to [-1, 1] over the layer; what
// is returned are its values at the given radii. For a field that is a
// radial function times the harmonic this recovers the radial function.
enum class RadialPart { Scalar, Radial, Tangential };

inline Vector RadialFunction(ParMesh& mesh, int attribute, real_t r_inner,
                             real_t r_outer, const SurfaceHarmonics& basis,
                             int i, RadialPart part, Coefficient* scalar,
                             VectorCoefficient* vector, const Vector& radii,
                             int modes = 8, int quadrature_order = 12) {
  const int dim = mesh.Dimension();
  DenseMatrix A(modes);
  Vector b(modes), x(dim), Y, f(dim), T_k(modes);
  DenseMatrix gradY;
  A = 0.0;
  b = 0.0;
  auto chebyshev = [&](real_t r, Vector& T) {
    const real_t xi = std::min(
        1.0, std::max(-1.0, (2.0 * r - r_inner - r_outer) /
                                (r_outer - r_inner)));
    T[0] = 1.0;
    if (modes > 1) {
      T[1] = xi;
    }
    for (int k = 2; k < modes; k++) {
      T[k] = 2.0 * xi * T[k - 1] - T[k - 2];
    }
  };
  for (int e = 0; e < mesh.GetNE(); e++) {
    if (mesh.GetAttribute(e) != attribute) {
      continue;
    }
    ElementTransformation* T = mesh.GetElementTransformation(e);
    const IntegrationRule& ir =
        IntRules.Get(T->GetGeometryType(), quadrature_order);
    for (int q = 0; q < ir.GetNPoints(); q++) {
      const IntegrationPoint& ip = ir.IntPoint(q);
      T->SetIntPoint(&ip);
      T->Transform(ip, x);
      const real_t r = x.Norml2(), w = ip.weight * T->Weight();
      basis.EvalWithGradient(x, Y, gradY);
      chebyshev(r, T_k);
      real_t weight = 0.0, value = 0.0;
      if (part == RadialPart::Scalar) {
        weight = Y[i] * Y[i];
        value = scalar->Eval(*T, ip) * Y[i];
      } else {
        vector->Eval(f, *T, ip);
        if (part == RadialPart::Radial) {
          weight = Y[i] * Y[i];
          value = (f * x) / r * Y[i];
        } else {
          for (int c = 0; c < dim; c++) {
            weight += gradY(c, i) * gradY(c, i);
            value += f[c] * gradY(c, i);
          }
        }
      }
      for (int k = 0; k < modes; k++) {
        b[k] += w * value * T_k[k];
        for (int j = 0; j < modes; j++) {
          A(k, j) += w * weight * T_k[k] * T_k[j];
        }
      }
    }
  }
  MPI_Allreduce(MPI_IN_PLACE, A.HostReadWrite(), modes * modes,
                MPITypeMap<real_t>::mpi_type, MPI_SUM, mesh.GetComm());
  MPI_Allreduce(MPI_IN_PLACE, b.HostReadWrite(), modes,
                MPITypeMap<real_t>::mpi_type, MPI_SUM, mesh.GetComm());
  Vector values(radii.Size());
  values = 0.0;
  if (A.Trace() <= 0.0) {
    return values;
  }
  Vector a(modes);
  DenseMatrixInverse inverse(A);
  inverse.Mult(b, a);
  for (int s = 0; s < radii.Size(); s++) {
    chebyshev(radii[s], T_k);
    values[s] = a * T_k;
  }
  return values;
}

// The analysis of U, V and phi on one interface of the solid.
struct InterfaceAnalysis {
  planetmodel::MeshManifest::Interface interface;
  std::unique_ptr<BHC> radial, tangential, scalar;
  // The gravity of the background at the interface.
  real_t gravity = 0.0;
};

// What a driver asks of a case.
struct CaseOptions {
  const char* manifest = "case.json";
  bool model_fields = true;
  int order = 2;
  int order_phi = 0;  // the potential space's order; 0: the displacement's
  int dtn_degree = 16;
  int lmax = 6;
  int solver = 1;
  real_t rel_tol = 1e-10;
  bool no_fluid_gradient = false;
  bool diagnostics = false;
  bool gauged = false;
  real_t gauge_eps = 1e-2;
  int gauge_refinements = 3;
  real_t gauge_prec_eps = 0.0;    // > 0: solid-everywhere prec experiment
  real_t gauge_plateau = 0.0;     // > 0: stagnation stop ratio (with -gpe)
  real_t mx_beta0 = -1.0;         // maxwell: physical-phase dt/tau
  real_t mx_prec_eps = 0.0;       // maxwell: frozen-preconditioner epsilon
  const char* cmb = "full";
  bool cmb_keep_inner = false;    // keep fluid-enclosed solids meshed
  int level_border = 0;           // dahlen: level-border nodes (0: off)
  bool level_monolithic = false;  // dahlen: solve the bordered system
                                  // monolithically (MINRES) instead of
                                  // by the elimination (3-D only)
  int profile_border = 0;         // dahlen: profile-border degree (0: off)
  real_t taper_power = 1.0;       // referential: the buffer's taper
  real_t taper_radial = 0.0;      // its power of the radius
  real_t cavity_taper = 2.0;      // -profile-fluid: the core's taper
  int profile_fluid = -1;         // referential: the fluid by its pressure
                                  // profile; the degree of gamma (-1: off)
  bool eliminate_border = false;  // -profile-fluid: the border eliminated
  int fluid_survey = 0;           // -profile-fluid: bins of the layer survey
                                  // in place of the fields
  bool profile_unstable_neutral = false;  // treat unstable levels as neutral
  bool profile_survey = false;  // profile border: layers by the survey alone
  // dahlen: the pressure split on the gravitating solve (-up)
  bool psplit = false;
  real_t psplit_theta = 1.0;
  int psplit_cheb = 4;
  real_t psplit_scale = 4.0;
  bool psplit_region = false;
  real_t prec_full = -1.0;   // < 0: library default; 0: elastic-only AMG;
                             // > 0: AMG on the full operator, this shift factor
  bool block_gmres = false;  // force FGMRES for the block solves
  bool block_minres = false; // force MINRES (default: the class's choice)
  bool eulerian_prec = true; // referential: the Eulerian-potential preconditioner
  bool prec_on_fold = false; // referential: AMG on the folded displacement block
  bool pmg = false;          // p-multigrid on the displacement block
  bool matrix_free = false;  // the displacement block with no matrix
  bool matrix_free_potential = false;  // and the potential's preconditioner
  bool matrix_free_operators = false;  // nothing of the fine spaces assembled
  int matrix_free_quadrature = -1;     // rules of order 2 p + this
  const char* method = "dahlen";
  real_t slip_theta = 1e2;
  real_t gs_scale = 1.0;
  int al_iterations = 8;
  real_t sweep_tol = 1e-3;
  bool kkt = false;
  int kkt_order = 0;
  int gauge_kkt = 0;  // 0: penalty; 1: KKT; 2: KKT with the MGW prec
  real_t map_amplitude = 0.0;
  bool map_interp = false;
  real_t map_shift = 0.0;
  int map_shift_interface = 1;
  const char* profiles = "";

  void Add(OptionsParser& args) {
    args.AddOption(&method, "-method", "--method",
                   "The formulation solved: 'dahlen' (Eulerian, fluid "
                   "eliminated; -cmb picks its interface treatment), "
                   "'gauged' (Eulerian, gauged fluid in the displacement "
                   "space), 'referential' (welded gauged referential: bare "
                   "moduli from p0, S_e = -p0 I), 'maxwell' (the welded "
                   "referential problem with the fluid treated by MAXWELL "
                   "RELAXATION, the secular route), 'slip' (broken "
                   "displacement pair, single-valued zeta) or "
                   "'slip_broken' (broken zeta as well). The referential "
                   "methods need a case with the p0 field.");
    args.AddOption(&mx_beta0, "-mxbeta", "--maxwell-beta0",
                   "Maxwell method: the physical-phase dt/tau (< 0: the "
                   "library default, which resolves the N^2 < 0 plateau; "
                   "10-30 is cheaper on neutral/stable models).");
    args.AddOption(&mx_prec_eps, "-mxpe", "--maxwell-prec-eps",
                   "Maxwell method: > 0 builds the displacement "
                   "preconditioner once on the operator at this moderate "
                   "epsilon and holds it for the whole continuation "
                   "(MaxwellRelaxationOptions::prec_eps); 0 keeps the "
                   "iteration-spike reuse heuristic.");
    args.AddOption(&map_amplitude, "-map", "--map-amplitude",
                   "Amplitude of the interior relabelling of the "
                   "relabelled 3-D benchmark: the same "
                   "spherical physical problem described from laterally "
                   "relabelled coordinates, so the reference stays exact "
                   "while every mapped code path acts. Referential "
                   "methods only (referential, slip_broken); needs the "
                   "case's radial_profiles.txt. Zero (default): off.");
    args.AddOption(&map_interp, "-map-interp", "--map-interpolated-f",
                   "-map-exact", "--map-exact-f",
                   "Use the nodal interpolant of the relabelling (the "
                   "discrete change-of-variables mode) instead of the "
                   "exact analytic mapping.");
    args.AddOption(&map_shift, "-map-shift", "--map-shift",
                   "Degree-0 interface shift eps (the perturbation "
                   "family): the named reference "
                   "interface moves radially by eps, the physical model "
                   "being the perturbed spherical one — pair with "
                   "-profiles of THAT model. Methods referential and "
                   "slip_broken only. "
                   "Zero (default): off.");
    args.AddOption(&map_shift_interface, "-map-shift-interface",
                   "--map-shift-interface",
                   "Which interior interface the shift moves (1 = the "
                   "innermost).");
    args.AddOption(&profiles, "-profiles", "--profiles",
                   "Radial-profiles file overriding the case's own: the "
                   "PERTURBED model's profiles for a shift run.");
    args.AddOption(&slip_theta, "-theta", "--slip-theta",
                   "Constraint penalty of the slipping methods (both the "
                   "normal and, broken, the scalar jump).");
    args.AddOption(&al_iterations, "-al", "--al-iterations",
                   "Augmented-Lagrangian iterations per solve (slipping "
                   "methods).");
    args.AddOption(&gs_scale, "-gs-scale", "--gravity-interface-scale",
                   "DIAGNOSTIC (slip_broken): scale on the broken-zeta "
                   "gravity interface form G_Sigma and its vz couplings; "
                   "0 drops them. Changes the physics — for differential "
                   "mapped-vs-unmapped leakage tests only.");
    args.AddOption(&gauge_kkt, "-gauge-kkt", "--gauge-kkt",
                   "Gauged method only: enforce the fluid gauge by the "
                   "exact KKT saddle instead of the epsilon penalty "
                   "(1: diagonal preconditioner, 2: with the "
                   "Murphy-Golub-Wathen composite on the multiplier "
                   "slot; 0: penalty, the default).");
    args.AddOption(&kkt_order, "-kkt-order", "--kkt-multiplier-order",
                   "Polynomial order of the KKT multiplier space "
                   "(0: the potential space's order). Lower orders "
                   "shrink the multiplier block and improve the "
                   "inf-sup margin of equal-order traces.");
    args.AddOption(&kkt, "-kkt", "--kkt", "-no-kkt", "--no-kkt",
                   "Enforce the slip constraint by a monolithic KKT "
                   "multiplier block (single-valued slip only) instead "
                   "of penalty + augmented Lagrangian; -al then bounds "
                   "the gauge refinements (2-3 suffice).");
    args.AddOption(&sweep_tol, "-sweep-tol", "--al-sweep-tolerance",
                   "Loose relative tolerance of the early AL sweeps "
                   "(geometric tightening to -rt, final sweep at -rt; "
                   "SetSweepTolerance). Roughly halves the slip cost at "
                   "a solver-endpoint shift ~1e-3, an order below the "
                   "mesh error. 0: every sweep at full tolerance — "
                   "required for finite-difference (-map-shift) studies "
                   "and strict solver comparisons.");
    args.AddOption(&cmb, "-cmb", "--cmb-approximation",
                   "Fluid-interface treatment of the Dahlen path: 'full' "
                   "(stratified, F1+F2+F3), 'nomass' (drop the fluid mass "
                   "term F1), 'uniform' (nomass with a constant fluid-side "
                   "density, the region's outermost interface value: the "
                   "standard unmeshed-core condition of the GIA codes), "
                   "'winkler' (uniform without the interface potential "
                   "coupling F3: buoyancy alone).");
    args.AddOption(&level_border, "-level-border", "--level-border",
                   "Methods dahlen and referential: close the reduction's free function with "
                   "the level border on a grid of "
                   "this many nodes in Phi_0 per fluid region (0: off). "
                   "Turns degree 0 into the compressible fluid problem and "
                   "leaves the sphere's l >= 1 untouched.");
    args.AddOption(&taper_power, "-taper", "--taper-power",
                   "The referential methods: the power of the radial taper "
                   "of the displacement's continuation across the buffer. "
                   "The continued displacement falls from the surface's to "
                   "zero at the outer sphere as that power of the distance "
                   "to it.");
    args.AddOption(&taper_radial, "-taper-radial", "--taper-radial",
                   "The buffer's taper times this power of the radius over "
                   "the body's (2 matches the background gravity's fall).");
    args.AddOption(&cavity_taper, "-cavity-taper", "--cavity-taper",
                   "With -profile-fluid: the power of the taper of the "
                   "continuation into the core.");
    args.AddOption(&fluid_survey, "-profile-fluid-survey",
                   "--profile-fluid-survey",
                   "With -profile-fluid and a degree: find further layers "
                   "of the fluid from its profile's excess, surveyed in "
                   "this many bins of its levels (0: the layers are the "
                   "model's fluid layers).");
    args.AddOption(&eliminate_border, "-eliminate-border",
                   "--eliminate-border", "-no-eliminate-border",
                   "--no-eliminate-border",
                   "With -profile-fluid: solve by eliminating the fluid's "
                   "border in place of the fields "
                   "(SetProfileFluidCondensation).");
    args.AddOption(&profile_fluid, "-profile-fluid", "--profile-fluid",
                   "Method referential: the fluid core by its pressure "
                   "profile (SetProfileFluid), on the discrete equilibrium "
                   "potential of the profile (EquilibriumPotential), with "
                   "the radial continuation. 0: a neutral core, one "
                   "number; d > 0: a stratified core, gamma a polynomial "
                   "of degree d in the level, the stratification the "
                   "model file's (bullen_excess). -1: off. One fluid core "
                   "inside a solid shell; identity mapping; no tidal leg.");
    args.AddOption(&profile_border, "-profile-border", "--profile-border",
                   "Method dahlen: close the reduction's free function with "
                   "the profile border, the dual form of the closure, with "
                   "polynomials of this degree in Phi_0 on each stratified "
                   "layer of a fluid region (0: off). A neutral layer "
                   "carries one number whatever the degree. The fluid "
                   "layers of the case's model must state their "
                   "stratification (the field bullen_excess of the model "
                   "file).");
    args.AddOption(&profile_unstable_neutral, "-profile-unstable-neutral",
                   "--profile-unstable-neutral", "-no-profile-unstable-neutral",
                   "--no-profile-unstable-neutral",
                   "With -profile-border: treat unstably stratified levels "
                   "as neutral instead of refusing them.");
    args.AddOption(&profile_survey, "-profile-survey", "--profile-survey",
                   "-no-profile-survey", "--no-profile-survey",
                   "With -profile-border: leave the layers of each fluid "
                   "region to the border's survey. Off, they end where the "
                   "case's model says the stratification changes kind or "
                   "jumps.");
    args.AddOption(&psplit, "-up", "--pressure-split", "-no-up",
                   "--no-pressure-split",
                   "Dahlen: solve the gravitating system with the pressure "
                   "split (u, p, phi) block MINRES (near-incompressible / "
                   "strongly relaxed material; parallel, order >= 2).");
    args.AddOption(&psplit_theta, "-upt", "--pressure-split-theta",
                   "Pressure-split volumetric partition (1: Herrmann).");
    args.AddOption(&psplit_cheb, "-upc", "--pressure-split-chebyshev",
                   "Chebyshev order on the Schur block (0: Jacobi).");
    args.AddOption(&psplit_scale, "-ups", "--pressure-split-schur-scale",
                   "Factor on the Schur weight.");
    args.AddOption(&prec_full, "-pfull", "--prec-full-operator",
                   "Where the displacement AMG is built: > 0 on the full "
                   "operator (elastic + gravity) with this multiple of the "
                   "free-body mass shift; 0 on the elastic stiffness alone; "
                   "< 0 the library default (full operator, 100).");
    args.AddOption(&block_gmres, "-gmres", "--block-gmres", "-no-gmres",
                   "--no-block-gmres",
                   "FGMRES for the gravitating block solves (the "
                   "referential class's default; MINRES is the mixed "
                   "class's).");
    args.AddOption(&eulerian_prec, "-eulerian-prec", "--eulerian-prec",
                   "-no-eulerian-prec", "--no-eulerian-prec",
                   "Method referential: precondition through the change of "
                   "variables to the Eulerian potential (the class's "
                   "default); off, the block diagonal alone.");
    args.AddOption(&matrix_free, "-mf", "--matrix-free", "-no-mf",
                   "--no-matrix-free",
                   "Method dahlen: the displacement block with no matrix "
                   "(SetMatrixFree); solid bodies, and a device that the "
                   "forms' partial assembly takes (-d ceed-cpu).");
    args.AddOption(&matrix_free_potential, "-mf-phi",
                   "--matrix-free-potential", "-no-mf-phi",
                   "--no-matrix-free-potential",
                   "With -mf: the potential's preconditioner with no matrix "
                   "as well (SetPotentialPreconditionerMatrixFree).");
    args.AddOption(&matrix_free_operators, "-mf-all", "--matrix-free-all",
                   "-no-mf-all", "--no-matrix-free-all",
                   "Method dahlen: the potential's operator and the "
                   "couplings with no matrix as well as -mf and -mf-phi "
                   "(MixedProblemConstruction::matrix_free).");
    args.AddOption(&matrix_free_quadrature, "-mf-q", "--matrix-free-quadrature",
                   "With -mf or -mf-all: integration rules of order 2 p + "
                   "this for the forms with no matrix "
                   "(MatrixFreePMultigrid::Options::quadrature_excess; "
                   "negative: the forms' own).");
    args.AddOption(&pmg, "-pmg", "--p-multigrid", "-no-pmg",
                   "--no-p-multigrid",
                   "Methods dahlen and referential: the displacement block's "
                   "preconditioner as a p-multigrid with the AMG on its "
                   "coarsest level (SetPreconditionerPMultigrid).");
    args.AddOption(&prec_on_fold, "-prec-on-fold", "--prec-on-fold",
                   "-no-prec-on-fold", "--no-prec-on-fold",
                   "Method referential: build the displacement block's AMG "
                   "on the block with the folds of the vacuum extension and "
                   "the eliminated fluid (off is the class's default).");
    args.AddOption(&block_minres, "-minres", "--block-minres", "-no-minres",
                   "--no-block-minres",
                   "MINRES for the gravitating block solves (the mixed "
                   "class's default).");
    args.AddOption(&psplit_region, "-upr", "--pressure-split-per-region",
                   "-no-upr", "--no-pressure-split-per-region",
                   "Continuous pressure per material region.");
    args.AddOption(&level_monolithic, "-level-mono", "--level-monolithic",
                   "-no-level-mono", "--no-level-monolithic",
                   "With -level-border: solve the bordered system "
                   "monolithically (one MINRES on [A B; B^T Db]) instead "
                   "of by the cached-column elimination. 3-D only.");
    args.AddOption(&cmb_keep_inner, "-cmb-keep-inner",
                   "--cmb-keep-inner-core", "-cmb-drop-inner",
                   "--cmb-drop-inner-core",
                   "The non-full -cmb rungs drop solid regions enclosed by "
                   "the fluid (an inner core) from the displacement SubMesh "
                   "and fold their attributes into the fluid region, since "
                   "the published condition models nothing below the CMB "
                   "(the background density still sources Phi_0). "
                   "-cmb-keep-inner keeps them meshed, isolating the inner "
                   "core's own contribution.");
    args.AddOption(&gauged, "-gauged", "--gauged", "-dahlen", "--dahlen",
                   "Gauged fluid treatment: the fluid layers join the "
                   "displacement SubMesh with their bulk modulus and a gauge "
                   "shear penalty, instead of Dahlen's "
                   "interface and fluid-mass terms.");
    args.AddOption(&gauge_eps, "-geps", "--gauge-epsilon",
                   "Gauge penalty factor epsilon (gauged fluid).");
    args.AddOption(&gauge_refinements, "-gref", "--gauge-refinements",
                   "Tikhonov refinement steps per solve (gauged fluid).");
    args.AddOption(&gauge_prec_eps, "-gpe", "--gauge-prec-epsilon",
                   "Solid-everywhere preconditioner experiment (gauged "
                   "fluid, block MINRES only): the Krylov operator is the "
                   "CLEAN A, the preconditioner is built on A + eps_prec "
                   "Q with this eps_prec, refinements off; run with a "
                   "matched -rt (the residual plateaus at the load's "
                   "near-kernel content). 0: off.");
    args.AddOption(&gauge_plateau, "-gps", "--gauge-plateau-stop",
                   "Stagnation stop for -gpe: chunked MINRES restarts, "
                   "stopping when a chunk's residual exceeds this ratio "
                   "of the previous one (the near-kernel plateau); run "
                   "with a tight -rt and one tolerance serves every "
                   "degree. 0: off.");
    args.AddOption(&manifest, "-c", "--case", "Manifest of the case.");
    args.AddOption(&model_fields, "-model-fields", "--model-fields",
                   "-gf-fields", "--gf-fields",
                   "Eulerian methods (dahlen, gauged): the constitutive "
                   "coefficients from the case's model file, planetmodel's "
                   "own interpolants evaluated at the integration points "
                   "(the default where the case holds a model file), or "
                   "from the exported .gf fields. The referential methods "
                   "read the .gf fields. Either way a fluid layer's "
                   "stratification is the model file's.");
    args.AddOption(&order, "-o", "--order", "Finite element order.");
    args.AddOption(&order_phi, "-ophi", "--order-phi",
                   "Order of the potential space (0: the displacement's). "
                   "One order higher restores the displacement's optimal "
                   "L2 rate, which the gradient of the projected background "
                   "potential otherwise holds one order down "
                   "(benchmarks/elastic/manufactured); about twice the "
                   "cost.");
    args.AddOption(&dtn_degree, "-deg", "--dtn-degree",
                   "DtN expansion degree.");
    args.AddOption(&lmax, "-lmax", "--max-degree", "Highest harmonic degree.");
    args.AddOption(&solver, "-s", "--solver",
                   "0: Schur-complement CG, 1: block MINRES.");
    args.AddOption(&rel_tol, "-rt", "--rel-tol", "Relative solver tolerance.");
    args.AddOption(&no_fluid_gradient, "-no-fluid-gradient",
                   "--no-fluid-gradient", "-fluid-gradient",
                   "--fluid-gradient",
                   "Set d rho / d Phi_0 to zero in the fluid, as it is for a "
                   "uniform layer, instead of computing it from the fields.");
    args.AddOption(&diagnostics, "-diag", "--diagnostics", "-no-diag",
                   "--no-diagnostics",
                   "Print rigid-mode residuals and potential-block Ritz "
                   "values.");
  }
};

// A case set up for solving. When the case has been partitioned for the
// number of ranks each rank reads its own part; else the mesh and the fields
// are read in serial on every rank and handed to the parallel mesh by the
// partitioning.
class Case {
 public:
  // A rheology to build the Eulerian problem with in place of the elastic
  // one of the case's moduli (the viscoelastic family's Maxwell layers):
  // called once, during construction, with the displacement SubMesh and
  // the case's bulk and shear moduli on it. The rheology returned must
  // outlive the Case; null keeps the elastic one.
  using RheologyFactory = std::function<const Rheology*(
      ParSubMesh& displacement_mesh, Coefficient& kappa, Coefficient& mu)>;

  explicit Case(const CaseOptions& options,
                const RheologyFactory& rheology_factory = {})
      : options_(options), manifest(options.manifest) {
    const bool root = Mpi::Root();
    const auto start = Clock::now();
    MFEM_VERIFY(options.dtn_degree >= options.lmax,
                "The DtN degree must reach lmax.");
    if (root) Print(manifest, std::cout);
    G = manifest.G();
    const int rank = Mpi::WorldRank();
    const std::string parts = PartsDirectory(manifest, Mpi::WorldSize());
    if (std::ifstream(MakeParFilename(parts + "/mesh.", rank)).good()) {
      if (root) {
        std::cout << "Reading the parts in " << parts << "\n";
      }
      std::ifstream mesh_in(MakeParFilename(parts + "/mesh.", rank));
      parent = std::make_unique<ParMesh>(MPI_COMM_WORLD, mesh_in, false, 1,
                                         false);
      elements = parent->GetGlobalNE();
      auto read = [&](const char* name) {
        std::ifstream in(
            MakeParFilename(parts + "/" + name + ".", rank));
        MFEM_VERIFY(in.good(), "A part of " << name << " is missing.");
        return std::make_unique<ParGridFunction>(parent.get(), in);
      };
      rho = read("rho");
      kappa = read("kappa");
      mu = read("mu");
      if (manifest.HasField("p0")) {
        p0 = read("p0");
      }
    } else {
      Mesh serial = LoadMesh(manifest);
      elements = serial.GetNE();
      auto rho_s = LoadField(manifest, serial, "rho");
      auto kappa_s = LoadField(manifest, serial, "kappa");
      auto mu_s = LoadField(manifest, serial, "mu");
      auto p0_s = manifest.HasField("p0") ? LoadField(manifest, serial, "p0")
                                          : nullptr;
      std::unique_ptr<int[]> partitioning(
          serial.GeneratePartitioning(Mpi::WorldSize()));
      parent = std::make_unique<ParMesh>(MPI_COMM_WORLD, serial,
                                         partitioning.get());
      auto distribute = [&](const GridFunction& f) {
        return std::make_unique<ParGridFunction>(parent.get(), &f,
                                                 partitioning.get());
      };
      rho = distribute(*rho_s);
      kappa = distribute(*kappa_s);
      mu = distribute(*mu_s);
      if (p0_s) {
        p0 = distribute(*p0_s);
      }
    }
    dim = parent->Dimension();
    MFEM_VERIFY(dim == 3, "The benchmark is for balls.");

    // The method solved: the Eulerian pair share the
    // LinearQuasiStaticMixedSelfGravitatingProblem, the referential family
    // its own construction below.
    MFEM_VERIFY(!options.gauged || std::string(options.method) == "dahlen" ||
                    std::string(options.method) == "gauged",
                "-gauged chooses the gauged Eulerian method: it cannot be "
                "combined with -method "
                    << options.method << ".");
    method = options.gauged ? "gauged" : options.method;
    MFEM_VERIFY(method == "dahlen" || method == "gauged" ||
                    method == "referential" || method == "maxwell" ||
                    method == "slip" || method == "slip_broken",
                "-method must be dahlen, gauged, referential, maxwell, "
                "slip or slip_broken.");
    eulerian = method == "dahlen" || method == "gauged";
    const bool slip_method = method == "slip" || method == "slip_broken";
    // -level-border with -method referential: the eliminated fluid
    // through the potential glue and the border (the referential
    // closure); the gauged
    // fluid is not configured.
    const bool ref_eliminated =
        method == "referential" && options.level_border > 0;
    MFEM_VERIFY(!ref_eliminated || (options.map_amplitude == 0.0 &&
                                    options.map_shift == 0.0),
                "-level-border with -method referential: identity "
                "equilibrium mapping only (the glue's mapped variant is "
                "not built).");
    const bool ref_profile =
        method == "referential" && options.profile_fluid >= 0;
    ref_profile_ = ref_profile;
    MFEM_VERIFY(options.profile_fluid < 0 || method == "referential",
                "-profile-fluid is built on the referential class "
                "(-method referential).");
    MFEM_VERIFY(!ref_profile || (options.level_border == 0 &&
                                 options.map_shift == 0.0 &&
                                 options.gauge_prec_eps == 0.0 &&
                                 !(options.map_amplitude != 0.0 &&
                                   options.map_interp)),
                "-profile-fluid: not with -level-border, an interface "
                "shift, the relabelling's interpolant or a gauge knob "
                "(the relabelling -map is taken by its formula).");
    MFEM_VERIFY(!options.level_monolithic || method == "dahlen",
                "-level-mono is the mixed class's route (-method dahlen).");
    MFEM_VERIFY(options.profile_border == 0 || method == "dahlen",
                "-profile-border is built on the mixed class "
                "(-method dahlen).");
    MFEM_VERIFY(options.profile_border == 0 || options.level_border == 0,
                "-profile-border and -level-border are two forms of one "
                "closure; choose one.");
    MFEM_VERIFY(!ref_eliminated || options.gauge_prec_eps == 0.0,
                "-gpe is a gauge-treatment knob; the eliminated fluid "
                "has no gauge penalty.");
    MFEM_VERIFY(!eulerian || (options.map_amplitude == 0.0 &&
                              options.map_shift == 0.0 &&
                              std::string(options.profiles).empty()),
                "-map, -map-shift and -profiles apply to the referential "
                "methods only; -method " << method << " ignores them.");
    MFEM_VERIFY(eulerian || options.map_amplitude != 0.0 ||
                    options.map_shift != 0.0 ||
                    std::string(options.profiles).empty(),
                "-profiles is read only by a mapped run (-map or "
                "-map-shift).");
    MFEM_VERIFY(options.gauge_kkt == 0 || method == "gauged",
                "-gauge-kkt applies to -method gauged only (given "
                    << method << ").");
    MFEM_VERIFY(!options.kkt || slip_method,
                "-kkt applies to the slip methods only (given " << method
                                                                << ").");
    MFEM_VERIFY(options.gauge_prec_eps <= 0.0 || !eulerian ||
                    options.solver != 0,
                "-gpe needs block MINRES: it cannot be combined with -s 0 "
                "(Schur-complement CG).");
    MFEM_VERIFY((options.mx_beta0 <= 0.0 && options.mx_prec_eps <= 0.0) ||
                    method == "maxwell",
                "-mxbeta and -mxpe apply to -method maxwell only (given "
                    << method << ").");

    // The displacement regions and the material on them: the solid
    // layers, and for the welded treatments of the fluid (gauged,
    // referential) the fluid layers as well (the member keeps the name
    // `solid` as "the displacement SubMesh"; the slipping methods give
    // the fluid its own SubMesh).
    solid_attributes = ToArray(manifest.SolidAttributes());
    fluid_attributes = ToArray(manifest.FluidAttributes());

    const std::string cmb(options.cmb);
    MFEM_VERIFY(cmb == "full" || cmb == "nomass" || cmb == "uniform" ||
                    cmb == "winkler",
                "-cmb must be full, nomass, uniform or winkler.");
    MFEM_VERIFY(method == "dahlen" || cmb == "full",
                "-cmb applies to the Dahlen path only.");
    // The published CMB condition models nothing below the CMB, so on the
    // approximate rungs a solid region enclosed by the fluid (an inner
    // core) is dropped from the displacement SubMesh by default and its
    // attributes folded into the fluid region: the treatment zeroes
    // rho'_F there, and the region's background density still sources
    // Phi_0. -cmb-keep-inner keeps it meshed (the inner core's own
    // contribution as a measurable delta).
    Array<int> folded_attributes;
    if (method == "dahlen" && cmb != "full" && !options.cmb_keep_inner) {
      Array<int> kept;
      for (const int attribute : solid_attributes) {
        bool enclosed = true;
        for (const auto& f : manifest.Interfaces()) {
          if (f.BelowAttribute() == attribute ||
              f.AboveAttribute() == attribute) {
            const int other = f.BelowAttribute() == attribute
                                  ? f.AboveAttribute()
                                  : f.BelowAttribute();
            enclosed = enclosed && fluid_attributes.Find(other) >= 0;
          }
        }
        (enclosed ? folded_attributes : kept).Append(attribute);
      }
      solid_attributes = kept;
      MFEM_VERIFY(solid_attributes.Size() > 0,
                  "-cmb dropped every solid region; use -cmb-keep-inner.");
      if (root && folded_attributes.Size() > 0) {
        std::cout << "CMB approximation '" << cmb << "': layer";
        for (const int a : folded_attributes) {
          std::cout << " " << a;
        }
        std::cout << (folded_attributes.Size() > 1 ? "s are" : " is")
                  << " enclosed by the fluid: unmeshed, folded into the "
                     "fluid region (-cmb-keep-inner keeps it).\n";
      }
    }
    Array<int> u_attributes(solid_attributes);
    if (method == "gauged" || method == "maxwell" ||
        (method == "referential" && !ref_eliminated && !ref_profile)) {
      u_attributes.Append(fluid_attributes);
      u_attributes.Sort();
    }
    solid = std::make_unique<ParSubMesh>(
        ParSubMesh::CreateFromDomain(*parent, u_attributes));
    VerifySharedEntities(*solid, "the displacement's layers");
    rho_solid_ = OnSolid(*rho);
    kappa_solid_ = OnSolid(*kappa);
    mu_solid_ = OnSolid(*mu);
    rho_c_ = std::make_unique<GridFunctionCoefficient>(rho_solid_.get());
    kappa_c_ = std::make_unique<GridFunctionCoefficient>(kappa_solid_.get());
    mu_c_ = std::make_unique<GridFunctionCoefficient>(mu_solid_.get());
    rho_parent_c_ = std::make_unique<GridFunctionCoefficient>(rho.get());
    kappa_parent_c_ = std::make_unique<GridFunctionCoefficient>(kappa.get());
    // The model file of the case, where it holds one: the Eulerian
    // methods read the model from it unless told otherwise, and Dahlen's
    // fluid reads its stratification from it either way.
    const auto has_model = manifest.Model().has_value();
    if (eulerian && has_model) {
      model_file_.emplace(LoadModelFile(manifest));
    }
    if (ref_profile && options.profile_fluid > 0) {
      MFEM_VERIFY(has_model, "-profile-fluid with a degree: the case holds "
                             "no model file to state the stratification.");
      profile_model_file_.emplace(LoadModelFile(manifest));
    }
    if (eulerian && root && !(options.model_fields && has_model)) {
      std::cout << "Constitutive coefficients from the exported fields"
                << (has_model ? "" : " (the case holds no model file)")
                << "\n";
    }
    if (options.model_fields && model_file_) {
      rho_c_ = std::make_unique<ModelScalarCoefficient>(*model_file_, "rho");
      kappa_c_ =
          std::make_unique<ModelScalarCoefficient>(*model_file_, "kappa");
      mu_c_ = std::make_unique<ModelScalarCoefficient>(*model_file_, "mu");
      // On the parent mesh the buffer shell has no model data: zero there,
      // as the exported rho field is.
      model_rho_ =
          std::make_unique<ModelScalarCoefficient>(*model_file_, "rho");
      Array<int> body_marker =
          Marker(ToArray(manifest.BodyAttributes()), parent->attributes.Max());
      rho_parent_c_ =
          std::make_unique<RestrictedCoefficient>(*model_rho_, body_marker);
      model_kappa_ =
          std::make_unique<ModelScalarCoefficient>(*model_file_, "kappa");
      kappa_parent_c_ = std::make_unique<RestrictedCoefficient>(*model_kappa_,
                                                                body_marker);
      model_fields_used_ = true;
      if (root) {
        std::cout << "Constitutive coefficients from the model file "
                  << manifest.ModelFile().filename().string() << "\n";
      }
    }

    // The mass of the body and the gravity on its surface.
    {
      ParLinearForm m(rho->ParFESpace());
      m.AddDomainIntegrator(new DomainLFIntegrator(*rho_parent_c_));
      m.Assemble();
      real_t local = m.Sum();
      MPI_Allreduce(&local, &mass, 1, MPITypeMap<real_t>::mpi_type, MPI_SUM,
                    MPI_COMM_WORLD);
    }
    radius = manifest.SurfaceRadius();
    gravity = G * mass / (radius * radius);

    fec_ = std::make_unique<H1_FECollection>(options.order, dim);
    fec_phi_ = std::make_unique<H1_FECollection>(
        options.order_phi > 0 ? options.order_phi : options.order, dim);
    fes_u = std::make_unique<ParFiniteElementSpace>(solid.get(), fec_.get(),
                                                    dim);
    fes_phi = std::make_unique<ParFiniteElementSpace>(parent.get(),
                                                      fec_phi_.get());
    displacement_unknowns = fes_u->GlobalTrueVSize();
    potential_unknowns = fes_phi->GlobalTrueVSize();
    if (root) {
      std::cout << "Ranks " << Mpi::WorldSize() << ", elements " << elements
                << ", displacement unknowns " << displacement_unknowns
                << ", potential unknowns " << potential_unknowns << "\nG "
                << G << ", radius " << radius << ", mass " << mass
                << ", surface gravity " << gravity << "\n";
    }

    // The fluid layers: the density on the parent's fluid elements, and on
    // the solid's boundary elements the density of the fluid beyond them.
    const int n_bdr = solid->bdr_attributes.Max();
    // The radii where two fluid layers of one region meet.
    std::vector<double> fluid_joins;
    if (method == "dahlen" || ref_eliminated) {
      fluid_side_ = FluidSideDensity(manifest, n_bdr);
      rho_interface_c_ = std::make_unique<PWConstCoefficient>(fluid_side_);
      const int first = manifest.Interfaces().front().attribute;
      // The fluid regions. Fluid layers that adjoin with no jump of the
      // density are one fluid, cut where its stratification changes, and
      // one region: as regions of their own each would close on itself,
      // with nothing to hold the pressure continuous where they meet
      // (the response of degree 0 is then wrong by several per cent).
      std::vector<Array<int>> fluid_groups;
      {
        Array<int> sorted(fluid_attributes);
        sorted.Sort();
        for (const int a : sorted) {
          bool joins = false;
          if (!fluid_groups.empty()) {
            const int below = fluid_groups.back().Last();
            for (const auto& itf : manifest.Interfaces()) {
              if (itf.BelowAttribute() == below && itf.AboveAttribute() == a) {
                const double lo = itf.ValueBeside("rho", below);
                const double hi = itf.ValueBeside("rho", a);
                joins = std::abs(hi - lo) < 1e-8 * std::abs(hi);
                if (joins) {
                  fluid_joins.push_back(itf.radius);
                }
              }
            }
          }
          if (joins) {
            fluid_groups.back().Append(a);
          } else {
            fluid_groups.push_back(Array<int>({a}));
          }
        }
      }
      for (const Array<int>& group : fluid_groups) {
        const int attribute = group[0];
        FluidRegion f;
        f.attributes = group;
        // Unmeshed (folded) solids join the region of an adjacent fluid,
        // so their background density sources Phi_0 through it.
        for (const int s : folded_attributes) {
          for (const auto& itf : manifest.Interfaces()) {
            if ((itf.BelowAttribute() == s &&
                 group.Find(itf.AboveAttribute()) >= 0) ||
                (itf.AboveAttribute() == s &&
                 group.Find(itf.BelowAttribute()) >= 0)) {
              f.attributes.Append(s);
              break;
            }
          }
        }
        f.density = rho_parent_c_.get();
        f.bulk_modulus = kappa_parent_c_.get();
        f.interface_density = rho_interface_c_.get();
        // Only interfaces with a meshed solid side assemble: a folded
        // inner core's ICB is interior to the unmeshed region.
        Array<int> region_interfaces;
        for (const int member : group) {
          for (const int b : manifest.FluidSolidInterfaces(member)) {
            const auto& itf = manifest.Interfaces()[b - first];
            if (solid_attributes.Find(itf.BelowAttribute()) >= 0 ||
                solid_attributes.Find(itf.AboveAttribute()) >= 0) {
              region_interfaces.Append(b);
            }
          }
        }
        bool stated = model_file_.has_value();
        for (const int member : group) {
          stated = stated && model_file_->HasField(member - 1, kStratification);
        }
        f.interface_marker = Marker(region_interfaces, n_bdr);
        if (options.no_fluid_gradient && cmb == "full") {
          f.density_gradient = &zero_;
        }
        if (method == "dahlen" && stated) {
          // The stratification the model states for the layer: the class
          // takes d rho / d Phi_0 from it, with no derivative on the
          // mesh, and the profile border its layers.
          if (!bullen_excess_c_) {
            bullen_excess_c_ = std::make_unique<ModelScalarCoefficient>(
                *model_file_, kStratification);
          }
          f.stratification = bullen_excess_c_.get();
        }
        if (options.profile_border > 0 && method == "dahlen" &&
            !f.stratification) {
          const auto& layer =
              manifest.Layers()[static_cast<std::size_t>(attribute - 1)];
          MFEM_ABORT("-profile-border: the fluid layer '"
                     << layer.name << "' (attribute " << attribute
                     << ") states no stratification: "
                     << (has_model ? "the case's model file holds no "
                                   : "the case holds no model file, and so no ")
                     << kStratification
                     << " on it. Describe the layer by its stratification in "
                        "the model (planetmodel's with_bullen_excess, or "
                        "stabilised) and make the case again; "
                        "-level-border runs on the case as it is.");
        }
        if (cmb == "nomass") {
          f.treatment = FluidRegion::Treatment::NoMass;
        } else if (cmb == "uniform" || cmb == "winkler") {
          f.treatment = cmb == "uniform" ? FluidRegion::Treatment::UniformCore
                                         : FluidRegion::Treatment::Winkler;
          f.interface_density = nullptr;  // the treatment owns it
          // The constant fluid density of the approximate condition: the
          // fluid-side value at the region's outermost interface (the
          // core-top density for a core).
          real_t rho_c = 0.0, r_max = -1.0;
          for (const int member : group) {
            for (const int b : manifest.FluidSolidInterfaces(member)) {
              const auto& itf = manifest.Interfaces()[b - first];
              if (itf.radius > r_max) {
                r_max = itf.radius;
                rho_c = itf.ValueBeside("rho", member);
              }
            }
          }
          f.uniform_density = rho_c;
          if (root) {
            std::cout << "CMB approximation '" << cmb << "': fluid layer "
                      << attribute << " with constant interface density "
                      << rho_c << "\n";
          }
        }
        fluids.push_back(f);
      }
    }

    if (eulerian) {
      rheology_ = std::make_unique<IsotropicElasticRheology>(dim, *kappa_c_,
                                                             *mu_c_);
      const Rheology* chosen =
          rheology_factory ? rheology_factory(*solid, *kappa_c_, *mu_c_)
                           : nullptr;
      MatrixFreePMultigrid::Options matrix_free_options;
      matrix_free_options.quadrature_excess = options.matrix_free_quadrature;
      problem = std::make_unique<Problem>(fes_u.get(), fes_phi.get(),
                                          chosen ? *chosen : *rheology_,
                                          *rho_c_, G,
                                          options.dtn_degree, nullptr,
                                          fluids,
                                          MixedProblemConstruction{
                                              options.matrix_free_operators,
                                              matrix_free_options});
      if (options.level_border > 0 && method == "dahlen" && !fluids.empty()) {
        problem->SetLevelBorder(options.level_border);
        if (options.level_monolithic) {
          problem->SetMonolithicBorder();
        }
        if (root) {
          std::cout << "Dahlen fluid closed by the level border ("
                    << options.level_border << " nodes per region"
                    << (options.level_monolithic ? ", monolithic route"
                                                 : "")
                    << ").\n";
        }
      }
      if (options.profile_border > 0 && method == "dahlen" &&
          !fluids.empty()) {
        ProfileBorderOptions profile;
        profile.degree = options.profile_border;
        profile.unstable_as_neutral = options.profile_unstable_neutral;
        if (!options.profile_survey && model_file_) {
          // The layers the model declares: the level of the background
          // potential at each radius where a fluid layer's
          // stratification changes.
          // And where two fluid layers of one region meet, which is
          // where a fluid cut into layers has such a change.
          std::vector<double> radii(fluid_joins);
          for (const int attribute : fluid_attributes) {
            if (model_file_->HasField(attribute - 1, kStratification)) {
              const auto changes =
                  StratificationChanges(*model_file_, attribute - 1);
              radii.insert(radii.end(), changes.begin(), changes.end());
            }
          }
          Vector point(dim);
          for (const double radius : radii) {
            point = 0.0;
            point[dim - 1] = radius;
            profile.breaks.push_back(
                ValueAtPoint(problem->BackgroundPotential(), point));
          }
          if (root && !radii.empty()) {
            std::cout << "Profile border: layers declared at the radii";
            for (const double radius : radii) {
              std::cout << " " << radius;
            }
            std::cout << "\n";
          }
        }
        problem->SetProfileBorder(profile);
        if (options.level_monolithic) {
          problem->SetMonolithicBorder();
        }
        if (root) {
          std::cout << "Dahlen fluid closed by the profile border (degree "
                    << options.profile_border
                    << (options.level_monolithic ? ", monolithic route" : "")
                    << ").\n";
        }
      }
      problem->SetPreconditionerPMultigrid(options.pmg);
      if (options.matrix_free && !options.matrix_free_operators) {
        problem->SetMatrixFree(true, matrix_free_options);
        problem->SetPotentialPreconditionerMatrixFree(
            options.matrix_free_potential);
      }
      if (options.prec_full == 0.0) {
        problem->SetPreconditionerFullOperator(false);
      } else if (options.prec_full > 0.0) {
        problem->SetPreconditionerFullOperator(true, options.prec_full);
      }
      MFEM_VERIFY(!(options.block_gmres && options.block_minres),
                  "-gmres and -minres are exclusive.");
      if (options.block_gmres || options.block_minres) {
        problem->SetBlockGMRES(options.block_gmres);
      }
      if (options.psplit) {
        MFEM_VERIFY(method == "dahlen",
                    "-up: the gravitating pressure split is the Dahlen "
                    "route's (-method dahlen).");
        problem->SetPressureSplitPerRegion(options.psplit_region);
        problem->SetPressureSplitSolver(options.psplit_theta);
        problem->SetPressureSplitSchurOptions(options.psplit_cheb,
                                              options.psplit_scale);
        if (root) {
          std::cout << "Pressure split on the gravitating solve (theta "
                    << options.psplit_theta
                    << (options.psplit_region ? ", per-region pressure" : "")
                    << ").\n";
        }
      }
      if (method == "gauged" && fluid_attributes.Size() > 0) {
        // The gauge shear scale is the model's own bulk modulus (the
        // fluid's kappa on the fluid layers).
        gauge_marker_.SetSize(solid->attributes.Max());
        gauge_marker_ = 0;
        for (const int a : fluid_attributes) {
          gauge_marker_[a - 1] = 1;
        }
        if (options.gauge_kkt > 0) {
          problem->EnableGaugeKKT(gauge_marker_, *kappa_c_,
                                  options.gauge_kkt == 2);
        } else {
          problem->SetFluid(gauge_marker_, *kappa_c_,
                            GaugePenaltyOptions{options.gauge_eps,
                                                options.gauge_refinements});
          if (options.gauge_prec_eps > 0.0) {
            problem->SetGaugePreconditionerOnly(options.gauge_prec_eps);
            if (options.gauge_plateau > 0.0) {
              problem->SetGaugePlateauStop(options.gauge_plateau);
            }
          }
        }
        if (root) {
          if (options.gauge_kkt > 0) {
            std::cout << "Gauged fluid: exact KKT gauge"
                      << (options.gauge_kkt == 2 ? " (MGW preconditioner)"
                                                 : "")
                      << ".\n";
          } else if (options.gauge_prec_eps > 0.0) {
            std::cout << "Gauged fluid: solid-everywhere preconditioner, "
                         "clean operator, eps_prec "
                      << options.gauge_prec_eps << ", no refinements.\n";
          } else {
          std::cout << "Gauged fluid: eps " << options.gauge_eps << ", "
                    << options.gauge_refinements << " refinements.\n";
          }
        }
      }
      // A solid layer with fluid all around it turns freely in a
      // spherical model; with the gauged fluid the penalty owns those
      // modes and they must not be projected.
      if (method == "dahlen") {
        for (const int attribute : solid_attributes) {
          bool enclosed = true;
          for (const auto& f : manifest.Interfaces()) {
            if (f.BelowAttribute() == attribute ||
                f.AboveAttribute() == attribute) {
              const int other = f.BelowAttribute() == attribute
                                    ? f.AboveAttribute()
                                    : f.BelowAttribute();
              enclosed = enclosed && fluid_attributes.Find(other) >= 0;
            }
          }
          if (enclosed) {
            problem->AddRegionRotations(Array<int>({attribute}));
            if (root) {
              std::cout << "Layer " << attribute
                        << " is enclosed by fluid: its rotations are "
                           "projected.\n";
            }
          }
        }
      }
      problem->SetSolverType(options.solver == 0
                                 ? Problem::SolverType::SchurCG
                                 : Problem::SolverType::BlockMINRES);
      problem->SetRelTol(options.rel_tol);
    } else {
      MFEM_VERIFY(!rheology_factory,
                  "A rheology other than the elastic one needs an Eulerian "
                  "method (dahlen or gauged).");
      BuildReferential(options);
    }

    // Harmonic analysis on every interface bounding a solid layer, the
    // surface among them.
    for (const auto& f : manifest.Interfaces()) {
      if (solid_attributes.Find(f.BelowAttribute()) < 0 &&
          solid_attributes.Find(f.AboveAttribute()) < 0) {
        continue;
      }
      const Array<int> marker = Marker(Array<int>({f.attribute}), n_bdr);
      InterfaceAnalysis an;
      an.interface = f;
      an.radial = std::make_unique<BHC>(*fes_u, marker, options.lmax,
                                        BHC::Component::Radial);
      an.tangential = std::make_unique<BHC>(*fes_u, marker, options.lmax,
                                            BHC::Component::Tangential);
      an.scalar = std::make_unique<BHC>(AnalysisPotentialSpace(), marker,
                                        options.lmax,
                                        BHC::Component::Scalar);
      if (f.attribute == manifest.SurfaceAttribute()) {
        surface = static_cast<int>(analyses.size());
      }
      analyses.push_back(std::move(an));
    }
    MFEM_VERIFY(surface >= 0, "The surface of the body is not solid.");
    // The gravity of the background at the radius of each interface,
    // G M(r) / r^2 with M(r) the mass of the layers within.
    {
      const int n_layers = parent->attributes.Max();
      Vector local(n_layers), layer_mass(n_layers);
      for (int attribute = 1; attribute <= n_layers; attribute++) {
        Array<int> marker(n_layers);
        marker = 0;
        marker[attribute - 1] = 1;
        ParLinearForm m(rho->ParFESpace());
        m.AddDomainIntegrator(new DomainLFIntegrator(*rho_parent_c_), marker);
        m.Assemble();
        local[attribute - 1] = m.Sum();
      }
      MPI_Allreduce(local.HostReadWrite(), layer_mass.HostReadWrite(), n_layers,
                    MPITypeMap<real_t>::mpi_type, MPI_SUM, MPI_COMM_WORLD);
      for (auto& an : analyses) {
        real_t within = 0.0;
        for (int attribute = 1; attribute <= an.interface.BelowAttribute();
             attribute++) {
          within += layer_mass[attribute - 1];
        }
        const real_t r = an.interface.radius;
        an.gravity = G * within / (r * r);
      }
    }
    // A mapped run describes a DIFFERENT physical model (the perturbed
    // profiles through the map): its mass and gravities come from the
    // exact profiles at the PHYSICAL interface radii — the base fields'
    // mesh integrals would keep the base model's (a 2 percent error in
    // g at a 0.02 interface shift, fatal to the derivative benchmark).
    if (profiles_) {
      mass = profiles_->EnclosedMass(radius);
      gravity = G * mass / (radius * radius);
      int shifted_attribute = -1;
      if (options.map_shift != 0.0) {
        int k = 0;
        for (const auto& f : manifest.Interfaces()) {
          if (++k == options.map_shift_interface) {
            shifted_attribute = f.attribute;
          }
        }
      }
      for (auto& an : analyses) {
        const real_t r_phys =
            an.interface.radius +
            (an.interface.attribute == shifted_attribute
                 ? options.map_shift
                 : 0.0);
        an.gravity = G * profiles_->EnclosedMass(r_phys) /
                     (r_phys * r_phys);
      }
      if (root) {
        std::cout << "Mapped model: mass " << mass << ", surface gravity "
                  << gravity << "\n";
      }
    }

    // One load and one tidal potential, their coefficients set per solve.
    Vector zero(Basis().Size());
    zero = 0.0;
    sigma = analyses[surface].radial->Expansion(zero, false);
    psi = analyses[surface].scalar->Expansion(zero, true);
    if (eulerian) {
      problem->SetSurfaceLoad(*sigma, analyses[surface].radial->Marker());
      problem->SetTidalPotential(*psi);
    } else {
      ref_problem->SetSurfaceLoad(*sigma,
                                  analyses[surface].radial->Marker());
      if (SupportsTide()) {
        // The referential tidal load: the physical gradient of the same
        // interior harmonic, composed with the equilibrium mapping
        // (identity on a spherical reference; F^{-T} folded in, see
        // SetTidalLoad).
        psi_grad = analyses[surface].scalar->GradientExpansion(
            zero, ref_rheology_->EquilibriumMapping());
        ref_problem->SetTidalLoad(*psi_grad);
      }
    }

    if (options.diagnostics && eulerian) {
      const auto residuals = problem->RigidModeResiduals();
      real_t hi = 0.0;
      const real_t lo = fluids.empty()
                            ? 0.0
                            : problem->PotentialBlockMinEigenvalue(40, &hi);
      if (root) {
        if (!fluids.empty()) {
          std::cout << "Potential block Ritz values: " << lo << " .. " << hi
                    << (lo > 0.0 ? "" : "  (INDEFINITE)") << "\n";
        }
        std::cout << "Rigid-mode residuals:";
        for (const auto r : residuals) {
          std::cout << " " << r;
        }
        std::cout << "\n";
      }
    }
    if (options.diagnostics && !eulerian) {
      // The slipping methods' rigid null pairs (common translations,
      // then the independent solid and fluid mapped rotations): their
      // residuals under the full block operator say whether the
      // equilibrium-condition cancellation that the degree-1 response
      // rests on survives the assembly (a mapped run that breaks it
      // leaks into the unforced degree-1 orders).
      if (auto* sp = dynamic_cast<
              LinearQuasiStaticReferentialSelfGravitatingSlipProblem*>(
              ref_problem.get())) {
        const auto residuals = sp->SlipRigidPairResiduals();
        if (root) {
          std::cout << "Slip rigid-pair residuals:";
          for (const auto r : residuals) {
            std::cout << " " << r;
          }
          std::cout << "\n";
        }
      }
    }
    setup_seconds = Seconds(start);
  }

  const SurfaceHarmonics& Basis() const {
    return analyses[surface].radial->Basis();
  }
  const InterfaceAnalysis& Surface() const { return analyses[surface]; }
  bool HasFluid() const { return fluid_attributes.Size() > 0; }

  // What the method supports: the slip classes carry no tidal force;
  // referential and maxwell take the tidal gradient. The referential
  // potential is meaningful (an observable) on the displacement region,
  // not by layer.
  bool SupportsTide() const {
    // The eliminated-fluid referential path refuses SetTidalLoad (the
    // fluid mass term's tidal load is not folded through the glue).
    return method != "slip" && method != "slip_broken" &&
           !(method == "referential" && !fluids.empty()) && !ref_profile_;
  }
  bool SupportsProfiles() const { return eulerian; }

  int OuterIterations() const {
    if (method == "maxwell") {
      // The relaxation runs many inner solves per Solve(): report the
      // total Krylov iterations of the last one (snapshotted in
      // Solve(); LastOuterIterations would be the final step's alone).
    return last_ref_its_;
    }
    return eulerian ? problem->LastOuterIterations()
                    : ref_problem->LastOuterIterations();
  }
  int InnerIterations() const {
    return eulerian ? problem->LastInnerIterations() : 0;
  }

  const GridFunction& Displacement() const {
    return eulerian ? problem->Displacement() : ref_problem->Displacement();
  }

  // The potential field analysed on the interfaces: the Eulerian
  // methods' own phi1, or the REFERENTIAL zeta1 on the body, whose
  // interface coefficients the driver converts by the change of
  // variables phi_l = zeta_l - g u_l with the interface's own gravity
  // (exact from the layer masses; a projected grad-zeta0 trace loses an
  // order).
  const GridFunction& AnalysisPotential() const {
    return eulerian ? problem->PotentialOnBody()
                    : ref_problem->PotentialOnBody();
  }
  FiniteElementSpace& AnalysisPotentialSpace() {
    return eulerian ? problem->PotentialSpaceOnBody()
                    : ref_problem->PotentialSpaceOnBody();
  }
  // True when AnalysisPotential() is the referential zeta1, whose
  // coefficients want the change of variables.
  bool PotentialIsReferential() const { return !eulerian; }

  // Solve for the surface load or the tidal potential of the given
  // coefficients; returns the solver's convergence.
  bool Solve(const Vector& coefficients, bool load) {
    Vector zero(coefficients.Size());
    zero = 0.0;
    sigma->SetCoefficients(load ? coefficients : zero);
    psi->SetCoefficients(load ? zero : coefficients);
    if (eulerian) {
      problem->AssembleForce(0.0);
      return problem->Solve();
    }
    if (psi_grad) {
      psi_grad->SetCoefficients(load ? zero : coefficients);
    } else {
      MFEM_VERIFY(load, "tidal solve requested without tidal support");
    }
    // Independent forcings: do not warm-start across degrees (the gauge
    // refinement would carry the previous gauge component forward).
    ref_problem->ResetSolution();
    ref_problem->AssembleForce(0.0);
    const long its0 = ref_problem->TotalIterations();
    const bool ok = ref_problem->Solve();
    last_ref_its_ =
        static_cast<int>(ref_problem->TotalIterations() - its0);
    if (method == "maxwell" && Mpi::Root()) {
      const auto& rep = ref_problem->MaxwellReport();
      std::cout << "  maxwell: " << rep.steps << " steps, "
                << rep.operators << " operators, stop = " << rep.stop
                << ", solid increment " << rep.delta_returned << "\n";
    }
    return ok;
  }

  // Forget the previous solution, so that the next solve starts cold: the
  // referential classes' own reset; the Eulerian class keeps its warm start
  // privately and has none, but a solve with no forcing leaves it at zero
  // (MINRES and CG both return zero, without iterating, for a zero
  // right-hand side, and the gauge refinement of a zero solution is zero).
  void ResetSolution() {
    if (eulerian) {
      Vector zero(Basis().Size());
      zero = 0.0;
      Solve(zero, true);
    } else {
      ref_problem->ResetSolution();
    }
  }

  // The load's own potential on the displacement region, for the k'
  // normalisation: the Eulerian classes' member solve, or the same
  // Laplace-DtN problem assembled standalone (identical forms, the
  // fluid mass never enters either).
  bool SolveLoadPotential(GridFunction& phi_body) {
    if (eulerian) {
      return problem->SolveLoadPotential(phi_body);
    }
    if (!load_cg_) {
      SetupLoadPotential();
    }
    ParLinearForm b(fes_phi.get());
    Array<int> marker(parent->bdr_attributes.Max());
    marker = 0;
    marker[manifest.SurfaceAttribute() - 1] = 1;
    b.AddBoundaryIntegrator(new BoundaryLFIntegrator(*sigma), marker);
    b.Assemble();
    Vector B(fes_phi->GetTrueVSize()), Phi(fes_phi->GetTrueVSize());
    b.ParallelAssemble(B);
    B *= -1.0;
    Phi = 0.0;
    load_cg_->Mult(B, Phi);
    load_phi_ball_->SetFromTrueDofs(Phi);
    auto* body = dynamic_cast<ParGridFunction*>(&phi_body);
    MFEM_VERIFY(body, "SolveLoadPotential: a parallel field.");
    ParSubMesh::Transfer(*load_phi_ball_, *body);
    return load_cg_->GetConverged();
  }

  // The rigid translation that takes the solution to the frame of the
  // centre of mass of the body and its load, in which the potential
  // perturbation outside has no part of degree one: the coefficients d of
  // d . x^ = sum_m d_m Y_1m, from the degree-one coefficients of phi on the
  // surface. A translation d adds d to U and to V at degree one and takes
  // g(r) d from phi, with g the gravity at that radius.
  Vector CentreOfMassShift(const Vector& phi_surface) const {
    const auto& basis = Basis();
    Vector d(basis.Size());
    d = 0.0;
    if (basis.MaxDegree() >= 1) {
      for (int m = -1; m <= 1; m++) {
        const int i = basis.Index(1, m);
        d[i] = phi_surface[i] / gravity;
      }
    }
    return d;
  }

  // The vector t with t . x^ = sum_m d_m Y_1m(x^).
  Vector TranslationVector(const Vector& d) const {
    const auto& basis = Basis();
    Vector t(dim), e(dim), Y;
    t = 0.0;
    if (basis.MaxDegree() < 1) {
      return t;
    }
    for (int j = 0; j < dim; j++) {
      e = 0.0;
      e[j] = 1.0;
      basis.Eval(e, Y);
      for (int m = -1; m <= 1; m++) {
        const int i = basis.Index(1, m);
        t[j] += d[i] * Y[i];
      }
    }
    return t;
  }

  // The radial functions U, V and phi of the harmonic i of a solution, in
  // every layer of the mesh, at `samples` radii of each: the displacement
  // in the solid layers, the potential in all of them and in the buffer.
  struct LayerProfile {
    int attribute = 0;
    Vector radius, u, v, phi;
  };

  std::vector<LayerProfile> Profiles(const GridFunction& u,
                                     const GridFunction& phi, int i,
                                     int samples = 17) {
    VectorGridFunctionCoefficient u_c(&u);
    GridFunctionCoefficient phi_c(&phi);
    const auto& basis = Basis();
    std::vector<LayerProfile> out;
    for (const auto& layer : manifest.Layers()) {
      LayerProfile p;
      p.attribute = layer.attribute;
      p.radius.SetSize(samples);
      for (int s = 0; s < samples; s++) {
        p.radius[s] = layer.r_inner +
                      (layer.r_outer - layer.r_inner) * s / (samples - 1.0);
      }
      p.phi = RadialFunction(*parent, layer.attribute, layer.r_inner,
                             layer.r_outer, basis, i, RadialPart::Scalar,
                             &phi_c, nullptr, p.radius);
      if (solid_attributes.Find(layer.attribute) >= 0) {
        p.u = RadialFunction(*solid, layer.attribute, layer.r_inner,
                             layer.r_outer, basis, i, RadialPart::Radial,
                             nullptr, &u_c, p.radius);
        if (basis.Degree(i) > 0) {
          p.v = RadialFunction(*solid, layer.attribute, layer.r_inner,
                               layer.r_outer, basis, i,
                               RadialPart::Tangential, nullptr, &u_c,
                               p.radius);
        } else {
          p.v.SetSize(samples);
          p.v = 0.0;
        }
      }
      out.push_back(std::move(p));
    }
    return out;
  }

  // The gravity of the background at the radii of the profiles, from the
  // radial derivative of the background potential.
  void ProfileGravity(std::vector<LayerProfile>& profiles,
                      std::vector<Vector>& gravity) {
    GradientGridFunctionCoefficient grad(&problem->BackgroundPotential());
    gravity.clear();
    for (const auto& p : profiles) {
      const auto& layer = manifest.Layers()[p.attribute - 1];
      Vector g = RadialFunction(*parent, layer.attribute, layer.r_inner,
                                layer.r_outer, Basis(), 0,
                                RadialPart::Radial, nullptr, &grad, p.radius);
      g *= 1.0 / std::sqrt(4.0 * kPi);
      gravity.push_back(g);
    }
  }

  // Common entries of a results file (no collective call: the root alone
  // writes).
  void WriteHeader(std::ostream& os) const {
    os << "  \"case\": \"" << options_.manifest << "\",\n  \"ranks\": "
       << Mpi::WorldSize() << ",\n  \"order\": " << options_.order
       << ",\n  \"dtn_degree\": " << options_.dtn_degree
       << ",\n  \"rel_tol\": " << Num(options_.rel_tol)
       << (eulerian ? std::string(",\n  \"solver\": \"") +
                          (options_.solver == 0 ? "schur_cg"
                                                : "block_minres") +
                          "\""
                    : std::string())
       << ",\n  \"method\": \"" << method << "\""
       << (model_fields_used_ ? ",\n  \"model_fields\": true"
                              : std::string())
       << ",\n  \"fluid_treatment\": \""
       // dahlen keeps Dahlen's fluid; the gauged Eulerian and the welded
       // referential methods gauge it; maxwell relaxes it; the slip pair
       // lets it slip
       << (method == "dahlen"       ? "dahlen"
           : ref_profile_           ? "profile"
           : method == "maxwell"    ? "maxwell"
           : method == "slip" || method == "slip_broken" ? "slip"
                                                         : "gauged")
       << "\""
       << ",\n  \"cmb\": \"" << options_.cmb << "\""
       << (std::string(options_.cmb) != "full"
               ? std::string(",\n  \"cmb_keep_inner\": ") +
                     (options_.cmb_keep_inner ? "true" : "false")
               : std::string())
       // The level border: the node count of the
       // closure on the dahlen and referential routes, 0 when the fluid
       // is left to the naked reduction; the converters read it.
       << (method == "dahlen" || method == "referential"
               ? ",\n  \"level_border\": " +
                     std::to_string(options_.level_border) +
                     (options_.level_border > 0
                          ? std::string(",\n  \"level_monolithic\": ") +
                                (options_.level_monolithic ? "true" : "false")
                          : std::string())
               : std::string())
       << (options_.profile_border > 0
               ? ",\n  \"profile_border\": " +
                     std::to_string(options_.profile_border)
               : std::string())
       << (ref_profile_
               ? ",\n  \"profile_fluid\": " +
                     std::to_string(options_.profile_fluid) +
                     ",\n  \"profile_fluid_mass_error\": " +
                     Num(profile_mass_error_) +
                     ",\n  \"profile_fluid_potential_iterations\": " +
                     std::to_string(profile_newton_)
               : std::string())
       << (options_.map_amplitude != 0.0
               ? ",\n  \"map_amplitude\": " + Num(options_.map_amplitude) +
                     ",\n  \"map_mode\": \"" +
                     (options_.map_interp ? "interpolated" : "exact") + "\""
               : std::string())
       << (options_.map_shift != 0.0
               ? ",\n  \"map_shift\": " + Num(options_.map_shift) +
                     ",\n  \"map_shift_interface\": " +
                     std::to_string(options_.map_shift_interface)
               : std::string())
       << (method == "slip" || method == "slip_broken"
               ? ",\n  \"slip_theta\": " + Num(options_.slip_theta) +
                     ",\n  \"al_iterations\": " +
                     std::to_string(options_.al_iterations) +
                     ",\n  \"sweep_tol\": " +
                     Num(options_.map_shift != 0.0 ? 0.0
                                                   : options_.sweep_tol) +
                     ",\n  \"kkt\": " +
                     std::string(options_.kkt ? "true" : "false")
               : std::string())
       << (method == "maxwell"
               ? ",\n  \"maxwell_beta0\": " +
                     Num(options_.mx_beta0 > 0.0
                             ? options_.mx_beta0
                             : MaxwellRelaxationOptions().dt_over_tau) +
                     ",\n  \"maxwell_prec_eps\": " +
                     Num(options_.mx_prec_eps)
               : method == "dahlen"
                   ? std::string()
                   : GaugeEntries())
       << ",\n  \"elements\": " << elements
       << ",\n  \"displacement_unknowns\": " << displacement_unknowns
       << ",\n  \"potential_unknowns\": " << potential_unknowns
       << ",\n  \"G\": " << Num(G) << ",\n  \"radius\": " << Num(radius)
       << ",\n  \"mass\": " << Num(mass) << ",\n  \"surface_gravity\": "
       << Num(gravity) << ",\n  \"setup_seconds\": " << Num(setup_seconds)
       << ",\n  \"surface\": " << surface << ",\n  \"interfaces\": [";
    for (std::size_t j = 0; j < analyses.size(); j++) {
      const auto& f = analyses[j].interface;
      os << (j ? ", " : "") << "\n    {\"attribute\": " << f.attribute
         << ", \"name\": \"" << f.name << "\", \"radius\": " << Num(f.radius)
         << ", \"measured_radius\": " << Num(analyses[j].radial->Radius())
         << ", \"gravity\": " << Num(analyses[j].gravity) << "}";
    }
    os << "]";
  }

 private:
  // The gauge entries of the header: only those the chosen treatment
  // consumes (the penalty and its refinements are inert under the KKT gauge
  // and under the preconditioner-only mode).
  std::string GaugeEntries() const {
    if (options_.gauge_kkt > 0) {
      return ",\n  \"gauge_kkt\": " + std::to_string(options_.gauge_kkt);
    }
    if (options_.gauge_prec_eps > 0.0) {
      return ",\n  \"gauge_prec_epsilon\": " + Num(options_.gauge_prec_eps) +
             ",\n  \"gauge_plateau\": " + Num(options_.gauge_plateau);
    }
    std::string out = ",\n  \"gauge_epsilon\": " + Num(options_.gauge_eps);
    if (method == "gauged" || method == "referential") {
      out += ",\n  \"gauge_refinements\": " +
             std::to_string(options_.gauge_refinements);
    }
    return out;
  }

  std::unique_ptr<ParGridFunction> OnSolid(const ParGridFunction& f) {
    spaces_.push_back(std::make_unique<ParFiniteElementSpace>(
        solid.get(), f.ParFESpace()->FEColl()));
    auto g = std::make_unique<ParGridFunction>(spaces_.back().get());
    ParSubMesh::Transfer(f, *g);
    return g;
  }

  std::unique_ptr<ParGridFunction> OnMesh(const ParGridFunction& f,
                                          ParSubMesh& sub) {
    spaces_.push_back(std::make_unique<ParFiniteElementSpace>(
        &sub, f.ParFESpace()->FEColl()));
    auto g = std::make_unique<ParGridFunction>(spaces_.back().get());
    ParSubMesh::Transfer(f, *g);
    return g;
  }

  // The fluid core by its pressure profile (-profile-fluid): the profile
  // from the case's radial model (its density against its level), with
  // the datum that makes the fluid's pressure at the wall the model's
  // p0 there; and the discrete equilibrium potential of that profile on
  // the mesh, which is the background the problem is linearised about.
  // `map`: the relabelling of the mapped benchmark, or null. The body is
  // the model's either way (the relabelling is the identity on its
  // interfaces), so the profile is the model's; the potential is solved
  // on the relabelled mesh, the solid's density per unit volume of it.
  void BuildProfileFluid(const CaseOptions& options, Diffeomorphism* map) {
    const bool root = Mpi::Root();
    MFEM_VERIFY(dim == 3, "-profile-fluid: three dimensions.");
    const int first = manifest.Interfaces().front().attribute;
    // One fluid region, which may be several layers of the model one
    // upon another (a fluid cut at the ends of its neutral stretches).
    Array<int> fluid_sorted(fluid_attributes);
    fluid_sorted.Sort();
    const int num_fluid = fluid_sorted.Size();
    const auto walls = manifest.FluidSolidInterfaces();
    MFEM_VERIFY(num_fluid >= 1 &&
                    fluid_sorted[num_fluid - 1] - fluid_sorted[0] ==
                        num_fluid - 1 &&
                    (walls.size() == 1 || walls.size() == 2),
                "-profile-fluid supports one fluid region, of one layer or "
                "of several adjoining: a core inside a solid shell, or a "
                "shell between an inner core and a mantle.");
    // The fluid's outer wall, and its inner one where it is a shell.
    profile_wall_ = 0.0;
    profile_inner_wall_ = 0.0;
    for (const int w : walls) {
      profile_wall_ =
          std::max(profile_wall_, manifest.Interfaces()[w - first].radius);
    }
    if (walls.size() == 2) {
      profile_inner_wall_ =
          std::min(manifest.Interfaces()[walls[0] - first].radius,
                   manifest.Interfaces()[walls[1] - first].radius);
    }
    const RadialProfiles radial(
        (manifest.Path().parent_path() / "radial_profiles.txt").string());
    const auto bounds = radial.Boundaries();
    // The model's layers that are the fluid: [fluid_layer, last_layer].
    const int fluid_layer = fluid_sorted[0] - 1;
    const int last_layer = fluid_sorted[num_fluid - 1] - 1;
    MFEM_VERIFY(bounds.front() == 0.0 &&
                    fluid_layer == (walls.size() == 2 ? 1 : 0) &&
                    static_cast<int>(bounds.size()) > last_layer + 1 &&
                    std::abs(bounds[last_layer + 1] - profile_wall_) <
                        1e-10 * profile_wall_ &&
                    std::abs(bounds[fluid_layer] - profile_inner_wall_) <=
                        1e-10 * profile_wall_,
                "-profile-fluid: the fluid must be the innermost layer, or "
                "the one about an inner core.");
    // The potential, zero at infinity: -G M / R at the surface, then
    // inwards by Simpson's rule on the gravity, layer by layer.
    const auto g = [&](real_t r) {
      return r > 0.0 ? G * radial.EnclosedMass(r) / (r * r) : 0.0;
    };
    const auto integral = [&](real_t a, real_t b, int n) {
      real_t sum = 0.0;
      const real_t h = (b - a) / n;
      for (int i = 0; i < n; i++) {
        const real_t x = a + i * h;
        sum += h / 6.0 * (g(x) + 4.0 * g(x + 0.5 * h) + g(x + h));
      }
      return sum;
    };
    real_t phi_wall = -G * radial.EnclosedMass(bounds.back()) / bounds.back();
    for (int k = static_cast<int>(bounds.size()) - 1; k > last_layer + 1;
         k--) {
      phi_wall -= integral(bounds[k - 1], bounds[k], 200);
    }
    // The table: each of the fluid's layers evenly in the square of the
    // radius (the level is quadratic in the radius from the centre), so
    // that the interfaces between them are nodes of it. `owner` is the
    // layer a node's values are taken in: at an interface the one above.
    const int per_layer = 400;
    const int table = per_layer * num_fluid;
    std::vector<real_t> radii(table + 1), levels(table + 1),
        densities(table + 1);
    std::vector<int> owner(table + 1);
    for (int j = 0; j < num_fluid; j++) {
      const real_t lo = bounds[fluid_layer + j], hi = bounds[fluid_layer + j + 1];
      for (int i = 0; i <= per_layer; i++) {
        const int node = j * per_layer + i;
        radii[node] = i == 0 ? lo
                      : i == per_layer
                            ? hi
                            : std::sqrt(lo * lo + (hi * hi - lo * lo) * i /
                                                      per_layer);
        owner[node] = fluid_layer + j;
      }
    }
    owner[table] = last_layer;
    // A radius within the layer a node's values are taken in: at the
    // layer's ends the fields may jump.
    const auto within = [&](int node) {
      const real_t lo = bounds[owner[node]], hi = bounds[owner[node] + 1];
      return std::min(hi - 1e-12 * profile_wall_,
                      std::max(radii[node], lo + 1e-12 * profile_wall_));
    };
    for (int i = 0; i <= table; i++) {
      densities[i] = radial.Eval("rho", within(i));
    }
    profile_breaks_.clear();
    for (int j = 1; j < num_fluid; j++) {
      // One fluid: its density is continuous where its layers meet.
      const real_t r = bounds[fluid_layer + j];
      const real_t below = radial.Eval("rho", r - 1e-12 * profile_wall_);
      const real_t above = radial.Eval("rho", r + 1e-12 * profile_wall_);
      MFEM_VERIFY(std::abs(above - below) < 1e-8 * above,
                  "-profile-fluid: the density jumps between two of the "
                  "fluid's layers (two fluids, which the profile fluid is "
                  "not).");
    }
    levels[table] = phi_wall;
    for (int i = table; i > 0; i--) {
      levels[i - 1] = levels[i] - integral(radii[i - 1], radii[i], 4);
    }
    profile_ = std::make_unique<TabulatedProfile>(levels, densities);
    if (options.profile_fluid > 0) {
      std::vector<real_t> values(table + 1);
      for (int j = 0; j < num_fluid; j++) {
        const int layer = fluid_layer + j;
        MFEM_VERIFY(profile_model_file_->HasField(layer, kStratification),
                    "-profile-fluid with a degree: a fluid layer states no "
                    "stratification (the field bullen_excess of the model "
                    "file).");
        const auto excess =
            profile_model_file_->FieldOn(layer, kStratification).AsScalar();
        for (int i = 0; i <= table; i++) {
          if (owner[i] == layer) {
            values[i] = excess.Value(within(i), 0.0, 0.0);
          }
        }
      }
      profile_->SetBullenExcess(values);
      // The model's own breaks: the levels where its fluid layers meet
      // (interfaces of the mesh), and those of the radii within a layer
      // where its stratification changes (which the mesh does not
      // follow).
      for (int j = 1; j < num_fluid; j++) {
        profile_breaks_.push_back(levels[j * per_layer]);
      }
      profile_breaks_meshed_ = num_fluid - 1;
      for (int j = 0; j < num_fluid; j++) {
        for (const double r :
             StratificationChanges(*profile_model_file_, fluid_layer + j)) {
          const int i = std::clamp(
              static_cast<int>(std::upper_bound(radii.begin(), radii.end(),
                                                r) -
                               radii.begin()) - 1,
              0, table - 1);
          const real_t t = (r * r - radii[i] * radii[i]) /
                           (radii[i + 1] * radii[i + 1] - radii[i] * radii[i]);
          profile_breaks_.push_back(levels[i] +
                                    t * (levels[i + 1] - levels[i]));
        }
      }
    }
    profile_->SetDatum(radial.Eval("p0", profile_wall_) -
                       profile_->Pressure0(phi_wall));

    const auto t_potential = Clock::now();
    Coefficient* rho_solid = rho_parent_c_.get();
    if (map) {
      // J rho o xi in the body, nothing in the buffer.
      Array<int> body_marker =
          Marker(ToArray(manifest.BodyAttributes()), parent->attributes.Max());
      profile_rho_mapped_ =
          std::make_unique<RestrictedCoefficient>(*rho_tilde_, body_marker);
      rho_solid = profile_rho_mapped_.get();
    }
    EquilibriumPotential reference(
        *fes_phi, *rho_solid,
        {ProfileRegion{fluid_attributes, profile_.get()}}, G,
        options.dtn_degree, map);
    // From the model's own potential.
    FunctionCoefficient start([&, this](const Vector& x) {
      const real_t r = x.Norml2();
      if (r >= bounds.back()) {
        return -G * radial.EnclosedMass(bounds.back()) / r;
      }
      if (r < profile_inner_wall_) {
        // Within an inner core: inwards from the fluid's inner wall.
        return levels[0] - integral(r, profile_inner_wall_, 8);
      }
      if (r <= profile_wall_) {
        const int i = std::clamp(
            static_cast<int>(std::upper_bound(radii.begin(), radii.end(), r) -
                             radii.begin()) - 1,
            0, table - 1);
        const real_t s = (r * r - radii[i] * radii[i]) /
                         (radii[i + 1] * radii[i + 1] - radii[i] * radii[i]);
        return levels[i] + s * (levels[i + 1] - levels[i]);
      }
      return phi_wall + integral(profile_wall_, r, 8);
    });
    reference.SetStart(start);
    const bool converged = reference.Solve();
    MFEM_VERIFY(converged, "-profile-fluid: the equilibrium potential did "
                           "not converge.");
    profile_zeta0_ = std::make_unique<ParGridFunction>(fes_phi.get());
    *profile_zeta0_ = reference.Potential();
    profile_zeta0_c_ =
        std::make_unique<GridFunctionCoefficient>(profile_zeta0_.get());
    const real_t model_mass = radial.EnclosedMass(profile_wall_) -
                              radial.EnclosedMass(profile_inner_wall_);
    profile_mass_error_ =
        reference.Report().regions[0].mass / model_mass - 1.0;
    profile_newton_ = static_cast<int>(reference.Report().residuals.size());
    if (root) {
      std::cout << "Profile fluid: the equilibrium potential in "
                << Seconds(t_potential) << " s, " << profile_newton_
                << " residuals; the core's mass against the model's "
                << profile_mass_error_ << "; the datum "
                << profile_->Datum() << "\n";
    }
  }

  // The welded referential and the two slipping methods: bare moduli
  // from the hydrostatic pressure p0, S_e = -p0 I, phi_e = id.
  void BuildReferential(const CaseOptions& options) {
    const bool ref_eliminated =
        method == "referential" && options.level_border > 0;
    const bool ref_profile = ref_profile_;
    const bool root = Mpi::Root();
    MFEM_VERIFY(p0,
                "The referential methods need the p0 field: re-make the "
                "case (make_case.py exports it).");
    const bool slip = method == "slip" || method == "slip_broken";

    // The buffer: every parent attribute that is not a model layer.
    Array<int> buffer_attributes;
    for (int a = 1; a <= parent->attributes.Max(); a++) {
      if (solid_attributes.Find(a) < 0 && fluid_attributes.Find(a) < 0) {
        buffer_attributes.Append(a);
      }
    }
    MFEM_VERIFY(buffer_attributes.Size() > 0,
                "The referential methods need the buffer shell.");
    buffer_sub_ = std::make_unique<ParSubMesh>(
        ParSubMesh::CreateFromDomain(*parent, buffer_attributes));
    VerifySharedEntities(*buffer_sub_, "the buffer shell");
    fes_buffer_ = std::make_unique<ParFiniteElementSpace>(
        buffer_sub_.get(), fec_.get(), dim);
    Vector bb_min, bb_max;
    parent->GetBoundingBox(bb_min, bb_max);
    const real_t r_out = bb_max.Normlinf();

    // The relabelling of the mapped benchmark: built before the
    // coefficients, which it composes.
    const bool shifted = options.map_shift != 0.0;
    const bool mapped = options.map_amplitude != 0.0 || shifted;
    Diffeomorphism* map_use = nullptr;
    if (mapped) {
      MFEM_VERIFY(method == "referential" || method == "slip_broken",
                  "-map: the mapped benchmark runs through the "
                  "referential organisations that are assembled mapped "
                  "(referential, slip_broken); the single-valued slip "
                  "refuses maps by design and the Eulerian classes are "
                  "unmapped.");
      MFEM_VERIFY(!(shifted && options.map_amplitude != 0.0),
                  "-map and -map-shift are separate benchmarks.");
      const auto dir = manifest.Path().parent_path();
      profiles_ = std::make_unique<RadialProfiles>(
          std::string(options.profiles).empty()
              ? (dir / "radial_profiles.txt").string()
              : std::string(options.profiles));
      // The map's REFERENCE boundaries are the mesh's own: the base
      // case's, not the (possibly perturbed) profiles'.
      base_profiles_ = std::make_unique<RadialProfiles>(
          (dir / "radial_profiles.txt").string());
      xi_analytic_ = std::make_unique<CallableDiffeomorphism>(
          shifted ? InterfaceShift(dim, base_profiles_->Boundaries(),
                                   options.map_shift_interface,
                                   options.map_shift)
                  : InteriorRelabelling(dim, base_profiles_->Boundaries(),
                                        options.map_amplitude));
      // Shift maps MUST run interpolated: the exact analytic map's
      // gradient is discontinuous AT the moving interface, and the
      // one-sided interface kernels evaluate it on the wrong side
      // there (systematically so on curved facets, whose quadrature
      // points sit O(h^2) off the analytic radius), which slows the
      // augmented-Lagrangian sweeps and pollutes the Love numbers. The
      // per-SubMesh interpolant is side-consistent by construction
      // (benchmarks/perturbation/README.md).
      bool interp = options.map_interp;
      if (shifted && !interp) {
        if (root) {
          std::cout << "map-shift: forcing interpolated F (exact "
                       "branching maps evaluate their interface kink "
                       "on the wrong side; see perturbation/README)."
                    << std::endl;
        }
        interp = true;
      }
      if (interp) {
        xi_interp_ = std::make_unique<MultiMeshDiffeomorphism>(
            *xi_analytic_, *parent);
        xi_interp_->AddMesh(*solid);
        xi_interp_->AddMesh(*buffer_sub_);
        map_use = xi_interp_.get();
      } else {
        map_use = xi_analytic_.get();
      }
      // Seatbelts: identity on and outside the DtN sphere (the layer's
      // convention) and on every interface (this benchmark's own: the
      // physical problem must stay the referenced spherical one and the
      // interface analyses untouched).
      {
        auto outer_marker = ExternalBoundaryMarker(parent.get());
        const real_t d_out =
            MaxIdentityDeviation(*xi_analytic_, *parent, outer_marker);
        Array<int> itf_marker(parent->bdr_attributes.Max());
        itf_marker = 0;
        int k = 0;
        for (const auto& f : manifest.Interfaces()) {
          k++;
          if (shifted && k == options.map_shift_interface) {
            continue;  // the shifted interface moves by design
          }
          itf_marker[f.attribute - 1] = 1;
        }
        const real_t d_itf =
            MaxIdentityDeviation(*xi_analytic_, *parent, itf_marker);
        // The interface check sees the DISCRETE facets: quadrature
        // points sit off the exact spheres by the geometric error. The
        // interior relabelling's bump vanishes QUADRATICALLY there, so
        // its floor is that error squared (~1e-8); the piecewise-LINEAR
        // shift map only reaches the identity with a slope jump
        // eps / (layer width), so its floor is the facet error times
        // that jump (~1e-5 at eps = 0.02 on a coarse mesh).
        const real_t itf_floor = shifted ? 1e-4 : 1e-6;
        MFEM_VERIFY(d_out < 1e-12 && d_itf < itf_floor,
                    "-map: the relabelling must be the identity on the "
                    "sphere and on every unshifted interface (deviations "
                        << d_out << ", " << d_itf << ").");
        if (root) {
          if (shifted) {
            std::cout << "Interface shift: eps " << options.map_shift
                      << " at interface " << options.map_shift_interface
                      << ", other interfaces identity to " << d_itf
                      << "\n";
          } else {
            std::cout << "Relabelled: amplitude " << options.map_amplitude
                      << (options.map_interp ? ", interpolated F"
                                             : ", exact F")
                      << ", interface identity to " << d_itf << "\n";
          }
        }
      }
    }

    // The constitutive coefficients: on the displacement SubMesh for the
    // welded method, on the solid AND fluid SubMeshes (mesh-dispatched)
    // for the slipping ones; in the mapped benchmark, the exact radial
    // profiles composed with the relabelling (position-based, valid on
    // every SubMesh) with the density carrying the Jacobian.
    p0_solid_ = OnSolid(*p0);
    p0_c_ = std::make_unique<GridFunctionCoefficient>(p0_solid_.get());
    Coefficient *kappa_use = kappa_c_.get(), *mu_use = mu_c_.get(),
                *p0_use = p0_c_.get(), *rho_use = rho_c_.get();
    if (mapped) {
      auto profile = [this](const char* name) {
        return [this, name](const Vector& y) {
          return profiles_->Eval(name, y.Norml2());
        };
      };
      comp_rho_ = std::make_unique<TransformedFunctionCoefficient>(
          *map_use, profile("rho"));
      comp_kappa_ = std::make_unique<TransformedFunctionCoefficient>(
          *map_use, profile("kappa"));
      comp_mu_ = std::make_unique<TransformedFunctionCoefficient>(
          *map_use, profile("mu"));
      comp_p0_ = std::make_unique<TransformedFunctionCoefficient>(
          *map_use, profile("p0"));
      map_jac_ = std::make_unique<JacobianCoefficient>(*map_use);
      rho_tilde_ =
          std::make_unique<ProductCoefficient>(*map_jac_, *comp_rho_);
      kappa_use = comp_kappa_.get();
      mu_use = comp_mu_.get();
      p0_use = comp_p0_.get();
      rho_use = rho_tilde_.get();
    }
    if (slip) {
      MFEM_VERIFY(
          fluid_attributes.Size() == 1 &&
              manifest.FluidSolidInterfaces(fluid_attributes[0]).size() == 1,
          "The slipping methods support one fluid core inside a solid "
          "shell (nested shells are not supported).");
      fluid_sub_ = std::make_unique<ParSubMesh>(
          ParSubMesh::CreateFromDomain(*parent, fluid_attributes));
      VerifySharedEntities(*fluid_sub_, "the fluid layers");
      fes_f_ = std::make_unique<ParFiniteElementSpace>(fluid_sub_.get(),
                                                       fec_.get(), dim);
    }
    if (slip && mapped) {
      kappa_fluid_c_dispatch_ = comp_kappa_.get();
      if (xi_interp_) {
        xi_interp_->AddMesh(*fluid_sub_);
      }
    }
    if (slip && !mapped) {
      rho_fluid_ = OnMesh(*rho, *fluid_sub_);
      kappa_fluid_ = OnMesh(*kappa, *fluid_sub_);
      mu_fluid_ = OnMesh(*mu, *fluid_sub_);
      p0_fluid_ = OnMesh(*p0, *fluid_sub_);
      two_rho_ = std::make_unique<TwoRegionCoefficient>(*rho_solid_,
                                                        *rho_fluid_);
      two_kappa_ = std::make_unique<TwoRegionCoefficient>(*kappa_solid_,
                                                          *kappa_fluid_);
      two_mu_ = std::make_unique<TwoRegionCoefficient>(*mu_solid_,
                                                       *mu_fluid_);
      two_p0_ = std::make_unique<TwoRegionCoefficient>(*p0_solid_,
                                                       *p0_fluid_);
      kappa_use = two_kappa_.get();
      mu_use = two_mu_.get();
      p0_use = two_p0_.get();
      rho_use = two_rho_.get();
      kappa_fluid_c_ =
          std::make_unique<GridFunctionCoefficient>(kappa_fluid_.get());
      kappa_fluid_c_dispatch_ = kappa_fluid_c_.get();
    }

    id_map_ = std::make_unique<IdentityDiffeomorphism>(dim);
    C_eff_.emplace(IsotropicElasticTensorCoefficient::FromBulkModulus(
        dim, *kappa_use, *mu_use));
    C_bare_ = std::make_unique<BareElasticTensorCoefficient>(dim, *C_eff_,
                                                             *p0_use);
    neg_p0_ = std::make_unique<ProductCoefficient>(minus_one_, *p0_use);
    id_mat_ = std::make_unique<IdentityMatrixCoefficient>(dim);
    S_e_ = std::make_unique<ScalarMatrixProductCoefficient>(*neg_p0_,
                                                            *id_mat_);
    MatrixCoefficient* C_final = C_bare_.get();
    MatrixCoefficient* S_final = S_e_.get();
    Diffeomorphism* phi_e = id_map_.get();
    if (mapped) {
      // The pulled-back constitutive state: C~ and S~ from the composed
      // (bare) tensors, phi_e the relabelling.
      C_rel_ = std::make_unique<RelabelledElasticTensorCoefficient>(
          dim, *C_bare_, *map_use);
      S_rel_ = std::make_unique<PullbackStressCoefficient>(dim, *S_e_,
                                                           *map_use);
      C_final = C_rel_.get();
      S_final = S_rel_.get();
      phi_e = map_use;
    }
    ref_rheology_ = std::make_unique<ReferentialElasticRheology>(
        dim, *C_final, *S_final, *phi_e);

    if (!slip) {
      if (ref_profile) {
        BuildProfileFluid(options, mapped ? map_use : nullptr);
      }
      const auto t_problem = Clock::now();
      ref_problem = std::make_unique<LinearQuasiStaticReferentialSelfGravitatingProblem>(
          fes_u.get(), fes_phi.get(), *ref_rheology_, *rho_use, G,
          options.dtn_degree, ref_profile ? profile_zeta0_c_.get() : nullptr,
          ref_eliminated ? fluids : std::vector<FluidRegion>{});
      if (root) {
        std::cout << "Referential setup: the problem " << Seconds(t_problem)
                  << " s\n";
      }
      if (ref_profile) {
        // The continuation over the core and the buffer together, and
        // the fluid's terms: in place of the vacuum extension.
        const auto t_extension = Clock::now();
        Array<int> complement_attributes(fluid_attributes);
        complement_attributes.Append(buffer_attributes);
        complement_attributes.Sort();
        complement_sub_ = std::make_unique<ParSubMesh>(
            ParSubMesh::CreateFromDomain(*parent, complement_attributes));
        VerifySharedEntities(*complement_sub_, "the fluid and the buffer");
        fes_complement_ = std::make_unique<ParFiniteElementSpace>(
            complement_sub_.get(), fec_.get(), dim);
        RadialContinuationOptions continuation;
        continuation.taper_power = options.taper_power;
        continuation.radial_power = options.taper_radial;
        continuation.cavity_taper_power = options.cavity_taper;
        continuation.inner_wall_radius = profile_inner_wall_;
        Ecomplement_ = NewRadialContinuation(*fes_u, *fes_complement_,
                                             fluid_attributes, profile_wall_,
                                             radius, r_out, continuation);
        const auto extension_seconds = Seconds(t_extension);
        const auto t_forms = Clock::now();
        // With a degree the fluid is a stack of layers: its breaks the
        // model's own (where its fluid layers meet, interfaces of the
        // mesh), and any further ones the profile's excess shows.
        ProfileRegion fluid{fluid_attributes, profile_.get(),
                            options.profile_fluid};
        if (options.profile_fluid > 0) {
          fluid.breaks = profile_breaks_;
          fluid.survey_bins = options.fluid_survey;
        }
        ref_problem->SetProfileFluid(*fes_complement_, *Ecomplement_, {fluid});
        if (root && options.profile_fluid > 0) {
          std::cout << "Profile fluid: " << profile_breaks_.size()
                    << " breaks from the model (" << profile_breaks_meshed_
                    << " at interfaces of the mesh), a survey of "
                    << options.fluid_survey << " bins; "
                    << ref_problem->ProfileFluidShifts().Size()
                    << " coefficients\n";
        }
        ref_problem->SetProfileFluidCondensation(options.eliminate_border);
        // A solid that only the fluid touches (an inner core) turns in
        // it at no cost: its rotations are removed with the body's.
        for (const int attribute : solid_attributes) {
          bool enclosed = true;
          for (const auto& f : manifest.Interfaces()) {
            if (f.BelowAttribute() == attribute ||
                f.AboveAttribute() == attribute) {
              const int other = f.BelowAttribute() == attribute
                                    ? f.AboveAttribute()
                                    : f.BelowAttribute();
              enclosed = enclosed && fluid_attributes.Find(other) >= 0;
            }
          }
          if (enclosed) {
            ref_problem->AddRegionRotations(Array<int>({attribute}));
            if (root) {
              std::cout << "Layer " << attribute
                        << " is enclosed by fluid: its rotations are "
                           "projected.\n";
            }
          }
        }
        if (root) {
          std::cout << "Referential setup: the continuation "
                    << extension_seconds << " s, the profile fluid's forms "
                    << Seconds(t_forms) << " s\n"
                    << "Referential, the fluid by its pressure profile: "
                    << (options.profile_fluid == 0
                            ? std::string("neutral, one number")
                            : "stratified, gamma of degree " +
                                  std::to_string(options.profile_fluid))
                    << ".\n";
        }
      } else {
      const auto t_extension = Clock::now();
      Evac_ = NewRadialVacuumExtension(*fes_u, *fes_buffer_, radius, r_out,
                                       options.taper_power, 0.999,
                                       options.taper_radial);
      const auto extension_seconds = Seconds(t_extension);
      const auto t_forms = Clock::now();
      ref_problem->SetPrescribedVacuumExtension(*fes_buffer_, *Evac_);
      if (root) {
        std::cout << "Referential setup: the vacuum extension "
                  << extension_seconds << " s, its forms "
                  << Seconds(t_forms) << " s\n";
      }
      }
      ref_problem->SetPreconditionerPMultigrid(options.pmg);
      if (options.prec_full == 0.0) {
        ref_problem->SetPreconditionerFullOperator(false);
      } else if (options.prec_full > 0.0) {
        ref_problem->SetPreconditionerFullOperator(true, options.prec_full);
      }
      MFEM_VERIFY(!(options.block_gmres && options.block_minres),
                  "-gmres and -minres are exclusive.");
      if (options.block_gmres || options.block_minres) {
        ref_problem->SetBlockGMRES(options.block_gmres);
      }
      ref_problem->SetEulerianPotentialPreconditioner(options.eulerian_prec);
      ref_problem->SetPreconditionerOnFold(options.prec_on_fold);
      if (ref_eliminated) {
        const int first = manifest.Interfaces().front().attribute;
        const auto blist = manifest.FluidSolidInterfaces(fluid_attributes[0]);
        MFEM_VERIFY(fluid_attributes.Size() == 1 && blist.size() == 1,
                    "-level-border with -method referential supports one "
                    "fluid core inside a solid shell (the radial fluid "
                    "extension is one-sided).");
        const auto& itf = manifest.Interfaces()[blist[0] - first];
        fluid_sub_ = std::make_unique<ParSubMesh>(
            ParSubMesh::CreateFromDomain(*parent, fluid_attributes));
        VerifySharedEntities(*fluid_sub_, "the fluid layers");
        fes_f_ = std::make_unique<ParFiniteElementSpace>(fluid_sub_.get(),
                                                         fec_.get(), dim);
        Ef_ = NewRadialFluidExtension(*fes_u, *fes_f_, itf.radius);
        ref_problem->SetFluidPotentialGlue(*fes_f_, *Ef_, *p0_use);
        ref_problem->SetLevelBorder(options.level_border);
        if (root) {
          std::cout << "Referential, eliminated fluid: the potential glue "
                       "with the wall seam, closed by the level border ("
                    << options.level_border << " nodes per region).\n";
        }
      } else if (fluid_attributes.Size() > 0 && !ref_profile) {
        gauge_marker_.SetSize(solid->attributes.Max());
        gauge_marker_ = 0;
        for (const int a : fluid_attributes) {
          gauge_marker_[a - 1] = 1;
        }
        if (method == "maxwell") {
          // The Maxwell relaxation treatment: the fluid's own kappa as
          // the artificial shear scale (the limit is exactly
          // independent of it; it only sets the clock).
          MFEM_VERIFY(options.gauge_prec_eps == 0.0,
                      "-gpe is a gauge-treatment knob; the maxwell "
                      "method has no refinements or plateau mode here.");
          MaxwellRelaxationOptions mx;
          if (options.mx_beta0 > 0.0) {
            mx.dt_over_tau = options.mx_beta0;
          }
          mx.prec_eps = options.mx_prec_eps;
          ref_problem->SetFluid(gauge_marker_, *kappa_c_, mx);
        } else {
          ref_problem->SetFluid(
              gauge_marker_, *kappa_c_,
              GaugePenaltyOptions{options.gauge_eps,
                                  options.gauge_refinements});
          if (options.gauge_prec_eps > 0.0) {
            ref_problem->SetGaugePreconditionerOnly(options.gauge_prec_eps);
            if (options.gauge_plateau > 0.0) {
              ref_problem->SetGaugePlateauStop(options.gauge_plateau);
            }
          }
        }
      }
      if (root && !ref_profile) {
        if (method == "maxwell") {
          std::cout << "Referential (welded), Maxwell-relaxed fluid: "
                       "beta0 "
                    << (options.mx_beta0 > 0.0
                            ? options.mx_beta0
                            : MaxwellRelaxationOptions().dt_over_tau)
                    << (options.mx_prec_eps > 0.0
                            ? ", frozen preconditioner at eps " +
                                  std::to_string(options.mx_prec_eps)
                            : std::string())
                    << ".\n";
        } else {
        std::cout << "Referential (welded, gauged fluid): "
                  << (options.gauge_prec_eps > 0.0
                          ? "solid-everywhere preconditioner, clean "
                            "operator, eps_prec " +
                                std::to_string(options.gauge_prec_eps) +
                                ", no refinements"
                          : "eps " + std::to_string(options.gauge_eps) +
                                ", " +
                                std::to_string(options.gauge_refinements) +
                                " refinements")
                  << ".\n";
        }
      }
    } else {
      // The interface pressure and the interface marker on the solid
      // SubMesh, from the manifest's one-sided values.
      const int fluid_attr = fluid_attributes[0];
      const int b_itf = manifest.FluidSolidInterfaces(fluid_attr)[0];
      const int first = manifest.Interfaces().front().attribute;
      const auto& itf = manifest.Interfaces()[b_itf - first];
      const int n_bdr = solid->bdr_attributes.Max();
      Vector pi_values(n_bdr);
      pi_values = 0.0;
      pi_values[b_itf - 1] = itf.ValueBeside("p0", fluid_attr);
      pi_c_ = std::make_unique<PWConstCoefficient>(pi_values);
      Coefficient* pi_use = pi_c_.get();
      if (mapped) {
        // The interface pressure of the (possibly shifted) PHYSICAL
        // interface: the composed p0 profile at |phi_e(x)| — equal to
        // the manifest value when the map fixes the interface.
        pi_use = comp_p0_.get();
      }
      interface_marker_ = Marker(Array<int>({b_itf}), n_bdr);
      if (root) {
        std::cout << "Slipping interface " << itf.name << " at r = "
                  << itf.radius << ", pi = " << pi_values[b_itf - 1]
                  << (mapped ? " (composed profile used)" : "")
                  << ", theta = " << options.slip_theta << ", "
                  << options.al_iterations << " AL iterations"
                  << (method == "slip_broken" ? ", broken zeta" : "")
                  << ".\n";
      }

      auto slip_problem =
          std::make_unique<LinearQuasiStaticReferentialSelfGravitatingSlipProblem>(
              fes_u.get(), fes_f_.get(), fes_phi.get(), *ref_rheology_,
              *rho_use, *pi_use, interface_marker_, G, options.dtn_degree);
      Evac_ = NewRadialVacuumExtension(*fes_u, *fes_buffer_, radius, r_out);
      slip_problem->SetPrescribedVacuumExtension(*fes_buffer_, *Evac_);
      slip_problem->SetFluidGauge(*kappa_fluid_c_dispatch_,
                                  options.gauge_eps);
      slip_problem->SetConstraint(options.slip_theta,
                                  options.al_iterations);
      if (options.gauge_prec_eps > 0.0) {
        slip_problem->SetGaugePreconditionerOnly(options.gauge_prec_eps);
        if (options.gauge_plateau > 0.0) {
          slip_problem->SetGaugePlateauStop(options.gauge_plateau);
        }
        if (root) {
          std::cout << "Slip fluid gauge: solid-everywhere "
                       "preconditioner, clean operator, eps_prec "
                    << options.gauge_prec_eps
                    << (options.gauge_plateau > 0.0 ? ", plateau stop"
                                                    : "")
                    << ".\n";
        }
      }
      if (options.gs_scale != 1.0) {
        slip_problem->ScaleBrokenGravityInterface(options.gs_scale);
        if (root) {
          std::cout << "DIAGNOSTIC: G_Sigma scaled by " << options.gs_scale
                    << "\n";
        }
      }
      // Shift (finite-difference) runs need the reproducible endpoint:
      // every sweep at full tolerance, whatever -sweep-tol says.
      slip_problem->SetSweepTolerance(
          options.map_shift != 0.0 ? 0.0 : options.sweep_tol);
      if (options.kkt) {
        MFEM_VERIFY(method == "slip",
                    "-kkt: single-valued slip only.");
        auto* solid_mesh = static_cast<ParMesh*>(fes_u->GetMesh());
        if (options.kkt_order > 0) {
          fec_lam_ = std::make_unique<H1_FECollection>(
              options.kkt_order, solid_mesh->Dimension());
          fes_lam_bench_ = std::make_unique<ParFiniteElementSpace>(
              solid_mesh, fec_lam_.get());
        } else {
          fes_lam_bench_ = std::make_unique<ParFiniteElementSpace>(
              solid_mesh, fes_phi->FEColl());
        }
        slip_problem->EnableKKT(fes_lam_bench_.get());
      }
      if (method == "slip") {
        Ef_ = NewRadialFluidExtension(*fes_u, *fes_f_, itf.radius);
        slip_problem->SetFluidExtension(*Ef_);
      } else {
        Array<int> outer_attributes(solid_attributes);
        outer_attributes.Append(buffer_attributes);
        outer_attributes.Sort();
        outer_sub_ = std::make_unique<ParSubMesh>(
            ParSubMesh::CreateFromDomain(*parent, outer_attributes));
        VerifySharedEntities(*outer_sub_, "the layers outside the fluid");
        if (xi_interp_) {
          xi_interp_->AddMesh(*outer_sub_);
        }
        fes_zo_ = SubMeshDofInjection::MakeShadowSpace(
            *static_cast<ParFiniteElementSpace*>(fes_phi.get()),
            *outer_sub_);
        slip_problem->EnableBrokenZeta(fes_zo_.get(), options.slip_theta);
      }
      ref_problem = std::move(slip_problem);
    }
    ref_problem->SetRelTol(options.rel_tol);
  }

  // The Laplace-DtN solve of the load's own potential, standalone (the
  // referential classes have no member for it): (K + DtN) Phi / 4 pi G
  // = -(sigma, chi)_surface, as the Eulerian classes solve it.
  void SetupLoadPotential() {
    auto* pfes = static_cast<ParFiniteElementSpace*>(fes_phi.get());
    load_dtn_ = std::make_unique<PoissonDtNOperator>(
        pfes->GetComm(), pfes, options_.dtn_degree);
    load_dtn_->Assemble();
    load_dtn_rap_ = std::make_unique<RAPOperator>(load_dtn_->RAP());
    load_k_ = std::make_unique<ParBilinearForm>(pfes);
    load_k_->AddDomainIntegrator(new DiffusionIntegrator());
    load_k_->Assemble();
    Array<int> empty;
    load_k_->FormSystemMatrix(empty, load_K_);
    const real_t c = 1.0 / (4.0 * kPi * G);
    load_A_ = std::make_unique<SumOperator>(load_K_.Ptr(), c,
                                            load_dtn_rap_.get(), c, false,
                                            false);
    // Precondition with the SHIFTED Laplacian: AMG on the singular K
    // alone can go indefinite (a failed k' normalisation looks like
    // phi_s = 0 and infinite Love numbers).
    load_kshift_ = std::make_unique<ParBilinearForm>(pfes);
    load_kshift_->AddDomainIntegrator(new DiffusionIntegrator());
    load_shift_.constant = 1e-3;
    load_kshift_->AddDomainIntegrator(new MassIntegrator(load_shift_));
    load_kshift_->Assemble();
    load_kshift_->FormSystemMatrix(empty, load_Kshift_);
    auto amg = std::make_unique<HypreBoomerAMG>(
        *load_Kshift_.As<HypreParMatrix>());
    amg->SetPrintLevel(0);
    load_prec_ = std::move(amg);
    load_cg_ = std::make_unique<CGSolver>(pfes->GetComm());
    load_cg_->SetOperator(*load_A_);
    load_cg_->SetPreconditioner(*load_prec_);
    load_cg_->SetRelTol(1e-12);
    load_cg_->SetAbsTol(0.0);
    load_cg_->SetMaxIter(10000);
    load_cg_->SetPrintLevel(0);
    load_cg_->iterative_mode = false;
    load_phi_ball_ = std::make_unique<ParGridFunction>(pfes);
  }

  CaseOptions options_;

 public:
  planetmodel::MeshManifest manifest;
  real_t G = 0.0, mass = 0.0, radius = 0.0, gravity = 0.0;
  int dim = 3;
  long long elements = 0;
  HYPRE_BigInt displacement_unknowns = 0, potential_unknowns = 0;
  double setup_seconds = 0.0;
  Array<int> solid_attributes, fluid_attributes;
  std::string method;
  bool eulerian = true;
  int last_ref_its_ = 0;  // Krylov total of the last referential Solve()
  std::unique_ptr<ParMesh> parent;
  std::unique_ptr<ParSubMesh> solid;
  std::unique_ptr<ParGridFunction> rho, kappa, mu, p0;
  std::unique_ptr<ParFiniteElementSpace> fes_u, fes_phi;
  std::unique_ptr<Problem> problem;
  std::unique_ptr<LinearQuasiStaticReferentialSelfGravitatingProblem> ref_problem;
  std::vector<InterfaceAnalysis> analyses;
  int surface = -1;
  std::unique_ptr<HarmonicExpansionCoefficient> sigma, psi;
  std::unique_ptr<HarmonicExpansionGradientCoefficient> psi_grad;

 private:
  std::vector<std::unique_ptr<ParFiniteElementSpace>> spaces_;
  std::unique_ptr<ParGridFunction> rho_solid_, kappa_solid_, mu_solid_;
  std::unique_ptr<ModelScalarCoefficient> bullen_excess_c_;
  bool model_fields_used_ = false;
  std::unique_ptr<Coefficient> rho_c_, kappa_c_, mu_c_, rho_parent_c_,
      kappa_parent_c_, model_kappa_;
  std::optional<planetmodel::ModelFile> model_file_;
  std::unique_ptr<ModelScalarCoefficient> model_rho_;
  Vector fluid_side_;
  Array<int> gauge_marker_;
  std::unique_ptr<PWConstCoefficient> rho_interface_c_;
  ConstantCoefficient zero_{0.0};
  std::unique_ptr<H1_FECollection> fec_, fec_phi_;
  std::unique_ptr<IsotropicElasticRheology> rheology_;

  // The referential family (BuildReferential).
  std::unique_ptr<ParSubMesh> buffer_sub_, fluid_sub_, outer_sub_;
  std::unique_ptr<ParFiniteElementSpace> fes_buffer_, fes_f_, fes_zo_,
      fes_lam_bench_;
  std::unique_ptr<H1_FECollection> fec_lam_;
  std::unique_ptr<ParGridFunction> p0_solid_, p0_fluid_, rho_fluid_,
      kappa_fluid_, mu_fluid_;
  std::unique_ptr<GridFunctionCoefficient> p0_c_, kappa_fluid_c_;
  Coefficient* kappa_fluid_c_dispatch_ = nullptr;
  // The relabelled (mapped) benchmark.
  std::unique_ptr<RadialProfiles> profiles_, base_profiles_;
  std::unique_ptr<CallableDiffeomorphism> xi_analytic_;
  std::unique_ptr<MultiMeshDiffeomorphism> xi_interp_;
  std::unique_ptr<TransformedFunctionCoefficient> comp_rho_, comp_kappa_,
      comp_mu_, comp_p0_;
  std::unique_ptr<JacobianCoefficient> map_jac_;
  std::unique_ptr<ProductCoefficient> rho_tilde_;
  std::unique_ptr<RelabelledElasticTensorCoefficient> C_rel_;
  std::unique_ptr<PullbackStressCoefficient> S_rel_;
  std::unique_ptr<TwoRegionCoefficient> two_rho_, two_kappa_, two_mu_,
      two_p0_;
  std::unique_ptr<IdentityDiffeomorphism> id_map_;
  std::optional<IsotropicElasticTensorCoefficient> C_eff_;
  std::unique_ptr<BareElasticTensorCoefficient> C_bare_;
  ConstantCoefficient minus_one_{-1.0};
  std::unique_ptr<ProductCoefficient> neg_p0_;
  std::unique_ptr<IdentityMatrixCoefficient> id_mat_;
  std::unique_ptr<ScalarMatrixProductCoefficient> S_e_;
  std::unique_ptr<ReferentialElasticRheology> ref_rheology_;
  std::unique_ptr<PWConstCoefficient> pi_c_;
  Array<int> interface_marker_;
  // The eliminated-fluid regions (dahlen, and referential with the
  // level border); their coefficients are the members above.
  std::vector<FluidRegion> fluids;
  std::unique_ptr<HypreParMatrix> Evac_, Ef_;
  // The fluid by its pressure profile (-profile-fluid).
  bool ref_profile_ = false;
  real_t profile_wall_ = 0.0, profile_inner_wall_ = 0.0,
         profile_mass_error_ = 0.0;
  std::vector<real_t> profile_breaks_;
  int profile_breaks_meshed_ = 0;
  std::unique_ptr<RestrictedCoefficient> profile_rho_mapped_;
  int profile_newton_ = 0;
  std::optional<planetmodel::ModelFile> profile_model_file_;
  std::unique_ptr<TabulatedProfile> profile_;
  std::unique_ptr<ParGridFunction> profile_zeta0_;
  std::unique_ptr<GridFunctionCoefficient> profile_zeta0_c_;
  std::unique_ptr<ParSubMesh> complement_sub_;
  std::unique_ptr<ParFiniteElementSpace> fes_complement_;
  std::unique_ptr<HypreParMatrix> Ecomplement_;

  // The standalone load-potential solve (SetupLoadPotential).
  std::unique_ptr<PoissonDtNOperator> load_dtn_;
  std::unique_ptr<RAPOperator> load_dtn_rap_;
  std::unique_ptr<ParBilinearForm> load_k_, load_kshift_;
  OperatorHandle load_K_, load_Kshift_;
  ConstantCoefficient load_shift_{1e-3};
  std::unique_ptr<SumOperator> load_A_;
  std::unique_ptr<Solver> load_prec_;
  std::unique_ptr<CGSolver> load_cg_;
  std::unique_ptr<ParGridFunction> load_phi_ball_;
};

}  // namespace benchmark
