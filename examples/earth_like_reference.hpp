#pragma once

// The reference state of the Earth-like body of earth_like_model.hpp,
// turning at the Earth's rate: what a deformation problem about it
// starts from. One source for the serial and the parallel build.
//
// The mesh is of the body as a ball, with the core's boundary on element
// faces and a buffer outside it. The body is its image under a mapping,
// the figure of hydrostatic equilibrium (HydrostaticFigure, the body
// taken as a fluid throughout). On the figure: the potential of the
// mantle as a solid and of the core as a fluid given by its profile, the
// density against the level it lies on (EquilibriumPotential); the
// continuation of a displacement of the mantle over the core and the
// buffer (NewRadialContinuation); the load the reference puts on the
// mantle and the stress that holds it (ReferenceEquilibriumStress),
// which on a hydrostatic figure is a pressure to the mesh's error.

#include <chrono>
#include <memory>
#include <vector>

#include "Calidore.hpp"
#include "earth_like_model.hpp"
#include "mfem.hpp"

namespace earth_like {

#ifdef MFEM_USE_MPI
using MeshType = mfem::ParMesh;
using SubMeshType = mfem::ParSubMesh;
using SpaceType = mfem::ParFiniteElementSpace;
using FieldType = mfem::ParGridFunction;
using ContinuationType = mfem::HypreParMatrix;
inline bool Root() { return mfem::Mpi::Root(); }
#else
using MeshType = mfem::Mesh;
using SubMeshType = mfem::SubMesh;
using SpaceType = mfem::FiniteElementSpace;
using FieldType = mfem::GridFunction;
using ContinuationType = mfem::SparseMatrix;
inline bool Root() { return true; }
#endif

inline double Seconds() {
  return std::chrono::duration<double>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

// A sum over the ranks.
inline void SumOverRanks(mfem::real_t* values, int count) {
#ifdef MFEM_USE_MPI
  MPI_Allreduce(MPI_IN_PLACE, values, count,
                mfem::MPITypeMap<mfem::real_t>::mpi_type, MPI_SUM,
                MPI_COMM_WORLD);
#else
  (void)values;
  (void)count;
#endif
}

// A stress given on the mesh, as it is on the mapped body: F S F^T / J.
// (A law about the mapped body takes its reference stress so; and under
// a pressure it is this, and not the stress on the mesh, that is a
// multiple of the identity.)
class PushedStress : public mfem::MatrixCoefficient {
 public:
  PushedStress(int dim, mfem::MatrixCoefficient& on_mesh,
               Calidore::Diffeomorphism& map)
      : mfem::MatrixCoefficient(dim), on_mesh_(&on_mesh), map_(&map) {}
  void Eval(mfem::DenseMatrix& K, mfem::ElementTransformation& T,
            const mfem::IntegrationPoint& ip) override {
    mfem::DenseMatrix S, F, FS;
    T.SetIntPoint(&ip);
    on_mesh_->Eval(S, T, ip);
    T.SetIntPoint(&ip);
    map_->EvalGradient(F, T, ip);
    FS.SetSize(height);
    mfem::Mult(F, S, FS);
    K.SetSize(height);
    mfem::MultABt(FS, F, K);
    K *= 1.0 / F.Det();
  }

 private:
  mfem::MatrixCoefficient* on_mesh_;
  Calidore::Diffeomorphism* map_;
};

struct ReferenceOptions {
  int order = 2;
  int refinements = 0;
  // The figure: the degree of its harmonics (zonal, even), and of its
  // polynomials in the radius on each layer.
  int max_degree = 4;
  int radial_degree = 4;
  int dtn_degree = 8;
};

struct Reference {
  Model model;
  ReferenceOptions options;
  const int dim = 3;
  const mfem::real_t G = 1.0;
  mfem::real_t r_outer = 0.0;
  // The mesh's attributes: the core, the mantle, the buffer.
  mfem::Array<int> core{1}, body_attr{2}, complement_attr{1, 3};
  mfem::Array<int> attributes{1, 2, 3};

  std::unique_ptr<MeshType> parent;
  std::unique_ptr<SubMeshType> body, complement;
  std::unique_ptr<mfem::H1_FECollection> fec, fec_p;
  // The potential's space on the whole, the displacement's on the
  // mantle, the continuation's on the core and the buffer, and the space
  // of the stress's pressure.
  std::unique_ptr<SpaceType> fes_zeta, fes_u, fes_c, fes_p;

  mfem::FunctionCoefficient core_rho, mantle_rho;
  mfem::ConstantCoefficient none{0.0};
  mfem::Array<mfem::Coefficient*> pieces, solid_pieces;
  std::unique_ptr<mfem::PWCoefficient> rho0, rho_solid;

  std::unique_ptr<Calidore::HydrostaticFigure> figure;
  std::unique_ptr<Calidore::TabulatedProfile> profile;
  // The mantle's density on the mesh: the body's times the mapping's
  // Jacobian.
  std::unique_ptr<Calidore::JacobianCoefficient> jacobian;
  std::unique_ptr<mfem::ProductCoefficient> mantle_mesh;
  mfem::Vector omega;
  std::unique_ptr<Calidore::CentrifugalSpatialPotential> psi;
  std::unique_ptr<Calidore::SpatialPotentialCoefficient> psi_c;
  std::unique_ptr<Calidore::SpatialPotentialGradientCoefficient> grad_psi_c;
  std::unique_ptr<Calidore::EquilibriumPotential> potential;
  std::unique_ptr<ContinuationType> continuation;
  std::unique_ptr<Calidore::ReferenceEquilibriumStress> stress;
  // The stress on the figure.
  std::unique_ptr<PushedStress> cauchy;

  bool figure_found = false, potential_found = false;
  double figure_seconds = 0.0, potential_seconds = 0.0, stress_seconds = 0.0;
  long long elements = 0, mantle_elements = 0, potential_unknowns = 0,
            displacement_unknowns = 0;

  Reference(const Reference&) = delete;
  Reference& operator=(const Reference&) = delete;

  Reference(const char* mesh_file, const ReferenceOptions& options_)
      : options(options_),
        core_rho([this](const mfem::Vector& x) {
          return model.CoreDensity(x.Norml2());
        }),
        mantle_rho([this](const mfem::Vector& x) {
          return model.MantleDensity(x.Norml2());
        }) {
    using namespace mfem;
    using namespace Calidore;
    const real_t rc = model.core_radius;
    {
      Mesh serial(mesh_file, 1, 1);
      MFEM_VERIFY(serial.SpaceDimension() == 3 && serial.attributes.Max() == 3,
                  "A mesh of a ball in three dimensions with three "
                  "attributes: the core, the mantle, the buffer.");
      for (int l = 0; l < options.refinements; l++) {
        serial.UniformRefinement();
      }
      Vector lo, hi;
      serial.GetBoundingBox(lo, hi);
      r_outer = hi.Normlinf();
#ifdef MFEM_USE_MPI
      parent = std::make_unique<ParMesh>(MPI_COMM_WORLD, serial);
#else
      parent = std::make_unique<Mesh>(std::move(serial));
#endif
    }
    body = std::make_unique<SubMeshType>(
        SubMeshType::CreateFromDomain(*parent, body_attr));
    complement = std::make_unique<SubMeshType>(
        SubMeshType::CreateFromDomain(*parent, complement_attr));
    fec = std::make_unique<H1_FECollection>(options.order, dim);
    fec_p = std::make_unique<H1_FECollection>(options.order - 1, dim);
    fes_zeta = std::make_unique<SpaceType>(parent.get(), fec.get());
    fes_u = std::make_unique<SpaceType>(body.get(), fec.get(), dim);
    fes_c = std::make_unique<SpaceType>(complement.get(), fec.get(), dim);
    fes_p = std::make_unique<SpaceType>(body.get(), fec_p.get());
#ifdef MFEM_USE_MPI
    elements = parent->GetGlobalNE();
    mantle_elements = body->GetGlobalNE();
    potential_unknowns = fes_zeta->GlobalTrueVSize();
    displacement_unknowns = fes_u->GlobalTrueVSize();
#else
    elements = parent->GetNE();
    mantle_elements = body->GetNE();
    potential_unknowns = fes_zeta->GetTrueVSize();
    displacement_unknowns = fes_u->GetTrueVSize();
#endif

    // The figure: the body a fluid throughout, its density the model's
    // on each sphere of the mesh.
    pieces.SetSize(3);
    pieces[0] = &core_rho;
    pieces[1] = &mantle_rho;
    pieces[2] = &none;
    rho0 = std::make_unique<PWCoefficient>(attributes, pieces);
    HydrostaticFigureOptions figure_options;
    figure_options.max_degree = options.max_degree;
    SurfaceHarmonics harmonics(dim, options.max_degree);
    for (int l = 2; l <= options.max_degree; l += 2) {
      figure_options.harmonics.push_back(harmonics.Index(l, 0));
    }
    figure_options.radial_degree = options.radial_degree;
    figure_options.dtn_degree = options.dtn_degree;
    const real_t omega2 = model.Omega2();
    double begun = Seconds();
    figure = std::make_unique<HydrostaticFigure>(
        *fes_zeta, *rho0, std::vector<real_t>{0.0, rc, 1.0},
        Array<int>({0, 1, -1}), r_outer, G, figure_options);
    figure->SetAppliedPotential([omega2](const Vector& x) {
      return -0.5 * omega2 * (x(0) * x(0) + x(1) * x(1));
    });
    figure_found = figure->Solve();
    figure_seconds = Seconds() - begun;
    RadialHarmonicMapping& map = figure->Mapping();

    // The potential, with the mantle a solid and the core a fluid by the
    // profile the figure gives.
    profile = std::make_unique<TabulatedProfile>(figure->Profile(
        0, [this](real_t r) { return model.CoreDensity(r); }));
    jacobian = std::make_unique<JacobianCoefficient>(map);
    mantle_mesh = std::make_unique<ProductCoefficient>(*jacobian, mantle_rho);
    solid_pieces.SetSize(3);
    solid_pieces[0] = &none;
    solid_pieces[1] = mantle_mesh.get();
    solid_pieces[2] = &none;
    rho_solid = std::make_unique<PWCoefficient>(attributes, solid_pieces);
    omega.SetSize(3);
    omega = 0.0;
    omega(2) = std::sqrt(omega2);
    psi = std::make_unique<CentrifugalSpatialPotential>(dim, omega);
    psi_c = std::make_unique<SpatialPotentialCoefficient>(*psi, &map);
    grad_psi_c =
        std::make_unique<SpatialPotentialGradientCoefficient>(dim, *psi, &map);
    begun = Seconds();
    potential = std::make_unique<EquilibriumPotential>(
        *fes_zeta, *rho_solid,
        std::vector<ProfileRegion>{{core, profile.get()}}, G,
        options.dtn_degree, &map);
    potential->SetAppliedPotential(*psi_c);
    potential->SetStart(figure->Potential());
    potential_found = potential->Solve();
    potential_seconds = Seconds() - begun;

    // The continuation, the reference's load on the mantle, its stress.
    begun = Seconds();
    continuation =
        NewRadialContinuation(*fes_u, *fes_c, core, rc, 1.0, r_outer);
    AppliedPotential applied{psi_c.get(), grad_psi_c.get(), mantle_mesh.get()};
    ReferenceLoad load = AssembleReferenceLoad(
        *fes_u, *fes_c, *continuation, potential->Potential(), G,
        {{core, profile.get()}}, nullptr, &applied, &map);
    RigidBalanceOptions quiet;
    quiet.warn = 1.0;
    stress = std::make_unique<ReferenceEquilibriumStress>(
        *fes_u, *fes_p, load, nullptr, nullptr, false, nullptr, quiet, &map);
    // The core's pressure datum, which the stress's solve finds.
    profile->SetDatum(stress->OptimalData()(0));
    cauchy = std::make_unique<PushedStress>(dim, *stress, map);
    stress_seconds = Seconds() - begun;
  }

  Calidore::RadialHarmonicMapping& Map() { return figure->Mapping(); }

  // 1 - c / a of the image of the sphere of a radius.
  mfem::real_t Flattening(mfem::real_t r) {
    mfem::Vector pole(3), equator(3);
    pole = 0.0;
    equator = 0.0;
    pole(2) = 1.0;
    equator(0) = 1.0;
    return 1.0 -
           (r + Map().Shift(r, pole)) / (r + Map().Shift(r, equator));
  }

  // The potential found against the figure's, in L2 over the mesh.
  mfem::real_t PotentialAgainstTheFigures() {
    mfem::ConstantCoefficient zero(0.0);
    FieldType difference(fes_zeta.get()), held(fes_zeta.get());
    held = figure->Potential();
    difference = potential->Potential();
    difference -= held;
    return difference.ComputeL2Error(zero) / held.ComputeL2Error(zero);
  }

  // The root mean squares over the mantle of the pressure and of the
  // deviator of the stress on the figure.
  void StressOnTheFigure(mfem::real_t& pressure, mfem::real_t& deviator) {
    mfem::real_t sums[3] = {0.0, 0.0, 0.0};
    mfem::DenseMatrix S;
    for (int e = 0; e < body->GetNE(); e++) {
      auto* T = body->GetElementTransformation(e);
      const mfem::IntegrationRule& rule =
          mfem::IntRules.Get(T->GetGeometryType(), 2 * options.order);
      for (int q = 0; q < rule.GetNPoints(); q++) {
        const mfem::IntegrationPoint& ip = rule.IntPoint(q);
        T->SetIntPoint(&ip);
        cauchy->Eval(S, *T, ip);
        T->SetIntPoint(&ip);
        const mfem::real_t w = ip.weight * T->Weight();
        const mfem::real_t p = -S.Trace() / 3.0;
        mfem::real_t d2 = 0.0;
        for (int i = 0; i < 3; i++) {
          for (int j = 0; j < 3; j++) {
            const mfem::real_t d = S(i, j) + (i == j ? p : 0.0);
            d2 += d * d;
          }
        }
        sums[0] += w * p * p;
        sums[1] += w * d2;
        sums[2] += w;
      }
    }
    SumOverRanks(sums, 3);
    pressure = std::sqrt(sums[0] / sums[2]);
    deviator = std::sqrt(sums[1] / sums[2]);
  }
};

}  // namespace earth_like
