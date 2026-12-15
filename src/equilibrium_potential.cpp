#include "Calidore/equilibrium_potential.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "Calidore/bilininteg.hpp"
#include "Calidore/detail/anderson.hpp"
#include "Calidore/detail/fem_factory.hpp"
#include "Calidore/mesh.hpp"

namespace Calidore {

using namespace mfem;

namespace {

// A field made of the level. In a fluid region a function of the profile
// at the level (times J under a mapping), or the region's uniform
// density when one is given; elsewhere the solid's density (times the
// level for the energy), or zero.
class LevelFieldCoefficient : public Coefficient {
 public:
  enum class Kind { Density, DensityDerivative, EnergyDensity };

  LevelFieldCoefficient(Kind kind, const GridFunction& level,
                        Coefficient& rho_solid,
                        const std::vector<const PressureProfile*>& by_attribute,
                        Diffeomorphism* map,
                        const std::vector<real_t>* uniform = nullptr,
                        Coefficient* applied = nullptr)
      : kind_(kind), level_(&level), rho_solid_(&rho_solid),
        by_attribute_(&by_attribute), map_(map), uniform_(uniform),
        applied_(applied) {}

  real_t Eval(ElementTransformation& T, const IntegrationPoint& ip) override {
    const auto* profile = (*by_attribute_)[T.Attribute - 1];
    if (!profile) {
      switch (kind_) {
        case Kind::Density:
          return rho_solid_->Eval(T, ip);
        case Kind::EnergyDensity:
          return rho_solid_->Eval(T, ip) * level_->GetValue(T, ip);
        default:
          return 0.0;
      }
    }
    const real_t J = map_ ? map_->Jacobian(T, ip) : 1.0;
    if (uniform_) {
      return J * (*uniform_)[T.Attribute - 1];
    }
    // The fluid's level: the potential, with an applied one added.
    real_t c = level_->GetValue(T, ip);
    if (applied_) {
      c += applied_->Eval(T, ip);
      T.SetIntPoint(&ip);
    }
    switch (kind_) {
      case Kind::Density:
        return J * profile->Density(c);
      case Kind::DensityDerivative:
        return J * profile->DensityDerivative(c);
      default:
        return -J * profile->Pressure(c);
    }
  }

 private:
  Kind kind_;
  const GridFunction* level_;
  Coefficient* rho_solid_;
  const std::vector<const PressureProfile*>* by_attribute_;
  Diffeomorphism* map_;
  const std::vector<real_t>* uniform_;
  Coefficient* applied_;
};

}  // namespace

// y = P^T A P x for the tangent and y = P B P^T x for its
// preconditioner, P = I - 1 l^T / L with l the functional of the outer
// circle and L its length: the operators on the potentials of zero mean
// there. The two are told apart by which of the constant and l is the
// column.
class EquilibriumPotential::Projected : public Solver {
 public:
  Projected(const Operator& A, const Vector& column, const Vector& row,
            real_t length, const EquilibriumPotential& owner)
      : Solver(A.Height()), A_(A), column_(column), row_(row),
        length_(length), owner_(owner) {}
  void SetOperator(const Operator&) override {}
  void Mult(const Vector& x, Vector& y) const override {
    z_ = x;
    z_.Add(-owner_.Dot(row_, x) / length_, column_);
    A_.Mult(z_, y);
    y.Add(-owner_.Dot(column_, y) / length_, row_);
  }

 private:
  const Operator& A_;
  const Vector& column_;
  const Vector& row_;
  real_t length_;
  const EquilibriumPotential& owner_;
  mutable Vector z_;
};

EquilibriumPotential::EquilibriumPotential(FiniteElementSpace& fes,
                                       Coefficient& rho_solid,
                                       std::vector<ProfileRegion> regions,
                                       real_t G, int dtn_degree,
                                       Diffeomorphism* map,
                                       int quadrature_excess)
    : fes_(&fes), rho_solid_(&rho_solid), regions_(std::move(regions)),
      four_pi_G_(4.0 * M_PI * G), map_(map),
      quadrature_excess_(quadrature_excess) {
  auto* mesh = fes.GetMesh();
  dim_ = mesh->Dimension();
  MFEM_VERIFY(fes.GetVDim() == 1, "EquilibriumPotential: a scalar space.");
  MFEM_VERIFY(mesh->MeshGenerator() == 1 || mesh->MeshGenerator() == 2,
              "EquilibriumPotential: a mesh of one element geometry.");
  const int num_attributes = mesh->attributes.Max();
  by_attribute_.assign(num_attributes, nullptr);
  fluid_marker_.SetSize(num_attributes);
  fluid_marker_ = 0;
  for (const auto& region : regions_) {
    MFEM_VERIFY(region.profile, "EquilibriumPotential: a region with no "
                                "profile.");
    for (const int a : region.attributes) {
      MFEM_VERIFY(a >= 1 && a <= num_attributes,
                  "EquilibriumPotential: no attribute " << a << ".");
      MFEM_VERIFY(!by_attribute_[a - 1], "EquilibriumPotential: attribute "
                                             << a << " in two regions.");
      by_attribute_[a - 1] = region.profile;
      fluid_marker_[a - 1] = 1;
    }
  }
#ifdef MFEM_USE_MPI
  pfes_ = dynamic_cast<ParFiniteElementSpace*>(&fes);
#endif
  zeta_ = detail::MakeGridFunction(&fes);
  *zeta_ = 0.0;

  Array<int> empty;
  k_ = detail::MakeBilinearForm(&fes);
  k_->AddDomainIntegrator(NewDiffusion());
  k_->Assemble();
  k_->FormSystemMatrix(empty, K_);

  // The preconditioner of every linear solve is made at the first, when
  // the options are known (AssemblePreconditioner()).

#ifdef MFEM_USE_MPI
  if (pfes_) {
    dtn_ = std::make_unique<PoissonDtNOperator>(pfes_->GetComm(), pfes_,
                                                dtn_degree);
    dtn_->Assemble();
    rap_ = std::make_unique<RAPOperator>(dtn_->RAP());
    dtn_op_ = rap_.get();
  }
#endif
  if (!dtn_op_) {
    dtn_ = std::make_unique<PoissonDtNOperator>(&fes, dtn_degree);
    dtn_->Assemble();
    dtn_op_ = dtn_.get();
  }
  laplace_ = std::make_unique<SumOperator>(K_.Ptr(), 1.0, dtn_op_, 1.0, false,
                                           false);

  // The constant and, in two dimensions, the functional of the outer
  // circle.
  auto ones = detail::MakeGridFunction(&fes);
  *ones = 1.0;
  ones_.SetSize(fes.GetTrueVSize());
  ones->GetTrueDofs(ones_);
  if (dim_ == 2) {
    ConstantCoefficient one(1.0);
    auto marker = ExternalBoundaryMarker(mesh);
    auto l = detail::MakeLinearForm(&fes);
    l->AddBoundaryIntegrator(new BoundaryLFIntegrator(one), marker);
    l->Assemble();
    ToTrue(*l, outer_);
    outer_length_ = Dot(outer_, ones_);
  }
}

EquilibriumPotential::~EquilibriumPotential() = default;

bool EquilibriumPotential::Root() const {
#ifdef MFEM_USE_MPI
  if (pfes_) {
    return pfes_->GetMyRank() == 0;
  }
#endif
  return true;
}

real_t EquilibriumPotential::Dot(const Vector& a, const Vector& b) const {
#ifdef MFEM_USE_MPI
  if (pfes_) {
    return InnerProduct(pfes_->GetComm(), a, b);
  }
#endif
  return a * b;
}

const IntegrationRule* EquilibriumPotential::Rule() const {
  const bool simplex = fes_->GetMesh()->MeshGenerator() == 1;
  const auto geometry =
      dim_ == 2 ? (simplex ? Geometry::TRIANGLE : Geometry::SQUARE)
                : (simplex ? Geometry::TETRAHEDRON : Geometry::CUBE);
  return &IntRules.Get(geometry,
                       2 * fes_->GetMaxElementOrder() + quadrature_excess_);
}

BilinearFormIntegrator* EquilibriumPotential::NewDiffusion() const {
  if (map_) {
    return new TransformedDiffusionIntegrator(*map_, Rule());
  }
  return new DiffusionIntegrator(Rule());
}

void EquilibriumPotential::ToTrue(const Vector& on_dofs, Vector& on_true) const {
  on_true.SetSize(fes_->GetTrueVSize());
  if (const auto* P = fes_->GetProlongationMatrix()) {
    P->MultTranspose(on_dofs, on_true);
  } else {
    on_true = on_dofs;
  }
}

void EquilibriumPotential::Load(Coefficient& c, Vector& on_true) const {
  auto l = detail::MakeLinearForm(fes_);
  auto* integrator = new DomainLFIntegrator(c);
  integrator->SetIntRule(Rule());
  l->AddDomainIntegrator(integrator);
  l->Assemble();
  ToTrue(*l, on_true);
}

real_t EquilibriumPotential::Integral(Coefficient& c) const {
  Vector l;
  Load(c, l);
  return Dot(l, ones_);
}

void EquilibriumPotential::FixBoundaryMean() {
  if (dim_ != 2) {
    return;
  }
  Vector z(fes_->GetTrueVSize());
  zeta_->GetTrueDofs(z);
  z.Add(options_.boundary_mean - Dot(outer_, z) / outer_length_, ones_);
  zeta_->SetFromTrueDofs(z);
}

void EquilibriumPotential::SetAppliedPotential(Coefficient& psi) {
  applied_ = &psi;
}

void EquilibriumPotential::SetStart(const GridFunction& potential) {
  MFEM_VERIFY(potential.Size() == zeta_->Size(),
              "EquilibriumPotential::SetStart: a field of the problem's "
              "space.");
  static_cast<Vector&>(*zeta_) = potential;
  started_ = true;
}

void EquilibriumPotential::SetStart(Coefficient& potential) {
  zeta_->ProjectCoefficient(potential);
  started_ = true;
}

void EquilibriumPotential::SetStartFromDensities(const Vector& fluid_density) {
  MFEM_VERIFY(fluid_density.Size() == static_cast<int>(regions_.size()),
              "EquilibriumPotential::SetStartFromDensities: one density for "
              "each region.");
  std::vector<real_t> uniform(by_attribute_.size(), 0.0);
  for (size_t k = 0; k < regions_.size(); k++) {
    for (const int a : regions_[k].attributes) {
      uniform[a - 1] = fluid_density(static_cast<int>(k));
    }
  }
  LevelFieldCoefficient rho(LevelFieldCoefficient::Kind::Density, *zeta_,
                            *rho_solid_, by_attribute_, map_, &uniform);
  Vector b, z(fes_->GetTrueVSize());
  Load(rho, b);
  b *= -four_pi_G_;
  if (dim_ == 2) {
    b.Add(-Dot(b, ones_) / outer_length_, outer_);
  }
  z = 0.0;
  const int iterations = SolveLinear(*laplace_, b, z);
  MFEM_VERIFY(iterations >= 0, "EquilibriumPotential::SetStartFromDensities: "
                               "the linear solve did not converge.");
  zeta_->SetFromTrueDofs(z);
  FixBoundaryMean();
  started_ = true;
}

real_t EquilibriumPotential::Energy() const {
  Vector z(fes_->GetTrueVSize()), kz(z.Size());
  zeta_->GetTrueDofs(z);
  laplace_->Mult(z, kz);
  LevelFieldCoefficient e(LevelFieldCoefficient::Kind::EnergyDensity, *zeta_,
                          *rho_solid_, by_attribute_, map_, nullptr, applied_);
  return 0.5 * Dot(z, kz) + four_pi_G_ * Integral(e);
}

void EquilibriumPotential::Residual(Vector& r, bool compatible) const {
  Vector z(fes_->GetTrueVSize()), b;
  zeta_->GetTrueDofs(z);
  r.SetSize(z.Size());
  laplace_->Mult(z, r);
  LevelFieldCoefficient rho(LevelFieldCoefficient::Kind::Density, *zeta_,
                            *rho_solid_, by_attribute_, map_, nullptr, applied_);
  Load(rho, b);
  r.Add(four_pi_G_, b);
  if (dim_ == 2 && compatible) {
    r.Add(-Dot(r, ones_) / outer_length_, outer_);
  }
}

void EquilibriumPotential::AssembleTangent() {
  drho_ = std::make_unique<LevelFieldCoefficient>(
      LevelFieldCoefficient::Kind::DensityDerivative, *zeta_, *rho_solid_,
      by_attribute_, map_, nullptr, applied_);
  scaled_ = std::make_unique<ProductCoefficient>(four_pi_G_, *drho_);
  // Only the fluid's term changes with the potential: it alone is
  // assembled, over the fluid's elements, and added to the Laplacian and
  // the DtN operator, which were assembled once. (Assembling the whole
  // tangent at every Newton step was more than half the solve's time:
  // 26 s of 46 at 1.7 million unknowns.)
  j_ = detail::MakeBilinearForm(fes_);
  auto* mass = new MassIntegrator(*scaled_);
  mass->SetIntRule(Rule());
  j_->AddDomainIntegrator(mass, fluid_marker_);
  j_->Assemble();
  Array<int> empty;
  j_->FormSystemMatrix(empty, J_);
  tangent_ = std::make_unique<SumOperator>(laplace_.get(), 1.0, J_.Ptr(), 1.0,
                                           false, false);
}

void EquilibriumPotential::TangentMult(const Vector& x, Vector& y) {
  AssembleTangent();
  y.SetSize(x.Size());
  tangent_->Mult(x, y);
}

int EquilibriumPotential::SolveLinear(const Operator& A, const Vector& b,
                                    Vector& x) const {
  if (!prec_) {
    AssemblePreconditioner();
  }
  std::unique_ptr<CGSolver> cg;
#ifdef MFEM_USE_MPI
  if (pfes_) {
    cg = std::make_unique<CGSolver>(pfes_->GetComm());
  }
#endif
  if (!cg) {
    cg = std::make_unique<CGSolver>();
  }
  cg->SetRelTol(options_.linear_rel_tol);
  cg->SetAbsTol(0.0);
  cg->SetMaxIter(options_.linear_max);
  cg->SetPrintLevel(0);
  std::unique_ptr<Projected> op, prec;
  if (dim_ == 2) {
    // P removes the mean on the circle (its column the constant, its row
    // the circle's functional); P^T the other way about.
    op = std::make_unique<Projected>(A, ones_, outer_, outer_length_, *this);
    prec = std::make_unique<Projected>(*prec_, outer_, ones_, outer_length_,
                                       *this);
    cg->SetOperator(*op);
    cg->SetPreconditioner(*prec);
  } else {
    cg->SetOperator(A);
    cg->SetPreconditioner(*prec_);
  }
  cg->Mult(b, x);
  if (dim_ == 2) {
    x.Add(-Dot(outer_, x) / outer_length_, ones_);
  }
  return cg->GetConverged() ? cg->GetNumIterations() : -1;
}

// The preconditioner of every linear solve: the Laplace form with a
// little mass, or with the outer sphere's mass over its radius, or both;
// definite where the tangent's own (negative) mass term is not.
void EquilibriumPotential::AssemblePreconditioner() const {
  Array<int> empty;
  eps_ = std::make_unique<ConstantCoefficient>(options_.preconditioner_mass);
  ks_ = detail::MakeBilinearForm(fes_);
  ks_->AddDomainIntegrator(new DiffusionIntegrator());
  if (options_.preconditioner_mass != 0.0) {
    ks_->AddDomainIntegrator(new MassIntegrator(*eps_));
  }
  if (options_.preconditioner_boundary != 0.0) {
    // The outer sphere is the mesh's whole boundary; its radius from the
    // DtN operator's own measure of it.
    Vector lo, hi;
    Mesh* mesh = fes_->GetMesh();
#ifdef MFEM_USE_MPI
    if (auto* pmesh = dynamic_cast<ParMesh*>(mesh)) {
      pmesh->GetBoundingBox(lo, hi);
    } else {
      mesh->GetBoundingBox(lo, hi);
    }
#else
    mesh->GetBoundingBox(lo, hi);
#endif
    const real_t radius = 0.5 * (hi(0) - lo(0));
    robin_ = std::make_unique<ConstantCoefficient>(
        options_.preconditioner_boundary / radius);
    ks_->AddBoundaryIntegrator(new BoundaryMassIntegrator(*robin_));
  }
  MFEM_VERIFY(options_.preconditioner_mass != 0.0 ||
                  options_.preconditioner_boundary != 0.0,
              "EquilibriumPotential: the preconditioner needs its mass term "
              "or its boundary term.");
  ks_->Assemble();
  ks_->FormSystemMatrix(empty, Ks_);
  prec_ = detail::MakePreconditioner(Ks_);
#ifdef MFEM_USE_MPI
  if (auto* amg = dynamic_cast<HypreBoomerAMG*>(prec_.get())) {
    if (options_.multigrid_strength >= 0.0) {
      amg->SetStrengthThresh(options_.multigrid_strength);
    }
    if (options_.multigrid_aggressive_levels >= 0) {
      amg->SetAggressiveCoarsening(options_.multigrid_aggressive_levels);
    }
  }
#endif
}

bool EquilibriumPotential::Solve() {
  MFEM_VERIFY(started_,
              "EquilibriumPotential::Solve: no start. The problem can have "
              "a second solution in which a fluid region is empty, and "
              "Newton's method finds it from a poor start: give one with "
              "SetStart() or SetStartFromDensities().");
  report_ = EquilibriumPotentialReport();
  const bool root = Root();
  FixBoundaryMean();
  const int n = fes_->GetTrueVSize();
  Vector z(n), r(n), dz(n);
  zeta_->GetTrueDofs(z);
  for (int it = 0; it < options_.newton_max; it++) {
    Residual(r);
    report_.residuals.push_back(std::sqrt(Dot(r, r)));
    AssembleTangent();
    r.Neg();
    dz = 0.0;
    const int iterations = SolveLinear(*tangent_, r, dz);
    if (iterations < 0) {
      break;
    }
    report_.linear_iterations.push_back(iterations);
    z += dz;
    zeta_->SetFromTrueDofs(z);
    const real_t size = std::sqrt(
        Dot(dz, dz) / (Dot(z, z) + std::numeric_limits<real_t>::min()));
    report_.corrections.push_back(size);
    if (options_.print_level > 0 && root) {
      mfem::out << "EquilibriumPotential: newton " << it << ", residual "
                << report_.residuals.back() << ", correction " << size
                << ", cg " << iterations << "\n";
    }
    if (size < options_.newton_rel_tol) {
      Residual(r);
      report_.residuals.push_back(std::sqrt(Dot(r, r)));
      report_.converged = true;
      break;
    }
  }
  report_.filled = true;
  for (size_t k = 0; k < regions_.size(); k++) {
    report_.regions.push_back(Examine(static_cast<int>(k)));
    report_.filled = report_.filled && report_.regions.back().Filled();
  }
  if (!report_.filled && !options_.allow_unfilled && root) {
    for (size_t k = 0; k < regions_.size(); k++) {
      const auto& region = report_.regions[k];
      if (!region.Filled()) {
        mfem::out << "EquilibriumPotential: fluid region " << k
                  << " is not filled: its density is zero over "
                  << region.empty_volume << " of its volume "
                  << region.volume << " (mass " << region.mass
                  << "). Start nearer the solution wanted.\n";
      }
    }
  }
  return report_.converged && (report_.filled || options_.allow_unfilled);
}

ProfileRegionReport EquilibriumPotential::Examine(int region) const {
  MFEM_VERIFY(region >= 0 && region < static_cast<int>(regions_.size()),
              "EquilibriumPotential::Examine: no such region.");
  const auto& attributes = regions_[region].attributes;
  const auto* profile = regions_[region].profile;
  auto* mesh = fes_->GetMesh();
  const IntegrationRule& rule = *Rule();
  // mass, volume, empty volume; the least and greatest level.
  real_t sums[3] = {0.0, 0.0, 0.0};
  real_t low = std::numeric_limits<real_t>::infinity(), high = -low;
  for (int e = 0; e < mesh->GetNE(); e++) {
    if (attributes.Find(mesh->GetAttribute(e)) < 0) {
      continue;
    }
    auto* T = mesh->GetElementTransformation(e);
    for (int q = 0; q < rule.GetNPoints(); q++) {
      const IntegrationPoint& ip = rule.IntPoint(q);
      T->SetIntPoint(&ip);
      real_t w = ip.weight * T->Weight();
      if (map_) {
        w *= map_->Jacobian(*T, ip);
      }
      real_t c = zeta_->GetValue(*T, ip);
      if (applied_) {
        c += applied_->Eval(*T, ip);
        T->SetIntPoint(&ip);
      }
      const real_t rho = profile->Density(c);
      sums[0] += w * rho;
      sums[1] += w;
      if (!(rho > 0.0)) {
        sums[2] += w;
      }
      low = std::min(low, c);
      high = std::max(high, c);
    }
  }
#ifdef MFEM_USE_MPI
  if (pfes_) {
    const MPI_Comm comm = pfes_->GetComm();
    MPI_Allreduce(MPI_IN_PLACE, sums, 3, MPITypeMap<real_t>::mpi_type,
                  MPI_SUM, comm);
    MPI_Allreduce(MPI_IN_PLACE, &low, 1, MPITypeMap<real_t>::mpi_type,
                  MPI_MIN, comm);
    MPI_Allreduce(MPI_IN_PLACE, &high, 1, MPITypeMap<real_t>::mpi_type,
                  MPI_MAX, comm);
  }
#endif
  MFEM_VERIFY(sums[1] > 0.0, "EquilibriumPotential: region " << region
                                 << " has no elements.");
  ProfileRegionReport report;
  report.mass = sums[0];
  report.volume = sums[1];
  report.empty_volume = sums[2];
  report.lowest_level = low;
  report.highest_level = high;
  return report;
}

void EquilibriumPotential::VolumeBelow(int region,
                                       const std::vector<real_t>& levels,
                                       real_t width,
                                       std::vector<real_t>& volume) const {
  MFEM_VERIFY(region >= 0 && region < static_cast<int>(regions_.size()),
              "EquilibriumPotential::VolumeBelow: no such region.");
  MFEM_VERIFY(width > 0.0, "EquilibriumPotential::VolumeBelow: a positive "
                           "width.");
  const auto& attributes = regions_[region].attributes;
  auto* mesh = fes_->GetMesh();
  const IntegrationRule& rule = *Rule();
  const int n = static_cast<int>(levels.size());
  for (int i = 0; i + 1 < n; i++) {
    MFEM_VERIFY(levels[i + 1] >= levels[i],
                "EquilibriumPotential::VolumeBelow: the levels in order.");
  }
  // sums: each level's share of the points within the width of it;
  // whole: the weight of the points wholly below each level, kept as
  // differences and summed at the end.
  Vector sums(n), whole(n + 1);
  sums = 0.0;
  whole = 0.0;
  // The step: zero below -1, one above 1, two parabolas between.
  const auto step = [](real_t t) {
    if (t <= -1.0) {
      return real_t(0);
    }
    if (t >= 1.0) {
      return real_t(1);
    }
    return t <= 0.0 ? 0.5 * (1.0 + t) * (1.0 + t)
                    : 1.0 - 0.5 * (1.0 - t) * (1.0 - t);
  };
  for (int e = 0; e < mesh->GetNE(); e++) {
    if (attributes.Find(mesh->GetAttribute(e)) < 0) {
      continue;
    }
    auto* T = mesh->GetElementTransformation(e);
    for (int q = 0; q < rule.GetNPoints(); q++) {
      const IntegrationPoint& ip = rule.IntPoint(q);
      T->SetIntPoint(&ip);
      real_t w = ip.weight * T->Weight();
      if (map_) {
        w *= map_->Jacobian(*T, ip);
      }
      real_t c = zeta_->GetValue(*T, ip);
      if (applied_) {
        c += applied_->Eval(*T, ip);
        T->SetIntPoint(&ip);
      }
      // The levels within the width of the point's, and those above.
      const int first = static_cast<int>(
          std::upper_bound(levels.begin(), levels.end(), c - width) -
          levels.begin());
      const int beyond = static_cast<int>(
          std::lower_bound(levels.begin(), levels.end(), c + width) -
          levels.begin());
      for (int i = first; i < beyond; i++) {
        sums(i) += w * step((levels[i] - c) / width);
      }
      whole(beyond) += w;
    }
  }
#ifdef MFEM_USE_MPI
  if (pfes_) {
    const MPI_Comm comm = pfes_->GetComm();
    MPI_Allreduce(MPI_IN_PLACE, sums.GetData(), n,
                  MPITypeMap<real_t>::mpi_type, MPI_SUM, comm);
    MPI_Allreduce(MPI_IN_PLACE, whole.GetData(), n + 1,
                  MPITypeMap<real_t>::mpi_type, MPI_SUM, comm);
  }
#endif
  volume.resize(n);
  real_t below = 0.0;
  for (int i = 0; i < n; i++) {
    below += whole(i);
    volume[i] = sums(i) + below;
  }
}

real_t EquilibriumPotential::TotalMass() const {
  LevelFieldCoefficient rho(LevelFieldCoefficient::Kind::Density, *zeta_,
                            *rho_solid_, by_attribute_, map_, nullptr, applied_);
  return Integral(rho);
}

std::unique_ptr<Coefficient> EquilibriumPotential::DensityCoefficient() const {
  return std::make_unique<LevelFieldCoefficient>(
      LevelFieldCoefficient::Kind::Density, *zeta_, *rho_solid_,
      by_attribute_, map_, nullptr, applied_);
}

std::unique_ptr<Coefficient> EquilibriumPotential::DensityDerivativeCoefficient()
    const {
  return std::make_unique<LevelFieldCoefficient>(
      LevelFieldCoefficient::Kind::DensityDerivative, *zeta_, *rho_solid_,
      by_attribute_, map_, nullptr, applied_);
}

FixedMassReport SolveAtFixedMass(EquilibriumPotential& potential,
                                 const std::vector<ShiftedProfile*>& profiles,
                                 const Vector& masses, real_t rel_tol,
                                 int max_solves) {
  const int n = static_cast<int>(profiles.size());
  MFEM_VERIFY(masses.Size() == n,
              "SolveAtFixedMass: one mass for each region's profile.");
  FixedMassReport report;
  report.shifts.SetSize(n);
  report.mass_errors.SetSize(n);

  // F(a) = M(a) / M - 1 at the shifts a; false when the solve failed.
  Vector F(n), ranges(n);
  auto evaluate = [&](const Vector& a) {
    for (int k = 0; k < n; k++) {
      profiles[k]->SetShift(a(k));
    }
    report.solves++;
    if (!potential.Solve()) {
      return false;
    }
    const auto& regions = potential.Report().regions;
    MFEM_VERIFY(static_cast<int>(regions.size()) == n,
                "SolveAtFixedMass: one profile for each region of the "
                "potential.");
    for (int k = 0; k < n; k++) {
      F(k) = regions[k].mass / masses(k) - 1.0;
      ranges(k) = regions[k].highest_level - regions[k].lowest_level;
    }
    return true;
  };
  auto finish = [&](const Vector& a, bool converged) {
    report.shifts = a;
    report.mass_errors = F;
    report.converged = converged;
    return report;
  };

  Vector a(n);
  for (int k = 0; k < n; k++) {
    a(k) = profiles[k]->Shift();
  }
  if (!evaluate(a)) {
    return finish(a, false);
  }
  if (F.Normlinf() <= rel_tol) {
    return finish(a, true);
  }

  // The Jacobian by a probe of each shift, a thousandth of the range of
  // the region's levels.
  DenseMatrix B(n);
  {
    const Vector F0(F), ranges0(ranges);
    for (int k = 0; k < n; k++) {
      Vector probe(a);
      const real_t step = 1e-3 * ranges0(k);
      probe(k) += step;
      if (!evaluate(probe)) {
        return finish(a, false);
      }
      for (int i = 0; i < n; i++) {
        B(i, k) = (F(i) - F0(i)) / step;
      }
    }
    F = F0;
  }

  Vector step(n), F_old(n), y(n), Bs(n);
  while (report.solves < max_solves) {
    DenseMatrix copy(B);
    DenseMatrixInverse inverse(copy);
    inverse.Mult(F, step);
    step.Neg();
    F_old = F;
    Vector trial(a);
    trial += step;
    if (!evaluate(trial)) {
      return finish(a, false);
    }
    a = trial;
    if (F.Normlinf() <= rel_tol) {
      return finish(a, true);
    }
    // Broyden: B += (y - B s) s^T / (s . s).
    y = F;
    y -= F_old;
    B.Mult(step, Bs);
    y -= Bs;
    const real_t ss = step * step;
    for (int i = 0; i < n; i++) {
      for (int j = 0; j < n; j++) {
        B(i, j) += y(i) * step(j) / ss;
      }
    }
  }
  return finish(a, false);
}

FixedInventoryReport SolveAtFixedInventory(
    EquilibriumPotential& potential,
    const std::vector<InventoryProfile*>& profiles,
    const FixedInventoryOptions& options) {
  const int n = static_cast<int>(profiles.size());
  MFEM_VERIFY(options.intervals >= 8,
              "SolveAtFixedInventory: at least eight intervals.");
  FixedInventoryReport report;
  report.mass_errors.SetSize(n);
  report.mass_errors = 0.0;
  report.volume_ratios.SetSize(n);
  report.volume_ratios = 1.0;

  // The map G: from a potential, the profiles in level that its levels
  // and the inventories give, and the potential of those profiles. Each
  // region's table runs from one interval below its lowest level to one
  // above its highest, with the hypsometry smoothed over an interval, so
  // that the table's ends are the empty region and the whole of it.
  std::vector<real_t> levels(options.intervals + 1), volume;
  auto work = detail::MakeGridFunction(
      const_cast<FiniteElementSpace*>(potential.Potential().FESpace()));
  auto apply = [&](const Vector& x, Vector& g) {
    work->SetFromTrueDofs(x);
    potential.SetStart(*work);
    for (int k = 0; k < n; k++) {
      const ProfileRegionReport region = potential.Examine(k);
      const real_t width = (region.highest_level - region.lowest_level) /
                           (options.intervals - 2);
      MFEM_VERIFY(width > 0.0, "SolveAtFixedInventory: region "
                                   << k << " has one level; give a start "
                                           "that is not a constant.");
      for (int i = 0; i <= options.intervals; i++) {
        levels[i] = region.lowest_level + (i - 1) * width;
      }
      potential.VolumeBelow(k, levels, width, volume);
      // The inventory's own volume at the top, whatever the mesh's:
      // the region's volumes are scaled to it, and by how much is
      // reported.
      const real_t scale = profiles[k]->Volume() / volume.back();
      report.volume_ratios(k) = scale;
      for (auto& v : volume) {
        v *= scale;
      }
      profiles[k]->SetLevels(levels, volume);
    }
    report.iterations++;
    if (!potential.Solve()) {
      return false;
    }
    potential.Potential().GetTrueDofs(g);
    const auto& regions = potential.Report().regions;
    for (int k = 0; k < n; k++) {
      report.mass_errors(k) = regions[k].mass / profiles[k]->Mass() - 1.0;
    }
    return true;
  };

  // The fixed point of G by Anderson's mixing: the plain iteration
  // converges linearly and slowly (a factor of 0.8 on the canned disc:
  // with the profile frozen in level, a solve resists the shift of the
  // region's levels that the next profile then allows).
  detail::AndersonMixer mixer(
      options.anderson_depth,
      [&](const Vector& a, const Vector& b) { return potential.Dot(a, b); });
  Vector x, g, f;
  potential.Potential().GetTrueDofs(x);
  for (int it = 0; it < options.max_iterations; it++) {
    if (!apply(x, g)) {
      return report;
    }
    f = g;
    f -= x;
    report.changes.push_back(std::sqrt(potential.Dot(f, f)) /
                             std::sqrt(potential.Dot(g, g)));
    if (report.changes.back() <= options.rel_tol) {
      report.converged = true;
      return report;
    }
    mixer.Next(x, g);
  }
  return report;
}

StratifiedRegion MakeStratifiedRegion(const ProfileRegion& region,
                                      real_t lowest_level,
                                      real_t highest_level, int index) {
  MFEM_VERIFY(highest_level > lowest_level,
              "A stratified fluid region: region " << index << " is empty.");
  const FluidEquationOfState* eos = region.equation_of_state;
  if (eos) {
    MFEM_VERIFY(
        eos->LowestLabel() <= lowest_level &&
            eos->HighestLabel() >= highest_level,
        "A stratified fluid region: region "
            << index << "'s equation of state has labels from "
            << eos->LowestLabel() << " to " << eos->HighestLabel()
            << ", and the reference state levels from " << lowest_level
            << " to " << highest_level << ".");
  }
  const real_t lowest = eos ? eos->LowestLabel() : lowest_level;
  const real_t highest = eos ? eos->HighestLabel() : highest_level;

  std::vector<real_t> breaks;
  for (const real_t c : region.breaks) {
    if (c > lowest && c < highest) {
      breaks.push_back(c);
    }
  }
  const real_t tolerance = region.neutral_tolerance;
  if (region.survey_bins > 0) {
    // The survey: each bin of the levels neutral (0), stratified (1) or
    // unstable (-1) by the excess at its middle; a break where the kind
    // changes, by bisection of the excess between the two middles. (An
    // unstable interval becomes a layer of its own, which is refused
    // below with its levels named.)
    const int bins = region.survey_bins;
    const real_t width = (highest - lowest) / bins;
    auto kind = [&](real_t c) {
      const real_t excess = region.profile->BullenExcess(c);
      return excess > tolerance ? 1 : excess < -tolerance ? -1 : 0;
    };
    int last = kind(lowest + 0.5 * width);
    for (int b = 1; b < bins; b++) {
      const real_t middle = lowest + (b + 0.5) * width;
      const int here = kind(middle);
      if (here != last) {
        real_t lo = middle - width, hi = middle;
        for (int it = 0; it < 60; it++) {
          const real_t mid = 0.5 * (lo + hi);
          (kind(mid) == last ? lo : hi) = mid;
        }
        // One that a given break already marks is that break.
        const real_t found = 0.5 * (lo + hi);
        bool given = false;
        for (const real_t c : region.breaks) {
          given = given || std::abs(c - found) < 0.25 * width;
        }
        if (!given) {
          breaks.push_back(found);
        }
        last = here;
      }
    }
  }
  std::sort(breaks.begin(), breaks.end());
  std::vector<real_t> ends{lowest};
  ends.insert(ends.end(), breaks.begin(), breaks.end());
  ends.push_back(highest);
  std::vector<BernoulliLayer> layers;
  for (size_t j = 0; j + 1 < ends.size(); j++) {
    MFEM_VERIFY(ends[j + 1] > ends[j], "A stratified fluid region: region "
                                           << index << " has a break twice.");
    const int samples = 16;
    real_t excess = 0.0;
    for (int i = 0; i < samples; i++) {
      excess += region.profile->BullenExcess(
                    ends[j] + (ends[j + 1] - ends[j]) * (i + 0.5) / samples) /
                samples;
    }
    MFEM_VERIFY(excess >= -region.neutral_tolerance,
                "A stratified fluid region: region "
                    << index << " is unstably stratified between the levels "
                    << ends[j] << " and " << ends[j + 1]
                    << " (the mean excess of its Bullen parameter over one "
                    << "is " << excess << "): make the model stable, or "
                    << "neutral there, before it is given (planetmodel's "
                    << "Model.stabilised does so, keeping the layer's "
                    << "mass).");
    const bool neutral = excess <= region.neutral_tolerance;
    MFEM_VERIFY(neutral || region.degree > 0,
                "A stratified fluid region: region "
                    << index << " is stratified between the levels " << ends[j]
                    << " and " << ends[j + 1] << " (excess " << excess
                    << "): give it a degree above zero.");
    layers.push_back({ends[j], ends[j + 1], neutral ? 0 : region.degree});
  }
  StratifiedRegion made;
  if (!eos) {
    made.equation_of_state = std::make_unique<HomotheticEquationOfState>(
        *region.profile, lowest, highest, 400,
        region.continuation_high_pressure, region.continuation_low_pressure,
        breaks);
    eos = made.equation_of_state.get();
  }
  made.basis = std::make_unique<LayeredBernoulliBasis>(layers);
  made.profile = std::make_unique<StratifiedProfile>(*eos, *made.basis);
  return made;
}

}  // namespace Calidore
