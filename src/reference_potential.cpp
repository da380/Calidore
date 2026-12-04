#include "Calidore/reference_potential.hpp"

#include <cmath>
#include <limits>

#include "Calidore/bilininteg.hpp"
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
class ReferencePotential::Projected : public Solver {
 public:
  Projected(const Operator& A, const Vector& column, const Vector& row,
            real_t length, const ReferencePotential& owner)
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
  const ReferencePotential& owner_;
  mutable Vector z_;
};

ReferencePotential::ReferencePotential(FiniteElementSpace& fes,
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
  MFEM_VERIFY(fes.GetVDim() == 1, "ReferencePotential: a scalar space.");
  MFEM_VERIFY(mesh->MeshGenerator() == 1 || mesh->MeshGenerator() == 2,
              "ReferencePotential: a mesh of one element geometry.");
  const int num_attributes = mesh->attributes.Max();
  by_attribute_.assign(num_attributes, nullptr);
  fluid_marker_.SetSize(num_attributes);
  fluid_marker_ = 0;
  for (const auto& region : regions_) {
    MFEM_VERIFY(region.profile, "ReferencePotential: a region with no "
                                "profile.");
    for (const int a : region.attributes) {
      MFEM_VERIFY(a >= 1 && a <= num_attributes,
                  "ReferencePotential: no attribute " << a << ".");
      MFEM_VERIFY(!by_attribute_[a - 1], "ReferencePotential: attribute "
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

  // The preconditioner of every linear solve: the Laplace form with a
  // little mass, which is definite where the tangent's own (negative)
  // mass term is not.
  eps_ = std::make_unique<ConstantCoefficient>(0.01);
  ks_ = detail::MakeBilinearForm(&fes);
  ks_->AddDomainIntegrator(new DiffusionIntegrator());
  ks_->AddDomainIntegrator(new MassIntegrator(*eps_));
  ks_->Assemble();
  ks_->FormSystemMatrix(empty, Ks_);
  prec_ = detail::MakePreconditioner(Ks_);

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

ReferencePotential::~ReferencePotential() = default;

bool ReferencePotential::Root() const {
#ifdef MFEM_USE_MPI
  if (pfes_) {
    return pfes_->GetMyRank() == 0;
  }
#endif
  return true;
}

real_t ReferencePotential::Dot(const Vector& a, const Vector& b) const {
#ifdef MFEM_USE_MPI
  if (pfes_) {
    return InnerProduct(pfes_->GetComm(), a, b);
  }
#endif
  return a * b;
}

const IntegrationRule* ReferencePotential::Rule() const {
  const bool simplex = fes_->GetMesh()->MeshGenerator() == 1;
  const auto geometry =
      dim_ == 2 ? (simplex ? Geometry::TRIANGLE : Geometry::SQUARE)
                : (simplex ? Geometry::TETRAHEDRON : Geometry::CUBE);
  return &IntRules.Get(geometry,
                       2 * fes_->GetMaxElementOrder() + quadrature_excess_);
}

BilinearFormIntegrator* ReferencePotential::NewDiffusion() const {
  if (map_) {
    return new TransformedDiffusionIntegrator(*map_, Rule());
  }
  return new DiffusionIntegrator(Rule());
}

void ReferencePotential::ToTrue(const Vector& on_dofs, Vector& on_true) const {
  on_true.SetSize(fes_->GetTrueVSize());
  if (const auto* P = fes_->GetProlongationMatrix()) {
    P->MultTranspose(on_dofs, on_true);
  } else {
    on_true = on_dofs;
  }
}

void ReferencePotential::Load(Coefficient& c, Vector& on_true) const {
  auto l = detail::MakeLinearForm(fes_);
  auto* integrator = new DomainLFIntegrator(c);
  integrator->SetIntRule(Rule());
  l->AddDomainIntegrator(integrator);
  l->Assemble();
  ToTrue(*l, on_true);
}

real_t ReferencePotential::Integral(Coefficient& c) const {
  Vector l;
  Load(c, l);
  return Dot(l, ones_);
}

void ReferencePotential::FixBoundaryMean() {
  if (dim_ != 2) {
    return;
  }
  Vector z(fes_->GetTrueVSize());
  zeta_->GetTrueDofs(z);
  z.Add(options_.boundary_mean - Dot(outer_, z) / outer_length_, ones_);
  zeta_->SetFromTrueDofs(z);
}

void ReferencePotential::SetAppliedPotential(Coefficient& psi) {
  MFEM_VERIFY(!map_, "ReferencePotential::SetAppliedPotential: not with a "
                     "mapping.");
  applied_ = &psi;
}

void ReferencePotential::SetStart(const GridFunction& potential) {
  MFEM_VERIFY(potential.Size() == zeta_->Size(),
              "ReferencePotential::SetStart: a field of the problem's "
              "space.");
  static_cast<Vector&>(*zeta_) = potential;
  started_ = true;
}

void ReferencePotential::SetStart(Coefficient& potential) {
  zeta_->ProjectCoefficient(potential);
  started_ = true;
}

void ReferencePotential::SetStartFromDensities(const Vector& fluid_density) {
  MFEM_VERIFY(fluid_density.Size() == static_cast<int>(regions_.size()),
              "ReferencePotential::SetStartFromDensities: one density for "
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
  MFEM_VERIFY(iterations >= 0, "ReferencePotential::SetStartFromDensities: "
                               "the linear solve did not converge.");
  zeta_->SetFromTrueDofs(z);
  FixBoundaryMean();
  started_ = true;
}

real_t ReferencePotential::Energy() const {
  Vector z(fes_->GetTrueVSize()), kz(z.Size());
  zeta_->GetTrueDofs(z);
  laplace_->Mult(z, kz);
  LevelFieldCoefficient e(LevelFieldCoefficient::Kind::EnergyDensity, *zeta_,
                          *rho_solid_, by_attribute_, map_, nullptr, applied_);
  return 0.5 * Dot(z, kz) + four_pi_G_ * Integral(e);
}

void ReferencePotential::Residual(Vector& r, bool compatible) const {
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

void ReferencePotential::AssembleTangent() {
  drho_ = std::make_unique<LevelFieldCoefficient>(
      LevelFieldCoefficient::Kind::DensityDerivative, *zeta_, *rho_solid_,
      by_attribute_, map_, nullptr, applied_);
  scaled_ = std::make_unique<ProductCoefficient>(four_pi_G_, *drho_);
  j_ = detail::MakeBilinearForm(fes_);
  j_->AddDomainIntegrator(NewDiffusion());
  auto* mass = new MassIntegrator(*scaled_);
  mass->SetIntRule(Rule());
  j_->AddDomainIntegrator(mass, fluid_marker_);
  j_->Assemble();
  Array<int> empty;
  j_->FormSystemMatrix(empty, J_);
  tangent_ = std::make_unique<SumOperator>(J_.Ptr(), 1.0, dtn_op_, 1.0, false,
                                           false);
}

void ReferencePotential::TangentMult(const Vector& x, Vector& y) {
  AssembleTangent();
  y.SetSize(x.Size());
  tangent_->Mult(x, y);
}

int ReferencePotential::SolveLinear(const Operator& A, const Vector& b,
                                    Vector& x) const {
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

bool ReferencePotential::Solve() {
  MFEM_VERIFY(started_,
              "ReferencePotential::Solve: no start. The problem can have "
              "a second solution in which a fluid region is empty, and "
              "Newton's method finds it from a poor start: give one with "
              "SetStart() or SetStartFromDensities().");
  report_ = ReferencePotentialReport();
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
      mfem::out << "ReferencePotential: newton " << it << ", residual "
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
        mfem::out << "ReferencePotential: fluid region " << k
                  << " is not filled: its density is zero over "
                  << region.empty_volume << " of its volume "
                  << region.volume << " (mass " << region.mass
                  << "). Start nearer the solution wanted.\n";
      }
    }
  }
  return report_.converged && (report_.filled || options_.allow_unfilled);
}

ProfileRegionReport ReferencePotential::Examine(int region) const {
  MFEM_VERIFY(region >= 0 && region < static_cast<int>(regions_.size()),
              "ReferencePotential::Examine: no such region.");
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
  MFEM_VERIFY(sums[1] > 0.0, "ReferencePotential: region " << region
                                 << " has no elements.");
  ProfileRegionReport report;
  report.mass = sums[0];
  report.volume = sums[1];
  report.empty_volume = sums[2];
  report.lowest_level = low;
  report.highest_level = high;
  return report;
}

real_t ReferencePotential::TotalMass() const {
  LevelFieldCoefficient rho(LevelFieldCoefficient::Kind::Density, *zeta_,
                            *rho_solid_, by_attribute_, map_, nullptr, applied_);
  return Integral(rho);
}

std::unique_ptr<Coefficient> ReferencePotential::DensityCoefficient() const {
  return std::make_unique<LevelFieldCoefficient>(
      LevelFieldCoefficient::Kind::Density, *zeta_, *rho_solid_,
      by_attribute_, map_, nullptr, applied_);
}

std::unique_ptr<Coefficient> ReferencePotential::DensityDerivativeCoefficient()
    const {
  return std::make_unique<LevelFieldCoefficient>(
      LevelFieldCoefficient::Kind::DensityDerivative, *zeta_, *rho_solid_,
      by_attribute_, map_, nullptr, applied_);
}

}  // namespace Calidore
