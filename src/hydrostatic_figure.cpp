#include "Calidore/hydrostatic_figure.hpp"

#include <algorithm>
#include <cmath>

#include "Calidore/detail/anderson.hpp"

namespace Calidore {

using namespace mfem;

RadialHarmonicMapping::RadialHarmonicMapping(int dim,
                                             std::vector<real_t> boundaries,
                                             real_t r_outer, int max_degree,
                                             std::vector<int> harmonics,
                                             int radial_degree)
    : Diffeomorphism(dim),
      dim_(dim),
      boundaries_(std::move(boundaries)),
      r_outer_(r_outer),
      basis_(dim, max_degree),
      active_(std::move(harmonics)),
      degree_(radial_degree) {
  MFEM_VERIFY(boundaries_.size() >= 2 && boundaries_.front() == 0.0,
              "RadialHarmonicMapping: the boundaries start at the centre.");
  for (size_t l = 0; l + 1 < boundaries_.size(); l++) {
    MFEM_VERIFY(boundaries_[l + 1] > boundaries_[l],
                "RadialHarmonicMapping: the boundaries must increase.");
  }
  MFEM_VERIFY(r_outer_ > boundaries_.back(),
              "RadialHarmonicMapping: the outer radius is beyond the body.");
  MFEM_VERIFY(degree_ >= 2, "RadialHarmonicMapping: a radial degree of two "
                            "at least.");
  if (active_.empty()) {
    for (int i = 0; i < basis_.Size(); i++) {
      active_.push_back(i);
    }
  }
  active_.push_back(0);
  std::sort(active_.begin(), active_.end());
  active_.erase(std::unique(active_.begin(), active_.end()), active_.end());
  MFEM_VERIFY(active_.back() < basis_.Size(),
              "RadialHarmonicMapping: a harmonic beyond the degree given.");

  // Chebyshev points of the second kind on each layer, the ends shared.
  // On the innermost layer they are the outer half of the points of twice
  // the degree, which crowd towards the layer's top and not towards the
  // centre: there the shape is small and the level's harmonic parts,
  // which fall as a power of the radius, are found less well than
  // anywhere else, and a node close to the centre takes its move from
  // the ratio of two small numbers.
  const int layers = Layers();
  for (int l = 0; l < layers; l++) {
    const real_t lo = boundaries_[l], hi = boundaries_[l + 1];
    for (int k = 0; k < degree_; k++) {
      nodes_.push_back(l == 0 ? hi * std::sin(0.5 * M_PI * k / degree_)
                              : lo + 0.5 * (hi - lo) *
                                         (1.0 - std::cos(M_PI * k / degree_)));
    }
  }
  nodes_.push_back(boundaries_.back());
  // The barycentric weights of each layer's nodes, scaled to its span.
  weights_.resize(layers * (degree_ + 1));
  for (int l = 0; l < layers; l++) {
    const real_t span = boundaries_[l + 1] - boundaries_[l];
    for (int k = 0; k <= degree_; k++) {
      real_t product = 1.0;
      for (int m = 0; m <= degree_; m++) {
        if (m != k) {
          product *= (nodes_[l * degree_ + k] - nodes_[l * degree_ + m]) / span;
        }
      }
      weights_[l * (degree_ + 1) + k] = 1.0 / product;
    }
  }
  c_.SetSize(static_cast<int>(nodes_.size()), static_cast<int>(active_.size()));
  c_ = 0.0;
}

void RadialHarmonicMapping::SetLayerOfAttribute(
    const Array<int>& layer_of_attribute) {
  layer_of_attribute_ = layer_of_attribute;
}

int RadialHarmonicMapping::LayerOf(real_t r) const {
  const int layers = Layers();
  for (int l = 0; l < layers; l++) {
    if (r <= boundaries_[l + 1]) {
      return l;
    }
  }
  return layers - 1;
}

int RadialHarmonicMapping::LayerOf(ElementTransformation& T, real_t r) const {
  if (layer_of_attribute_.Size() > 0 && T.Attribute >= 1 &&
      T.Attribute <= layer_of_attribute_.Size()) {
    return layer_of_attribute_[T.Attribute - 1];
  }
  return r > boundaries_.back() ? -1 : LayerOf(r);
}

int RadialHarmonicMapping::RadialBasis(real_t r, int layer, Vector& values,
                                       Vector* derivatives) const {
  const int first = layer * degree_, n = degree_ + 1;
  const real_t span = boundaries_[layer + 1] - boundaries_[layer];
  const real_t* weights = &weights_[layer * n];
  values.SetSize(n);
  if (derivatives) {
    derivatives->SetSize(n);
  }
  // At a node: the differentiation matrix's row.
  for (int j = 0; j < n; j++) {
    const real_t xj = nodes_[first + j];
    if (std::abs(r - xj) < 1e-13 * span) {
      values = 0.0;
      values(j) = 1.0;
      if (derivatives) {
        real_t sum = 0.0;
        for (int k = 0; k < n; k++) {
          if (k != j) {
            (*derivatives)(k) =
                (weights[k] / weights[j]) / (xj - nodes_[first + k]);
            sum += (*derivatives)(k);
          }
        }
        (*derivatives)(j) = -sum;
      }
      return first;
    }
  }
  real_t D = 0.0, D2 = 0.0;
  for (int k = 0; k < n; k++) {
    const real_t d = r - nodes_[first + k];
    values(k) = weights[k] / d;
    D += values(k);
    D2 += values(k) / d;
  }
  for (int k = 0; k < n; k++) {
    const real_t d = r - nodes_[first + k];
    values(k) /= D;
    if (derivatives) {
      (*derivatives)(k) = values(k) * (D2 / D - 1.0 / d);
    }
  }
  return first;
}

void RadialHarmonicMapping::NodalDerivative(const Vector& values,
                                            Vector& d) const {
  const int total = static_cast<int>(nodes_.size()), n = degree_ + 1;
  MFEM_VERIFY(values.Size() == total,
              "RadialHarmonicMapping::NodalDerivative: a value at each node.");
  d.SetSize(total);
  d = 0.0;
  Vector count(total), basis, slopes;
  count = 0.0;
  for (int l = 0; l < Layers(); l++) {
    const int first = l * degree_;
    for (int j = 0; j < n; j++) {
      RadialBasis(nodes_[first + j], l, basis, &slopes);
      real_t sum = 0.0;
      for (int k = 0; k < n; k++) {
        sum += slopes(k) * values(first + k);
      }
      d(first + j) += sum;
      count(first + j) += 1.0;
    }
  }
  for (int j = 0; j < total; j++) {
    d(j) /= count(j);
  }
}

void RadialHarmonicMapping::At(const Vector& x, int layer, real_t& h,
                               real_t* dh, Vector* tangential) const {
  const real_t r = x.Norml2(), R = boundaries_.back();
  const int na = static_cast<int>(active_.size());
  const bool with_gradient = tangential != nullptr;
  if (with_gradient) {
    basis_.EvalWithGradient(x, Y_, gradY_);
    tangential->SetSize(dim_);
    *tangential = 0.0;
  } else {
    basis_.Eval(x, Y_);
  }
  h = 0.0;
  if (dh) {
    *dh = 0.0;
  }
  if (layer < 0 || r > R) {
    // The buffer: the shape at the surface, tapered linearly.
    if (r >= r_outer_) {
      return;
    }
    const real_t t = (r_outer_ - r) / (r_outer_ - R);
    const int last = static_cast<int>(nodes_.size()) - 1;
    real_t surface = 0.0;
    for (int a = 0; a < na; a++) {
      const real_t ca = c_(last, a);
      surface += ca * Y_(active_[a]);
      if (with_gradient) {
        for (int d = 0; d < dim_; d++) {
          (*tangential)(d) += t * ca * gradY_(d, active_[a]) / r;
        }
      }
    }
    h = t * surface;
    if (dh) {
      *dh = -surface / (r_outer_ - R);
    }
    return;
  }
  const int first = RadialBasis(r, layer, radial_, &radial_d_);
  // Near the centre a coefficient over the radius is its slope there.
  const bool centre = r < 1e-10 * R;
  for (int a = 0; a < na; a++) {
    real_t ca = 0.0, da = 0.0;
    for (int k = 0; k <= degree_; k++) {
      ca += radial_(k) * c_(first + k, a);
      da += radial_d_(k) * c_(first + k, a);
    }
    h += ca * Y_(active_[a]);
    if (dh) {
      *dh += da * Y_(active_[a]);
    }
    if (with_gradient) {
      const real_t over_r = centre ? da : ca / r;
      for (int d = 0; d < dim_; d++) {
        (*tangential)(d) += over_r * gradY_(d, active_[a]);
      }
    }
  }
}

real_t RadialHarmonicMapping::Shift(real_t r, const Vector& direction) const {
  at_ = direction;
  at_ *= r / direction.Norml2();
  real_t h = 0.0;
  At(at_, r > boundaries_.back() ? -1 : LayerOf(r), h, nullptr, nullptr);
  return h;
}

void RadialHarmonicMapping::Eval(Vector& V, ElementTransformation& T,
                                 const IntegrationPoint& ip) {
  T.Transform(ip, x_);
  const real_t r = x_.Norml2();
  V = x_;
  if (r == 0.0 || r >= r_outer_) {
    return;
  }
  real_t h = 0.0;
  At(x_, LayerOf(T, r), h, nullptr, nullptr);
  V *= 1.0 + h / r;
}

void RadialHarmonicMapping::EvalGradient(DenseMatrix& F,
                                         ElementTransformation& T,
                                         const IntegrationPoint& ip) {
  T.Transform(ip, x_);
  const real_t r = x_.Norml2(), R = boundaries_.back();
  F.SetSize(dim_);
  F = 0.0;
  for (int d = 0; d < dim_; d++) {
    F(d, d) = 1.0;
  }
  if (r >= r_outer_) {
    return;
  }
  real_t h = 0.0, dh = 0.0;
  Vector tangential;
  if (r < 1e-10 * R) {
    // At the centre the mapping is homogeneous of degree one and its
    // gradient a function of the direction: taken a little way off.
    Vector off(dim_);
    off = 0.0;
    off(dim_ - 1) = 1e-10 * R;
    if (r > 0.0) {
      off = x_;
      off *= 1e-10 * R / r;
    }
    At(off, LayerOf(T, 0.0), h, &dh, &tangential);
    const real_t rr = off.Norml2();
    for (int a = 0; a < dim_; a++) {
      for (int b = 0; b < dim_; b++) {
        const real_t na = off(a) / rr, nb = off(b) / rr;
        F(a, b) += na * (dh * nb + tangential(b)) +
                   dh * ((a == b ? 1.0 : 0.0) - na * nb);
      }
    }
    return;
  }
  At(x_, LayerOf(T, r), h, &dh, &tangential);
  for (int a = 0; a < dim_; a++) {
    for (int b = 0; b < dim_; b++) {
      const real_t na = x_(a) / r, nb = x_(b) / r;
      F(a, b) += na * (dh * nb + tangential(b)) +
                 (h / r) * ((a == b ? 1.0 : 0.0) - na * nb);
    }
  }
}

HydrostaticFigure::HydrostaticFigure(FiniteElementSpace& fes,
                                     Coefficient& rho0,
                                     std::vector<real_t> boundaries,
                                     const Array<int>& layer_of_attribute,
                                     real_t r_outer, real_t G,
                                     HydrostaticFigureOptions options)
    : fes_(&fes),
      rho0_(&rho0),
      layer_of_attribute_(layer_of_attribute),
      G_(G),
      options_(std::move(options)),
      dim_(fes.GetMesh()->SpaceDimension()) {
  map_ = std::make_unique<RadialHarmonicMapping>(
      dim_, std::move(boundaries), r_outer, options_.max_degree,
      options_.harmonics, options_.radial_degree);
  map_->SetLayerOfAttribute(layer_of_attribute_);
  jacobian_ = std::make_unique<JacobianCoefficient>(*map_);
  rho_mesh_ = std::make_unique<ProductCoefficient>(*jacobian_, *rho0_);

  // A rule on the unit sphere (circle) that integrates the harmonics'
  // products well beyond the degree in use: weights that sum to one.
  const auto& active = map_->Active();
  const int na = static_cast<int>(active.size());
  std::vector<Vector> points;
  std::vector<real_t> weights;
  if (dim_ == 2) {
    const int n = 4 * options_.max_degree + 16;
    for (int i = 0; i < n; i++) {
      const real_t angle = 2.0 * M_PI * (i + 0.5) / n;
      Vector p(2);
      p(0) = std::cos(angle);
      p(1) = std::sin(angle);
      points.push_back(p);
      weights.push_back(1.0 / n);
    }
  } else {
    const int n = 2 * options_.max_degree + 8;
    const IntegrationRule& gauss = IntRules.Get(Geometry::SEGMENT, 2 * n - 1);
    const int n_phi = 2 * n;
    for (int i = 0; i < gauss.GetNPoints(); i++) {
      const real_t mu = 2.0 * gauss.IntPoint(i).x - 1.0;
      const real_t s = std::sqrt(std::max(real_t(0), 1.0 - mu * mu));
      for (int j = 0; j < n_phi; j++) {
        const real_t phi = 2.0 * M_PI * (j + 0.5) / n_phi;
        Vector p(3);
        p(0) = s * std::cos(phi);
        p(1) = s * std::sin(phi);
        p(2) = mu;
        points.push_back(p);
        weights.push_back(gauss.IntPoint(i).weight / n_phi);
      }
    }
  }
  const int np = static_cast<int>(points.size());
  directions_.SetSize(np, dim_);
  sphere_Y_.SetSize(np, na);
  sphere_weights_.SetSize(np);
  Vector Y;
  for (int p = 0; p < np; p++) {
    for (int d = 0; d < dim_; d++) {
      directions_(p, d) = points[p](d);
    }
    sphere_weights_(p) = weights[p];
    map_->Harmonics().Eval(points[p], Y);
    for (int a = 0; a < na; a++) {
      sphere_Y_(p, a) = Y(active[a]);
    }
  }
  AssembleMass();
}

HydrostaticFigure::~HydrostaticFigure() = default;

void HydrostaticFigure::SetAppliedPotential(
    std::function<real_t(const Vector&)> psi) {
  psi_ = std::move(psi);
}

const GridFunction& HydrostaticFigure::Potential() const {
  MFEM_VERIFY(potential_, "HydrostaticFigure::Potential: Solve() first.");
  return potential_->Potential();
}

real_t HydrostaticFigure::Level(real_t r) const {
  MFEM_VERIFY(levels_.Size() > 0, "HydrostaticFigure::Level: Solve() first.");
  Vector basis;
  const int first = map_->RadialBasis(r, map_->LayerOf(r), basis);
  real_t level = 0.0;
  for (int k = 0; k < basis.Size(); k++) {
    level += basis(k) * levels_(first + k);
  }
  return level;
}

TabulatedProfile HydrostaticFigure::Profile(
    int layer, const std::function<real_t(real_t)>& density, int table) const {
  MFEM_VERIFY(layer >= 0 && layer < map_->Layers(),
              "HydrostaticFigure::Profile: no such layer.");
  const int q = map_->RadialDegree();
  const real_t lo = map_->Nodes()[layer * q], hi = map_->Nodes()[(layer + 1) * q];
  std::vector<real_t> levels(table + 1), densities(table + 1);
  Vector basis;
  for (int i = 0; i <= table; i++) {
    const real_t r = i == table
                         ? hi
                         : std::sqrt(lo * lo + (hi * hi - lo * lo) * i / table);
    const int first = map_->RadialBasis(r, layer, basis);
    levels[i] = 0.0;
    for (int k = 0; k < basis.Size(); k++) {
      levels[i] += basis(k) * levels_(first + k);
    }
    densities[i] = density(r);
  }
  return TabulatedProfile(std::move(levels), std::move(densities));
}

namespace {

// The rule of the projections: the fields are polynomials of the
// elements' order and the basis is smooth.
const IntegrationRule& ProjectionRule(const FiniteElementSpace& fes,
                                      Geometry::Type geometry) {
  return IntRules.Get(geometry, 2 * fes.GetMaxElementOrder() + 4);
}

}  // namespace

// The mass matrix of the projection's basis, the layer's radial Lagrange
// polynomials times the harmonics, over the body in the reference: once.
void HydrostaticFigure::AssembleMass() {
  const auto& active = map_->Active();
  const int na = static_cast<int>(active.size());
  const int nodes = static_cast<int>(map_->Nodes().size());
  const int n = nodes * na, q = map_->RadialDegree();
  mass_.SetSize(n);
  mass_ = 0.0;
  Mesh* mesh = fes_->GetMesh();
  Vector x, radial, Y, phi((q + 1) * na);
  for (int e = 0; e < mesh->GetNE(); e++) {
    auto* T = mesh->GetElementTransformation(e);
    const int layer = map_->LayerOf(*T, 0.0);
    if (layer < 0) {
      continue;
    }
    const IntegrationRule& rule =
        ProjectionRule(*fes_, T->GetGeometryType());
    for (int p = 0; p < rule.GetNPoints(); p++) {
      const IntegrationPoint& ip = rule.IntPoint(p);
      T->SetIntPoint(&ip);
      const real_t w = ip.weight * T->Weight();
      T->Transform(ip, x);
      const int first = map_->RadialBasis(x.Norml2(), layer, radial);
      map_->Harmonics().Eval(x, Y);
      for (int k = 0; k <= q; k++) {
        for (int a = 0; a < na; a++) {
          phi(k * na + a) = radial(k) * Y(active[a]);
        }
      }
      const int offset = first * na, size = (q + 1) * na;
      for (int i = 0; i < size; i++) {
        const real_t wi = w * phi(i);
        for (int j = 0; j < size; j++) {
          mass_(offset + i, offset + j) += wi * phi(j);
        }
      }
    }
  }
#ifdef MFEM_USE_MPI
  if (auto* pfes = dynamic_cast<ParFiniteElementSpace*>(fes_)) {
    MPI_Allreduce(MPI_IN_PLACE, mass_.Data(), n * n,
                  MPITypeMap<real_t>::mpi_type, MPI_SUM, pfes->GetComm());
  }
#endif
  mass_inverse_ = std::make_unique<DenseMatrixInverse>(mass_);
}

// The gravity of the reference at the radial nodes: of the mass within
// each sphere, the density's radial profile being its projection on the
// radial basis (the density itself when it is a polynomial of the basis's
// degree on each layer), with the mean radial derivative of the applied
// potential.
void HydrostaticFigure::ReferenceGravity() {
  const auto& active = map_->Active();
  const auto& nodes = map_->Nodes();
  const int na = static_cast<int>(active.size());
  const int n_nodes = static_cast<int>(nodes.size()), q = map_->RadialDegree();
  Vector b(n_nodes * na), parts(n_nodes * na);
  b = 0.0;
  Mesh* mesh = fes_->GetMesh();
  Vector x, radial, Y;
  for (int e = 0; e < mesh->GetNE(); e++) {
    auto* T = mesh->GetElementTransformation(e);
    const int layer = map_->LayerOf(*T, 0.0);
    if (layer < 0) {
      continue;
    }
    const IntegrationRule& rule =
        ProjectionRule(*fes_, T->GetGeometryType());
    for (int p = 0; p < rule.GetNPoints(); p++) {
      const IntegrationPoint& ip = rule.IntPoint(p);
      T->SetIntPoint(&ip);
      const real_t w = ip.weight * T->Weight() * rho0_->Eval(*T, ip);
      T->SetIntPoint(&ip);
      T->Transform(ip, x);
      const int first = map_->RadialBasis(x.Norml2(), layer, radial);
      map_->Harmonics().Eval(x, Y);
      for (int k = 0; k <= q; k++) {
        for (int a = 0; a < na; a++) {
          b((first + k) * na + a) += w * radial(k) * Y(active[a]);
        }
      }
    }
  }
#ifdef MFEM_USE_MPI
  if (auto* pfes = dynamic_cast<ParFiniteElementSpace*>(fes_)) {
    MPI_Allreduce(MPI_IN_PLACE, b.GetData(), b.Size(),
                  MPITypeMap<real_t>::mpi_type, MPI_SUM, pfes->GetComm());
  }
#endif
  mass_inverse_->Mult(b, parts);
  Vector density(n_nodes);
  for (int j = 0; j < n_nodes; j++) {
    density(j) = parts(j * na) * sphere_Y_(0, 0);
  }

  // The mass within each node's sphere: Gauss's rule on each interval
  // between nodes, of the profile's interpolant on its layer.
  const real_t sphere = dim_ == 2 ? 2.0 * M_PI : 4.0 * M_PI;
  const IntegrationRule& gauss =
      IntRules.Get(Geometry::SEGMENT, 2 * q + dim_ + 2);
  gravity_.SetSize(n_nodes);
  gravity_ = 0.0;
  real_t mass = 0.0;
  for (int l = 0; l < map_->Layers(); l++) {
    for (int k = 0; k < q; k++) {
      const real_t lo = nodes[l * q + k], hi = nodes[l * q + k + 1];
      for (int p = 0; p < gauss.GetNPoints(); p++) {
        const real_t r = lo + (hi - lo) * gauss.IntPoint(p).x;
        const int first = map_->RadialBasis(r, l, radial);
        real_t rho = 0.0;
        for (int i = 0; i <= q; i++) {
          rho += radial(i) * density(first + i);
        }
        mass += (hi - lo) * gauss.IntPoint(p).weight * sphere *
                std::pow(r, dim_ - 1) * rho;
      }
      // Gauss's law: 4 pi G m over the sphere's area.
      gravity_(l * q + k + 1) =
          4.0 * M_PI * G_ * mass / (sphere * std::pow(hi, dim_ - 1));
    }
  }
  if (psi_) {
    const real_t step = 1e-4 * map_->BodyRadius();
    Vector at(dim_);
    for (int j = 1; j < n_nodes; j++) {
      real_t slope = 0.0;
      for (int p = 0; p < sphere_weights_.Size(); p++) {
        real_t value[2];
        for (int side = 0; side < 2; side++) {
          const real_t r = nodes[j] + (side == 0 ? -step : step);
          for (int d = 0; d < dim_; d++) {
            at(d) = r * directions_(p, d);
          }
          value[side] = psi_(at);
        }
        slope += sphere_weights_(p) * (value[1] - value[0]) / (2.0 * step);
      }
      gravity_(j) += slope;
    }
  }
}

void HydrostaticFigure::SolvePotential() {
  // The mapped Laplacian changes with the shape: a new problem each
  // time, from the last potential.
  std::unique_ptr<GridFunction> last;
  if (potential_) {
    last = std::make_unique<GridFunction>(potential_->Potential());
  }
  potential_ = std::make_unique<EquilibriumPotential>(
      *fes_, *rho_mesh_, std::vector<ProfileRegion>{}, G_,
      options_.dtn_degree, map_.get());
  if (last) {
    potential_->SetStart(*last);
  } else {
    ConstantCoefficient zero(0.0);
    potential_->SetStart(zero);
  }
  const bool solved = potential_->Solve();
  MFEM_VERIFY(solved, "HydrostaticFigure: the potential's solve failed.");
}

// Each sphere's volume restored by the part of the shape that is
// constant on it: the mean over the sphere of (r + h)^d is r^d.
void HydrostaticFigure::RestoreVolumes() {
  DenseMatrix& c = map_->Coefficients();
  const auto& nodes = map_->Nodes();
  const int na = c.Width(), np = sphere_weights_.Size();
  for (int a = 0; a < na; a++) {
    c(0, a) = 0.0;
  }
  Vector rest(np);
  for (size_t j = 1; j < nodes.size(); j++) {
    const real_t r = nodes[j];
    for (int p = 0; p < np; p++) {
      rest(p) = 0.0;
      for (int a = 1; a < na; a++) {
        rest(p) += c(static_cast<int>(j), a) * sphere_Y_(p, a);
      }
    }
    const real_t target = std::pow(r, dim_);
    real_t c0 = c(static_cast<int>(j), 0);
    for (int it = 0; it < 30; it++) {
      real_t f = -target, df = 0.0;
      for (int p = 0; p < np; p++) {
        const real_t s = r + rest(p) + c0 * sphere_Y_(p, 0);
        f += sphere_weights_(p) * std::pow(s, dim_);
        df += sphere_weights_(p) * dim_ * std::pow(s, dim_ - 1) *
              sphere_Y_(p, 0);
      }
      const real_t step = f / df;
      c0 -= step;
      if (std::abs(step) < 1e-15 * r) {
        break;
      }
    }
    c(static_cast<int>(j), 0) = c0;
  }
}

void HydrostaticFigure::Sweep(const Vector& shape, Vector& matched,
                              real_t& misfit) {
  DenseMatrix& c = map_->Coefficients();
  const auto& active = map_->Active();
  const auto& nodes = map_->Nodes();
  const int na = c.Width(), n_nodes = c.Height(), q = map_->RadialDegree();
  for (int j = 0; j < n_nodes; j++) {
    for (int a = 0; a < na; a++) {
      c(j, a) = shape(j * na + a);
    }
  }
  RestoreVolumes();
  SolvePotential();

  // The geopotential's harmonic parts on the reference spheres, by
  // projection over the body.
  Vector b(n_nodes * na), parts(n_nodes * na);
  b = 0.0;
  Mesh* mesh = fes_->GetMesh();
  const GridFunction& zeta = potential_->Potential();
  Vector x, image, radial, Y;
  for (int e = 0; e < mesh->GetNE(); e++) {
    auto* T = mesh->GetElementTransformation(e);
    const int layer = map_->LayerOf(*T, 0.0);
    if (layer < 0) {
      continue;
    }
    const IntegrationRule& rule =
        ProjectionRule(*fes_, T->GetGeometryType());
    for (int p = 0; p < rule.GetNPoints(); p++) {
      const IntegrationPoint& ip = rule.IntPoint(p);
      T->SetIntPoint(&ip);
      const real_t w = ip.weight * T->Weight();
      real_t U = zeta.GetValue(*T, ip);
      if (psi_) {
        T->SetIntPoint(&ip);
        map_->Eval(image, *T, ip);
        U += psi_(image);
      }
      T->SetIntPoint(&ip);
      T->Transform(ip, x);
      const int first = map_->RadialBasis(x.Norml2(), layer, radial);
      map_->Harmonics().Eval(x, Y);
      for (int k = 0; k <= q; k++) {
        for (int a = 0; a < na; a++) {
          b((first + k) * na + a) += w * U * radial(k) * Y(active[a]);
        }
      }
    }
  }
#ifdef MFEM_USE_MPI
  if (auto* pfes = dynamic_cast<ParFiniteElementSpace*>(fes_)) {
    MPI_Allreduce(MPI_IN_PLACE, b.GetData(), b.Size(),
                  MPITypeMap<real_t>::mpi_type, MPI_SUM, pfes->GetComm());
  }
#endif
  mass_inverse_->Mult(b, parts);

  // The level of each sphere.
  levels_.SetSize(n_nodes);
  for (int j = 0; j < n_nodes; j++) {
    levels_(j) = parts(j * na) * sphere_Y_(0, 0);
  }
  const Vector& gravity = gravity_;

  // Each point along the radius to its sphere's mean level.
  const real_t R = map_->BodyRadius();
  const auto uniform = [&](int layer) {
    return layer < static_cast<int>(options_.uniform_layers.size()) &&
           options_.uniform_layers[layer] != 0;
  };
  misfit = 0.0;
  for (int j = 1; j < n_nodes; j++) {
    // A node inside a uniform layer is not matched.
    if (j % q != 0 && uniform(j / q)) {
      continue;
    }
    MFEM_VERIFY(gravity(j) > 0.0,
                "HydrostaticFigure: no gravity outwards at radius "
                    << nodes[j]
                    << " (the applied potential's exceeds the body's).");
    for (int a = 1; a < na; a++) {
      const real_t move = -parts(j * na + a) / gravity(j);
      misfit = std::max(misfit, std::abs(move) / R);
      c(j, a) += move;
    }
  }
  // Inside a uniform layer: the blend of its boundaries' shapes.
  for (int l = 0; l < map_->Layers(); l++) {
    if (!uniform(l)) {
      continue;
    }
    const int lo = l * q, hi = (l + 1) * q;
    for (int j = lo + 1; j < hi; j++) {
      const real_t t = (nodes[j] - nodes[lo]) / (nodes[hi] - nodes[lo]);
      for (int a = 1; a < na; a++) {
        c(j, a) = (1.0 - t) * c(lo, a) + t * c(hi, a);
      }
    }
  }
  RestoreVolumes();
  matched.SetSize(n_nodes * na);
  for (int j = 0; j < n_nodes; j++) {
    for (int a = 0; a < na; a++) {
      matched(j * na + a) = c(j, a);
    }
  }
}

bool HydrostaticFigure::Solve() {
  report_ = HydrostaticFigureReport();
  const DenseMatrix& c = map_->Coefficients();
  const int na = c.Width(), n_nodes = c.Height();
  const real_t R = map_->BodyRadius();
  bool root = true;
#ifdef MFEM_USE_MPI
  if (auto* pfes = dynamic_cast<ParFiniteElementSpace*>(fes_)) {
    root = pfes->GetMyRank() == 0;
  }
#endif
  Vector x(n_nodes * na), g, f;
  for (int j = 0; j < n_nodes; j++) {
    for (int a = 0; a < na; a++) {
      x(j * na + a) = c(j, a);
    }
  }
  ReferenceGravity();
  detail::AndersonMixer mixer(options_.anderson_depth);
  for (int it = 0; it < options_.max_iterations; it++) {
    real_t misfit = 0.0;
    Sweep(x, g, misfit);
    f = g;
    f -= x;
    report_.iterations++;
    report_.misfits.push_back(misfit);
    report_.changes.push_back(f.Normlinf() / R);
    if (options_.print_level > 0 && root) {
      mfem::out << "HydrostaticFigure: iteration " << it << ", level misfit "
                << misfit << ", change " << report_.changes.back() << "\n";
    }
    if (report_.changes.back() <= options_.rel_tol) {
      // The shape held is the matched one; the potential is that of the
      // shape before the last, negligible, move.
      report_.converged = true;
      return true;
    }
    mixer.Next(x, g);
  }
  return false;
}

}  // namespace Calidore
