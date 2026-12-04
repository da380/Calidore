#include "Calidore/equilibrium_stress.hpp"

#include <algorithm>
#include <cmath>

#include "Calidore/bilininteg.hpp"
#include "Calidore/detail/fem_factory.hpp"
#include "Calidore/elastic_tensor.hpp"
#include "Calidore/fluid_forms.hpp"
#include "Calidore/lininteg.hpp"

namespace Calidore {

using namespace mfem;

namespace {

// A linear form on true dofs.
void ToTrue(FiniteElementSpace& fes, const Vector& on_dofs, Vector& on_true) {
  on_true.SetSize(fes.GetTrueVSize());
  if (const Operator* P = fes.GetProlongationMatrix()) {
    P->MultTranspose(on_dofs, on_true);
  } else {
    on_true = on_dofs;
  }
}

// A field of the ball on a SubMesh of it.
void ToSubMesh(const GridFunction& on_ball, GridFunction& on_sub) {
#ifdef MFEM_USE_MPI
  if (auto* src = dynamic_cast<const ParGridFunction*>(&on_ball)) {
    ParSubMesh::Transfer(*src, static_cast<ParGridFunction&>(on_sub));
    return;
  }
#endif
  SubMesh::Transfer(on_ball, on_sub);
}

// Minus the pressure of a profile as a field (or minus one), or its
// density, at the level: the potential with an applied one added.
class LevelCoefficient : public Coefficient {
 public:
  LevelCoefficient(const PressureProfile* profile, const GridFunction& zeta,
                   Coefficient* applied, bool density = false,
                   Diffeomorphism* map = nullptr)
      : profile_(profile), zeta_(&zeta), applied_(applied), density_(density),
        map_(map) {}
  real_t Eval(ElementTransformation& T, const IntegrationPoint& ip) override {
    if (!profile_) {
      return -1.0;
    }
    real_t c = zeta_->GetValue(T, ip);
    if (applied_) {
      c += applied_->Eval(T, ip);
      T.SetIntPoint(&ip);
    }
    if (!density_) {
      return -profile_->Pressure(c);
    }
    // The density per unit volume of the mesh.
    return profile_->Density(c) * (map_ ? map_->Jacobian(T, ip) : 1.0);
  }

 private:
  const PressureProfile* profile_;
  const GridFunction* zeta_;
  Coefficient* applied_;
  bool density_;
  Diffeomorphism* map_;
};

// J (S o xi) F^{-T} of a stress given at the image of the mesh's point:
// what pairs with the gradient on the mesh.
class PiolaCoefficient : public MatrixCoefficient {
 public:
  PiolaCoefficient(MatrixCoefficient& S, Diffeomorphism& map)
      : MatrixCoefficient(S.GetHeight()), S_(&S), map_(&map) {}
  void Eval(DenseMatrix& K, ElementTransformation& T,
            const IntegrationPoint& ip) override {
    S_->Eval(value_, T, ip);
    T.SetIntPoint(&ip);
    map_->EvalGradient(F_, T, ip);
    const int dim = F_.Height();
    Fi_.SetSize(dim);
    CalcInverse(F_, Fi_);
    K.SetSize(dim);
    MultABt(value_, Fi_, K);
    K *= F_.Det();
  }

 private:
  MatrixCoefficient* S_;
  Diffeomorphism* map_;
  DenseMatrix value_, F_, Fi_;
};

// -q 1 + 2 mu e(v) at a point, or with the deviator of e(v). With a
// mapping the strain rate is the mapped body's, sym(grad v F^{-1}), and
// the value is the pull-back J F^{-1} T F^{-T}.
void StokesStress(const GridFunction& v, const GridFunction& q,
                  Coefficient* weight, bool deviatoric, Diffeomorphism* map,
                  ElementTransformation& T, const IntegrationPoint& ip,
                  DenseMatrix& grad, DenseMatrix& stress) {
  T.SetIntPoint(&ip);
  v.GetVectorGradient(T, grad);
  const real_t two_mu = 2.0 * (weight ? weight->Eval(T, ip) : 0.5);
  const real_t pressure = q.GetValue(T, ip);
  const int dim = grad.Height();
  DenseMatrix F, Fi;
  if (map) {
    T.SetIntPoint(&ip);
    map->EvalGradient(F, T, ip);
    Fi.SetSize(dim);
    CalcInverse(F, Fi);
    DenseMatrix physical(dim);
    Mult(grad, Fi, physical);
    grad = physical;
  }
  // In the deviatoric form the strain rate's trace is no part of the
  // stress.
  const real_t trace = deviatoric ? two_mu * grad.Trace() / dim : 0.0;
  stress.SetSize(dim);
  for (int i = 0; i < dim; i++) {
    for (int k = 0; k < dim; k++) {
      stress(i, k) = two_mu * 0.5 * (grad(i, k) + grad(k, i)) -
                     (i == k ? pressure + trace : 0.0);
    }
  }
  if (map) {
    DenseMatrix half(dim);
    Mult(Fi, stress, half);
    MultABt(half, Fi, stress);
    stress *= F.Det();
  }
}

// The stress of a pair of Stokes fields, as a coefficient.
class StokesStressCoefficient : public MatrixCoefficient {
 public:
  StokesStressCoefficient(const GridFunction& v, const GridFunction& q,
                          Coefficient* weight, bool deviatoric,
                          Diffeomorphism* map)
      : MatrixCoefficient(v.FESpace()->GetMesh()->SpaceDimension()),
        v_(&v), q_(&q), weight_(weight), deviatoric_(deviatoric), map_(map) {}
  void Eval(DenseMatrix& K, ElementTransformation& T,
            const IntegrationPoint& ip) override {
    StokesStress(*v_, *q_, weight_, deviatoric_, map_, T, ip, grad_, K);
  }

 private:
  const GridFunction* v_;
  const GridFunction* q_;
  Coefficient* weight_;
  bool deviatoric_;
  Diffeomorphism* map_;
  DenseMatrix grad_;
};

}  // namespace

void MaxwellStressCoefficient::Eval(DenseMatrix& M, ElementTransformation& T,
                                    const IntegrationPoint& ip) {
  T.SetIntPoint(&ip);
  zeta_->GetGradient(T, g_);
  if (map_) {
    g0_ = g_;
    T.SetIntPoint(&ip);
    map_->EvalGradient(F_, T, ip);
    Fi_.SetSize(F_.Height());
    CalcInverse(F_, Fi_);
    Fi_.MultTranspose(g0_, g_);
  }
  const int dim = g_.Size();
  const real_t scale = 1.0 / (8.0 * M_PI * G_), g2 = g_ * g_;
  M.SetSize(dim);
  for (int i = 0; i < dim; i++) {
    for (int k = 0; k < dim; k++) {
      M(i, k) = scale * ((i == k ? g2 : 0.0) - 2.0 * g_(i) * g_(k));
    }
  }
}

ReferenceLoad AssembleReferenceLoad(FiniteElementSpace& fes_u,
                                    FiniteElementSpace& fes_complement,
                                    const Operator& continuation,
                                    const GridFunction& potential, real_t G,
                                    const std::vector<ProfileRegion>& fluids,
                                    const IntegrationRule* rule,
                                    const AppliedPotential* applied,
                                    Diffeomorphism* map) {
  MFEM_VERIFY(!applied || (applied->value && applied->gradient &&
                           applied->solid_density),
              "AssembleReferenceLoad: an applied potential needs its value, "
              "its gradient and the solid's density.");
  Coefficient* psi = applied ? applied->value : nullptr;
  MFEM_VERIFY(continuation.Height() == fes_complement.GetTrueVSize() &&
                  continuation.Width() == fes_u.GetTrueVSize(),
              "AssembleReferenceLoad: the continuation must map the "
              "solid's true dofs to the complement's.");
  Mesh* body = fes_u.GetMesh();
  Mesh* complement = fes_complement.GetMesh();
  auto* zeta_fec =
      const_cast<FiniteElementCollection*>(potential.FESpace()->FEColl());
  if (!rule) {
    MFEM_VERIFY(body->GetNE() == 0 || complement->GetNE() == 0 ||
                    body->GetElementBaseGeometry(0) ==
                        complement->GetElementBaseGeometry(0),
                "AssembleReferenceLoad: one element geometry.");
    Mesh* any = body->GetNE() > 0 ? body : complement;
    if (any->GetNE() > 0) {
      rule = &IntRules.Get(any->GetElementBaseGeometry(0),
                           2 * fes_u.GetMaxElementOrder() + 2);
    }
  }

  // The potential on the two meshes.
  auto fes_zb = detail::MakeFESpace(fes_u, zeta_fec);
  auto fes_zc = detail::MakeFESpace(fes_complement, zeta_fec);
  auto zeta_b = detail::MakeGridFunction(fes_zb.get());
  auto zeta_c = detail::MakeGridFunction(fes_zc.get());
  ToSubMesh(potential, *zeta_b);
  ToSubMesh(potential, *zeta_c);

  ReferenceLoad result;
  Vector on_true, folded(fes_u.GetTrueVSize());

  // The gravitational stress over the solid and, through the
  // continuation, over the rest; the fluids' pressure over their
  // elements.
  MaxwellStressCoefficient maxwell_b(*zeta_b, G, map),
      maxwell_c(*zeta_c, G, map);
  // What pairs with the gradient on the mesh: the stress itself, or with
  // a mapping its pull-back.
  std::vector<std::unique_ptr<PiolaCoefficient>> pulled;
  auto on_mesh = [&](MatrixCoefficient& S) -> MatrixCoefficient& {
    if (!map) {
      return S;
    }
    pulled.push_back(std::make_unique<PiolaCoefficient>(S, *map));
    return *pulled.back();
  };
  auto on_body = detail::MakeLinearForm(&fes_u);
  on_body->AddDomainIntegrator(
      new DomainLFDeformationGradientIntegrator(on_mesh(maxwell_b), rule));
  // The applied potential's force on the solid.
  std::unique_ptr<ScalarVectorProductCoefficient> solid_force;
  if (applied) {
    solid_force = std::make_unique<ScalarVectorProductCoefficient>(
        *applied->solid_density, *applied->gradient);
    auto* integrator = new VectorDomainLFIntegrator(*solid_force);
    if (rule) {
      integrator->SetIntRule(rule);
    }
    on_body->AddDomainIntegrator(integrator);
  }
  on_body->Assemble();
  ToTrue(fes_u, *on_body, result.load);

  const int dim = complement->SpaceDimension();
  const int num_attributes =
      complement->attributes.Size() ? complement->attributes.Max() : 0;
  std::vector<Array<int>> markers(fluids.size());
  std::vector<std::unique_ptr<LevelCoefficient>> pressures, units, densities;
  std::vector<std::unique_ptr<ScalarVectorProductCoefficient>> forces;
  std::vector<std::unique_ptr<ScalarMatrixProductCoefficient>> stresses,
      unit_stresses;
  IdentityMatrixCoefficient identity(dim);
  auto on_complement = detail::MakeLinearForm(&fes_complement);
  on_complement->AddDomainIntegrator(
      new DomainLFDeformationGradientIntegrator(on_mesh(maxwell_c), rule));
  for (size_t k = 0; k < fluids.size(); k++) {
    MFEM_VERIFY(fluids[k].profile, "AssembleReferenceLoad: a region with "
                                   "no profile.");
    markers[k].SetSize(num_attributes);
    markers[k] = 0;
    for (const int a : fluids[k].attributes) {
      if (a <= num_attributes) {
        markers[k][a - 1] = 1;
      }
    }
    pressures.push_back(std::make_unique<LevelCoefficient>(
        fluids[k].profile, *zeta_c, psi));
    stresses.push_back(std::make_unique<ScalarMatrixProductCoefficient>(
        *pressures.back(), identity));
    on_complement->AddDomainIntegrator(
        new DomainLFDeformationGradientIntegrator(on_mesh(*stresses.back()),
                                                  rule),
        markers[k]);
    // The applied potential's force on the fluid, through the
    // continuation.
    if (applied) {
      densities.push_back(std::make_unique<LevelCoefficient>(
          fluids[k].profile, *zeta_c, psi, true, map));
      forces.push_back(std::make_unique<ScalarVectorProductCoefficient>(
          *densities.back(), *applied->gradient));
      auto* integrator = new VectorDomainLFIntegrator(*forces.back());
      if (rule) {
        integrator->SetIntRule(rule);
      }
      on_complement->AddDomainIntegrator(integrator, markers[k]);
    }
  }
  on_complement->Assemble();
  ToTrue(fes_complement, *on_complement, on_true);
  continuation.MultTranspose(on_true, folded);
  result.load += folded;

  for (size_t k = 0; k < fluids.size(); k++) {
    units.push_back(
        std::make_unique<LevelCoefficient>(nullptr, *zeta_c, nullptr));
    unit_stresses.push_back(std::make_unique<ScalarMatrixProductCoefficient>(
        *units.back(), identity));
    auto unit = detail::MakeLinearForm(&fes_complement);
    unit->AddDomainIntegrator(
        new DomainLFDeformationGradientIntegrator(
            on_mesh(*unit_stresses.back()), rule),
        markers[k]);
    unit->Assemble();
    ToTrue(fes_complement, *unit, on_true);
    result.unit_pressure.emplace_back(fes_u.GetTrueVSize());
    continuation.MultTranspose(on_true, result.unit_pressure.back());
  }
  return result;
}

ReferenceEquilibriumStress::ReferenceEquilibriumStress(
    FiniteElementSpace& fes_u, FiniteElementSpace& fes_p,
    const ReferenceLoad& load, const Vector* data, Coefficient* weight,
    bool deviatoric, const std::vector<Array<int>>* components,
    const RigidBalanceOptions& balance, Diffeomorphism* map)
    : MatrixCoefficient(fes_u.GetMesh()->SpaceDimension()),
      fes_u_(&fes_u),
      weight_(weight),
      deviatoric_(deviatoric),
      map_(map) {
  const int regions = static_cast<int>(load.unit_pressure.size());
  MFEM_VERIFY(!data || data->Size() == regions,
              "ReferenceEquilibriumStress: one datum for each region.");
  const int dim = fes_u.GetMesh()->SpaceDimension();
  solver_ = std::make_unique<StokesSaddleSolver>(
      fes_u, fes_p, weight, map, nullptr, nullptr, deviatoric, components);

  // The net force and torque on each component in the discrete
  // reference.
  const int modes = dim == 2 ? 3 : 6;
  const int parts = components ? static_cast<int>(components->size()) : 1;
  rigid_load_.SetSize(modes * parts);
  imbalance_.SetSize(parts);
  imbalance_ = 0.0;
  {
    Mesh* mesh = fes_u.GetMesh();
    Array<int> vdofs;
    for (int c = 0; c < parts; c++) {
      std::vector<char> mine(fes_u.GetVSize(), components ? 0 : 1);
      if (components) {
        for (int e = 0; e < mesh->GetNE(); e++) {
          if ((*components)[c].Find(mesh->GetAttribute(e)) >= 0) {
            fes_u.GetElementVDofs(e, vdofs);
            for (const int v : vdofs) {
              mine[v >= 0 ? v : -1 - v] = 1;
            }
          }
        }
      }
      // The load on the component's degrees of freedom.
      Vector part(load.load);
      {
        auto ones = detail::MakeGridFunction(&fes_u);
        for (int v = 0; v < ones->Size(); v++) {
          (*ones)(v) = mine[v] ? 1.0 : 0.0;
        }
        Vector mask;
        ones->GetTrueDofs(mask);
        for (int i = 0; i < part.Size(); i++) {
          part(i) *= mask(i);
        }
      }
      const real_t part_norm = std::sqrt(Dot(part, part));
      for (int m = 0; m < modes; m++) {
        auto field = detail::MakeGridFunction(&fes_u);
        ProjectRigidMode(*field, m, map);
        for (int v = 0; v < field->Size(); v++) {
          if (!mine[v]) {
            (*field)(v) = 0.0;
          }
        }
        Vector on_true;
        field->GetTrueDofs(on_true);
        rigid_load_(c * modes + m) = Dot(load.load, on_true);
        const real_t scale = part_norm * std::sqrt(Dot(on_true, on_true));
        if (scale > 0.0) {
          imbalance_(c) = std::max(
              imbalance_(c), std::abs(rigid_load_(c * modes + m)) / scale);
        }
      }
    }
  }
  bool root = true;
#ifdef MFEM_USE_MPI
  if (auto* pfes = dynamic_cast<ParFiniteElementSpace*>(&fes_u)) {
    root = pfes->GetMyRank() == 0;
  }
#endif
  for (int c = 0; c < parts; c++) {
    MFEM_VERIFY(imbalance_(c) <= balance.refuse,
                "ReferenceEquilibriumStress: component "
                    << c << " is out of balance by " << imbalance_(c)
                    << " of its load, above the " << balance.refuse
                    << " allowed. A component in a fluid is in balance "
                       "only where it floats.");
    if (imbalance_(c) > balance.warn && root) {
      mfem::out << "ReferenceEquilibriumStress: component " << c
                << " is out of balance by " << imbalance_(c)
                << " of its load (RigidImbalance()). The stress returned "
                   "balances the load less its net force and torque on "
                   "that component.\n";
    }
  }

  // The flows of the load and of unit pressure on each wall.
  auto solve = [&](const Vector& F, std::unique_ptr<GridFunction>& v,
                   std::unique_ptr<GridFunction>& q, Vector& v_true) {
    v = detail::MakeGridFunction(&fes_u);
    q = detail::MakeGridFunction(&fes_p);
    solver_->Solve(F, *v, *q);
    v->GetTrueDofs(v_true);
  };
  std::unique_ptr<GridFunction> v0, q0;
  std::vector<std::unique_ptr<GridFunction>> vk(regions), qk(regions);
  Vector v0_true;
  std::vector<Vector> vk_true(regions);
  solve(load.load, v0, q0, v0_true);
  for (int k = 0; k < regions; k++) {
    solve(load.unit_pressure[k], vk[k], qk[k], vk_true[k]);
  }

  // J = J_0 + g . c + c . H c / 2, with the flux out of region k
  // dJ/dc_k = -L_k[v]: H_kj = -L_k[v_j], g_k = -L_k[v_0].
  hessian_.SetSize(regions);
  Vector gradient(regions);
  for (int k = 0; k < regions; k++) {
    gradient(k) = -Dot(load.unit_pressure[k], v0_true);
    for (int j = 0; j < regions; j++) {
      hessian_(k, j) = -Dot(load.unit_pressure[k], vk_true[j]);
    }
  }
  optimal_.SetSize(regions);
  if (regions > 0) {
    DenseMatrix H(hessian_);
    H.Symmetrize();
    DenseMatrixInverse inverse(H);
    Vector minus(gradient);
    minus.Neg();
    inverse.Mult(minus, optimal_);
  }
  data_ = data ? *data : optimal_;

  v_ = std::move(v0);
  q_ = std::move(q0);
  for (int k = 0; k < regions; k++) {
    v_->Add(data_(k), *vk[k]);
    q_->Add(data_(k), *qk[k]);
  }
  unit_v_ = std::move(vk);
  unit_q_ = std::move(qk);
  fluxes_.SetSize(regions);
  hessian_.Mult(data_, fluxes_);
  fluxes_ += gradient;

  // J = int mu |e(v)|^2 at the data in use, by quadrature of the flow
  // itself: the quadratic in the data loses it to cancellation near the
  // minimum, where it is the discretisation's alone. The minimum is then
  // that less the quadratic of the departure from the optimal data.
  {
    ConstantCoefficient no_lambda(0.0), half(0.5);
    Coefficient& mu = weight ? *weight : half;
    ProductCoefficient minus_trace(-2.0 / dim, mu);
    Coefficient& lambda =
        deviatoric ? static_cast<Coefficient&>(minus_trace) : no_lambda;
    IsotropicElasticTensorCoefficient tensor(dim, lambda, mu);
    auto form = detail::MakeBilinearForm(&fes_u);
    if (map) {
      form->AddDomainIntegrator(new ElasticTensorIntegrator(tensor, *map));
    } else {
      form->AddDomainIntegrator(new ElasticityIntegrator(lambda, mu));
    }
    form->Assemble();
    Vector Av(v_->Size());
    form->Mult(*v_, Av);
    real_t vAv = *v_ * Av;
#ifdef MFEM_USE_MPI
    if (auto* pfes = dynamic_cast<ParFiniteElementSpace*>(&fes_u)) {
      MPI_Allreduce(MPI_IN_PLACE, &vAv, 1, MPITypeMap<real_t>::mpi_type,
                    MPI_SUM, pfes->GetComm());
    }
#endif
    norm_ = 0.5 * vAv;
  }
  optimal_norm_ = norm_;
  if (regions > 0) {
    Vector departure(data_), Hd(regions);
    departure -= optimal_;
    hessian_.Mult(departure, Hd);
    optimal_norm_ -= 0.5 * (departure * Hd);
  }
}

ReferenceEquilibriumStress::~ReferenceEquilibriumStress() = default;

real_t ReferenceEquilibriumStress::Dot(const Vector& a, const Vector& b) const {
#ifdef MFEM_USE_MPI
  if (auto* pfes = dynamic_cast<ParFiniteElementSpace*>(fes_u_)) {
    return InnerProduct(pfes->GetComm(), a, b);
  }
#endif
  return a * b;
}

void ReferenceEquilibriumStress::Eval(DenseMatrix& T0,
                                      ElementTransformation& T,
                                      const IntegrationPoint& ip) {
  StokesStress(*v_, *q_, weight_, deviatoric_, map_, T, ip, grad_, T0);
}

std::unique_ptr<MatrixCoefficient>
ReferenceEquilibriumStress::UnitPressureStress(int k) const {
  MFEM_VERIFY(k >= 0 && k < static_cast<int>(unit_v_.size()),
              "ReferenceEquilibriumStress::UnitPressureStress: no such "
              "region.");
  return std::make_unique<StokesStressCoefficient>(
      *unit_v_[k], *unit_q_[k], weight_, deviatoric_, map_);
}

SelfEquilibratedStress::SelfEquilibratedStress(FiniteElementSpace& fes_u,
                                               FiniteElementSpace& fes_p,
                                               MatrixCoefficient& S,
                                               const IntegrationRule* rule,
                                               const StokesSaddleSolver* solver,
                                               Coefficient* weight,
                                               bool deviatoric)
    : MatrixCoefficient(fes_u.GetMesh()->SpaceDimension()),
      S_(&S),
      weight_(weight),
      deviatoric_(deviatoric) {
  if (!solver) {
    own_solver_ = std::make_unique<StokesSaddleSolver>(
        fes_u, fes_p, weight, nullptr, nullptr, nullptr, deviatoric);
    solver = own_solver_.get();
  }
  Mesh* mesh = fes_u.GetMesh();
  if (!rule && mesh->GetNE() > 0) {
    rule = &IntRules.Get(mesh->GetElementBaseGeometry(0),
                         2 * fes_u.GetMaxElementOrder() + 2);
  }
  // The load that T_S must balance: int T_S : grad w + L[w] = 0 with
  // L[w] = -int S : grad w.
  auto form = detail::MakeLinearForm(&fes_u);
  form->AddDomainIntegrator(new DomainLFDeformationGradientIntegrator(S, rule));
  form->Assemble();
  Vector load;
  ToTrue(fes_u, *form, load);
  load.Neg();
  v_ = detail::MakeGridFunction(&fes_u);
  q_ = detail::MakeGridFunction(&fes_p);
  solver->Solve(load, *v_, *q_);
}

SelfEquilibratedStress::~SelfEquilibratedStress() = default;

void SelfEquilibratedStress::Eval(DenseMatrix& T0, ElementTransformation& T,
                                  const IntegrationPoint& ip) {
  StokesStress(*v_, *q_, weight_, deviatoric_, nullptr, T, ip, grad_, part_);
  T.SetIntPoint(&ip);
  S_->Eval(T0, T, ip);
  T0 -= part_;
}

}  // namespace Calidore
