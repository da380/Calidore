/**
 * @file mixed_problem.cpp
 * @brief Implementation of LinearQuasiStaticMixedSelfGravitatingProblem.
 */

#include "Calidore/gradient_coupling.hpp"
#include "Calidore/mixed_problem.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <numbers>
#include <random>

#include "Calidore/bilininteg.hpp"
#include "Calidore/centrifugal.hpp"
#include "Calidore/detail/fem_factory.hpp"
#include "Calidore/mesh.hpp"

namespace Calidore {

using namespace mfem;

namespace {
constexpr real_t kPi = std::numbers::pi_v<real_t>;
constexpr real_t kMinInnerRelTol = 1e-13;

// The coupling between true dofs with no matrix: the potential on the
// ball to its shadow on the body, the form there, and back to the
// displacement's true dofs.
class MatrixFreeCoupling : public Operator {
 public:
  MatrixFreeCoupling(FiniteElementSpace& fes_phi,
                     const SubMeshDofInjection& injection,
                     FiniteElementSpace& shadow_phi, FiniteElementSpace& fes_u,
                     Coefficient& rho, const IntegrationRule* ir)
      : Operator(fes_u.GetTrueVSize(), fes_phi.GetTrueVSize()),
        P_phi_(fes_phi.GetProlongationMatrix()),
        P_u_(fes_u.GetProlongationMatrix()),
        injection_(&injection),
        form_(shadow_phi, fes_u, rho, ir),
        phi_(fes_phi.GetVSize()),
        shadow_(shadow_phi.GetVSize()),
        u_(fes_u.GetVSize()) {
    phi_.UseDevice(true);
    shadow_.UseDevice(true);
    u_.UseDevice(true);
  }

  void Mult(const Vector& x, Vector& y) const override {
    const Vector* phi = &x;
    if (P_phi_) {
      P_phi_->Mult(x, phi_);
      phi = &phi_;
    }
    injection_->DeviceMultTranspose(*phi, shadow_);
    if (P_u_) {
      form_.Mult(shadow_, u_);
      P_u_->MultTranspose(u_, y);
    } else {
      form_.Mult(shadow_, y);
    }
  }

  void MultTranspose(const Vector& x, Vector& y) const override {
    const Vector* u = &x;
    if (P_u_) {
      P_u_->Mult(x, u_);
      u = &u_;
    }
    form_.MultTranspose(*u, shadow_);
    if (P_phi_) {
      injection_->DeviceMult(shadow_, phi_);
      P_phi_->MultTranspose(phi_, y);
    } else {
      injection_->DeviceMult(shadow_, y);
    }
  }

 private:
  const Operator* P_phi_;
  const Operator* P_u_;
  const SubMeshDofInjection* injection_;
  GradientCouplingOperator form_;
  mutable Vector phi_, shadow_, u_;
};
}

// ---------------------------------------------------------------------------
// Construction

LinearQuasiStaticMixedSelfGravitatingProblem::
    LinearQuasiStaticMixedSelfGravitatingProblem(
        FiniteElementSpace* fes_u, FiniteElementSpace* fes_phi,
        const Calidore::Rheology& rheology, Coefficient& density,
        real_t gravitational_constant, int dtn_degree,
        Coefficient* background_potential,
        const std::vector<FluidRegion>& fluids,
        const MixedProblemConstruction& construction)
    : LinearQuasiStaticProblemBase(fes_u, rheology),
      dim_(fes_u->GetMesh()->Dimension()),
      fes_phi_(fes_phi),
      rho_(&density),
      G_(gravitational_constant),
      four_pi_G_(4.0 * kPi * gravitational_constant),
      dtn_degree_(dtn_degree),
      one_(1.0),
      inv_four_pi_G_(1.0 / (4.0 * kPi * gravitational_constant)),
      shift_coef_(shift_ / (4.0 * kPi * gravitational_constant)),
      fluids_(fluids),
      K_phi_(Operator::MFEM_SPARSEMAT),
      K_shift_(Operator::MFEM_SPARSEMAT),
      M_fluid_(Operator::MFEM_SPARSEMAT),
      C_(Operator::MFEM_SPARSEMAT) {
  MFEM_VERIFY(G_ > 0.0,
              "LinearQuasiStaticMixedSelfGravitatingProblem: G must be positive.");
  MFEM_VERIFY(
      fes_phi_->GetVDim() == 1,
      "LinearQuasiStaticMixedSelfGravitatingProblem: the potential space must be "
      "scalar.");
  MFEM_VERIFY(
      fes_phi_->GetMesh()->Dimension() == dim_,
      "LinearQuasiStaticMixedSelfGravitatingProblem: mesh dimensions differ.");

#ifdef MFEM_USE_MPI
  pfes_phi_ = dynamic_cast<ParFiniteElementSpace*>(fes_phi_);
  MFEM_VERIFY(
      (pfes_ != nullptr) == (pfes_phi_ != nullptr),
      "LinearQuasiStaticMixedSelfGravitatingProblem: the displacement and potential "
      "spaces must both be serial or both be parallel.");
  if (pfes_phi_) {
    auto* psub = dynamic_cast<ParSubMesh*>(pfes_->GetParMesh());
    MFEM_VERIFY(psub,
                "LinearQuasiStaticMixedSelfGravitatingProblem: the displacement "
                "space must live on a ParSubMesh.");
    MFEM_VERIFY(
        psub->GetParent() == pfes_phi_->GetParMesh(),
        "LinearQuasiStaticMixedSelfGravitatingProblem: the potential space must "
        "live on the parent of the displacement SubMesh.");
    shadow_phi_ = SubMeshDofInjection::MakeShadowSpace(*pfes_phi_, *psub);
    K_phi_.SetType(Operator::Hypre_ParCSR);
    K_shift_.SetType(Operator::Hypre_ParCSR);
    M_fluid_.SetType(Operator::Hypre_ParCSR);
    C_.SetType(Operator::Hypre_ParCSR);
  } else
#endif
  {
    auto* sub = dynamic_cast<SubMesh*>(fes_->GetMesh());
    MFEM_VERIFY(
        sub,
        "LinearQuasiStaticMixedSelfGravitatingProblem: the displacement space "
        "must live on a SubMesh.");
    MFEM_VERIFY(
        sub->GetParent() == fes_phi_->GetMesh(),
        "LinearQuasiStaticMixedSelfGravitatingProblem: the potential space must "
        "live on the parent of the displacement SubMesh.");
    shadow_phi_ = SubMeshDofInjection::MakeShadowSpace(*fes_phi_, *sub);
  }
  injection_ = std::make_unique<SubMeshDofInjection>(*shadow_phi_, *fes_phi_);

  // Fluid regions: markers on the parent's attributes and the SubMesh's
  // boundary attributes.
  for (auto& f : fluids_) {
    MFEM_VERIFY(f.density,
                "LinearQuasiStaticMixedSelfGravitatingProblem: a fluid region "
                "needs a density.");
    MFEM_VERIFY(f.attributes.Size() > 0,
                "LinearQuasiStaticMixedSelfGravitatingProblem: a fluid region needs "
                "parent-mesh attributes.");
    MFEM_VERIFY(
        f.interface_marker.Size() == fes_->GetMesh()->bdr_attributes.Max(),
        "LinearQuasiStaticMixedSelfGravitatingProblem: a fluid region's "
        "interface_marker must be sized to the SubMesh's "
        "bdr_attributes.Max().");
    // The CMB-approximation ladder: a non-Full treatment owns its
    // degradations, so the fields it prescribes must be left at their
    // defaults.
    if (f.treatment == FluidRegion::Treatment::Full) {
      MFEM_VERIFY(f.uniform_density == 0.0,
                  "LinearQuasiStaticMixedSelfGravitatingProblem: "
                  "uniform_density requires Treatment::UniformCore or "
                  "Treatment::Winkler.");
    } else {
      MFEM_VERIFY(!f.density_gradient,
                  "LinearQuasiStaticMixedSelfGravitatingProblem: a non-Full "
                  "treatment prescribes density_gradient; leave it null.");
      MFEM_VERIFY(f.interface_potential_coupling,
                  "LinearQuasiStaticMixedSelfGravitatingProblem: leave "
                  "interface_potential_coupling true; Treatment::Winkler "
                  "drops it itself.");
      treatment_coefs_.push_back(std::make_unique<ConstantCoefficient>(0.0));
      f.density_gradient = treatment_coefs_.back().get();
      if (f.treatment == FluidRegion::Treatment::NoMass) {
        MFEM_VERIFY(f.uniform_density == 0.0,
                    "LinearQuasiStaticMixedSelfGravitatingProblem: "
                    "uniform_density requires Treatment::UniformCore or "
                    "Treatment::Winkler.");
      } else {
        MFEM_VERIFY(!f.interface_density,
                    "LinearQuasiStaticMixedSelfGravitatingProblem: "
                    "Treatment::UniformCore/Winkler prescribe "
                    "interface_density; supply uniform_density instead.");
        MFEM_VERIFY(f.uniform_density > 0.0,
                    "LinearQuasiStaticMixedSelfGravitatingProblem: "
                    "Treatment::UniformCore/Winkler need a positive "
                    "uniform_density.");
        treatment_coefs_.push_back(
            std::make_unique<ConstantCoefficient>(f.uniform_density));
        f.interface_density = treatment_coefs_.back().get();
      }
      f.interface_potential_coupling =
          (f.treatment != FluidRegion::Treatment::Winkler);
    }
    Array<int> marker(fes_phi_->GetMesh()->attributes.Max());
    marker = 0;
    for (int a : f.attributes) {
      MFEM_VERIFY(
          a >= 1 && a <= marker.Size(),
          "LinearQuasiStaticMixedSelfGravitatingProblem: fluid attribute out of "
          "range.");
      marker[a - 1] = 1;
    }
    fluid_markers_.push_back(marker);
  }

  // Potential fields.
  phi0_ = detail::MakeGridFunction(fes_phi_);
  phi0_shadow_ = detail::MakeGridFunction(shadow_phi_.get());
  phi_ = detail::MakeGridFunction(fes_phi_);
  phi_shadow_ = detail::MakeGridFunction(shadow_phi_.get());
  *phi0_ = 0.0;
  *phi0_shadow_ = 0.0;
  *phi_ = 0.0;
  *phi_shadow_ = 0.0;
  grad_phi0_ = std::make_unique<GradientGridFunctionCoefficient>(phi0_.get());
  grad_phi0_shadow_ =
      std::make_unique<GradientGridFunctionCoefficient>(phi0_shadow_.get());
  Phi_true_.SetSize(fes_phi_->GetTrueVSize());
  Phi_true_ = 0.0;

  // The DtN operator on the outer boundary.
#ifdef MFEM_USE_MPI
  if (pfes_phi_) {
    dtn_ = std::make_unique<PoissonDtNOperator>(pfes_phi_->GetComm(),
                                                pfes_phi_, dtn_degree_);
    dtn_->Assemble();
    dtn_rap_ = std::make_unique<RAPOperator>(dtn_->RAP());
    dtn_op_ = dtn_rap_.get();
  } else
#endif
  {
    dtn_ = std::make_unique<PoissonDtNOperator>(fes_phi_, dtn_degree_);
    dtn_->Assemble();
    dtn_op_ = dtn_.get();
  }

  // Data for the 2-D compatibility condition: the constant and the outer
  // boundary functional, on true dofs.
  if (dim_ == 2) {
    auto ones = detail::MakeGridFunction(fes_phi_);
    *ones = 1.0;
    ones->GetTrueDofs(ones_);
    auto marker = ExternalBoundaryMarker(fes_phi_->GetMesh());
    auto l = detail::MakeLinearForm(fes_phi_);
    l->AddBoundaryIntegrator(new BoundaryLFIntegrator(one_), marker);
    l->Assemble();
    ToTrueDofs(*fes_phi_, *l, L_outer_);
    outer_length_ = Dot(L_outer_, ones_);
    MFEM_VERIFY(
        outer_length_ > 0.0,
        "LinearQuasiStaticMixedSelfGravitatingProblem: empty outer boundary.");
  }

  if (construction.matrix_free) {
    Array<Geometry::Type> geoms;
    fes_phi_->GetMesh()->GetGeometries(dim_, geoms);
    MFEM_VERIFY(dim_ == 3 && fluids_.empty() && geoms.Size() == 1,
                "MixedProblemConstruction::matrix_free: a solid body in 3-D "
                "on a mesh of one element geometry.");
    operators_matrix_free_ = true;
    operators_quadrature_excess_ = construction.multigrid.quadrature_excess;
    SetMatrixFree(true, construction.multigrid);
    potential_matrix_free_ = true;
  }

  SetupPotentialOperators();
  phi0_coef_ = background_potential;
  ComputeBackgroundPotential(background_potential);
  SetupFluidMass();
  SetupCoupling();
  SetupGravityIntegrators();
  SetupRigidModes();
  SetupCoupledNullSpace();

  b_phi_ = detail::MakeLinearForm(shadow_phi_.get());
  B_phi_.SetSize(fes_phi_->GetTrueVSize());
  B_phi_ = 0.0;
}

bool LinearQuasiStaticMixedSelfGravitatingProblem::ParallelPotential() const {
#ifdef MFEM_USE_MPI
  return pfes_phi_ != nullptr;
#else
  return false;
#endif
}

void LinearQuasiStaticMixedSelfGravitatingProblem::ToTrueDofs(
    const FiniteElementSpace& fes, const Vector& L, Vector& T) const {
  const Operator* P = fes.GetProlongationMatrix();
  if (P) {
    T.SetSize(P->Width());
    P->MultTranspose(L, T);
  } else {
    T = L;
  }
}

void LinearQuasiStaticMixedSelfGravitatingProblem::SetupPotentialOperators() {
  Array<int> empty;

  // K = (grad phi, grad psi) on the ball; A_phiphi = (K + DtN) / (4 pi G).
  k_phi_form_ = detail::MakeBilinearForm(fes_phi_);
  if (operators_matrix_free_) {
    // The same form with no matrix, on the rule of mfem's unless another
    // was asked for.
    const FiniteElement& fe = *fes_phi_->GetTypicalFE();
    k_phi_form_->SetAssemblyLevel(AssemblyLevel::PARTIAL);
    k_phi_form_->AddDomainIntegrator(new DiffusionMassIntegrator(
        one_, nullptr,
        operators_quadrature_excess_ >= 0
            ? nullptr
            : &DiffusionIntegrator::GetRule(fe, fe)));
    MatrixFreePMultigrid::SetQuadrature(*k_phi_form_,
                                        operators_quadrature_excess_);
  } else {
    k_phi_form_->AddDomainIntegrator(new DiffusionIntegrator(one_));
  }
  k_phi_form_->Assemble();
  k_phi_form_->FormSystemMatrix(empty, K_phi_);
  const real_t c = 1.0 / four_pi_G_;
  A_lap_ = std::make_unique<SumOperator>(K_phi_.Ptr(), c, dtn_op_, c, false,
                                         false);
  A_phiphi_ = A_lap_.get();

  SetupPotentialPreconditioner();
  SetupPotentialSolver();
}

void LinearQuasiStaticMixedSelfGravitatingProblem::SetupPotentialSolver() {
  // CG on the current potential block A_phiphi_ (the operator must be set
  // before the preconditioner: BoomerAMG's SetOperator only accepts a
  // HypreParMatrix). In 2-D the constant is projected out on both sides,
  // i.e. CG runs on P A_phiphi P, the same restriction as in the block
  // solver.
#ifdef MFEM_USE_MPI
  if (pfes_phi_) {
    cg_phi_ = std::make_unique<CGSolver>(pfes_phi_->GetComm());
    if (dim_ == 2 && !projector_c_) {
      projector_c_ = std::make_unique<NullSpaceProjector>(pfes_phi_->GetComm());
    }
  } else
#endif
  {
    cg_phi_ = std::make_unique<CGSolver>();
    if (dim_ == 2 && !projector_c_) {
      projector_c_ = std::make_unique<NullSpaceProjector>();
    }
  }
  if (dim_ == 2) {
    if (projector_c_->Size() == 0) {
      projector_c_->Add(ones_);
    }
    projected_phi_op_ =
        std::make_unique<ProjectedOperator>(*A_phiphi_, *projector_c_);
    cg_phi_->SetOperator(*projected_phi_op_);
    // The preconditioner is projected too: (K + eps M)^{-1} amplifies the
    // round-off constant component of the residual by 1/eps per iteration,
    // and CG on the singular projected operator then diverges once the
    // residual reaches round-off (seen with BoomerAMG).
    projected_prec_phi_ = std::make_unique<ProjectedSolver>(*projector_c_);
    projected_prec_phi_->SetSolver(*prec_phi_);
    cg_phi_->SetPreconditioner(*projected_prec_phi_);
  } else {
    cg_phi_->SetOperator(*A_phiphi_);
    cg_phi_->SetPreconditioner(*prec_phi_);
  }
  cg_phi_->SetRelTol(inner_rel_tol_);
  cg_phi_->SetAbsTol(0.0);
  cg_phi_->SetMaxIter(10000);
  cg_phi_->SetPrintLevel(inner_print_level_);
  cg_phi_->iterative_mode = false;
  if (dim_ == 2) {
    projected_phi_ = std::make_unique<ProjectedSolver>(*projector_c_);
    projected_phi_->SetSolver(*cg_phi_);
    projected_phi_->iterative_mode = false;
    phi_solver_ = projected_phi_.get();
  } else {
    phi_solver_ = cg_phi_.get();
  }
}

void LinearQuasiStaticMixedSelfGravitatingProblem::SetupPotentialPreconditioner() {
  // (Re)build the shifted-Laplacian preconditioner; the solver, if it
  // exists, is rebuilt on it by the caller through SetupPotentialSolver().
  Array<int> empty;
  shift_coef_.constant = shift_ / four_pi_G_;
  const bool matrix_free = MatrixFree() && potential_matrix_free_;
  potential_prec_matrix_free_ = matrix_free;
  if (matrix_free && dim_ == 3 &&
      fes_phi_->GetMaxElementOrder() > MatrixFreeOptions().coarse_order) {
    // SetPotentialPreconditionerMatrixFree(): the same shifted Laplacian
    // with no matrix above the coarsest level of a p-multigrid.
    k_shift_form_.reset();
    K_shift_.Clear();
    prec_phi_ = std::make_unique<MatrixFreePMultigrid>(
        *fes_phi_, empty,
        [this](BilinearForm& form) {
          // The two terms in one pass.
          form.AddDomainIntegrator(
              new DiffusionMassIntegrator(inv_four_pi_G_, &shift_coef_));
        },
        MatrixFreeOptions());
    if (cg_phi_) {
      SetupPotentialSolver();
    }
    return;
  }
  k_shift_form_ = detail::MakeBilinearForm(fes_phi_);
  k_shift_form_->AddDomainIntegrator(new DiffusionIntegrator(inv_four_pi_G_));
  k_shift_form_->AddDomainIntegrator(new MassIntegrator(shift_coef_));
  k_shift_form_->Assemble();
  k_shift_form_->FormSystemMatrix(empty, K_shift_);
#ifdef MFEM_USE_MPI
  if (pfes_phi_) {
    auto amg = std::make_unique<HypreBoomerAMG>(*K_shift_.As<HypreParMatrix>());
    detail::SetDeviceAMGOptions(*amg);
    amg->SetPrintLevel(0);
    prec_phi_ = std::move(amg);
  } else
#endif
  {
    prec_phi_ = std::make_unique<GSSmoother>(*K_shift_.As<SparseMatrix>());
  }
  if (cg_phi_) {
    SetupPotentialSolver();
  }
}

void LinearQuasiStaticMixedSelfGravitatingProblem::MakeCompatible(
    Vector& B_phi) const {
  if (dim_ != 2) {
    return;
  }
  const real_t mass = Dot(B_phi, ones_);
  B_phi.Add(-mass / outer_length_, L_outer_);
}

// Whether the border's columns take the compatibility gauge of two
// dimensions (MakeCompatible): when the potential's constant is a null
// vector of the unbordered operator, and a column must be balanced for
// its solve to exist. Not with a border of the eliminated fluid regions
// (level or profile). There the fluid's terms of the operator see the
// potential's value, so the constant is not null for it; what is null is
// the constant in the potential together with the border's own, a vector
// of the bordered system. The gauge would take from each column a
// uniform flux through the outer circle in proportion to the border's
// unknown, which is in no equation: the flux is the load's mass alone,
// the fluid's being kept. With it the response of a disc with a fluid
// core to a uniform load was 2 per cent from the referential class's
// (which an independent radial calculation confirms to 1e-5) at order
// 2, for either border; without it 4e-4. A rotation column together
// with a fluid border in two dimensions follows the same rule, and has
// not been tested.
bool LinearQuasiStaticMixedSelfGravitatingProblem::GaugeBorderColumns()
    const {
  return !level_enabled_ && !profile_enabled_;
}

void LinearQuasiStaticMixedSelfGravitatingProblem::AddPotentialForce(
    const Vector& f) {
  MFEM_VERIFY(f.Size() == fes_phi_->GetVSize(),
              "AddPotentialForce: the dual must be in the L-vector layout "
              "of the potential space.");
  Vector ft(fes_phi_->GetTrueVSize());
  ToTrueDofs(*fes_phi_, f, ft);
  // The increment deliberately does NOT feed the border data (the mass
  // row's sea_Sd_ or the omega rows' rot_r_): the bordered system is
  // symmetric with (Phi_g, omega) among its unknowns, so the exact
  // discrete adjoint of an observation J = f . Phi loads ONLY the
  // potential block — the continuum reading of Yu et al. (2025,
  // eq. 58), where a D_phi J datum stands beside the surface mass in
  // the jump condition, is realised automatically through the
  // symmetric border coupling columns. (Feeding the rows as if the
  // dual were a registered surface load double-counts: measured as a
  // 10 % error on the full-physics potential-observation FD gate of
  // TestAdjointFingerprint, which gates this choice.) The forward's
  // surface loads DO feed those rows, as data of those equations.
  MakeCompatible(ft);
  B_phi_ += ft;
}

void LinearQuasiStaticMixedSelfGravitatingProblem::AddBorderForce(
    real_t uniform_row, const Vector* omega_rows) {
  if (uniform_row != 0.0) {
    MFEM_VERIFY(sea_enabled_,
                "AddBorderForce: a uniform-term datum needs the water "
                "border (SetWaterLoad).");
    border_r0_add_ += uniform_row;
  }
  if (omega_rows) {
    MFEM_VERIFY(rot_enabled_,
                "AddBorderForce: omega-row data need the rotational "
                "border (SetRotation).");
    MFEM_VERIFY(omega_rows->Size() == rot_r_.Size(),
                "AddBorderForce: omega data sized to the border width.");
    if (border_rot_add_.Size() != rot_r_.Size()) {
      border_rot_add_.SetSize(rot_r_.Size());
      border_rot_add_ = 0.0;
    }
    border_rot_add_ += *omega_rows;
  }
}

bool LinearQuasiStaticMixedSelfGravitatingProblem::SolvePotential(const Vector& b,
                                                             Vector& x) const {
  x.SetSize(b.Size());
  x = 0.0;
  phi_solver_->Mult(b, x);
  inner_its_ += cg_phi_->GetNumIterations();
  return cg_phi_->GetConverged();
}

bool LinearQuasiStaticMixedSelfGravitatingProblem::SolveLoadPotential(
    GridFunction& phi_body) {
  MFEM_VERIFY(phi_body.FESpace() == shadow_phi_.get(),
              "SolveLoadPotential: the field must be on PotentialSpaceOnBody().");
  EnsureOperator();
  // With the plain Laplace-DtN operator: the fluid mass term is part of the
  // body's response, not of the load's own potential. The swap rebuilds
  // only the CG wrapper and its pointer wiring — the preconditioner is
  // the shifted-Laplacian AMG, shared by every potential operator, so
  // no multigrid setup is paid here.
  Vector Phi;
  bool ok;
  if (A_phiphi_ == A_lap_.get()) {
    ok = SolvePotential(B_phi_, Phi);
  } else {
    auto* saved = A_phiphi_;
    A_phiphi_ = A_lap_.get();
    SetupPotentialSolver();
    ok = SolvePotential(B_phi_, Phi);
    A_phiphi_ = saved;
    SetupPotentialSolver();
  }
  auto tmp = detail::MakeGridFunction(fes_phi_);
  tmp->SetFromTrueDofs(Phi);
  injection_->MultTranspose(*tmp, phi_body);
  return ok;
}

void LinearQuasiStaticMixedSelfGravitatingProblem::DistributePotential(
    const Vector& Phi) {
  phi_->SetFromTrueDofs(Phi);
  injection_->MultTranspose(*phi_, *phi_shadow_);
  // What follows a solve is host code.
  phi_->HostReadWrite();
  phi_shadow_->HostReadWrite();
  Phi_true_.HostReadWrite();
}

void LinearQuasiStaticMixedSelfGravitatingProblem::ComputeBackgroundPotential(
    Coefficient* phi0) {
  if (phi0) {
    phi0_->ProjectCoefficient(*phi0);
  } else {
    // (K + DtN) Phi0 = -4 pi G (rho, psi)_M, i.e. A_lap Phi0 = -(rho, psi)_M
    // with the solid density integrated on the SubMesh and injected into
    // the ball, and the fluid densities integrated on the parent. Solved
    // with the plain Laplace-DtN operator A_lap: the fluid mass term is a
    // perturbation quantity and does not enter the background problem. At
    // construction A_phiphi is A_lap; once the fluid mass term has been
    // assembled the potential solver is switched to A_lap for this solve.
    auto rho_form = detail::MakeLinearForm(shadow_phi_.get());
    rho_form->AddDomainIntegrator(new DomainLFIntegrator(*rho_));
    rho_form->Assemble();
    Vector bL(fes_phi_->GetVSize()), B;
    injection_->Mult(*rho_form, bL);
    if (!fluids_.empty()) {
      auto fluid_form = detail::MakeLinearForm(fes_phi_);
      auto marker = fluid_markers_.begin();
      for (auto& f : fluids_) {
        fluid_form->AddDomainIntegrator(new DomainLFIntegrator(*f.density),
                                        *marker);
        ++marker;
      }
      fluid_form->Assemble();
      bL += *fluid_form;
    }
    ToTrueDofs(*fes_phi_, bL, B);
    B *= -1.0;
    MakeCompatible(B);
    Vector Phi0;
    bool ok;
    if (A_phiphi_ == A_lap_.get()) {
      ok = SolvePotential(B, Phi0);
    } else {
      auto* saved = A_phiphi_;
      A_phiphi_ = A_lap_.get();
      SetupPotentialSolver();
      ok = SolvePotential(B, Phi0);
      A_phiphi_ = saved;
      SetupPotentialSolver();
    }
    MFEM_VERIFY(ok,
                "LinearQuasiStaticMixedSelfGravitatingProblem: the background "
                "potential solve did not converge.");
    phi0_->SetFromTrueDofs(Phi0);
  }
  injection_->MultTranspose(*phi0_, *phi0_shadow_);
}

void LinearQuasiStaticMixedSelfGravitatingProblem::SetupFluidMass() {
  // M_F = int_{M_F} rho'_F phi chi on the parent's fluid elements, with
  // rho'_F from the region, from its declared stratification or, by
  // default, from the element-wise L2 projection of the density and the
  // discrete grad Phi0. Then
  // A_phiphi = A_lap + M_F and the potential solver is rebuilt on it.
  if (fluids_.empty()) {
    return;
  }
  rho_fluid_l2_.clear();
  fluid_coefs_.clear();
  fluid_rho_prime_.clear();
  m_fluid_form_ = detail::MakeBilinearForm(fes_phi_);
  auto marker = fluid_markers_.begin();
  for (auto& f : fluids_) {
    Coefficient* rho_prime = f.density_gradient;
    if (!rho_prime && f.stratification && f.bulk_modulus) {
      // The region declares its stratification: the gradient follows
      // from it, with no derivative taken on the mesh.
      auto rp = std::make_unique<DeclaredDensityGradientCoefficient>(
          *f.density, *f.bulk_modulus, *f.stratification);
      rho_prime = rp.get();
      fluid_coefs_.push_back(std::move(rp));
    }
    if (!rho_prime) {
      if (!l2_fes_) {
        l2_fec_ = std::make_unique<L2_FECollection>(
            fes_phi_->GetMaxElementOrder(), dim_);
        l2_fes_ = detail::MakeFESpace(*fes_phi_, l2_fec_.get());
      }
      auto rho_l2 = detail::MakeGridFunction(l2_fes_.get());
      rho_l2->ProjectCoefficient(*f.density);
      auto rp = std::make_unique<BarotropicDensityGradientCoefficient>(
          *rho_l2, *phi0_);
      rho_prime = rp.get();
      rho_fluid_l2_.push_back(std::move(rho_l2));
      fluid_coefs_.push_back(std::move(rp));
    }
    m_fluid_form_->AddDomainIntegrator(new MassIntegrator(*rho_prime),
                                       *marker);
    fluid_rho_prime_.push_back(rho_prime);
    ++marker;
  }
  m_fluid_form_->Assemble();
  Array<int> empty;
  m_fluid_form_->FormSystemMatrix(empty, M_fluid_);
  A_full_ = std::make_unique<SumOperator>(A_lap_.get(), 1.0, M_fluid_.Ptr(),
                                          1.0, false, false);
  A_phiphi_ = A_full_.get();
  SetupPotentialSolver();
}

void LinearQuasiStaticMixedSelfGravitatingProblem::SetupCoupling() {
  // C = int_{M_S} rho grad phi . v  -  sum_F int_{Sigma_F} rho_F phi (m.v),
  // trial phi on B, test v on M_S; C^T by transposition.
  Array<int> empty;
  if (operators_matrix_free_) {
    // The domain term with no matrix; a solid body has no other.
    const IntegrationRule* ir = nullptr;
    if (operators_quadrature_excess_ >= 0 && fes_->GetNE() > 0) {
      ir = &IntRules.Get(fes_->GetMesh()->GetTypicalElementGeometry(),
                         shadow_phi_->GetMaxElementOrder() +
                             fes_->GetMaxElementOrder() +
                             operators_quadrature_excess_);
    }
    C_owned_ = std::make_unique<MatrixFreeCoupling>(
        *fes_phi_, *injection_, *shadow_phi_, *fes_, *rho_, ir);
    Ct_owned_ = std::make_unique<TransposeOperator>(C_owned_.get());
    C_op_ = C_owned_.get();
    Ct_op_ = Ct_owned_.get();
    return;
  }
  auto add_interfaces = [&](MixedBilinearForm& form) {
    for (auto& f : fluids_) {
      if (!f.interface_potential_coupling) {
        continue;  // buoyancy-only (Winkler) interface: no potential coupling
      }
      auto minus_rho = std::make_unique<ProductCoefficient>(
          -1.0, InterfaceDensity(f));
      form.AddBoundaryIntegrator(
          new BoundaryNormalScalarIntegrator(*minus_rho), f.interface_marker);
      fluid_coefs_.push_back(std::move(minus_rho));
    }
    if (sea_enabled_) {
      // The u-phi water block: -int w (m.grad Phi0) phi (m.v) dS; its
      // transpose (the phi-row) comes with C^T below.
      auto q_g =
          std::make_unique<BoundaryNormalDotCoefficient>(*grad_phi0_shadow_);
      auto minus_wqg =
          std::make_unique<ProductCoefficient>(*sea_w_, *q_g);
      auto m_wqg = std::make_unique<ProductCoefficient>(-1.0, *minus_wqg);
      form.AddBoundaryIntegrator(new BoundaryNormalScalarIntegrator(*m_wqg),
                                 sea_marker_);
      sea_coefs_.push_back(std::move(q_g));
      sea_coefs_.push_back(std::move(minus_wqg));
      sea_coefs_.push_back(std::move(m_wqg));
    }
  };
#ifdef MFEM_USE_MPI
  if (pfes_phi_) {
    auto form =
        std::make_unique<ParSubMeshMixedBilinearForm>(pfes_phi_, pfes_);
    form->AddDomainIntegrator(new GradientIntegrator(*rho_));
    add_interfaces(*form);
    form->Assemble();
    form->FormRectangularSystemMatrix(empty, empty, C_);
    c_form_ = std::move(form);
    Ct_owned_.reset(C_.As<HypreParMatrix>()->Transpose());
  } else
#endif
  {
    auto form = std::make_unique<SubMeshMixedBilinearForm>(fes_phi_, fes_);
    form->AddDomainIntegrator(new GradientIntegrator(*rho_));
    add_interfaces(*form);
    form->Assemble();
    form->FormRectangularSystemMatrix(empty, empty, C_);
    c_form_ = std::move(form);
    Ct_owned_.reset(Transpose(*C_.As<SparseMatrix>()));
  }
  C_op_ = C_.Ptr();
  Ct_op_ = Ct_owned_.get();
}

void LinearQuasiStaticMixedSelfGravitatingProblem::SetBackgroundHessian(
    MatrixCoefficient* hessian) {
  MFEM_VERIFY(grav_g1_, "SetBackgroundHessian: no gravity integrator.");
  grav_g1_->SetGradient(hessian);
}

void LinearQuasiStaticMixedSelfGravitatingProblem::
    UseDiscreteBackgroundHessian() {
  hess_phi0_shadow_ =
      std::make_unique<HessianGridFunctionCoefficient>(phi0_shadow_.get());
  SetBackgroundHessian(hess_phi0_shadow_.get());
}

void LinearQuasiStaticMixedSelfGravitatingProblem::SetupGravityIntegrators() {
  half_rho_ = std::make_unique<ProductCoefficient>(0.5, *rho_);
  minus_half_rho_ = std::make_unique<ProductCoefficient>(-0.5, *rho_);
  minus_half_rho_grad_ = std::make_unique<ScalarVectorProductCoefficient>(
      *minus_half_rho_, *grad_phi0_shadow_);
  auto* g1 =
      new DomainVectorGradVectorIntegrator(*grad_phi0_shadow_, *half_rho_);
  grav_g1_ = g1;
  // The product rule with the Hessian of the discrete Phi0 is the
  // default: the nodal interpolant limited every
  // gravitating solve to second order in the energy norm. Not with a
  // potential of order one, whose Hessian within an element is nothing
  // (on straight simplices) or not consistent: the term rho u . (grad
  // grad Phi0) v would be lost at every mesh size, and the interpolant
  // of the gradient keeps it to first order.
  if (phi0_shadow_->FESpace()->GetMaxElementOrder() > 1) {
    UseDiscreteBackgroundHessian();
  }
  auto* g2 = new DomainVectorDivVectorIntegrator(*minus_half_rho_grad_);
  auto& integs = StiffnessIntegrators();
  integs.AddDomainIntegrator(g1);
  integs.AddDomainIntegrator(g2);
  integs.AddDomainIntegrator(new TransposeIntegrator(g1, 0));
  integs.AddDomainIntegrator(new TransposeIntegrator(g2, 0));

  // Interface term -int_{Sigma_F} rho_F (m . grad Phi0) (m.u)(m.v).
  if (!fluids_.empty()) {
    m_dot_grad_phi0_ =
        std::make_unique<BoundaryNormalDotCoefficient>(*grad_phi0_shadow_);
    for (auto& f : fluids_) {
      auto q = std::make_unique<ProductCoefficient>(InterfaceDensity(f),
                                                    *m_dot_grad_phi0_);
      auto minus_q = std::make_unique<ProductCoefficient>(-1.0, *q);
      integs.AddBoundaryIntegrator(new BoundaryNormalNormalIntegrator(*minus_q),
                                   f.interface_marker);
      fluid_coefs_.push_back(std::move(q));
      fluid_coefs_.push_back(std::move(minus_q));
    }
  }
}

void LinearQuasiStaticMixedSelfGravitatingProblem::SetupRigidModes() {
  projector_u_ = MakeRigidModeProjector(*fes_);
  num_global_modes_ = projector_u_->Size();
}

void LinearQuasiStaticMixedSelfGravitatingProblem::AddRegionRotations(
    const Array<int>& solid_attributes) {
  Mesh* mesh = fes_->GetMesh();
  Array<int> attr_marker(mesh->attributes.Max());
  attr_marker = 0;
  for (int a : solid_attributes) {
    MFEM_VERIFY(a >= 1 && a <= attr_marker.Size(),
                "AddRegionRotations: SubMesh attribute out of range.");
    attr_marker[a - 1] = 1;
  }
  // Mask of the vdofs of the region's elements.
  Array<int> in_region(fes_->GetVSize());
  in_region = 0;
  Array<int> vdofs;
  for (int e = 0; e < mesh->GetNE(); e++) {
    if (attr_marker[mesh->GetAttribute(e) - 1]) {
      fes_->GetElementVDofs(e, vdofs);
      for (int v : vdofs) {
        in_region[FiniteElementSpace::DecodeDof(v)] = 1;
      }
    }
  }
  auto gf = detail::MakeGridFunction(fes_);
  int added = 0;
  auto add = [&](VectorCoefficient& c) {
    gf->ProjectCoefficient(c);
    for (int i = 0; i < in_region.Size(); i++) {
      if (!in_region[i]) {
        (*gf)[i] = 0.0;
      }
    }
    Vector t;
    gf->GetTrueDofs(t);
    if (projector_u_->Add(t)) {
      added++;
    }
  };
  if (dim_ == 2) {
    RigidRotation rot(2, 2);
    add(rot);
  } else {
    for (int c = 0; c < 3; c++) {
      RigidRotation rot(3, c);
      add(rot);
    }
  }
  MFEM_VERIFY(added > 0, "AddRegionRotations: no new mode (empty region, or "
                         "its rotations are already in the null space).");
  SetupCoupledNullSpace();
  MarkOperatorDirty();
}

void LinearQuasiStaticMixedSelfGravitatingProblem::SetupCoupledNullSpace() {
  // The block system is restricted to displacements orthogonal to the
  // rigid modes (and, in 2-D, potentials orthogonal to the constant): the
  // projector removes (u_r, 0) and (0, 1). On that subspace the operator is
  // symmetric and nonsingular (its Schur complement is P S P, positive for
  // a gravitationally stable body), and it is exactly the system the Schur
  // solver solves, so the two solvers agree to solver tolerance and no
  // gauge fixing is needed afterwards. (Projecting the near-null vectors
  // (u_r, -A_phiphi^{-1} C^T u_r) instead and re-gauging the displacement
  // afterwards costs a residual of the size of the rigid-mode residual
  // times the rigid content of the iterate, which soft physical modes such
  // as the translation of an inner core amplify.)
#ifdef MFEM_USE_MPI
  if (pfes_) {
    projector_block_ =
        std::make_unique<NullSpaceProjector>(pfes_->GetComm());
  } else
#endif
  {
    projector_block_ = std::make_unique<NullSpaceProjector>();
  }
  offsets_.SetSize(3);
  offsets_[0] = 0;
  offsets_[1] = fes_->GetTrueVSize();
  offsets_[2] = fes_phi_->GetTrueVSize();
  offsets_.PartialSum();

  BlockVector n(offsets_);
  for (int i = 0; i < projector_u_->Size(); i++) {
    n.GetBlock(0) = projector_u_->Basis(i);
    n.GetBlock(1) = 0.0;
    n.SyncFromBlocks();
    projector_block_->Add(n);
  }
  if (dim_ == 2) {
    n.GetBlock(0) = 0.0;
    n.GetBlock(1) = ones_;
    n.SyncFromBlocks();
    projector_block_->Add(n);
  }
}

// ---------------------------------------------------------------------------
// Loads

void LinearQuasiStaticMixedSelfGravitatingProblem::SetSurfaceLoad(
    Coefficient& sigma, const Array<int>& bdr_marker) {
  MFEM_VERIFY(bdr_marker.Size() == fes_->GetMesh()->bdr_attributes.Max(),
              "SetSurfaceLoad: the marker must be sized to the SubMesh's "
              "bdr_attributes.Max().");
  RegisterTimeDependent(sigma);
  load_markers_.push_back(bdr_marker);
  auto& marker = load_markers_.back();
  auto minus_sigma = std::make_unique<ProductCoefficient>(-1.0, sigma);
  auto minus_sigma_grad = std::make_unique<ScalarVectorProductCoefficient>(
      *minus_sigma, *grad_phi0_shadow_);
  b_->AddBoundaryIntegrator(new VectorBoundaryLFIntegrator(*minus_sigma_grad),
                            marker);
  b_phi_->AddBoundaryIntegrator(new BoundaryLFIntegrator(*minus_sigma),
                                marker);
  load_coefs_.push_back(std::move(minus_sigma));
  load_vcoefs_.push_back(std::move(minus_sigma_grad));
}

void LinearQuasiStaticMixedSelfGravitatingProblem::SetTidalPotential(
    Coefficient& psi) {
  MFEM_VERIFY(!rot_enabled_,
              "SetTidalPotential: incompatible with SetRotation (the "
              "centrifugal potential is handled by the border).");
  psi_ = &psi;
  RegisterTimeDependent(psi);
  psi_gf_ = detail::MakeGridFunction(fes_phi_);
  *psi_gf_ = 0.0;
}

real_t LinearQuasiStaticMixedSelfGravitatingProblem::TidalCoupling(
    Coefficient& psi) {
  EnsureOperator();
  auto psig = detail::MakeGridFunction(fes_phi_);
  psig->ProjectCoefficient(psi);
  Vector Psi(fes_phi_->GetTrueVSize());
  psig->GetTrueDofs(Psi);
  Vector cu(fes_->GetTrueVSize());
  C_op_->Mult(Psi, cu);
  Vector U(fes_->GetTrueVSize());
  Displacement().GetTrueDofs(U);
  real_t v = Dot(cu, U);
  if (!fluids_.empty()) {
    Vector mp(Psi.Size());
    M_fluid_.Ptr()->Mult(Psi, mp);
    Vector Phi(fes_phi_->GetTrueVSize());
    Potential().GetTrueDofs(Phi);
    v += Dot(mp, Phi);
  }
  return v;
}

real_t LinearQuasiStaticMixedSelfGravitatingProblem::TidalTidalCoupling(
    Coefficient& a, Coefficient& b) {
  if (fluids_.empty()) {
    return 0.0;
  }
  EnsureOperator();
  auto ga = detail::MakeGridFunction(fes_phi_);
  auto gb = detail::MakeGridFunction(fes_phi_);
  ga->ProjectCoefficient(a);
  gb->ProjectCoefficient(b);
  Vector Pa(fes_phi_->GetTrueVSize()), Pb(fes_phi_->GetTrueVSize());
  ga->GetTrueDofs(Pa);
  gb->GetTrueDofs(Pb);
  Vector mp(Pb.Size());
  M_fluid_.Ptr()->Mult(Pb, mp);
  return Dot(Pa, mp);
}

void LinearQuasiStaticMixedSelfGravitatingProblem::SetWaterLoad(
    Coefficient& ocean_weight, Coefficient& sigma_data,
    const Array<int>& surface_marker) {
  MFEM_VERIFY(!sea_enabled_, "SetWaterLoad: already set.");
  MFEM_VERIFY(dim_ == 3,
              "SetWaterLoad: the sea-level equation is 3-D only (a 2-D "
              "ocean is not supported, and the 2-D compatibility "
              "relocation would make the bordered system asymmetric).");
  MFEM_VERIFY(!gauge_kkt_,
              "SetWaterLoad: incompatible with the gauge-KKT saddle.");
  sea_enabled_ = true;
  sea_w_ = &ocean_weight;
  sea_sigma_data_ = &sigma_data;
  sea_marker_ = surface_marker;
  RegisterTimeDependent(sigma_data);

  // The uu water block: -int w (m.grad Phi0)^2 (m.u)(m.v) dS on the
  // stiffness form (the normal-projected tau-tau trace block; exact on
  // an equipotential surface).
  {
    auto q_g =
        std::make_unique<BoundaryNormalDotCoefficient>(*grad_phi0_shadow_);
    auto wq = std::make_unique<ProductCoefficient>(*sea_w_, *q_g);
    auto wqq = std::make_unique<ProductCoefficient>(*wq, *q_g);
    auto m_wqq = std::make_unique<ProductCoefficient>(-1.0, *wqq);
    StiffnessIntegrators().AddBoundaryIntegrator(
        new BoundaryNormalNormalIntegrator(*m_wqq), sea_marker_);
    sea_coefs_.push_back(std::move(q_g));
    sea_coefs_.push_back(std::move(wq));
    sea_coefs_.push_back(std::move(wqq));
    sea_coefs_.push_back(std::move(m_wqq));
  }

  // The u-phi block: rebuild the coupling with the water term (see
  // SetupCoupling); C^T follows by transposition.
  SetupCoupling();

  // The phi-phi block and the Phi_g border, shared with
  // RefreshWaterLoad().
  sea_phiphi_base_ = A_phiphi_;
  BuildWaterPhiPhi();
  BuildWaterBorder();

  // The data load goes through the ordinary surface-load slot; its
  // surface integral (the mass-row data) is refreshed per
  // AssembleForce.
  SetSurfaceLoad(sigma_data, surface_marker);
  BuildBorderCrossData();
  MarkOperatorDirty();
}

void LinearQuasiStaticMixedSelfGravitatingProblem::BuildWaterPhiPhi() {
  // -int w phi chi dS on the parent mesh's surface boundary elements
  // (their attributes are inherited, so the caller's marker lists the
  // right attributes; the parent's marker is just the same list at the
  // parent's size).
  Array<int> parent_marker(fes_phi_->GetMesh()->bdr_attributes.Max());
  parent_marker = 0;
  for (int a = 1; a <= sea_marker_.Size(); a++) {
    if (sea_marker_[a - 1]) {
      MFEM_VERIFY(a <= parent_marker.Size(),
                  "SetWaterLoad: surface attribute missing on the "
                  "parent mesh.");
      parent_marker[a - 1] = 1;
    }
  }
  auto minus_w = std::make_unique<ProductCoefficient>(-1.0, *sea_w_);
  sea_phiphi_form_ = detail::MakeBilinearForm(fes_phi_);
  sea_phiphi_form_->AddBoundaryIntegrator(new MassIntegrator(*minus_w),
                                          parent_marker);
  sea_phiphi_form_->Assemble();
  Array<int> empty;
  sea_phiphi_form_->FormSystemMatrix(empty, S_sea_);
  sea_coefs_.push_back(std::move(minus_w));
  A_sea_sum_ = std::make_unique<SumOperator>(
      sea_phiphi_base_, 1.0, S_sea_.Ptr(), 1.0,
      false, false);
  A_phiphi_ = A_sea_sum_.get();
  SetupPotentialSolver();
}

void LinearQuasiStaticMixedSelfGravitatingProblem::BuildWaterBorder() {
  // The Phi_g border c = int w tau' dS: the surface-mass column of
  // density w, and m = int w dS.
  BuildSurfaceMassColumn(*sea_w_, sea_cu_, sea_cphi_);
  sea_cphi_compat_ = sea_cphi_;
  MakeCompatible(sea_cphi_compat_);
  ConstantCoefficient one_c(1.0);
  ProductCoefficient w_one(*sea_w_, one_c);
  sea_m_ = SurfaceIntegralOnMarker(w_one);
  MFEM_VERIFY(sea_m_ > 0.0, "SetWaterLoad: the ocean has zero area.");
}

void LinearQuasiStaticMixedSelfGravitatingProblem::RefreshWaterLoad() {
  MFEM_VERIFY(sea_enabled_, "RefreshWaterLoad: SetWaterLoad first.");
  // The coupling block holds the mutated coefficient through its
  // integrator; rebuilding re-evaluates it. The stiffness's uu block
  // re-evaluates at the next operator assembly.
  SetupCoupling();
  BuildWaterPhiPhi();
  BuildWaterBorder();
  BuildBorderCrossData();
  MarkOperatorDirty();
}

void LinearQuasiStaticMixedSelfGravitatingProblem::BuildSurfaceMassColumn(
    Coefficient& sdens, Vector& cu, Vector& cphi) {
  // The tau'-pairing of a surface mass density s: the u row
  // +int s (m.grad Phi0)(m.v) dS — the normal-projected form, matching
  // the water Q-blocks' route — and the phi row +int s chi dS
  // (assembled like the loads: on the shadow space, injected).
  auto q_g = std::make_unique<BoundaryNormalDotCoefficient>(
      *grad_phi0_shadow_);
  ProductCoefficient sq(sdens, *q_g);
  auto lu = detail::MakeLinearForm(fes_);
  lu->AddBoundaryIntegrator(new VectorBoundaryFluxLFIntegrator(sq),
                            sea_marker_);
  lu->Assemble();
  ToTrueDofs(*fes_, *lu, cu);
  auto lphi = detail::MakeLinearForm(shadow_phi_.get());
  lphi->AddBoundaryIntegrator(new BoundaryLFIntegrator(sdens),
                              sea_marker_);
  lphi->Assemble();
  Vector bL(fes_phi_->GetVSize());
  injection_->Mult(*lphi, bL);
  ToTrueDofs(*fes_phi_, bL, cphi);
}

real_t LinearQuasiStaticMixedSelfGravitatingProblem::SurfaceIntegralOnMarker(
    Coefficient& f) {
  auto lphi = detail::MakeLinearForm(shadow_phi_.get());
  lphi->AddBoundaryIntegrator(new BoundaryLFIntegrator(f), sea_marker_);
  lphi->Assemble();
  real_t v = lphi->Sum();
#ifdef MFEM_USE_MPI
  if (pfes_phi_) {
    real_t g = 0.0;
    MPI_Allreduce(&v, &g, 1, MPITypeMap<real_t>::mpi_type, MPI_SUM,
                  pfes_phi_->GetComm());
    v = g;
  }
#endif
  return v;
}

DenseMatrix LinearQuasiStaticMixedSelfGravitatingProblem::ModelInertiaTensor() {
  MFEM_VERIFY(dim_ == 3, "ModelInertiaTensor: 3-D only.");
  // Whole-body: the solid over the
  // displacement SubMesh, every fluid region's hydrostatic density over
  // the parent's fluid elements. phi_e = id on this class.
  DenseMatrix I(3);
  I = 0.0;
  auto accumulate = [&](Mesh* mesh, Coefficient& rho,
                        const Array<int>* marker) {
    Vector x(dim_);
    const int order = fes_phi_->GetMaxElementOrder();
    for (int e = 0; e < mesh->GetNE(); e++) {
      if (marker && !(*marker)[mesh->GetAttribute(e) - 1]) {
        continue;
      }
      auto* T = mesh->GetElementTransformation(e);
      const auto& ir =
          IntRules.Get(mesh->GetElementGeometry(e), 2 * order + 4);
      for (int q = 0; q < ir.GetNPoints(); q++) {
        const auto& ip = ir.IntPoint(q);
        T->SetIntPoint(&ip);
        T->Transform(ip, x);
        const real_t w = ip.weight * T->Weight() * rho.Eval(*T, ip);
        const real_t r2 = x * x;
        for (int i = 0; i < 3; i++) {
          for (int j = 0; j < 3; j++) {
            I(i, j) += w * ((i == j ? r2 : 0.0) - x[i] * x[j]);
          }
        }
      }
    }
  };
  accumulate(fes_->GetMesh(), *rho_, nullptr);
  auto marker = fluid_markers_.begin();
  for (auto& f : fluids_) {
    accumulate(fes_phi_->GetMesh(), *f.density, &(*marker));
    ++marker;
  }
#ifdef MFEM_USE_MPI
  if (pfes_) {
    MPI_Allreduce(MPI_IN_PLACE, I.Data(), 9, MPITypeMap<real_t>::mpi_type,
                  MPI_SUM, pfes_->GetComm());
  }
#endif
  return I;
}

void LinearQuasiStaticMixedSelfGravitatingProblem::SetRotation(real_t Omega) {
  MFEM_VERIFY(dim_ == 3, "SetRotation: the model-inertia door is 3-D only.");
  const DenseMatrix I0 = ModelInertiaTensor();
  const real_t scale = (I0(0, 0) + I0(1, 1) + I0(2, 2)) / 3.0;
  real_t offdiag = 0.0;
  for (int i = 0; i < 3; i++) {
    for (int j = i + 1; j < 3; j++) {
      offdiag = std::max(offdiag, std::abs(I0(i, j)));
    }
  }
  MFEM_VERIFY(offdiag <= 1e-2 * scale,
              "SetRotation (model inertia): Omega must lie along a "
              "principal axis of the model's inertia tensor (equilibrium "
              "consistency; off-diagonal "
                  << offdiag << " against the scale " << scale << ").");
  Vector moments(3);
  moments[0] = I0(0, 0);
  moments[1] = I0(1, 1);
  moments[2] = I0(2, 2);
  MFEM_VERIFY(
      std::abs(moments[2] - moments[0]) > 1e-3 * scale &&
          std::abs(moments[2] - moments[1]) > 1e-3 * scale,
      "SetRotation (model inertia): the model's wander response is "
      "near-degenerate (C3 - C1 ~ 0): a near-spherical model has no "
      "finite polar wander of its own. Supply observed moments through "
      "SetRotation(Omega, moments) — the input-inertia option, whose "
      "uniqueness the Tisserand gauge supplies equally.");
  SetTisserandGauge(true);
  SetRotation(Omega, moments);
}

void LinearQuasiStaticMixedSelfGravitatingProblem::SetRotation(
    real_t Omega, const Vector& principal_moments) {
  MFEM_VERIFY(!rot_enabled_, "SetRotation: already set.");
  MFEM_VERIFY(!gauge_kkt_,
              "SetRotation: incompatible with the gauge-KKT saddle.");
  MFEM_VERIFY(!psi_,
              "SetRotation: incompatible with SetTidalPotential (the "
              "centrifugal potential is handled by the border).");
  rot_enabled_ = true;
  rot_Omega_ = Omega;
  const int nw = dim_ == 2 ? 1 : 3;
  MFEM_VERIFY(principal_moments.Size() == nw,
              "SetRotation: " << nw << " principal moment(s) expected.");
  rot_D_ = InertiaMatrix(principal_moments);
  for (int k = 0; k < nw; k++) {
    auto psi = std::make_unique<CentrifugalPotential>(dim_, Omega);
    psi->SetUnit(k);
    rot_psi_.push_back(std::move(psi));
  }
  omega_.SetSize(nw);
  omega_ = 0.0;
  rot_r_.SetSize(nw);
  rot_r_ = 0.0;
  {
    auto total = std::make_unique<CentrifugalPotential>(dim_, Omega);
    total->SetZero();
    rot_psi_total_ = std::move(total);
  }
  BuildBorderCrossData();
  MarkOperatorDirty();
}

Coefficient&
LinearQuasiStaticMixedSelfGravitatingProblem::UnitCentrifugalPotential(int k) {
  MFEM_VERIFY(rot_enabled_, "UnitCentrifugalPotential: SetRotation first.");
  MFEM_VERIFY(k >= 0 && k < static_cast<int>(rot_psi_.size()),
              "UnitCentrifugalPotential: index out of range.");
  return *rot_psi_[k];
}

Coefficient&
LinearQuasiStaticMixedSelfGravitatingProblem::SolutionCentrifugalPotential() {
  MFEM_VERIFY(rot_enabled_,
              "SolutionCentrifugalPotential: SetRotation first.");
  return *rot_psi_total_;
}

void LinearQuasiStaticMixedSelfGravitatingProblem::BuildBorderCrossData() {
  // The water-rotation cross data, when both features are on: the
  // columns c^psi_k = int w tau' psi_k dS, the couplings
  // m^psi_k = int w psi_k dS and Pw_kj = int w psi_k psi_j dS.
  rot_cache_version_ = -1;
  if (!sea_enabled_ || !rot_enabled_) {
    return;
  }
  const int nw = static_cast<int>(rot_psi_.size());
  rot_cpsi_u_.resize(nw);
  rot_cpsi_phi_.resize(nw);
  rot_mpsi_.SetSize(nw);
  rot_Pw_.SetSize(nw);
  // psi through its interpolant (on the shadow space, whose surface
  // nodes are the potential space's): the convention of the tidal
  // columns, kept everywhere so the border stays symmetric.
  std::vector<std::unique_ptr<GridFunction>> psig(nw);
  std::vector<std::unique_ptr<GridFunctionCoefficient>> psii(nw);
  for (int k = 0; k < nw; k++) {
    psig[k] = detail::MakeGridFunction(shadow_phi_.get());
    psig[k]->ProjectCoefficient(*rot_psi_[k]);
    psii[k] = std::make_unique<GridFunctionCoefficient>(psig[k].get());
  }
  for (int k = 0; k < nw; k++) {
    ProductCoefficient wpsi(*sea_w_, *psii[k]);
    BuildSurfaceMassColumn(wpsi, rot_cpsi_u_[k], rot_cpsi_phi_[k]);
    rot_mpsi_[k] = SurfaceIntegralOnMarker(wpsi);
    for (int j = 0; j <= k; j++) {
      ProductCoefficient wpp(wpsi, *psii[j]);
      rot_Pw_(k, j) = rot_Pw_(j, k) = SurfaceIntegralOnMarker(wpp);
    }
  }
}

void LinearQuasiStaticMixedSelfGravitatingProblem::AssembleTidalLoad() {
  // Psi = interpolant of psi; loads -C Psi (displacement) and -M_F Psi
  // (potential), the latter absent without fluid regions.
  tidal_u_.SetSize(fes_->GetTrueVSize());
  if (!psi_) {
    tidal_u_ = 0.0;
    return;
  }
  psi_gf_->ProjectCoefficient(*psi_);
  psi_gf_->GetTrueDofs(Psi_true_);
  C_op_->Mult(Psi_true_, tidal_u_);
  if (!fluids_.empty()) {
    Vector t(B_phi_.Size());
    M_fluid_.Ptr()->Mult(Psi_true_, t);
    B_phi_ -= t;
  }
}

void LinearQuasiStaticMixedSelfGravitatingProblem::AssembleForce(real_t t) {
  LinearQuasiStaticProblemBase::AssembleForce(t);
  border_r0_add_ = 0.0;
  if (border_rot_add_.Size() > 0) {
    border_rot_add_ = 0.0;
  }
  level_add_.clear();
  b_phi_->Assemble();
  Vector bL(fes_phi_->GetVSize());
  injection_->Mult(*b_phi_, bL);
  ToTrueDofs(*fes_phi_, bL, B_phi_);
  if (rot_enabled_) {
    // The omega-row data -int sigma psi_k dS, read off the raw
    // surface-load form (B_phi_ holds -int sigma chi for every
    // registered surface load), before the tidal and compatibility
    // modifications below.
    auto psig = detail::MakeGridFunction(fes_phi_);
    Vector Psi(fes_phi_->GetTrueVSize());
    for (int k = 0; k < static_cast<int>(rot_psi_.size()); k++) {
      psig->ProjectCoefficient(*rot_psi_[k]);
      psig->GetTrueDofs(Psi);
      rot_r_[k] = Dot(B_phi_, Psi);
    }
  }
  AssembleTidalLoad();
  MakeCompatible(B_phi_);
  if (sea_enabled_) {
    // The mass-row data int sigma_data dS at this time.
    if (!sea_mass_form_) {
      sea_mass_form_ = detail::MakeLinearForm(shadow_phi_.get());
      sea_mass_form_->AddBoundaryIntegrator(
          new BoundaryLFIntegrator(*sea_sigma_data_), sea_marker_);
    }
    sea_mass_form_->Assemble();
    real_t sd = sea_mass_form_->Sum();
#ifdef MFEM_USE_MPI
    if (pfes_phi_) {
      real_t g = 0.0;
      MPI_Allreduce(&sd, &g, 1, MPITypeMap<real_t>::mpi_type, MPI_SUM,
                    pfes_phi_->GetComm());
      sd = g;
    }
#endif
    sea_Sd_ = sd;
  }
}

// ---------------------------------------------------------------------------
// Controls

void LinearQuasiStaticMixedSelfGravitatingProblem::SetMassWeightedGauge(bool on) {
  if (on && !gauge_M_.Ptr()) {
    gauge_form_ = AssembleMassOperator(rho_, gauge_M_);
  }
  if (on != mass_gauge_) {
    mass_gauge_ = on;
    MarkOperatorDirty();  // the solvers are rebuilt with the gauge
  }
}

void LinearQuasiStaticMixedSelfGravitatingProblem::SetSolverType(SolverType type) {
  if (type != type_) {
    type_ = type;
    MarkOperatorDirty();
  }
}

void LinearQuasiStaticMixedSelfGravitatingProblem::SetInnerRelTol(real_t tol) {
  // CG stops on (B r, r) <= tol^2 (B r0, r0); below tol ~ 1e-13 that is
  // round-off, where the projected iteration loses orthogonality and
  // diverges rather than stagnates.
  inner_rel_tol_ = std::max<real_t>(kMinInnerRelTol, tol);
  inner_tol_set_ = true;
  cg_phi_->SetRelTol(inner_rel_tol_);
}

void LinearQuasiStaticMixedSelfGravitatingProblem::SetPreconditionerShift(
    real_t eps) {
  shift_ = eps;
  SetupPotentialPreconditioner();
  MarkOperatorDirty();
}

void LinearQuasiStaticMixedSelfGravitatingProblem::SetInnerPrintLevel(
    IterativeSolver::PrintLevel level) {
  inner_print_level_ = level;
  cg_phi_->SetPrintLevel(level);
}

void LinearQuasiStaticMixedSelfGravitatingProblem::SetBackgroundPotential(
    Coefficient& phi0) {
  phi0_coef_ = &phi0;
  ComputeBackgroundPotential(&phi0);
  if (!fluids_.empty()) {
    // The fluid mass term may depend on grad Phi0. SetupFluidMass
    // resets A_phiphi_ to the plain assembled block, so the water
    // machinery (which sums its boundary mass onto A_phiphi_ and
    // caches border and cross data built from grad Phi0) must be
    // rebuilt afterwards.
    SetupFluidMass();
  }
  if (sea_enabled_) {
    RefreshWaterLoad();
  }
  MarkOperatorDirty();
}

void LinearQuasiStaticMixedSelfGravitatingProblem::RegisterFields(
    DataCollection& dc) {
  LinearQuasiStaticProblemBase::RegisterFields(dc);
  dc.RegisterField("potential", phi_shadow_.get());
  dc.RegisterField("background_potential", phi0_shadow_.get());
}

// ---------------------------------------------------------------------------
// Diagnostics

real_t LinearQuasiStaticMixedSelfGravitatingProblem::ModeResidual(const Vector& u) {
  EnsureOperator();
  const Operator& A_uu = *A_.Ptr();
  real_t a_max = 0.0;
#ifdef MFEM_USE_MPI
  if (pfes_) {
    auto* hyp = A_.As<HypreParMatrix>();
    SparseMatrix diag, offd;
    HYPRE_BigInt* cmap = nullptr;
    hyp->GetDiag(diag);
    hyp->GetOffd(offd, cmap);
    real_t local = std::max(diag.MaxNorm(), offd.MaxNorm());
    MPI_Allreduce(&local, &a_max, 1, MPITypeMap<real_t>::mpi_type, MPI_MAX,
                  pfes_->GetComm());
  } else
#endif
  {
    a_max = A_.As<SparseMatrix>()->MaxNorm();
  }
  const int saved_inner = inner_its_;
  Vector t(Ct_op_->Height()), w, y(A_uu.Height()), cw(A_uu.Height());
  Ct_op_->Mult(u, t);
  SolvePotential(t, w);
  A_uu.Mult(u, y);
  C_op_->Mult(w, cw);
  y -= cw;
  inner_its_ = saved_inner;
  return std::sqrt(Dot(y, y)) / (a_max * std::sqrt(Dot(u, u)));
}

namespace {

// Eigenvalues (ascending) and eigenvectors (columns) of a small symmetric
// matrix by cyclic Jacobi rotations; no LAPACK needed.
void JacobiEigen(DenseMatrix A, Vector& ev, DenseMatrix& V) {
  const int n = A.Height();
  V.SetSize(n);
  V = 0.0;
  for (int i = 0; i < n; i++) V(i, i) = 1.0;
  for (int sweep = 0; sweep < 100; sweep++) {
    real_t off = 0.0, diag = 0.0;
    for (int i = 0; i < n; i++) {
      diag += A(i, i) * A(i, i);
      for (int j = i + 1; j < n; j++) off += A(i, j) * A(i, j);
    }
    if (off <= 1e-30 * (diag + 1e-300)) break;
    for (int p = 0; p < n; p++) {
      for (int q = p + 1; q < n; q++) {
        if (std::abs(A(p, q)) < 1e-300) continue;
        const real_t theta = (A(q, q) - A(p, p)) / (2.0 * A(p, q));
        const real_t t = (theta >= 0 ? 1.0 : -1.0) /
                         (std::abs(theta) + std::sqrt(theta * theta + 1.0));
        const real_t c = 1.0 / std::sqrt(t * t + 1.0), s = t * c;
        for (int k = 0; k < n; k++) {
          const real_t akp = A(k, p), akq = A(k, q);
          A(k, p) = c * akp - s * akq;
          A(k, q) = s * akp + c * akq;
        }
        for (int k = 0; k < n; k++) {
          const real_t apk = A(p, k), aqk = A(q, k);
          A(p, k) = c * apk - s * aqk;
          A(q, k) = s * apk + c * aqk;
        }
        for (int k = 0; k < n; k++) {
          const real_t vkp = V(k, p), vkq = V(k, q);
          V(k, p) = c * vkp - s * vkq;
          V(k, q) = s * vkp + c * vkq;
        }
      }
    }
  }
  ev.SetSize(n);
  for (int i = 0; i < n; i++) ev(i) = A(i, i);
  // Sort ascending, carrying the columns.
  for (int i = 0; i < n; i++) {
    int m = i;
    for (int j = i + 1; j < n; j++) if (ev(j) < ev(m)) m = j;
    if (m != i) {
      std::swap(ev(i), ev(m));
      for (int k = 0; k < n; k++) std::swap(V(k, i), V(k, m));
    }
  }
}

}  // namespace

std::vector<LinearQuasiStaticMixedSelfGravitatingProblem::SchurEigenvalue>
LinearQuasiStaticMixedSelfGravitatingProblem::SchurEigenvalues(
    int nev, int max_iter, real_t tol, const Array<int>* region) {
  std::vector<SchurEigenvalue> out;
#ifdef MFEM_USE_MPI
  MFEM_VERIFY(pfes_, "SchurEigenvalues: parallel builds only.");
  MFEM_VERIFY(nev > 0, "SchurEigenvalues: nev must be positive.");
  EnsureOperator();
  const OperatorHandle& A = SystemMatrix();
  HypreParMatrix* Amat = A.As<HypreParMatrix>();
  MFEM_VERIFY(Amat, "SchurEigenvalues: the system matrix must be a "
                    "HypreParMatrix.");
  MPI_Comm comm = pfes_->GetComm();
  // The unit vector mass, the metric of the eigenproblem, and the same
  // mass restricted to the region's elements.
  ParBilinearForm m(pfes_);
  m.AddDomainIntegrator(new VectorMassIntegrator);
  m.Assemble();
  m.Finalize();
  std::unique_ptr<HypreParMatrix> M(m.ParallelAssemble());
  std::unique_ptr<HypreParMatrix> Mr;
  if (region && region->Size() > 0) {
    Vector ind(pfes_->GetParMesh()->attributes.Max());
    ind = 0.0;
    for (const int a : *region) {
      if (a >= 1 && a <= ind.Size()) ind(a - 1) = 1.0;
    }
    PWConstCoefficient chi(ind);
    ParBilinearForm mr(pfes_);
    mr.AddDomainIntegrator(new VectorMassIntegrator(chi));
    mr.Assemble();
    mr.Finalize();
    Mr.reset(mr.ParallelAssemble());
  }
  // The solver's own SPD preconditioner matrix: A_uu plus the mass shift
  // that covers its negative directions (SetPreconditionerFullOperator).
  std::unique_ptr<HypreParMatrix> Ashift =
      MassShiftedMatrix(*Amat, prec_full_shift_);
  HypreBoomerAMG amg(*Ashift);
  detail::SetSystemsAMGOptions(amg, *pfes_);
  HYPRE_BoomerAMGSetCycleRelaxType(amg, 8, 3);
  detail::SetDeviceAMGOptions(amg, true);
  amg.SetPrintLevel(0);
  SchurOperator schur(*this, *A.Ptr());
  HypreLOBPCG lobpcg(comm);
  lobpcg.SetNumModes(nev);
  lobpcg.SetRandomSeed(7);
  lobpcg.SetPreconditioner(amg);
  lobpcg.SetMaxIter(max_iter);
  lobpcg.SetTol(tol);
  lobpcg.SetPrecondUsageMode(1);
  lobpcg.SetPrintLevel(0);
  lobpcg.SetMassMatrix(*M);
  lobpcg.SetOperator(schur);
  lobpcg.Solve();
  // Rayleigh-Ritz on the converged subspace with the rigid modes projected
  // out: X <- P X, then the small pencil (X^T S X, X^T M X).
  std::vector<Vector> X;
  for (int i = 0; i < nev; i++) {
    Vector x(lobpcg.GetEigenvector(i));
    projector_u_->Project(x);
    X.push_back(std::move(x));
  }
  // Drop the directions the projection emptied (the rigid modes
  // themselves): M-Gram-Schmidt, keeping vectors with a norm above 1e-6 of
  // the largest.
  std::vector<Vector> Q;
  Vector t(pfes_->GetTrueVSize());
  real_t largest = 0.0;
  for (auto& x : X) {
    M->Mult(x, t);
    largest = std::max(largest, std::sqrt(InnerProduct(comm, x, t)));
  }
  for (auto& x : X) {
    for (const auto& q : Q) {
      M->Mult(q, t);
      x.Add(-InnerProduct(comm, x, t), q);
    }
    M->Mult(x, t);
    const real_t nx = std::sqrt(InnerProduct(comm, x, t));
    if (nx > 1e-6 * largest) {
      x /= nx;
      Q.push_back(x);
    }
  }
  const int nq = static_cast<int>(Q.size());
  if (nq == 0) return out;
  std::vector<Vector> SQ(nq);
  DenseMatrix Sr(nq);
  for (int j = 0; j < nq; j++) {
    SQ[j].SetSize(t.Size());
    schur.Mult(Q[j], SQ[j]);
  }
  for (int i = 0; i < nq; i++) {
    for (int j = 0; j < nq; j++) {
      Sr(i, j) = InnerProduct(comm, Q[i], SQ[j]);
    }
  }
  Sr.Symmetrize();  // Q is M-orthonormal, so the pencil is (Sr, I)
  Vector ev;
  DenseMatrix V;
  JacobiEigen(Sr, ev, V);
  Vector y(t.Size()), sy(t.Size()), my(t.Size());
  for (int k = 0; k < nq; k++) {
    y = 0.0;
    sy = 0.0;
    for (int j = 0; j < nq; j++) {
      y.Add(V(j, k), Q[j]);
      sy.Add(V(j, k), SQ[j]);
    }
    M->Mult(y, my);
    const real_t yy = InnerProduct(comm, y, my);
    my *= ev(k);
    sy -= my;
    const real_t num = std::sqrt(InnerProduct(comm, sy, sy));
    const real_t den = std::sqrt(InnerProduct(comm, my, my));
    real_t frac = 0.0;
    if (Mr) {
      Mr->Mult(y, t);
      frac = yy > 0.0 ? InnerProduct(comm, y, t) / yy : 0.0;
    }
    out.push_back({ev(k), den > 0.0 ? num / den : num, frac});
  }
#else
  (void)nev;
  (void)max_iter;
  (void)tol;
  (void)region;
  MFEM_ABORT("SchurEigenvalues: parallel builds only.");
#endif
  return out;
}

std::vector<real_t>
LinearQuasiStaticMixedSelfGravitatingProblem::RigidModeResiduals() {
  std::vector<real_t> residuals;
  for (int i = 0; i < projector_u_->Size(); i++) {
    residuals.push_back(ModeResidual(projector_u_->Basis(i)));
  }
  return residuals;
}

namespace {

// Extreme eigenvalues of the symmetric tridiagonal (alpha, beta) by Sturm
// bisection.
int SturmCount(const std::vector<real_t>& alpha,
               const std::vector<real_t>& beta, real_t x) {
  // Number of eigenvalues < x.
  int count = 0;
  real_t q = alpha[0] - x;
  if (q < 0.0) count++;
  for (size_t i = 1; i < alpha.size(); i++) {
    const real_t b2 = beta[i - 1] * beta[i - 1];
    q = alpha[i] - x - (q != 0.0 ? b2 / q : b2 / 1e-300);
    if (q < 0.0) count++;
  }
  return count;
}

void TridiagonalExtremes(const std::vector<real_t>& alpha,
                         const std::vector<real_t>& beta, real_t& lo,
                         real_t& hi) {
  // Gershgorin bounds, then bisection for the first and the last eigenvalue.
  const int n = static_cast<int>(alpha.size());
  real_t a = alpha[0], b = alpha[0];
  for (int i = 0; i < n; i++) {
    real_t r = (i > 0 ? std::abs(beta[i - 1]) : 0.0) +
               (i < n - 1 ? std::abs(beta[i]) : 0.0);
    a = std::min(a, alpha[i] - r);
    b = std::max(b, alpha[i] + r);
  }
  auto bisect = [&](int k) {  // k-th smallest (0-based)
    real_t l = a, u = b;
    for (int it = 0; it < 200 && (u - l) > 1e-14 * (std::abs(l) + std::abs(u));
         it++) {
      const real_t m = 0.5 * (l + u);
      if (SturmCount(alpha, beta, m) > k) {
        u = m;
      } else {
        l = m;
      }
    }
    return 0.5 * (l + u);
  };
  lo = bisect(0);
  hi = bisect(n - 1);
}

}  // namespace

real_t LinearQuasiStaticMixedSelfGravitatingProblem::PotentialBlockMinEigenvalue(
    int lanczos_steps, real_t* largest) {
  // Lanczos on A_phiphi with full reorthogonalisation, Euclidean inner
  // product on true dofs, deterministic start.
  const int n = fes_phi_->GetTrueVSize();
  std::vector<Vector> V;
  std::vector<real_t> alpha, beta;
  Vector v(n), w(n);
  // In 2-D the constant is projected out, as in every potential solve.
  auto deflate = [&](Vector& x) {
    if (dim_ == 2) {
      x.Add(-Dot(x, ones_) / Dot(ones_, ones_), ones_);
    }
  };
  {
    std::mt19937 gen(12345 + n);
    std::uniform_real_distribution<real_t> dist(-1.0, 1.0);
    for (int i = 0; i < n; i++) {
      v[i] = dist(gen);
    }
    deflate(v);
    v /= std::sqrt(Dot(v, v));
  }
  V.push_back(v);
  for (int k = 0; k < lanczos_steps; k++) {
    A_phiphi_->Mult(V[k], w);
    deflate(w);
    alpha.push_back(Dot(w, V[k]));
    for (int pass = 0; pass < 2; pass++) {  // full reorthogonalisation
      for (const auto& vj : V) {
        w.Add(-Dot(w, vj), vj);
      }
    }
    const real_t b = std::sqrt(Dot(w, w));
    if (b <= 1e-14 * std::abs(alpha[0]) || k == lanczos_steps - 1) {
      break;
    }
    beta.push_back(b);
    w /= b;
    V.push_back(w);
  }
  real_t lo, hi;
  TridiagonalExtremes(alpha, beta, lo, hi);
  if (largest) {
    *largest = hi;
  }
  return lo;
}

// ---------------------------------------------------------------------------
// Solvers

LinearQuasiStaticMixedSelfGravitatingProblem::SchurOperator::SchurOperator(
    const LinearQuasiStaticMixedSelfGravitatingProblem& p, const Operator& A_uu)
    : Operator(A_uu.Height(), A_uu.Width()), p_(&p), A_uu_(&A_uu) {}

void LinearQuasiStaticMixedSelfGravitatingProblem::SchurOperator::Mult(
    const Vector& x, Vector& y) const {
  t_.SetSize(p_->Ct_op_->Height());
  p_->Ct_op_->Mult(x, t_);
  p_->SolvePotential(t_, w_);
  A_uu_->Mult(x, y);
  cw_.SetSize(y.Size());
  p_->C_op_->Mult(w_, cw_);
  y -= cw_;
}

std::unique_ptr<BilinearFormIntegrator>
LinearQuasiStaticMixedSelfGravitatingProblem::MakeMatrixFreeStiffness() {
  MFEM_VERIFY(fluids_.empty(), "SetMatrixFree: no fluid regions yet.");
  MFEM_VERIFY(grav_g1_ && grav_g1_->UsesGradient() && hess_phi0_shadow_,
              "SetMatrixFree: with the Hessian of the discrete background "
              "potential (the default).");
  auto& forms = StiffnessIntegrators();
  MatrixCoefficient& C = MatrixFreeTensor();
  MFEM_VERIFY(forms.GetDBFI()->Size() == NumRheologyDomainForms() + 4 &&
                  forms.GetBBFI()->Size() == 0 &&
                  forms.GetFBFI()->Size() == 0 && forms.GetBFBFI()->Size() == 0,
              "SetMatrixFree: the problem has forms beside the rheology's "
              "and the gravity terms.");
  return std::make_unique<GravitatingElasticityIntegrator>(
      C, *rho_, *grad_phi0_shadow_, *hess_phi0_shadow_);
}

void LinearQuasiStaticMixedSelfGravitatingProblem::SetupSolver(OperatorHandle& A) {
  MFEM_VERIFY(rheology_->SymmetricStiffness(),
              "LinearQuasiStaticMixedSelfGravitatingProblem: not built for a "
              "stiffness that is not symmetric.");
  if ((MatrixFree() && potential_matrix_free_) !=
      potential_prec_matrix_free_) {
    SetupPotentialPreconditioner();
  }
  if (!inner_tol_set_) {
    inner_rel_tol_ = std::max<real_t>(kMinInnerRelTol, 1e-2 * rel_tol_);
    cg_phi_->SetRelTol(inner_rel_tol_);
  }
  // Preconditioner (prec_) and CG (cg_) for the displacement block.
  SetupDefaultCG(A);
  if (type_ == SolverType::SchurCG) {
    SetupSchur(A);
  } else {
    SetupMinres(A);
  }
  if (gauge_kkt_) {
    MFEM_VERIFY(!GaugePreconditionerOnly(),
                "SetGaugePreconditionerOnly: incompatible with the "
                "gauge-KKT saddle.");
    SetupKKTGauge();
  }
}

void LinearQuasiStaticMixedSelfGravitatingProblem::SetupSchur(OperatorHandle& A) {
  MFEM_VERIFY(!GaugePreconditionerOnly(),
              "SetGaugePreconditionerOnly: block-MINRES (or BlockCG) only; "
              "the Schur path eliminates through the regularised block.");
  schur_ = std::make_unique<SchurOperator>(*this, *A.Ptr());
  projected_op_ = std::make_unique<ProjectedOperator>(*schur_, *projector_u_);
  projected_prec_ = std::make_unique<ProjectedSolver>(*projector_u_);
  projected_prec_->SetSolver(*prec_);
  SetupCG(*projected_op_, *projected_prec_);

  projected_ = std::make_unique<ProjectedSolver>(*projector_u_);
  projected_->SetSolver(*cg_);
  projected_->iterative_mode = true;
  if (mass_gauge_) {
    projected_->SetGauge(gauge_M_.Ptr());
  }
}

void LinearQuasiStaticMixedSelfGravitatingProblem::SetupMinres(OperatorHandle& A) {
  block_op_ = std::make_unique<BlockOperator>(offsets_);
  // The solid-everywhere preconditioner mode: the Krylov operator
  // keeps the CLEAN displacement block while prec_ (built by
  // SetupDefaultCG on the handle passed in) sits on A + eps_prec Q;
  // MINRES ignores the exact gauge kernel, the near-gauge modes move
  // into the stopping rule (SetGaugePreconditionerOnly).
  block_op_->SetBlock(0, 0,
                      GaugePreconditionerOnly() ? A_.Ptr() : A.Ptr());
  block_op_->SetBlock(0, 1, const_cast<Operator*>(C_op_));
  block_op_->SetBlock(1, 0, const_cast<Operator*>(Ct_op_));
  block_op_->SetBlock(1, 1, A_phiphi_);

  block_prec_ = std::make_unique<BlockDiagonalPreconditioner>(offsets_);
  block_prec_->SetDiagonalBlock(0, prec_.get());
  block_prec_->SetDiagonalBlock(1, prec_phi_.get());

#ifdef MFEM_USE_MPI
  if (pfes_) {
    if (type_ == SolverType::BlockCG) {
      minres_ = std::make_unique<CGSolver>(pfes_->GetComm());
    } else {
      minres_ = MakeBlockKrylov();
    }
  } else
#endif
  {
    if (type_ == SolverType::BlockCG) {
      minres_ = std::make_unique<CGSolver>();
    } else {
      minres_ = MakeBlockKrylov();
    }
  }
  projected_op_ =
      std::make_unique<ProjectedOperator>(*block_op_, *projector_block_);
  minres_->SetOperator(*projected_op_);
  // P M P as for the inner solves (the potential block's preconditioner
  // amplifies the constant in 2-D, the displacement's the rigid modes).
  projected_prec_ = std::make_unique<ProjectedSolver>(*projector_block_);
  projected_prec_->SetSolver(*block_prec_);
  minres_->SetPreconditioner(*projected_prec_);
  minres_->SetRelTol(rel_tol_);
  minres_->SetAbsTol(0.0);
  minres_->SetMaxIter(10000);
  minres_->SetPrintLevel(print_level_);
  minres_->iterative_mode = true;

  projected_ = std::make_unique<ProjectedSolver>(*projector_block_);
  projected_->SetSolver(*minres_);
  projected_->iterative_mode = true;
  if (mass_gauge_) {
    // The gauge weights the u block only; the phi part of a null vector
    // follows its u part.
    gauge_block_ = std::make_unique<BlockOperator>(offsets_);
    gauge_block_->SetBlock(0, 0, gauge_M_.Ptr());
    projected_->SetGauge(gauge_block_.get());
  }

  // The MINRES iterate is the warm-start state; keep it across operator
  // rebuilds (a change of shear modulus) when the sizes are unchanged.
  if (!X_block_ || X_block_->Size() != offsets_.Last()) {
    X_block_ = std::make_unique<BlockVector>(offsets_);
    *X_block_ = 0.0;
  }
  B_block_ = std::make_unique<BlockVector>(offsets_);
  if (UsingPressureSplit()) {
    SetupSplitMinres(A);
  }
}

void LinearQuasiStaticMixedSelfGravitatingProblem::SetupSplitMinres(
    OperatorHandle& A) {
#ifdef MFEM_USE_MPI
  MFEM_VERIFY(pfes_, "Pressure split (gravitating): parallel builds only.");
  MFEM_VERIFY(type_ == SolverType::BlockMINRES && !gauge_kkt_ &&
                  !GaugePreconditionerOnly() && !monolithic_border_ &&
                  !mass_gauge_,
              "Pressure split (gravitating): block MINRES with the "
              "elimination border and the Euclidean gauge only.");
  // The shared blocks: B, the pressure masses, the AMG on 2 mu eps:eps
  // (mass-shifted: the body is free) and the Schur preconditioner.
  const PressureSplitParts parts = AssemblePressureSplitParts();
  // The displacement block hands lambda_p div div to the pressure:
  // A' = A - D(lambda_p), A the assembled (elastic + gravity) block, so
  // eliminating p gives back the Taylor-Hood primal operator.
  split_d_form_ = detail::MakeBilinearForm(fes_);
  split_d_form_->AddDomainIntegrator(
      new ElasticityIntegrator(*parts.lambda_p, split_zero_));
  split_d_form_->Assemble();
  split_D_.Clear();
  split_D_.SetType(Operator::Hypre_ParCSR);
  Array<int> none;
  split_d_form_->FormSystemMatrix(none, split_D_);
  split_A_.reset(Add(1.0, *A.As<HypreParMatrix>(), -1.0,
                     *split_D_.As<HypreParMatrix>()));

  const int nu = offsets_[1], nphi = offsets_[2] - offsets_[1];
  const int np = parts.np;
  split_offsets_.SetSize(4);
  split_offsets_[0] = 0;
  split_offsets_[1] = nu;
  split_offsets_[2] = nu + np;
  split_offsets_[3] = nu + np + nphi;
  split_op_ = std::make_unique<BlockOperator>(split_offsets_);
  split_BT_ = std::make_unique<TransposeOperator>(parts.B);
  split_op_->SetBlock(0, 0, split_A_.get());
  split_op_->SetBlock(0, 1, split_BT_.get());
  split_op_->SetBlock(0, 2, const_cast<Operator*>(C_op_));
  split_op_->SetBlock(1, 0, parts.B);
  split_op_->SetBlock(1, 1, parts.M, -1.0);
  split_op_->SetBlock(2, 0, const_cast<Operator*>(Ct_op_));
  split_op_->SetBlock(2, 2, A_phiphi_);

  split_prec_ = std::make_unique<BlockDiagonalPreconditioner>(split_offsets_);
  split_prec_->SetDiagonalBlock(0, parts.amg);
  split_prec_->SetDiagonalBlock(1, parts.schur);
  split_prec_->SetDiagonalBlock(2, prec_phi_.get());

  // The null space of the (u, phi) system with a zero pressure part (the
  // rigid modes and region rotations are divergence-free).
  split_proj_ = std::make_unique<NullSpaceProjector>(pfes_->GetComm());
  for (int i = 0; i < projector_block_->Size(); i++) {
    const Vector& b2 = projector_block_->Basis(i);
    Vector b3(split_offsets_[3]);
    b3 = 0.0;
    for (int k = 0; k < nu; k++) b3[k] = b2[k];
    for (int k = 0; k < nphi; k++) b3[nu + np + k] = b2[nu + k];
    split_proj_->Add(b3);
  }
  split_proj_op_ = std::make_unique<ProjectedOperator>(*split_op_, *split_proj_);
  split_proj_prec_ = std::make_unique<ProjectedSolver>(*split_proj_);
  split_proj_prec_->SetSolver(*split_prec_);
  split_minres_ = std::make_unique<MINRESSolver>(pfes_->GetComm());
  split_minres_->SetOperator(*split_proj_op_);
  split_minres_->SetPreconditioner(*split_proj_prec_);
  split_minres_->SetRelTol(rel_tol_);
  split_minres_->SetAbsTol(0.0);
  split_minres_->SetMaxIter(10000);
  split_minres_->SetPrintLevel(print_level_);
  split_minres_->iterative_mode = true;
  split_outer_ = std::make_unique<ProjectedSolver>(*split_proj_);
  split_outer_->SetSolver(*split_minres_);
  split_outer_->iterative_mode = true;
  if (!split_X_ || split_X_->Size() != split_offsets_[3]) {
    split_X_ = std::make_unique<BlockVector>(split_offsets_);
    *split_X_ = 0.0;
  }
  split_B_ = std::make_unique<BlockVector>(split_offsets_);
#else
  (void)A;
  MFEM_ABORT("Pressure split (gravitating): parallel builds only.");
#endif
}

bool LinearQuasiStaticMixedSelfGravitatingProblem::SolveSplitBlock(
    const Vector& B, Vector& X) {
  split_B_->GetBlock(0) = B;
  split_B_->GetBlock(1) = 0.0;
  split_B_->GetBlock(2) = B_phi_;
  bool ok = true;
  if (!SetWarmStartTolerance(*split_minres_, *split_proj_prec_, *split_B_)) {
    X = 0.0;
    Phi_true_ = 0.0;
    *split_X_ = 0.0;
    ok = WarmStartZeroLoad();
  } else {
    split_outer_->Mult(*split_B_, *split_X_);
    ok = split_minres_->GetConverged();
    outer_its_ = split_minres_->GetNumIterations();
  }
  NoteIterations(outer_its_);
  X = split_X_->GetBlock(0);
  projector_u_->Project(X);
  Phi_true_ = split_X_->GetBlock(2);
  return ok;
}

void LinearQuasiStaticMixedSelfGravitatingProblem::ConfigureFluidOperator(
    const Array<int>& marker, Coefficient& mu, real_t epsilon,
    GaugePenalty form, Diffeomorphism* map) {
  MFEM_VERIFY(fluids_.empty(),
              "SetFluid: the gauged formulation carries the fluid "
              "inside the displacement SubMesh; construct the problem "
              "without FluidRegions.");
  LinearQuasiStaticProblemBase::ConfigureFluidOperator(marker, mu, epsilon,
                                                       form, map);
}

namespace {

// y = P (M (P x)): with P symmetric positive and M SPD this is an SPD
// preconditioner. Used as the Murphy-Golub-Wathen multiplier-slot
// approximation (A Qt^{-1} A)^{-1} ~ P(A) * Qt * P(A) of the gauge-KKT
// saddle, with Qt the (A + Q) proxy of the regularised primal block.
class SymmetricProductSolver : public Solver {
 public:
  SymmetricProductSolver(const Solver& P, const Operator& M)
      : Solver(M.Height()), P_(&P), M_(&M), t1_(M.Height()),
        t2_(M.Height()) {}
  void SetOperator(const Operator&) override {}
  void Mult(const Vector& x, Vector& y) const override {
    P_->Mult(x, t1_);
    M_->Mult(t1_, t2_);
    P_->Mult(t2_, y);
  }

 private:
  const Solver* P_;
  const Operator* M_;
  mutable Vector t1_, t2_;
};

}  // namespace

void LinearQuasiStaticMixedSelfGravitatingProblem::EnableGaugeKKT(
    const Array<int>& fluid_marker, Coefficient& mu_gauge, bool mgw_prec) {
  MFEM_VERIFY(type_ != SolverType::SchurCG,
              "EnableGaugeKKT: block organisation only.");
  gauge_kkt_ = true;
  kkt_mgw_ = mgw_prec;
  // Unit-scale penalty: the base then assembles Q_ itself and
  // A_solve_ = A + Q, whose preconditioner the KKT diagonal slots
  // reuse; zero refinements (the KKT solve needs none). The gauge
  // form is assembled WITHOUT an equilibrium mapping by design: the
  // gauge-KKT path is an unmapped instrument of this class, and no
  // mapped configuration reaches it.
  GaugePenaltyOptions o;
  o.epsilon = 1.0;
  o.refinements = 0;
  SetFluid(fluid_marker, mu_gauge, o);
}

void LinearQuasiStaticMixedSelfGravitatingProblem::SetupKKTGauge() {
  const int nu = offsets_[1] - offsets_[0];
  const int nphi = offsets_[2] - offsets_[1];
  offsets_kkt4_.SetSize(5);
  offsets_kkt4_[0] = 0;
  offsets_kkt4_[1] = nu;
  offsets_kkt4_[2] = nphi;
  offsets_kkt4_[3] = nu;
  offsets_kkt4_[4] = nphi;
  offsets_kkt4_.PartialSum();

  // [ Q 0 | A ] with the CLEAN physical blocks (A_, not the penalised
  // [ 0 0 |   ]  A_solve_) in the constraint rows and columns.
  // [  A  | 0 ]
  block_op_kkt4_ = std::make_unique<BlockOperator>(offsets_kkt4_);
  Operator* Auu = A_.Ptr();
  block_op_kkt4_->SetBlock(0, 0, GaugeQ().Ptr());
  block_op_kkt4_->SetBlock(0, 2, Auu);
  block_op_kkt4_->SetBlock(0, 3, const_cast<Operator*>(C_op_));
  block_op_kkt4_->SetBlock(1, 2, const_cast<Operator*>(Ct_op_));
  block_op_kkt4_->SetBlock(1, 3, A_phiphi_);
  block_op_kkt4_->SetBlock(2, 0, Auu);
  block_op_kkt4_->SetBlock(2, 1, const_cast<Operator*>(C_op_));
  block_op_kkt4_->SetBlock(3, 0, const_cast<Operator*>(Ct_op_));
  block_op_kkt4_->SetBlock(3, 1, A_phiphi_);

  // Null pairs: each coupled-system pair appears in the primal slots
  // and, independently, in the multiplier slots (v shares A's kernel).
#ifdef MFEM_USE_MPI
  if (pfes_) {
    projector_kkt4_ = std::make_unique<NullSpaceProjector>(pfes_->GetComm());
  } else
#endif
  {
    projector_kkt4_ = std::make_unique<NullSpaceProjector>();
  }
  {
    const int n2 = offsets_[2];
    BlockVector nb(offsets_kkt4_);
    for (int i = 0; i < projector_block_->Size(); i++) {
      const Vector& b = projector_block_->Basis(i);
      nb = 0.0;
      for (int j = 0; j < n2; j++) {
        nb(j) = b(j);
      }
      projector_kkt4_->Add(nb);
      nb = 0.0;
      for (int j = 0; j < n2; j++) {
        nb(n2 + j) = b(j);
      }
      projector_kkt4_->Add(nb);
    }
  }

  // Clean-A preconditioner for the MGW composite of the v_u slot:
  // (A Qt^{-1} A)^{-1} = A^{-1} Qt A^{-1} ~ P(A) (A+Q) P(A), with the
  // (A+Q) matrix available as the solve operator of the unit-scale
  // gauged assembly.
#ifdef MFEM_USE_MPI
  if (pfes_) {
    auto amg = std::make_unique<HypreBoomerAMG>(*A_.As<HypreParMatrix>());
    detail::SetSystemsAMGOptions(*amg, *fes_);
    amg->SetPrintLevel(0);
    prec_clean_u_ = std::move(amg);
  } else
#endif
  {
    prec_clean_u_ = std::make_unique<GSSmoother>(*A_.As<SparseMatrix>());
  }
  prec_vu_ =
      std::make_unique<SymmetricProductSolver>(*prec_clean_u_, *A_solve_.Ptr());

  block_prec_kkt4_ =
      std::make_unique<BlockDiagonalPreconditioner>(offsets_kkt4_);
  block_prec_kkt4_->SetDiagonalBlock(0, prec_.get());
  block_prec_kkt4_->SetDiagonalBlock(1, prec_phi_.get());
  // The MGW composite needs component inverses of AMG grade; with
  // smoother-grade P it DEGRADES the solve (measured serially) and is
  // therefore opt-in.
  block_prec_kkt4_->SetDiagonalBlock(2,
                                     kkt_mgw_ ? prec_vu_.get() : prec_.get());
  block_prec_kkt4_->SetDiagonalBlock(3, prec_phi_.get());

#ifdef MFEM_USE_MPI
  if (pfes_) {
    minres_kkt4_ = std::make_unique<MINRESSolver>(pfes_->GetComm());
  } else
#endif
  {
    minres_kkt4_ = std::make_unique<MINRESSolver>();
  }
  projected_op_kkt4_ =
      std::make_unique<ProjectedOperator>(*block_op_kkt4_, *projector_kkt4_);
  minres_kkt4_->SetOperator(*projected_op_kkt4_);
  projected_prec_kkt4_ = std::make_unique<ProjectedSolver>(*projector_kkt4_);
  projected_prec_kkt4_->SetSolver(*block_prec_kkt4_);
  minres_kkt4_->SetPreconditioner(*projected_prec_kkt4_);
  minres_kkt4_->SetRelTol(rel_tol_);
  minres_kkt4_->SetAbsTol(0.0);
  minres_kkt4_->SetMaxIter(30000);
  minres_kkt4_->SetPrintLevel(print_level_);
  minres_kkt4_->iterative_mode = true;

  projected_kkt4_ = std::make_unique<ProjectedSolver>(*projector_kkt4_);
  projected_kkt4_->SetSolver(*minres_kkt4_);
  projected_kkt4_->iterative_mode = true;

  if (!Xk4_ || Xk4_->Size() != offsets_kkt4_.Last()) {
    Xk4_ = std::make_unique<BlockVector>(offsets_kkt4_);
    *Xk4_ = 0.0;
  }
  Bk4_ = std::make_unique<BlockVector>(offsets_kkt4_);
}

std::pair<real_t, real_t>
LinearQuasiStaticMixedSelfGravitatingProblem::KKTResiduals() const {
  MFEM_VERIFY(gauge_kkt_ && Xk4_ && Bk4_, "KKTResiduals: no KKT solve yet.");
  BlockVector r(offsets_kkt4_);
  block_op_kkt4_->Mult(*Xk4_, r);
  r -= *Bk4_;
  real_t prim = 0.0, prim_f = 0.0, stat = 0.0, qun = 0.0;
  for (int b : {2, 3}) {
    prim += r.GetBlock(b) * r.GetBlock(b);
    prim_f += Bk4_->GetBlock(b) * Bk4_->GetBlock(b);
  }
  for (int b : {0, 1}) {
    stat += r.GetBlock(b) * r.GetBlock(b);
  }
  Vector qu(offsets_kkt4_[1]);
  GaugeQ().Ptr()->Mult(Xk4_->GetBlock(0), qu);
  qun = qu * qu;
  return {std::sqrt(prim / std::max(prim_f, real_t{1e-300})),
          std::sqrt(stat / std::max(qun, real_t{1e-300}))};
}


bool LinearQuasiStaticMixedSelfGravitatingProblem::SolveLinearSystem(
    const Vector& B_in, Vector& X) {
  if (!sea_enabled_ && !rot_enabled_ && !level_enabled_ &&
      !profile_enabled_) {
    return SolveUnbordered(B_in, X);
  }
  // The bordered solve:
  // with y = (Phi_g[, omega]) the system is
  //   [K  B; B^T  Db] [x; y] = [b; r],
  // K the (water-modified) operator, the border columns
  //   B = [c_Phi, (L_k - c^psi_k)...]
  // (c_Phi the Phi_g column, L_k the centrifugal coupling = the tidal
  // operators applied to the unit potential psi_k, c^psi_k the water's
  // psi column), and the dense block
  //   Db = [[-m, m^psi], [m^psi, D + P - Pw]].
  // Block elimination: K Y_j = B_j (psi_ masked, B_phi_ swapped per
  // column), then (Db - B^T Y) y = r - B^T x0 and x = x0 - Y y.
  const int ns = sea_enabled_ ? 1 : 0;
  const int nw = rot_enabled_ ? static_cast<int>(rot_psi_.size()) : 0;
  const int nb0 = ns + nw;
  int nl = 0;
  for (const auto& L : level_) {
    nl += L.size;
  }
  for (const auto& P : profile_) {
    nl += P.size;
  }
  const int nb = nb0 + nl;

  // The border columns.
  std::vector<Vector> Bu(nb), Bphi(nb);
  if (sea_enabled_) {
    Bu[0] = sea_cu_;
    Bphi[0] = sea_cphi_;
  }
  if (rot_enabled_) {
    EnsureOperator();
    // The rotation columns and the psi-psi fluid block do not depend on the
    // load: rebuilt only when the operator or the water data change.
    if (rot_cache_version_ != OperatorVersion()) {
      rot_Bu_.assign(nw, Vector());
      rot_Bphi_.assign(nw, Vector());
      rot_TT_.SetSize(nw);
      rot_TT_ = 0.0;
      auto psig = detail::MakeGridFunction(fes_phi_);
      std::vector<Vector> Psi(nw, Vector(fes_phi_->GetTrueVSize()));
      for (int k = 0; k < nw; k++) {
        psig->ProjectCoefficient(*rot_psi_[k]);
        psig->GetTrueDofs(Psi[k]);
        rot_Bu_[k].SetSize(fes_->GetTrueVSize());
        C_op_->Mult(Psi[k], rot_Bu_[k]);
        rot_Bphi_[k].SetSize(fes_phi_->GetTrueVSize());
        rot_Bphi_[k] = 0.0;
        if (!fluids_.empty()) {
          M_fluid_.Ptr()->Mult(Psi[k], rot_Bphi_[k]);
        }
      }
      if (!fluids_.empty()) {
        // psi_k . M_F psi_j is symmetric: each pair evaluated once.
        for (int k = 0; k < nw; k++) {
          for (int j = k; j < nw; j++) {
            rot_TT_(k, j) = rot_TT_(j, k) = Dot(Psi[k], rot_Bphi_[j]);
          }
        }
      }
      if (sea_enabled_) {
        for (int k = 0; k < nw; k++) {
          rot_Bu_[k] -= rot_cpsi_u_[k];
          rot_Bphi_[k] -= rot_cpsi_phi_[k];
        }
      }
      // The border's centrifugal cross-block (the closure's omega
      // columns): each nu row reads the level means of psi_k through
      // the SAME pairing as the potential — the discrete
      // int N_i(Phi0) psi_k dV, the nu column against the psi
      // interpolant — and the omega rows gain the transposes by the
      // symmetry of the functional. This is the -f' part of the fluid's inertia
      // perturbation that the reduction alone lacks.
      rot_level_nu_.clear();
      for (const auto& L : level_) {
        DenseMatrix M(L.n + 1, nw);
        for (int i = 0; i <= L.n; i++) {
          for (int k = 0; k < nw; k++) {
            M(i, k) = Dot(L.nu_phi[i], Psi[k]);
          }
        }
        rot_level_nu_.push_back(M);
      }
      // The profile border's cross-block: the centrifugal potential
      // enters the border's rows as the potential does, through the
      // same columns.
      rot_profile_.clear();
      for (const auto& P : profile_) {
        DenseMatrix M(P.size, nw);
        for (int i = 0; i < P.size; i++) {
          for (int k = 0; k < nw; k++) {
            M(i, k) = Dot(P.phi_cols[i], Psi[k]);
          }
        }
        rot_profile_.push_back(M);
      }
      rot_cache_version_ = OperatorVersion();
    }
    for (int k = 0; k < nw; k++) {
      Bu[ns + k] = rot_Bu_[k];
      Bphi[ns + k] = rot_Bphi_[k];
    }
  }

  // The dense block and the border rhs.
  DenseMatrix Db(nb);
  Db = 0.0;
  Vector r(nb);
  r = 0.0;
  if (sea_enabled_) {
    Db(0, 0) = -sea_m_;
    r[0] = sea_Sd_ + border_r0_add_;
  }
  if (rot_enabled_) {
    for (int k = 0; k < nw; k++) {
      r[ns + k] = rot_r_[k];
      if (border_rot_add_.Size() == nw) {
        r[ns + k] += border_rot_add_[k];
      }
      for (int j = 0; j < nw; j++) {
        Db(ns + k, ns + j) = rot_D_(k, j) + rot_TT_(k, j);
        if (sea_enabled_) {
          Db(ns + k, ns + j) -= rot_Pw_(k, j);
        }
      }
      if (sea_enabled_) {
        Db(0, ns + k) = Db(ns + k, 0) = rot_mpsi_[k];
      }
    }
  }

  // The level borders (SetLevelBorder): the nu unknowns couple to the
  // potential, the wall multipliers to the solid, the rest only within
  // the 1-D block; their columns are zero and the engine skips them.
  if (level_enabled_) {
    int off = nb0;
    int lr = 0;
    for (const auto& L : level_) {
      for (int j = 0; j < L.size; j++) {
        Bu[off + j].SetSize(fes_->GetTrueVSize());
        Bu[off + j] = 0.0;
        Bphi[off + j].SetSize(fes_phi_->GetTrueVSize());
        Bphi[off + j] = 0.0;
      }
      for (int k = 0; k <= L.n; k++) {
        Bphi[off + L.onu + k] = L.nu_phi[k];
      }
      for (size_t w = 0; w < L.wall_u.size(); w++) {
        Bu[off + L.ol + static_cast<int>(w)] = L.wall_u[w];
      }
      for (int i = 0; i < L.size; i++) {
        for (int j = 0; j < L.size; j++) {
          Db(off + i, off + j) = L.Db(i, j);
        }
      }
      // The border's own rows' data (AddLevelBorderForce), in its local
      // ordering.
      if (lr < static_cast<int>(level_add_.size()) &&
          level_add_[lr].Size() == L.size) {
        for (int j = 0; j < L.size; j++) {
          r[off + j] += level_add_[lr][j];
        }
      }
      if (rot_enabled_) {
        const DenseMatrix& M = rot_level_nu_[lr];
        for (int k = 0; k < nw; k++) {
          for (int i = 0; i <= L.n; i++) {
            Db(off + L.onu + i, ns + k) = M(i, k);
            Db(ns + k, off + L.onu + i) = M(i, k);
          }
        }
      }
      off += L.size;
      lr++;
    }
  }

  // The profile borders (SetProfileBorder): every unknown couples to
  // the potential and to the solid. An applied potential enters the
  // rows with the potential unknown, so it is moved to the right.
  if (profile_enabled_) {
    int off = nb0;
    int pr = 0;
    for (const auto& P : profile_) {
      for (int j = 0; j < P.size; j++) {
        Bu[off + j] = P.u_cols[j];
        Bphi[off + j] = P.phi_cols[j];
        for (int i = 0; i < P.size; i++) {
          Db(off + i, off + j) = P.Db(i, j);
        }
        if (psi_) {
          r[off + j] -= Dot(P.phi_cols[j], Psi_true_);
        }
      }
      if (rot_enabled_) {
        const DenseMatrix& M = rot_profile_[pr];
        for (int k = 0; k < nw; k++) {
          for (int i = 0; i < P.size; i++) {
            Db(off + i, ns + k) = M(i, k);
            Db(ns + k, off + i) = M(i, k);
          }
        }
      }
      off += P.size;
      pr++;
    }
  }

  if (picard_border_) {
    bool converged = false;
    if (!SolveBorderedPicard(Bu, Bphi, Db, r, B_in, X, converged)) {
      return false;  // a base solve failed
    }
    if (converged) {
      return true;
    }
    // The loop gain did not contract within the pass cap (possible as
    // the moments approach neutrality): fall back to the elimination.
    picard_passes_ = -1;
    bool root = true;
#ifdef MFEM_USE_MPI
    if (pfes_) {
      root = pfes_->GetMyRank() == 0;
    }
#endif
    if (root) {
      mfem::out << "SetPicardBorder WARNING: no contraction to " << picard_tol_
                << " in " << picard_max_
                << " passes; falling back to the border elimination.\n";
    }
  }

  if (monolithic_border_) {
    MFEM_VERIFY(type_ != SolverType::SchurCG && !gauge_kkt_ && !mass_gauge_,
                "SetMonolithicBorder: the plain BlockMINRES/BlockCG path "
                "only (experimental).");
    return SolveBorderedMonolithic(Bu, Bphi, Db, r, B_in, X);
  }

  // Base solve, then the shared elimination engine: one solve per
  // border column, cached across solves with an unchanged operator
  // (the viscoelastic stepping economy) and only re-solved when the
  // operator changed or a tighter tolerance is demanded than they were
  // built at. The column solve swaps the raw potential-row data in
  // (psi masked, compatibility fix applied) — the class-side
  // conventions live in this callback, the algebra in the engine.
  bool ok = SolveUnbordered(B_in, X);
  if (!border_elim_) {
    border_elim_ = std::make_unique<BorderedElimination>(
        2,
        [this](const BorderedElimination::State& rhs,
               BorderedElimination::State& xs) {
          Vector Bphi_save(B_phi_);
          Coefficient* psi_save = psi_;
          psi_ = nullptr;
          Vector col(rhs[1]);
          if (GaugeBorderColumns()) {
            MakeCompatible(col);
          }
          B_phi_ = col;
          // A seeded state (the column's solution at the previous
          // operator version) is the initial guess; otherwise start cold.
          const bool seeded = xs[0].Size() == rhs[0].Size() &&
                              xs[1].Size() == Phi_true_.Size();
          if (!seeded) {
            xs[0].SetSize(rhs[0].Size());
            xs[0] = 0.0;
          } else if (type_ != SolverType::SchurCG && X_block_ &&
                     !gauge_kkt_) {
            X_block_->GetBlock(0) = xs[0];
            X_block_->GetBlock(1) = xs[1];
          }
          const bool converged = SolveUnbordered(rhs[0], xs[0]);
          xs[1] = Phi_true_;
          B_phi_ = Bphi_save;
          psi_ = psi_save;
          return converged;
        },
        [this](const Vector& a, const Vector& b) { return Dot(a, b); });
  }
  std::vector<BorderedElimination::State> columns(nb);
  for (int j = 0; j < nb; j++) {
    columns[j] = {Bu[j], Bphi[j]};
  }
  BorderedElimination::State xs = {X, Phi_true_};
  Vector y;
  // (With the sea border alone this reduces to Sherman-Morrison,
  // Phi_g = (c.x0 - Sd)/(m + c.y).)
  ok = border_elim_->Eliminate(columns, Db, r, OperatorVersion(), RelTol(),
                               xs, y) &&
       ok;
  phi_g_ = sea_enabled_ ? y[0] : 0.0;
  for (int k = 0; k < nw; k++) {
    omega_[k] = y[ns + k];
  }
  if (level_enabled_) {
    int off = nb0;
    for (auto& L : level_) {
      L.y.SetSize(L.size);
      for (int j = 0; j < L.size; j++) {
        L.y[j] = y[off + j];
      }
      off += L.size;
    }
  }
  if (profile_enabled_) {
    int off = nb0;
    for (auto& P : profile_) {
      P.y.SetSize(P.size);
      for (int j = 0; j < P.size; j++) {
        P.y[j] = y[off + j];
      }
      off += P.size;
    }
  }
  if (rot_enabled_) {
    static_cast<CentrifugalPotential*>(rot_psi_total_.get())
        ->SetAmplitudes(omega_);
  }
  X = xs[0];
  Phi_true_ = xs[1];
  // The column solves distributed their own potentials, so redistribute
  // the combined field.
  DistributePotential(Phi_true_);
  return ok;
}

bool LinearQuasiStaticMixedSelfGravitatingProblem::SolveBorderedPicard(
    const std::vector<Vector>& Bu, const std::vector<Vector>& Bphi,
    const DenseMatrix& Db, const Vector& r, const Vector& B_in, Vector& X,
    bool& converged) {
  // Block Gauss-Seidel on [K B; B^T Db]: K x = b - B y with the current
  // border scalars, then Db y = r - B^T x. Each pass is one
  // warm-started base solve; the contraction is the physical loop gain
  // rho(Db^{-1} B^T K^{-1} B). The scalars start from the previous
  // Solve() (phi_g_, omega_), so successive solves of a time
  // integration enter far down the contraction.
  const int nb = static_cast<int>(Bu.size());
  const int ns = sea_enabled_ ? 1 : 0;
  const int nw = nb - ns;
  picard_passes_ = 0;
  converged = false;

  Vector y(nb), g(nb), rhs_y(nb);
  if (ns) {
    y[0] = phi_g_;
  }
  for (int k = 0; k < nw; k++) {
    y[ns + k] = omega_.Size() == nw ? omega_[k] : 0.0;
  }
  DenseMatrix Db_f(Db);
  DenseMatrixInverse Db_inv(Db_f);

  // Anderson mixing on the scalar fixed point y -> G(y): the map is
  // AFFINE in the nb border scalars, so the mixing (GMRES on the
  // nb-dimensional Schur system, one base solve per matvec) terminates
  // in about nb + 1 passes regardless of the plain loop gain — plain
  // Gauss-Seidel stalls at near-neutral moments, where the gain
  // reaches 1 — while a warm-started solve still stops after the one
  // pass that verifies its residual. The difference pairs are NOT
  // recycled across solves: measured, the warm-start-tolerance noise
  // of nearly-converged pairs pollutes later solves, and at a frozen
  // operator the elimination's exactly-probed cached columns are the
  // better algorithm anyway — this route targets the
  // operator-changing regimes.
  const int depth = nb + 1;
  Vector f(nb);
  std::vector<Vector> dY, dF;
  Vector prev_y(nb), prev_f(nb);
  bool have_prev = false;
  auto anderson_next = [&]() {
    if (have_prev) {
      Vector dy(nb), df(nb);
      for (int c = 0; c < nb; c++) {
        dy[c] = y[c] - prev_y[c];
        df[c] = f[c] - prev_f[c];
      }
      if (df.Norml2() > 0.0) {
        dY.push_back(dy);
        dF.push_back(df);
        while (static_cast<int>(dY.size()) > depth) {
          dY.erase(dY.begin());
          dF.erase(dF.begin());
        }
      }
    }
    prev_y = y;
    prev_f = f;
    have_prev = true;
    const int m = static_cast<int>(dY.size());
    if (m == 0) {
      y = g;
      return;
    }
    // min ||f - sum_j a_j dF_j||, then y <- g - sum_j a_j (dY_j + dF_j)
    // (Anderson type II in differences; dG = dY + dF).
    DenseMatrix N(m);
    Vector rhs(m), alpha(m);
    for (int i = 0; i < m; i++) {
      for (int j = i; j < m; j++) {
        const real_t v = dF[i] * dF[j];
        N(i, j) = v;
        N(j, i) = v;
      }
      rhs[i] = dF[i] * f;
    }
    for (int i = 0; i < m; i++) {
      N(i, i) += 1e-12 * (N(i, i) + 1.0);  // near-collinearity guard
    }
    DenseMatrixInverse Ninv(N);
    Ninv.Mult(rhs, alpha);
    y = g;
    for (int j = 0; j < m; j++) {
      for (int c = 0; c < nb; c++) {
        y[c] -= alpha[j] * (dY[j][c] + dF[j][c]);
      }
    }
  };

  const Vector Bphi_save(B_phi_);
  Vector bu_mod(B_in.Size()), col(B_phi_.Size());
  bool ok = true;
  for (int k = 0; k < picard_max_; k++) {
    bu_mod = B_in;
    col = 0.0;
    for (int j = 0; j < nb; j++) {
      bu_mod.Add(-y[j], Bu[j]);
      col.Add(y[j], Bphi[j]);
    }
    // The 2-D compatibility fix on the summed border load, as the
    // elimination applies it per column (linear, so equivalent).
    if (GaugeBorderColumns()) {
      MakeCompatible(col);
    }
    B_phi_ = Bphi_save;
    B_phi_ -= col;
    ok = SolveUnbordered(bu_mod, X);
    if (!ok) {
      break;
    }
    picard_passes_++;
    // The plain update from the dense rows, and the fixed-point
    // residual it implies for the CURRENT pass.
    for (int i = 0; i < nb; i++) {
      rhs_y[i] = r[i] - Dot(Bu[i], X) - Dot(Bphi[i], Phi_true_);
    }
    Db_inv.Mult(rhs_y, g);
    real_t df = 0.0, ymax = 0.0;
    for (int i = 0; i < nb; i++) {
      f[i] = g[i] - y[i];
      df = std::max(df, std::abs(f[i]));
      ymax = std::max(ymax, std::abs(g[i]));
    }
    if (df <= picard_tol_ * std::max(ymax, real_t{1e-300})) {
      y = g;  // row-2-exact for the returned state
      converged = true;
      break;
    }
    anderson_next();
  }
  B_phi_ = Bphi_save;
  if (!ok || !converged) {
    return ok;  // SolveLinearSystem falls back to the elimination
  }

  phi_g_ = sea_enabled_ ? y[0] : 0.0;
  for (int k = 0; k < nw; k++) {
    omega_[k] = y[ns + k];
  }
  if (rot_enabled_) {
    static_cast<CentrifugalPotential*>(rot_psi_total_.get())
        ->SetAmplitudes(omega_);
  }
  DistributePotential(Phi_true_);
  return true;
}

namespace {

/** The bordered block system [A2 B; B^T Db] as one operator over the
 * monolithic vector (u, phi | y): A2 is the (projected) two-block
 * operator, the columns are pre-projected, and the nb border scalars
 * live on rank 0 alone so the solver's global inner products count them
 * once; every rank keeps the current y by a broadcast per apply. */
class BorderedBlockOperator : public Operator {
 public:
  BorderedBlockOperator(const Operator& A2, const std::vector<Vector>& cols,
                        const DenseMatrix& Db, int rank, bool parallel,
                        const mfem::FiniteElementSpace* fes)
      : Operator(A2.Height() + (rank == 0 ? Db.Height() : 0)),
        A2_(A2),
        cols_(cols),
        Db_(Db),
        n2_(A2.Height()),
        nb_(Db.Height()),
        rank_(rank),
        parallel_(parallel),
        y_(Db.Height()),
        dots_(Db.Height()) {
#ifdef MFEM_USE_MPI
    if (parallel_) {
      comm_ = static_cast<const ParFiniteElementSpace*>(fes)->GetComm();
    }
#else
    (void)fes;
#endif
  }

  void Mult(const Vector& x, Vector& out) const override {
    const Vector x2(const_cast<real_t*>(x.GetData()), n2_);
    Vector out2(out.GetData(), n2_);
    // The border scalars, known to every rank.
    for (int j = 0; j < nb_; j++) {
      y_[j] = rank_ == 0 ? x[n2_ + j] : 0.0;
    }
#ifdef MFEM_USE_MPI
    if (parallel_) {
      MPI_Bcast(y_.HostReadWrite(), nb_, MPITypeMap<real_t>::mpi_type, 0, comm_);
    }
#endif
    A2_.Mult(x2, out2);
    for (int j = 0; j < nb_; j++) {
      out2.Add(y_[j], cols_[j]);
      dots_[j] = cols_[j] * x2;
    }
#ifdef MFEM_USE_MPI
    if (parallel_) {
      MPI_Allreduce(MPI_IN_PLACE, dots_.HostReadWrite(), nb_,
                    MPITypeMap<real_t>::mpi_type, MPI_SUM, comm_);
    }
#endif
    if (rank_ == 0) {
      for (int i = 0; i < nb_; i++) {
        real_t v = dots_[i];
        for (int j = 0; j < nb_; j++) {
          v += Db_(i, j) * y_[j];
        }
        out[n2_ + i] = v;
      }
    }
  }

 private:
  const Operator& A2_;
  const std::vector<Vector>& cols_;
  const DenseMatrix& Db_;
  int n2_, nb_, rank_;
  bool parallel_;
#ifdef MFEM_USE_MPI
  MPI_Comm comm_ = MPI_COMM_NULL;
#endif
  mutable Vector y_, dots_;
};

/** |S| of a small symmetric matrix by cyclic Jacobi: MINRES needs an
 * SPD preconditioner, and the border Schur block is indefinite, so its
 * absolute value V |Lambda| V^T is the standard surrogate. */
DenseMatrix SymmetricAbs(const DenseMatrix& S) {
  const int n = S.Height();
  DenseMatrix A(S), V(n);
  V = 0.0;
  for (int i = 0; i < n; i++) {
    V(i, i) = 1.0;
  }
  for (int sweep = 0; sweep < 30; sweep++) {
    real_t off = 0.0;
    for (int pp = 0; pp < n; pp++) {
      for (int q = pp + 1; q < n; q++) {
        off += A(pp, q) * A(pp, q);
      }
    }
    if (off < 1e-30 * A.FNorm2()) {
      break;
    }
    for (int pp = 0; pp < n; pp++) {
      for (int q = pp + 1; q < n; q++) {
        if (A(pp, q) == 0.0) {
          continue;
        }
        const real_t theta = (A(q, q) - A(pp, pp)) / (2.0 * A(pp, q));
        const real_t t = (theta >= 0 ? 1.0 : -1.0) /
                         (std::abs(theta) +
                          std::sqrt(theta * theta + 1.0));
        const real_t cth = 1.0 / std::sqrt(t * t + 1.0), sth = t * cth;
        for (int k = 0; k < n; k++) {
          const real_t akp = A(k, pp), akq = A(k, q);
          A(k, pp) = cth * akp - sth * akq;
          A(k, q) = sth * akp + cth * akq;
        }
        for (int k = 0; k < n; k++) {
          const real_t apk = A(pp, k), aqk = A(q, k);
          A(pp, k) = cth * apk - sth * aqk;
          A(q, k) = sth * apk + cth * aqk;
          const real_t vkp = V(k, pp), vkq = V(k, q);
          V(k, pp) = cth * vkp - sth * vkq;
          V(k, q) = sth * vkp + cth * vkq;
        }
      }
    }
  }
  DenseMatrix out(n);
  out = 0.0;
  for (int i = 0; i < n; i++) {
    for (int j = 0; j < n; j++) {
      for (int k = 0; k < n; k++) {
        out(i, j) += V(i, k) * std::abs(A(k, k)) * V(j, k);
      }
    }
  }
  return out;
}

/** diag(P2, |S~|^{-1}): the two-block preconditioner on (u, phi) and the
 * dense preconditioner-probed border Schur complement on y (its
 * absolute value: MINRES needs SPD). */
class BorderedBlockPreconditioner : public Solver {
 public:
  BorderedBlockPreconditioner(const Solver& P2, const DenseMatrix& Sb,
                              int rank)
      : Solver(P2.Height() + (rank == 0 ? Sb.Height() : 0)),
        P2_(P2),
        Sabs_(SymmetricAbs(Sb)),
        Sinv_(Sabs_),
        n2_(P2.Height()),
        nb_(Sb.Height()),
        rank_(rank) {}

  void SetOperator(const Operator&) override {}

  void Mult(const Vector& x, Vector& out) const override {
    const Vector x2(const_cast<real_t*>(x.GetData()), n2_);
    Vector out2(out.GetData(), n2_);
    P2_.Mult(x2, out2);
    if (rank_ == 0 && nb_ > 0) {
      Vector xb(const_cast<real_t*>(x.GetData()) + n2_, nb_);
      Vector ob(out.GetData() + n2_, nb_);
      Sinv_.Mult(xb, ob);
    }
  }

 private:
  const Solver& P2_;
  DenseMatrix Sabs_;
  DenseMatrixInverse Sinv_;
  int n2_, nb_, rank_;
};

}  // namespace

bool LinearQuasiStaticMixedSelfGravitatingProblem::SolveBorderedMonolithic(
    const std::vector<Vector>& Bu, const std::vector<Vector>& Bphi,
    const DenseMatrix& Db, const Vector& r, const Vector& B_in, Vector& X) {
  EnsureOperator();
  const int nb = Db.Height();
  const int n2 = offsets_[2];
  int rank = 0;
#ifdef MFEM_USE_MPI
  if (IsParallel()) {
    MPI_Comm_rank(static_cast<ParFiniteElementSpace*>(fes_)->GetComm(),
                  &rank);
  }
#endif
  const FiniteElementSpace* dfes = fes_;

  // The columns as projected two-block vectors (compatibility applied to
  // the potential parts, as the elimination does).
  std::vector<Vector> cols(nb);
  for (int j = 0; j < nb; j++) {
    cols[j].SetSize(n2);
    Vector cu(cols[j].GetData(), offsets_[1]);
    Vector cphi(cols[j].GetData() + offsets_[1], offsets_[2] - offsets_[1]);
    cu = Bu[j];
    Vector col(Bphi[j]);
    if (GaugeBorderColumns()) {
      MakeCompatible(col);
    }
    cphi = col;
    projector_block_->Project(cols[j]);
  }

  // Symmetric equilibration of the border: the scalars' natural scales
  // sit orders away from the field rows' (inertia entries O(C) against
  // field columns O(coupling)), so an unscaled global residual
  // tolerance leaves the border rows' errors large against their own
  // scale — percent-grade omega on the near-cancelling 2-D spin row.
  // Scaling column j by s_j = 1/max(|col_j|, sqrt(|Db_jj|)) keeps the
  // system symmetric and puts every border row at unit scale; the
  // solution scalars are y_j = s_j y'_j.
  Vector bscale(nb);
  DenseMatrix Dbs(Db);
  Vector rs(r);
  for (int j = 0; j < nb; j++) {
    real_t cn2 = cols[j] * cols[j];
#ifdef MFEM_USE_MPI
    if (IsParallel()) {
      MPI_Allreduce(MPI_IN_PLACE, &cn2, 1, MPITypeMap<real_t>::mpi_type,
                    MPI_SUM,
                    static_cast<ParFiniteElementSpace*>(fes_)->GetComm());
    }
#endif
    const real_t scale =
        std::max(std::sqrt(cn2), std::sqrt(std::abs(Db(j, j))));
    // A border scalar with no field column and no diagonal (a
    // constraint row coupled only off-diagonally, e.g. the level
    // border's s rows on a uniform core) keeps unit scale.
    bscale[j] = scale > 0.0 ? 1.0 / scale : 1.0;
    cols[j] *= bscale[j];
    rs[j] *= bscale[j];
  }
  for (int i = 0; i < nb; i++) {
    for (int j = 0; j < nb; j++) {
      Dbs(i, j) *= bscale[i] * bscale[j];
    }
  }

  // The border block of the preconditioner: the preconditioner-probed
  // Schur complement S~ = Db - B^T P^{-1} B — the cancellation structure
  // of the exact border Schur at preconditioner grade, for a handful of
  // preconditioner applications (no solves).
  DenseMatrix Sb(nb);
  {
    Vector z(n2);
    for (int j = 0; j < nb; j++) {
      projected_prec_->Mult(cols[j], z);
      for (int i = 0; i < nb; i++) {
        real_t d = cols[i] * z;
#ifdef MFEM_USE_MPI
        if (IsParallel()) {
          MPI_Allreduce(MPI_IN_PLACE, &d, 1, MPITypeMap<real_t>::mpi_type,
                        MPI_SUM,
                        static_cast<ParFiniteElementSpace*>(fes_)->GetComm());
        }
#endif
        Sb(i, j) = Dbs(i, j) - d;
      }
    }
  }

  BorderedBlockOperator op(*projected_op_, cols, Dbs, rank, IsParallel(),
                           dfes);
  BorderedBlockPreconditioner prec(*projected_prec_, Sb, rank);

  // The monolithic right-hand side and iterate.
  const int nloc = n2 + (rank == 0 ? nb : 0);
  Vector rhs(nloc), sol(nloc);
  {
    Vector r2(rhs.GetData(), n2);
    Vector ru(r2.GetData(), offsets_[1]);
    Vector rphi(r2.GetData() + offsets_[1], offsets_[2] - offsets_[1]);
    B_eff_ = B_in;
    if (psi_) {
      B_eff_ -= tidal_u_;
    }
    ru = B_eff_;
    rphi = B_phi_;
    projector_block_->Project(r2);
    if (rank == 0) {
      for (int j = 0; j < nb; j++) {
        rhs[n2 + j] = rs[j];
      }
    }
  }
  sol = 0.0;

  std::unique_ptr<MINRESSolver> minres;
#ifdef MFEM_USE_MPI
  if (IsParallel()) {
    minres = std::make_unique<MINRESSolver>(
        static_cast<ParFiniteElementSpace*>(fes_)->GetComm());
  } else
#endif
  {
    minres = std::make_unique<MINRESSolver>();
  }
  minres->SetRelTol(rel_tol_);
  minres->SetAbsTol(0.0);
  minres->SetMaxIter(10000);
  minres->SetPrintLevel(print_level_);
  minres->SetOperator(op);
  minres->SetPreconditioner(prec);
  // Iterative refinement on the TRUE residual: with the border Schur
  // preconditioner carrying the (physical) near-neutral directions,
  // MINRES's recurrence-tracked residual can drift from the true one
  // and report convergence at a stagnation floor; recomputing the
  // residual with the exact operator and re-solving for the correction
  // removes the floor at the cost of a short extra solve per pass.
  auto global_dot = [&](const Vector& a, const Vector& b) {
    real_t v = a * b;
#ifdef MFEM_USE_MPI
    if (IsParallel()) {
      MPI_Allreduce(MPI_IN_PLACE, &v, 1, MPITypeMap<real_t>::mpi_type,
                    MPI_SUM,
                    static_cast<ParFiniteElementSpace*>(fes_)->GetComm());
    }
#endif
    return v;
  };
  Vector res(rhs), dsol(nloc);
  const real_t rhs_norm = std::sqrt(global_dot(rhs, rhs));
  bool ok = false;
  outer_its_ = 0;
  for (int pass = 0; pass < 4; pass++) {
    dsol = 0.0;
    minres->Mult(res, dsol);
    sol += dsol;
    outer_its_ += minres->GetNumIterations();
    op.Mult(sol, res);
    res -= rhs;
    res.Neg();
    const real_t rn = std::sqrt(global_dot(res, res));
    ok = rn <= rel_tol_ * rhs_norm;
    if (ok) {
      break;
    }
  }
  NoteIterations(outer_its_);

  // The gauge: the operator is blind to the projected-out modes, so
  // the preconditioner's rounding lets the iterates drift along them
  // without any residual signature — project the solution back, as the
  // elimination path does.
  {
    Vector s2(sol.GetData(), n2);
    projector_block_->Project(s2);
  }

  // Unpack: fields, then the border scalars to every rank. The views
  // are named lvalues so the assignments COPY: an rvalue Vector view
  // would move-assign, leaving the caller's vector aliasing the dying
  // local `sol`.
  const Vector sol_u(sol.GetData(), offsets_[1]);
  const Vector sol_phi(sol.GetData() + offsets_[1],
                       offsets_[2] - offsets_[1]);
  X = sol_u;
  Phi_true_ = sol_phi;
  Vector y(nb);
  if (rank == 0) {
    for (int j = 0; j < nb; j++) {
      y[j] = bscale[j] * sol[n2 + j];
    }
  }
#ifdef MFEM_USE_MPI
  if (IsParallel()) {
    MPI_Bcast(y.HostReadWrite(), nb, MPITypeMap<real_t>::mpi_type, 0,
              static_cast<ParFiniteElementSpace*>(fes_)->GetComm());
  }
#endif
  const int ns = sea_enabled_ ? 1 : 0;
  phi_g_ = sea_enabled_ ? y[0] : 0.0;
  for (int k = 0; k < omega_.Size(); k++) {
    omega_[k] = y[ns + k];
  }
  if (level_enabled_) {
    // The level borders' unknowns follow the water and rotation scalars,
    // as in the elimination (LevelBorderSolution reads them).
    int off = ns + (rot_enabled_ ? static_cast<int>(rot_psi_.size()) : 0);
    for (auto& L : level_) {
      L.y.SetSize(L.size);
      for (int j = 0; j < L.size; j++) {
        L.y[j] = y[off + j];
      }
      off += L.size;
    }
  }
  if (profile_enabled_) {
    int off = ns + (rot_enabled_ ? static_cast<int>(rot_psi_.size()) : 0);
    for (auto& P : profile_) {
      P.y.SetSize(P.size);
      for (int j = 0; j < P.size; j++) {
        P.y[j] = y[off + j];
      }
      off += P.size;
    }
  }
  if (rot_enabled_) {
    static_cast<CentrifugalPotential*>(rot_psi_total_.get())
        ->SetAmplitudes(omega_);
  }
  DistributePotential(Phi_true_);
  return ok;
}

bool LinearQuasiStaticMixedSelfGravitatingProblem::SolveUnbordered(
    const Vector& B_in, Vector& X) {
  inner_its_ = 0;
  outer_its_ = 0;
  bool ok = true;

  // Displacement load with the tidal term: B = B_in - C Psi.
  B_eff_ = B_in;
  if (psi_) {
    B_eff_ -= tidal_u_;
  }
  const Vector& B = B_eff_;

  if (type_ == SolverType::SchurCG) {
    // rhs_S = B - C A_phiphi^{-1} B_phi.
    ok = SolvePotential(B_phi_, w_) && ok;
    rhs_s_.SetSize(B.Size());
    C_op_->Mult(w_, rhs_s_);
    rhs_s_ *= -1.0;
    rhs_s_ += B;
    projector_u_->Project(rhs_s_);
    if (!SetWarmStartTolerance(*cg_, *projected_prec_, rhs_s_)) {
      X = 0.0;
      Phi_true_ = w_;
      ok = WarmStartZeroLoad() && ok;
    } else {
      projected_->Mult(rhs_s_, X);
      ok = cg_->GetConverged() && ok;
      outer_its_ = cg_->GetNumIterations();
      NoteIterations(outer_its_);
      // phi = A_phiphi^{-1} (B_phi - C^T u).
      Vector t(B_phi_.Size());
      Ct_op_->Mult(X, t);
      t *= -1.0;
      t += B_phi_;
      ok = SolvePotential(t, Phi_true_) && ok;
    }
  } else if (gauge_kkt_) {
    Bk4_->GetBlock(0) = 0.0;
    Bk4_->GetBlock(1) = 0.0;
    Bk4_->GetBlock(2) = B;
    Bk4_->GetBlock(3) = B_phi_;
    if (!SetWarmStartTolerance(*minres_kkt4_, *projected_prec_kkt4_,
                               *Bk4_)) {
      X = 0.0;
      Phi_true_ = 0.0;
      *Xk4_ = 0.0;
      ok = WarmStartZeroLoad() && ok;
    } else {
      projected_kkt4_->Mult(*Bk4_, *Xk4_);
      ok = minres_kkt4_->GetConverged();
      outer_its_ = minres_kkt4_->GetNumIterations();
      NoteIterations(outer_its_);
      X = Xk4_->GetBlock(0);
      Phi_true_ = Xk4_->GetBlock(1);
    }
  } else if (UsingPressureSplit()) {
    ok = SolveSplitBlock(B, X) && ok;
  } else {
    B_block_->GetBlock(0) = B;
    B_block_->GetBlock(1) = B_phi_;
    B_block_->SyncFromBlocks();
    if (!SetBlockKrylovTolerance(*minres_, *projected_prec_, *B_block_)) {
      X = 0.0;
      Phi_true_ = 0.0;
      *X_block_ = 0.0;
      ok = WarmStartZeroLoad() && ok;
    } else {
      if (GaugePreconditionerOnly() && gauge_plateau_ratio_ > 0.0) {
        // Chunked restarts with the stagnation stop (PlateauMult).
        bool conv = false;
        outer_its_ = PlateauMult(*projected_, *minres_, *B_block_,
                                 *X_block_, conv);
        ok = conv;
      } else {
        // Warm start from the previous MINRES iterate.
        projected_->Mult(*B_block_, *X_block_);
        ok = minres_->GetConverged();
        outer_its_ = minres_->GetNumIterations();
      }
      NoteIterations(outer_its_);
      X_block_->SyncToBlocks();
      X = X_block_->GetBlock(0);
      if (mass_gauge_) {
        // The gauge shifted the body by a rigid motion, whose potential
        // (of the rigid modes' near-null partners) the block solve does not
        // carry: solve phi from the gauged u, as the Schur path does.
        Vector t(B_phi_.Size());
        Ct_op_->Mult(X, t);
        t *= -1.0;
        t += B_phi_;
        ok = SolvePotential(t, Phi_true_) && ok;
      } else {
        // The iterate is already in the output gauge (u orthogonal to the
        // rigid modes; in 2-D phi orthogonal to the constant).
        projector_u_->Project(X);
        Phi_true_ = X_block_->GetBlock(1);
      }
    }
  }
  DistributePotential(Phi_true_);
  return ok;
}


// ---------------------------------------------------------------------------
// The level border (SetLevelBorder).

namespace {

// Clamp a level into the grid's range.
}  // namespace

void LinearQuasiStaticMixedSelfGravitatingProblem::SetLevelBorder(int levels) {
  SetLevelBorder(levels, false, nullptr);
}

void LinearQuasiStaticMixedSelfGravitatingProblem::SetLevelBorder(
    int levels, bool exact_levels, VectorCoefficient* grad_phi0) {
  MFEM_VERIFY(levels >= 3, "SetLevelBorder: at least three levels.");
  MFEM_VERIFY(exact_levels || !grad_phi0,
              "SetLevelBorder: a gradient is read only with exact levels.");
  MFEM_VERIFY(!exact_levels || phi0_coef_,
              "SetLevelBorder: exact levels need the background potential "
              "as a coefficient (the constructor's background_potential or "
              "SetBackgroundPotential()); this problem solved for it.");
  MFEM_VERIFY(!exact_levels || grad_phi0,
              "SetLevelBorder: exact levels need the gradient of the "
              "background potential (grad_phi0).");
  MFEM_VERIFY(!fluids_.empty(), "SetLevelBorder: no fluid regions.");
  for (const auto& f : fluids_) {
    MFEM_VERIFY(f.treatment == FluidRegion::Treatment::Full,
                "SetLevelBorder: every region must use Treatment::Full.");
    MFEM_VERIFY(f.bulk_modulus,
                "SetLevelBorder: every region needs its bulk_modulus.");
  }
  MFEM_VERIFY(!picard_border_,
              "SetLevelBorder: incompatible with the Picard border route.");

  MFEM_VERIFY(!profile_enabled_,
              "SetLevelBorder: incompatible with SetProfileBorder.");
  MFEM_VERIFY(!gauge_kkt_, "SetLevelBorder: incompatible with the KKT gauge.");
  MFEM_VERIFY(fluid_rho_prime_.size() == fluids_.size(),
              "SetLevelBorder: the fluid mass term is not set up.");
  level_n_ = levels - 1;
  level_enabled_ = true;
  level_grad_phi0_ = exact_levels ? grad_phi0 : nullptr;
  BuildLevelBorders();
  // The gradient is read by the builder only.
  level_grad_phi0_ = nullptr;
  rot_cache_version_ = -1;  // the centrifugal cross-block is border data
  if (border_elim_) {
    border_elim_->InvalidateCache();
  }
}

void LinearQuasiStaticMixedSelfGravitatingProblem::BuildLevelBorders() {
  // The shared builder (level_border.hpp); this class supplies the
  // Eulerian background potential.
  level_coefs_.clear();
  LevelBorderContext ctx;
  ctx.fes_u = fes_;
  ctx.fes_pot = fes_phi_;
  ctx.pot0 = phi0_.get();
  ctx.pot0_shadow = phi0_shadow_.get();
  ctx.grad_pot0 = grad_phi0_.get();
  ctx.grad_pot0_shadow = grad_phi0_shadow_.get();
  if (level_grad_phi0_) {
    // Exact levels: the analytic background in place of the projection.
    ctx.pot0_coef = phi0_coef_;
    ctx.grad_pot0_coef = level_grad_phi0_;
  }
  ctx.n = level_n_;
  level_ = Calidore::BuildLevelBorders(ctx, fluids_, fluid_markers_,
                                    fluid_rho_prime_, level_coefs_);
}

// The profile border (SetProfileBorder): the dual form of the closure.
void LinearQuasiStaticMixedSelfGravitatingProblem::SetProfileBorder(
    const ProfileBorderOptions& options, bool exact_levels) {
  MFEM_VERIFY(!exact_levels || phi0_coef_,
              "SetProfileBorder: exact levels need the background potential "
              "as a coefficient (the constructor's background_potential or "
              "SetBackgroundPotential()); this problem solved for it.");
  MFEM_VERIFY(!fluids_.empty(), "SetProfileBorder: no fluid regions.");
  for (const auto& f : fluids_) {
    MFEM_VERIFY(f.treatment == FluidRegion::Treatment::Full,
                "SetProfileBorder: every region must use Treatment::Full.");
    MFEM_VERIFY(f.bulk_modulus,
                "SetProfileBorder: every region needs its bulk_modulus.");
  }
  MFEM_VERIFY(!level_enabled_,
              "SetProfileBorder: incompatible with SetLevelBorder.");
  MFEM_VERIFY(!picard_border_,
              "SetProfileBorder: incompatible with the Picard border route.");
  MFEM_VERIFY(!gauge_kkt_,
              "SetProfileBorder: incompatible with the KKT gauge.");
  MFEM_VERIFY(fluid_rho_prime_.size() == fluids_.size(),
              "SetProfileBorder: the fluid mass term is not set up.");
  ProfileBorderContext ctx;
  ctx.fes_u = fes_;
  ctx.fes_pot = fes_phi_;
  ctx.pot0 = phi0_.get();
  ctx.pot0_shadow = phi0_shadow_.get();
  ctx.pot0_coef = exact_levels ? phi0_coef_ : nullptr;
  ctx.options = options;
  profile_ = BuildProfileBorders(ctx, fluids_, fluid_markers_,
                                 fluid_rho_prime_);
  profile_enabled_ = true;
  rot_cache_version_ = -1;  // the centrifugal cross-block is border data
  if (border_elim_) {
    border_elim_->InvalidateCache();
  }
}

const ProfileBorder& LinearQuasiStaticMixedSelfGravitatingProblem::
    ProfileBorderData(int region) const {
  MFEM_VERIFY(profile_enabled_ && region >= 0 &&
                  region < static_cast<int>(profile_.size()),
              "ProfileBorderData: no such profile border.");
  return profile_[region];
}

real_t LinearQuasiStaticMixedSelfGravitatingProblem::
    LevelBorderFluidBlockMinEigenvalue(int region, Vector* eigenvalues) const {
  MFEM_VERIFY(level_enabled_ && region >= 0 &&
                  region < static_cast<int>(level_.size()),
              "LevelBorderFluidBlockMinEigenvalue: no such level border.");
  return level_[region].FluidBlockMinEigenvalue(eigenvalues);
}

Vector LinearQuasiStaticMixedSelfGravitatingProblem::LevelBorderDiagnostics(
    int region) const {
  MFEM_VERIFY(level_enabled_ && region >= 0 &&
                  region < static_cast<int>(level_.size()),
              "LevelBorderDiagnostics: no such level border.");
  const LevelBorder& L = level_[region];
  MFEM_VERIFY(L.y.Size() == L.size, "LevelBorderDiagnostics: no solve yet.");
  Vector U_true;
  Displacement().GetTrueDofs(U_true);
  const int nwalls = static_cast<int>(L.wall_u.size());
  Vector out(2 * nwalls + 2);
  real_t wall_mass = 0.0;
  // The fluid-side density at each wall: the level-mean density of the
  // adjacent element of the grid.
  for (int w = 0; w < nwalls; w++) {
    const int node = L.wall_node[w];
    const real_t Uw = (L.centre && node == 0) ? 0.0 : L.y[L.oU + L.UIndex(node)];
    const real_t flux = -Dot(L.wall_u[w], U_true);
    out[2 * w] = Uw;
    out[2 * w + 1] = flux;
    const int e = (node == L.n) ? L.n - 1 : 0;
    const real_t rho_w = L.mass[e] / L.vol[e];
    wall_mass += (node == L.n ? -rho_w : rho_w) * flux;
  }
  // Bulk: sum_k nu_k int N_k dV + int rho_Phi phi dV over the region.
  Vector ones(fes_phi_->GetTrueVSize());
  ones = 1.0;
  real_t bulk = 0.0;
  for (int k = 0; k <= L.n; k++) {
    bulk += L.y[L.onu + k] * Dot(L.nu_phi[k], ones);
  }
  auto marker = fluid_markers_.begin();
  std::advance(marker, region);
  Mesh* mp = fes_phi_->GetMesh();
  const int qorder = 2 * fes_phi_->GetMaxElementOrder() + 2;
  Coefficient* rho_prime = fluid_rho_prime_[region];
  const GridFunction& phi = Potential();
  real_t f1 = 0.0;
  for (int e = 0; e < mp->GetNE(); e++) {
    if (!(*marker)[mp->GetAttribute(e) - 1]) {
      continue;
    }
    ElementTransformation* T = mp->GetElementTransformation(e);
    const IntegrationRule& ir = IntRules.Get(T->GetGeometryType(), qorder);
    for (int q = 0; q < ir.GetNPoints(); q++) {
      const IntegrationPoint& ip = ir.IntPoint(q);
      T->SetIntPoint(&ip);
      f1 += ip.weight * T->Weight() * rho_prime->Eval(*T, ip) *
            phi.GetValue(*T, ip);
    }
  }
#ifdef MFEM_USE_MPI
  if (pfes_phi_) {
    MPI_Allreduce(MPI_IN_PLACE, &f1, 1, MPITypeMap<real_t>::mpi_type, MPI_SUM,
                  pfes_phi_->GetComm());
  }
#endif
  out[2 * nwalls] = bulk + f1;
  out[2 * nwalls + 1] = wall_mass;
  // Debug tail: the border rows' residual max |B^T x + Db y|, the pieces
  // f1 = int rho_Phi phi dV, nu_mass = sum nu_k int N_k dV, and
  // s_mass = int rho_Phi s A dc.
  Vector phi_true;
  Potential().GetTrueDofs(phi_true);
  Vector Dby(L.size);
  L.Db.Mult(L.y, Dby);
  real_t rmax = 0.0;
  for (int j = 0; j < L.size; j++) {
    real_t rj = Dby[j];
    if (j >= L.onu && j < L.ol) {
      rj += Dot(L.nu_phi[j - L.onu], phi_true);
    } else if (j >= L.ol) {
      rj += Dot(L.wall_u[j - L.ol], U_true);
    }
    rmax = std::max(rmax, std::abs(rj));
  }
  real_t s_mass = 0.0;
  for (int i = 0; i <= L.n; i++) {
    for (int j = 0; j <= L.n; j++) {
      // -Kss(i,j) = int rho_Phi N_i N_j dV; Db(S(i),S(j)) holds Kss.
      s_mass -= L.Db(L.os + i, L.os + j) * L.y[L.os + j];
    }
  }
  Vector dbg(4);
  dbg[0] = rmax;
  dbg[1] = f1;
  dbg[2] = bulk;
  dbg[3] = s_mass;
  Vector all(out.Size() + 4);
  for (int i = 0; i < out.Size(); i++) all[i] = out[i];
  for (int i = 0; i < 4; i++) all[out.Size() + i] = dbg[i];
  return all;
}

void LinearQuasiStaticMixedSelfGravitatingProblem::LevelBorderSolution(
    int region, Vector& c, Vector& U, Vector& s, Vector& nu,
    Vector& lambda) const {
  MFEM_VERIFY(level_enabled_ && region >= 0 &&
                  region < static_cast<int>(level_.size()),
              "LevelBorderSolution: no such level border.");
  level_[region].Solution(c, U, s, nu, lambda);
}

const LevelBorder& LinearQuasiStaticMixedSelfGravitatingProblem::
    LevelBorderData(int region) const {
  MFEM_VERIFY(level_enabled_ && region >= 0 &&
                  region < static_cast<int>(level_.size()),
              "LevelBorderData: no such level border.");
  return level_[region];
}

void LinearQuasiStaticMixedSelfGravitatingProblem::LevelBorderGrid(
    int region, Vector& c, bool& centre, std::vector<int>& wall_node) const {
  const LevelBorder& L = LevelBorderData(region);
  c = L.c;
  centre = L.centre;
  wall_node = L.wall_node;
}

void LinearQuasiStaticMixedSelfGravitatingProblem::AddLevelBorderForce(
    int region, const Vector& rU, const Vector& rs, const Vector& rnu,
    const Vector& rlambda) {
  MFEM_VERIFY(level_enabled_ && region >= 0 &&
                  region < static_cast<int>(level_.size()),
              "AddLevelBorderForce: no such level border.");
  const LevelBorder& L = level_[region];
  const int m = L.n + 1;
  const int nwalls = static_cast<int>(L.wall_u.size());
  MFEM_VERIFY(rU.Size() == 0 || rU.Size() == m,
              "AddLevelBorderForce: U data sized to the grid's n+1 nodes.");
  MFEM_VERIFY(rs.Size() == 0 || rs.Size() == m,
              "AddLevelBorderForce: s data sized to the grid's n+1 nodes.");
  MFEM_VERIFY(rnu.Size() == 0 || rnu.Size() == m,
              "AddLevelBorderForce: nu data sized to the grid's n+1 nodes.");
  MFEM_VERIFY(rlambda.Size() == 0 || rlambda.Size() == nwalls,
              "AddLevelBorderForce: one datum per wall.");
  if (static_cast<int>(level_add_.size()) != static_cast<int>(level_.size())) {
    level_add_.resize(level_.size());
  }
  Vector& add = level_add_[region];
  if (add.Size() != L.size) {
    add.SetSize(L.size);
    add = 0.0;
  }
  // The local ordering U | s | nu | lambda; at a centre U_0 is removed
  // and its datum dropped.
  for (int k = 0; k < m; k++) {
    if (rU.Size() > 0 && !(L.centre && k == 0)) {
      add[L.oU + L.UIndex(k)] += rU[k];
    }
    if (rs.Size() > 0) {
      add[L.os + k] += rs[k];
    }
    if (rnu.Size() > 0) {
      add[L.onu + k] += rnu[k];
    }
  }
  for (int w = 0; w < rlambda.Size(); w++) {
    add[L.ol + w] += rlambda[w];
  }
}

}  // namespace Calidore
