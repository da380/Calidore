#include "Calidore/harmonic_continuation.hpp"

#include "Calidore/detail/fem_factory.hpp"
#include "Calidore/submesh.hpp"

namespace Calidore {

using namespace mfem;

struct HarmonicContinuation::Impl {
  FiniteElementSpace* body_fes = nullptr;
  FiniteElementSpace* complement_fes = nullptr;
  std::unique_ptr<FiniteElementSpace> parent_fes;
  std::unique_ptr<SubMeshDofInjection> inj_body, inj_complement;
  // The trace: complement true dofs from body true dofs.
  std::unique_ptr<SparseMatrix> J;
#ifdef MFEM_USE_MPI
  std::unique_ptr<HypreParMatrix> pJ;
#endif
  const Operator* trace = nullptr;
  // The complement's vector Laplacian: whole, and with the boundary's
  // dofs eliminated.
  std::unique_ptr<BilinearForm> form;
  OperatorHandle A_full, A_interior;
  Array<int> boundary;
  std::unique_ptr<Solver> prec;
  std::unique_ptr<CGSolver> cg;
  mutable Vector work, rhs, interior;

  // y = the solution with zero on the boundary of A y = b (b's entries
  // on the boundary ignored).
  void SolveInterior(const Vector& b, Vector& y) const {
    rhs = b;
    for (const int i : boundary) {
      rhs(i) = 0.0;
    }
    y.SetSize(rhs.Size());
    y = 0.0;
    cg->Mult(rhs, y);
    MFEM_VERIFY(cg->GetConverged(),
                "HarmonicContinuation: the Laplace solve did not converge.");
    for (const int i : boundary) {
      y(i) = 0.0;
    }
  }
};

HarmonicContinuation::HarmonicContinuation(FiniteElementSpace& body_fes,
                                           FiniteElementSpace& complement_fes,
                                           real_t rel_tol)
    : Operator(complement_fes.GetTrueVSize(), body_fes.GetTrueVSize()),
      impl_(std::make_unique<Impl>()) {
  Impl& s = *impl_;
  s.body_fes = &body_fes;
  s.complement_fes = &complement_fes;
  MFEM_VERIFY(body_fes.FEColl() == complement_fes.FEColl() &&
                  body_fes.GetVDim() == complement_fes.GetVDim(),
              "HarmonicContinuation: the spaces must share a collection "
              "and vdim.");
  auto* fec = const_cast<FiniteElementCollection*>(body_fes.FEColl());
  Mesh* complement = complement_fes.GetMesh();

  // The trace, through the SubMesh pairing.
#ifdef MFEM_USE_MPI
  auto* pbody = dynamic_cast<ParFiniteElementSpace*>(&body_fes);
  auto* pcomplement = dynamic_cast<ParFiniteElementSpace*>(&complement_fes);
  if (pbody) {
    MFEM_VERIFY(pcomplement, "HarmonicContinuation: both spaces parallel, "
                             "or neither.");
    auto* body_sub = dynamic_cast<ParSubMesh*>(pbody->GetParMesh());
    auto* comp_sub = dynamic_cast<ParSubMesh*>(pcomplement->GetParMesh());
    MFEM_VERIFY(body_sub && comp_sub &&
                    body_sub->GetParent() == comp_sub->GetParent(),
                "HarmonicContinuation: both spaces must live on "
                "ParSubMeshes of one parent.");
    s.parent_fes = std::make_unique<ParFiniteElementSpace>(
        const_cast<ParMesh*>(comp_sub->GetParent()), fec, body_fes.GetVDim(),
        body_fes.GetOrdering());
    s.inj_body =
        std::make_unique<SubMeshDofInjection>(body_fes, *s.parent_fes);
    s.inj_complement =
        std::make_unique<SubMeshDofInjection>(complement_fes, *s.parent_fes);
    s.pJ = NewSubMeshPairingTrueDofMatrix(*s.inj_complement, *s.inj_body);
    s.trace = s.pJ.get();
  } else
#endif
  {
    auto* body_sub = dynamic_cast<SubMesh*>(body_fes.GetMesh());
    auto* comp_sub = dynamic_cast<SubMesh*>(complement);
    MFEM_VERIFY(body_sub && comp_sub &&
                    body_sub->GetParent() == comp_sub->GetParent(),
                "HarmonicContinuation: both spaces must live on SubMeshes "
                "of one parent.");
    s.parent_fes = std::make_unique<FiniteElementSpace>(
        const_cast<Mesh*>(comp_sub->GetParent()), fec, body_fes.GetVDim(),
        body_fes.GetOrdering());
    s.inj_body =
        std::make_unique<SubMeshDofInjection>(body_fes, *s.parent_fes);
    s.inj_complement =
        std::make_unique<SubMeshDofInjection>(complement_fes, *s.parent_fes);
    s.J = NewSubMeshPairingMatrix(*s.inj_complement, *s.inj_body);
    s.trace = s.J.get();
  }

  // Every boundary of the complement carries data: the solid's values
  // where it is shared with the solid, zero on the outer sphere.
  Array<int> all(complement->bdr_attributes.Size()
                     ? complement->bdr_attributes.Max()
                     : 0);
  all = 1;
  complement_fes.GetEssentialTrueDofs(all, s.boundary);

  s.form = detail::MakeBilinearForm(&complement_fes);
  s.form->AddDomainIntegrator(new VectorDiffusionIntegrator());
  s.form->Assemble();
  s.form->Finalize();
#ifdef MFEM_USE_MPI
  if (pcomplement) {
    auto* pform = static_cast<ParBilinearForm*>(s.form.get());
    auto* full = pform->ParallelAssemble();
    s.A_full.Reset(full);
    auto* interior = new HypreParMatrix(*full);
    std::unique_ptr<HypreParMatrix> eliminated(
        interior->EliminateRowsCols(s.boundary));
    s.A_interior.Reset(interior);
    s.cg = std::make_unique<CGSolver>(pcomplement->GetComm());
  } else
#endif
  {
    s.A_full.Reset(new SparseMatrix(s.form->SpMat()));
    auto* interior = new SparseMatrix(s.form->SpMat());
    for (const int i : s.boundary) {
      interior->EliminateRowCol(i);
    }
    s.A_interior.Reset(interior);
    s.cg = std::make_unique<CGSolver>();
  }
  s.prec = detail::MakePreconditioner(s.A_interior);
  s.cg->SetOperator(*s.A_interior);
  s.cg->SetPreconditioner(*s.prec);
  s.cg->SetRelTol(rel_tol);
  s.cg->SetAbsTol(0.0);
  s.cg->SetMaxIter(10000);
  s.cg->SetPrintLevel(0);
  s.cg->iterative_mode = false;
}

HarmonicContinuation::~HarmonicContinuation() = default;

int HarmonicContinuation::LastIterations() const {
  return impl_->cg->GetNumIterations();
}

void HarmonicContinuation::Mult(const Vector& u, Vector& U) const {
  const Impl& s = *impl_;
  // U = B u + y, B u the solid's values on the shared dofs and zero
  // elsewhere, y vanishing on the boundary with A y = -A B u inside.
  U.SetSize(Height());
  s.trace->Mult(u, U);
  s.work.SetSize(Height());
  s.A_full->Mult(U, s.work);
  s.work.Neg();
  s.SolveInterior(s.work, s.interior);
  U += s.interior;
}

void HarmonicContinuation::MultTranspose(const Vector& w, Vector& y) const {
  const Impl& s = *impl_;
  // E^T w = B^T (w - A z), z vanishing on the boundary with A z = w
  // inside: the transpose of Mult, the Laplacian being symmetric.
  s.SolveInterior(w, s.interior);
  s.work.SetSize(Height());
  s.A_full->Mult(s.interior, s.work);
  s.work.Neg();
  s.work += w;
  y.SetSize(Width());
  s.trace->MultTranspose(s.work, y);
}

}  // namespace Calidore
