#include "Calidore/discrete_adjoint.hpp"

#include <cmath>

#include "Calidore/detail/fem_factory.hpp"
#include "Calidore/mixed_problem.hpp"
#include "Calidore/referential_problem.hpp"

namespace Calidore {

using namespace mfem;

// The potential and border components of a solved twin: the duals of
// those rows (the bordered system is symmetric), read as
// TangentTrajectory::Record reads the tangent's.
void detail::ReadRowDuals(LinearQuasiStaticProblem& twin,
                          std::unique_ptr<GridFunction>& phi, real_t& uniform,
                          Vector& omega) {
  phi.reset();
  uniform = 0.0;
  omega.SetSize(0);
  if (auto* g =
          dynamic_cast<LinearQuasiStaticMixedSelfGravitatingProblem*>(&twin)) {
    const GridFunction& p = g->Potential();
    phi =
        detail::MakeGridFunction(const_cast<FiniteElementSpace*>(p.FESpace()));
    *phi = p;
    phi->HostRead();
    uniform = g->UniformPotentialTerm();
    omega = g->AngularVelocity();
  }
}

DiscreteAdjointOperator::DiscreteAdjointOperator(
    LinearQuasiStaticProblem& twin, const ViscoelasticOperator& forward)
    : ViscoelasticOperator(twin, forward) {
  detail::VerifyDerivativeRoute(twin, forward, "DiscreteAdjointOperator");
  MFEM_VERIFY(RefreshesModuliAtPoints() == forward.RefreshesModuliAtPoints(),
              "DiscreteAdjointOperator: the twin does not hold its moduli "
              "as the forward problem does.");
  MFEM_VERIFY(IsLinear() && TraceFree(),
              "DiscreteAdjointOperator: linear isotropic rheologies.");
  MFEM_VERIFY(Map() == StrainMap::Galerkin,
              "DiscreteAdjointOperator: the Galerkin strain map.");
  for (int k = 0; k < NumBranches(); k++) {
    MFEM_VERIFY(NumBranchNodes(k) == nd_,
                "DiscreteAdjointOperator: whole-mesh branches only.");
  }
}

void DiscreteAdjointOperator::StrainMapTranspose(const Vector& x,
                                                 Vector& y) const {
  ApplyStrainMapTranspose(x, y);
}

void DiscreteAdjointOperator::Coupling(const GridFunction& lambda,
                                       Vector& zeta) const {
  ApplyCoupling(lambda, zeta);
}

void DiscreteAdjointOperator::EngageStep(real_t dt) {
  if (dt > 0.0) {
    SetEffectiveModulus(dt, Scheme::ExponentialTrapezoid);
  } else {
    UseUnrelaxedOperator();
  }
}

bool DiscreteAdjointOperator::NodeDual(ForwardTrajectory& forward,
                                       const AdjointForce& force, int n,
                                       real_t w, Vector& g) {
  bool any = false;
  // The observation duals at node n: point terms at its time, continuous
  // terms with the trapezoid weight w. Potential and border duals go to
  // the slots directly (the solve is pending).
  const real_t t = forward.Time(n);
  const int N = forward.Size() - 1;
  const real_t span = forward.Time(N) - forward.Time(0);
  const real_t tol = 1e-8 * (span > 0.0 ? span : 1.0);
  g.SetSize(ufes_->GetVSize());
  g = 0.0;
  for (int i = 0; i < force.NumObservations(); i++) {
    if (std::abs(force.ObservationTime(i) - t) > tol) continue;
    any = true;
    if (force.ObservationDualU(i).Size() > 0) g += force.ObservationDualU(i);
    if (force.ObservationOnPotential(i)) {
      MFEM_VERIFY(phi_slot_, "DiscreteAdjointOperator: no potential slot.");
      phi_slot_->AddPotentialForce(force.ObservationDualPhi(i));
    }
    if (force.ObservationOnBorder(i)) {
      MFEM_VERIFY(border_slot_, "DiscreteAdjointOperator: no border slot.");
      const Vector& om = force.ObservationOmega(i);
      border_slot_->AddBorderForce(force.ObservationUniform(i),
                                   om.Size() > 0 ? &om : nullptr);
    }
  }
  if (force.HasContinuous() && w > 0.0) {
    Vector f(g.Size());
    f = 0.0;
    force.EvalContinuous(t, f);
    g.Add(w, f);
    any = true;
  }
  if (force.HasContinuousPotential() && w > 0.0) {
    MFEM_VERIFY(phi_slot_, "DiscreteAdjointOperator: no potential slot.");
    Vector f(phi_slot_->PotentialForceSpace().GetVSize());
    f = 0.0;
    force.EvalContinuousPotential(t, f);
    f *= w;
    phi_slot_->AddPotentialForce(f);
    any = true;
  }
  return any;
}

bool DiscreteAdjointOperator::SolveRateDual(real_t t, const Vector* state_dual,
                                            const Vector* g) {
  UseUnrelaxedOperator();
  problem_.AssembleForce(t);
  if (state_dual) {
    const int K = NumBranches();
    Vector acc(nd_ * nc_), rhs;
    acc = 0.0;
    acc.HostReadWrite();
    state_dual->HostRead();
    for (int k = 0; k < K; k++) {
      const real_t* yk = state_dual->GetData() + BranchOffset(k);
      for (int q = 0; q < nd_; q++) {
        const real_t it = itau0_[k][q];
        for (int c = 0; c < nc_; c++) {
          acc[c * nd_ + q] += it * yk[c * nd_ + q];
        }
      }
    }
    StrainMapTranspose(acc, rhs);
    problem_.AddForce(rhs);
  }
  if (g) problem_.AddForce(*g);
  return problem_.Solve();
}

void DiscreteAdjointOperator::RateTranspose(const GridFunction& lambda,
                                            const Vector* state_dual,
                                            Vector& out) const {
  const int K = NumBranches();
  Vector cb, ck;
  Coupling(lambda, cb);
  out.SetSize(Height());
  out.HostWrite();
  if (state_dual) state_dual->HostRead();
  for (int k = 0; k < K; k++) {
    ApplyBranchModulus(k, cb, ck);
    const real_t* c = ck.HostRead();
    const real_t* yk =
        state_dual ? state_dual->GetData() + BranchOffset(k) : nullptr;
    real_t* ok = out.GetData() + BranchOffset(k);
    for (int q = 0; q < nd_; q++) {
      const real_t it = itau0_[k][q];
      for (int cc = 0; cc < nc_; cc++) {
        const int j = cc * nd_ + q;
        ok[j] = c[j] - (yk ? it * yk[j] : 0.0);
      }
    }
  }
}

bool DiscreteAdjointOperator::SolveStageDual(real_t h, real_t t,
                                             const Vector& Mbar,
                                             const AdjointForce* force,
                                             real_t weight) {
  const int K = NumBranches();
  SetEffectiveModulus(h, Scheme::BackwardEuler);
  problem_.AssembleForce(t);
  // The stage's share of the terms continuous in time (the solver's own
  // quadrature of them).
  if (force && weight != 0.0) {
    if (force->HasContinuous()) {
      Vector f(ufes_->GetVSize());
      f = 0.0;
      force->EvalContinuous(t, f);
      f *= weight;
      problem_.AddForce(f);
    }
    if (force->HasContinuousPotential()) {
      MFEM_VERIFY(phi_slot_, "DiscreteAdjointOperator: no potential slot.");
      Vector f(phi_slot_->PotentialForceSpace().GetVSize());
      f = 0.0;
      force->EvalContinuousPotential(t, f);
      f *= weight;
      phi_slot_->AddPotentialForce(f);
    }
  }
  Vector acc(nd_ * nc_), rhs;
  acc = 0.0;
  acc.HostReadWrite();
  Mbar.HostRead();
  for (int k = 0; k < K; k++) {
    const real_t* mk = Mbar.GetData() + BranchOffset(k);
    for (int q = 0; q < nd_; q++) {
      const real_t b = 1.0 - 1.0 / (1.0 + h * itau0_[k][q]);
      for (int c = 0; c < nc_; c++) {
        acc[c * nd_ + q] += b * mk[c * nd_ + q];
      }
    }
  }
  StrainMapTranspose(acc, rhs);
  problem_.AddForce(rhs);
  return problem_.Solve();
}

bool DiscreteAdjointOperator::ImplicitSolveTranspose(real_t h, real_t t,
                                                     const Vector& b,
                                                     Vector& x) {
  if (!SolveStageDual(h, t, b)) return false;
  // e_k (b_k + C_k B lambda): the dual of the state the step started from
  // through its end state alone.
  Vector ybar;
  FormStartDual(h, b, problem_.Displacement(), ybar);
  x.SetSize(Height());
  const real_t* y = ybar.HostRead();
  const real_t* bd = b.HostRead();
  real_t* xd = x.HostWrite();
  for (int j = 0; j < x.Size(); j++) xd[j] = y[j] + bd[j];
  return true;
}

bool DiscreteAdjointOperator::Run(ForwardTrajectory& forward,
                                  const AdjointForce& force) {
  const int N = forward.Size() - 1;
  MFEM_VERIFY(N >= 1, "DiscreteAdjointOperator: fewer than two states.");
  MFEM_VERIFY(Height() == forward.Op().Height(),
              "DiscreteAdjointOperator: the twin's layout differs.");
  phi_slot_ = dynamic_cast<PotentialForceSlot*>(&problem_);
  border_slot_ = dynamic_cast<BorderForceSlot*>(&problem_);
  lambda_.clear();
  lambda_.resize(N + 1);
  phi_dual_.clear();
  phi_dual_.resize(N + 1);
  uniform_dual_.assign(N + 1, 0.0);
  omega_dual_.assign(N + 1, Vector());
  mu_.assign(N + 1, Vector());
  const int K = NumBranches();
  const int size = nd_ * nc_;
  Vector g, rhs, acc(size), ck(size), tmp(size), cb(size);
  // mu^N = 0.
  mu_[N].SetSize(Height());
  mu_[N] = 0.0;
  for (int n = N; n >= 0; n--) {
    const real_t wR = n < N ? 0.5 * (forward.Time(n + 1) - forward.Time(n))
                            : 0.0;
    const real_t wL = n > 0 ? 0.5 * (forward.Time(n) - forward.Time(n - 1))
                            : 0.0;
    // The operator of the solve: the step ending at n, unrelaxed at 0.
    if (n > 0) {
      SetEffectiveModulus(forward.Time(n) - forward.Time(n - 1),
                          Scheme::ExponentialTrapezoid);
    } else {
      UseUnrelaxedOperator();
    }
    problem_.AssembleForce(forward.Time(n));
    NodeDual(forward, force, n, wL + wR, g);
    // The internal duals of node n and the transported branch terms
    // (host loops: the vectors are claimed there).
    acc = 0.0;
    acc.HostReadWrite();
    if (n < N) {
      const real_t dt = forward.Time(n + 1) - forward.Time(n);
      EnsureTrapezoidWeights(dt);
      Coupling(*lambda_[n + 1], cb);  // B lambda^{n+1}
      mu_[n].SetSize(Height());
      mu_[n].HostWrite();
      mu_[n + 1].HostRead();
      for (int k = 0; k < K; k++) {
        ApplyBranchModulus(k, cb, ck);  // C_k B lambda^{n+1}
        ck.HostRead();
        Vector mu_next = Branch(mu_[n + 1], k);
        Vector mu_k = Branch(mu_[n], k);
        for (int c = 0; c < nc_; c++) {
          for (int q = 0; q < nd_; q++) {
            const int i = c * nd_ + q;
            const real_t s = ck[i] + mu_next[i];
            mu_k[i] = etw_e_[k][q] * s;
            acc[i] += etw_alpha_[k][q] * s;
          }
        }
      }
    }
    if (n > 0) {
      const real_t dt = forward.Time(n) - forward.Time(n - 1);
      EnsureTrapezoidWeights(dt);  // b_k of the step ending at n
      mu_[n].HostRead();
      for (int k = 0; k < K; k++) {
        Vector mu_k = Branch(mu_[n], k);
        for (int c = 0; c < nc_; c++) {
          for (int q = 0; q < nd_; q++) {
            acc[c * nd_ + q] += etw_beta_[k][q] * mu_k[c * nd_ + q];
          }
        }
      }
    }
    StrainMapTranspose(acc, rhs);
    rhs += g;
    problem_.AddForce(rhs);
    if (!problem_.Solve()) return false;
    lambda_[n] = detail::MakeGridFunction(ufes_);
    *lambda_[n] = problem_.Displacement();
    lambda_[n]->HostRead();  // read at points by the load duals and kernels
    detail::ReadRowDuals(problem_, phi_dual_[n], uniform_dual_[n], omega_dual_[n]);
  }
  UseUnrelaxedOperator();
  return true;
}

// --- DiscreteAdjointSolver ------------------------------------------------

DiscreteAdjointSolver::DiscreteAdjointSolver(
    LinearQuasiStaticProblem& twin, const GridFunction& forward_displacement)
    : twin_(&twin), u_forward_(&forward_displacement) {}

DiscreteAdjointSolver::DiscreteAdjointSolver(
    LinearQuasiStaticProblem& twin, LinearQuasiStaticProblem& source_twin,
    ForwardTrajectory& forward)
    : forward_(&forward) {
  op_ = std::make_unique<DiscreteAdjointOperator>(twin, forward.Op());
  src_ = std::make_unique<TangentViscoelasticOperator>(source_twin,
                                                       forward.Op());
}

DiscreteAdjointSolver::DiscreteAdjointSolver(
    LinearQuasiStaticProblem& twin, const ViscoelasticOperator& forward) {
  op_ = std::make_unique<DiscreteAdjointOperator>(twin, forward);
}

DiscreteAdjointOperator& DiscreteAdjointSolver::Operator() {
  MFEM_VERIFY(op_, "DiscreteAdjointSolver: the static configuration has no "
                   "transposed sweep.");
  return *op_;
}

void DiscreteAdjointSolver::SetStageQuadrature(bool on) {
  MFEM_VERIFY(op_ && stages_,
              "DiscreteAdjointSolver::SetStageQuadrature: a run by stages.");
  op_->SetStageQuadrature(on);
}

bool DiscreteAdjointSolver::Run() {
  MFEM_VERIFY(force_, "DiscreteAdjointSolver: no force set.");
  MFEM_VERIFY(!op_ || forward_, "DiscreteAdjointSolver: made for the kernels' "
                                "assembly alone.");
  // The load duals belong to the previous duals.
  load_duals_.clear();
  load_dual_sum_.SetSize(0);
  if (stages_) {
    solves_.clear();
    if (!op_->RunStages(*stages_, tableau_, *force_)) return false;
    // The solves of the forward run that have a dual, in time's order: a
    // node's unrelaxed solve where the force observes it, and every stage.
    const int N = forward_->Size() - 1;
    for (int n = 0; n <= N; n++) {
      if (op_->HasLambda(n)) solves_.push_back(Solve{n, -1});
      if (n == N) break;
      for (int i = 0; i < stages_->NumStages(n); i++) {
        solves_.push_back(Solve{n, i});
      }
    }
    return true;
  }
  return op_ ? op_->Run(*forward_, *force_) : RunStatic();
}

bool DiscreteAdjointSolver::RunStatic() {
  // One solve of the twin per point observation, its duals on the slots
  // as AdjointSolver::ApplyObservation applies them: the twin's operator
  // is symmetric, so the solution is the transpose of the static tangent
  // solve applied to the observation.
  MFEM_VERIFY(!force_->HasContinuous() && !force_->HasContinuousPotential(),
              "DiscreteAdjointSolver: a static adjoint takes point terms "
              "only.");
  auto* phi_slot = dynamic_cast<PotentialForceSlot*>(twin_);
  auto* border_slot = dynamic_cast<BorderForceSlot*>(twin_);
  lambda_.clear();
  phi_dual_.clear();
  uniform_dual_.clear();
  omega_dual_.clear();
  for (int i = 0; i < force_->NumObservations(); i++) {
    twin_->AssembleForce(force_->ObservationTime(i));
    const Vector& du = force_->ObservationDualU(i);
    if (du.Size() > 0) {
      twin_->AddForce(du);
    }
    if (force_->ObservationOnPotential(i)) {
      MFEM_VERIFY(phi_slot,
                  "DiscreteAdjointSolver: the force carries potential-row "
                  "terms but the problem exposes no PotentialForceSlot.");
      phi_slot->AddPotentialForce(force_->ObservationDualPhi(i));
    }
    if (force_->ObservationOnBorder(i)) {
      MFEM_VERIFY(border_slot,
                  "DiscreteAdjointSolver: the force carries border-row "
                  "terms but the problem exposes no BorderForceSlot.");
      const Vector& om = force_->ObservationOmega(i);
      border_slot->AddBorderForce(force_->ObservationUniform(i),
                                  om.Size() > 0 ? &om : nullptr);
    }
    if (!twin_->Solve()) {
      return false;
    }
    lambda_.push_back(detail::MakeGridFunction(&twin_->DisplacementSpace()));
    *lambda_.back() = twin_->Displacement();
    lambda_.back()->HostRead();
    phi_dual_.emplace_back();
    uniform_dual_.push_back(0.0);
    omega_dual_.emplace_back();
    detail::ReadRowDuals(*twin_, phi_dual_.back(), uniform_dual_.back(),
                 omega_dual_.back());
  }
  return true;
}

real_t DiscreteAdjointSolver::Dot(const Vector& dual, const GridFunction& u,
                                  FiniteElementSpace& fes) const {
  // The dual is the rank's partial sums (an unassembled L-vector, as
  // AddForce takes it): restrict it to true dofs through the transpose
  // of the prolongation, which assembles the shared dofs once, and pair
  // it with u's true dofs (TangentLinearSolver::Dot).
#ifdef MFEM_USE_MPI
  if (auto* pfes = dynamic_cast<ParFiniteElementSpace*>(&fes)) {
    Vector dt(pfes->GetTrueVSize()), ut(pfes->GetTrueVSize());
    pfes->GetProlongationMatrix()->MultTranspose(dual, dt);
    u.GetTrueDofs(ut);
    return InnerProduct(pfes->GetComm(), dt, ut);
  }
#endif
  return dual * u;
}

real_t DiscreteAdjointSolver::SumOverRanks(real_t local,
                                           FiniteElementSpace& fes) const {
  // The internal space is discontinuous: its dofs are element-local and
  // never shared, so the ranks' local pairings add up to the global one.
#ifdef MFEM_USE_MPI
  if (auto* pfes = dynamic_cast<ParFiniteElementSpace*>(&fes)) {
    MPI_Allreduce(MPI_IN_PLACE, &local, 1, MPITypeMap<real_t>::mpi_type,
                  MPI_SUM, pfes->GetComm());
  }
#else
  (void)fes;
#endif
  return local;
}

real_t DiscreteAdjointSolver::Directional(const TangentDirection& dir) {
  if (stages_) {
    return DirectionalStages(dir);
  }
  return op_ ? DirectionalEvolution(dir) : DirectionalStatic(dir);
}

real_t DiscreteAdjointSolver::DirectionalStatic(const TangentDirection& dir) {
  MFEM_VERIFY(force_ && static_cast<int>(lambda_.size()) ==
                            force_->NumObservations(),
              "DiscreteAdjointSolver: Run() first.");
  // The source of the static tangent solve: the Born force -dK u of the
  // direction on the forward displacement (TangentLinearSolver::Run).
  FiniteElementSpace& fes = twin_->DisplacementSpace();
  ModuliBornForce born(fes, dir, twin_->Rheology().NumBranches(),
                       twin_->StiffnessRule());
  if (born.Empty()) {
    return 0.0;
  }
  Vector f(fes.GetVSize());
  f = 0.0;
  born.AddTo(*u_forward_, f);
  real_t dJ = 0.0;
  for (const auto& lambda : lambda_) {
    dJ += Dot(f, *lambda, fes);
  }
  return dJ;
}

real_t DiscreteAdjointSolver::DirectionalEvolution(
    const TangentDirection& dir) {
  MFEM_VERIFY(src_ && op_->Size() > 0, "DiscreteAdjointSolver: Run() first.");
  src_->SetDirection(dir);
  ForwardTrajectoryData data(*forward_);
  const int N = forward_->Size() - 1;
  const int K = op_->NumBranches();
  FiniteElementSpace& fes_u = op_->Problem().DisplacementSpace();
  Vector f_u, cb;
  std::vector<Vector> zeta;
  // The displacement-row sources are L-vectors of partial sums against
  // the consistent lambda (Dot, global); the branch and state sources
  // live on the internal space's element-local dofs, so their pairings
  // are local sums, reduced once at the end.
  real_t dJ = 0.0, internal = 0.0;
  // The unrelaxed start.
  src_->ComputeSources(data, 0, false, f_u, zeta);
  dJ += Dot(f_u, op_->Lambda(0), fes_u);
  op_->Coupling(op_->Lambda(0), cb);
  for (int k = 0; k < K; k++) {
    if (zeta[k].Size() > 0) internal += zeta[k] * cb;
  }
  for (int n = 0; n < N; n++) {
    src_->PrepareStep(data, n, n + 1);
    src_->ComputeSources(data, n + 1, true, f_u, zeta);
    dJ += Dot(f_u, op_->Lambda(n + 1), fes_u);
    op_->Coupling(op_->Lambda(n + 1), cb);
    for (int k = 0; k < K; k++) {
      if (zeta[k].Size() > 0) internal += zeta[k] * cb;
      const Vector& s = src_->StateSource(k);
      if (s.Size() > 0) {
        Vector mu_k = op_->Branch(op_->Mu(n + 1), k);
        internal += s * mu_k;
      }
    }
  }
  return dJ + SumOverRanks(internal, op_->InternalScalarSpace());
}

// --- the data surface load ---------------------------------------------------

int DiscreteAdjointSolver::NumSolves() const {
  if (stages_) return static_cast<int>(solves_.size());
  return op_ ? op_->Size() : static_cast<int>(lambda_.size());
}

real_t DiscreteAdjointSolver::SolveTime(int n) const {
  // Static: the load of the solved state, assembled at t = 0 as
  // TangentLinearSolver's static solve assembles it.
  if (stages_) {
    const Solve& s = solves_[n];
    return s.stage < 0 ? forward_->Time(s.node)
                       : stages_->GetStage(s.node, s.stage).t;
  }
  return op_ ? forward_->Time(n) : 0.0;
}

void DiscreteAdjointSolver::DualState(int n, const GridFunction*& lambda,
                                      const GridFunction*& phi, real_t& uniform,
                                      const Vector*& omega) const {
  if (stages_ && solves_[n].stage >= 0) {
    const Solve& s = solves_[n];
    lambda = &op_->StageLambda(s.node, s.stage);
    phi = op_->StagePotentialDual(s.node, s.stage);
    uniform = op_->StageUniformDual(s.node, s.stage);
    omega = &op_->StageOmegaDual(s.node, s.stage);
  } else if (op_) {
    if (stages_) n = solves_[n].node;
    lambda = &op_->Lambda(n);
    phi = op_->PotentialDual(n);
    uniform = op_->UniformDual(n);
    omega = &op_->OmegaDual(n);
  } else {
    lambda = lambda_[n].get();
    phi = phi_dual_[n].get();
    uniform = uniform_dual_[n];
    omega = &omega_dual_[n];
  }
}

real_t DiscreteAdjointSolver::PairAssembledLoad(
    LinearQuasiStaticProblem& load_twin, const GridFunction& lambda,
    const GridFunction* phi, real_t uniform, const Vector& omega) const {
  MFEM_VERIFY(
      !dynamic_cast<LinearQuasiStaticReferentialSelfGravitatingProblem*>(
          &load_twin),
      "DiscreteAdjointSolver::DirectionalLoad: the referential "
      "class's potential rows are not read.");
  auto* base = dynamic_cast<LinearQuasiStaticProblemBase*>(&load_twin);
  MFEM_VERIFY(base,
              "DiscreteAdjointSolver::DirectionalLoad: the load twin must "
              "expose its assembled load (LinearQuasiStaticProblemBase).");
  // The displacement rows: the external load form, the rank's partial
  // sums (the Solve() right-hand side before the AddForce increments).
  real_t dJ = Dot(base->ExternalLoad(), lambda, load_twin.DisplacementSpace());
  auto* mixed =
      dynamic_cast<LinearQuasiStaticMixedSelfGravitatingProblem*>(&load_twin);
  if (!mixed) {
    return dJ;
  }
  MFEM_VERIFY(!mixed->HasTidalPotential(),
              "DiscreteAdjointSolver::DirectionalLoad: a tidal potential on "
              "the load twin is not read.");
  MFEM_VERIFY(phi,
              "DiscreteAdjointSolver::DirectionalLoad: the dual twin "
              "carries no potential (the mixed class expected).");
  // The potential rows on true dofs (global), the border rows' data as
  // replicated scalars.
  const Vector& lphi = mixed->PotentialLoad();
  Vector pt(lphi.Size());
  MFEM_VERIFY(phi->FESpace()->GetTrueVSize() == lphi.Size(),
              "DiscreteAdjointSolver::DirectionalLoad: the potential layouts "
              "differ.");
  phi->GetTrueDofs(pt);
  real_t dphi = lphi * pt;
#ifdef MFEM_USE_MPI
  if (auto* pf = dynamic_cast<const ParFiniteElementSpace*>(phi->FESpace())) {
    dphi = InnerProduct(pf->GetComm(), lphi, pt);
  }
#endif
  dJ += dphi + mixed->UniformRowLoad() * uniform;
  const Vector& r = mixed->AngularVelocityRowLoad();
  if (r.Size() > 0) {
    MFEM_VERIFY(omega.Size() == r.Size(),
                "DiscreteAdjointSolver::DirectionalLoad: the load twin "
                "rotates but the dual twin does not.");
    dJ += r * omega;
  }
  return dJ;
}

real_t DiscreteAdjointSolver::DirectionalLoad(
    LinearQuasiStaticProblem& load_twin) {
  const int ns = NumSolves();
  MFEM_VERIFY(ns > 0, "DiscreteAdjointSolver: Run() first.");
  // The load is the right-hand side of each solve: the unrelaxed start
  // (node 0) and the effective solve (S1) of every step, each paired
  // with its own dual, as DirectionalEvolution pairs the Born forces.
  real_t dJ = 0.0;
  for (int n = 0; n < ns; n++) {
    const GridFunction *lambda, *phi;
    const Vector* omega;
    real_t uniform;
    DualState(n, lambda, phi, uniform, omega);
    load_twin.AssembleForce(SolveTime(n));
    dJ += PairAssembledLoad(load_twin, *lambda, phi, uniform, *omega);
  }
  return dJ;
}

namespace {

// int psi_j c dS with the rule of the displacement rows' surface load
// (VectorBoundaryLFIntegrator's default, order 2 p on the displacement
// space's boundary element of the same index), so that the dual of the
// u-row load is its transpose to rounding.
class DisplacementRuleBoundaryLFIntegrator : public LinearFormIntegrator {
 public:
  DisplacementRuleBoundaryLFIntegrator(Coefficient& c,
                                       const FiniteElementSpace& ufes)
      : c_(c), ufes_(ufes) {}
  using LinearFormIntegrator::AssembleRHSElementVect;
  void AssembleRHSElementVect(const FiniteElement& el,
                              ElementTransformation& Tr,
                              Vector& elvect) override {
    const int dof = el.GetDof();
    shape_.SetSize(dof);
    elvect.SetSize(dof);
    elvect = 0.0;
    const int order = 2 * ufes_.GetBE(Tr.ElementNo)->GetOrder();
    const IntegrationRule& ir = IntRules.Get(el.GetGeomType(), order);
    for (int i = 0; i < ir.GetNPoints(); i++) {
      const IntegrationPoint& ip = ir.IntPoint(i);
      Tr.SetIntPoint(&ip);
      const real_t val = Tr.Weight() * c_.Eval(Tr, ip);
      el.CalcShape(ip, shape_);
      elvect.Add(ip.weight * val, shape_);
    }
  }

 private:
  Coefficient& c_;
  const FiniteElementSpace& ufes_;
  Vector shape_;
};

LinearQuasiStaticMixedSelfGravitatingProblem& MixedTwin(
    LinearQuasiStaticProblem& twin) {
  auto* mixed =
      dynamic_cast<LinearQuasiStaticMixedSelfGravitatingProblem*>(&twin);
  MFEM_VERIFY(mixed,
              "DiscreteAdjointSolver: the load duals are built on "
              "the mixed gravitating class.");
  return *mixed;
}

}  // namespace

FiniteElementSpace& DiscreteAdjointSolver::LoadDualSpace() {
  return MixedTwin(op_ ? op_->Problem() : *twin_).PotentialSpaceOnBody();
}

void DiscreteAdjointSolver::AssembleLoadDuals(
    const Array<int>& surface_marker) {
  const int ns = NumSolves();
  MFEM_VERIFY(ns > 0, "DiscreteAdjointSolver: Run() first.");
  auto& mixed = MixedTwin(op_ ? op_->Problem() : *twin_);
  FiniteElementSpace& sfes = mixed.PotentialSpaceOnBody();
  FiniteElementSpace& ufes = mixed.DisplacementSpace();
  FiniteElementSpace& pfes = mixed.PotentialSpace();
  MFEM_VERIFY(sfes.GetMesh() == ufes.GetMesh(),
              "DiscreteAdjointSolver::AssembleLoadDuals: the trace space and "
              "the displacement space live on different meshes.");
  MFEM_VERIFY(surface_marker.Size() == sfes.GetMesh()->bdr_attributes.Max(),
              "DiscreteAdjointSolver::AssembleLoadDuals: the marker must be "
              "sized to the body mesh's bdr_attributes.Max().");
  Array<int> marker(surface_marker);
  // The interpolants of the unit centrifugal potentials on the potential
  // space, as AssembleForce reads the omega rows off the potential load.
  const int nw = mixed.AngularVelocity().Size();
  std::vector<std::unique_ptr<GridFunction>> psi(nw);
  for (int k = 0; k < nw; k++) {
    psi[k] = detail::MakeGridFunction(&pfes);
    psi[k]->ProjectCoefficient(mixed.UnitCentrifugalPotential(k));
  }
  auto parent = detail::MakeGridFunction(&pfes);
  auto cs = detail::MakeGridFunction(&sfes);
  load_duals_.assign(ns, Vector());
  load_dual_sum_.SetSize(sfes.GetVSize());
  load_dual_sum_ = 0.0;
  for (int n = 0; n < ns; n++) {
    const GridFunction *lambda, *phi;
    const Vector* omega;
    real_t uniform;
    DualState(n, lambda, phi, uniform, omega);
    MFEM_VERIFY(phi,
                "DiscreteAdjointSolver::AssembleLoadDuals: no potential "
                "dual recorded.");
    MFEM_VERIFY(omega->Size() == nw,
                "DiscreteAdjointSolver::AssembleLoadDuals: the omega duals "
                "do not match the rotation border.");
    // The potential, mass and omega rows' transpose: the nodal field
    // -(phi_dual + Pi psi(omega_dual) - Phi_g_dual) on the body, against
    // the trace basis with the surface-load forms' own rule.
    *parent = *phi;
    for (int k = 0; k < nw; k++) parent->Add((*omega)[k], *psi[k]);
    mixed.Injection().MultTranspose(*parent, *cs);
    *cs -= uniform;
    *cs *= -1.0;
    GridFunctionCoefficient cs_c(cs.get());
    // The displacement rows' transpose: -grad Phi0 . lambda with their
    // rule.
    VectorGridFunctionCoefficient lam_c(lambda);
    InnerProductCoefficient g_lam(mixed.BackgroundGravity(), lam_c);
    ProductCoefficient cu(-1.0, g_lam);
    auto lf = detail::MakeLinearForm(&sfes);
    lf->AddBoundaryIntegrator(new BoundaryLFIntegrator(cs_c), marker);
    lf->AddBoundaryIntegrator(
        new DisplacementRuleBoundaryLFIntegrator(cu, ufes), marker);
    lf->Assemble();
    load_duals_[n] = *lf;
    load_dual_sum_ += *lf;
  }
}

real_t DiscreteAdjointSolver::PairLoad(const Vector& dual,
                                       const GridFunction& delta) const {
  MFEM_VERIFY(dual.Size() == delta.Size(),
              "DiscreteAdjointSolver::PairLoad: the load must live on "
              "LoadDualSpace().");
  return Dot(dual, delta, *const_cast<FiniteElementSpace*>(delta.FESpace()));
}

// --- the kernels (stage 2) --------------------------------------------------

int DiscreteAdjointSolver::AddKernel(Parameter parameter, int branch) {
  kernels_.push_back(Kernel{parameter, branch, Vector()});
  return static_cast<int>(kernels_.size()) - 1;
}

namespace {

// A kernel density times an optional weight coefficient, for the
// integration against the L2 basis (int phi_q weight(x) density(x) dV,
// then scaled per node) with the forward stiffness's own rule.
class ScaledDensity : public Coefficient {
 public:
  ScaledDensity(Coefficient& density, Coefficient* weight)
      : density_(density), weight_(weight) {}
  real_t Eval(ElementTransformation& T, const IntegrationPoint& ip) override {
    real_t v = density_.Eval(T, ip);
    if (weight_) v *= weight_->Eval(T, ip);
    return v;
  }

 private:
  Coefficient& density_;
  Coefficient* weight_;
};

}  // namespace

void detail::IntegrateAgainstInternalBasis(Coefficient& density,
                                           FiniteElementSpace& ufes,
                                           FiniteElementSpace& sfes,
                                           Vector& out,
                                           const IntegrationRule* ir) {
  // The forward stiffness's own rule (ElasticityIntegrator: order
  // 2 OrderGrad of the displacement element), so that the dual paired
  // with a nodal direction is the derivative of the ASSEMBLED stiffness
  // along it, to rounding; a uniform mesh is assumed for the one rule.
  // A rank with none of the body (a body in a buffer, cut by the
  // partition) has nothing to integrate.
  if (ufes.GetNE() == 0) {
    out.SetSize(sfes.GetVSize());
    out = 0.0;
    return;
  }
  auto lf = detail::MakeLinearForm(&sfes);
  ElementTransformation& T0 = *ufes.GetElementTransformation(0);
  const int order = 2 * T0.OrderGrad(ufes.GetFE(0));
  auto* integ = new DomainLFIntegrator(density);
  integ->SetIntRule(
      ir ? ir : &IntRules.Get(sfes.GetMesh()->GetElementGeometry(0), order));
  lf->AddDomainIntegrator(integ);
  lf->Assemble();
  out.SetSize(lf->Size());
  out = *lf;
}

void DiscreteAdjointSolver::AddElastic(Kernel& kernel, const GridFunction& u,
                                       const GridFunction& lambda,
                                       Coefficient* weight,
                                       const Vector* nodal_scale) {
  // The elastic density of the parameter (IsotropicKernelDensity's
  // Kappa: -div u div lambda; MuLongTerm: -2 dev eps(u) : dev eps(lambda)),
  // times the weight coefficient, against the internal basis.
  const bool is_kappa = kernel.parameter == Parameter::Kappa;
  IsotropicKernelDensity density(is_kappa ? Parameter::Kappa
                                          : Parameter::MuLongTerm);
  density.SetPair(u, lambda);
  ScaledDensity scaled(density, weight);
  Vector lf;
  // With the moduli at the stiffness's points: its rule, whose points are
  // the internal nodes.
  FiniteElementSpace& ufes = *const_cast<FiniteElementSpace*>(u.FESpace());
  const IntegrationRule* ir = nullptr;
  if (op_->RefreshesModuliAtPoints()) {
    ir = &IntRules.Get(ufes.GetMesh()->GetTypicalElementGeometry(),
                       2 * ufes.GetMaxElementOrder() + op_->RuleExcess());
  } else {
    // An assembled stiffness on a named rule: the same.
    ir = op_->Problem().StiffnessRule();
  }
  detail::IntegrateAgainstInternalBasis(scaled, ufes,
                                        op_->InternalScalarSpace(), lf, ir);
  lf.HostRead();
  kernel.dual.HostReadWrite();
  // Host loops throughout: the duals are added to at the nodes by host
  // code, and a sum on the device would leave those values stale.
  for (int q = 0; q < lf.Size(); q++) {
    kernel.dual[q] += nodal_scale ? lf[q] * (*nodal_scale)[q] : lf[q];
  }
}

void DiscreteAdjointSolver::AddUnrelaxedKernels(const GridFunction& u,
                                                const GridFunction& lambda,
                                                const Vector& state) {
  // An unrelaxed solve (beta = 1, no weight derivative): the elastic
  // densities and the branch term <B lambda, 2 delta mu_k m_k>.
  const int nd = op_->NumNodes(), nc = op_->NumComponents();
  Vector cb;
  op_->EngageStep(0.0);
  op_->Coupling(lambda, cb);
  state.HostRead();
  for (auto& kernel : kernels_) {
    const int k = kernel.branch;
    switch (kernel.parameter) {
      case Parameter::Kappa:
      case Parameter::MuLongTerm:
        AddElastic(kernel, u, lambda, nullptr, nullptr);
        break;
      case Parameter::Mu: {
        AddElastic(kernel, u, lambda, nullptr, nullptr);
        Vector m0 = op_->Branch(state, k);
        kernel.dual.HostReadWrite();
        cb.HostRead();
        for (int q = 0; q < nd; q++) {
          real_t v = 0.0;
          for (int c = 0; c < nc; c++) v += cb[c * nd + q] * 2.0 * m0[c * nd + q];
          kernel.dual[q] += v;
        }
        break;
      }
      case Parameter::Eta:
        break;
    }
  }
}

void DiscreteAdjointSolver::AddStepKernels(real_t dt, bool trapezoid,
                                           const GridFunction& u1,
                                           const GridFunction& lam,
                                           const Vector& state0,
                                           const Vector* dn, const Vector& dn1,
                                           const Vector& dual1) {
  // A solve with the effective operator of dt (engaged by the caller): its
  // elastic densities with the weights beta_k and the weights' derivative,
  // the branch sources paired with B lambda, the state source with the
  // dual of the state the solve ends in. The weights (e, alpha, beta) are
  // the exponential trapezoid's, or a backward Euler stage's (alpha = 0:
  // nothing of the strain it starts at, dn unread).
  const int nd = op_->NumNodes(), nc = op_->NumComponents();
  const Rheology& rh = op_->Problem().Rheology();
  Vector cb, scale(nd);
  op_->Coupling(lam, cb);
  auto weights = [trapezoid](real_t h, real_t& e, real_t& alpha, real_t& beta,
                             real_t& de, real_t& da, real_t& db) {
    if (trapezoid) {
      detail::ExponentialTrapezoidWeights(h, e, alpha, beta);
      detail::TrapezoidWeightDerivatives(h, de, da, db);
    } else {
      detail::BackwardEulerWeights(h, e, alpha, beta);
      de = -e * e;
      da = 0.0;
      db = e * e;
    }
  };
  for (auto& kernel : kernels_) {
    const int k = kernel.branch;
    if (kernel.parameter == Parameter::Kappa ||
        kernel.parameter == Parameter::MuLongTerm) {
      AddElastic(kernel, u1, lam, nullptr, nullptr);
      continue;
    }
    const Vector& two_mu = op_->NodalBranchModulus(k);
    const Vector& itau = op_->NodalInverseRelaxationTime(k);
    state0.HostRead();
    dual1.HostRead();
    Vector mn = op_->Branch(state0, k);
    Vector mu1 = op_->Branch(dual1, k);
    const bool is_mu = kernel.parameter == Parameter::Mu;
    // d(1/tau_q)/d(param_q): itau/mu for mu (fixed eta), -itau/eta for eta,
    // with eta = mu / itau.
    for (int q = 0; q < nd; q++) {
      const real_t mu = 0.5 * two_mu[q];
      scale[q] = is_mu ? itau[q] / mu : -itau[q] * itau[q] / mu;
    }
    if (is_mu) {
      // The branch modulus in the effective stiffness: beta_k times the
      // elastic density.
      AddElastic(kernel, u1, lam, &op_->BetaCoefficient(k), nullptr);
    }
    // The weights' derivative in the stiffness: delta beta_k =
    // -b' dt delta(1/tau): -2 mu_k dev:dev density, nodally scaled.
    Vector dbeta_scale(nd);
    for (int q = 0; q < nd; q++) {
      real_t e, alpha, beta, de, da, db;
      weights(dt * itau[q], e, alpha, beta, de, da, db);
      dbeta_scale[q] = -db * dt * scale[q];
    }
    {
      Kernel tmp{Parameter::MuLongTerm, k, Vector(nd)};
      tmp.dual = 0.0;
      AddElastic(tmp, u1, lam, &rh.BranchShearModulus(k), &dbeta_scale);
      tmp.dual.HostRead();
      kernel.dual.HostReadWrite();
      for (int q = 0; q < nd; q++) kernel.dual[q] += tmp.dual[q];
    }
    // The nodal terms: the known-part branch source paired with
    // B lambda, the state source with the dual.
    kernel.dual.HostReadWrite();
    cb.HostRead();
    if (dn) dn->HostRead();
    dn1.HostRead();
    for (int q = 0; q < nd; q++) {
      real_t e, alpha, beta, de, da, db;
      weights(dt * itau[q], e, alpha, beta, de, da, db);
      real_t v = 0.0;
      for (int c = 0; c < nc; c++) {
        const int i = c * nd + q;
        const real_t d0 = dn ? (*dn)[i] : 0.0;
        const real_t rel = de * mn[i] + da * d0;
        const real_t st = rel + db * dn1[i];
        // zeta: 2 delta mu (e m + a d) [mu only] + 2 mu dt dh' rel
        if (is_mu) v += cb[i] * 2.0 * (e * mn[i] + alpha * d0);
        v += cb[i] * two_mu[q] * dt * scale[q] * rel;
        // s: dt dh' (de m + da d + db d1)
        v += mu1[i] * dt * scale[q] * st;
      }
      kernel.dual[q] += v;
    }
  }
}

void DiscreteAdjointSolver::KernelRate(const GridFunction& u,
                                       const GridFunction& lambda,
                                       const Vector& m, const Vector* d,
                                       const Vector* state_dual, Vector& rate) {
  const int nd = op_->NumNodes(), nc = op_->NumComponents();
  const int nk = NumKernels();
  for (auto& kernel : kernels_) {
    kernel.dual.SetSize(nd);
    kernel.dual = 0.0;
  }
  AddUnrelaxedKernels(u, lambda, m);
  if (state_dual) {
    MFEM_VERIFY(d, "DiscreteAdjointSolver::KernelRate: the strain.");
    m.HostRead();
    d->HostRead();
    state_dual->HostRead();
    for (auto& kernel : kernels_) {
      if (kernel.parameter != Parameter::Mu &&
          kernel.parameter != Parameter::Eta) {
        continue;
      }
      const int k = kernel.branch;
      const bool is_mu = kernel.parameter == Parameter::Mu;
      const Vector& two_mu = op_->NodalBranchModulus(k);
      const Vector& itau = op_->NodalInverseRelaxationTime(k);
      Vector mk = op_->Branch(m, k);
      Vector yk = op_->Branch(*state_dual, k);
      kernel.dual.HostReadWrite();
      for (int q = 0; q < nd; q++) {
        // d(1/tau_q)/d(param_q), as AddStepKernels.
        const real_t mu = 0.5 * two_mu[q];
        const real_t scale = is_mu ? itau[q] / mu : -itau[q] * itau[q] / mu;
        real_t v = 0.0;
        for (int c = 0; c < nc; c++) {
          const int i = c * nd + q;
          v += yk[i] * ((*d)[i] - mk[i]);
        }
        kernel.dual[q] += scale * v;
      }
    }
  }
  rate.SetSize(nd * nk);
  real_t* r = rate.HostWrite();
  for (int i = 0; i < nk; i++) {
    const real_t* kd = kernels_[i].dual.HostRead();
    for (int q = 0; q < nd; q++) r[i * nd + q] = kd[q];
  }
}

void DiscreteAdjointSolver::SetKernelDuals(const Vector& all) {
  const int nd = op_->NumNodes();
  const int nk = NumKernels();
  MFEM_VERIFY(all.Size() == nd * nk,
              "DiscreteAdjointSolver::SetKernelDuals: the layout.");
  const real_t* a = all.HostRead();
  for (int i = 0; i < nk; i++) {
    kernels_[i].dual.SetSize(nd);
    real_t* kd = kernels_[i].dual.HostWrite();
    for (int q = 0; q < nd; q++) kd[q] = a[i * nd + q];
  }
}

void DiscreteAdjointSolver::AssembleKernels() {
  MFEM_VERIFY(forward_, "DiscreteAdjointSolver: made for the kernels' "
                        "assembly alone.");
  MFEM_VERIFY(op_->Size() > 0, "DiscreteAdjointSolver: Run() first.");
  const int N = forward_->Size() - 1;
  const int nd = op_->NumNodes();
  for (auto& kernel : kernels_) {
    kernel.dual.SetSize(nd);
    kernel.dual = 0.0;
  }
  Vector dn, dn1;
  if (stages_) {
    // A run by stages: the nodes' unrelaxed solves where observed, and
    // every stage, a backward Euler step from the state it started at.
    for (int n = 0; n <= N; n++) {
      if (!op_->HasLambda(n)) continue;
      AddUnrelaxedKernels(forward_->Displacement(n), op_->Lambda(n),
                          forward_->State(n));
    }
    for (int step = 0; step < N; step++) {
      for (int i = 0; i < stages_->NumStages(step); i++) {
        const StageTrajectory::Stage& stage = stages_->GetStage(step, i);
        op_->EngageStage(stage.h);
        stages_->Op().ComputeStrain(*stage.u, dn1);
        AddStepKernels(stage.h, false, *stage.u, op_->StageLambda(step, i),
                       stages_->StageState(step, i), nullptr, dn1,
                       op_->StageDual(step, i));
      }
    }
    op_->EngageStep(0.0);
    return;
  }
  // Node 0: the unrelaxed solve; then the steps n -> n+1, the effective
  // solve at n+1.
  AddUnrelaxedKernels(forward_->Displacement(0), op_->Lambda(0),
                      forward_->State(0));
  for (int n = 0; n < N; n++) {
    const real_t dt = forward_->Time(n + 1) - forward_->Time(n);
    op_->EngageStep(dt);
    forward_->Strain(n, dn);
    forward_->Strain(n + 1, dn1);
    AddStepKernels(dt, true, forward_->Displacement(n + 1), op_->Lambda(n + 1),
                   forward_->State(n), &dn, dn1, op_->Mu(n + 1));
  }
  op_->EngageStep(0.0);
}

real_t DiscreteAdjointSolver::Pair(int i, const GridFunction& delta) const {
  const Vector& d = kernels_[i].dual;
  MFEM_VERIFY(d.Size() == delta.Size(),
              "DiscreteAdjointSolver::Pair: the direction must live on the "
              "internal scalar space.");
  // The internal space is discontinuous: a local pairing, reduced.
  return SumOverRanks(d * delta,
                      *const_cast<FiniteElementSpace*>(delta.FESpace()));
}

}  // namespace Calidore
