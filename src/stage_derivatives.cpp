#include <algorithm>
#include <cmath>

#include "Calidore/detail/fem_factory.hpp"
#include "Calidore/discrete_adjoint.hpp"
#include "Calidore/mixed_problem.hpp"
#include "Calidore/stage_trajectory.hpp"

namespace Calidore {

using namespace mfem;

// --- the tables
// ----------------------------------------------------------------

DirkTableau DirkTableau::BackwardEuler() {
  DirkTableau t;
  t.a = {{1.0}};
  t.b = {1.0};
  t.c = {1.0};
  return t;
}

DirkTableau DirkTableau::ImplicitMidpoint() {
  DirkTableau t;
  t.a = {{0.5}};
  t.b = {1.0};
  t.c = {0.5};
  return t;
}

DirkTableau DirkTableau::SDIRK23(int gamma_opt) {
  // The values of mfem::SDIRK23Solver's constructor.
  real_t g;
  if (gamma_opt == 0) {
    g = (3.0 - std::sqrt(3.0)) / 6.0;
  } else if (gamma_opt == 2) {
    g = (2.0 - std::sqrt(2.0)) / 2.0;
  } else if (gamma_opt == 3) {
    g = (2.0 + std::sqrt(2.0)) / 2.0;
  } else {
    g = (3.0 + std::sqrt(3.0)) / 6.0;
  }
  DirkTableau t;
  t.a = {{g}, {1.0 - 2.0 * g, g}};
  t.b = {0.5, 0.5};
  t.c = {g, 1.0 - g};
  return t;
}

DirkTableau DirkTableau::SDIRK33() {
  // The values of mfem::SDIRK33Solver::Step.
  const real_t a = 0.435866521508458999416019;
  const real_t b = 1.20849664917601007033648;
  const real_t c = 0.717933260754229499708010;
  DirkTableau t;
  t.a = {{a}, {c - a, a}, {b, 1.0 - a - b, a}};
  t.b = {b, 1.0 - a - b, a};
  t.c = {a, c, 1.0};
  return t;
}

// --- StageTrajectory
// -----------------------------------------------------------

StageTrajectory::StageTrajectory(ViscoelasticOperator& op)
    : op_(op), nodes_(op, true) {
  Install();
}

StageTrajectory::StageTrajectory(ViscoelasticOperator& op,
                                 const DirkTableau& tableau)
    : op_(op), nodes_(op, true), compact_(true), tableau_(tableau) {
  Install();
}

void StageTrajectory::StageStart(const Vector& x, real_t dt, int i,
                                 const std::vector<Vector>& slopes,
                                 Vector& y) const {
  y.SetSize(x.Size());
  const real_t* xd = x.HostRead();
  real_t* yd = y.HostWrite();
  for (int j = 0; j < x.Size(); j++) yd[j] = xd[j];
  for (int l = 0; l < i; l++) {
    const real_t a = dt * tableau_.a[i][l];
    if (a == 0.0) continue;
    const real_t* kd = slopes[l].HostRead();
    for (int j = 0; j < x.Size(); j++) yd[j] += a * kd[j];
  }
}

void StageTrajectory::Install() {
  MFEM_VERIFY(op_.IsLinear(),
              "StageTrajectory: a linear rheology (one pass a stage).");
  op_.SetStageHook([this](real_t t, real_t dt, const Vector& m) {
    Stage stage;
    stage.t = t;
    stage.h = dt;
    const GridFunction& u = op_.Problem().Displacement();
    stage.u =
        detail::MakeGridFunction(const_cast<FiniteElementSpace*>(u.FESpace()));
    *stage.u = u;
    stage.u->HostRead();  // read at points by coefficients
    if (!compact_) {
      pending_states_.emplace_back(m);
      pending_states_.back().HostRead();
    } else {
      // The state is not kept; it must be the one the table gives from
      // the node's state and the slopes of the stages before.
      const int i = static_cast<int>(pending_.size());
      MFEM_VERIFY(nodes_.Size() > 0,
                  "StageTrajectory: Record() the first state before the "
                  "first step.");
      MFEM_VERIFY(i < tableau_.Stages(),
                  "StageTrajectory: the solver takes more stages than the "
                  "table has.");
      const real_t step = dt / tableau_.a[i][i];
      Vector y;
      StageStart(nodes_.State(nodes_.Size() - 1), step, i, pending_slopes_, y);
      const real_t* yd = y.HostRead();
      const real_t* md = m.HostRead();
      real_t diff = 0.0, scale = 0.0;
      for (int j = 0; j < m.Size(); j++) {
        diff = std::max(diff, std::abs(yd[j] - md[j]));
        scale = std::max(scale, std::abs(md[j]));
      }
      MFEM_VERIFY(diff <= 1e-10 * (scale > 0.0 ? scale : 1.0),
                  "StageTrajectory: the table is not the solver's (stage "
                      << i << " starts " << diff << " from the table's state, "
                      << "of size " << scale << ").");
      pending_slopes_.emplace_back();
      op_.BackwardEulerSlope(dt, m, *stage.u, pending_slopes_.back());
    }
    pending_.push_back(std::move(stage));
  });
}

StageTrajectory::~StageTrajectory() { op_.SetStageHook({}); }

void StageTrajectory::Record(const Vector& m, real_t t) {
  // The node's displacement is the unrelaxed solve for its state, whatever
  // the last stage left.
  op_.InvalidateDisplacement();
  nodes_.Record(m, t);
  if (nodes_.Size() > 1) {
    MFEM_VERIFY(!compact_ ||
                    static_cast<int>(pending_.size()) == tableau_.Stages(),
                "StageTrajectory: the solver's stages are not the table's.");
    steps_.push_back(std::move(pending_));
    if (!compact_) states_.push_back(std::move(pending_states_));
  }
  pending_.clear();
  pending_states_.clear();
  pending_slopes_.clear();
}

const Vector& StageTrajectory::StageState(int step, int i) {
  if (!compact_) return states_[step][i];
  if (step != cached_step_) {
    const int S = NumStages(step);
    const real_t dt = nodes_.Time(step + 1) - nodes_.Time(step);
    const Vector& x = nodes_.State(step);
    cache_.resize(S);
    std::vector<Vector> slopes(S);
    for (int l = 0; l < S; l++) {
      StageStart(x, dt, l, slopes, cache_[l]);
      if (l + 1 < S) {
        op_.BackwardEulerSlope(steps_[step][l].h, cache_[l], *steps_[step][l].u,
                               slopes[l]);
      }
    }
    cached_step_ = step;
  }
  return cache_[i];
}

// --- the transposed sweep
// ------------------------------------------------------

// The dual of a stage's end state from the dual xbar of the step's last
// state and the duals ybar of the later stages' first states: with
// y_i = x + dt sum_{j<i} a_ij k_j, k_i = (M_i - y_i) / h_i (M_i the stage's
// end state, h_i = a_ii dt) and x+ = x + dt sum_i b_i k_i, the dual of k_i
// is dt (b_i xbar+ + sum_{j>i} a_ji ybar_j) and that of M_i is it over h_i.
void DiscreteAdjointOperator::FormEndDual(real_t dt, int i, const Vector& xbar,
                                          const std::vector<Vector>& ybar,
                                          Vector& Mbar) const {
  const int S = tableau_.Stages();
  const real_t h = tableau_.a[i][i] * dt;
  const int n = Height();
  Mbar.SetSize(n);
  real_t* M = Mbar.HostWrite();
  const real_t* x = xbar.HostRead();
  const real_t w = dt * tableau_.b[i] / h;
  for (int j = 0; j < n; j++) M[j] = w * x[j];
  for (int l = i + 1; l < S; l++) {
    const real_t a = dt * tableau_.a[l][i] / h;
    if (a == 0.0) continue;
    const real_t* y = ybar[l].HostRead();
    for (int j = 0; j < n; j++) M[j] += a * y[j];
  }
}

// The dual of the state a stage started from, e_k (Mbar_k + C_k B lambda)
// - Mbar_k: through the stage's end state, and through its slope.
void DiscreteAdjointOperator::FormStartDual(real_t h, const Vector& Mbar,
                                            const GridFunction& lambda,
                                            Vector& ybar) const {
  const int K = NumBranches();
  Vector cb, ck;
  Coupling(lambda, cb);
  ybar.SetSize(Height());
  ybar.HostWrite();
  Mbar.HostRead();
  for (int k = 0; k < K; k++) {
    ApplyBranchModulus(k, cb, ck);
    const real_t* c = ck.HostRead();
    const real_t* mk = Mbar.GetData() + BranchOffset(k);
    real_t* yk = ybar.GetData() + BranchOffset(k);
    for (int q = 0; q < nd_; q++) {
      const real_t e = 1.0 / (1.0 + h * itau0_[k][q]);
      for (int cc = 0; cc < nc_; cc++) {
        const int j = cc * nd_ + q;
        yk[j] = e * (mk[j] + c[j]) - mk[j];
      }
    }
  }
}

const Vector& DiscreteAdjointOperator::StageDual(int step, int i) const {
  if (step != dual_step_) {
    // The stages' duals of the step, again from the dual of its last
    // state and the stages' displacement duals.
    const int S = tableau_.Stages();
    const real_t dt = stage_dt_[step];
    stage_dual_.resize(S);
    std::vector<Vector> ybar(S);
    for (int l = S - 1; l >= 0; l--) {
      FormEndDual(dt, l, node_dual_[step + 1], ybar, stage_dual_[l]);
      if (l > 0) {
        FormStartDual(tableau_.a[l][l] * dt, stage_dual_[l],
                      *stage_lambda_[step][l], ybar[l]);
      }
    }
    dual_step_ = step;
  }
  return stage_dual_[i];
}

bool DiscreteAdjointOperator::RunStages(StageTrajectory& forward,
                                        const DirkTableau& tableau,
                                        const AdjointForce& force) {
  ForwardTrajectory& nodes = forward.Nodes();
  const int N = nodes.Size() - 1;
  MFEM_VERIFY(N >= 1, "DiscreteAdjointOperator: fewer than two states.");
  MFEM_VERIFY(Height() == forward.Op().Height(),
              "DiscreteAdjointOperator: the twin's layout differs.");
  phi_slot_ = dynamic_cast<PotentialForceSlot*>(&problem_);
  border_slot_ = dynamic_cast<BorderForceSlot*>(&problem_);
  tableau_ = tableau;
  lambda_.clear();
  lambda_.resize(N + 1);
  phi_dual_.clear();
  phi_dual_.resize(N + 1);
  uniform_dual_.assign(N + 1, 0.0);
  omega_dual_.assign(N + 1, Vector());
  mu_.clear();
  stage_lambda_.clear();
  stage_lambda_.resize(N);
  stage_rows_.clear();
  stage_rows_.resize(N);
  stage_dt_.assign(N, 0.0);
  node_dual_.assign(N + 1, Vector());
  dual_step_ = -1;
  const int K = NumBranches();
  const int size = nd_ * nc_;
  const int S = tableau.Stages();
  Vector xbar(Height());  // the dual of the node's state
  xbar = 0.0;
  Vector g, cb(size), ck(size);
  std::vector<Vector> ybar(S);  // the duals of the stages' first states
  // The terms continuous in time: at the nodes with the trapezoid's
  // weights, or at the stages with the solver's.
  const bool at_stages = stage_quadrature_ && (force.HasContinuous() ||
                                               force.HasContinuousPotential());
  for (int n = N; n >= 0; n--) {
    const real_t wR = at_stages || n == N
                          ? 0.0
                          : 0.5 * (nodes.Time(n + 1) - nodes.Time(n));
    const real_t wL = at_stages || n == 0
                          ? 0.0
                          : 0.5 * (nodes.Time(n) - nodes.Time(n - 1));
    // The node's observation: its displacement is the unrelaxed solve for
    // the node's state, K_U u = f + sum_k B^T C_k x_k.
    UseUnrelaxedOperator();
    problem_.AssembleForce(nodes.Time(n));
    if (NodeDual(nodes, force, n, wL + wR, g)) {
      problem_.AddForce(g);
      if (!problem_.Solve()) return false;
      lambda_[n] = detail::MakeGridFunction(ufes_);
      *lambda_[n] = problem_.Displacement();
      lambda_[n]->HostRead();
      detail::ReadRowDuals(problem_, phi_dual_[n], uniform_dual_[n],
                           omega_dual_[n]);
      Coupling(*lambda_[n], cb);
      xbar.HostReadWrite();
      for (int k = 0; k < K; k++) {
        ApplyBranchModulus(k, cb, ck);
        const real_t* c = ck.HostRead();
        real_t* xk = xbar.GetData() + BranchOffset(k);
        for (int j = 0; j < size; j++) xk[j] += c[j];
      }
    }
    if (n == 0) break;
    // The dual of the node's state, as the step before it sees it: kept,
    // one a node, so that the stages' duals can be had again.
    node_dual_[n].SetSize(Height());
    {
      const real_t* x = xbar.HostRead();
      real_t* d = node_dual_[n].HostWrite();
      for (int j = 0; j < xbar.Size(); j++) d[j] = x[j];
    }

    // The step from node n - 1, its stages last to first.
    const int step = n - 1;
    const real_t dt = nodes.Time(n) - nodes.Time(n - 1);
    stage_dt_[step] = dt;
    MFEM_VERIFY(forward.NumStages(step) == S,
                "DiscreteAdjointOperator: the table's stages are not the "
                "forward run's.");
    stage_lambda_[step].resize(S);
    stage_rows_[step].resize(S);
    stage_dual_.resize(S);
    for (int i = S - 1; i >= 0; i--) {
      const StageTrajectory::Stage& stage = forward.GetStage(step, i);
      const real_t h = tableau.a[i][i] * dt;
      MFEM_VERIFY(std::abs(stage.h - h) <= 1e-10 * std::abs(h),
                  "DiscreteAdjointOperator: the table is not the forward "
                  "solver's.");
      Vector& Mbar = stage_dual_[i];
      FormEndDual(dt, i, xbar, ybar, Mbar);
      // The stage's transpose: K_eff lambda = D^T sum_k b_k Mbar_k, then
      // the dual of the state it started from.
      if (!SolveStageDual(h, stage.t, Mbar, at_stages ? &force : nullptr,
                          dt * tableau.b[i])) {
        return false;
      }
      stage_lambda_[step][i] = detail::MakeGridFunction(ufes_);
      *stage_lambda_[step][i] = problem_.Displacement();
      stage_lambda_[step][i]->HostRead();
      detail::ReadRowDuals(problem_, stage_rows_[step][i].phi,
                           stage_rows_[step][i].uniform,
                           stage_rows_[step][i].omega);
      FormStartDual(h, Mbar, *stage_lambda_[step][i], ybar[i]);
    }
    dual_step_ = step;  // stage_dual_ holds this step's
    // x enters x+ and every y_i with coefficient one.
    xbar.HostReadWrite();
    for (int i = 0; i < S; i++) {
      const real_t* y = ybar[i].HostRead();
      for (int j = 0; j < xbar.Size(); j++) xbar[j] += y[j];
    }
  }
  UseUnrelaxedOperator();
  return true;
}

// --- the objective by the solver's quadrature
// ----------------------------------

namespace {

// A dual on the displacement rows with a displacement, over all ranks.
real_t PairRows(const Vector& dual, const GridFunction& u) {
  FiniteElementSpace& fes = *const_cast<FiniteElementSpace*>(u.FESpace());
#ifdef MFEM_USE_MPI
  if (auto* pf = dynamic_cast<ParFiniteElementSpace*>(&fes)) {
    Vector dt(pf->GetTrueVSize()), ut(pf->GetTrueVSize());
    pf->GetProlongationMatrix()->MultTranspose(dual, dt);
    u.GetTrueDofs(ut);
    return InnerProduct(pf->GetComm(), dt, ut);
  }
#endif
  return dual * u;
}

}  // namespace

real_t StageObjective(StageTrajectory& forward, const DirkTableau& tableau,
                      const AdjointForce& force) {
  MFEM_VERIFY(!force.HasContinuousPotential(),
              "StageObjective: displacement-row terms only.");
  ForwardTrajectory& nodes = forward.Nodes();
  const int N = nodes.Size() - 1;
  const real_t span = nodes.Time(N) - nodes.Time(0);
  const real_t tol = 1e-8 * (span > 0.0 ? span : 1.0);
  FiniteElementSpace& ufes = forward.Op().Problem().DisplacementSpace();
  real_t J = 0.0;
  for (int i = 0; i < force.NumObservations(); i++) {
    MFEM_VERIFY(
        !force.ObservationOnPotential(i) && !force.ObservationOnBorder(i),
        "StageObjective: displacement-row terms only.");
    bool found = false;
    for (int n = 0; n <= N && !found; n++) {
      if (std::abs(force.ObservationTime(i) - nodes.Time(n)) > tol) continue;
      found = true;
      // A rank with none of the body has an empty dual and pairs nothing;
      // the pairing itself is over all ranks.
      Vector g(ufes.GetVSize());
      g = 0.0;
      if (force.ObservationDualU(i).Size() > 0) g += force.ObservationDualU(i);
      J += PairRows(g, nodes.Displacement(n));
    }
    MFEM_VERIFY(found, "StageObjective: an observation at no node.");
  }
  if (force.HasContinuous()) {
    Vector g(ufes.GetVSize());
    for (int step = 0; step < N; step++) {
      const real_t dt = nodes.Time(step + 1) - nodes.Time(step);
      MFEM_VERIFY(forward.NumStages(step) == tableau.Stages(),
                  "StageObjective: the table's stages are not the run's.");
      for (int i = 0; i < tableau.Stages(); i++) {
        const StageTrajectory::Stage& stage = forward.GetStage(step, i);
        g = 0.0;
        force.EvalContinuous(stage.t, g);
        J += dt * tableau.b[i] * PairRows(g, *stage.u);
      }
    }
  }
  return J;
}

// --- the driver's stage configuration
// -----------------------------------------

DiscreteAdjointSolver::DiscreteAdjointSolver(
    LinearQuasiStaticProblem& twin, LinearQuasiStaticProblem& source_twin,
    StageTrajectory& forward, const DirkTableau& tableau)
    : forward_(&forward.Nodes()), stages_(&forward), tableau_(tableau) {
  op_ = std::make_unique<DiscreteAdjointOperator>(twin, forward.Op());
  src_ =
      std::make_unique<TangentViscoelasticOperator>(source_twin, forward.Op());
}

real_t DiscreteAdjointSolver::DirectionalStages(const TangentDirection& dir) {
  MFEM_VERIFY(op_->Size() > 0, "DiscreteAdjointSolver: Run() first.");
  src_->SetDirection(dir);
  ForwardTrajectoryData node_data(*forward_);
  const int N = forward_->Size() - 1;
  const int K = op_->NumBranches();
  FiniteElementSpace& fes_u = op_->Problem().DisplacementSpace();
  Vector f_u, cb;
  std::vector<Vector> zeta;
  // As DirectionalEvolution: the displacement-row sources against the
  // consistent duals (global), the internal ones as local sums.
  real_t dJ = 0.0, internal = 0.0;
  // The nodes' unrelaxed solves, where observed.
  for (int n = 0; n <= N; n++) {
    if (!op_->HasLambda(n)) continue;
    src_->ComputeSources(node_data, n, false, f_u, zeta);
    dJ += Dot(f_u, op_->Lambda(n), fes_u);
    op_->Coupling(op_->Lambda(n), cb);
    for (int k = 0; k < K; k++) {
      if (zeta[k].Size() > 0) internal += zeta[k] * cb;
    }
  }
  // The stages: the effective solve's sources with the stage's lambda,
  // the state's source with the dual of the stage's end state.
  for (int step = 0; step < N; step++) {
    StageData stages(*stages_, step);
    for (int i = 0; i < stages.Size(); i++) {
      src_->PrepareStage(stages, i, stages.Step(i));
      src_->ComputeSources(stages, i, true, f_u, zeta);
      const GridFunction& lambda = op_->StageLambda(step, i);
      dJ += Dot(f_u, lambda, fes_u);
      op_->Coupling(lambda, cb);
      for (int k = 0; k < K; k++) {
        if (zeta[k].Size() > 0) internal += zeta[k] * cb;
        const Vector& s = src_->StateSource(k);
        if (s.Size() > 0) {
          Vector dual_k = op_->Branch(op_->StageDual(step, i), k);
          internal += s * dual_k;
        }
      }
    }
  }
  return dJ + SumOverRanks(internal, op_->InternalScalarSpace());
}

}  // namespace Calidore
