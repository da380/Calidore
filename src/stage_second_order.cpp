#include "Calidore/stage_second_order.hpp"

#include <cmath>

#include "Calidore/detail/fem_factory.hpp"
#include "Calidore/discrete_second_order.hpp"

namespace Calidore {

using namespace mfem;

namespace {

// The first-order duals of the observed nodes as TangentData: the
// tangent's unrelaxed Born form of a direction applied to lambda_n. The
// state is not a dual's (the source it would give is not used) and reads
// as zero.
class NodeDualData : public TangentData {
 public:
  NodeDualData(DiscreteAdjointOperator& op, ForwardTrajectory& nodes)
      : op_(op), nodes_(nodes), zero_(op.Height()) {
    zero_ = 0.0;
  }
  int Size() const override { return nodes_.Size(); }
  real_t Time(int n) const override { return nodes_.Time(n); }
  const Vector& State(int) const override { return zero_; }
  const GridFunction& Displacement(int n) override { return op_.Lambda(n); }
  void Strain(int n, Vector& d) override {
    op_.ComputeStrain(op_.Lambda(n), d);
  }

 private:
  DiscreteAdjointOperator& op_;
  ForwardTrajectory& nodes_;
  Vector zero_;
};

// The first-order duals of one step's stages as TangentData: the
// tangent's effective Born form of a direction applied to a stage's
// lambda.
class StageDualData : public TangentData {
 public:
  StageDualData(DiscreteAdjointOperator& op, StageTrajectory& forward,
                int step)
      : op_(op), forward_(forward), step_(step) {}
  int Size() const override { return forward_.NumStages(step_); }
  real_t Time(int i) const override { return forward_.GetStage(step_, i).t; }
  const Vector& State(int i) const override { return op_.StageDual(step_, i); }
  const GridFunction& Displacement(int i) override {
    return op_.StageLambda(step_, i);
  }
  void Strain(int i, Vector& d) override {
    op_.ComputeStrain(op_.StageLambda(step_, i), d);
  }

 private:
  DiscreteAdjointOperator& op_;
  StageTrajectory& forward_;
  int step_;
};

// One step's stages of a tangent run as TangentData.
class TangentStageData : public TangentData {
 public:
  TangentStageData(const TangentStageRecord& record, StageTrajectory& forward,
                   int step)
      : record_(record), forward_(forward), step_(step) {}
  int Size() const override {
    return static_cast<int>(record_.state[step_].size());
  }
  real_t Time(int i) const override { return forward_.GetStage(step_, i).t; }
  const Vector& State(int i) const override { return record_.state[step_][i]; }
  const GridFunction& Displacement(int i) override {
    return *record_.u[step_][i];
  }
  void Strain(int i, Vector& d) override {
    forward_.Op().ComputeStrain(*record_.u[step_][i], d);
  }

 private:
  const TangentStageRecord& record_;
  StageTrajectory& forward_;
  int step_;
};

// 1/tau = mu / eta: d2(1/tau)[a, b] at the nodes of branch k, from the
// directions' nodal d(1/tau) and dmu (DiscreteSecondOrderSolver's).
void SecondInverseRelaxationTime(const DiscreteAdjointOperator& op, int k,
                                 const TangentViscoelasticOperator& a,
                                 const TangentViscoelasticOperator& b,
                                 Vector& d2itau) {
  const int nd = op.NumNodes();
  const Vector& two_mu = op.NodalBranchModulus(k);
  const Vector& itau = op.NodalInverseRelaxationTime(k);
  d2itau.SetSize(nd);
  d2itau = 0.0;
  if (!a.HasDeltaInverseRelaxationTime(k) ||
      !b.HasDeltaInverseRelaxationTime(k)) {
    return;
  }
  for (int q = 0; q < nd; q++) {
    const real_t mu = 0.5 * two_mu[q], eta = mu / itau[q];
    const real_t dmu_a =
        a.HasDeltaBranchModulus(k) ? a.DeltaBranchModulus(k)[q] : 0.0;
    const real_t dmu_b =
        b.HasDeltaBranchModulus(k) ? b.DeltaBranchModulus(k)[q] : 0.0;
    const real_t deta_a =
        eta * (dmu_a / mu - a.DeltaInverseRelaxationTime(k)[q] / itau[q]);
    const real_t deta_b =
        eta * (dmu_b / mu - b.DeltaInverseRelaxationTime(k)[q] / itau[q]);
    d2itau[q] = -(dmu_a * deta_b + dmu_b * deta_a) / (eta * eta) +
                2.0 * mu * deta_a * deta_b / (eta * eta * eta);
  }
}

}  // namespace

StageSecondOrderSolver::StageSecondOrderSolver(
    DiscreteAdjointSolver& first, LinearQuasiStaticProblem& derivative_twin,
    LinearQuasiStaticProblem& source_twin_v, StageTrajectory& forward,
    const DirkTableau& tableau, const TangentTrajectory& tangent_nodes,
    const TangentStageRecord& tangent_stages, const TangentDirection& v)
    : op_(&first.Operator()),
      forward_(&forward),
      tableau_(tableau),
      tangent_nodes_(&tangent_nodes),
      tangent_stages_(&tangent_stages),
      v_(v) {
  const int N = forward.Size() - 1;
  MFEM_VERIFY(op_->Size() == forward.Size(),
              "StageSecondOrderSolver: run the first-order adjoint first.");
  MFEM_VERIFY(tangent_nodes.Size() == forward.Size() &&
                  static_cast<int>(tangent_stages.state.size()) == N,
              "StageSecondOrderSolver: the tangent run and its stages' "
              "record must be of the forward run (SetStageRecord() before "
              "the tangent's run).");
  MFEM_VERIFY(!forward.Op().RefreshesModuliAtPoints(),
              "StageSecondOrderSolver: an assembled stiffness (the cross "
              "term's Born form is assembled).");
  dop_ = std::make_unique<DiscreteAdjointOperator>(derivative_twin,
                                                   forward.Op());
  src_v_ = std::make_unique<TangentViscoelasticOperator>(source_twin_v,
                                                         forward.Op());
  src_v_->SetDirection(v_);
}

real_t StageSecondOrderSolver::Dot(const Vector& dual, const GridFunction& u,
                                   FiniteElementSpace& fes) const {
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

real_t StageSecondOrderSolver::SumOverRanks(real_t local,
                                            FiniteElementSpace& fes) const {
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

bool StageSecondOrderSolver::Run() {
  ForwardTrajectory& nodes = forward_->Nodes();
  const int N = nodes.Size() - 1;
  const int K = op_->NumBranches();
  const int nd = op_->NumNodes(), nc = op_->NumComponents();
  const int size = nd * nc;
  const int S = tableau_.Stages();
  auto& prob = dop_->Problem();
  FiniteElementSpace& fes_u = prob.DisplacementSpace();
  NodeDualData node_duals(*op_, nodes);
  dlambda_.clear();
  dlambda_.resize(N + 1);
  dstage_lambda_.clear();
  dstage_lambda_.resize(N);
  dstage_dual_.assign(N, std::vector<Vector>());
  solves_ = 0;

  // The derivative of the dual of the node's state.
  Vector dxbar(op_->Height());
  dxbar = 0.0;
  dxbar.HostReadWrite();
  Vector cb(size), dcb(size), acc(size), rhs, f_u;
  std::vector<Vector> zeta, dybar(S);

  // dC_k B lambda + C_k B dlambda, added to (or returned as) a branch
  // block.
  auto branch_terms = [&](int k, int i) {
    const Vector& two_mu = op_->NodalBranchModulus(k);
    const int q = i % nd;
    const real_t dmu_v = src_v_->HasDeltaBranchModulus(k)
                             ? src_v_->DeltaBranchModulus(k)[q]
                             : 0.0;
    return two_mu[q] * dcb[i] + 2.0 * dmu_v * cb[i];
  };

  for (int n = N; n >= 0; n--) {
    if (op_->HasLambda(n)) {
      // K_U dlambda_n = -(delta_v K_U) lambda_n.
      src_v_->ComputeSources(node_duals, n, false, f_u, zeta);
      dop_->EngageStep(0.0);
      prob.AssembleForce(nodes.Time(n));
      prob.AddForce(f_u);
      if (!prob.Solve()) return false;
      solves_++;
      dlambda_[n] = detail::MakeGridFunction(&fes_u);
      *dlambda_[n] = prob.Displacement();
      dlambda_[n]->HostRead();
      op_->Coupling(op_->Lambda(n), cb);
      op_->Coupling(*dlambda_[n], dcb);
      cb.HostRead();
      dcb.HostRead();
      for (int k = 0; k < K; k++) {
        real_t* xk = dxbar.GetData() + op_->BranchOffset(k);
        for (int i = 0; i < size; i++) xk[i] += branch_terms(k, i);
      }
    }
    if (n == 0) break;

    const int step = n - 1;
    const real_t dt = nodes.Time(n) - nodes.Time(n - 1);
    StageDualData stage_duals(*op_, *forward_, step);
    dstage_lambda_[step].resize(S);
    dstage_dual_[step].resize(S);
    for (int i = S - 1; i >= 0; i--) {
      const StageTrajectory::Stage& stage = forward_->GetStage(step, i);
      const real_t h = tableau_.a[i][i] * dt;
      // The derivative of the dual of the stage's end state: the table's
      // combination, as the first order's.
      Vector& dMbar = dstage_dual_[step][i];
      dMbar.SetSize(op_->Height());
      {
        real_t* M = dMbar.HostWrite();
        const real_t* x = dxbar.HostRead();
        const real_t w = dt * tableau_.b[i] / h;
        for (int j = 0; j < dMbar.Size(); j++) M[j] = w * x[j];
        for (int l = i + 1; l < S; l++) {
          const real_t a = dt * tableau_.a[l][i] / h;
          if (a == 0.0) continue;
          const real_t* y = dybar[l].HostRead();
          for (int j = 0; j < dMbar.Size(); j++) M[j] += a * y[j];
        }
      }
      const Vector& Mbar = op_->StageDual(step, i);
      const GridFunction& lambda = op_->StageLambda(step, i);
      Mbar.HostRead();
      // K_eff dlambda = D^T sum_k [b dMbar + b' dH Mbar] - (delta_v K_eff)
      // lambda.
      acc = 0.0;
      acc.HostReadWrite();
      for (int k = 0; k < K; k++) {
        const Vector& itau = op_->NodalInverseRelaxationTime(k);
        const bool hd = src_v_->HasDeltaInverseRelaxationTime(k);
        const real_t* mk = Mbar.GetData() + op_->BranchOffset(k);
        const real_t* dmk = dMbar.GetData() + op_->BranchOffset(k);
        for (int q = 0; q < nd; q++) {
          const real_t e = 1.0 / (1.0 + h * itau[q]);
          const real_t dH =
              hd ? h * src_v_->DeltaInverseRelaxationTime(k)[q] : 0.0;
          for (int c = 0; c < nc; c++) {
            const int j = c * nd + q;
            acc[j] += (1.0 - e) * dmk[j] + e * e * dH * mk[j];
          }
        }
      }
      src_v_->PrepareStage(stage_duals, i, h);
      src_v_->ComputeSources(stage_duals, i, true, f_u, zeta);
      dop_->EngageStage(h);
      dop_->StrainMapTranspose(acc, rhs);
      rhs += f_u;
      prob.AssembleForce(stage.t);
      prob.AddForce(rhs);
      if (!prob.Solve()) return false;
      solves_++;
      dstage_lambda_[step][i] = detail::MakeGridFunction(&fes_u);
      *dstage_lambda_[step][i] = prob.Displacement();
      dstage_lambda_[step][i]->HostRead();
      // The derivative of the dual of the state the stage started from.
      op_->Coupling(lambda, cb);
      op_->Coupling(*dstage_lambda_[step][i], dcb);
      cb.HostRead();
      dcb.HostRead();
      dybar[i].SetSize(op_->Height());
      dybar[i].HostWrite();
      for (int k = 0; k < K; k++) {
        const Vector& two_mu = op_->NodalBranchModulus(k);
        const Vector& itau = op_->NodalInverseRelaxationTime(k);
        const bool hd = src_v_->HasDeltaInverseRelaxationTime(k);
        const real_t* mk = Mbar.GetData() + op_->BranchOffset(k);
        const real_t* dmk = dMbar.GetData() + op_->BranchOffset(k);
        real_t* yk = dybar[i].GetData() + op_->BranchOffset(k);
        for (int q = 0; q < nd; q++) {
          const real_t e = 1.0 / (1.0 + h * itau[q]);
          const real_t dH =
              hd ? h * src_v_->DeltaInverseRelaxationTime(k)[q] : 0.0;
          for (int c = 0; c < nc; c++) {
            const int j = c * nd + q;
            yk[j] = e * (dmk[j] + branch_terms(k, j)) -
                    e * e * dH * (mk[j] + two_mu[q] * cb[j]) - dmk[j];
          }
        }
      }
    }
    // x enters x+ and every y_i with coefficient one.
    dxbar.HostReadWrite();
    for (int i = 0; i < S; i++) {
      const real_t* y = dybar[i].HostRead();
      for (int j = 0; j < dxbar.Size(); j++) dxbar[j] += y[j];
    }
  }
  dop_->EngageStep(0.0);
  return true;
}

real_t StageSecondOrderSolver::Directional(
    const TangentDirection& delta,
    LinearQuasiStaticProblem& source_twin_delta) {
  MFEM_VERIFY(!dstage_lambda_.empty(),
              "StageSecondOrderSolver: Run() first.");
  ForwardTrajectory& nodes = forward_->Nodes();
  const int N = nodes.Size() - 1;
  const int K = op_->NumBranches();
  const int nd = op_->NumNodes(), nc = op_->NumComponents();
  FiniteElementSpace& fes_u = op_->Problem().DisplacementSpace();
  const int dim = fes_u.GetMesh()->Dimension();
  const Rheology& rh = op_->Problem().Rheology();
  TangentViscoelasticOperator src_d(source_twin_delta, forward_->Op());
  src_d.SetDirection(delta);
  ForwardTrajectoryData node_data(nodes);
  TangentTrajectoryData tangent_node_data(*tangent_nodes_, forward_->Op());
  Vector f_u, cb, d1, d2itau;
  std::vector<Vector> zeta;
  // H: the displacement-row pairings, each over all ranks; internal: the
  // rank's sums on the internal dofs, reduced once at the end.
  real_t H = 0.0, internal = 0.0;

  // The nodes' unrelaxed solves, where observed: delta's sources on the
  // forward node with the derivative dual, and on the tangent's node with
  // the first-order dual. (The unrelaxed solve is linear in the moduli:
  // no cross term.)
  for (int n = 0; n <= N; n++) {
    if (!op_->HasLambda(n)) continue;
    src_d.ComputeSources(node_data, n, false, f_u, zeta);
    H += Dot(f_u, *dlambda_[n], fes_u);
    op_->Coupling(*dlambda_[n], cb);
    for (int k = 0; k < K; k++) {
      if (zeta[k].Size() > 0) internal += zeta[k] * cb;
    }
    src_d.ComputeSources(tangent_node_data, n, false, f_u, zeta);
    H += Dot(f_u, op_->Lambda(n), fes_u);
    op_->Coupling(op_->Lambda(n), cb);
    for (int k = 0; k < K; k++) {
      if (zeta[k].Size() > 0) internal += zeta[k] * cb;
    }
  }

  for (int step = 0; step < N; step++) {
    StageData stages(*forward_, step);
    TangentStageData tangent_stages(*tangent_stages_, *forward_, step);
    for (int i = 0; i < stages.Size(); i++) {
      const real_t h = stages.Step(i);
      const GridFunction& lambda = op_->StageLambda(step, i);
      const Vector& Mbar = op_->StageDual(step, i);
      const GridFunction& dlambda = *dstage_lambda_[step][i];
      const Vector& dMbar = dstage_dual_[step][i];

      // delta's sources on the forward stage with the derivative duals.
      src_d.PrepareStage(stages, i, h);
      src_d.ComputeSources(stages, i, true, f_u, zeta);
      H += Dot(f_u, dlambda, fes_u);
      op_->Coupling(dlambda, cb);
      for (int k = 0; k < K; k++) {
        if (zeta[k].Size() > 0) internal += zeta[k] * cb;
        const Vector& s = src_d.StateSource(k);
        if (s.Size() > 0) {
          Vector dual_k = op_->Branch(dMbar, k);
          internal += s * dual_k;
        }
      }
      // delta's sources on the tangent's stage with the first-order duals.
      src_d.PrepareStage(tangent_stages, i, h);
      src_d.ComputeSources(tangent_stages, i, true, f_u, zeta);
      H += Dot(f_u, lambda, fes_u);
      op_->Coupling(lambda, cb);
      for (int k = 0; k < K; k++) {
        if (zeta[k].Size() > 0) internal += zeta[k] * cb;
        const Vector& s = src_d.StateSource(k);
        if (s.Size() > 0) {
          Vector dual_k = op_->Branch(Mbar, k);
          internal += s * dual_k;
        }
      }

      // The cross terms: the second derivative of the stage's weights in
      // the model, with the first-order duals on the forward stage. The
      // weights of the directions (DeltaBeta) are those of this h.
      src_v_->PrepareStage(stages, i, h);
      src_d.PrepareStage(stages, i, h);
      const Vector& y = stages.State(i);
      stages.Strain(i, d1);
      y.HostRead();
      d1.HostRead();
      Mbar.HostRead();
      cb.HostRead();
      // The Born cross term: -<lambda, K(sum_k [dbeta_v dmu_d + dbeta_d
      // dmu_v + d2beta mu_k]) u> on the stage's displacement.
      std::vector<std::unique_ptr<Coefficient>> owned;
      std::vector<std::unique_ptr<GridFunction>> fields;
      Coefficient* total = nullptr;
      auto add = [&](Coefficient* c) {
        if (!total) {
          total = c;
        } else {
          owned.push_back(std::make_unique<SumCoefficient>(*total, *c));
          total = owned.back().get();
        }
      };
      for (int k = 0; k < K; k++) {
        const Vector& two_mu = op_->NodalBranchModulus(k);
        const Vector& itau = op_->NodalInverseRelaxationTime(k);
        const bool hv = src_v_->HasDeltaInverseRelaxationTime(k);
        const bool hd = src_d.HasDeltaInverseRelaxationTime(k);
        if (hv && delta.Mu(k)) {
          owned.push_back(std::make_unique<GridFunctionCoefficient>(
              &src_v_->DeltaBeta(k)));
          owned.push_back(std::make_unique<ProductCoefficient>(
              *owned.back(), *delta.Mu(k)));
          add(owned.back().get());
        }
        if (hd && v_.Mu(k)) {
          owned.push_back(
              std::make_unique<GridFunctionCoefficient>(&src_d.DeltaBeta(k)));
          owned.push_back(
              std::make_unique<ProductCoefficient>(*owned.back(), *v_.Mu(k)));
          add(owned.back().get());
        }
        if (hv && hd) {
          SecondInverseRelaxationTime(*op_, k, *src_v_, src_d, d2itau);
          fields.push_back(
              detail::MakeGridFunction(&op_->InternalScalarSpace()));
          GridFunction& d2beta = *fields.back();
          for (int q = 0; q < nd; q++) {
            const real_t e = 1.0 / (1.0 + h * itau[q]);
            const real_t db = e * e, d2b = -2.0 * e * e * e;
            const real_t dh_v = h * src_v_->DeltaInverseRelaxationTime(k)[q];
            const real_t dh_d = h * src_d.DeltaInverseRelaxationTime(k)[q];
            d2beta[q] = -d2b * dh_v * dh_d - db * h * d2itau[q];
          }
          owned.push_back(std::make_unique<GridFunctionCoefficient>(&d2beta));
          owned.push_back(std::make_unique<ProductCoefficient>(
              *owned.back(), rh.BranchShearModulus(k)));
          add(owned.back().get());
        }
        // The nodal cross terms of the branch source and of the state's.
        if (!(hv || hd)) continue;
        const real_t* yk = y.GetData() + op_->BranchOffset(k);
        const real_t* mk = Mbar.GetData() + op_->BranchOffset(k);
        real_t sum = 0.0;
        for (int q = 0; q < nd; q++) {
          const real_t e = 1.0 / (1.0 + h * itau[q]);
          const real_t de = -e * e, db = e * e;
          const real_t d2e = 2.0 * e * e * e, d2b = -d2e;
          const real_t dh_v =
              hv ? h * src_v_->DeltaInverseRelaxationTime(k)[q] : 0.0;
          const real_t dh_d =
              hd ? h * src_d.DeltaInverseRelaxationTime(k)[q] : 0.0;
          const real_t d2h = (hv && hd) ? h * d2itau[q] : 0.0;
          const real_t dmu_v = src_v_->HasDeltaBranchModulus(k)
                                   ? src_v_->DeltaBranchModulus(k)[q]
                                   : 0.0;
          const real_t dmu_d = src_d.HasDeltaBranchModulus(k)
                                   ? src_d.DeltaBranchModulus(k)[q]
                                   : 0.0;
          for (int c = 0; c < nc; c++) {
            const int j = c * nd + q;
            const real_t r1 = de * yk[j];
            const real_t r2 = d2e * yk[j];
            const real_t z = 2.0 * dmu_d * dh_v * r1 + 2.0 * dmu_v * dh_d * r1 +
                             two_mu[q] * (d2h * r1 + dh_d * dh_v * r2);
            sum += cb[j] * z;
            sum += mk[j] * (d2h * (r1 + db * d1[j]) +
                            dh_d * dh_v * (r2 + d2b * d1[j]));
          }
        }
        internal += sum;
      }
      if (total) {
        auto form = detail::MakeBilinearForm(&fes_u);
        form->AddDomainIntegrator(
            new ElasticityIntegrator(*total, -2.0 / dim, 1.0));
        (*form->GetDBFI())[0]->SetIntRule(op_->Problem().StiffnessRule());
        form->Assemble();
        form->Finalize();
        const GridFunction& u = stages.Displacement(i);
        Vector ku(u.Size());
        form->Mult(u, ku);
        H -= Dot(ku, lambda, fes_u);
      }
    }
  }
  return H + SumOverRanks(internal, op_->InternalScalarSpace());
}

}  // namespace Calidore
