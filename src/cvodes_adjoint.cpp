#include "Calidore/cvodes_adjoint.hpp"

#ifdef MFEM_USE_SUNDIALS

#include <cmath>
#include <cstring>

#include "Calidore/detail/fem_factory.hpp"

namespace Calidore {

using namespace mfem;

namespace {

bool Same(const Vector& a, const Vector& b) {
  if (a.Size() != b.Size()) return false;
  if (a.Size() == 0) return true;
  return std::memcmp(a.HostRead(), b.HostRead(), sizeof(real_t) * a.Size()) ==
         0;
}

void Copy(const Vector& a, Vector& b) {
  b.SetSize(a.Size());
  const real_t* ad = a.HostRead();
  real_t* bd = b.HostWrite();
  for (int j = 0; j < a.Size(); j++) bd[j] = ad[j];
}

// mfem's solvers, with the count of steps (which they declare only):
// CVODESSolver for a run whose dual follows, CVODESolver for one alone.
template <class Base>
class Counting : public Base {
 public:
  using Base::Base;
  long Steps() {
    long n = 0;
    CVodeGetNumSteps(this->sundials_mem, &n);
    return n;
  }
};

// The solver of a run with a dual. mfem's wrapper of a vector finds its
// length over all ranks by a reduction that a rank with no entries does
// not make (SundialsNVector::_SetNvecDataAndSize_), so the ranks fall out
// of step where one holds none of the body (a body in a buffer, cut by the
// partition). Given the lengths beforehand, no rank reduces.
class DualSolver : public Counting<CVODESSolver> {
 public:
  using Counting<CVODESSolver>::Counting;
#ifdef MFEM_USE_MPI
  void Presize(MPI_Comm comm, long state, long quadrature) {
    long local[2] = {state, quadrature}, global[2] = {0, 0};
    MPI_Allreduce(local, global, 2, MPI_LONG, MPI_SUM, comm);
    yB->SetSize(static_cast<int>(state), global[0]);
    yy->SetSize(static_cast<int>(state), global[0]);
    qB->SetSize(static_cast<int>(quadrature), global[1]);
  }
#endif
};

template <class Base>
std::unique_ptr<Base> MakeSolver(ViscoelasticOperator& op) {
#ifdef MFEM_USE_MPI
  if (auto* pf = dynamic_cast<ParFiniteElementSpace*>(
          &op.Problem().DisplacementSpace())) {
    return std::make_unique<Base>(pf->GetComm(), CV_BDF);
  }
#endif
  return std::make_unique<Base>(CV_BDF);
}

}  // namespace

// The system as CVODES sees it: the state's rate and its Newton
// correction, the dual's rate and its correction, the kernels' rate.
class CvodesAdjoint::System : public TimeDependentAdjointOperator {
 public:
  // The solver's clock runs from @p shift, not from zero: its tests of
  // having reached a time are relative to the time's size, and a run
  // backward to zero exactly can fall short of it by a rounding and then
  // find no checkpoint behind it.
  System(ViscoelasticOperator& forward, DiscreteAdjointSolver* kernels,
         const AdjointForce* force, Counts& counts, real_t shift)
      : TimeDependentAdjointOperator(forward.Height(), forward.Height()),
        shift_(shift),
        forward_(forward),
        kernels_(kernels),
        force_(force),
        counts_(counts) {}

  real_t Now() const { return GetTime() - shift_; }

  void Mult(const Vector& m, Vector& k) const override {
    forward_.SetTime(Now());
    forward_.Mult(m, k);
    counts_.forward_rate++;
  }

  int SUNImplicitSetup(const Vector&, const Vector&, int, int* jcur,
                       real_t gamma) override {
    gamma_ = gamma;
    *jcur = 1;
    return 0;
  }

  // (I - gamma J) x = b: the backward Euler step of size gamma from b with
  // no load, on the twin.
  int SUNImplicitSolve(const Vector& b, Vector& x, real_t) override {
    MFEM_VERIFY(kernels_, "CvodesAdjoint: no twin for the corrections.");
    DiscreteAdjointOperator& twin = kernels_->Operator();
    twin.SetTime(Now());
    Copy(b, bbuf_);
    twin.ImplicitSolve(gamma_, bbuf_, kbuf_);
    const real_t* bd = bbuf_.HostRead();
    const real_t* kd = kbuf_.HostRead();
    real_t* xd = x.HostWrite();
    for (int j = 0; j < bbuf_.Size(); j++) xd[j] = bd[j] + gamma_ * kd[j];
    counts_.forward_newton++;
    return 0;
  }

  void AdjointRateMult(const Vector& y, Vector& yB,
                       Vector& yBdot) const override {
    EnsureLambda(yB);
    kernels_->Operator().RateTranspose(*lambda_, &yB, out_);
    const real_t* o = out_.HostRead();
    real_t* d = yBdot.HostWrite();
    for (int j = 0; j < out_.Size(); j++) d[j] = -o[j];
  }

  void QuadratureSensitivityMult(const Vector& y, const Vector& yB,
                                 Vector& qBdot) const override {
    EnsureLambda(yB);
    Copy(y, ybuf_);
    const bool ok = forward_.SolveElastic(ybuf_, Now());
    MFEM_VERIFY(ok, "CvodesAdjoint: a forward solve failed.");
    counts_.dual_forward++;
    const GridFunction& u = forward_.Problem().Displacement();
    u.HostRead();
    forward_.ComputeStrain(u, strain_);
    kernels_->KernelRate(u, *lambda_, ybuf_, &strain_, &yB, rate_);
    const real_t* r = rate_.HostRead();
    real_t* q = qBdot.HostWrite();
    for (int j = 0; j < rate_.Size(); j++) q[j] = r[j];
  }

  int SUNImplicitSetupB(const real_t, const Vector&, const Vector&,
                        const Vector&, int, int* jcurB,
                        real_t gammaB) override {
    gammaB_ = gammaB;
    *jcurB = 1;
    return 0;
  }

  // (I - gammaB dfB/dyB) x = b with dfB/dyB = -J^T and gammaB < 0 (the
  // dual runs backward): (I - |gammaB| J^T) x = b, the transposed stage.
  int SUNImplicitSolveB(Vector& x, const Vector& b, real_t) override {
    MFEM_VERIFY(gammaB_ < 0.0,
                "CvodesAdjoint: the dual's gamma is expected "
                "negative (a run backward).");
    Copy(b, bbuf_);
    const bool ok = kernels_->Operator().ImplicitSolveTranspose(-gammaB_, Now(),
                                                                bbuf_, kbuf_);
    if (!ok) return -1;
    const real_t* kd = kbuf_.HostRead();
    real_t* xd = x.HostWrite();
    for (int j = 0; j < kbuf_.Size(); j++) xd[j] = kd[j];
    counts_.dual_newton++;
    return 0;
  }

 private:
  // The lambda of the dual's rate at the current time for yB, kept as a
  // copy while (time, yB) stay.
  void EnsureLambda(const Vector& yB) const {
    const real_t t = Now();
    DiscreteAdjointOperator& twin = kernels_->Operator();
    FiniteElementSpace& ufes = twin.Problem().DisplacementSpace();
    if (lambda_ && lambda_t_ == t) {
      // The verdict is taken over all ranks: one rank's part of yB can be
      // unchanged while another's is not, and the solve is collective.
      int same = Same(yB, lambda_yB_) ? 1 : 0;
#ifdef MFEM_USE_MPI
      if (auto* pf = dynamic_cast<ParFiniteElementSpace*>(&ufes)) {
        MPI_Allreduce(MPI_IN_PLACE, &same, 1, MPI_INT, MPI_LAND,
                      pf->GetComm());
      }
#endif
      if (same) return;
    }
    const Vector* g = nullptr;
    if (force_ && force_->HasContinuous()) {
      gbuf_.SetSize(ufes.GetVSize());
      gbuf_ = 0.0;
      force_->EvalContinuous(t, gbuf_);
      g = &gbuf_;
    }
    const bool ok = twin.SolveRateDual(t, &yB, g);
    MFEM_VERIFY(ok, "CvodesAdjoint: a dual solve failed.");
    counts_.dual_rate++;
    if (!lambda_) lambda_ = detail::MakeGridFunction(&ufes);
    *lambda_ = twin.Problem().Displacement();
    lambda_->HostRead();
    lambda_t_ = t;
    Copy(yB, lambda_yB_);
  }

  real_t shift_;
  ViscoelasticOperator& forward_;
  DiscreteAdjointSolver* kernels_;
  const AdjointForce* force_;
  Counts& counts_;
  real_t gamma_ = 0.0, gammaB_ = 0.0;
  mutable std::unique_ptr<GridFunction> lambda_;
  mutable real_t lambda_t_ = 0.0;
  mutable Vector lambda_yB_;
  mutable Vector gbuf_, out_, ybuf_, strain_, rate_;
  Vector bbuf_, kbuf_;
};

CvodesAdjoint::CvodesAdjoint(ViscoelasticOperator& forward,
                             DiscreteAdjointSolver& kernels,
                             const Options& options)
    : forward_(forward), kernels_(kernels), options_(options) {
  MFEM_VERIFY(forward.IsLinear(), "CvodesAdjoint: a linear rheology.");
  MFEM_VERIFY(kernels.Operator().Height() == forward.Height(),
              "CvodesAdjoint: the twin's layout differs.");
  Sundials::Init();
}

CvodesAdjoint::~CvodesAdjoint() = default;

bool CvodesAdjoint::Forward(real_t t_end, Vector& m) {
  counts_ = Counts();
  const real_t shift = t_end;
  System system(forward_, &kernels_, nullptr, counts_, shift);
  system.SetTime(shift);
  auto cvodes = MakeSolver<Counting<CVODESolver>>(forward_);
  cvodes->Init(system);
  cvodes->SetSStolerances(options_.rel_tol, options_.abs_tol);
  cvodes->SetMaxNSteps(options_.max_steps);
  m.SetSize(forward_.Height());
  m = 0.0;
  m.HostReadWrite();
  real_t t = shift, dt = t_end;
  cvodes->Step(m, t, dt);
  counts_.forward_steps = cvodes->Steps();
  forward_.InvalidateDisplacement();
  return forward_.SolveElastic(m, t_end);
}

bool CvodesAdjoint::Run(real_t t_end, const AdjointForce& force) {
  MFEM_VERIFY(!force.HasContinuousPotential(),
              "CvodesAdjoint: displacement-row terms only.");
  DiscreteAdjointOperator& twin = kernels_.Operator();
  FiniteElementSpace& ufes = twin.Problem().DisplacementSpace();
  const int nq = twin.NumNodes() * kernels_.NumKernels();
  counts_ = Counts();
  const real_t shift = t_end;
  System system(forward_, &kernels_, &force, counts_, shift);
  system.SetTime(shift);
  auto cvodes = MakeSolver<DualSolver>(forward_);
#ifdef MFEM_USE_MPI
  if (auto* pf = dynamic_cast<ParFiniteElementSpace*>(&ufes)) {
    cvodes->Presize(pf->GetComm(), forward_.Height(), nq);
  }
#endif
  cvodes->Init(system);
  cvodes->SetSStolerances(options_.rel_tol, options_.abs_tol);
  cvodes->SetMaxNSteps(options_.max_steps);
  cvodes->InitAdjointSolve(options_.checkpoint_steps,
                           options_.hermite ? CV_HERMITE : CV_POLYNOMIAL);
  Vector m(forward_.Height());
  m = 0.0;
  m.HostReadWrite();
  real_t t = shift, dt = t_end;
  cvodes->Step(m, t, dt);
  counts_.forward_steps = cvodes->Steps();
  // CVODES would run the state again from a checkpoint to have a later
  // interval's record, and trusts the second run to take the first's
  // steps; ours need not (a solve by iteration starts from the last
  // solution, so a right-hand side does not repeat to the bit), and a
  // longer second run overruns CVODES' record. One interval, then.
  MFEM_VERIFY(counts_.forward_steps <= options_.checkpoint_steps,
              "CvodesAdjoint: the forward run took "
                  << counts_.forward_steps << " steps, the record holds "
                  << options_.checkpoint_steps
                  << " (Options::checkpoint_steps).");

  // The end: the observations there give the dual its last value, and the
  // kernels their part at fixed state.
  Vector g_end(ufes.GetVSize());
  g_end = 0.0;
  bool any = false;
  for (int i = 0; i < force.NumObservations(); i++) {
    MFEM_VERIFY(
        std::abs(force.ObservationTime(i) - t_end) <= 1e-8 * std::abs(t_end),
        "CvodesAdjoint: point observations at the end time only.");
    MFEM_VERIFY(
        !force.ObservationOnPotential(i) && !force.ObservationOnBorder(i),
        "CvodesAdjoint: displacement-row terms only.");
    if (force.ObservationDualU(i).Size() > 0) {
      g_end += force.ObservationDualU(i);
      any = true;
    }
  }
#ifdef MFEM_USE_MPI
  // Over all ranks: a rank with none of the body has an empty dual, and
  // the solves below are collective.
  if (auto* pf = dynamic_cast<ParFiniteElementSpace*>(&ufes)) {
    int flag = any ? 1 : 0;
    MPI_Allreduce(MPI_IN_PLACE, &flag, 1, MPI_INT, MPI_MAX, pf->GetComm());
    any = flag != 0;
  }
#endif
  Vector yB(forward_.Height()), direct(nq);
  yB = 0.0;
  direct = 0.0;
  yB.HostReadWrite();
  direct.HostReadWrite();
  if (any) {
    if (!twin.SolveRateDual(t_end, nullptr, &g_end)) return false;
    counts_.dual_rate++;
    auto lambda = detail::MakeGridFunction(&ufes);
    *lambda = twin.Problem().Displacement();
    lambda->HostRead();
    twin.RateTranspose(*lambda, nullptr, yB);
    forward_.InvalidateDisplacement();
    if (!forward_.SolveElastic(m, t_end)) return false;
    counts_.dual_forward++;
    const GridFunction& u = forward_.Problem().Displacement();
    u.HostRead();
    kernels_.KernelRate(u, *lambda, m, nullptr, nullptr, direct);
  }

  system.SetTime(shift + t_end);
  cvodes->InitB(system);
  cvodes->SetSStolerancesB(options_.rel_tol_dual, options_.abs_tol_dual);
  Vector qB(nq);
  qB = 0.0;
  qB.HostReadWrite();
  cvodes->InitQuadIntegrationB(qB, options_.rel_tol_kernel,
                               options_.abs_tol_kernel);
  cvodes->SetMaxNStepsB(options_.max_steps);
  real_t tB = shift + t_end, dtB = t_end;
  cvodes->StepB(yB, tB, dtB);
  Vector dG(nq);
  system.SetTime(shift + t_end);  // EvalQuadIntegrationB's check of the time
  cvodes->EvalQuadIntegrationB(shift, dG);
  const real_t* a = dG.HostRead();
  const real_t* b = direct.HostRead();
  Vector total(nq);
  real_t* c = total.HostWrite();
  for (int j = 0; j < nq; j++) c[j] = a[j] + b[j];
  kernels_.SetKernelDuals(total);
  twin.UseUnrelaxedOperator();
  return true;
}

}  // namespace Calidore

#endif  // MFEM_USE_SUNDIALS
