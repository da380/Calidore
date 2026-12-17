/**
 * @file referential_problem.cpp
 * @brief Implementation of the radial vacuum and fluid extensions, the
 * slip-interface block builders, ReferentialElasticRheology,
 * LinearQuasiStaticReferentialSelfGravitatingProblem and
 * LinearQuasiStaticReferentialSelfGravitatingSlipProblem.
 */

#include "Calidore/referential_problem.hpp"

#include <cmath>
#include <functional>
#include <limits>
#include <numbers>

#include "Calidore/detail/fem_factory.hpp"
#include "Calidore/background.hpp"
#include "Calidore/elastic_tensor.hpp"
#include "Calidore/lininteg.hpp"
#include "Calidore/mesh.hpp"

namespace Calidore {

using namespace mfem;

namespace {

// A solver made when it is first applied.
class DeferredSolver : public Solver {
 public:
  DeferredSolver(int size, std::function<std::unique_ptr<Solver>()> make)
      : Solver(size), make_(std::move(make)) {}

  void SetOperator(const Operator&) override {
    MFEM_ABORT("DeferredSolver: the operator is its maker's.");
  }

  void Mult(const Vector& x, Vector& y) const override {
    if (!solver_) {
      solver_ = make_();
    }
    solver_->iterative_mode = iterative_mode;
    solver_->Mult(x, y);
  }

 private:
  std::function<std::unique_ptr<Solver>()> make_;
  mutable std::unique_ptr<Solver> solver_;
};

constexpr real_t kPi = std::numbers::pi_v<real_t>;

/// Stiffness of the referential rheology: the total-Lagrangian split,
/// fixed integrators, weights no-ops.
class ReferentialStiffness : public ElasticStiffness {
 public:
  ReferentialStiffness(MatrixCoefficient& C, MatrixCoefficient& S,
                       Diffeomorphism& map)
      : C_(&C), S_(&S), map_(&map) {}

  void AddIntegrators(BilinearForm& form, Array<int>* marker) override {
    auto add = [&](BilinearFormIntegrator* i) {
      if (marker) {
        form.AddDomainIntegrator(i, *marker);
      } else {
        form.AddDomainIntegrator(i);
      }
    };
    add(new MaterialStiffnessIntegrator(*C_, *map_));
    add(new GeometricStiffnessIntegrator(*S_));
  }

  void SetRelaxationWeights(const std::vector<Coefficient*>&) override {}
  void ClearRelaxationWeights() override {}
  bool IsRelaxed() const override { return false; }

 private:
  MatrixCoefficient* C_;
  MatrixCoefficient* S_;
  Diffeomorphism* map_;
};

}  // namespace

SlipInterfaceBlocks NewSlipInterfaceMatrix(FiniteElementSpace& fes_s,
                                           const SparseMatrix& J,
                                           const Array<int>& interface_marker,
                                           Coefficient& pi,
                                           Diffeomorphism& map) {
  // The one-sided kernel G on the solid side.
  Array<int> marker(interface_marker);
  BilinearForm g(&fes_s);
  g.AddBoundaryIntegrator(new SlipInterfacePressureIntegrator(pi, map),
                          marker);
  g.Assemble();
  g.Finalize();
  const SparseMatrix& G = g.SpMat();
  std::unique_ptr<SparseMatrix> Gt(Transpose(G));

  // B = (S^T G D + D^T G^T S)/2, S = [I, J], D = [I, -J]:
  //   ss =  (G + G^T)/2,          sf = (G^T - G)/2 J,
  //   fs = sf^T,                  ff = -J^T (G + G^T)/2 J.
  std::unique_ptr<SparseMatrix> Gsym(Add(0.5, G, 0.5, *Gt));
  std::unique_ptr<SparseMatrix> Gskew(Add(0.5, *Gt, -0.5, G));
  std::unique_ptr<SparseMatrix> Jt(Transpose(J));

  // Normal convention: the derivation's N points OUT OF THE FLUID, but
  // assembly on the solid submesh supplies the solid's outward normal,
  // which is -N -- hence the overall minus on every block (pinned by
  // the discrete-vs-quadrature cross-check).
  SlipInterfaceBlocks B;
  B.ss = std::make_unique<SparseMatrix>(*Gsym);
  *B.ss *= -1.0;
  B.sf.reset(mfem::Mult(*Gskew, J));
  *B.sf *= -1.0;
  B.fs.reset(Transpose(*B.sf));
  std::unique_ptr<SparseMatrix> tmp(mfem::Mult(*Jt, *Gsym));
  B.ff.reset(mfem::Mult(*tmp, J));
  return B;
}

SlipGravityInterfaceBlocks NewSlipGravityInterfaceMatrix(
    FiniteElementSpace& fes_s, FiniteElementSpace& fes_zs,
    const SparseMatrix& J, const SparseMatrix& Jz,
    const Array<int>& interface_marker, VectorCoefficient& grad_zeta0,
    real_t G_newton, Diffeomorphism& map) {
  Array<int> marker(interface_marker);

  // The one-sided vector kernel G_A on the solid side.
  BilinearForm ga(&fes_s);
  ga.AddBoundaryIntegrator(
      new SlipInterfaceGravityIntegrator(grad_zeta0, G_newton, map), marker);
  ga.Assemble();
  ga.Finalize();
  const SparseMatrix& GA = ga.SpMat();
  std::unique_ptr<SparseMatrix> GAt(Transpose(GA));
  std::unique_ptr<SparseMatrix> Gsym(Add(0.5, GA, 0.5, *GAt));
  std::unique_ptr<SparseMatrix> Gskew(Add(0.5, *GAt, -0.5, GA));
  std::unique_ptr<SparseMatrix> Jt(Transpose(J));

  // The one-sided scalar--vector kernel M_q (vector test rows, scalar
  // trial columns).
  MixedBilinearForm mq(&fes_zs, &fes_s);
  mq.AddBoundaryIntegrator(
      new SlipInterfaceGravityScalarIntegrator(grad_zeta0, G_newton, map),
      marker);
  mq.Assemble();
  mq.Finalize();
  const SparseMatrix& Mq = mq.SpMat();

  // Signs: PLUS against B_Sigma's minus (see the header note); pinned
  // by the discrete-vs-quadrature cross-check.
  SlipGravityInterfaceBlocks B;
  B.ss = std::make_unique<SparseMatrix>(*Gsym);
  B.sf.reset(mfem::Mult(*Gskew, J));
  B.fs.reset(Transpose(*B.sf));
  {
    std::unique_ptr<SparseMatrix> tmp(mfem::Mult(*Jt, *Gsym));
    B.ff.reset(mfem::Mult(*tmp, J));
    *B.ff *= -1.0;
  }
  B.vz_ss = std::make_unique<SparseMatrix>(Mq);
  *B.vz_ss *= 0.5;
  B.vz_sf.reset(mfem::Mult(Mq, Jz));
  *B.vz_sf *= 0.5;
  {
    std::unique_ptr<SparseMatrix> JtM(mfem::Mult(*Jt, Mq));
    B.vz_fs = std::make_unique<SparseMatrix>(*JtM);
    *B.vz_fs *= -0.5;
    B.vz_ff.reset(mfem::Mult(*JtM, Jz));
    *B.vz_ff *= -0.5;
  }
  return B;
}

std::unique_ptr<mfem::SparseMatrix> NewRadialVacuumExtension(
    FiniteElementSpace& body_fes, FiniteElementSpace& buffer_fes,
    real_t r_body, real_t r_outer, real_t taper_power, real_t pullback,
    real_t radial_power) {
  MFEM_VERIFY(body_fes.FEColl() == buffer_fes.FEColl() &&
                  body_fes.GetVDim() == buffer_fes.GetVDim(),
              "NewRadialVacuumExtension: the spaces must share a "
              "collection and vdim.");
  Mesh* body = body_fes.GetMesh();
  Mesh* buffer = buffer_fes.GetMesh();
  const int dim = body->Dimension();

  // The shared parent and the trace pairing.
  auto* body_sub = dynamic_cast<SubMesh*>(body);
  auto* buffer_sub = dynamic_cast<SubMesh*>(buffer);
  MFEM_VERIFY(body_sub && buffer_sub &&
                  body_sub->GetParent() == buffer_sub->GetParent(),
              "NewRadialVacuumExtension: both spaces must live on SubMeshes "
              "of one parent.");
  FiniteElementSpace parent_fes(
      const_cast<Mesh*>(static_cast<const Mesh*>(body_sub->GetParent())),
      const_cast<FiniteElementCollection*>(body_fes.FEColl()),
      body_fes.GetVDim(), body_fes.GetOrdering());
  SubMeshDofInjection inj_body(body_fes, parent_fes);
  SubMeshDofInjection inj_buffer(buffer_fes, parent_fes);
  auto J = NewSubMeshPairingMatrix(inj_buffer, inj_body);  // buffer x body

  // Scalar nodal coordinates of the buffer space.
  const int ns_buf = buffer_fes.GetNDofs();
  DenseMatrix coords(dim, ns_buf);
  {
    Array<int> dofs;
    Vector x(dim);
    for (int e = 0; e < buffer->GetNE(); e++) {
      const auto* fe = buffer_fes.GetFE(e);
      auto* T = buffer->GetElementTransformation(e);
      buffer_fes.GetElementDofs(e, dofs);
      const auto& nodes = fe->GetNodes();
      for (int i = 0; i < dofs.Size(); i++) {
        T->Transform(nodes.IntPoint(i), x);
        for (int d = 0; d < dim; d++) {
          coords(d, dofs[i]) = x(d);
        }
      }
    }
  }

  // Which buffer scalar dofs are paired (the trace): from the vdof
  // pairing's rows (component 0 suffices for byNODES ordering).
  std::vector<char> paired(ns_buf, 0);
  for (int sb = 0; sb < ns_buf; sb++) {
    if (J->RowSize(buffer_fes.DofToVDof(sb, 0)) > 0) {
      paired[sb] = 1;
    }
  }

  // Locate the interior nodes' surface projections in the body mesh.
  std::vector<int> interior;
  for (int sb = 0; sb < ns_buf; sb++) {
    if (!paired[sb]) {
      interior.push_back(sb);
    }
  }
  DenseMatrix pts(dim, static_cast<int>(interior.size()));
  for (std::size_t i = 0; i < interior.size(); i++) {
    real_t r = 0.0;
    for (int d = 0; d < dim; d++) {
      r += coords(d, interior[i]) * coords(d, interior[i]);
    }
    r = std::sqrt(r);
    const real_t scale = pullback * r_body / std::max(r, real_t(1e-30));
    for (int d = 0; d < dim; d++) {
      pts(d, i) = scale * coords(d, interior[i]);
    }
  }
  Array<int> elem;
  Array<IntegrationPoint> ips;
  if (pts.Width() > 0) {
    LocatePoints(*body, pts, elem, ips);
    // Retry unfound projections deeper inside the body (the curved
    // discrete boundary can dip below the nominal radius); the interior
    // rule is a gauge choice, so the retreat costs nothing.
    for (real_t factor : {0.99, 0.97, 0.9}) {
      int missing = 0;
      for (int i = 0; i < elem.Size(); i++) {
        if (elem[i] < 0) {
          missing++;
        }
      }
      if (missing == 0) {
        break;
      }
      DenseMatrix retry(dim, missing);
      std::vector<int> which;
      for (int i = 0; i < elem.Size(); i++) {
        if (elem[i] < 0) {
          for (int d = 0; d < dim; d++) {
            // (At the factor times the first point's radius, as the
            // parallel overload has it: the two then give one operator.)
            retry(d, static_cast<int>(which.size())) = pts(d, i) * factor;
          }
          which.push_back(i);
        }
      }
      Array<int> elem2;
      Array<IntegrationPoint> ips2;
      LocatePoints(*body, retry, elem2, ips2);
      for (std::size_t j = 0; j < which.size(); j++) {
        if (elem2[j] >= 0) {
          elem[which[j]] = elem2[j];
          ips[which[j]] = ips2[j];
        }
      }
    }
  }

  auto E = std::make_unique<SparseMatrix>(buffer_fes.GetVSize(),
                                          body_fes.GetVSize());
  const int vdim = body_fes.GetVDim();
  // Trace rows: copy the body values exactly.
  {
    Array<int> cols;
    Vector vals;
    for (int sb = 0; sb < ns_buf; sb++) {
      if (!paired[sb]) {
        continue;
      }
      for (int k = 0; k < vdim; k++) {
        const int row = buffer_fes.DofToVDof(sb, k);
        J->GetRow(row, cols, vals);
        for (int j = 0; j < cols.Size(); j++) {
          E->Set(row, cols[j], vals[j]);
        }
      }
    }
  }
  // Interior rows: tapered radial interpolation.
  {
    Array<int> dofs;
    Vector shape;
    for (std::size_t i = 0; i < interior.size(); i++) {
      const int sb = interior[i];
      MFEM_VERIFY(elem[i] >= 0,
                  "NewRadialVacuumExtension: surface projection not found "
                  "in the body mesh; reduce `pullback`.");
      real_t r = 0.0;
      for (int d = 0; d < dim; d++) {
        r += coords(d, sb) * coords(d, sb);
      }
      r = std::sqrt(r);
      real_t t = (r_outer - r) / (r_outer - r_body);
      t = std::min(real_t(1), std::max(real_t(0), t));
      t = std::pow(t, taper_power);
      if (radial_power != 0.0) {
        t *= std::pow(r / r_body, radial_power);
      }
      if (t == 0.0) {
        continue;
      }
      const auto* fe = body_fes.GetFE(elem[i]);
      shape.SetSize(fe->GetDof());
      fe->CalcShape(ips[i], shape);
      body_fes.GetElementDofs(elem[i], dofs);
      for (int k = 0; k < vdim; k++) {
        const int row = buffer_fes.DofToVDof(sb, k);
        for (int a = 0; a < dofs.Size(); a++) {
          E->Set(row, body_fes.DofToVDof(dofs[a], k), t * shape(a));
        }
      }
    }
  }
  E->Finalize();
  return E;
}

std::unique_ptr<mfem::SparseMatrix> NewRadialFluidExtension(
    FiniteElementSpace& solid_fes, FiniteElementSpace& fluid_fes,
    real_t r_interface, real_t taper_power, real_t pushout, real_t r_inner) {
  MFEM_VERIFY(solid_fes.FEColl() == fluid_fes.FEColl() &&
                  solid_fes.GetVDim() == fluid_fes.GetVDim(),
              "NewRadialFluidExtension: the spaces must share a "
              "collection and vdim.");
  Mesh* solid = solid_fes.GetMesh();
  Mesh* fluid = fluid_fes.GetMesh();
  const int dim = solid->Dimension();

  // The shared parent and the trace pairing.
  auto* solid_sub = dynamic_cast<SubMesh*>(solid);
  auto* fluid_sub = dynamic_cast<SubMesh*>(fluid);
  MFEM_VERIFY(solid_sub && fluid_sub &&
                  solid_sub->GetParent() == fluid_sub->GetParent(),
              "NewRadialFluidExtension: both spaces must live on SubMeshes "
              "of one parent.");
  FiniteElementSpace parent_fes(
      const_cast<Mesh*>(static_cast<const Mesh*>(solid_sub->GetParent())),
      const_cast<FiniteElementCollection*>(solid_fes.FEColl()),
      solid_fes.GetVDim(), solid_fes.GetOrdering());
  SubMeshDofInjection inj_solid(solid_fes, parent_fes);
  SubMeshDofInjection inj_fluid(fluid_fes, parent_fes);
  auto J = NewSubMeshPairingMatrix(inj_fluid, inj_solid);  // fluid x solid

  // Scalar nodal coordinates of the fluid space.
  const int ns_flu = fluid_fes.GetNDofs();
  DenseMatrix coords(dim, ns_flu);
  {
    Array<int> dofs;
    Vector x(dim);
    for (int e = 0; e < fluid->GetNE(); e++) {
      const auto* fe = fluid_fes.GetFE(e);
      auto* T = fluid->GetElementTransformation(e);
      fluid_fes.GetElementDofs(e, dofs);
      const auto& nodes = fe->GetNodes();
      for (int i = 0; i < dofs.Size(); i++) {
        T->Transform(nodes.IntPoint(i), x);
        for (int d = 0; d < dim; d++) {
          coords(d, dofs[i]) = x(d);
        }
      }
    }
  }

  // Which fluid scalar dofs are paired (the interface trace).
  std::vector<char> paired(ns_flu, 0);
  for (int sb = 0; sb < ns_flu; sb++) {
    if (J->RowSize(fluid_fes.DofToVDof(sb, 0)) > 0) {
      paired[sb] = 1;
    }
  }

  // Interior nodes carrying a nonzero taper. A node at (or numerically
  // at) the centre has t = 0 and an undefined radial direction, so its
  // row is simply left zero -- a valid piece of the gauge.
  std::vector<int> interior;
  std::vector<real_t> taper;
  for (int sb = 0; sb < ns_flu; sb++) {
    if (paired[sb]) {
      continue;
    }
    real_t r = 0.0;
    for (int d = 0; d < dim; d++) {
      r += coords(d, sb) * coords(d, sb);
    }
    r = std::sqrt(r);
    real_t t = (r - r_inner) / (r_interface - r_inner);
    t = std::min(real_t(1), std::max(real_t(0), t));
    t = std::pow(t, taper_power);
    if (t > 0.0 && r > 1e-12 * r_interface) {
      interior.push_back(sb);
      taper.push_back(t);
    }
  }

  // Locate the interior nodes' interface projections in the solid mesh,
  // pushed slightly OUTWARD (pushout > 1): the solid lies outside the
  // interface, and its discrete inner boundary can bulge above the
  // nominal radius. The interior rule is a gauge choice, so the push
  // costs nothing.
  DenseMatrix pts(dim, static_cast<int>(interior.size()));
  for (std::size_t i = 0; i < interior.size(); i++) {
    real_t r = 0.0;
    for (int d = 0; d < dim; d++) {
      r += coords(d, interior[i]) * coords(d, interior[i]);
    }
    r = std::sqrt(r);
    const real_t scale = pushout * r_interface / r;
    for (int d = 0; d < dim; d++) {
      pts(d, i) = scale * coords(d, interior[i]);
    }
  }
  Array<int> elem;
  Array<IntegrationPoint> ips;
  if (pts.Width() > 0) {
    LocatePoints(*solid, pts, elem, ips);
    // Retry unfound projections deeper inside the solid (further out).
    for (real_t factor : {1.01, 1.03, 1.1}) {
      int missing = 0;
      for (int i = 0; i < elem.Size(); i++) {
        if (elem[i] < 0) {
          missing++;
        }
      }
      if (missing == 0) {
        break;
      }
      DenseMatrix retry(dim, missing);
      std::vector<int> which;
      for (int i = 0; i < elem.Size(); i++) {
        if (elem[i] < 0) {
          for (int d = 0; d < dim; d++) {
            // (At the factor times the first point's radius, as the
            // parallel overload has it: the two then give one operator.)
            retry(d, static_cast<int>(which.size())) = pts(d, i) * factor;
          }
          which.push_back(i);
        }
      }
      Array<int> elem2;
      Array<IntegrationPoint> ips2;
      LocatePoints(*solid, retry, elem2, ips2);
      for (std::size_t j = 0; j < which.size(); j++) {
        if (elem2[j] >= 0) {
          elem[which[j]] = elem2[j];
          ips[which[j]] = ips2[j];
        }
      }
    }
  }

  auto E = std::make_unique<SparseMatrix>(fluid_fes.GetVSize(),
                                          solid_fes.GetVSize());
  const int vdim = solid_fes.GetVDim();
  // Trace rows: copy the solid values exactly.
  {
    Array<int> cols;
    Vector vals;
    for (int sb = 0; sb < ns_flu; sb++) {
      if (!paired[sb]) {
        continue;
      }
      for (int k = 0; k < vdim; k++) {
        const int row = fluid_fes.DofToVDof(sb, k);
        J->GetRow(row, cols, vals);
        for (int j = 0; j < cols.Size(); j++) {
          E->Set(row, cols[j], vals[j]);
        }
      }
    }
  }
  // Interior rows: tapered radial interpolation of the solid interface trace.
  {
    Array<int> dofs;
    Vector shape;
    for (std::size_t i = 0; i < interior.size(); i++) {
      const int sb = interior[i];
      MFEM_VERIFY(elem[i] >= 0,
                  "NewRadialFluidExtension: interface projection not found "
                  "in the solid mesh; increase `pushout`.");
      const real_t t = taper[i];
      const auto* fe = solid_fes.GetFE(elem[i]);
      shape.SetSize(fe->GetDof());
      fe->CalcShape(ips[i], shape);
      solid_fes.GetElementDofs(elem[i], dofs);
      for (int k = 0; k < vdim; k++) {
        const int row = fluid_fes.DofToVDof(sb, k);
        for (int a = 0; a < dofs.Size(); a++) {
          E->Set(row, solid_fes.DofToVDof(dofs[a], k), t * shape(a));
        }
      }
    }
  }
  E->Finalize();
  return E;
}

#ifdef MFEM_USE_MPI
std::unique_ptr<mfem::HypreParMatrix> NewRadialFluidExtension(
    ParFiniteElementSpace& solid_fes, ParFiniteElementSpace& fluid_fes,
    real_t r_interface, real_t taper_power, real_t pushout, real_t r_inner) {
  MFEM_VERIFY(solid_fes.FEColl() == fluid_fes.FEColl() &&
                  solid_fes.GetVDim() == fluid_fes.GetVDim(),
              "NewRadialFluidExtension: the spaces must share a "
              "collection and vdim.");
  auto* solid_sub = dynamic_cast<ParSubMesh*>(solid_fes.GetParMesh());
  auto* fluid_sub = dynamic_cast<ParSubMesh*>(fluid_fes.GetParMesh());
  MFEM_VERIFY(solid_sub && fluid_sub &&
                  solid_sub->GetParent() == fluid_sub->GetParent(),
              "NewRadialFluidExtension: both spaces must live on "
              "ParSubMeshes of one parent.");
  MPI_Comm comm = solid_fes.GetComm();
  const int dim = solid_sub->Dimension();
  const int vdim = solid_fes.GetVDim();

  ParFiniteElementSpace parent_fes(
      const_cast<ParMesh*>(static_cast<const ParMesh*>(solid_sub->GetParent())),
      const_cast<FiniteElementCollection*>(solid_fes.FEColl()), vdim,
      solid_fes.GetOrdering());
  SubMeshDofInjection inj_solid(solid_fes, parent_fes);
  SubMeshDofInjection inj_fluid(fluid_fes, parent_fes);
  auto J = NewSubMeshPairingTrueDofMatrix(inj_fluid, inj_solid);

  // Paired (interface trace) rows of the owned fluid true dofs.
  const int nrows = fluid_fes.GetTrueVSize();
  std::vector<char> paired(nrows, 0);
  {
    SparseMatrix diag, offd;
    HYPRE_BigInt* cmap = nullptr;
    J->GetDiag(diag);
    J->GetOffd(offd, cmap);
    for (int t = 0; t < nrows; t++) {
      if (diag.RowSize(t) + offd.RowSize(t) > 0) {
        paired[t] = 1;
      }
    }
  }

  // Scalar nodal coordinates of the fluid space (local).
  const int ns_flu = fluid_fes.GetNDofs();
  DenseMatrix coords(dim, ns_flu);
  {
    Array<int> dofs;
    Vector x(dim);
    for (int e = 0; e < fluid_sub->GetNE(); e++) {
      const auto* fe = fluid_fes.GetFE(e);
      auto* T = fluid_sub->GetElementTransformation(e);
      fluid_fes.GetElementDofs(e, dofs);
      const auto& nodes = fe->GetNodes();
      for (int i = 0; i < dofs.Size(); i++) {
        T->Transform(nodes.IntPoint(i), x);
        for (int d = 0; d < dim; d++) {
          coords(d, dofs[i]) = x(d);
        }
      }
    }
  }

  // The owned, unpaired scalar nodes with a live taper: the queries.
  // Centre nodes (undefined radial direction) keep zero rows -- gauge.
  struct Query {
    int sdof;
    real_t t, r;
  };
  std::vector<Query> queries;
  for (int sb = 0; sb < ns_flu; sb++) {
    const int lt0 = fluid_fes.GetLocalTDofNumber(fluid_fes.DofToVDof(sb, 0));
    if (lt0 < 0 || paired[lt0]) {
      continue;
    }
    real_t r = 0.0;
    for (int d = 0; d < dim; d++) {
      r += coords(d, sb) * coords(d, sb);
    }
    r = std::sqrt(r);
    real_t t = (r - r_inner) / (r_interface - r_inner);
    t = std::min(real_t(1), std::max(real_t(0), t));
    t = std::pow(t, taper_power);
    if (t == 0.0 || r <= 1e-12 * r_interface) {
      continue;
    }
    queries.push_back({sb, t, r});
  }

  // Interpolation rows, resolved over retry rounds pushing OUTWARD into
  // the solid (its discrete inner boundary can bulge above the nominal
  // radius); the query-reply exchange as in NewRadialVacuumExtension.
  std::vector<std::vector<HYPRE_BigInt>> row_cols(queries.size());
  std::vector<std::vector<real_t>> row_vals(queries.size());
  std::vector<char> resolved(queries.size(), 0);
  int ranks = 0, rank = 0;
  MPI_Comm_size(comm, &ranks);
  MPI_Comm_rank(comm, &rank);

  for (real_t factor : {1.0, 1.01, 1.03, 1.1}) {
    std::vector<real_t> my_pts;
    std::vector<int> my_qid;
    for (std::size_t q = 0; q < queries.size(); q++) {
      if (resolved[q]) {
        continue;
      }
      const int sb = queries[q].sdof;
      const real_t scale = factor * pushout * r_interface / queries[q].r;
      for (int d = 0; d < dim; d++) {
        my_pts.push_back(scale * coords(d, sb));
      }
      my_qid.push_back(static_cast<int>(q));
    }
    int my_n = static_cast<int>(my_qid.size());
    std::vector<int> counts(ranks), displs(ranks + 1, 0);
    MPI_Allgather(&my_n, 1, MPI_INT, counts.data(), 1, MPI_INT, comm);
    long long total = 0;
    for (int p = 0; p < ranks; p++) {
      displs[p + 1] = displs[p] + counts[p];
      total += counts[p];
    }
    if (total == 0) {
      break;
    }
    std::vector<real_t> all_pts(static_cast<std::size_t>(total) * dim);
    {
      std::vector<int> ccnt(ranks), cdis(ranks);
      for (int p = 0; p < ranks; p++) {
        ccnt[p] = counts[p] * dim;
        cdis[p] = displs[p] * dim;
      }
      MPI_Allgatherv(my_pts.data(), my_n * dim, MPITypeMap<real_t>::mpi_type,
                     all_pts.data(), ccnt.data(), cdis.data(),
                     MPITypeMap<real_t>::mpi_type, comm);
    }

    DenseMatrix pts(dim, static_cast<int>(total));
    for (long long i = 0; i < total; i++) {
      for (int d = 0; d < dim; d++) {
        pts(d, static_cast<int>(i)) = all_pts[i * dim + d];
      }
    }
    Array<int> elem;
    Array<IntegrationPoint> ips;
    LocatePoints(*solid_sub, pts, elem, ips);

    std::vector<int> r_meta;
    std::vector<HYPRE_BigInt> r_cols;
    std::vector<real_t> r_vals;
    {
      Array<int> dofs;
      Vector shape;
      for (long long i = 0; i < total; i++) {
        if (elem[static_cast<int>(i)] < 0) {
          continue;
        }
        const int el = elem[static_cast<int>(i)];
        const auto* fe = solid_fes.GetFE(el);
        shape.SetSize(fe->GetDof());
        fe->CalcShape(ips[static_cast<int>(i)], shape);
        solid_fes.GetElementDofs(el, dofs);
        r_meta.push_back(static_cast<int>(i));
        r_meta.push_back(dofs.Size());
        for (int a = 0; a < dofs.Size(); a++) {
          r_vals.push_back(shape(a));
          for (int k = 0; k < vdim; k++) {
            r_cols.push_back(solid_fes.GetGlobalTDofNumber(
                solid_fes.DofToVDof(dofs[a], k)));
          }
        }
      }
    }
    auto allgather_var = [&](auto& mine, auto mpi_type, auto& all) {
      int n = static_cast<int>(mine.size());
      std::vector<int> cnt(ranks), dis(ranks + 1, 0);
      MPI_Allgather(&n, 1, MPI_INT, cnt.data(), 1, MPI_INT, comm);
      for (int p = 0; p < ranks; p++) {
        dis[p + 1] = dis[p] + cnt[p];
      }
      all.resize(dis[ranks]);
      MPI_Allgatherv(mine.data(), n, mpi_type, all.data(), cnt.data(),
                     dis.data(), mpi_type, comm);
    };
    std::vector<int> all_meta;
    std::vector<HYPRE_BigInt> all_cols;
    std::vector<real_t> all_vals;
    allgather_var(r_meta, MPI_INT, all_meta);
    allgather_var(r_cols,
                  sizeof(HYPRE_BigInt) == sizeof(long long) ? MPI_LONG_LONG
                                                            : MPI_INT,
                  all_cols);
    allgather_var(r_vals, MPITypeMap<real_t>::mpi_type, all_vals);

    std::size_t cpos = 0, vpos = 0;
    for (std::size_t m = 0; m + 1 < all_meta.size(); m += 2) {
      const int gpt = all_meta[m];
      const int nsh = all_meta[m + 1];
      const std::size_t c0 = cpos, v0 = vpos;
      cpos += static_cast<std::size_t>(nsh) * vdim;
      vpos += nsh;
      if (gpt < displs[rank] || gpt >= displs[rank + 1]) {
        continue;
      }
      const int q = my_qid[gpt - displs[rank]];
      if (resolved[q]) {
        continue;  // first reply wins
      }
      resolved[q] = 1;
      row_cols[q].assign(
          all_cols.begin() + c0,
          all_cols.begin() + c0 + static_cast<std::size_t>(nsh) * vdim);
      row_vals[q].assign(all_vals.begin() + v0, all_vals.begin() + v0 + nsh);
    }
  }
  for (std::size_t q = 0; q < queries.size(); q++) {
    MFEM_VERIFY(resolved[q],
                "NewRadialFluidExtension: an interface projection was not "
                "found on any rank.");
  }

  // Assemble the interior rows (paired rows stay empty; J is added).
  Array<int> I(nrows + 1);
  I = 0;
  std::vector<int> row_query(nrows, -1);
  std::vector<int> row_comp(nrows, 0);
  for (std::size_t q = 0; q < queries.size(); q++) {
    const int sb = queries[q].sdof;
    for (int k = 0; k < vdim; k++) {
      const int lt = fluid_fes.GetLocalTDofNumber(fluid_fes.DofToVDof(sb, k));
      MFEM_VERIFY(lt >= 0, "component ownership mismatch");
      row_query[lt] = static_cast<int>(q);
      row_comp[lt] = k;
      I[lt + 1] = static_cast<int>(row_vals[q].size());
    }
  }
  for (int i = 0; i < nrows; i++) {
    I[i + 1] += I[i];
  }
  const int nnz = I[nrows];
  Array<HYPRE_BigInt> Jc(std::max(nnz, 1));
  Vector data(std::max(nnz, 1));
  for (int i = 0; i < nrows; i++) {
    const int q = row_query[i];
    if (q < 0) {
      continue;
    }
    const int k = row_comp[i];
    const int nsh = static_cast<int>(row_vals[q].size());
    for (int a = 0; a < nsh; a++) {
      Jc[I[i] + a] = row_cols[q][static_cast<std::size_t>(a) * vdim + k];
      data[I[i] + a] = queries[q].t * row_vals[q][a];
    }
  }
  HypreParMatrix E_int(comm, nrows, fluid_fes.GlobalTrueVSize(),
                       solid_fes.GlobalTrueVSize(), I.GetData(), Jc.GetData(),
                       data.GetData(), fluid_fes.GetTrueDofOffsets(),
                       solid_fes.GetTrueDofOffsets());
  return std::unique_ptr<HypreParMatrix>(ParAdd(J.get(), &E_int));
}

ParSlipInterfaceBlocks NewSlipInterfaceMatrix(ParFiniteElementSpace& fes_s,
                                              const HypreParMatrix& J,
                                              const Array<int>& interface_marker,
                                              Coefficient& pi,
                                              Diffeomorphism& map) {
  // The one-sided kernel G on the solid side, on true dofs.
  Array<int> marker(interface_marker);
  ParBilinearForm g(&fes_s);
  g.AddBoundaryIntegrator(new SlipInterfacePressureIntegrator(pi, map),
                          marker);
  g.Assemble();
  g.Finalize();
  std::unique_ptr<HypreParMatrix> G(g.ParallelAssemble());
  std::unique_ptr<HypreParMatrix> Gt(G->Transpose());

  std::unique_ptr<HypreParMatrix> Gsym(
      mfem::Add(0.5, *G, 0.5, *Gt));
  std::unique_ptr<HypreParMatrix> Gskew(
      mfem::Add(0.5, *Gt, -0.5, *G));
  auto* Jnc = const_cast<HypreParMatrix*>(&J);

  // Normal convention as in the serial builder: the minus because the
  // solid-side assembly supplies -N of the derivation.
  ParSlipInterfaceBlocks B;
  B.ss = std::make_unique<HypreParMatrix>(*Gsym);
  *B.ss *= -1.0;
  B.sf.reset(ParMult(Gskew.get(), Jnc));
  *B.sf *= -1.0;
  B.fs.reset(B.sf->Transpose());
  B.ff.reset(mfem::RAP(Gsym.get(), Jnc));
  return B;
}

ParSlipGravityInterfaceBlocks NewSlipGravityInterfaceMatrix(
    ParFiniteElementSpace& fes_s, ParFiniteElementSpace& fes_zs,
    const HypreParMatrix& J, const HypreParMatrix& Jz,
    const Array<int>& interface_marker, VectorCoefficient& grad_zeta0,
    real_t G_newton, Diffeomorphism& map) {
  Array<int> marker(interface_marker);

  // The one-sided vector kernel G_A on the solid side, on true dofs.
  ParBilinearForm ga(&fes_s);
  ga.AddBoundaryIntegrator(
      new SlipInterfaceGravityIntegrator(grad_zeta0, G_newton, map), marker);
  ga.Assemble();
  ga.Finalize();
  std::unique_ptr<HypreParMatrix> GA(ga.ParallelAssemble());
  std::unique_ptr<HypreParMatrix> GAt(GA->Transpose());
  std::unique_ptr<HypreParMatrix> Gsym(mfem::Add(0.5, *GA, 0.5, *GAt));
  std::unique_ptr<HypreParMatrix> Gskew(mfem::Add(0.5, *GAt, -0.5, *GA));
  auto* Jnc = const_cast<HypreParMatrix*>(&J);
  auto* Jznc = const_cast<HypreParMatrix*>(&Jz);
  std::unique_ptr<HypreParMatrix> Jt(Jnc->Transpose());

  // The one-sided scalar--vector kernel M_q on true dofs.
  ParMixedBilinearForm mq(&fes_zs, &fes_s);
  mq.AddBoundaryIntegrator(
      new SlipInterfaceGravityScalarIntegrator(grad_zeta0, G_newton, map),
      marker);
  mq.Assemble();
  mq.Finalize();
  std::unique_ptr<HypreParMatrix> Mq(mq.ParallelAssemble());

  // Signs as the serial builder (PLUS against B_Sigma's minus).
  ParSlipGravityInterfaceBlocks B;
  B.ss = std::make_unique<HypreParMatrix>(*Gsym);
  B.sf.reset(ParMult(Gskew.get(), Jnc));
  B.fs.reset(B.sf->Transpose());
  B.ff.reset(mfem::RAP(Gsym.get(), Jnc));
  *B.ff *= -1.0;
  B.vz_ss = std::make_unique<HypreParMatrix>(*Mq);
  *B.vz_ss *= 0.5;
  B.vz_sf.reset(ParMult(Mq.get(), Jznc));
  *B.vz_sf *= 0.5;
  {
    std::unique_ptr<HypreParMatrix> JtM(ParMult(Jt.get(), Mq.get()));
    B.vz_fs = std::make_unique<HypreParMatrix>(*JtM);
    *B.vz_fs *= -0.5;
    B.vz_ff.reset(ParMult(JtM.get(), Jznc));
    *B.vz_ff *= -0.5;
  }
  return B;
}

std::unique_ptr<mfem::HypreParMatrix> NewRadialVacuumExtension(
    ParFiniteElementSpace& body_fes, ParFiniteElementSpace& buffer_fes,
    real_t r_body, real_t r_outer, real_t taper_power, real_t pullback,
    real_t radial_power) {
  MFEM_VERIFY(body_fes.FEColl() == buffer_fes.FEColl() &&
                  body_fes.GetVDim() == buffer_fes.GetVDim(),
              "NewRadialVacuumExtension: the spaces must share a "
              "collection and vdim.");
  auto* body_sub = dynamic_cast<ParSubMesh*>(body_fes.GetParMesh());
  auto* buffer_sub = dynamic_cast<ParSubMesh*>(buffer_fes.GetParMesh());
  MFEM_VERIFY(body_sub && buffer_sub &&
                  body_sub->GetParent() == buffer_sub->GetParent(),
              "NewRadialVacuumExtension: both spaces must live on "
              "ParSubMeshes of one parent.");
  MPI_Comm comm = body_fes.GetComm();
  const int dim = body_sub->Dimension();
  const int vdim = body_fes.GetVDim();

  ParFiniteElementSpace parent_fes(
      const_cast<ParMesh*>(static_cast<const ParMesh*>(body_sub->GetParent())),
      const_cast<FiniteElementCollection*>(body_fes.FEColl()), vdim,
      body_fes.GetOrdering());
  SubMeshDofInjection inj_body(body_fes, parent_fes);
  SubMeshDofInjection inj_buffer(buffer_fes, parent_fes);
  auto J = NewSubMeshPairingTrueDofMatrix(inj_buffer, inj_body);

  // Paired (trace) rows of the owned buffer true dofs.
  const int nrows = buffer_fes.GetTrueVSize();
  std::vector<char> paired(nrows, 0);
  {
    SparseMatrix diag, offd;
    HYPRE_BigInt* cmap = nullptr;
    J->GetDiag(diag);
    J->GetOffd(offd, cmap);
    for (int t = 0; t < nrows; t++) {
      if (diag.RowSize(t) + offd.RowSize(t) > 0) {
        paired[t] = 1;
      }
    }
  }

  // Scalar nodal coordinates of the buffer space (local).
  const int ns_buf = buffer_fes.GetNDofs();
  DenseMatrix coords(dim, ns_buf);
  {
    Array<int> dofs;
    Vector x(dim);
    for (int e = 0; e < buffer_sub->GetNE(); e++) {
      const auto* fe = buffer_fes.GetFE(e);
      auto* T = buffer_sub->GetElementTransformation(e);
      buffer_fes.GetElementDofs(e, dofs);
      const auto& nodes = fe->GetNodes();
      for (int i = 0; i < dofs.Size(); i++) {
        T->Transform(nodes.IntPoint(i), x);
        for (int d = 0; d < dim; d++) {
          coords(d, dofs[i]) = x(d);
        }
      }
    }
  }

  // The owned, unpaired scalar nodes with a live taper: the queries.
  struct Query {
    int sdof;
    real_t t, r;
  };
  std::vector<Query> queries;
  for (int sb = 0; sb < ns_buf; sb++) {
    const int lt0 = buffer_fes.GetLocalTDofNumber(buffer_fes.DofToVDof(sb, 0));
    if (lt0 < 0 || paired[lt0]) {
      continue;
    }
    real_t r = 0.0;
    for (int d = 0; d < dim; d++) {
      r += coords(d, sb) * coords(d, sb);
    }
    r = std::sqrt(r);
    real_t t = (r_outer - r) / (r_outer - r_body);
    t = std::min(real_t(1), std::max(real_t(0), t));
    t = std::pow(t, taper_power);
    if (radial_power != 0.0) {
      t *= std::pow(r / r_body, radial_power);
    }
    if (t == 0.0) {
      continue;
    }
    queries.push_back({sb, t, r});
  }

  // Interpolation rows, resolved over retry rounds at shrinking radii.
  std::vector<std::vector<HYPRE_BigInt>> row_cols(queries.size());
  std::vector<std::vector<real_t>> row_vals(queries.size());
  std::vector<char> resolved(queries.size(), 0);
  int ranks = 0, rank = 0;
  MPI_Comm_size(comm, &ranks);
  MPI_Comm_rank(comm, &rank);

  for (real_t factor : {1.0, 0.99, 0.97, 0.9}) {
    // Gather the unresolved queries from every rank.
    std::vector<real_t> my_pts;
    std::vector<int> my_qid;
    for (std::size_t q = 0; q < queries.size(); q++) {
      if (resolved[q]) {
        continue;
      }
      const int sb = queries[q].sdof;
      const real_t scale = factor * pullback * r_body /
                           std::max(queries[q].r, real_t(1e-30));
      for (int d = 0; d < dim; d++) {
        my_pts.push_back(scale * coords(d, sb));
      }
      my_qid.push_back(static_cast<int>(q));
    }
    int my_n = static_cast<int>(my_qid.size());
    std::vector<int> counts(ranks), displs(ranks + 1, 0);
    MPI_Allgather(&my_n, 1, MPI_INT, counts.data(), 1, MPI_INT, comm);
    long long total = 0;
    for (int p = 0; p < ranks; p++) {
      displs[p + 1] = displs[p] + counts[p];
      total += counts[p];
    }
    if (total == 0) {
      break;
    }
    std::vector<real_t> all_pts(static_cast<std::size_t>(total) * dim);
    {
      std::vector<int> ccnt(ranks), cdis(ranks);
      for (int p = 0; p < ranks; p++) {
        ccnt[p] = counts[p] * dim;
        cdis[p] = displs[p] * dim;
      }
      MPI_Allgatherv(my_pts.data(), my_n * dim,
                     MPITypeMap<real_t>::mpi_type, all_pts.data(),
                     ccnt.data(), cdis.data(), MPITypeMap<real_t>::mpi_type,
                     comm);
    }

    // Locate what this rank's body elements contain.
    DenseMatrix pts(dim, static_cast<int>(total));
    for (long long i = 0; i < total; i++) {
      for (int d = 0; d < dim; d++) {
        pts(d, static_cast<int>(i)) = all_pts[i * dim + d];
      }
    }
    Array<int> elem;
    Array<IntegrationPoint> ips;
    LocatePoints(*body_sub, pts, elem, ips);

    // Replies: (global point index, nsh) + global columns + values,
    // shared with every rank; the owner keeps the first reply per point.
    std::vector<int> r_meta;
    std::vector<HYPRE_BigInt> r_cols;
    std::vector<real_t> r_vals;
    {
      Array<int> dofs;
      Vector shape;
      for (long long i = 0; i < total; i++) {
        if (elem[static_cast<int>(i)] < 0) {
          continue;
        }
        const int el = elem[static_cast<int>(i)];
        const auto* fe = body_fes.GetFE(el);
        shape.SetSize(fe->GetDof());
        fe->CalcShape(ips[static_cast<int>(i)], shape);
        body_fes.GetElementDofs(el, dofs);
        r_meta.push_back(static_cast<int>(i));
        r_meta.push_back(dofs.Size());
        for (int a = 0; a < dofs.Size(); a++) {
          r_vals.push_back(shape(a));
          for (int k = 0; k < vdim; k++) {
            r_cols.push_back(body_fes.GetGlobalTDofNumber(
                body_fes.DofToVDof(dofs[a], k)));
          }
        }
      }
    }
    auto allgather_var = [&](auto& mine, auto mpi_type, auto& all) {
      int n = static_cast<int>(mine.size());
      std::vector<int> cnt(ranks), dis(ranks + 1, 0);
      MPI_Allgather(&n, 1, MPI_INT, cnt.data(), 1, MPI_INT, comm);
      for (int p = 0; p < ranks; p++) {
        dis[p + 1] = dis[p] + cnt[p];
      }
      all.resize(dis[ranks]);
      MPI_Allgatherv(mine.data(), n, mpi_type, all.data(), cnt.data(),
                     dis.data(), mpi_type, comm);
    };
    std::vector<int> all_meta;
    std::vector<HYPRE_BigInt> all_cols;
    std::vector<real_t> all_vals;
    allgather_var(r_meta, MPI_INT, all_meta);
    static_assert(sizeof(HYPRE_BigInt) == sizeof(long long) ||
                      sizeof(HYPRE_BigInt) == sizeof(int),
                  "unexpected HYPRE_BigInt");
    allgather_var(r_cols,
                  sizeof(HYPRE_BigInt) == sizeof(long long) ? MPI_LONG_LONG
                                                            : MPI_INT,
                  all_cols);
    allgather_var(r_vals, MPITypeMap<real_t>::mpi_type, all_vals);

    // Walk the replies; keep those for this rank's unresolved queries.
    std::size_t cpos = 0, vpos = 0;
    for (std::size_t m = 0; m + 1 < all_meta.size(); m += 2) {
      const int gpt = all_meta[m];
      const int nsh = all_meta[m + 1];
      const std::size_t c0 = cpos, v0 = vpos;
      cpos += static_cast<std::size_t>(nsh) * vdim;
      vpos += nsh;
      if (gpt < displs[rank] || gpt >= displs[rank + 1]) {
        continue;
      }
      const int q = my_qid[gpt - displs[rank]];
      if (resolved[q]) {
        continue;  // first reply wins
      }
      resolved[q] = 1;
      row_cols[q].assign(all_cols.begin() + c0,
                         all_cols.begin() + c0 +
                             static_cast<std::size_t>(nsh) * vdim);
      row_vals[q].assign(all_vals.begin() + v0, all_vals.begin() + v0 + nsh);
    }
  }
  for (std::size_t q = 0; q < queries.size(); q++) {
    MFEM_VERIFY(resolved[q],
                "NewRadialVacuumExtension: a surface projection was not "
                "found on any rank.");
  }

  // Assemble the interior rows (paired rows stay empty; J is added).
  Array<int> I(nrows + 1);
  I = 0;
  std::vector<int> row_query(nrows, -1);
  std::vector<int> row_comp(nrows, 0);
  for (std::size_t q = 0; q < queries.size(); q++) {
    const int sb = queries[q].sdof;
    for (int k = 0; k < vdim; k++) {
      const int lt = buffer_fes.GetLocalTDofNumber(buffer_fes.DofToVDof(sb, k));
      MFEM_VERIFY(lt >= 0, "component ownership mismatch");
      row_query[lt] = static_cast<int>(q);
      row_comp[lt] = k;
      I[lt + 1] = static_cast<int>(row_vals[q].size());
    }
  }
  for (int i = 0; i < nrows; i++) {
    I[i + 1] += I[i];
  }
  const int nnz = I[nrows];
  Array<HYPRE_BigInt> Jc(std::max(nnz, 1));
  Vector data(std::max(nnz, 1));
  for (int i = 0; i < nrows; i++) {
    const int q = row_query[i];
    if (q < 0) {
      continue;
    }
    const int k = row_comp[i];
    const int nsh = static_cast<int>(row_vals[q].size());
    for (int a = 0; a < nsh; a++) {
      Jc[I[i] + a] = row_cols[q][static_cast<std::size_t>(a) * vdim + k];
      data[I[i] + a] = queries[q].t * row_vals[q][a];
    }
  }
  HypreParMatrix E_int(comm, nrows, buffer_fes.GlobalTrueVSize(),
                       body_fes.GlobalTrueVSize(), I.GetData(), Jc.GetData(),
                       data.GetData(), buffer_fes.GetTrueDofOffsets(),
                       body_fes.GetTrueDofOffsets());
  return std::unique_ptr<HypreParMatrix>(ParAdd(J.get(), &E_int));
}
#endif

namespace {

// The number of rigid motions of a body (RigidMode() of
// background.hpp gives them as fields).
int NumRigidModes(int dim) { return dim == 2 ? 3 : 6; }

// The attributes of a mesh that are not among those given.
Array<int> OtherAttributes(const Mesh& mesh, const Array<int>& given) {
  Array<int> other;
  for (const int a : mesh.attributes) {
    if (given.Find(a) < 0) {
      other.Append(a);
    }
  }
  return other;
}

}  // namespace

std::unique_ptr<mfem::SparseMatrix> NewRadialContinuation(
    FiniteElementSpace& body_fes, FiniteElementSpace& complement_fes,
    const Array<int>& cavity_attributes, real_t r_wall, real_t r_body,
    real_t r_outer, const RadialContinuationOptions& options) {
  MFEM_VERIFY(body_fes.FEColl() == complement_fes.FEColl() &&
                  body_fes.GetVDim() == complement_fes.GetVDim(),
              "NewRadialContinuation: the spaces must share a collection "
              "and vdim.");
  auto* body_sub = dynamic_cast<SubMesh*>(body_fes.GetMesh());
  auto* comp_sub = dynamic_cast<SubMesh*>(complement_fes.GetMesh());
  MFEM_VERIFY(body_sub && comp_sub &&
                  body_sub->GetParent() == comp_sub->GetParent(),
              "NewRadialContinuation: both spaces must live on SubMeshes "
              "of one parent.");
  const Mesh& parent = *comp_sub->GetParent();
  const int dim = parent.Dimension(), vdim = body_fes.GetVDim();
  auto* fec = const_cast<FiniteElementCollection*>(body_fes.FEColl());
  for (const int a : cavity_attributes) {
    MFEM_VERIFY(comp_sub->attributes.Find(a) >= 0,
                "NewRadialContinuation: cavity attribute "
                    << a << " is not in the complement.");
  }
  const Array<int> buffer_attributes =
      OtherAttributes(*comp_sub, cavity_attributes);
  MFEM_VERIFY(cavity_attributes.Size() > 0 && buffer_attributes.Size() > 0,
              "NewRadialContinuation: the complement must hold a cavity "
              "and a buffer; for one of them alone use "
              "NewRadialFluidExtension or NewRadialVacuumExtension.");

  SubMesh cavity = SubMesh::CreateFromDomain(parent, cavity_attributes);
  SubMesh buffer = SubMesh::CreateFromDomain(parent, buffer_attributes);
  FiniteElementSpace cavity_fes(&cavity, fec, vdim, body_fes.GetOrdering());
  FiniteElementSpace buffer_fes(&buffer, fec, vdim, body_fes.GetOrdering());
  const real_t r_inner = options.inner_wall_radius;
  MFEM_VERIFY(r_inner >= 0.0 && r_inner < r_wall &&
                  (r_inner == 0.0 || !options.rigid_cavity),
              "NewRadialContinuation: an inner wall is inside the outer "
              "one, and not with the rigid rule of the cavity.");
  auto E_cavity =
      NewRadialFluidExtension(body_fes, cavity_fes, r_wall,
                              r_inner > 0.0 ? 1.0 : options.cavity_taper_power,
                              options.pushout, r_inner);
  auto E_buffer =
      NewRadialVacuumExtension(body_fes, buffer_fes, r_body, r_outer,
                               options.taper_power, options.pullback,
                               options.radial_power);

  FiniteElementSpace parent_fes(const_cast<Mesh*>(&parent), fec, vdim,
                                body_fes.GetOrdering());
  SubMeshDofInjection inj_comp(complement_fes, parent_fes);
  SubMeshDofInjection inj_cavity(cavity_fes, parent_fes);
  SubMeshDofInjection inj_buffer(buffer_fes, parent_fes);

  if (r_inner > 0.0) {
    // A shell between two walls: the outer wall's part above, linear in
    // the radius and nothing at the inner wall; the inner wall's part,
    // which is the rule of a buffer outside a body of the inner radius,
    // nothing at the outer wall. Each copies the trace on both walls:
    // one copy is taken off.
    auto E_inner = NewRadialVacuumExtension(body_fes, cavity_fes, r_inner,
                                            r_wall, 1.0, options.pullback, 0.0);
    SubMeshDofInjection inj_body(body_fes, parent_fes);
    auto J = NewSubMeshPairingMatrix(inj_cavity, inj_body);
    std::unique_ptr<SparseMatrix> both(mfem::Add(*E_cavity, *E_inner));
    E_cavity.reset(mfem::Add(1.0, *both, -1.0, *J));
  }

  if (options.rigid_cavity) {
    // E u = R[u] + E_0 (u - R[u]) in the cavity: E_0 + (R_c - E_0 R_b) C,
    // R_b and R_c the rigid modes on the body and in the cavity, C the
    // least-squares fit of the modes to the wall's nodal values.
    SubMeshDofInjection inj_body(body_fes, parent_fes);
    auto J = NewSubMeshPairingMatrix(inj_cavity, inj_body);
    Vector ones(cavity_fes.GetVSize()), on_wall(body_fes.GetVSize());
    ones = 1.0;
    J->MultTranspose(ones, on_wall);
    std::vector<int> wall;
    for (int j = 0; j < on_wall.Size(); j++) {
      if (on_wall(j) > 0.5) {
        wall.push_back(j);
      }
    }
    const int m = NumRigidModes(dim), nw = static_cast<int>(wall.size());
    std::vector<Vector> W(m);
    DenseMatrix A(nw, m), AtA(m), C(m, nw);
    for (int a = 0; a < m; a++) {
      VectorFunctionCoefficient mode(
          dim, RigidMode(dim, a));
      GridFunction on_body(&body_fes), in_cavity(&cavity_fes);
      on_body.ProjectCoefficient(mode);
      in_cavity.ProjectCoefficient(mode);
      W[a].SetSize(cavity_fes.GetVSize());
      E_cavity->Mult(on_body, W[a]);
      W[a] *= -1.0;
      W[a] += in_cavity;
      for (int j = 0; j < nw; j++) {
        A(j, a) = on_body(wall[j]);
      }
    }
    MultAtB(A, A, AtA);
    DenseMatrixInverse inverse(AtA);
    DenseMatrix AtA_inverse, At(A, 't');
    inverse.GetInverseMatrix(AtA_inverse);
    mfem::Mult(AtA_inverse, At, C);
    SparseMatrix D(cavity_fes.GetVSize(), body_fes.GetVSize());
    for (int i = 0; i < cavity_fes.GetVSize(); i++) {
      real_t size = 0.0;
      for (int a = 0; a < m; a++) {
        size = std::max(size, std::abs(W[a](i)));
      }
      if (size < 1e-12) {
        continue;  // the trace, which E_0 copies
      }
      for (int j = 0; j < nw; j++) {
        real_t v = 0.0;
        for (int a = 0; a < m; a++) {
          v += W[a](i) * C(a, j);
        }
        D.Set(i, wall[j], v);
      }
    }
    D.Finalize();
    E_cavity.reset(mfem::Add(*E_cavity, D));
  }

  auto J_cavity = NewSubMeshPairingMatrix(inj_comp, inj_cavity);
  auto J_buffer = NewSubMeshPairingMatrix(inj_comp, inj_buffer);
  std::unique_ptr<SparseMatrix> from_cavity(mfem::Mult(*J_cavity, *E_cavity));
  std::unique_ptr<SparseMatrix> from_buffer(mfem::Mult(*J_buffer, *E_buffer));
  return std::unique_ptr<SparseMatrix>(mfem::Add(*from_cavity, *from_buffer));
}

#ifdef MFEM_USE_MPI
std::unique_ptr<mfem::HypreParMatrix> NewRadialContinuation(
    ParFiniteElementSpace& body_fes, ParFiniteElementSpace& complement_fes,
    const Array<int>& cavity_attributes, real_t r_wall, real_t r_body,
    real_t r_outer, const RadialContinuationOptions& options) {
  MFEM_VERIFY(body_fes.FEColl() == complement_fes.FEColl() &&
                  body_fes.GetVDim() == complement_fes.GetVDim(),
              "NewRadialContinuation: the spaces must share a collection "
              "and vdim.");
  auto* body_sub = dynamic_cast<ParSubMesh*>(body_fes.GetParMesh());
  auto* comp_sub = dynamic_cast<ParSubMesh*>(complement_fes.GetParMesh());
  MFEM_VERIFY(body_sub && comp_sub &&
                  body_sub->GetParent() == comp_sub->GetParent(),
              "NewRadialContinuation: both spaces must live on "
              "ParSubMeshes of one parent.");
  const ParMesh& parent = *comp_sub->GetParent();
  MPI_Comm comm = body_fes.GetComm();
  const int dim = parent.Dimension(), vdim = body_fes.GetVDim();
  auto* fec = const_cast<FiniteElementCollection*>(body_fes.FEColl());
  // The complement's attributes over all the ranks are the parent's less
  // the body's; a rank may hold none of some of them.
  const Array<int> buffer_attributes = [&] {
    Array<int> other;
    for (const int a : parent.attributes) {
      if (cavity_attributes.Find(a) < 0 && body_sub->attributes.Find(a) < 0) {
        other.Append(a);
      }
    }
    return other;
  }();
  MFEM_VERIFY(cavity_attributes.Size() > 0 && buffer_attributes.Size() > 0,
              "NewRadialContinuation: the complement must hold a cavity "
              "and a buffer; for one of them alone use "
              "NewRadialFluidExtension or NewRadialVacuumExtension.");

  ParSubMesh cavity = ParSubMesh::CreateFromDomain(parent, cavity_attributes);
  ParSubMesh buffer = ParSubMesh::CreateFromDomain(parent, buffer_attributes);
  ParFiniteElementSpace cavity_fes(&cavity, fec, vdim, body_fes.GetOrdering());
  ParFiniteElementSpace buffer_fes(&buffer, fec, vdim, body_fes.GetOrdering());
  const real_t r_inner = options.inner_wall_radius;
  MFEM_VERIFY(r_inner >= 0.0 && r_inner < r_wall &&
                  (r_inner == 0.0 || !options.rigid_cavity),
              "NewRadialContinuation: an inner wall is inside the outer "
              "one, and not with the rigid rule of the cavity.");
  auto E_cavity =
      NewRadialFluidExtension(body_fes, cavity_fes, r_wall,
                              r_inner > 0.0 ? 1.0 : options.cavity_taper_power,
                              options.pushout, r_inner);
  auto E_buffer =
      NewRadialVacuumExtension(body_fes, buffer_fes, r_body, r_outer,
                               options.taper_power, options.pullback,
                               options.radial_power);

  ParFiniteElementSpace parent_fes(const_cast<ParMesh*>(&parent), fec, vdim,
                                   body_fes.GetOrdering());
  SubMeshDofInjection inj_comp(complement_fes, parent_fes);
  SubMeshDofInjection inj_cavity(cavity_fes, parent_fes);
  SubMeshDofInjection inj_buffer(buffer_fes, parent_fes);

  if (r_inner > 0.0) {
    // As in serial: the two walls' parts, less one copy of the trace.
    auto E_inner = NewRadialVacuumExtension(body_fes, cavity_fes, r_inner,
                                            r_wall, 1.0, options.pullback, 0.0);
    SubMeshDofInjection inj_body(body_fes, parent_fes);
    auto J = NewSubMeshPairingTrueDofMatrix(inj_cavity, inj_body);
    std::unique_ptr<HypreParMatrix> both(ParAdd(E_cavity.get(), E_inner.get()));
    E_cavity.reset(mfem::Add(1.0, *both, -1.0, *J));
  }

  if (options.rigid_cavity) {
    // As in serial, on true dofs; the wall's columns are gathered to
    // every rank, each of whose cavity rows holds them all.
    SubMeshDofInjection inj_body(body_fes, parent_fes);
    auto J = NewSubMeshPairingTrueDofMatrix(inj_cavity, inj_body);
    Vector ones(cavity_fes.GetTrueVSize()), on_wall(body_fes.GetTrueVSize());
    ones = 1.0;
    J->MultTranspose(ones, on_wall);
    std::vector<int> wall;
    for (int j = 0; j < on_wall.Size(); j++) {
      if (on_wall(j) > 0.5) {
        wall.push_back(j);
      }
    }
    const int m = NumRigidModes(dim), nw = static_cast<int>(wall.size());
    std::vector<Vector> W(m);
    DenseMatrix A(nw, m), AtA(m);
    for (int a = 0; a < m; a++) {
      VectorFunctionCoefficient mode(
          dim, RigidMode(dim, a));
      ParGridFunction on_body(&body_fes), in_cavity(&cavity_fes);
      on_body.ProjectCoefficient(mode);
      in_cavity.ProjectCoefficient(mode);
      Vector body_true, cavity_true;
      on_body.GetTrueDofs(body_true);
      in_cavity.GetTrueDofs(cavity_true);
      W[a].SetSize(cavity_fes.GetTrueVSize());
      E_cavity->Mult(body_true, W[a]);
      W[a] *= -1.0;
      W[a] += cavity_true;
      for (int j = 0; j < nw; j++) {
        A(j, a) = body_true(wall[j]);
      }
    }
    MultAtB(A, A, AtA);
    MPI_Allreduce(MPI_IN_PLACE, AtA.Data(), m * m,
                  MPITypeMap<real_t>::mpi_type, MPI_SUM, comm);
    DenseMatrixInverse inverse(AtA);
    DenseMatrix AtA_inverse;
    inverse.GetInverseMatrix(AtA_inverse);
    // This rank's wall columns: global numbers, and C's columns.
    std::vector<HYPRE_BigInt> my_cols(nw);
    std::vector<real_t> my_C(static_cast<std::size_t>(nw) * m);
    const HYPRE_BigInt first = body_fes.GetTrueDofOffsets()[0];
    for (int j = 0; j < nw; j++) {
      my_cols[j] = first + wall[j];
      for (int a = 0; a < m; a++) {
        real_t v = 0.0;
        for (int b = 0; b < m; b++) {
          v += AtA_inverse(a, b) * A(j, b);
        }
        my_C[static_cast<std::size_t>(j) * m + a] = v;
      }
    }
    int ranks = 0;
    MPI_Comm_size(comm, &ranks);
    std::vector<int> counts(ranks), displs(ranks + 1, 0);
    MPI_Allgather(&nw, 1, MPI_INT, counts.data(), 1, MPI_INT, comm);
    for (int p = 0; p < ranks; p++) {
      displs[p + 1] = displs[p] + counts[p];
    }
    const int all_nw = displs[ranks];
    std::vector<HYPRE_BigInt> all_cols(std::max(all_nw, 1));
    std::vector<real_t> all_C(static_cast<std::size_t>(std::max(all_nw, 1)) *
                              m);
    MPI_Allgatherv(my_cols.data(), nw, HYPRE_MPI_BIG_INT, all_cols.data(),
                   counts.data(), displs.data(), HYPRE_MPI_BIG_INT, comm);
    {
      std::vector<int> c(ranks), d(ranks);
      for (int p = 0; p < ranks; p++) {
        c[p] = counts[p] * m;
        d[p] = displs[p] * m;
      }
      MPI_Allgatherv(my_C.data(), nw * m, MPITypeMap<real_t>::mpi_type,
                     all_C.data(), c.data(), d.data(),
                     MPITypeMap<real_t>::mpi_type, comm);
    }
    const int nrows = cavity_fes.GetTrueVSize();
    Array<int> I(nrows + 1);
    I = 0;
    for (int i = 0; i < nrows; i++) {
      real_t size = 0.0;
      for (int a = 0; a < m; a++) {
        size = std::max(size, std::abs(W[a](i)));
      }
      I[i + 1] = I[i] + (size < 1e-12 ? 0 : all_nw);
    }
    const int nnz = I[nrows];
    Array<HYPRE_BigInt> Jc(std::max(nnz, 1));
    Vector data(std::max(nnz, 1));
    for (int i = 0; i < nrows; i++) {
      if (I[i + 1] == I[i]) {
        continue;
      }
      for (int j = 0; j < all_nw; j++) {
        real_t v = 0.0;
        for (int a = 0; a < m; a++) {
          v += W[a](i) * all_C[static_cast<std::size_t>(j) * m + a];
        }
        Jc[I[i] + j] = all_cols[j];
        data[I[i] + j] = v;
      }
    }
    HypreParMatrix D(comm, nrows, cavity_fes.GlobalTrueVSize(),
                     body_fes.GlobalTrueVSize(), I.GetData(), Jc.GetData(),
                     data.GetData(), cavity_fes.GetTrueDofOffsets(),
                     body_fes.GetTrueDofOffsets());
    E_cavity.reset(ParAdd(E_cavity.get(), &D));
  }

  auto J_cavity = NewSubMeshPairingTrueDofMatrix(inj_comp, inj_cavity);
  auto J_buffer = NewSubMeshPairingTrueDofMatrix(inj_comp, inj_buffer);
  std::unique_ptr<HypreParMatrix> from_cavity(
      ParMult(J_cavity.get(), E_cavity.get()));
  std::unique_ptr<HypreParMatrix> from_buffer(
      ParMult(J_buffer.get(), E_buffer.get()));
  return std::unique_ptr<HypreParMatrix>(
      ParAdd(from_cavity.get(), from_buffer.get()));
}
#endif


// ---------------------------------------------------------------------------
// ReferentialElasticRheology

ReferentialElasticRheology::ReferentialElasticRheology(int dim,
                                                       MatrixCoefficient& C,
                                                       MatrixCoefficient& S_e,
                                                       Diffeomorphism& phi_e,
                                                       bool symmetric)
    : dim_(dim), C_(&C), S_(&S_e), map_(&phi_e), symmetric_(symmetric) {
  MFEM_VERIFY(dim == 2 || dim == 3,
              "ReferentialElasticRheology: dim must be 2 or 3.");
  const int ns = SymmetricTensorBasis::Size(dim);
  MFEM_VERIFY(C.GetHeight() == ns && C.GetWidth() == ns,
              "ReferentialElasticRheology: C must be n_s x n_s.");
  MFEM_VERIFY(S_e.GetHeight() == dim && S_e.GetWidth() == dim,
              "ReferentialElasticRheology: S_e must be d x d.");
}

Coefficient& ReferentialElasticRheology::RelaxationTime(int) const {
  MFEM_ABORT("ReferentialElasticRheology has no branches.");
}

const RelaxationLaw* ReferentialElasticRheology::Law(int) const {
  MFEM_ABORT("ReferentialElasticRheology has no branches.");
}

void ReferentialElasticRheology::BranchModulus(int, ElementTransformation&,
                                               const IntegrationPoint&,
                                               DenseMatrix&) const {
  MFEM_ABORT("ReferentialElasticRheology has no branches.");
}

void ReferentialElasticRheology::UnrelaxedModulus(ElementTransformation& T,
                                                  const IntegrationPoint& ip,
                                                  DenseMatrix& CU) const {
  C_->Eval(CU, T, ip);
}

std::unique_ptr<ElasticStiffness> ReferentialElasticRheology::MakeStiffness()
    const {
  return std::make_unique<ReferentialStiffness>(*C_, *S_, *map_);
}

// ---------------------------------------------------------------------------
// Construction

LinearQuasiStaticReferentialSelfGravitatingProblem::LinearQuasiStaticReferentialSelfGravitatingProblem(
    FiniteElementSpace* fes_u, FiniteElementSpace* fes_zeta,
    const ReferentialElasticRheology& rheology, Coefficient& density,
    real_t gravitational_constant, int dtn_degree,
    Coefficient* background_zeta0, const std::vector<FluidRegion>& fluids,
    const IntegrationRule* gravity_rule)
    : LinearQuasiStaticProblemBase(fes_u, rheology),
      dim_(fes_u->GetMesh()->Dimension()),
      fes_zeta_(fes_zeta),
      ref_rheology_(&rheology),
      rho_(&density),
      fluids_(fluids),
      gravity_rule_(gravity_rule),
      G_(gravitational_constant),
      four_pi_G_(4.0 * kPi * gravitational_constant),
      dtn_degree_(dtn_degree),
      one_(1.0),
      inv_four_pi_G_(1.0 / (4.0 * kPi * gravitational_constant)),
      shift_coef_(shift_ / (4.0 * kPi * gravitational_constant)),
      K_zeta_(Operator::MFEM_SPARSEMAT),
      K_shift_(Operator::MFEM_SPARSEMAT),
      C_(Operator::MFEM_SPARSEMAT) {
  MFEM_VERIFY(G_ > 0.0,
              "LinearQuasiStaticReferentialSelfGravitatingProblem: G must be positive.");
  MFEM_VERIFY(!gravity_rule_ || fluids_.empty(),
              "LinearQuasiStaticReferentialSelfGravitatingProblem: one rule for "
              "the gravity forms is not built with fluid regions.");
  // FGMRES for the block solve by default (SetBlockGMRES): 15-20% fewer
  // iterations than MINRES on stratified models in the relaxed regime.
  block_gmres_ = true;
  MFEM_VERIFY(fes_zeta_->GetVDim() == 1,
              "LinearQuasiStaticReferentialSelfGravitatingProblem: the potential space must "
              "be scalar.");
  MFEM_VERIFY(fes_zeta_->GetMesh()->Dimension() == dim_,
              "LinearQuasiStaticReferentialSelfGravitatingProblem: mesh dimensions differ.");

  ball_wide_ = (fes_u->GetMesh() == fes_zeta_->GetMesh());
#ifdef MFEM_USE_MPI
  pfes_zeta_ = dynamic_cast<ParFiniteElementSpace*>(fes_zeta_);
  MFEM_VERIFY(
      (pfes_ != nullptr) == (pfes_zeta_ != nullptr),
      "LinearQuasiStaticReferentialSelfGravitatingProblem: the displacement and potential "
      "spaces must both be serial or both be parallel.");
  if (pfes_zeta_) {
    K_zeta_.SetType(Operator::Hypre_ParCSR);
    K_shift_.SetType(Operator::Hypre_ParCSR);
    C_.SetType(Operator::Hypre_ParCSR);
  }
#endif
  if (!ball_wide_) {
#ifdef MFEM_USE_MPI
    if (pfes_zeta_) {
      auto* psub = dynamic_cast<ParSubMesh*>(pfes_->GetParMesh());
      MFEM_VERIFY(psub && psub->GetParent() == pfes_zeta_->GetParMesh(),
                  "LinearQuasiStaticReferentialSelfGravitatingProblem: the displacement "
                  "space must live on a ParSubMesh of the potential space's "
                  "mesh, or on that mesh itself.");
      shadow_zeta_ = SubMeshDofInjection::MakeShadowSpace(*pfes_zeta_, *psub);
    } else
#endif
    {
      auto* sub = dynamic_cast<SubMesh*>(fes_->GetMesh());
      MFEM_VERIFY(sub && sub->GetParent() == fes_zeta_->GetMesh(),
                  "LinearQuasiStaticReferentialSelfGravitatingProblem: the displacement "
                  "space must live on a SubMesh of the potential space's "
                  "mesh, or on that mesh itself.");
      shadow_zeta_ = SubMeshDofInjection::MakeShadowSpace(*fes_zeta_, *sub);
    }
    injection_ =
        std::make_unique<SubMeshDofInjection>(*shadow_zeta_, *fes_zeta_);
  }

  // Fluid regions: markers on the parent's attributes and the SubMesh's
  // boundary attributes, as in the mixed class. The CMB-approximation
  // ladder is the mixed class's hydrostatic machinery and is refused
  // here, as is ball-wide mode (the fluid terms are built on the
  // prescribed extension, a SubMesh device).
  MFEM_VERIFY(fluids_.empty() || !ball_wide_,
              "LinearQuasiStaticReferentialSelfGravitatingProblem: fluid "
              "regions need the displacement on a SubMesh excluding them, "
              "not ball-wide mode.");
  for (auto& f : fluids_) {
    MFEM_VERIFY(f.treatment == FluidRegion::Treatment::Full,
                "LinearQuasiStaticReferentialSelfGravitatingProblem: "
                "Treatment::Full only; the CMB-approximation ladder lives "
                "on the mixed class.");
    MFEM_VERIFY(f.density,
                "LinearQuasiStaticReferentialSelfGravitatingProblem: a fluid "
                "region needs a (referential) density.");
    MFEM_VERIFY(f.attributes.Size() > 0,
                "LinearQuasiStaticReferentialSelfGravitatingProblem: a fluid "
                "region needs parent-mesh attributes.");
    MFEM_VERIFY(
        f.interface_marker.Size() == fes_->GetMesh()->bdr_attributes.Max(),
        "LinearQuasiStaticReferentialSelfGravitatingProblem: a fluid "
        "region's interface_marker must be sized to the SubMesh's "
        "bdr_attributes.Max().");
    Array<int> marker(fes_zeta_->GetMesh()->attributes.Max());
    marker = 0;
    for (int a : f.attributes) {
      MFEM_VERIFY(a >= 1 && a <= marker.Size(),
                  "LinearQuasiStaticReferentialSelfGravitatingProblem: fluid "
                  "attribute out of range.");
      marker[a - 1] = 1;
    }
    fluid_markers_.push_back(marker);
  }

  // Potential fields.
  zeta0_ = detail::MakeGridFunction(fes_zeta_);
  zeta_ = detail::MakeGridFunction(fes_zeta_);
  *zeta0_ = 0.0;
  *zeta_ = 0.0;
  if (!ball_wide_) {
    zeta0_shadow_ = detail::MakeGridFunction(shadow_zeta_.get());
    zeta_shadow_ = detail::MakeGridFunction(shadow_zeta_.get());
    *zeta0_shadow_ = 0.0;
    *zeta_shadow_ = 0.0;
  }
  grad_zeta0_shadow_ = std::make_unique<ElementGradientCoefficient>(
      ball_wide_ ? zeta0_.get() : zeta0_shadow_.get());
  Zeta_true_.SetSize(fes_zeta_->GetTrueVSize());
  Zeta_true_ = 0.0;

  // The DtN operator on the outer boundary: the mapping is the identity
  // there, so the plain closure applies.
#ifdef MFEM_USE_MPI
  if (pfes_zeta_) {
    dtn_ = std::make_unique<PoissonDtNOperator>(pfes_zeta_->GetComm(),
                                                pfes_zeta_, dtn_degree_);
    dtn_->Assemble();
    dtn_rap_ = std::make_unique<RAPOperator>(dtn_->RAP());
    dtn_op_ = dtn_rap_.get();
  } else
#endif
  {
    dtn_ = std::make_unique<PoissonDtNOperator>(fes_zeta_, dtn_degree_);
    dtn_->Assemble();
    dtn_op_ = dtn_.get();
  }

  // 2-D compatibility data, as in the Eulerian class.
  if (dim_ == 2) {
    auto ones = detail::MakeGridFunction(fes_zeta_);
    *ones = 1.0;
    ones->GetTrueDofs(ones_);
    auto marker = ExternalBoundaryMarker(fes_zeta_->GetMesh());
    auto l = detail::MakeLinearForm(fes_zeta_);
    l->AddBoundaryIntegrator(new BoundaryLFIntegrator(one_), marker);
    l->Assemble();
    ToTrueDofs(*fes_zeta_, *l, L_outer_);
    outer_length_ = Dot(L_outer_, ones_);
    MFEM_VERIFY(outer_length_ > 0.0,
                "LinearQuasiStaticReferentialSelfGravitatingProblem: empty outer boundary.");
  }

  SetupPotentialOperators();
  ComputeBackgroundPotential(background_zeta0);
  SetupCoupling();
  SetupGravityIntegrators();
  SetupRigidModes();

  b_zeta_ = detail::MakeLinearForm(ball_wide_ ? fes_zeta_
                                              : shadow_zeta_.get());
  B_zeta_.SetSize(fes_zeta_->GetTrueVSize());
  B_zeta_ = 0.0;
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::ResetSolution() {
  if (X_block_) {
    *X_block_ = 0.0;
  }
}

bool LinearQuasiStaticReferentialSelfGravitatingProblem::ParallelPotential() const {
#ifdef MFEM_USE_MPI
  return pfes_zeta_ != nullptr;
#else
  return false;
#endif
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::ToTrueDofs(
    const FiniteElementSpace& fes, const Vector& L, Vector& T) const {
  const Operator* P = fes.GetProlongationMatrix();
  if (P) {
    T.SetSize(P->Width());
    P->MultTranspose(L, T);
  } else {
    T = L;
  }
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::MakeCompatible(
    Vector& B_zeta, bool with_border) const {
  if (dim_ != 2) {
    return;
  }
  real_t mass = Dot(B_zeta, ones_);
  if (with_border && profile_enabled_ && profile_border_load_.Size() > 0) {
    // With profile fluids the potential's constant is not null by
    // itself: a constant added to the potential and to every region's
    // shift (to the change of its Bernoulli function) is. What must be balanced by the flux through the outer
    // circle is then the right-hand side's pairing with that vector, the
    // potential row's mass and the border rows' data together. (For a
    // Newton step the two cancel but for the load's own mass: the
    // residual's potential row holds the mass the fluid has lost, and
    // the border row asks for it back.) Applied twice it changes
    // nothing more.
    mass += profile_border_load_ * profile_constant_;
  }
  B_zeta.Add(-mass / outer_length_, L_outer_);
}

std::unique_ptr<Solver>
LinearQuasiStaticReferentialSelfGravitatingProblem::MakePotentialPreconditioner() {
  Array<int> empty;
  auto& map = *ref_rheology_->EquilibriumMapping();
  const real_t c = 1.0 / four_pi_G_;
  std::unique_ptr<Solver> prec;
  shift_coef_.constant = shift_ / four_pi_G_;
  k_shift_form_ = detail::MakeBilinearForm(fes_zeta_);
  auto* tdi = WithGravityRule(new TransformedDiffusionIntegrator(map));
  k_shift_form_->AddDomainIntegrator(tdi);
  k_shift_form_->AddDomainIntegrator(new MassIntegrator(shift_coef_));
  k_shift_form_->Assemble();
  k_shift_form_->FormSystemMatrix(empty, K_shift_);
  {
    // Scale the assembled matrix itself by 1/4piG: AMG needs the matrix,
    // not a scaled operator wrapper.
#ifdef MFEM_USE_MPI
    if (pfes_zeta_) {
      *K_shift_.As<HypreParMatrix>() *= c;
      auto amg =
          std::make_unique<HypreBoomerAMG>(*K_shift_.As<HypreParMatrix>());
      amg->SetPrintLevel(0);
      prec = std::move(amg);
    } else
#endif
    {
      *K_shift_.As<SparseMatrix>() *= c;
      prec = std::make_unique<GSSmoother>(*K_shift_.As<SparseMatrix>());
    }
  }
  return prec;
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::SetupPotentialOperators() {
  Array<int> empty;
  auto& map = *ref_rheology_->EquilibriumMapping();

  // K_a = <a_e grad zeta, grad chi> on the ball (the mapped Laplacian);
  // A_zeta = (K_a + DtN) / 4 pi G.
  k_zeta_form_ = detail::MakeBilinearForm(fes_zeta_);
  k_zeta_form_->AddDomainIntegrator(WithGravityRule(new TransformedDiffusionIntegrator(map)));
  k_zeta_form_->Assemble();
  k_zeta_form_->FormSystemMatrix(empty, K_zeta_);
  const real_t c = 1.0 / four_pi_G_;
  A_zeta_op_ = std::make_unique<SumOperator>(K_zeta_.Ptr(), c, dtn_op_, c,
                                             false, false);
  A_zeta_ = A_zeta_op_.get();

  // Preconditioner: the shifted mapped Laplacian (K_a + eps M) / 4 pi G,
  // made when it is first applied: a problem that is not solved (one
  // made for its operator's action) does not pay for it.
  prec_zeta_ = std::make_unique<DeferredSolver>(
      fes_zeta_->GetTrueVSize(), [this]() { return MakePotentialPreconditioner(); });

  // CG on A_zeta for the background solve; in 2-D the constant is
  // projected from both sides.
#ifdef MFEM_USE_MPI
  if (pfes_zeta_) {
    cg_zeta_ = std::make_unique<CGSolver>(pfes_zeta_->GetComm());
    if (dim_ == 2) {
      projector_c_ = std::make_unique<NullSpaceProjector>(pfes_zeta_->GetComm());
    }
  } else
#endif
  {
    cg_zeta_ = std::make_unique<CGSolver>();
    if (dim_ == 2) {
      projector_c_ = std::make_unique<NullSpaceProjector>();
    }
  }
  if (dim_ == 2) {
    projector_c_->Add(ones_);
    projected_zeta_op_ =
        std::make_unique<ProjectedOperator>(*A_zeta_, *projector_c_);
    cg_zeta_->SetOperator(*projected_zeta_op_);
    projected_prec_zeta_ = std::make_unique<ProjectedSolver>(*projector_c_);
    projected_prec_zeta_->SetSolver(*prec_zeta_);
    cg_zeta_->SetPreconditioner(*projected_prec_zeta_);
  } else {
    cg_zeta_->SetOperator(*A_zeta_);
    cg_zeta_->SetPreconditioner(*prec_zeta_);
  }
  cg_zeta_->SetRelTol(1e-12);
  cg_zeta_->SetAbsTol(0.0);
  cg_zeta_->SetMaxIter(10000);
  cg_zeta_->iterative_mode = false;
  if (dim_ == 2) {
    projected_zeta_ = std::make_unique<ProjectedSolver>(*projector_c_);
    projected_zeta_->SetSolver(*cg_zeta_);
    projected_zeta_->iterative_mode = false;
    zeta_solver_ = projected_zeta_.get();
  } else {
    zeta_solver_ = cg_zeta_.get();
  }
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::ComputeBackgroundPotential(
    Coefficient* zeta0) {
  if (zeta0) {
    zeta0_->ProjectCoefficient(*zeta0);
  } else {
    // (K_a + DtN) Zeta0 / 4 pi G = -(rho, chi)_B with the referential
    // density integrated on the SubMesh and injected into the ball, and
    // the referential fluid densities integrated on the parent (at a
    // natural reference state this is the mixed class's background
    // problem; the fluid mass term is a perturbation quantity and does
    // not enter it there either).
    Vector bL(fes_zeta_->GetVSize()), B;
    if (ball_wide_) {
      auto rho_form = detail::MakeLinearForm(fes_zeta_);
      rho_form->AddDomainIntegrator(new DomainLFIntegrator(*rho_));
      rho_form->Assemble();
      bL = *rho_form;
    } else {
      auto rho_form = detail::MakeLinearForm(shadow_zeta_.get());
      rho_form->AddDomainIntegrator(new DomainLFIntegrator(*rho_));
      rho_form->Assemble();
      injection_->Mult(*rho_form, bL);
    }
    if (!fluids_.empty()) {
      auto fluid_form = detail::MakeLinearForm(fes_zeta_);
      auto marker = fluid_markers_.begin();
      for (auto& f : fluids_) {
        fluid_form->AddDomainIntegrator(new DomainLFIntegrator(*f.density),
                                        *marker);
        ++marker;
      }
      fluid_form->Assemble();
      bL += *fluid_form;
    }
    ToTrueDofs(*fes_zeta_, bL, B);
    B *= -1.0;
    MakeCompatible(B);
    Vector Zeta0(B.Size());
    Zeta0 = 0.0;
    zeta_solver_->Mult(B, Zeta0);
    MFEM_VERIFY(cg_zeta_->GetConverged(),
                "LinearQuasiStaticReferentialSelfGravitatingProblem: the background "
                "potential solve did not converge.");
    zeta0_->SetFromTrueDofs(Zeta0);
  }
  if (!ball_wide_) {
    injection_->MultTranspose(*zeta0_, *zeta0_shadow_);
  }
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::SetupCoupling() {
  // c(zeta, v) = (1/4piG) int_B <a'(v) g0, grad zeta>: trial zeta on the
  // ball, test v on the body; C^T by transposition.
  Array<int> empty;
  auto& map = *ref_rheology_->EquilibriumMapping();
  const real_t c = 1.0 / four_pi_G_;
  if (ball_wide_) {
#ifdef MFEM_USE_MPI
    if (pfes_zeta_) {
      auto form = std::make_unique<ParMixedBilinearForm>(pfes_zeta_, pfes_);
      form->AddDomainIntegrator(WithGravityRule(new ReferentialGravityCouplingIntegrator(
          map, *grad_zeta0_shadow_, c)));
      form->Assemble();
      form->Finalize();
      form->FormRectangularSystemMatrix(empty, empty, C_);
      c_form_ = std::move(form);
      Ct_owned_.reset(C_.As<HypreParMatrix>()->Transpose());
    } else
#endif
    {
      auto form = std::make_unique<MixedBilinearForm>(fes_zeta_, fes_);
      form->AddDomainIntegrator(WithGravityRule(new ReferentialGravityCouplingIntegrator(
          map, *grad_zeta0_shadow_, c)));
      form->Assemble();
      form->Finalize();
      form->FormRectangularSystemMatrix(empty, empty, C_);
      c_form_ = std::move(form);
      Ct_owned_.reset(Transpose(*C_.As<SparseMatrix>()));
    }
    C_op_ = C_.Ptr();
    Ct_op_ = Ct_owned_.get();
    return;
  }
#ifdef MFEM_USE_MPI
  if (pfes_zeta_) {
    auto form = std::make_unique<ParSubMeshMixedBilinearForm>(pfes_zeta_, pfes_);
    form->AddDomainIntegrator(WithGravityRule(new ReferentialGravityCouplingIntegrator(
        map, *grad_zeta0_shadow_, c)));
    form->Assemble();
    form->FormRectangularSystemMatrix(empty, empty, C_);
    c_form_ = std::move(form);
    Ct_owned_.reset(C_.As<HypreParMatrix>()->Transpose());
  } else
#endif
  {
    auto form = std::make_unique<SubMeshMixedBilinearForm>(fes_zeta_, fes_);
    form->AddDomainIntegrator(WithGravityRule(new ReferentialGravityCouplingIntegrator(
        map, *grad_zeta0_shadow_, c)));
    form->Assemble();
    form->FormRectangularSystemMatrix(empty, empty, C_);
    c_form_ = std::move(form);
    Ct_owned_.reset(Transpose(*C_.As<SparseMatrix>()));
  }
  C_op_ = C_.Ptr();
  Ct_op_ = Ct_owned_.get();
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::SetupGravityIntegrators() {
  auto& map = *ref_rheology_->EquilibriumMapping();
  StiffnessIntegrators().AddDomainIntegrator(WithGravityRule(new ReferentialGravityIntegrator(
      map, *grad_zeta0_shadow_, 1.0 / (2.0 * four_pi_G_))));
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::SetupRigidModes() {
#ifdef MFEM_USE_MPI
  if (pfes_) {
    projector_u_ = std::make_unique<NullSpaceProjector>(pfes_->GetComm());
  } else
#endif
  {
    projector_u_ = std::make_unique<NullSpaceProjector>();
  }
  auto gf = detail::MakeGridFunction(fes_);
  Vector t;
  rigid_motions_.clear();
  auto add = [&](VectorCoefficient& c, int kind, int axis) {
    gf->ProjectCoefficient(c);
    gf->GetTrueDofs(t);
    if (projector_u_->Add(t)) {
      rigid_motions_.push_back({t, kind, axis});
    }
  };
  for (int c = 0; c < dim_; c++) {
    Vector e(dim_);
    e = 0.0;
    e[c] = 1.0;
    VectorConstantCoefficient tc(e);
    add(tc, 0, c);
  }
  auto& map = *ref_rheology_->EquilibriumMapping();
  if (dim_ == 2) {
    MappedRotation rot(map, 2);
    add(rot, 1, 2);
  } else {
    for (int c = 0; c < 3; c++) {
      MappedRotation rot(map, c);
      add(rot, 1, c);
    }
  }

  // The block projector: displacement modes with zero potential partners,
  // plus the constant in 2-D.
#ifdef MFEM_USE_MPI
  if (pfes_) {
    projector_block_ = std::make_unique<NullSpaceProjector>(pfes_->GetComm());
  } else
#endif
  {
    projector_block_ = std::make_unique<NullSpaceProjector>();
  }
  offsets_.SetSize(3);
  offsets_[0] = 0;
  offsets_[1] = fes_->GetTrueVSize();
  offsets_[2] = fes_zeta_->GetTrueVSize();
  offsets_.PartialSum();
  ResetBlockProjector(false);
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::ResetBlockProjector(
    bool pairs) {
  projector_block_->Clear();
  BlockVector n(offsets_);
  if (pairs) {
    // The potential's constant of two dimensions first, so that it
    // stays a vector with no displacement: the pairs are made
    // orthogonal to it, and the rule for the representative
    // (ProjectedSolver::SetGauge, on the vectors with a displacement)
    // then has the pairs alone, as many as the rigid motions.
    if (dim_ == 2) {
      n.GetBlock(0) = 0.0;
      n.GetBlock(1) = ones_;
      projector_block_->Add(n);
    }
    // The rigid motions with their parts in the potential, orthonormal
    // as pairs.
    for (size_t j = 0; j < rigid_motions_.size(); j++) {
      n.GetBlock(0) = rigid_motions_[j].u;
      n.GetBlock(1) = rigid_partner_[j];
      projector_block_->Add(n);
    }
  } else {
    for (int i = 0; i < projector_u_->Size(); i++) {
      n.GetBlock(0) = projector_u_->Basis(i);
      n.GetBlock(1) = 0.0;
      projector_block_->Add(n);
    }
    if (dim_ == 2) {
      n.GetBlock(0) = 0.0;
      n.GetBlock(1) = ones_;
      projector_block_->Add(n);
    }
  }
  block_projector_pairs_ = pairs;
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::AddRegionRotations(
    const Array<int>& solid_attributes) {
  Mesh* mesh = fes_->GetMesh();
  Array<int> attr_marker(mesh->attributes.Max());
  attr_marker = 0;
  for (const int a : solid_attributes) {
    MFEM_VERIFY(a >= 1 && a <= attr_marker.Size(),
                "AddRegionRotations: no such attribute of the body's mesh.");
    attr_marker[a - 1] = 1;
  }
  // The dofs of the region's elements.
  Array<int> in_region(fes_->GetVSize());
  in_region = 0;
  Array<int> vdofs;
  for (int e = 0; e < mesh->GetNE(); e++) {
    if (attr_marker[mesh->GetAttribute(e) - 1]) {
      fes_->GetElementVDofs(e, vdofs);
      for (const int v : vdofs) {
        in_region[FiniteElementSpace::DecodeDof(v)] = 1;
      }
    }
  }
  auto gf = detail::MakeGridFunction(fes_);
  auto add = [&](VectorCoefficient& c, int axis) {
    gf->ProjectCoefficient(c);
    for (int i = 0; i < in_region.Size(); i++) {
      if (!in_region[i]) {
        (*gf)[i] = 0.0;
      }
    }
    Vector t;
    gf->GetTrueDofs(t);
    if (projector_u_->Add(t)) {
      rigid_motions_.push_back({t, 2, axis});
    }
  };
  auto& map = *ref_rheology_->EquilibriumMapping();
  if (dim_ == 2) {
    MappedRotation rot(map, 2);
    add(rot, 2);
  } else {
    for (int c = 0; c < 3; c++) {
      MappedRotation rot(map, c);
      add(rot, c);
    }
  }
  // The block projector with them (on the displacements alone; the
  // pairs, where they are projected, are made again at the next solve).
  ResetBlockProjector(false);
  MarkOperatorDirty();
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::AddSoftRegionMotions(
    const Array<int>& solid_attributes, bool rotations, bool translations) {
  Mesh* mesh = fes_->GetMesh();
  Array<int> attr_marker(mesh->attributes.Max());
  attr_marker = 0;
  for (const int a : solid_attributes) {
    MFEM_VERIFY(a >= 1 && a <= attr_marker.Size(),
                "AddSoftRegionMotions: no such attribute of the body's mesh.");
    attr_marker[a - 1] = 1;
  }
  Array<int> in_region(fes_->GetVSize());
  in_region = 0;
  Array<int> vdofs;
  for (int e = 0; e < mesh->GetNE(); e++) {
    if (attr_marker[mesh->GetAttribute(e) - 1]) {
      fes_->GetElementVDofs(e, vdofs);
      for (const int v : vdofs) {
        in_region[FiniteElementSpace::DecodeDof(v)] = 1;
      }
    }
  }
  auto gf = detail::MakeGridFunction(fes_);
  auto add = [&](VectorCoefficient& c) {
    gf->ProjectCoefficient(c);
    for (int i = 0; i < in_region.Size(); i++) {
      if (!in_region[i]) {
        (*gf)[i] = 0.0;
      }
    }
    Vector t;
    gf->GetTrueDofs(t);
    soft_u_.push_back(t);
  };
  auto& map = *ref_rheology_->EquilibriumMapping();
  if (translations) {
    for (int c = 0; c < dim_; c++) {
      Vector e(dim_);
      e = 0.0;
      e(c) = 1.0;
      VectorConstantCoefficient shift(e);
      add(shift);
    }
  }
  if (rotations) {
    if (dim_ == 2) {
      MappedRotation rot(map, 2);
      add(rot);
    } else {
      for (int c = 0; c < 3; c++) {
        MappedRotation rot(map, c);
        add(rot);
      }
    }
  }
  MarkOperatorDirty();
}

namespace {

// M^-1 + W E^-1 W^T: a preconditioner corrected on the span of a few
// vectors, E = W^T K W given by its Cholesky factor or, where K is not
// symmetric, by its inverse.
class CoarseCorrectedSolver : public Solver {
 public:
  CoarseCorrectedSolver(Solver& base, std::vector<Vector> W,
                        const DenseMatrix& cholesky,
                        std::function<real_t(const Vector&, const Vector&)> dot,
                        const DenseMatrix* inverse = nullptr)
      : Solver(base.Height(), false),
        base_(&base),
        W_(std::move(W)),
        L_(cholesky),
        dot_(std::move(dot)) {
    if (inverse) {
      inverse_ = *inverse;
    }
  }
  void SetOperator(const Operator&) override {}
  void Mult(const Vector& r, Vector& y) const override {
    base_->Mult(r, y);
    const int m = static_cast<int>(W_.size());
    Vector c(m);
    for (int k = 0; k < m; k++) {
      c(k) = dot_(W_[k], r);
    }
    if (inverse_.Height() == m) {
      Vector d(m);
      inverse_.Mult(c, d);
      c = d;
    } else {
      // L L^T d = c.
      for (int i = 0; i < m; i++) {
        for (int j = 0; j < i; j++) {
          c(i) -= L_(i, j) * c(j);
        }
        c(i) /= L_(i, i);
      }
      for (int i = m - 1; i >= 0; i--) {
        for (int j = i + 1; j < m; j++) {
          c(i) -= L_(j, i) * c(j);
        }
        c(i) /= L_(i, i);
      }
    }
    for (int k = 0; k < m; k++) {
      y.Add(c(k), W_[k]);
    }
  }

 private:
  Solver* base_;
  std::vector<Vector> W_;
  DenseMatrix L_, inverse_;
  std::function<real_t(const Vector&, const Vector&)> dot_;
};

}  // namespace

void LinearQuasiStaticReferentialSelfGravitatingProblem::BuildSoftModeCorrection(
    Solver& base) {
  soft_prec_.reset();
  const int m = static_cast<int>(soft_u_.size());
  soft_E_.SetSize(m);
  soft_E_ = 0.0;
  if (m == 0) {
    return;
  }
  auto block_dot = [this](const Vector& a, const Vector& b) {
    const int nu = offsets_[1], nz = offsets_[2] - offsets_[1];
    Vector au(const_cast<Vector&>(a), 0, nu), bu(const_cast<Vector&>(b), 0, nu);
    Vector az(const_cast<Vector&>(a), nu, nz), bz(const_cast<Vector&>(b), nu, nz);
    return Dot(au, bu) + Dot(az, bz);
  };
  // Each motion with the potential's response to it: zeta_w solves the
  // potential's block against the coupling's row of the motion, so that
  // K (w, zeta_w) has no potential part and W^T K W is the motion's
  // stiffness with the potential let go.
  const Operator& A_zz = block_op_->GetBlock(1, 1);
  const Operator& C_t = block_op_->GetBlock(1, 0);
  std::unique_ptr<IterativeSolver> potential;
#ifdef MFEM_USE_MPI
  if (pfes_) {
    potential = std::make_unique<MINRESSolver>(pfes_->GetComm());
  } else
#endif
  {
    potential = std::make_unique<MINRESSolver>();
  }
  potential->SetOperator(A_zz);
  potential->SetPreconditioner(*prec_zeta_);
  potential->SetRelTol(1e-10);
  potential->SetAbsTol(0.0);
  potential->SetMaxIter(5000);
  potential->SetPrintLevel(-1);
  std::vector<Vector> W(m), KW(m);
  for (int k = 0; k < m; k++) {
    BlockVector w(offsets_);
    w.GetBlock(0) = soft_u_[k];
    Vector rhs(w.GetBlock(1).Size());
    C_t.Mult(soft_u_[k], rhs);
    rhs.Neg();
    w.GetBlock(1) = 0.0;
    potential->Mult(rhs, w.GetBlock(1));
    projector_block_->Project(w);
    // Independent of the ones before it, and of unit size.
    for (int j = 0; j < k; j++) {
      w.Add(-block_dot(W[j], w), W[j]);
    }
    const real_t size = std::sqrt(block_dot(w, w));
    MFEM_VERIFY(size > 0.0, "AddSoftRegionMotions: a motion is not "
                            "independent of the others.");
    w *= 1.0 / size;
    W[k] = w;
    KW[k].SetSize(w.Size());
    projected_op_->Mult(W[k], KW[k]);
  }
  for (int i = 0; i < m; i++) {
    for (int j = 0; j < m; j++) {
      soft_E_(i, j) = block_dot(W[i], KW[j]);
    }
  }
  // The Cholesky factor, where there is one.
  DenseMatrix L(m);
  L = 0.0;
  bool positive = true;
  for (int i = 0; i < m && positive; i++) {
    for (int j = 0; j <= i; j++) {
      real_t sum = 0.5 * (soft_E_(i, j) + soft_E_(j, i));
      for (int l = 0; l < j; l++) {
        sum -= L(i, l) * L(j, l);
      }
      if (i == j) {
        positive = sum > 0.0;
        L(i, i) = positive ? std::sqrt(sum) : 0.0;
      } else {
        L(i, j) = sum / L(j, j);
      }
    }
  }
  if (!positive) {
    bool root = true;
#ifdef MFEM_USE_MPI
    root = !pfes_ || Mpi::Root();
#endif
    if (root) {
      mfem::out << "AddSoftRegionMotions: the soft modes' stiffness is not "
                   "positive definite (the region is not stably held); the "
                   "preconditioner is left as it is.\n";
    }
    return;
  }
  // The test above is of the symmetric part: the region stably held.
  // Where the stiffness is not symmetric the correction is by W^T K W
  // as it is.
  DenseMatrix inverse;
  if (!rheology_->SymmetricStiffness()) {
    inverse = soft_E_;
    inverse.Invert();
  }
  soft_prec_ = std::make_unique<CoarseCorrectedSolver>(
      base, std::move(W), L, block_dot,
      inverse.Height() > 0 ? &inverse : nullptr);
}

// ---------------------------------------------------------------------------
// Loads

void LinearQuasiStaticReferentialSelfGravitatingProblem::SetSurfaceLoad(
    Coefficient& sigma, const Array<int>& bdr_marker) {
  MFEM_VERIFY(bdr_marker.Size() == fes_->GetMesh()->bdr_attributes.Max(),
              "SetSurfaceLoad: the marker must be sized to the SubMesh's "
              "bdr_attributes.Max().");
  RegisterTimeDependent(sigma);
  load_markers_.push_back(bdr_marker);
  auto& marker = load_markers_.back();
  auto minus_sigma = std::make_unique<ProductCoefficient>(-1.0, sigma);
  // Potential row only: the u-row load of the Eulerian form is absorbed
  // by the change of variables.
  b_zeta_->AddBoundaryIntegrator(new BoundaryLFIntegrator(*minus_sigma),
                                 marker);
  if (applied_) {
    // The load's weight in the applied potential, a force on the
    // displacement: -int sigma grad psi . v at the image.
    Diffeomorphism* map = ref_rheology_->EquilibriumMapping();
    auto force = std::make_unique<SpatialPotentialGradientCoefficient>(
        dim_, *applied_, map->IsIdentity() ? nullptr : map, minus_sigma.get());
    ExternalLoad().AddBoundaryIntegrator(
        new VectorBoundaryLFIntegrator(*force), marker);
    applied_vectors_.push_back(std::move(force));
  }
  if (spin_enabled_) {
    spin_loads_.emplace_back(minus_sigma.get(), bdr_marker);
  }
  load_coefs_.push_back(std::move(minus_sigma));
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::SetAppliedPotential(
    const SpatialPotential& psi) {
  MFEM_VERIFY(!applied_, "SetAppliedPotential: already set.");
  MFEM_VERIFY(!profile_enabled_ && !ext_set_ && load_markers_.empty(),
              "SetAppliedPotential: before SetProfileFluid, the vacuum "
              "extension and SetSurfaceLoad.");
  MFEM_VERIFY(fluids_.empty() && !sea_enabled_ && !rot_enabled_,
              "SetAppliedPotential: not with a FluidRegion, the water load "
              "or the rotation border.");
  applied_ = &psi;
  // The solid's term, int rho~ u . (grad grad psi) v at the image.
  Diffeomorphism* map = ref_rheology_->EquilibriumMapping();
  auto hessian = std::make_unique<SpatialPotentialHessianCoefficient>(
      dim_, psi, map->IsIdentity() ? nullptr : map, rho_);
  StiffnessIntegrators().AddDomainIntegrator(
      WithGravityRule(new VectorMassIntegrator(*hessian)));
  applied_matrices_.push_back(std::move(hessian));
  MarkOperatorDirty();
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::
    SetAppliedPotentialSurfaceMass(Coefficient& sigma,
                                   const Array<int>& bdr_marker,
                                   const IntegrationRule* rule) {
  MFEM_VERIFY(applied_ && !applied_sigma_,
              "SetAppliedPotentialSurfaceMass: once, after "
              "SetAppliedPotential.");
  applied_sigma_ = &sigma;
  applied_sigma_marker_ = bdr_marker;
  applied_sigma_rule_ = rule;
  Diffeomorphism* map = ref_rheology_->EquilibriumMapping();
  auto hessian = std::make_unique<SpatialPotentialHessianCoefficient>(
      dim_, *applied_, map->IsIdentity() ? nullptr : map, &sigma);
  auto* second = new VectorMassIntegrator(*hessian);
  if (rule) {
    second->SetIntRule(rule);
  }
  StiffnessIntegrators().AddBoundaryIntegrator(second, applied_sigma_marker_);
  applied_matrices_.push_back(std::move(hessian));
  MarkOperatorDirty();
}

// ---------------------------------------------------------------------------
// The rate of rotation as an unknown

namespace {

// A form assembled on the body's shadow of a space of the ball, applied
// on that space's true dofs: P^T Pi S Pi^T P, Pi the injection.
class InjectedBodyOperator : public Operator {
 public:
  InjectedBodyOperator(const SparseMatrix& local,
                       const SubMeshDofInjection& injection,
                       const Operator* prolongation, int true_size)
      : Operator(true_size),
        local_(local),
        injection_(injection),
        prolongation_(prolongation),
        on_sub_(injection.SubVSize()),
        applied_(injection.SubVSize()),
        on_parent_(injection.ParentVSize()) {}
  void Mult(const Vector& x, Vector& y) const override {
    if (prolongation_) {
      prolongation_->Mult(x, on_parent_);
      injection_.DeviceMultTranspose(on_parent_, on_sub_);
    } else {
      injection_.DeviceMultTranspose(x, on_sub_);
    }
    local_.Mult(on_sub_, applied_);
    if (prolongation_) {
      injection_.DeviceMult(applied_, on_parent_);
      prolongation_->MultTranspose(on_parent_, y);
    } else {
      injection_.DeviceMult(applied_, y);
    }
  }

 private:
  const SparseMatrix& local_;
  const SubMeshDofInjection& injection_;
  const Operator* prolongation_;
  mutable Vector on_sub_, applied_, on_parent_;
};

// -w (grad psi)(grad psi)^T at the point's place: the water's part of
// the displacement's block under an applied potential.
class WaterDyadCoefficient : public MatrixCoefficient {
 public:
  WaterDyadCoefficient(int dim, const SpatialPotential& psi,
                       Diffeomorphism* map, Coefficient& weight)
      : MatrixCoefficient(dim), psi_(&psi), map_(map), weight_(&weight) {}
  void Eval(DenseMatrix& K, ElementTransformation& T,
            const IntegrationPoint& ip) override {
    T.SetIntPoint(&ip);
    const real_t w = weight_->Eval(T, ip);
    MappedPosition(map_, T, ip, x_);
    T.SetIntPoint(&ip);
    psi_->Gradient(x_, p_);
    K.SetSize(height);
    for (int i = 0; i < height; i++) {
      for (int j = 0; j < height; j++) {
        K(i, j) = -w * p_(i) * p_(j);
      }
    }
  }

 private:
  const SpatialPotential* psi_;
  Diffeomorphism* map_;
  Coefficient* weight_;
  Vector x_, p_;
};

// The fluid's part of a column of the rate, as a force on the continued
// displacement: (rho^ J p_k + rho^' J psi_k p) at the point's place, p
// the gradient of the applied potential and psi_k, p_k its derivative
// in a component of the rate and that derivative's gradient.
class SpinFluidForce : public VectorCoefficient {
 public:
  SpinFluidForce(int dim, const ProfileFluidState& state,
                 const SpatialPotential& rate)
      : VectorCoefficient(dim), state_(state), rate_(&rate) {}
  void Eval(Vector& V, ElementTransformation& T,
            const IntegrationPoint& ip) override {
    V.SetSize(vdim);
    V = 0.0;
    if (!state_.Holds(T)) {
      return;
    }
    const real_t c = state_.Level(T, ip);
    const real_t J = state_.map ? state_.map->Jacobian(T, ip) : 1.0;
    MappedPosition(state_.map, T, ip, x_);
    rate_->Gradient(x_, V);
    V *= J * state_.profile->Density(c);
    if (state_.applied) {
      state_.applied->Gradient(x_, g_);
      V.Add(J * state_.profile->DensityDerivative(c) * rate_->Value(x_), g_);
    }
  }

 private:
  ProfileFluidState state_;
  const SpatialPotential* rate_;
  Vector x_, g_;
};

}  // namespace

void LinearQuasiStaticReferentialSelfGravitatingProblem::SetSpin(
    const CentrifugalSpatialPotential& psi, real_t angular_momentum,
    bool free_centre, real_t mass) {
  MFEM_VERIFY(dim_ == 3, "SetSpin: three dimensions.");
  SetAppliedPotential(psi);
  spin_enabled_ = true;
  spin_psi_ = &psi;
  spin_h_ = angular_momentum;
  spin_free_centre_ = free_centre;
  spin_mass_ = mass;
  spin_omega_.SetSize(3);
  spin_omega_ = 0.0;
  spin_centre_.SetSize(3);
  spin_centre_ = 0.0;
  spin_r_.SetSize(free_centre ? 6 : 3);
  spin_r_ = 0.0;
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::SetSpinFromData(
    const CentrifugalSpatialPotential& psi, const Vector& principal_moments) {
  MFEM_VERIFY(dim_ == 3, "SetSpinFromData: three dimensions.");
  MFEM_VERIFY(!spin_enabled_ && !applied_ && !profile_enabled_ && !ext_set_ &&
                  load_markers_.empty(),
              "SetSpinFromData: once, before SetProfileFluid, the vacuum "
              "extension and SetSurfaceLoad, and not with SetAppliedPotential "
              "or SetSpin.");
  MFEM_VERIFY(fluids_.empty() && !sea_enabled_ && !rot_enabled_,
              "SetSpinFromData: not with a FluidRegion, the water load or "
              "the older rotation borders.");
  const Vector& omega = psi.AngularVelocity();
  MFEM_VERIFY(psi.Centre().Norml2() == 0.0 && omega(0) == 0.0 &&
                  omega(1) == 0.0 && omega(2) != 0.0,
              "SetSpinFromData: the rate about the third axis, through the "
              "origin.");
  MFEM_VERIFY(principal_moments.Size() == 3,
              "SetSpinFromData: three principal moments.");
  spin_enabled_ = true;
  spin_psi_ = &psi;
  spin_moments_ = principal_moments;
  spin_omega_.SetSize(3);
  spin_omega_ = 0.0;
  spin_r_.SetSize(3);
  spin_r_ = 0.0;
  MarkOperatorDirty();
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::SpinMoments(
    Vector& S) {
  // S_k = int rho~ psi_k + int rho^ J psi_k = -(I Omega)_k, the solid's
  // and the profile fluids'.
  S.SetSize(3);
  S = 0.0;
  Diffeomorphism* image = ref_rheology_->EquilibriumMapping();
  Diffeomorphism* map = image->IsIdentity() ? nullptr : image;
  QuadraticSpatialPotential rate[3] = {spin_psi_->RateDerivative(0),
                                       spin_psi_->RateDerivative(1),
                                       spin_psi_->RateDerivative(2)};
  Vector x;
  auto rule_of = [this](ElementTransformation& T, int order) {
    return gravity_rule_
               ? gravity_rule_
               : &IntRules.Get(T.GetGeometryType(), 2 * order + 2);
  };
  Mesh* body = fes_->GetMesh();
  for (int e = 0; e < body->GetNE(); e++) {
    auto* T = body->GetElementTransformation(e);
    const IntegrationRule& ir = *rule_of(*T, fes_->GetMaxElementOrder());
    for (int q = 0; q < ir.GetNPoints(); q++) {
      const IntegrationPoint& ip = ir.IntPoint(q);
      MappedPosition(map, *T, ip, x);
      const real_t w = ip.weight * T->Weight() * rho_->Eval(*T, ip);
      for (int k = 0; k < 3; k++) {
        S(k) += w * rate[k].Value(x);
      }
    }
  }
  if (profile_enabled_) {
    Mesh* ball = fes_zeta_->GetMesh();
    for (size_t r = 0; r < profile_states_ball_.size(); r++) {
      ProfileFluidCoefficient mass(profile_states_ball_[r],
                                   ProfileFluidCoefficient::Kind::Mass);
      for (int e = 0; e < ball->GetNE(); e++) {
        if (!profile_markers_[r][ball->GetAttribute(e) - 1]) {
          continue;
        }
        auto* T = ball->GetElementTransformation(e);
        const IntegrationRule& ir =
            *rule_of(*T, fes_zeta_->GetMaxElementOrder());
        for (int q = 0; q < ir.GetNPoints(); q++) {
          const IntegrationPoint& ip = ir.IntPoint(q);
          T->SetIntPoint(&ip);
          const real_t w = ip.weight * T->Weight() * mass.Eval(*T, ip);
          MappedPosition(map, *T, ip, x);
          for (int k = 0; k < 3; k++) {
            S(k) += w * rate[k].Value(x);
          }
        }
      }
    }
  }
#ifdef MFEM_USE_MPI
  if (pfes_) {
    MPI_Allreduce(MPI_IN_PLACE, S.GetData(), 3, MPITypeMap<real_t>::mpi_type,
                  MPI_SUM, pfes_->GetComm());
  }
#endif
}

Vector LinearQuasiStaticReferentialSelfGravitatingProblem::
    ModelAngularMomentum() {
  MFEM_VERIFY(spin_enabled_, "ModelAngularMomentum: SetSpin first.");
  Vector S;
  SpinMoments(S);
  S.Neg();
  return S;
}

Vector LinearQuasiStaticReferentialSelfGravitatingProblem::SpinSolutionToFrame(
    const Array<int>& solid_attributes) {
  MFEM_VERIFY(spin_enabled_, "SpinSolutionToFrame: SetSpin first.");
  // The solution before the move: the move is a null vector, with a
  // part in the potential that is made below from what it changes.
  Vector u_before, rate_before(spin_omega_), centre_before(spin_centre_);
  u_->GetTrueDofs(u_before);
  Mesh* body = fes_->GetMesh();
  Array<int> marker(body->attributes.Max());
  marker = 0;
  for (const int a : solid_attributes) {
    MFEM_VERIFY(a >= 1 && a <= marker.Size(),
                "SpinSolutionToFrame: no such attribute of the body's mesh.");
    marker[a - 1] = 1;
  }
  Diffeomorphism* image = ref_rheology_->EquilibriumMapping();
  Diffeomorphism* map = image->IsIdentity() ? nullptr : image;
  // The part's inertia, its relative angular momentum, its momentum, its
  // mass and its first moment.
  Vector sums(19);
  sums = 0.0;
  Vector x, u;
  for (int e = 0; e < body->GetNE(); e++) {
    if (!marker[body->GetAttribute(e) - 1]) {
      continue;
    }
    auto* T = body->GetElementTransformation(e);
    const IntegrationRule& ir = IntRules.Get(
        T->GetGeometryType(), 2 * fes_->GetMaxElementOrder() + 2);
    for (int q = 0; q < ir.GetNPoints(); q++) {
      const IntegrationPoint& ip = ir.IntPoint(q);
      MappedPosition(map, *T, ip, x);
      u_->GetVectorValue(*T, ip, u);
      T->SetIntPoint(&ip);
      const real_t w = ip.weight * T->Weight() * rho_->Eval(*T, ip);
      const real_t r2 = x * x;
      for (int i = 0; i < 3; i++) {
        sums(4 * i) += w * r2;
        for (int j = 0; j < 3; j++) {
          sums(3 * i + j) -= w * x(i) * x(j);
        }
      }
      sums(9) += w * (x(1) * u(2) - x(2) * u(1));
      sums(10) += w * (x(2) * u(0) - x(0) * u(2));
      sums(11) += w * (x(0) * u(1) - x(1) * u(0));
      for (int i = 0; i < 3; i++) {
        sums(12 + i) += w * u(i);
        sums(16 + i) += w * x(i);
      }
      sums(15) += w;
    }
  }
#ifdef MFEM_USE_MPI
  if (pfes_) {
    MPI_Allreduce(MPI_IN_PLACE, sums.GetData(), 19,
                  MPITypeMap<real_t>::mpi_type, MPI_SUM, pfes_->GetComm());
  }
#endif
  DenseMatrix inertia(3);
  Vector momentum(3), theta(3);
  for (int i = 0; i < 3; i++) {
    momentum(i) = -sums(9 + i);
    for (int j = 0; j < 3; j++) {
      inertia(i, j) = sums(3 * i + j);
    }
  }
  inertia.Invert();
  inertia.Mult(momentum, theta);
  // u + theta x phi_e, and the rate's change with theta x Omega.
  auto rotation = detail::MakeGridFunction(fes_);
  for (int c = 0; c < 3; c++) {
    MappedRotation about(*image, c);
    rotation->ProjectCoefficient(about);
    u_->Add(theta(c), *rotation);
  }
  Vector turned(3);
  if (spin_moments_.Size() == 0) {
    theta.cross3D(spin_psi_->AngularVelocity(), turned);
    spin_omega_ += turned;
  }
  // (In the usual theory's form the model does not turn: a rotation of
  // the displacement is a null vector by itself, and the rate's change
  // is the same whatever frame the displacement is in.)
  if (spin_free_centre_) {
    // And no net translation of the part: the displacement and the
    // centre shifted together (the centre turned with the frame first).
    theta.cross3D(spin_psi_->Centre(), turned);
    spin_centre_ += turned;
    // The rotation's own momentum is the part's first moment turned,
    // which the shift takes out with the displacement's.
    Vector moment(sums.GetData() + 16, 3), shift(3);
    theta.cross3D(moment, shift);
    for (int i = 0; i < 3; i++) {
      shift(i) = -(sums(12 + i) + shift(i)) / sums(15);
    }
    VectorConstantCoefficient translation(shift);
    rotation->ProjectCoefficient(translation);
    *u_ += *rotation;
    // (The centre across the axis alone: along it the point is held,
    // and a translation along the axis is a null vector without it.)
    const Vector& rate = spin_psi_->AngularVelocity();
    spin_centre_ += shift;
    spin_centre_.Add(-(shift * rate) / (rate * rate), rate);
  }
  // The potential's part of the move: where the continuation of the
  // displacement does not move rigidly with the body (the buffer, a
  // fluid's cavity) the potential changes with it. By the potential's
  // row, with the rate's columns on the rate's and the centre's change.
  {
    BuildSpinBorder();
    Vector du;
    u_->GetTrueDofs(du);
    du -= u_before;
    Vector row(fes_zeta_->GetTrueVSize());
    row = 0.0;
    for (int k = 0; k < 3; k++) {
      row.Add(spin_omega_(k) - rate_before(k), spin_col_z_[k]);
      if (spin_free_centre_) {
        row.Add(spin_centre_(k) - centre_before(k), spin_col_z_[3 + k]);
      }
    }
    Vector dzeta;
    PotentialPartner(du, &row, dzeta);
    Zeta_true_ += dzeta;
    DistributePotential(Zeta_true_);
  }
  return theta;
}

// The potentials of the rate's border: the derivatives of the
// centrifugal potential in its parameters, the three components of the
// rate and (with a free centre) of the point the axis passes through.
std::vector<QuadraticSpatialPotential>
LinearQuasiStaticReferentialSelfGravitatingProblem::SpinPotentials() const {
  std::vector<QuadraticSpatialPotential> first;
  for (int k = 0; k < 3; k++) {
    first.push_back(spin_psi_->RateDerivative(k));
  }
  if (spin_free_centre_) {
    for (int k = 0; k < 3; k++) {
      first.push_back(spin_psi_->CentreDerivative(k));
    }
  }
  return first;
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::BuildSpinBorder() {
  MFEM_VERIFY(spin_enabled_, "The rate's border: SetSpin first.");
  if (spin_version_ == OperatorVersion() && !spin_col_u_.empty()) {
    return;
  }
  spin_version_ = OperatorVersion();
  Diffeomorphism* image = ref_rheology_->EquilibriumMapping();
  Diffeomorphism* map = image->IsIdentity() ? nullptr : image;
  const Vector& omega = spin_psi_->AngularVelocity();
  const Vector& centre = spin_psi_->Centre();
  const real_t rate_size = omega.Norml2();
  MFEM_VERIFY(rate_size > 0.0, "SetSpin: the rate is zero.");
  const bool from_data = spin_moments_.Size() == 3;
  if (!from_data && spin_h_ <= 0.0) {
    spin_h_ = ModelAngularMomentum().Norml2();
  }
  const std::vector<QuadraticSpatialPotential> first = SpinPotentials();
  const int nq = static_cast<int>(first.size());
  const int regions = profile_enabled_
                          ? static_cast<int>(profile_states_ball_.size())
                          : 0;
  const int np = profile_enabled_ ? profile_Db_.Height() : 0;
  spin_col_u_.assign(nq, Vector());
  spin_col_z_.assign(nq, Vector());
  spin_cross_.SetSize(nq, np);
  spin_cross_ = 0.0;
  spin_D_.SetSize(nq);
  spin_D_ = 0.0;
  FiniteElementSpace* complement = ext_buffer_fes_;
#ifdef MFEM_USE_MPI
  if (pext_buffer_fes_) {
    complement = pext_buffer_fes_;
  }
#endif
  auto rule_of = [this](ElementTransformation& T, int order) {
    return gravity_rule_
               ? gravity_rule_
               : &IntRules.Get(T.GetGeometryType(), 2 * order + 2);
  };
  Mesh* body = fes_->GetMesh();
  Mesh* ball = fes_zeta_->GetMesh();

  for (int k = 0; k < nq; k++) {
    // The column in the displacement: the solid's, a surface mass's (a
    // tangent's), and the fluids', folded.
    SpatialPotentialGradientCoefficient on_solid(dim_, first[k], map, rho_);
    auto solid = detail::MakeLinearForm(fes_);
    solid->AddDomainIntegrator(
        WithGravityRule(new VectorDomainLFIntegrator(on_solid)));
    std::unique_ptr<SpatialPotentialGradientCoefficient> on_surface;
    if (applied_sigma_) {
      on_surface = std::make_unique<SpatialPotentialGradientCoefficient>(
          dim_, first[k], map, applied_sigma_);
      auto* weight = new VectorBoundaryLFIntegrator(*on_surface);
      if (applied_sigma_rule_) {
        weight->SetIntRule(applied_sigma_rule_);
      }
      solid->AddBoundaryIntegrator(weight, applied_sigma_marker_);
    }
    solid->Assemble();
    ToTrueDofs(*fes_, *solid, spin_col_u_[k]);
    spin_col_z_[k].SetSize(fes_zeta_->GetTrueVSize());
    spin_col_z_[k] = 0.0;
    if (regions == 0) {
      continue;
    }
    auto on_complement = detail::MakeLinearForm(complement);
    auto on_ball = detail::MakeLinearForm(fes_zeta_);
    std::vector<std::unique_ptr<Coefficient>> scalars;
    std::vector<std::unique_ptr<VectorCoefficient>> vectors;
    std::vector<std::unique_ptr<MatrixCoefficient>> matrices;
    for (int r = 0; r < regions; r++) {
      const ProfileFluidState& on_c = profile_states_c_[r];
      const ProfileFluidState& on_b = profile_states_ball_[r];
      // int (rho^ J p_k + rho^' J psi_k p) . V + int rho^ psi_k J tr H_V.
      vectors.push_back(
          std::make_unique<SpinFluidForce>(dim_, on_c, first[k]));
      on_complement->AddDomainIntegrator(
          WithGravityRule(new VectorDomainLFIntegrator(*vectors.back())));
      scalars.push_back(
          std::make_unique<SpatialPotentialCoefficient>(first[k], on_c.map));
      matrices.push_back(std::make_unique<ProfileFluidStressCoefficient>(
          dim_, on_c, ProfileFluidStressCoefficient::Kind::Density));
      auto* density_stress = matrices.back().get();
      matrices.push_back(std::make_unique<ScalarMatrixProductCoefficient>(
          *scalars.back(), *density_stress));
      on_complement->AddDomainIntegrator(
          new DomainLFDeformationGradientIntegrator(*matrices.back(),
                                                    gravity_rule_));
      // int rho^' J psi_k eta.
      scalars.push_back(std::make_unique<ProfileFluidCoefficient>(
          on_b, ProfileFluidCoefficient::Kind::MassDerivative));
      auto* slope = scalars.back().get();
      scalars.push_back(
          std::make_unique<SpatialPotentialCoefficient>(first[k], on_b.map));
      auto* value = scalars.back().get();
      scalars.push_back(std::make_unique<ProductCoefficient>(*slope, *value));
      on_ball->AddDomainIntegrator(
          WithGravityRule(new DomainLFIntegrator(*scalars.back())),
          profile_markers_[r]);
    }
    on_complement->Assemble();
    on_ball->Assemble();
    Vector on_true, folded(fes_->GetTrueVSize());
    ToTrueDofs(*complement, *on_complement, on_true);
#ifdef MFEM_USE_MPI
    if (pext_E_) {
      pext_E_->MultTranspose(on_true, folded);
    } else
#endif
    {
      ext_E_->MultTranspose(on_true, folded);
    }
    spin_col_u_[k] += folded;
    ToTrueDofs(*fes_zeta_, *on_ball, spin_col_z_[k]);
  }

  // The dense blocks. Of the parameters a, b: int rho~ psi_ab + int (rho^
  // psi_ab + rho^' psi_a psi_b) J [+ int sigma psi_ab], psi_ab the second
  // derivatives of the potential; against the fluids' border,
  // -int rho^' J psi_a (a stratified region's -int d_i d_c Pi J psi_a).
  // The last column of the sums is the mass.
  DenseMatrix sums(nq, nq + np + 1);
  sums = 0.0;
  Vector x, d(3);
  DenseMatrix second(nq);
  // The second derivatives at a place, d = x - c:
  //   rate, rate      -(delta_kl |d|^2 - d_k d_l)
  //   centre, rate    (A_l d)_k = 2 Omega_l d_k - delta_kl Omega.d
  //                               - Omega_k d_l
  //   centre, centre  -A_kl
  auto eval_second = [&]() {
    d = x;
    d -= centre;
    const real_t d2 = d * d, od = omega * d;
    for (int k = 0; k < 3; k++) {
      for (int l = 0; l < 3; l++) {
        second(k, l) = -((k == l ? d2 : 0.0) - d(k) * d(l));
        if (nq == 6) {
          second(3 + k, l) = second(l, 3 + k) =
              2.0 * omega(l) * d(k) - (k == l ? od : 0.0) - omega(k) * d(l);
          second(3 + k, 3 + l) = -spin_psi_->Matrix()(k, l);
        }
      }
    }
  };
  auto add_second = [&](real_t w) {
    for (int a = 0; a < nq; a++) {
      for (int b = 0; b < nq; b++) {
        sums(a, b) += w * second(a, b);
      }
    }
    sums(0, nq + np) += w;
  };
  for (int e = 0; e < body->GetNE(); e++) {
    auto* T = body->GetElementTransformation(e);
    const IntegrationRule& ir = *rule_of(*T, fes_->GetMaxElementOrder());
    for (int q = 0; q < ir.GetNPoints(); q++) {
      const IntegrationPoint& ip = ir.IntPoint(q);
      MappedPosition(map, *T, ip, x);
      const real_t w = ip.weight * T->Weight() * rho_->Eval(*T, ip);
      if (from_data) {
        sums(0, nq + np) += w;
        continue;
      }
      eval_second();
      add_second(w);
    }
  }
  if (applied_sigma_) {
    for (int be = 0; be < body->GetNBE(); be++) {
      if (!applied_sigma_marker_[body->GetBdrAttribute(be) - 1]) {
        continue;
      }
      auto* T = body->GetBdrElementTransformation(be);
      const IntegrationRule& ir =
          applied_sigma_rule_
              ? *applied_sigma_rule_
              : IntRules.Get(T->GetGeometryType(),
                             2 * fes_->GetMaxElementOrder() + 2);
      for (int q = 0; q < ir.GetNPoints(); q++) {
        const IntegrationPoint& ip = ir.IntPoint(q);
        MappedPosition(map, *T, ip, x);
        eval_second();
        T->SetIntPoint(&ip);
        const real_t mass = applied_sigma_->Eval(*T, ip);
        T->SetIntPoint(&ip);
        add_second(ip.weight * T->Weight() * mass);
      }
    }
  }
  Vector value(nq);
  for (int r = 0; r < regions; r++) {
    const ProfileFluidState& state = profile_states_ball_[r];
    const auto* stratified =
        dynamic_cast<const StratifiedProfile*>(state.profile);
    const int off = profile_offsets_[r], n = profile_offsets_[r + 1] - off;
    for (int e = 0; e < ball->GetNE(); e++) {
      if (!profile_markers_[r][ball->GetAttribute(e) - 1]) {
        continue;
      }
      auto* T = ball->GetElementTransformation(e);
      const IntegrationRule& ir =
          *rule_of(*T, fes_zeta_->GetMaxElementOrder());
      for (int q = 0; q < ir.GetNPoints(); q++) {
        const IntegrationPoint& ip = ir.IntPoint(q);
        T->SetIntPoint(&ip);
        const real_t c = state.Level(*T, ip);
        const real_t J = state.map ? state.map->Jacobian(*T, ip) : 1.0;
        MappedPosition(state.map, *T, ip, x);
        const real_t w = ip.weight * T->Weight() * J;
        const real_t density = state.profile->Density(c);
        const real_t slope = state.profile->DensityDerivative(c);
        for (int a = 0; a < nq; a++) {
          value(a) = first[a].Value(x);
        }
        if (from_data) {
          sums(0, nq + np) += w * density;
        } else {
          eval_second();
          add_second(w * density);
        }
        for (int a = 0; a < nq; a++) {
          for (int b = 0; b < nq; b++) {
            sums(a, b) += w * slope * value(a) * value(b);
          }
          if (stratified) {
            const StratifiedPressureValue& v =
                stratified->At(state.Potential(*T, ip));
            for (int i = 0; i < n; i++) {
              sums(a, nq + off + i) -= w * v.d_gamma_level[i] * value(a);
            }
          } else {
            sums(a, nq + off) -= w * slope * value(a);
          }
        }
      }
    }
  }
#ifdef MFEM_USE_MPI
  if (pfes_) {
    MPI_Allreduce(MPI_IN_PLACE, sums.Data(), nq * (nq + np + 1),
                  MPITypeMap<real_t>::mpi_type, MPI_SUM, pfes_->GetComm());
  }
#endif
  if (spin_mass_ <= 0.0) {
    spin_mass_ = sums(0, nq + np);
  }
  for (int a = 0; a < nq; a++) {
    for (int b = 0; b < nq; b++) {
      spin_D_(a, b) = sums(a, b);
    }
    for (int i = 0; i < np; i++) {
      spin_cross_(a, i) = sums(a, nq + i);
    }
  }
  for (int k = 0; k < 3; k++) {
    for (int l = 0; l < 3; l++) {
      if (!from_data) {
        // h (1 - n n) / |Omega|, of h |Omega|.
        spin_D_(k, l) += spin_h_ / rate_size *
                         ((k == l ? 1.0 : 0.0) -
                          omega(k) * omega(l) / (rate_size * rate_size));
      }
      if (nq == 6) {
        // Of -M (c . Omega)^2 / 2, which holds the centre's part along
        // the axis, where the potential does not.
        const real_t co = centre * omega;
        spin_D_(k, l) -= spin_mass_ * centre(k) * centre(l);
        spin_D_(3 + k, 3 + l) -= spin_mass_ * omega(k) * omega(l);
        const real_t mixed =
            -spin_mass_ * ((k == l ? co : 0.0) + omega(k) * centre(l));
        spin_D_(3 + k, l) += mixed;
        spin_D_(l, 3 + k) += mixed;
      }
    }
    if (from_data) {
      // The usual theory's block, of the moments given.
      spin_D_(k, k) += k < 2 ? spin_moments_(2) - spin_moments_(k)
                             : -spin_moments_(2);
    }
  }

  // The water load: the sea surface is a level of the geopotential, so
  // the level's variation has the rate's part psi_a. Of the water's
  // term -int w l l', l = dgamma - chi - grad psi . v - psi_a dq_a:
  //   on the potential     -int w psi_a chi,
  //   on the displacement  -int w psi_a grad psi . v   (a body that turns),
  //   the rate's block     -int w psi_a psi_b,
  //   against the water's  +int w psi_a.
  sea_spin_cross_.SetSize(nq);
  sea_spin_cross_ = 0.0;
  if (!sea_enabled_) {
    return;
  }
  MFEM_VERIFY(!ball_wide_ && !sea_jac_,
              "The water load with the rate of rotation: the SubMesh mode, "
              "and no surface Jacobian.");
  DenseMatrix water(nq, nq + 1);
  water = 0.0;
  for (int be = 0; be < body->GetNBE(); be++) {
    if (!sea_marker_[body->GetBdrAttribute(be) - 1]) {
      continue;
    }
    auto* T = body->GetBdrElementTransformation(be);
    const IntegrationRule& ir =
        sea_rule_ ? *sea_rule_
                  : IntRules.Get(T->GetGeometryType(),
                                 2 * fes_->GetMaxElementOrder() + 2);
    for (int q = 0; q < ir.GetNPoints(); q++) {
      const IntegrationPoint& ip = ir.IntPoint(q);
      T->SetIntPoint(&ip);
      const real_t weight = sea_w_->Eval(*T, ip);
      MappedPosition(map, *T, ip, x);
      T->SetIntPoint(&ip);
      const real_t w = ip.weight * T->Weight() * weight;
      for (int a = 0; a < nq; a++) {
        value(a) = first[a].Value(x);
      }
      for (int a = 0; a < nq; a++) {
        for (int b = 0; b < nq; b++) {
          water(a, b) += w * value(a) * value(b);
        }
        water(a, nq) += w * value(a);
      }
    }
  }
#ifdef MFEM_USE_MPI
  if (pfes_) {
    MPI_Allreduce(MPI_IN_PLACE, water.Data(), nq * (nq + 1),
                  MPITypeMap<real_t>::mpi_type, MPI_SUM, pfes_->GetComm());
  }
#endif
  for (int a = 0; a < nq; a++) {
    for (int b = 0; b < nq; b++) {
      spin_D_(a, b) -= water(a, b);
    }
    sea_spin_cross_(a) = water(a, nq);
    SpatialPotentialCoefficient rate(first[a], map);
    ProductCoefficient weighted(*sea_w_, rate);
    auto on_potential = detail::MakeLinearForm(shadow_zeta_.get());
    auto* border = new BoundaryLFIntegrator(weighted);
    if (sea_rule_) {
      border->SetIntRule(sea_rule_);
    }
    on_potential->AddBoundaryIntegrator(border, sea_marker_);
    on_potential->Assemble();
    Vector on_ball(fes_zeta_->GetVSize()), on_true;
    injection_->Mult(*on_potential, on_ball);
    ToTrueDofs(*fes_zeta_, on_ball, on_true);
    spin_col_z_[a] -= on_true;
    if (applied_) {
      SpatialPotentialGradientCoefficient pull(dim_, *applied_, map, &weighted);
      auto on_body = detail::MakeLinearForm(fes_);
      auto* force = new VectorBoundaryLFIntegrator(pull);
      if (sea_rule_) {
        force->SetIntRule(sea_rule_);
      }
      on_body->AddBoundaryIntegrator(force, sea_marker_);
      on_body->Assemble();
      ToTrueDofs(*fes_, *on_body, on_true);
      spin_col_u_[a] -= on_true;
    }
  }
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::SetTidalLoad(
    VectorCoefficient& grad_psi) {
  MFEM_VERIFY(fluids_.empty(),
              "SetTidalLoad: not with eliminated fluid regions yet (the "
              "fluid mass term's tidal load is not folded).");
  MFEM_VERIFY(!profile_enabled_,
              "SetTidalLoad: not with a profile fluid (the potential's load "
              "on the fluid, through its level, is not assembled: the load "
              "would be on the solid alone).");
  RegisterTimeDependent(grad_psi);
  // -rho_tilde (grad psi o phi_e) . v on the displacement row; the
  // composition with the mapping is the caller's (the coefficient's),
  // see the header note.
  auto minus_rho = std::make_unique<ProductCoefficient>(-1.0, *rho_);
  auto load = std::make_unique<ScalarVectorProductCoefficient>(*minus_rho,
                                                               grad_psi);
  ExternalLoad().AddDomainIntegrator(new VectorDomainLFIntegrator(*load));
  tidal_scalar_coefs_.push_back(std::move(minus_rho));
  tidal_coefs_.push_back(std::move(load));
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::SetWaterLoad(
    Coefficient& ocean_weight, Coefficient& sigma_data,
    const Array<int>& surface_marker, Coefficient* surface_jacobian) {
  MFEM_VERIFY(fluids_.empty() || glue_set_,
              "SetWaterLoad: with eliminated fluid regions, call "
              "SetFluidPotentialGlue (and SetLevelBorder, if wanted) "
              "first; the water terms then compose on the same bordered "
              "elimination.");
  MFEM_VERIFY(!sea_enabled_, "SetWaterLoad: already set.");
  MFEM_VERIFY(!(applied_ || spin_enabled_) ||
                  (!ball_wide_ && !surface_jacobian),
              "SetWaterLoad: with an applied potential or the rate of "
              "rotation as an unknown, the SubMesh mode and no surface "
              "Jacobian.");
  MFEM_VERIFY(!sea_on_body_ || !ball_wide_,
              "SetWaterOnBody: the SubMesh mode.");
  MFEM_VERIFY(dim_ == 3,
              "SetWaterLoad: the sea-level equation is 3-D only (a 2-D "
              "ocean is not supported, and the 2-D compatibility "
              "relocation would make the bordered system asymmetric).");
  sea_enabled_ = true;
  sea_w_ = &ocean_weight;
  sea_sigma_data_ = &sigma_data;
  sea_marker_ = surface_marker;
  sea_jac_ = surface_jacobian;
  BuildWaterZetaMass();
  BuildWaterBorder();
  // With the older rotation border set before the water (it builds this
  // itself when set after).
  BuildRotationCrossData();
  if (applied_) {
    // The water's part of the displacement's block, once: the weight is
    // read when the block is assembled.
    Diffeomorphism* image = ref_rheology_->EquilibriumMapping();
    sea_matrices_.push_back(std::make_unique<WaterDyadCoefficient>(
        dim_, *applied_, image->IsIdentity() ? nullptr : image, *sea_w_));
    auto* dyad = new VectorMassIntegrator(*sea_matrices_.back());
    if (sea_rule_) {
      dyad->SetIntRule(sea_rule_);
    }
    StiffnessIntegrators().AddBoundaryIntegrator(dyad, sea_marker_);
  }
  // The data load goes through the ordinary surface-load slot; its
  // surface integral (the mass-row data) is refreshed per
  // AssembleForce.
  SetSurfaceLoad(sigma_data, surface_marker);
  MarkOperatorDirty();
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::BuildWaterZetaMass() {
  // -int w zeta chi [J_Sigma] dS on the parent mesh's surface boundary
  // elements (their attributes are inherited, so the caller's marker —
  // at the displacement mesh's size — lists the right attributes).
  Array<int> parent_marker(fes_zeta_->GetMesh()->bdr_attributes.Max());
  parent_marker = 0;
  for (int a = 1; a <= sea_marker_.Size(); a++) {
    if (sea_marker_[a - 1]) {
      MFEM_VERIFY(a <= parent_marker.Size(),
                  "SetWaterLoad: surface attribute missing on the "
                  "parent mesh.");
      parent_marker[a - 1] = 1;
    }
  }
  sea_coefs_.clear();
  auto minus_w = std::make_unique<ProductCoefficient>(-1.0, *sea_w_);
  Coefficient* mass_coef = minus_w.get();
  sea_coefs_.push_back(std::move(minus_w));
  if (sea_jac_) {
    auto mwj = std::make_unique<ProductCoefficient>(*sea_coefs_.back(),
                                                    *sea_jac_);
    mass_coef = mwj.get();
    sea_coefs_.push_back(std::move(mwj));
  }
  auto* boundary_mass = new MassIntegrator(*mass_coef);
  if (sea_rule_) {
    boundary_mass->SetIntRule(sea_rule_);
  }
  const Operator* water_mass = nullptr;
  if (sea_on_body_) {
    // On the body's boundary, in the shadow of the potential's space,
    // and carried to the potential's true dofs by the injection.
    sea_body_form_ = detail::MakeBilinearForm(shadow_zeta_.get());
    sea_body_form_->AddBoundaryIntegrator(boundary_mass, sea_marker_);
    sea_body_form_->Assemble();
    sea_body_form_->Finalize();
    sea_body_op_ = std::make_unique<InjectedBodyOperator>(
        sea_body_form_->SpMat(), *injection_,
        fes_zeta_->GetProlongationMatrix(), fes_zeta_->GetTrueVSize());
    water_mass = sea_body_op_.get();
  } else {
    sea_zz_form_ = detail::MakeBilinearForm(fes_zeta_);
    sea_zz_form_->AddBoundaryIntegrator(boundary_mass, parent_marker);
    sea_zz_form_->Assemble();
    Array<int> empty;
    sea_zz_form_->FormSystemMatrix(empty, S_sea_);
    water_mass = S_sea_.Ptr();
  }
  // Rebuild-order contract: this replaces A_zeta_sea_, so callers must not
  // hold block_op_ across RefreshWaterLoad(); SetupSolver rebuilds it
  // because operator_dirty_ is set.
  // With the eliminated-fluid glue the base already carries the fluid
  // mass term: the water boundary mass stacks on A_zeta + M_F.
  // And with profile fluids on the potential's block with their term.
  const Operator* sea_base =
      glue_set_ ? static_cast<const Operator*>(A_zeta_glue_.get())
      : profile_enabled_
          ? static_cast<const Operator*>(A_zeta_profile_.get())
          : A_zeta_;
  A_zeta_sea_ = std::make_unique<SumOperator>(const_cast<Operator*>(sea_base),
                                              1.0, water_mass, 1.0, false,
                                              false);
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::BuildWaterBorder() {
  // The Phi_g border c = int w chi [J_Sigma] dS on the zeta row,
  // assembled like the loads (on the body shadow space and injected,
  // unless ball-wide), and m = int w [J_Sigma] dS = c . 1. There is no
  // u column: the zeta-zeta collapse (quasi_static_models.tex, the
  // referential sea-level subsection).
  Coefficient* w = sea_w_;
  std::unique_ptr<Coefficient> wj;
  if (sea_jac_) {
    wj = std::make_unique<ProductCoefficient>(*sea_w_, *sea_jac_);
    w = wj.get();
  }
  auto lf =
      detail::MakeLinearForm(ball_wide_ ? fes_zeta_ : shadow_zeta_.get());
  auto* border = new BoundaryLFIntegrator(*w);
  if (sea_rule_) {
    border->SetIntRule(sea_rule_);
  }
  lf->AddBoundaryIntegrator(border, sea_marker_);
  lf->Assemble();
  if (ball_wide_) {
    ToTrueDofs(*fes_zeta_, *lf, sea_czeta_);
  } else {
    Vector bL(fes_zeta_->GetVSize());
    injection_->Mult(*lf, bL);
    ToTrueDofs(*fes_zeta_, bL, sea_czeta_);
  }
  if (sea_ones_.Size() != fes_zeta_->GetTrueVSize()) {
    auto ones = detail::MakeGridFunction(fes_zeta_);
    *ones = 1.0;
    sea_ones_.SetSize(fes_zeta_->GetTrueVSize());
    ones->GetTrueDofs(sea_ones_);
  }
  sea_m_ = Dot(sea_czeta_, sea_ones_);
  MFEM_VERIFY(sea_m_ > 0.0, "SetWaterLoad: the ocean has zero area.");
  BuildWaterAppliedTerms();
}

// With an applied potential the sea surface is a level of the
// geopotential at the surface particle's place, and the level's
// variation has the displacement's part grad psi . v. Of the water's
// term -int w l l', l = dgamma - chi - grad psi . v:
//   the water's column on the displacement   +int w grad psi . v,
//   the displacement against the potential   -int w (grad psi . v) chi,
// and the displacement's own block, -int w (grad psi . u)(grad psi . v),
// which SetWaterLoad() gives the stiffness.
void LinearQuasiStaticReferentialSelfGravitatingProblem::
    BuildWaterAppliedTerms() {
  sea_cu_.SetSize(0);
  sea_C_.Clear();
  sea_Ct_.reset();
  sea_c_form_.reset();
  if (!applied_) {
    return;
  }
  Diffeomorphism* image = ref_rheology_->EquilibriumMapping();
  Diffeomorphism* map = image->IsIdentity() ? nullptr : image;
  SpatialPotentialGradientCoefficient pull(dim_, *applied_, map, sea_w_);
  auto column = detail::MakeLinearForm(fes_);
  auto* force = new VectorBoundaryLFIntegrator(pull);
  if (sea_rule_) {
    force->SetIntRule(sea_rule_);
  }
  column->AddBoundaryIntegrator(force, sea_marker_);
  column->Assemble();
  ToTrueDofs(*fes_, *column, sea_cu_);

  ScalarVectorProductCoefficient minus_pull(-1.0, pull);
  Array<int> empty;
#ifdef MFEM_USE_MPI
  if (pfes_zeta_) {
    auto form =
        std::make_unique<ParSubMeshMixedBilinearForm>(pfes_zeta_, pfes_);
    form->AddBoundaryIntegrator(
        new BoundaryVectorScalarIntegrator(minus_pull, sea_rule_),
        sea_marker_);
    form->Assemble();
    form->FormRectangularSystemMatrix(empty, empty, sea_C_);
    sea_c_form_ = std::move(form);
    sea_Ct_.reset(sea_C_.As<HypreParMatrix>()->Transpose());
    return;
  }
#endif
  auto form = std::make_unique<SubMeshMixedBilinearForm>(fes_zeta_, fes_);
  form->AddBoundaryIntegrator(
      new BoundaryVectorScalarIntegrator(minus_pull, sea_rule_), sea_marker_);
  form->Assemble();
  form->FormRectangularSystemMatrix(empty, empty, sea_C_);
  sea_c_form_ = std::move(form);
  sea_Ct_.reset(Transpose(*sea_C_.As<SparseMatrix>()));
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::RefreshWaterLoad() {
  MFEM_VERIFY(sea_enabled_, "RefreshWaterLoad: SetWaterLoad first.");
  BuildWaterZetaMass();
  BuildWaterBorder();
  BuildRotationCrossData();
  MarkOperatorDirty();
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::SetRotation(
    real_t Omega, const Vector& principal_moments) {
  MFEM_VERIFY(fluids_.empty(),
              "SetRotation: not with eliminated fluid regions yet "
              "(the border's glue conjugation is not built).");
  MFEM_VERIFY(!rot_enabled_, "SetRotation: already set.");
  MFEM_VERIFY(dim_ == 3,
              "SetRotation: the referential rotation border is 3-D only.");
  rot_enabled_ = true;
  rot_Omega_ = Omega;
  const int nw = 3;
  MFEM_VERIFY(principal_moments.Size() == nw,
              "SetRotation: 3 principal moments expected.");
  rot_D_ = InertiaMatrix(principal_moments);
  for (int k = 0; k < nw; k++) {
    auto psi = std::make_unique<CentrifugalPotential>(dim_, Omega);
    psi->SetUnit(k);
    rot_psi_.push_back(std::move(psi));
    auto g = std::make_unique<CentrifugalPotentialGradient>(dim_, Omega);
    g->SetUnit(k);
    rot_grad_psi_.push_back(std::move(g));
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
  BuildRotationColumns();
  BuildRotationCrossData();
  MarkOperatorDirty();
}

Coefficient& LinearQuasiStaticReferentialSelfGravitatingProblem::
    SolutionCentrifugalPotential() {
  MFEM_VERIFY(rot_enabled_,
              "SolutionCentrifugalPotential: SetRotation first.");
  return *rot_psi_total_;
}

DenseMatrix
LinearQuasiStaticReferentialSelfGravitatingProblem::ModelInertiaTensor() {
  MFEM_VERIFY(dim_ == 3, "ModelInertiaTensor: 3-D only.");
  auto& map = *ref_rheology_->EquilibriumMapping();
  DenseMatrix I(3);
  I = 0.0;
  Mesh* mesh = fes_->GetMesh();
  Vector x(dim_);
  const int order = fes_->GetMaxElementOrder();
  for (int e = 0; e < mesh->GetNE(); e++) {
    auto* T = mesh->GetElementTransformation(e);
    const auto& ir = IntRules.Get(mesh->GetElementGeometry(e),
                                  2 * order + 4);
    for (int q = 0; q < ir.GetNPoints(); q++) {
      const auto& ip = ir.IntPoint(q);
      T->SetIntPoint(&ip);
      map.Eval(x, *T, ip);
      const real_t w = ip.weight * T->Weight() * rho_->Eval(*T, ip);
      const real_t r2 = x * x;
      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
          I(i, j) += w * ((i == j ? r2 : 0.0) - x[i] * x[j]);
        }
      }
    }
  }
#ifdef MFEM_USE_MPI
  if (pfes_) {
    MPI_Allreduce(MPI_IN_PLACE, I.Data(), 9, MPITypeMap<real_t>::mpi_type,
                  MPI_SUM, pfes_->GetComm());
  }
#endif
  return I;
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::SetTisserandGauge(
    bool on) {
  // The metric is assembled lazily in SetupSolver, after all fluid
  // configuration: on a fluid model the gauge restricts to the solid
  // attributes (the mantle Tisserand frame).
  if (on != tisserand_gauge_) {
    tisserand_gauge_ = on;
    MarkOperatorDirty();  // the solver is rebuilt with the gauge
  }
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::SetRotation(
    real_t Omega) {
  MFEM_VERIFY(fluids_.empty(),
              "SetRotation: not with eliminated fluid regions yet "
              "(the border's glue conjugation is not built).");
  MFEM_VERIFY(dim_ == 3,
              "SetRotation: the referential rotation border is 3-D only.");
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

void LinearQuasiStaticReferentialSelfGravitatingProblem::BuildRotationColumns() {
  // The u-row omega columns +int rho grad(psi_k) . v dV: minus the
  // centrifugal LOAD (the tidal door's -rho grad psi), matching the
  // mixed class's column convention entry for entry. The gradients are
  // analytic at phi_e = id (the instrument's regime; the header note).
  const int nw = static_cast<int>(rot_grad_psi_.size());
  rot_tcol_.assign(nw, Vector());
  for (int k = 0; k < nw; k++) {
    ScalarVectorProductCoefficient rgp(*rho_, *rot_grad_psi_[k]);
    auto lf = detail::MakeLinearForm(fes_);
    lf->AddDomainIntegrator(new VectorDomainLFIntegrator(rgp));
    lf->Assemble();
    ToTrueDofs(*fes_, *lf, rot_tcol_[k]);
  }
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::BuildRotationCrossData() {
  // The water-rotation cross data, when both features are on: the
  // zeta-row columns c^psi_k = int w psi_k chi [J_Sigma] dS,
  // m^psi_k = int w psi_k [J_Sigma] dS and Pw_kj = int w psi_k psi_j
  // [J_Sigma] dS — psi enters through its interpolant, which
  // keeps the border symmetric. Everything collapses to
  // the zeta row: there is no u part to these columns.
  if (!sea_enabled_ || !rot_enabled_) {
    return;
  }
  const int nw = static_cast<int>(rot_psi_.size());
  rot_cpsi_zeta_.assign(nw, Vector());
  rot_mpsi_.SetSize(nw);
  rot_Pw_.SetSize(nw);
  FiniteElementSpace* sfes = ball_wide_ ? fes_zeta_ : shadow_zeta_.get();
  std::vector<std::unique_ptr<GridFunction>> psig(nw);
  std::vector<std::unique_ptr<GridFunctionCoefficient>> psii(nw);
  for (int k = 0; k < nw; k++) {
    psig[k] = detail::MakeGridFunction(sfes);
    psig[k]->ProjectCoefficient(*rot_psi_[k]);
    psii[k] = std::make_unique<GridFunctionCoefficient>(psig[k].get());
  }
  auto ones = detail::MakeGridFunction(fes_zeta_);
  *ones = 1.0;
  Vector Ones;
  ones->GetTrueDofs(Ones);
  auto psi_parent = detail::MakeGridFunction(fes_zeta_);
  Vector Psi(fes_zeta_->GetTrueVSize());
  for (int k = 0; k < nw; k++) {
    ProductCoefficient wpsi(*sea_w_, *psii[k]);
    Coefficient* wc = &wpsi;
    std::unique_ptr<Coefficient> wj;
    if (sea_jac_) {
      wj = std::make_unique<ProductCoefficient>(wpsi, *sea_jac_);
      wc = wj.get();
    }
    auto lf = detail::MakeLinearForm(sfes);
    lf->AddBoundaryIntegrator(new BoundaryLFIntegrator(*wc), sea_marker_);
    lf->Assemble();
    if (ball_wide_) {
      ToTrueDofs(*fes_zeta_, *lf, rot_cpsi_zeta_[k]);
    } else {
      Vector bL(fes_zeta_->GetVSize());
      injection_->Mult(*lf, bL);
      ToTrueDofs(*fes_zeta_, bL, rot_cpsi_zeta_[k]);
    }
    rot_mpsi_[k] = Dot(rot_cpsi_zeta_[k], Ones);
  }
  for (int k = 0; k < nw; k++) {
    for (int j = 0; j <= k; j++) {
      psi_parent->ProjectCoefficient(*rot_psi_[j]);
      psi_parent->GetTrueDofs(Psi);
      rot_Pw_(k, j) = rot_Pw_(j, k) = Dot(rot_cpsi_zeta_[k], Psi);
    }
  }
}

namespace {

// The spatial gradient of the background potential at a point of the
// reference body, F_e^{-T} grad zeta0, with F_e the gradient of the
// equilibrium mapping.
class SpatialGradientCoefficient : public VectorCoefficient {
 public:
  SpatialGradientCoefficient(Diffeomorphism& map, VectorCoefficient& grad)
      : VectorCoefficient(grad.GetVDim()), map_(&map), grad_(&grad) {}

  void Eval(Vector& V, ElementTransformation& T,
            const IntegrationPoint& ip) override {
    grad_->Eval(g_, T, ip);
    V.SetSize(vdim);
    if (map_->IsIdentity()) {
      V = g_;
      return;
    }
    map_->EvalGradient(F_, T, ip);
    F_.Transpose();
    DenseMatrixInverse inverse(F_);
    inverse.Mult(g_, V);
  }

 private:
  Diffeomorphism* map_;
  VectorCoefficient* grad_;
  Vector g_;
  DenseMatrix F_;
};

// Interpolates the scalar u . g at the nodes of the range element from a
// vector field u of the domain element.
class VectorDotInterpolator : public DiscreteInterpolator {
 public:
  explicit VectorDotInterpolator(VectorCoefficient& g) : g_(&g) {}

  void AssembleElementMatrix2(const FiniteElement& dom_fe,
                              const FiniteElement& ran_fe,
                              ElementTransformation& Trans,
                              DenseMatrix& elmat) override {
    const int nd = dom_fe.GetDof(), nr = ran_fe.GetDof();
    const int dim = g_->GetVDim();
    elmat.SetSize(nr, nd * dim);
    shape_.SetSize(nd);
    const IntegrationRule& nodes = ran_fe.GetNodes();
    for (int i = 0; i < nr; i++) {
      const IntegrationPoint& ip = nodes.IntPoint(i);
      Trans.SetIntPoint(&ip);
      dom_fe.CalcShape(ip, shape_);
      g_->Eval(gv_, Trans, ip);
      for (int k = 0; k < dim; k++) {
        for (int j = 0; j < nd; j++) {
          elmat(i, j + k * nd) = shape_[j] * gv_[k];
        }
      }
    }
  }

 private:
  VectorCoefficient* g_;
  Vector shape_, gv_;
};

// The nodal map u -> u . g of the change of variables to the Eulerian
// potential, from the displacement space `dom` to the scalar space `ran`
// on the same mesh (range vdofs by domain vdofs). The gradient `g` is
// discontinuous across elements; it is averaged at the nodes of a
// vector space on `ran`'s collection first, so that the map does not
// depend on the order in which the elements are met.
std::unique_ptr<SparseMatrix> NewNodalDotMatrix(FiniteElementSpace& dom,
                                                FiniteElementSpace& ran,
                                                VectorCoefficient& g) {
  FiniteElementSpace gspace(ran.GetMesh(), ran.FEColl(), dom.GetVDim());
  GridFunction g_nodal(&gspace);
  g_nodal.ProjectDiscCoefficient(g, GridFunction::ARITHMETIC);
  VectorGridFunctionCoefficient g_c(&g_nodal);
  DiscreteLinearOperator dot(&dom, &ran);
  dot.AddDomainInterpolator(new VectorDotInterpolator(g_c));
  dot.Assemble();
  dot.Finalize();
  return std::unique_ptr<SparseMatrix>(dot.LoseMat());
}

#ifdef MFEM_USE_MPI
// Parallel overload: range true dofs by domain true dofs.
std::unique_ptr<HypreParMatrix> NewNodalDotMatrix(ParFiniteElementSpace& dom,
                                                  ParFiniteElementSpace& ran,
                                                  VectorCoefficient& g) {
  ParFiniteElementSpace gspace(ran.GetParMesh(), ran.FEColl(), dom.GetVDim());
  ParGridFunction g_nodal(&gspace);
  g_nodal.ProjectDiscCoefficient(g, GridFunction::ARITHMETIC);
  VectorGridFunctionCoefficient g_c(&g_nodal);
  ParDiscreteLinearOperator dot(&dom, &ran);
  dot.AddDomainInterpolator(new VectorDotInterpolator(g_c));
  dot.Assemble();
  dot.Finalize();
  return std::unique_ptr<HypreParMatrix>(dot.ParallelAssemble());
}
#endif

// The block preconditioner of the referential system taken through the
// change of variables to the Eulerian potential, zeta = phi + G u: with
// S = [I 0; G I] the system in (u, phi) is S^T K S, to which the block
// diagonal `inner` is the better preconditioner (the coupling of u to
// phi is of lower order than that of u to zeta), so that S inner S^T is
// applied to the system in (u, zeta).
class PotentialChangeOfVariablesSolver : public Solver {
 public:
  PotentialChangeOfVariablesSolver(const Operator& G, Solver& inner,
                                   const Array<int>& offsets)
      : Solver(offsets.Last()), G_(&G), inner_(&inner), offsets_(&offsets),
        t_(offsets), z_(offsets) {}

  void SetOperator(const Operator&) override {}

  void Mult(const Vector& x, Vector& y) const override {
    static_cast<Vector&>(t_) = x;
    const BlockVector xb(const_cast<Vector&>(x), *offsets_);
    G_->AddMultTranspose(xb.GetBlock(1), t_.GetBlock(0));
    z_ = 0.0;
    inner_->Mult(t_, z_);
    y = static_cast<const Vector&>(z_);
    BlockVector yb(y, *offsets_);
    G_->AddMult(z_.GetBlock(0), yb.GetBlock(1));
  }

 private:
  const Operator* G_;
  Solver* inner_;
  const Array<int>* offsets_;
  mutable BlockVector t_, z_;
};

}  // namespace

void LinearQuasiStaticReferentialSelfGravitatingProblem::SetPrescribedVacuumExtension(
    FiniteElementSpace& fes_buffer, const SparseMatrix& E) {
  MFEM_VERIFY(!ball_wide_,
              "SetPrescribedVacuumExtension: for the SubMesh mode (the "
              "ball-wide mode carries its own extension field).");
  MFEM_VERIFY(!ParallelPotential(),
              "SetPrescribedVacuumExtension: serial only at present.");
  MFEM_VERIFY(E.Height() == fes_buffer.GetVSize() &&
                  E.Width() == fes_->GetVSize(),
              "SetPrescribedVacuumExtension: E must map body vdofs to "
              "buffer vdofs.");
  MFEM_VERIFY(!ext_set_, "SetPrescribedVacuumExtension: already set.");

  auto& map = *ref_rheology_->EquilibriumMapping();
  auto* buffer_sub = dynamic_cast<SubMesh*>(fes_buffer.GetMesh());
  MFEM_VERIFY(buffer_sub && buffer_sub->GetParent() == fes_zeta_->GetMesh(),
              "SetPrescribedVacuumExtension: the buffer space must live on "
              "a SubMesh of the ball.");

  // zeta0 and its gradient on the buffer.
  shadow_zeta_buffer_ =
      SubMeshDofInjection::MakeShadowSpace(*fes_zeta_, *buffer_sub);
  SubMeshDofInjection inj(*shadow_zeta_buffer_, *fes_zeta_);
  zeta0_buffer_ = detail::MakeGridFunction(shadow_zeta_buffer_.get());
  inj.MultTranspose(*zeta0_, *zeta0_buffer_);
  grad_zeta0_buffer_ =
      std::make_unique<ElementGradientCoefficient>(zeta0_buffer_.get());

  // The buffer's gravity-gravity block G_V, folded as E^T G_V E, is
  // assembled when the solver is set up (AssembleExtensionGravity).
  ext_buffer_fes_ = &fes_buffer;
  ext_E_ = std::make_unique<SparseMatrix>(E);
  ext_set_ = true;

  // The buffer's coupling, folded onto the body rows, C + E^T C_V, as
  // its factors: the matrix is assembled only where one is asked of it
  // (AssembleExtensionFold).
  SubMeshMixedBilinearForm c_form(fes_zeta_, &fes_buffer);
  c_form.AddDomainIntegrator(WithGravityRule(new ReferentialGravityCouplingIntegrator(
      map, *grad_zeta0_buffer_, 1.0 / four_pi_G_)));
  // The profile fluids' coupling, int rho^ eta tr H_V, over their
  // elements.
  MakeProfileStates();
  for (const auto& state : profile_states_c_) {
    c_form.AddDomainIntegrator(WithGravityRule(
        new ProfileFluidCouplingIntegrator(state, nullptr, true)));
  }
  c_form.Assemble();
  ext_Cv_ = std::make_unique<SparseMatrix>(c_form.SpMat());
  ext_C_ops_.clear();
  auto keep = [this](Operator* op) {
    ext_C_ops_.emplace_back(op);
    return op;
  };
  auto* Et = keep(new TransposeOperator(*ext_E_));
  auto* EtCv = keep(new ProductOperator(Et, ext_Cv_.get(), false, false));
  C_op_ = keep(new SumOperator(C_.Ptr(), 1.0, EtCv, 1.0, false, false));
  auto* Cvt = keep(new TransposeOperator(*ext_Cv_));
  auto* CvtE = keep(new ProductOperator(Cvt, ext_E_.get(), false, false));
  Ct_op_ = keep(new SumOperator(Ct_owned_.get(), 1.0, CvtE, 1.0, false, false));

  // The buffer's rows of the nodal map of the Eulerian-potential
  // preconditioner: u -> (E u) . grad_x zeta0 at the buffer's nodes.
  {
    SpatialGradientCoefficient gx(map, *grad_zeta0_buffer_);
    auto dot = NewNodalDotMatrix(fes_buffer, *shadow_zeta_buffer_, gx);
    std::unique_ptr<SparseMatrix> dotE(mfem::Mult(*dot, E));
    cov_G_buffer_ = inj.RemapRows(*dotE);
    cov_G_.reset();
  }
  MarkOperatorDirty();
}

#ifdef MFEM_USE_MPI
void LinearQuasiStaticReferentialSelfGravitatingProblem::SetPrescribedVacuumExtension(
    ParFiniteElementSpace& fes_buffer, const HypreParMatrix& E) {
  MFEM_VERIFY(!ball_wide_ && ParallelPotential(),
              "SetPrescribedVacuumExtension(par): parallel SubMesh mode "
              "only.");
  MFEM_VERIFY(!ext_set_, "SetPrescribedVacuumExtension: already set.");
  auto& map = *ref_rheology_->EquilibriumMapping();
  auto* buffer_sub = dynamic_cast<ParSubMesh*>(fes_buffer.GetParMesh());
  MFEM_VERIFY(buffer_sub &&
                  buffer_sub->GetParent() == pfes_zeta_->GetParMesh(),
              "SetPrescribedVacuumExtension: the buffer space must live on "
              "a ParSubMesh of the ball.");

  auto shadow = SubMeshDofInjection::MakeShadowSpace(*pfes_zeta_, *buffer_sub);
  shadow_zeta_buffer_ = std::move(shadow);
  SubMeshDofInjection inj(*shadow_zeta_buffer_, *pfes_zeta_);
  zeta0_buffer_ = detail::MakeGridFunction(shadow_zeta_buffer_.get());
  inj.MultTranspose(*zeta0_, *zeta0_buffer_);
  grad_zeta0_buffer_ =
      std::make_unique<ElementGradientCoefficient>(zeta0_buffer_.get());

  // The buffer's gravity-gravity block G_V is assembled when the solver
  // is set up (AssembleExtensionGravity).
  pext_buffer_fes_ = &fes_buffer;
  const auto* P_buffer = fes_buffer.GetProlongationMatrix();
  pext_E_ = std::make_unique<HypreParMatrix>(E);
  ext_set_ = true;

  ParSubMeshMixedBilinearForm c_form(pfes_zeta_, &fes_buffer);
  c_form.AddDomainIntegrator(WithGravityRule(new ReferentialGravityCouplingIntegrator(
      map, *grad_zeta0_buffer_, 1.0 / four_pi_G_)));
  MakeProfileStates();
  for (const auto& state : profile_states_c_) {
    c_form.AddDomainIntegrator(WithGravityRule(
        new ProfileFluidCouplingIntegrator(state, nullptr, true)));
  }
  c_form.Assemble();
  c_form.Finalize();
  // The coupling with the buffer's folded onto the body's rows,
  // C + E^T C_V, likewise as its factors.
  pext_Cv_local_.reset(c_form.LoseMat());
  ext_C_ops_.clear();
  auto keep = [this](Operator* op) {
    ext_C_ops_.emplace_back(op);
    return op;
  };
  auto* Cv = keep(new RAPOperator(*P_buffer, *pext_Cv_local_,
                                  *pfes_zeta_->GetProlongationMatrix()));
  auto* Et = keep(new TransposeOperator(*pext_E_));
  auto* EtCv = keep(new ProductOperator(Et, Cv, false, false));
  C_op_ = keep(new SumOperator(C_.Ptr(), 1.0, EtCv, 1.0, false, false));
  auto* Cvt = keep(new TransposeOperator(Cv));
  auto* CvtE = keep(new ProductOperator(Cvt, pext_E_.get(), false, false));
  Ct_op_ = keep(new SumOperator(Ct_owned_.get(), 1.0, CvtE, 1.0, false, false));

  // The buffer's rows of the nodal map of the Eulerian-potential
  // preconditioner, as in serial.
  {
    auto* shadow_p =
        static_cast<ParFiniteElementSpace*>(shadow_zeta_buffer_.get());
    SpatialGradientCoefficient gx(map, *grad_zeta0_buffer_);
    auto dot = NewNodalDotMatrix(fes_buffer, *shadow_p, gx);
    std::unique_ptr<HypreParMatrix> dotE(
        ParMult(dot.get(), const_cast<HypreParMatrix*>(&E)));
    auto Pi = inj.NewTrueDofMatrix();
    pcov_G_buffer_.reset(ParMult(Pi.get(), dotE.get()));
    pcov_G_.reset();
  }
  MarkOperatorDirty();
}
#endif

namespace {

// The nodal glue rows shared by the serial and parallel builders: for
// the scalar node j of the fluid-region potential shadow space, the row
// of s = (Eu).grad Phi0 reads the components of the nodal gradient
// field g (a GridFunction on the fluid displacement space, the local
// projection of grad zeta0 — element choice at shared nodes is gauge)
// against the vector dofs of node j.
void GlueRowEntries(const mfem::FiniteElementSpace& fes_fluid,
                    const mfem::GridFunction& g, int node, int dim,
                    mfem::Array<int>& cols, mfem::Vector& vals) {
  cols.SetSize(dim);
  vals.SetSize(dim);
  for (int d = 0; d < dim; d++) {
    const int vd = fes_fluid.DofToVDof(node, d);
    cols[d] = vd;
    vals[d] = g(vd);
  }
}

}  // namespace

void LinearQuasiStaticReferentialSelfGravitatingProblem::SetFluidPotentialGlue(
    FiniteElementSpace& fes_fluid, const SparseMatrix& E,
    Coefficient& wall_pressure) {
  MFEM_VERIFY(!ParallelPotential(),
              "SetFluidPotentialGlue: vdof overload is serial; use the "
              "true-dof overload in parallel.");
  MFEM_VERIFY(fluids_.size() == 1,
              "SetFluidPotentialGlue: exactly one fluid region (the radial "
              "fluid extension is one-sided).");
  MFEM_VERIFY(!glue_set_, "SetFluidPotentialGlue: already set.");
  AssembleExtensionFold();
  MFEM_VERIFY(ext_EtGE_ != nullptr,
              "SetFluidPotentialGlue: call SetPrescribedVacuumExtension "
              "first (the folds compose onto it).");
  MFEM_VERIFY(ref_rheology_->EquilibriumMapping()->IsIdentity(),
              "SetFluidPotentialGlue: identity equilibrium mapping only "
              "(the mapped variant pulls the Eulerian forms back with "
              "Jacobians; not built).");
  MFEM_VERIFY(!sea_enabled_,
              "SetFluidPotentialGlue: call this before SetWaterLoad (the "
              "water's zeta-zeta sum stacks on the glue's).");
  MFEM_VERIFY(!rot_enabled_,
              "SetFluidPotentialGlue: not composed with the rotation "
              "border yet (the omega field columns are not conjugated).");
  MFEM_VERIFY(E.Height() == fes_fluid.GetVSize() &&
                  E.Width() == fes_->GetVSize(),
              "SetFluidPotentialGlue: E must map solid vdofs to fluid "
              "vdofs.");
  auto* fluid_sub = dynamic_cast<SubMesh*>(fes_fluid.GetMesh());
  MFEM_VERIFY(fluid_sub && fluid_sub->GetParent() == fes_zeta_->GetMesh(),
              "SetFluidPotentialGlue: the fluid space must live on a "
              "SubMesh of the ball.");
  FluidRegion& f = fluids_.front();

  // zeta0 on the fluid region, for the nodal gradient and the
  // barotropic density gradient.
  shadow_zeta_fluid_ =
      SubMeshDofInjection::MakeShadowSpace(*fes_zeta_, *fluid_sub);
  MFEM_VERIFY(
      shadow_zeta_fluid_->GetNDofs() == fes_fluid.GetNDofs() &&
          fes_fluid.GetVDim() == dim_,
      "SetFluidPotentialGlue: the fluid space must share the potential "
      "space's nodes (same H1 order on the fluid SubMesh, vdim = dim).");
  SubMeshDofInjection inj_f(*shadow_zeta_fluid_, *fes_zeta_);
  zeta0_fluid_ = detail::MakeGridFunction(shadow_zeta_fluid_.get());
  inj_f.MultTranspose(*zeta0_, *zeta0_fluid_);

  // The glue matrix S (zeta vdofs x solid vdofs): nodal dot with the
  // locally projected grad zeta0, through the extension.
  {
    GridFunction g(&fes_fluid);
    GradientGridFunctionCoefficient grad0(zeta0_fluid_.get());
    // Arithmetic nodal averaging over the elements sharing each node:
    // deterministic and identical serial/parallel (the one-element
    // nodal projection differs between the two at O(h^k), which is
    // physics at the wall rows).
    g.ProjectDiscCoefficient(grad0, GridFunction::ARITHMETIC);
    SparseMatrix S_L(shadow_zeta_fluid_->GetVSize(), fes_fluid.GetVSize());
    Array<int> cols;
    Vector vals;
    for (int j = 0; j < shadow_zeta_fluid_->GetNDofs(); j++) {
      GlueRowEntries(fes_fluid, g, j, dim_, cols, vals);
      S_L.AddRow(j, cols, vals);
    }
    S_L.Finalize();
    std::unique_ptr<SparseMatrix> SLE(mfem::Mult(S_L, E));
    glue_S_ = inj_f.RemapRows(*SLE);
    cov_G_.reset();
  }

  // The Eulerian fluid blocks, exactly as the mixed class assembles
  // them: A_F = K_F / 4 pi G + M_F on the
  // parent's fluid elements, C_F = -oint rho_F phi (m.v) on the wall.
  Array<int> empty;
  Array<int>& marker = fluid_markers_.front();
  Coefficient* rho_prime = f.density_gradient;
  if (!rho_prime && f.stratification && f.bulk_modulus) {
    // The region declares its stratification: the gradient follows from
    // it, with no derivative taken on the mesh.
    auto rp = std::make_unique<DeclaredDensityGradientCoefficient>(
        *f.density, *f.bulk_modulus, *f.stratification);
    rho_prime = rp.get();
    fluid_coefs_.push_back(std::move(rp));
  }
  if (!rho_prime) {
    l2_fec_ = std::make_unique<L2_FECollection>(
        fes_zeta_->GetMaxElementOrder(), dim_);
    l2_fes_ = detail::MakeFESpace(*fes_zeta_, l2_fec_.get());
    rho_fluid_l2_ = detail::MakeGridFunction(l2_fes_.get());
    rho_fluid_l2_->ProjectCoefficient(*f.density);
    auto rp = std::make_unique<BarotropicDensityGradientCoefficient>(
        *rho_fluid_l2_, *zeta0_);
    rho_prime = rp.get();
    fluid_coefs_.push_back(std::move(rp));
  }
  glue_rho_prime_.assign(1, rho_prime);
  M_fluid_.SetType(Operator::MFEM_SPARSEMAT);
  m_fluid_form_ = detail::MakeBilinearForm(fes_zeta_);
  m_fluid_form_->AddDomainIntegrator(new MassIntegrator(*rho_prime), marker);
  m_fluid_form_->Assemble();
  m_fluid_form_->FormSystemMatrix(empty, M_fluid_);

  BilinearForm k_f_form(fes_zeta_);
  k_f_form.AddDomainIntegrator(
      WithGravityRule(new TransformedDiffusionIntegrator(*ref_rheology_->EquilibriumMapping())),
      marker);
  k_f_form.Assemble();
  k_f_form.Finalize();
  std::unique_ptr<SparseMatrix> A_F(
      Add(1.0 / four_pi_G_, k_f_form.SpMat(), 1.0,
          *M_fluid_.As<SparseMatrix>()));

  Coefficient& rho_i =
      f.interface_density ? *f.interface_density : *f.density;
  auto minus_rho = std::make_unique<ProductCoefficient>(-1.0, rho_i);
  SubMeshMixedBilinearForm c_f_form(fes_zeta_, fes_);
  c_f_form.AddBoundaryIntegrator(new BoundaryNormalScalarIntegrator(*minus_rho),
                                 f.interface_marker);
  c_f_form.Assemble();
  OperatorHandle C_F_h(Operator::MFEM_SPARSEMAT);
  c_f_form.FormRectangularSystemMatrix(empty, empty, C_F_h);
  SparseMatrix& C_F = *C_F_h.As<SparseMatrix>();
  fluid_coefs_.push_back(std::move(minus_rho));

  // The conjugation by T = [I, 0; -S, I]: uu gains
  // S^T A_F S - C_F S - S^T C_F^T (folded into ext_EtGE_, the one uu
  // fold); the coupling gains C_F - S^T A_F; zeta-zeta gains M_F alone
  // (the fluid Laplacian is already inside K_zeta_).
  std::unique_ptr<SparseMatrix> St(Transpose(*glue_S_));
  std::unique_ptr<SparseMatrix> AFS(mfem::Mult(*A_F, *glue_S_));
  std::unique_ptr<SparseMatrix> StAFS(mfem::Mult(*St, *AFS));
  std::unique_ptr<SparseMatrix> CFS(mfem::Mult(C_F, *glue_S_));
  std::unique_ptr<SparseMatrix> StCFt(Transpose(*CFS));
  std::unique_ptr<SparseMatrix> Xuu(Add(1.0, *StAFS, -1.0, *CFS));
  Xuu.reset(Add(1.0, *Xuu, -1.0, *StCFt));
  ext_EtGE_.reset(Add(*ext_EtGE_, *Xuu));

  std::unique_ptr<SparseMatrix> StAF(mfem::Mult(*St, *A_F));
  std::unique_ptr<SparseMatrix> Xc(Add(1.0, C_F, -1.0, *StAF));
  ext_C_total_.reset(Add(*ext_C_total_, *Xc));

  // The gravity half of the wall seam: W3 the symmetrised gravity kernel
  // +1/2(G_A + G_A^T) into the
  // uu fold, W4 the scalar gravity kernel B_s into the coupling and,
  // conjugated through the glue's wall rows, -1/2(B_s S + S^T B_s^T)
  // into the uu fold. The seam uses only the wall trace of S, so it is
  // extension-independent.
  {
    BilinearForm ga_form(fes_);
    ga_form.AddBoundaryIntegrator(
        new SlipInterfaceGravityIntegrator(*grad_zeta0_shadow_, G_),
        f.interface_marker);
    ga_form.Assemble();
    ga_form.Finalize();
    std::unique_ptr<SparseMatrix> Gat(Transpose(ga_form.SpMat()));
    std::unique_ptr<SparseMatrix> W3(
        Add(0.5, ga_form.SpMat(), 0.5, *Gat));
    ext_EtGE_.reset(Add(*ext_EtGE_, *W3));

    SubMeshMixedBilinearForm bs_form(fes_zeta_, fes_);
    bs_form.AddBoundaryIntegrator(
        new SlipInterfaceGravityScalarIntegrator(*grad_zeta0_shadow_, G_),
        f.interface_marker);
    bs_form.Assemble();
    OperatorHandle Bs_h(Operator::MFEM_SPARSEMAT);
    bs_form.FormRectangularSystemMatrix(empty, empty, Bs_h);
    SparseMatrix& Bs = *Bs_h.As<SparseMatrix>();
    ext_C_total_.reset(Add(*ext_C_total_, Bs));
    std::unique_ptr<SparseMatrix> BsS(mfem::Mult(Bs, *glue_S_));
    std::unique_ptr<SparseMatrix> BsSt(Transpose(*BsS));
    std::unique_ptr<SparseMatrix> W4c(Add(-0.5, *BsS, -0.5, *BsSt));
    ext_EtGE_.reset(Add(*ext_EtGE_, *W4c));
  }
  ext_Ct_total_.reset(Transpose(*ext_C_total_));
  C_op_ = ext_C_total_.get();
  Ct_op_ = ext_Ct_total_.get();

  SetupFluidWallIntegrators(wall_pressure);
  glue_set_ = true;
  MarkOperatorDirty();
}

#ifdef MFEM_USE_MPI
void LinearQuasiStaticReferentialSelfGravitatingProblem::SetFluidPotentialGlue(
    ParFiniteElementSpace& fes_fluid, const HypreParMatrix& E,
    Coefficient& wall_pressure) {
  MFEM_VERIFY(ParallelPotential(),
              "SetFluidPotentialGlue(par): parallel spaces only.");
  MFEM_VERIFY(fluids_.size() == 1,
              "SetFluidPotentialGlue: exactly one fluid region (the radial "
              "fluid extension is one-sided).");
  MFEM_VERIFY(!glue_set_, "SetFluidPotentialGlue: already set.");
  AssembleExtensionFold();
  MFEM_VERIFY(pext_EtGE_ != nullptr,
              "SetFluidPotentialGlue: call SetPrescribedVacuumExtension "
              "first (the folds compose onto it).");
  MFEM_VERIFY(ref_rheology_->EquilibriumMapping()->IsIdentity(),
              "SetFluidPotentialGlue: identity equilibrium mapping only "
              "(the mapped variant pulls the Eulerian forms back with "
              "Jacobians; not built).");
  MFEM_VERIFY(!sea_enabled_,
              "SetFluidPotentialGlue: call this before SetWaterLoad (the "
              "water's zeta-zeta sum stacks on the glue's).");
  MFEM_VERIFY(!rot_enabled_,
              "SetFluidPotentialGlue: not composed with the rotation "
              "border yet (the omega field columns are not conjugated).");
  MFEM_VERIFY(E.Height() == fes_fluid.TrueVSize() &&
                  E.Width() == pfes_->TrueVSize(),
              "SetFluidPotentialGlue: E must map solid true dofs to fluid "
              "true dofs.");
  auto* fluid_sub = dynamic_cast<ParSubMesh*>(fes_fluid.GetParMesh());
  MFEM_VERIFY(fluid_sub && fluid_sub->GetParent() == pfes_zeta_->GetParMesh(),
              "SetFluidPotentialGlue: the fluid space must live on a "
              "ParSubMesh of the ball.");
  FluidRegion& f = fluids_.front();

  auto shadow = SubMeshDofInjection::MakeShadowSpace(*pfes_zeta_, *fluid_sub);
  auto* shadow_p = shadow.get();
  shadow_zeta_fluid_ = std::move(shadow);
  MFEM_VERIFY(
      shadow_zeta_fluid_->GetNDofs() == fes_fluid.GetNDofs() &&
          fes_fluid.GetVDim() == dim_,
      "SetFluidPotentialGlue: the fluid space must share the potential "
      "space's nodes (same H1 order on the fluid SubMesh, vdim = dim).");
  SubMeshDofInjection inj_f(*shadow_zeta_fluid_, *pfes_zeta_);
  zeta0_fluid_ = detail::MakeGridFunction(shadow_zeta_fluid_.get());
  inj_f.MultTranspose(*zeta0_, *zeta0_fluid_);

  // The glue matrix S on true dofs: the nodal-dot block D_g (shadow
  // scalar true dofs x global fluid vector true dofs, built as
  // SubMeshDofInjection::NewTrueDofMatrix builds its rows: the owner of
  // each scalar true dof reads the global numbers of its node's vector
  // dofs), the true-dof injection Pi into the ball, and E.
  {
    ParGridFunction g(&fes_fluid);
    GradientGridFunctionCoefficient grad0(zeta0_fluid_.get());
    // Arithmetic nodal averaging, as in serial: the parallel overload
    // reduces over every element sharing the node across ranks, so the
    // serial and parallel glue matrices agree to round-off.
    g.ProjectDiscCoefficient(grad0, GridFunction::ARITHMETIC);

    const int nrows = shadow_p->TrueVSize();
    Array<int> I(nrows + 1);
    Array<HYPRE_BigInt> J(std::max(nrows * dim_, 1));
    Vector data(std::max(nrows * dim_, 1));
    for (int j = 0; j < shadow_p->GetNDofs(); j++) {
      const int lt = shadow_p->GetLocalTDofNumber(j);
      if (lt < 0) {
        continue;
      }
      for (int d = 0; d < dim_; d++) {
        const int vd = fes_fluid.DofToVDof(j, d);
        J[lt * dim_ + d] = fes_fluid.GetGlobalTDofNumber(vd);
        data[lt * dim_ + d] = g(vd);
      }
    }
    for (int i = 0; i <= nrows; i++) {
      I[i] = i * dim_;
    }
    HypreParMatrix D_g(
        shadow_p->GetComm(), nrows, shadow_p->GlobalTrueVSize(),
        fes_fluid.GlobalTrueVSize(), I.GetData(), J.GetData(), data.GetData(),
        shadow_p->GetTrueDofOffsets(), fes_fluid.GetTrueDofOffsets());
    auto Pi = inj_f.NewTrueDofMatrix();
    std::unique_ptr<HypreParMatrix> DgE(
        ParMult(&D_g, const_cast<HypreParMatrix*>(&E)));
    pglue_S_.reset(ParMult(Pi.get(), DgE.get()));
    pcov_G_.reset();
  }

  // The Eulerian fluid blocks, exactly as the mixed class assembles
  // them: A_F = K_F / 4 pi G + M_F on the parent's fluid elements,
  // C_F = -oint rho_F phi (m.v) on the wall.
  Array<int> empty;
  Array<int>& marker = fluid_markers_.front();
  Coefficient* rho_prime = f.density_gradient;
  if (!rho_prime && f.stratification && f.bulk_modulus) {
    // The region declares its stratification: the gradient follows from
    // it, with no derivative taken on the mesh.
    auto rp = std::make_unique<DeclaredDensityGradientCoefficient>(
        *f.density, *f.bulk_modulus, *f.stratification);
    rho_prime = rp.get();
    fluid_coefs_.push_back(std::move(rp));
  }
  if (!rho_prime) {
    l2_fec_ = std::make_unique<L2_FECollection>(
        fes_zeta_->GetMaxElementOrder(), dim_);
    l2_fes_ = detail::MakeFESpace(*fes_zeta_, l2_fec_.get());
    rho_fluid_l2_ = detail::MakeGridFunction(l2_fes_.get());
    rho_fluid_l2_->ProjectCoefficient(*f.density);
    auto rp = std::make_unique<BarotropicDensityGradientCoefficient>(
        *rho_fluid_l2_, *zeta0_);
    rho_prime = rp.get();
    fluid_coefs_.push_back(std::move(rp));
  }
  glue_rho_prime_.assign(1, rho_prime);
  M_fluid_.SetType(Operator::Hypre_ParCSR);
  m_fluid_form_ = detail::MakeBilinearForm(fes_zeta_);
  m_fluid_form_->AddDomainIntegrator(new MassIntegrator(*rho_prime), marker);
  m_fluid_form_->Assemble();
  m_fluid_form_->FormSystemMatrix(empty, M_fluid_);

  ParBilinearForm k_f_form(pfes_zeta_);
  k_f_form.AddDomainIntegrator(
      WithGravityRule(new TransformedDiffusionIntegrator(*ref_rheology_->EquilibriumMapping())),
      marker);
  k_f_form.Assemble();
  k_f_form.Finalize();
  OperatorHandle K_F(Operator::Hypre_ParCSR);
  k_f_form.FormSystemMatrix(empty, K_F);
  std::unique_ptr<HypreParMatrix> A_F(
      mfem::Add(1.0 / four_pi_G_, *K_F.As<HypreParMatrix>(), 1.0,
                *M_fluid_.As<HypreParMatrix>()));

  Coefficient& rho_i =
      f.interface_density ? *f.interface_density : *f.density;
  auto minus_rho = std::make_unique<ProductCoefficient>(-1.0, rho_i);
  ParSubMeshMixedBilinearForm c_f_form(pfes_zeta_, pfes_);
  c_f_form.AddBoundaryIntegrator(new BoundaryNormalScalarIntegrator(*minus_rho),
                                 f.interface_marker);
  c_f_form.Assemble();
  OperatorHandle C_F_h(Operator::Hypre_ParCSR);
  c_f_form.FormRectangularSystemMatrix(empty, empty, C_F_h);
  HypreParMatrix& C_F = *C_F_h.As<HypreParMatrix>();
  fluid_coefs_.push_back(std::move(minus_rho));

  // The conjugation, as in serial: uu gains S^T A_F S - C_F S - S^T
  // C_F^T, folded into pext_EtGE_; the coupling gains C_F - S^T A_F;
  // zeta-zeta gains the mass term through A_zeta_glue_.
  std::unique_ptr<HypreParMatrix> StAFS(mfem::RAP(A_F.get(), pglue_S_.get()));
  std::unique_ptr<HypreParMatrix> CFS(ParMult(&C_F, pglue_S_.get()));
  std::unique_ptr<HypreParMatrix> StCFt(CFS->Transpose());
  std::unique_ptr<HypreParMatrix> Xuu(
      mfem::Add(1.0, *StAFS, -1.0, *CFS));
  Xuu.reset(mfem::Add(1.0, *Xuu, -1.0, *StCFt));
  pext_EtGE_.reset(ParAdd(pext_EtGE_.get(), Xuu.get()));

  std::unique_ptr<HypreParMatrix> St(pglue_S_->Transpose());
  std::unique_ptr<HypreParMatrix> StAF(ParMult(St.get(), A_F.get()));
  std::unique_ptr<HypreParMatrix> Xc(mfem::Add(1.0, C_F, -1.0, *StAF));
  pext_C_total_.reset(ParAdd(pext_C_total_.get(), Xc.get()));

  // The gravity half of the wall seam, as in serial: W3 into the uu
  // fold, W4 into the coupling and its glue-conjugated uu part.
  {
    ParBilinearForm ga_form(pfes_);
    ga_form.AddBoundaryIntegrator(
        new SlipInterfaceGravityIntegrator(*grad_zeta0_shadow_, G_),
        f.interface_marker);
    ga_form.Assemble();
    ga_form.Finalize();
    OperatorHandle Ga_h(Operator::Hypre_ParCSR);
    ga_form.FormSystemMatrix(empty, Ga_h);
    std::unique_ptr<HypreParMatrix> Gat(Ga_h.As<HypreParMatrix>()->Transpose());
    std::unique_ptr<HypreParMatrix> W3(
        mfem::Add(0.5, *Ga_h.As<HypreParMatrix>(), 0.5, *Gat));
    pext_EtGE_.reset(ParAdd(pext_EtGE_.get(), W3.get()));

    ParSubMeshMixedBilinearForm bs_form(pfes_zeta_, pfes_);
    bs_form.AddBoundaryIntegrator(
        new SlipInterfaceGravityScalarIntegrator(*grad_zeta0_shadow_, G_),
        f.interface_marker);
    bs_form.Assemble();
    OperatorHandle Bs_h(Operator::Hypre_ParCSR);
    bs_form.FormRectangularSystemMatrix(empty, empty, Bs_h);
    HypreParMatrix& Bs = *Bs_h.As<HypreParMatrix>();
    pext_C_total_.reset(ParAdd(pext_C_total_.get(), &Bs));
    std::unique_ptr<HypreParMatrix> BsS(ParMult(&Bs, pglue_S_.get()));
    std::unique_ptr<HypreParMatrix> BsSt(BsS->Transpose());
    std::unique_ptr<HypreParMatrix> W4c(
        mfem::Add(-0.5, *BsS, -0.5, *BsSt));
    pext_EtGE_.reset(ParAdd(pext_EtGE_.get(), W4c.get()));
  }
  pext_Ct_total_.reset(pext_C_total_->Transpose());
  C_op_ = pext_C_total_.get();
  Ct_op_ = pext_Ct_total_.get();

  SetupFluidWallIntegrators(wall_pressure);
  glue_set_ = true;
  MarkOperatorDirty();
}
#endif

void LinearQuasiStaticReferentialSelfGravitatingProblem::CheckWallTraction(
    Coefficient& wall_pressure) {
  // Step (v) of the referential closure: the wall seam is derived under
  // S_e n = -p0 n on the wall — the pre-stress carries the fluid's
  // normal traction and no shear there. Measure the relative misfit at
  // the wall quadrature points and refuse an inadmissible pre-stress
  // rather than assemble a seam whose symmetry it has broken.
  FluidRegion& f = fluids_.front();
  Mesh* ms = fes_->GetMesh();
  const int qorder = 2 * fes_->GetMaxElementOrder() + 2;
  const int nattr = f.interface_marker.Size();
  MatrixCoefficient& Se = ref_rheology_->EquilibriumStress();
  DenseMatrix S(dim_);
  Vector nrm(dim_), t(dim_);
  real_t num = 0.0, den = 0.0;
  for (int be = 0; be < ms->GetNBE(); be++) {
    const int a = ms->GetBdrAttribute(be);
    if (a > nattr || !f.interface_marker[a - 1]) {
      continue;
    }
    ElementTransformation* T = ms->GetBdrElementTransformation(be);
    const IntegrationRule& ir = IntRules.Get(T->GetGeometryType(), qorder);
    for (int q = 0; q < ir.GetNPoints(); q++) {
      const IntegrationPoint& ip = ir.IntPoint(q);
      T->SetIntPoint(&ip);
      CalcOrtho(T->Jacobian(), nrm);
      const real_t nn = nrm.Norml2();
      if (nn <= 0.0) {
        continue;
      }
      nrm /= nn;
      const real_t w = ip.weight * T->Weight();
      const real_t p0 = wall_pressure.Eval(*T, ip);
      Se.Eval(S, *T, ip);
      S.Mult(nrm, t);
      t.Add(p0, nrm);
      num += w * (t * t);
      den += w * p0 * p0;
    }
  }
#ifdef MFEM_USE_MPI
  if (pfes_) {
    real_t buf[2] = {num, den};
    MPI_Allreduce(MPI_IN_PLACE, buf, 2, MPITypeMap<real_t>::mpi_type,
                  MPI_SUM, pfes_->GetComm());
    num = buf[0];
    den = buf[1];
  }
#endif
  wall_traction_res_ = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
  MFEM_VERIFY(wall_traction_res_ <= 1e-3,
              "SetFluidPotentialGlue: the equilibrium stress does not carry "
              "the wall pressure (|S_e n + p0 n| / |p0| = "
                  << wall_traction_res_
                  << " on the wall): the wall seam requires S_e n = -p0 n.");
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::
    SetupFluidWallIntegrators(Coefficient& wall_pressure) {
  CheckWallTraction(wall_pressure);
  // The solid-side wall terms, shared by the serial and parallel glue:
  // the wall buoyancy term F2 (normal-normal) exactly as the mixed
  // class has it, and the integrator half of the hybrid wall seam:
  // W1 the normal--surface-
  // divergence kernel at pi_minus = p0 - |grad zeta0|^2/8piG and W2 the
  // symmetrised one-sided pressure kernel at p0 — together the follower
  // load, -p0 times the second variation of the enclosed volume, with
  // its gravity correction. The gravity-kernel folds W3/W4 are matrix-
  // side and live in SetFluidPotentialGlue.
  FluidRegion& f = fluids_.front();
  auto& integs = StiffnessIntegrators();
  // The zeta-zeta composition for the solver (the fluid Laplacian is
  // already inside K_zeta_, so the glue adds the mass term alone).
  A_zeta_glue_ = std::make_unique<SumOperator>(
      const_cast<Operator*>(A_zeta_), 1.0, M_fluid_.Ptr(), 1.0, false, false);
  m_dot_grad_zeta0_ =
      std::make_unique<BoundaryNormalDotCoefficient>(*grad_zeta0_shadow_);
  Coefficient& rho_i =
      f.interface_density ? *f.interface_density : *f.density;
  auto q = std::make_unique<ProductCoefficient>(rho_i, *m_dot_grad_zeta0_);
  auto minus_q = std::make_unique<ProductCoefficient>(-1.0, *q);
  integs.AddBoundaryIntegrator(new BoundaryNormalNormalIntegrator(*minus_q),
                               f.interface_marker);
  fluid_coefs_.push_back(std::move(q));
  fluid_coefs_.push_back(std::move(minus_q));

  auto q_grav = std::make_unique<InnerProductCoefficient>(
      *grad_zeta0_shadow_, *grad_zeta0_shadow_);
  auto q_scaled = std::make_unique<ProductCoefficient>(
      -1.0 / (2.0 * four_pi_G_), *q_grav);
  auto pi_minus =
      std::make_unique<SumCoefficient>(wall_pressure, *q_scaled);
  integs.AddBoundaryIntegrator(
      new BoundaryNormalSurfaceDivergenceIntegrator(*pi_minus),
      f.interface_marker);
  fluid_coefs_.push_back(std::move(q_grav));
  fluid_coefs_.push_back(std::move(q_scaled));
  fluid_coefs_.push_back(std::move(pi_minus));

  auto mhalf_p0 =
      std::make_unique<ProductCoefficient>(-0.5, wall_pressure);
  auto* G = new SlipInterfacePressureIntegrator(*mhalf_p0);
  auto* Gt = new SlipInterfacePressureIntegrator(*mhalf_p0);
  integs.AddBoundaryIntegrator(G, f.interface_marker);
  integs.AddBoundaryIntegrator(new TransposeIntegrator(Gt, 1),
                               f.interface_marker);
  fluid_coefs_.push_back(std::move(mhalf_p0));
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::SetLevelBorder(
    int levels) {
  MFEM_VERIFY(glue_set_,
              "SetLevelBorder: call SetFluidPotentialGlue first (the border "
              "is conjugated through its glue matrix).");
  MFEM_VERIFY(levels >= 2, "SetLevelBorder: at least two nodes.");
  for (const auto& f : fluids_) {
    MFEM_VERIFY(f.bulk_modulus,
                "SetLevelBorder: every region needs its bulk_modulus.");
  }
  MFEM_VERIFY(glue_rho_prime_.size() == fluids_.size(),
              "SetLevelBorder: the fluid mass term is not set up.");
  level_n_ = levels - 1;
  if (!grad_zeta0_) {
    grad_zeta0_ =
        std::make_unique<GradientGridFunctionCoefficient>(zeta0_.get());
  }
  level_coefs_.clear();
  LevelBorderContext ctx;
  ctx.fes_u = fes_;
  ctx.fes_pot = fes_zeta_;
  ctx.pot0 = zeta0_.get();
  ctx.pot0_shadow = ball_wide_ ? zeta0_.get() : zeta0_shadow_.get();
  ctx.grad_pot0 = grad_zeta0_.get();
  ctx.grad_pot0_shadow = grad_zeta0_shadow_.get();
  ctx.n = level_n_;
  level_ = Calidore::BuildLevelBorders(ctx, fluids_, fluid_markers_,
                                    glue_rho_prime_, level_coefs_);
  // The glue conjugation: in (u, zeta) a mixed column (b_u, b_phi)
  // becomes (b_u - S^T b_phi, b_phi); only the nu columns carry a
  // potential part, and the wall columns, already in u_s, are
  // unchanged.
  for (auto& L : level_) {
    L.nu_u.resize(L.nu_phi.size());
    for (size_t k = 0; k < L.nu_phi.size(); k++) {
      L.nu_u[k].SetSize(fes_->GetTrueVSize());
#ifdef MFEM_USE_MPI
      if (pglue_S_) {
        pglue_S_->MultTranspose(L.nu_phi[k], L.nu_u[k]);
      } else
#endif
      {
        glue_S_->MultTranspose(L.nu_phi[k], L.nu_u[k]);
      }
      L.nu_u[k].Neg();
    }
  }
  level_enabled_ = true;
  if (border_elim_) {
    border_elim_->InvalidateCache();
  }
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::LevelBorderSolution(
    int region, Vector& c, Vector& U, Vector& s, Vector& nu,
    Vector& lambda) const {
  MFEM_VERIFY(level_enabled_ && region >= 0 &&
                  region < static_cast<int>(level_.size()),
              "LevelBorderSolution: no such level border.");
  level_[region].Solution(c, U, s, nu, lambda);
}

real_t LinearQuasiStaticReferentialSelfGravitatingProblem::
    LevelBorderFluidBlockMinEigenvalue(int region, Vector* eigenvalues) const {
  MFEM_VERIFY(level_enabled_ && region >= 0 &&
                  region < static_cast<int>(level_.size()),
              "LevelBorderFluidBlockMinEigenvalue: no such level border.");
  return level_[region].FluidBlockMinEigenvalue(eigenvalues);
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::ConfigureFluidOperator(
    const Array<int>& marker, Coefficient& mu, real_t epsilon,
    GaugePenalty form, Diffeomorphism* map) {
  if (map == nullptr && form == GaugePenalty::Deviatoric) {
    map = ref_rheology_->EquilibriumMapping();
  }
  LinearQuasiStaticProblemBase::ConfigureFluidOperator(marker, mu, epsilon,
                                                       form, map);
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::SetVacuumExtension(
    const Array<int>& buffer_marker, Coefficient& mu_gauge, real_t epsilon,
    int refinements) {
  MFEM_VERIFY(ball_wide_,
              "SetVacuumExtension: only for a ball-wide displacement.");
  GaugePenaltyOptions o;
  o.epsilon = epsilon;
  o.refinements = refinements;
  o.form = GaugePenalty::Harmonic;
  SetFluid(buffer_marker, mu_gauge, o);
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::AssembleForce(real_t t) {
  LinearQuasiStaticProblemBase::AssembleForce(t);
  b_zeta_->Assemble();
  if (ball_wide_) {
    ToTrueDofs(*fes_zeta_, *b_zeta_, B_zeta_);
  } else {
    Vector bL(fes_zeta_->GetVSize());
    injection_->Mult(*b_zeta_, bL);
    ToTrueDofs(*fes_zeta_, bL, B_zeta_);
  }
  if (rot_enabled_) {
    // The omega-row data -int sigma psi_k dS, read off the RAW
    // surface-load form (B_zeta_ holds -int sigma chi for every
    // registered surface load), before the compatibility projection —
    // the mixed class's convention. (MakeCompatible acts on B_zeta_, so
    // this read must precede it.) The projected unit potentials are
    // time-invariant and cached.
    const int nw = static_cast<int>(rot_psi_.size());
    if (static_cast<int>(rot_psi_true_.size()) != nw) {
      auto psig = detail::MakeGridFunction(fes_zeta_);
      rot_psi_true_.assign(nw, Vector());
      for (int k = 0; k < nw; k++) {
        psig->ProjectCoefficient(*rot_psi_[k]);
        rot_psi_true_[k].SetSize(fes_zeta_->GetTrueVSize());
        psig->GetTrueDofs(rot_psi_true_[k]);
      }
    }
    for (int k = 0; k < nw; k++) {
      rot_r_[k] = Dot(B_zeta_, rot_psi_true_[k]);
    }
  }
  if (spin_enabled_) {
    // The rate's rows: -int sigma psi_k dS, the loads' own inertia.
    Diffeomorphism* image = ref_rheology_->EquilibriumMapping();
    Diffeomorphism* map = image->IsIdentity() ? nullptr : image;
    const std::vector<QuadraticSpatialPotential> rate = SpinPotentials();
    const int nq = static_cast<int>(rate.size());
    spin_r_.SetSize(nq);
    spin_r_ = 0.0;
    Mesh* body = fes_->GetMesh();
    Vector x;
    for (auto& load : spin_loads_) {
      for (int be = 0; be < body->GetNBE(); be++) {
        if (!load.second[body->GetBdrAttribute(be) - 1]) {
          continue;
        }
        auto* T = body->GetBdrElementTransformation(be);
        const IntegrationRule& ir = IntRules.Get(
            T->GetGeometryType(), 2 * fes_->GetMaxElementOrder() + 2);
        for (int q = 0; q < ir.GetNPoints(); q++) {
          const IntegrationPoint& ip = ir.IntPoint(q);
          MappedPosition(map, *T, ip, x);
          const real_t w = ip.weight * T->Weight() * load.first->Eval(*T, ip);
          for (int k = 0; k < nq; k++) {
            spin_r_(k) += w * rate[k].Value(x);
          }
        }
      }
    }
#ifdef MFEM_USE_MPI
    if (pfes_) {
      MPI_Allreduce(MPI_IN_PLACE, spin_r_.GetData(), nq,
                    MPITypeMap<real_t>::mpi_type, MPI_SUM, pfes_->GetComm());
    }
#endif
  }
  MakeCompatible(B_zeta_, true);
  if (sea_enabled_) {
    // The mass-row data int sigma_data dS at this time, along the
    // border's assembly route. NO Jacobian factor here: sigma is per
    // REFERENTIAL area (the SetWaterLoad convention — the feedback
    // operator carries J_Sigma, the data loads do not).
    if (!sea_sd_form_) {
      sea_sd_form_ = detail::MakeLinearForm(
          ball_wide_ ? fes_zeta_ : shadow_zeta_.get());
      sea_sd_form_->AddBoundaryIntegrator(
          new BoundaryLFIntegrator(*sea_sigma_data_), sea_marker_);
    }
    sea_sd_form_->Assemble();
    Vector Sd;
    if (ball_wide_) {
      ToTrueDofs(*fes_zeta_, *sea_sd_form_, Sd);
    } else {
      Vector bL(fes_zeta_->GetVSize());
      injection_->Mult(*sea_sd_form_, bL);
      ToTrueDofs(*fes_zeta_, bL, Sd);
    }
    sea_Sd_ = Dot(Sd, sea_ones_);
  }
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::AddPotentialForce(
    const Vector& f) {
  MFEM_VERIFY(f.Size() == B_zeta_.Size(),
              "AddPotentialForce: a vector on the potential's true dofs.");
  B_zeta_ += f;
  MakeCompatible(B_zeta_, true);
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::RegisterFields(DataCollection& dc) {
  LinearQuasiStaticProblemBase::RegisterFields(dc);
  dc.RegisterField("potential",
                   ball_wide_ ? zeta_.get() : zeta_shadow_.get());
  dc.RegisterField("background_potential",
                   ball_wide_ ? zeta0_.get() : zeta0_shadow_.get());
}

// ---------------------------------------------------------------------------
// Solver

void LinearQuasiStaticReferentialSelfGravitatingProblem::OnFlavorStash(
    int which) {
  // The fold travels with the flavour; prec_A_aug_ (the live
  // preconditioner's keep-alive) stays live — the preconditioner is
  // shared across flavours.
  MoveHandle(A_aug_, flavor_A_aug_[which]);
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::OnFlavorRestore(
    int which) {
  // SetupSolver rebuilds the live fold from the restored matrix; the
  // returned handle only bridges until then.
  MoveHandle(flavor_A_aug_[which], A_aug_);
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::OnFlavorRelease(
    int which, bool prec_referent) {
  if (prec_referent && !prec_A_aug_.Ptr()) {
    // The live preconditioner was built on this slot's fold: keep it.
    MoveHandle(flavor_A_aug_[which], prec_A_aug_);
  } else {
    flavor_A_aug_[which].Clear();
  }
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::MakeProfileMarkers() {
  const int attributes = fes_zeta_->GetMesh()->attributes.Max();
  profile_markers_.assign(profile_fluids_.size(), Array<int>());
  for (size_t k = 0; k < profile_fluids_.size(); k++) {
    MFEM_VERIFY(profile_fluids_[k].profile,
                "SetProfileFluid: a region with no profile.");
    profile_markers_[k].SetSize(attributes);
    profile_markers_[k] = 0;
    for (const int a : profile_fluids_[k].attributes) {
      MFEM_VERIFY(a >= 1 && a <= attributes,
                  "SetProfileFluid: no attribute " << a << ".");
      profile_markers_[k][a - 1] = 1;
    }
  }
}

// A region with a degree above zero or with breaks, given by an ordinary
// profile, is the linear theory about the reference state: the
// stratified fluid at no change of its Bernoulli function. It is made a
// StratifiedProfile here, and is from then on as one the caller gives.
void LinearQuasiStaticReferentialSelfGravitatingProblem::
    MakeStratifiedRegions() {
  const int regions = static_cast<int>(profile_fluids_.size());
  profile_stratified_.clear();
  profile_stratified_.resize(regions);
  Mesh* ball = fes_zeta_->GetMesh();
  for (int r = 0; r < regions; r++) {
    ProfileRegion& region = profile_fluids_[r];
    MFEM_VERIFY(region.degree >= 0,
                "SetProfileFluid: a region's degree is not negative.");
    if (!region.Stratified() ||
        dynamic_cast<const StratifiedProfile*>(region.profile)) {
      continue;
    }
    // The labels: the levels of the background potential in the region,
    // at its nodes and at the points of a rule, with a margin. (The
    // forms have rules of their own when none is given to the problem,
    // and every point of each must have its level among the labels.)
    real_t lo = std::numeric_limits<real_t>::infinity(), hi = -lo;
    Array<int> dofs;
    Vector values;
    for (int e = 0; e < ball->GetNE(); e++) {
      if (!profile_markers_[r][ball->GetAttribute(e) - 1]) {
        continue;
      }
      if (!applied_) {
        fes_zeta_->GetElementDofs(e, dofs);
        zeta0_->GetSubVector(dofs, values);
        lo = std::min(lo, values.Min());
        hi = std::max(hi, values.Max());
      }
      auto* T = ball->GetElementTransformation(e);
      const IntegrationRule& ir =
          gravity_rule_ ? *gravity_rule_
                        : IntRules.Get(T->GetGeometryType(),
                                       2 * fes_zeta_->GetMaxElementOrder() + 2);
      Diffeomorphism* image = ref_rheology_->EquilibriumMapping();
      Vector x;
      for (int q = 0; q < ir.GetNPoints(); q++) {
        real_t c = zeta0_->GetValue(*T, ir.IntPoint(q));
        if (applied_) {
          // The level is the geopotential's, at the point's place.
          MappedPosition(image->IsIdentity() ? nullptr : image, *T,
                         ir.IntPoint(q), x);
          c += applied_->Value(x);
        }
        lo = std::min(lo, c);
        hi = std::max(hi, c);
      }
    }
#ifdef MFEM_USE_MPI
    if (pfes_zeta_) {
      MPI_Allreduce(MPI_IN_PLACE, &lo, 1, MPITypeMap<real_t>::mpi_type,
                    MPI_MIN, pfes_zeta_->GetComm());
      MPI_Allreduce(MPI_IN_PLACE, &hi, 1, MPITypeMap<real_t>::mpi_type,
                    MPI_MAX, pfes_zeta_->GetComm());
    }
#endif
    MFEM_VERIFY(hi > lo, "SetProfileFluid: region " << r << " is empty.");
    const real_t margin = 0.02 * (hi - lo);
    profile_stratified_[r] =
        MakeStratifiedRegion(region, lo - margin, hi + margin, r);
    region.profile = profile_stratified_[r].profile.get();
  }
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::SetProfileFluidState(
    const Vector& shifts) {
  MFEM_VERIFY(!profile_enabled_,
              "SetProfileFluidState: before SetProfileFluid().");
  profile_shifts_ = shifts;
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::
    SetProfileFluidBorderLoad(const Vector& load) {
  profile_border_load_ = load;
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::MakeProfileStates() {
  // The state the fluid's forms read: the shift of each region's level
  // and the configuration, when the problem is not at the reference.
  const int regions = static_cast<int>(profile_fluids_.size());
  if (profile_shifts_.Size() == 0) {
    profile_shifts_.SetSize(regions);
    profile_shifts_ = 0.0;
  }
  MFEM_VERIFY(profile_shifts_.Size() == regions,
              "SetProfileFluidState: one shift for each region.");
  Diffeomorphism* map = ref_rheology_->EquilibriumMapping();
  profile_states_c_.clear();
  for (int k = 0; k < regions; k++) {
    ProfileFluidState state;
    state.profile = profile_fluids_[k].profile;
    state.potential = zeta0_buffer_.get();
    state.gamma = &profile_shifts_[k];
    state.map = map->IsIdentity() ? nullptr : map;
    state.attributes = &profile_markers_[k];
    state.applied = applied_;
    profile_states_c_.push_back(state);
  }
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::SetProfileFluid(
    FiniteElementSpace& fes_complement, const SparseMatrix& E,
    std::vector<ProfileRegion> fluids) {
  MFEM_VERIFY(!profile_enabled_ && !ext_set_,
              "SetProfileFluid: once, and in place of "
              "SetPrescribedVacuumExtension().");
  profile_fluids_ = std::move(fluids);
  MakeProfileMarkers();
  MakeStratifiedRegions();
  SetPrescribedVacuumExtension(fes_complement, E);
  SetupProfileFluid();
}

#ifdef MFEM_USE_MPI
void LinearQuasiStaticReferentialSelfGravitatingProblem::SetProfileFluid(
    ParFiniteElementSpace& fes_complement, const HypreParMatrix& E,
    std::vector<ProfileRegion> fluids) {
  MFEM_VERIFY(!profile_enabled_ && !ext_set_,
              "SetProfileFluid: once, and in place of "
              "SetPrescribedVacuumExtension().");
  profile_fluids_ = std::move(fluids);
  MakeProfileMarkers();
  MakeStratifiedRegions();
  SetPrescribedVacuumExtension(fes_complement, E);
  SetupProfileFluid();
}
#endif

void LinearQuasiStaticReferentialSelfGravitatingProblem::SetupProfileFluid() {
  MFEM_VERIFY(fluids_.empty() && !glue_set_ && !sea_enabled_ && !rot_enabled_,
              "SetProfileFluid: not with a FluidRegion, the water load or "
              "rotation.");
  MFEM_VERIFY(tidal_coefs_.empty(),
              "SetProfileFluid: not with SetTidalLoad (the potential's load "
              "on the fluid, through its level, is not assembled: the load "
              "would be on the solid alone).");
  const int regions = static_cast<int>(profile_fluids_.size());
  MFEM_VERIFY(regions > 0, "SetProfileFluid: no regions.");
  Diffeomorphism* mapping = ref_rheology_->EquilibriumMapping();
  // A region whose profile is a StratifiedProfile is a stratified fluid
  // at the state the profile holds: its border is made from the
  // profile's own derivatives in its coefficients, at whatever
  // configuration.
  auto stratified = [&](int k) {
    return dynamic_cast<const StratifiedProfile*>(profile_fluids_[k].profile);
  };
  for (int k = 0; k < regions; k++) {
    MFEM_VERIFY(!stratified(k) || profile_shifts_[k] == 0.0,
                "SetProfileFluid: region "
                    << k << " is a StratifiedProfile, which holds its own "
                    << "state: no shift of its levels.");
  }

  // The potential block's term, int rho^' eta eta' over the fluids'
  // elements of the ball.
  profile_states_ball_.clear();
  profile_dmass_.clear();
  profile_mass_form_ = detail::MakeBilinearForm(fes_zeta_);
  for (int k = 0; k < regions; k++) {
    ProfileFluidState state;
    state.profile = profile_fluids_[k].profile;
    state.potential = zeta0_.get();
    state.gamma = &profile_shifts_[k];
    state.map = mapping->IsIdentity() ? nullptr : mapping;
    state.attributes = &profile_markers_[k];
    state.applied = applied_;
    profile_states_ball_.push_back(state);
    profile_dmass_.push_back(std::make_unique<ProfileFluidCoefficient>(
        state, ProfileFluidCoefficient::Kind::MassDerivative));
    profile_mass_form_->AddDomainIntegrator(
        WithGravityRule(new MassIntegrator(*profile_dmass_.back())),
        profile_markers_[k]);
  }
  profile_mass_form_->Assemble();
  Array<int> empty;
  profile_mass_form_->FormSystemMatrix(empty, profile_M_);
  A_zeta_profile_ = std::make_unique<SumOperator>(
      A_zeta_, 1.0, profile_M_.Ptr(), 1.0, false, false);

  // Each region's border. A neutral region has one coefficient, the
  // shift of its levels; a stratified one those of the change of its
  // Bernoulli function, and is a StratifiedProfile (the caller's, at a
  // state, or the one made of the region at the reference in
  // MakeStratifiedRegions()).
  FiniteElementSpace* complement = ext_buffer_fes_;
#ifdef MFEM_USE_MPI
  if (pext_buffer_fes_) {
    complement = pext_buffer_fes_;
  }
#endif
  profile_offsets_.SetSize(regions + 1);
  profile_offsets_[0] = 0;
  for (int r = 0; r < regions; r++) {
    profile_offsets_[r + 1] =
        profile_offsets_[r] + (stratified(r) ? stratified(r)->Size() : 1);
  }
  const int total = profile_offsets_[regions];
  // The coefficients of the constant one in each region's basis.
  profile_constant_.SetSize(total);
  profile_constant_ = 0.0;
  profile_col_u_.assign(total, Vector());
  profile_col_z_.assign(total, Vector());
  profile_Db_.SetSize(total);
  profile_Db_ = 0.0;

  Mesh* ball = fes_zeta_->GetMesh();
  const IntegrationRule* rule = gravity_rule_;
  for (int r = 0; r < regions; r++) {
    const PressureProfile* profile = profile_fluids_[r].profile;
    const int off = profile_offsets_[r], n = profile_offsets_[r + 1] - off;

    if (const StratifiedProfile* fluid = stratified(r)) {
      // K_u gamma_k = -int d_k Pi J tr H_V (folded), K_zeta gamma_k =
      // -int d_k d_c Pi J eta, K_gamma gamma = -int d_k d_l Pi J, with
      // the derivatives of the fluid's pressure in the coefficients of
      // the change of its Bernoulli function, at each point's level.
      Vector constant;
      fluid->Basis().Constant(constant);
      for (int k = 0; k < n; k++) {
        profile_constant_[off + k] = constant[k];
        StratifiedFluidStressCoefficient stress(dim_, profile_states_c_[r], k);
        // With an applied potential: + int d_k d_c Pi J grad psi . V.
        ProfileFluidAppliedForceCoefficient weight(
            dim_, profile_states_c_[r],
            ProfileFluidAppliedForceCoefficient::Kind::GammaLevel, k);
        auto on_complement = detail::MakeLinearForm(complement);
        on_complement->AddDomainIntegrator(
            new DomainLFDeformationGradientIntegrator(stress, rule));
        if (applied_) {
          auto* force = new VectorDomainLFIntegrator(weight);
          if (rule) {
            force->SetIntRule(rule);
          }
          on_complement->AddDomainIntegrator(force);
        }
        on_complement->Assemble();
        Vector on_true;
        ToTrueDofs(*complement, *on_complement, on_true);
        Vector& col_u = profile_col_u_[off + k];
        col_u.SetSize(fes_->GetTrueVSize());
#ifdef MFEM_USE_MPI
        if (pext_E_) {
          pext_E_->MultTranspose(on_true, col_u);
        } else
#endif
        {
          ext_E_->MultTranspose(on_true, col_u);
        }
        col_u.Neg();

        StratifiedFluidCoefficient in_level(
            profile_states_ball_[r],
            StratifiedFluidCoefficient::Kind::GammaLevel, k);
        auto on_ball = detail::MakeLinearForm(fes_zeta_);
        auto* integrator = new DomainLFIntegrator(in_level);
        if (rule) {
          integrator->SetIntRule(rule);
        }
        on_ball->AddDomainIntegrator(integrator, profile_markers_[r]);
        on_ball->Assemble();
        ToTrueDofs(*fes_zeta_, *on_ball, profile_col_z_[off + k]);
        profile_col_z_[off + k].Neg();
      }
      DenseMatrix block(n);
      block = 0.0;
      const ProfileFluidState& state = profile_states_ball_[r];
      for (int e = 0; e < ball->GetNE(); e++) {
        if (!profile_markers_[r][ball->GetAttribute(e) - 1]) {
          continue;
        }
        auto* T = ball->GetElementTransformation(e);
        const IntegrationRule& ir =
            rule ? *rule
                 : IntRules.Get(T->GetGeometryType(),
                                2 * fes_zeta_->GetMaxElementOrder() + 2);
        for (int q = 0; q < ir.GetNPoints(); q++) {
          const IntegrationPoint& ip = ir.IntPoint(q);
          T->SetIntPoint(&ip);
          const real_t w = ip.weight * T->Weight();
          const real_t c = state.Potential(*T, ip);
          const real_t J = state.map ? state.map->Jacobian(*T, ip) : 1.0;
          block.Add(-w * J, fluid->At(c).d_gamma_gamma);
        }
      }
#ifdef MFEM_USE_MPI
      if (pfes_zeta_) {
        MPI_Allreduce(MPI_IN_PLACE, block.Data(), n * n,
                      MPITypeMap<real_t>::mpi_type, MPI_SUM,
                      pfes_zeta_->GetComm());
      }
#endif
      for (int k = 0; k < n; k++) {
        for (int l = 0; l < n; l++) {
          profile_Db_(off + k, off + l) = block(k, l);
        }
      }
      continue;
    }
    profile_constant_[off] = 1.0;
    MFEM_VERIFY(n == 1, "SetProfileFluid: a region that is not a "
                        "StratifiedProfile has one coefficient.");
    {
      // A neutral region, at whatever state: the forms of fluid_forms.hpp
      // with the shift and the configuration. K_u gamma = -int rho^ J
      // tr H_V (folded), K_zeta gamma = -int rho^' J eta, K_gamma gamma =
      // int rho^' J.
      ProfileFluidStressCoefficient density_stress(
          dim_, profile_states_c_[r],
          ProfileFluidStressCoefficient::Kind::Density);
      // With an applied potential: + int rho^' J grad psi . V.
      ProfileFluidAppliedForceCoefficient weight(
          dim_, profile_states_c_[r],
          ProfileFluidAppliedForceCoefficient::Kind::MassDerivative);
      auto on_complement = detail::MakeLinearForm(complement);
      on_complement->AddDomainIntegrator(
          new DomainLFDeformationGradientIntegrator(density_stress, rule));
      if (applied_) {
        auto* force = new VectorDomainLFIntegrator(weight);
        if (rule) {
          force->SetIntRule(rule);
        }
        on_complement->AddDomainIntegrator(force);
      }
      on_complement->Assemble();
      Vector on_true;
      ToTrueDofs(*complement, *on_complement, on_true);
      Vector& col_u = profile_col_u_[off];
      col_u.SetSize(fes_->GetTrueVSize());
#ifdef MFEM_USE_MPI
      if (pext_E_) {
        pext_E_->MultTranspose(on_true, col_u);
      } else
#endif
      {
        ext_E_->MultTranspose(on_true, col_u);
      }
      col_u.Neg();

      ProfileFluidCoefficient dmass(
          profile_states_ball_[r],
          ProfileFluidCoefficient::Kind::MassDerivative);
      auto on_ball = detail::MakeLinearForm(fes_zeta_);
      auto* integrator = new DomainLFIntegrator(dmass);
      if (rule) {
        integrator->SetIntRule(rule);
      }
      on_ball->AddDomainIntegrator(integrator, profile_markers_[r]);
      on_ball->Assemble();
      ToTrueDofs(*fes_zeta_, *on_ball, profile_col_z_[off]);
      profile_col_z_[off].Neg();

      real_t block = 0.0;
      for (int e = 0; e < ball->GetNE(); e++) {
        if (!profile_markers_[r][ball->GetAttribute(e) - 1]) {
          continue;
        }
        auto* T = ball->GetElementTransformation(e);
        const IntegrationRule& ir =
            rule ? *rule
                 : IntRules.Get(T->GetGeometryType(),
                                2 * fes_zeta_->GetMaxElementOrder() + 2);
        for (int q = 0; q < ir.GetNPoints(); q++) {
          const IntegrationPoint& ip = ir.IntPoint(q);
          T->SetIntPoint(&ip);
          const real_t w = ip.weight * T->Weight();
          block += w * dmass.Eval(*T, ip);
        }
      }
#ifdef MFEM_USE_MPI
      if (pfes_zeta_) {
        MPI_Allreduce(MPI_IN_PLACE, &block, 1, MPITypeMap<real_t>::mpi_type,
                      MPI_SUM, pfes_zeta_->GetComm());
      }
#endif
      profile_Db_(off, off) = block;
    }
  }
  profile_gamma_.SetSize(total);
  profile_gamma_ = 0.0;
  profile_enabled_ = true;
  MarkOperatorDirty();
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::AssembleExtensionGravity() {
  if (!ext_set_) {
    return;
  }
  auto& map = *ref_rheology_->EquilibriumMapping();
#ifdef MFEM_USE_MPI
  if (pext_E_) {
    if (pext_Gv_local_) {
      return;
    }
    // G_V as the rank's own matrix between the buffer space's
    // prolongation and its transpose.
    ParBilinearForm g_form(pext_buffer_fes_);
    g_form.AddDomainIntegrator(
        WithGravityRule(new ReferentialGravityIntegrator(
            map, *grad_zeta0_buffer_, 1.0 / (2.0 * four_pi_G_))));
    for (const auto& state : profile_states_c_) {
      g_form.AddDomainIntegrator(
          WithGravityRule(new ProfileFluidGeometricIntegrator(state)));
    }
    g_form.Assemble();
    g_form.Finalize();
    pext_Gv_local_.reset(g_form.LoseMat());
    const auto* P_buffer = pext_buffer_fes_->GetProlongationMatrix();
    pext_Gv_op_ = std::make_unique<RAPOperator>(*P_buffer, *pext_Gv_local_,
                                                *P_buffer);
    return;
  }
#endif
  if (ext_Gv_) {
    return;
  }
  BilinearForm g_form(ext_buffer_fes_);
  g_form.AddDomainIntegrator(WithGravityRule(new ReferentialGravityIntegrator(
      map, *grad_zeta0_buffer_, 1.0 / (2.0 * four_pi_G_))));
  // The profile fluids' geometric stiffness, the pressure's second
  // variation of the volume, over their elements.
  for (const auto& state : profile_states_c_) {
    g_form.AddDomainIntegrator(
        WithGravityRule(new ProfileFluidGeometricIntegrator(state)));
  }
  g_form.Assemble();
  g_form.Finalize();
  ext_Gv_ = std::make_unique<SparseMatrix>(g_form.SpMat());
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::AssembleExtensionFold() {
  if (!ext_set_) {
    return;
  }
  AssembleExtensionGravity();
#ifdef MFEM_USE_MPI
  if (pext_E_) {
    auto* buffer = pext_buffer_fes_;
    if (!pext_EtGE_) {
      HypreParMatrix local(buffer->GetComm(), buffer->GlobalVSize(),
                           buffer->GetDofOffsets(), pext_Gv_local_.get());
      std::unique_ptr<HypreParMatrix> Gv(
          mfem::RAP(&local, buffer->Dof_TrueDof_Matrix()));
      pext_EtGE_.reset(mfem::RAP(Gv.get(), pext_E_.get()));
    }
    if (!pext_C_total_) {
      HypreParMatrix local(buffer->GetComm(), buffer->GlobalVSize(),
                           pfes_zeta_->GlobalVSize(), buffer->GetDofOffsets(),
                           pfes_zeta_->GetDofOffsets(), pext_Cv_local_.get());
      std::unique_ptr<HypreParMatrix> Cv(
          mfem::RAP(buffer->Dof_TrueDof_Matrix(), &local,
                    pfes_zeta_->Dof_TrueDof_Matrix()));
      std::unique_ptr<HypreParMatrix> Et(pext_E_->Transpose());
      std::unique_ptr<HypreParMatrix> EtCv(ParMult(Et.get(), Cv.get()));
      pext_C_total_.reset(ParAdd(C_.As<HypreParMatrix>(), EtCv.get()));
      pext_Ct_total_.reset(pext_C_total_->Transpose());
      C_op_ = pext_C_total_.get();
      Ct_op_ = pext_Ct_total_.get();
    }
    return;
  }
#endif
  std::unique_ptr<SparseMatrix> Et(Transpose(*ext_E_));
  if (!ext_EtGE_) {
    std::unique_ptr<SparseMatrix> GE(mfem::Mult(*ext_Gv_, *ext_E_));
    ext_EtGE_.reset(mfem::Mult(*Et, *GE));
  }
  if (!ext_C_total_) {
    std::unique_ptr<SparseMatrix> EtCv(mfem::Mult(*Et, *ext_Cv_));
    ext_C_total_.reset(Add(*C_.As<SparseMatrix>(), *EtCv));
    ext_Ct_total_.reset(Transpose(*ext_C_total_));
    C_op_ = ext_C_total_.get();
    Ct_op_ = ext_Ct_total_.get();
  }
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::
    SetEulerianPotentialPreconditioner(bool on) {
  eulerian_prec_ = on;
  MarkOperatorDirty();
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::SetPreconditionerOnFold(
    bool on) {
  prec_on_fold_ = on;
  prec_stale_ = true;
  MarkOperatorDirty();
}

const Operator&
LinearQuasiStaticReferentialSelfGravitatingProblem::PotentialChangeOfVariables() {
  auto& map = *ref_rheology_->EquilibriumMapping();
#ifdef MFEM_USE_MPI
  if (pfes_) {
    if (pcov_G_) {
      return *pcov_G_;
    }
    if (ball_wide_) {
      GradientGridFunctionCoefficient grad0(zeta0_.get());
      SpatialGradientCoefficient gx(map, grad0);
      pcov_G_ = NewNodalDotMatrix(*pfes_, *pfes_zeta_, gx);
      return *pcov_G_;
    }
    auto* shadow_p = static_cast<ParFiniteElementSpace*>(shadow_zeta_.get());
    SpatialGradientCoefficient gx(map, *grad_zeta0_shadow_);
    auto dot = NewNodalDotMatrix(*pfes_, *shadow_p, gx);
    auto Pi = injection_->NewTrueDofMatrix();
    pcov_G_.reset(ParMult(Pi.get(), dot.get()));
    // The buffer's and an eliminated fluid's rows, off the nodes they
    // share with the body, which take the body's.
    Vector ones(Pi->Width()), off_body(Pi->Height());
    ones = 1.0;
    Pi->Mult(ones, off_body);
    for (int i = 0; i < off_body.Size(); i++) {
      off_body[i] = off_body[i] != 0.0 ? 0.0 : 1.0;
    }
    for (const HypreParMatrix* part : {pcov_G_buffer_.get(), pglue_S_.get()}) {
      if (part) {
        HypreParMatrix rows(*part);
        rows.ScaleRows(off_body);
        pcov_G_.reset(ParAdd(pcov_G_.get(), &rows));
      }
    }
    return *pcov_G_;
  }
#endif
  if (cov_G_) {
    return *cov_G_;
  }
  if (ball_wide_) {
    GradientGridFunctionCoefficient grad0(zeta0_.get());
    SpatialGradientCoefficient gx(map, grad0);
    cov_G_ = NewNodalDotMatrix(*fes_, *fes_zeta_, gx);
    return *cov_G_;
  }
  SpatialGradientCoefficient gx(map, *grad_zeta0_shadow_);
  auto dot = NewNodalDotMatrix(*fes_, *shadow_zeta_, gx);
  cov_G_ = injection_->RemapRows(*dot);
  Vector ones(shadow_zeta_->GetVSize()), on_body(fes_zeta_->GetVSize());
  ones = 1.0;
  injection_->Mult(ones, on_body);
  for (const SparseMatrix* part : {cov_G_buffer_.get(), glue_S_.get()}) {
    if (part) {
      SparseMatrix rows(*part);
      for (int i = 0; i < on_body.Size(); i++) {
        if (on_body[i] != 0.0) {
          rows.ScaleRow(i, 0.0);
        }
      }
      cov_G_.reset(Add(*cov_G_, rows));
    }
  }
  return *cov_G_;
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::SetupSolver(OperatorHandle& A) {
  MFEM_VERIFY(block_gmres_ || rheology_->SymmetricStiffness(),
              "LinearQuasiStaticReferentialSelfGravitatingProblem: MINRES "
              "(SetBlockGMRES(false)) is for a symmetric system, and the "
              "rheology's stiffness is not symmetric.");
  // A fluid region without the potential glue would silently drop the
  // fluid's response: refuse.
  MFEM_VERIFY(fluids_.empty() || glue_set_,
              "LinearQuasiStaticReferentialSelfGravitatingProblem: fluid "
              "regions need SetFluidPotentialGlue() before the first "
              "Solve().");
  // The solid-everywhere preconditioner mode
  // (SetGaugePreconditionerOnly): the preconditioner is built on the
  // handle passed in (A + eps_prec Q when gauged), while the Krylov
  // operator keeps the CLEAN displacement block — augmented by the
  // same extension fold where one is set.
  const bool prec_only = GaugePreconditionerOnly();
  Operator* A_uu = A.Ptr();
  // A_aug_ is rebuilt below; if the preconditioner is being REUSED it
  // still references the current one, which must stay alive until the
  // next preconditioner rebuild (cf. the base class's capture of the
  // unfolded matrix in AssembleOperator).
  const int setups_before = prec_setups_;
  // The fold of the vacuum extension enters the Krylov operator as the
  // product of its factors, E^T G_V E, where nothing asks for it as a
  // matrix: it is several times the displacement block in entries, and
  // its assembly several times the block's. A matrix is wanted by a
  // preconditioner built on the fold, by the solid-everywhere
  // preconditioner mode, and by the eliminated fluid's glue, which adds
  // to it.
  const bool fold_as_operator =
      ext_set_ && !prec_on_fold_ && !prec_only && !glue_set_ &&
      !ext_EtGE_
#ifdef MFEM_USE_MPI
      && !pext_EtGE_
#endif
      ;
  ext_fold_op_.reset();
  A_fold_op_.reset();
  if (fold_as_operator) {
    A_aug_.Clear();
    SetupDefaultPreconditioner(A);
    AssembleExtensionGravity();
#ifdef MFEM_USE_MPI
    if (pext_E_) {
      ext_fold_op_ =
          std::make_unique<RAPOperator>(*pext_E_, *pext_Gv_op_, *pext_E_);
    } else
#endif
    {
      ext_fold_op_ = std::make_unique<RAPOperator>(*ext_E_, *ext_Gv_, *ext_E_);
    }
    A_fold_op_ = std::make_unique<SumOperator>(A.Ptr(), 1.0,
                                               ext_fold_op_.get(), 1.0, false,
                                               false);
    A_uu = A_fold_op_.get();
  } else if (ext_set_) {
    AssembleExtensionFold();
  }
  if (!fold_as_operator &&
      (ext_EtGE_
#ifdef MFEM_USE_MPI
       || pext_EtGE_
#endif
       ) &&
      prec_ && !prec_stale_ && prec_reuse_ > 1.0 && !prec_A_aug_.Ptr() &&
      !PreconditionerMatricesSlotted() && A_aug_.Ptr()) {
    prec_A_aug_ = A_aug_;
    prec_A_aug_.SetOperatorOwner(A_aug_.OwnsOperator());
    A_aug_.SetOperatorOwner(false);
  }
  if (fold_as_operator) {
    // Set up above.
  } else
  if (ext_EtGE_) {
    A_aug_.Clear();
    A_aug_.Reset(Add(*A.As<SparseMatrix>(), *ext_EtGE_), true);
    A_uu = A_aug_.Ptr();
    SetupDefaultPreconditioner(prec_on_fold_ ? A_aug_ : A);
    if (prec_only) {
      A_aug_clean_.Clear();
      A_aug_clean_.Reset(Add(*A_.As<SparseMatrix>(), *ext_EtGE_), true);
      A_uu = A_aug_clean_.Ptr();
    }
#ifdef MFEM_USE_MPI
  } else if (pext_EtGE_) {
    A_aug_.Clear();
    A_aug_.Reset(ParAdd(A.As<HypreParMatrix>(), pext_EtGE_.get()), true);
    A_uu = A_aug_.Ptr();
    SetupDefaultPreconditioner(prec_on_fold_ ? A_aug_ : A);
    if (prec_only) {
      A_aug_clean_.Clear();
      A_aug_clean_.Reset(ParAdd(A_.As<HypreParMatrix>(), pext_EtGE_.get()),
                         true);
      A_uu = A_aug_clean_.Ptr();
    }
#endif
  } else {
    SetupDefaultPreconditioner(A);
    if (prec_only) {
      A_uu = A_.Ptr();
    }
  }
  if (prec_setups_ != setups_before) {
    // A fresh preconditioner sits on the current A_aug_: the captured
    // predecessor can go.
    prec_A_aug_.Clear();
  }

  block_op_ = std::make_unique<BlockOperator>(offsets_);
  block_op_->SetBlock(0, 0, A_uu);
  const Operator* coupling = C_op_;
  const Operator* coupling_t = Ct_op_;
  if (sea_enabled_ && sea_C_.Ptr()) {
    // The water under an applied potential couples the surface's
    // displacement to the potential.
    sea_C_total_ = std::make_unique<SumOperator>(C_op_, 1.0, sea_C_.Ptr(),
                                                 1.0, false, false);
    sea_Ct_total_ = std::make_unique<SumOperator>(Ct_op_, 1.0, sea_Ct_.get(),
                                                  1.0, false, false);
    coupling = sea_C_total_.get();
    coupling_t = sea_Ct_total_.get();
  }
  block_op_->SetBlock(0, 1, const_cast<Operator*>(coupling));
  block_op_->SetBlock(1, 0, const_cast<Operator*>(coupling_t));
  // With the water load the zeta block carries the (negative) surface
  // mass; the preconditioner stays on the base block (the water term is
  // a small boundary perturbation).
  block_op_->SetBlock(1, 1,
                      sea_enabled_ ? static_cast<Operator*>(A_zeta_sea_.get())
                      : glue_set_  ? static_cast<Operator*>(A_zeta_glue_.get())
                      : profile_enabled_
                          ? static_cast<Operator*>(A_zeta_profile_.get())
                          : const_cast<Operator*>(A_zeta_));

  block_prec_ = std::make_unique<BlockDiagonalPreconditioner>(offsets_);
  block_prec_->SetDiagonalBlock(0, prec_.get());
  block_prec_->SetDiagonalBlock(1, prec_zeta_.get());

#ifdef MFEM_USE_MPI
  if (pfes_) {
    minres_ = MakeBlockKrylov();
  } else
#endif
  {
    minres_ = MakeBlockKrylov();
  }
  if (block_projector_pairs_) {
    // The pairs are of the operator before: back to the displacements
    // alone, until the next solve makes this operator's.
    ResetBlockProjector(false);
  }
  projected_op_ =
      std::make_unique<ProjectedOperator>(*block_op_, *projector_block_);
  minres_->SetOperator(*projected_op_);
  projected_prec_ = std::make_unique<ProjectedSolver>(*projector_block_);
  cov_prec_.reset();
  Solver* inner = block_prec_.get();
  if (eulerian_prec_) {
    cov_prec_ = std::make_unique<PotentialChangeOfVariablesSolver>(
        PotentialChangeOfVariables(), *block_prec_, offsets_);
    inner = cov_prec_.get();
  }
  // The soft modes' coarse correction, on what there is.
  BuildSoftModeCorrection(*inner);
  projected_prec_->SetSolver(soft_prec_ ? *soft_prec_ : *inner);
  minres_->SetPreconditioner(*projected_prec_);
  minres_->SetRelTol(rel_tol_);
  minres_->SetAbsTol(0.0);
  minres_->SetMaxIter(10000);
  minres_->SetPrintLevel(print_level_);
  minres_->iterative_mode = true;

  projected_ = std::make_unique<ProjectedSolver>(*projector_block_);
  projected_->SetSolver(*minres_);
  projected_->iterative_mode = true;
  if (tisserand_gauge_) {
    // The Tisserand representative: the mapped-rotation basis with the
    // rho-weighted mass metric pins int rho~ phi_e x u = 0 (and the
    // momentum partner); the zeta partners have zero M-norm and keep
    // the Euclidean gauge, as SetGauge prescribes. On a model with
    // fluid regions the whole-body condition is relabelling-gauge-
    // dependent (a fluid core's rigid swirls are FRLs carrying
    // momentum), so the metric restricts to the SOLID attributes — the
    // mantle Tisserand frame of Earth-rotation theory; the omega-row
    // integrals stay whole-body, being exactly FRL-invariant.
    // Assembled here, after all fluid configuration.
    if (HasGaugedFluid() || HasMaxwellFluid()) {
      const Array<int>& fm = fluid_op_.Marker();
      rot_gauge_marker_.SetSize(fm.Size());
      for (int i = 0; i < fm.Size(); i++) {
        rot_gauge_marker_[i] = fm[i] ? 0 : 1;
      }
      rot_gauge_rho_ = std::make_unique<RestrictedCoefficient>(
          *rho_, rot_gauge_marker_);
      rot_gauge_form_ = AssembleMassOperator(rot_gauge_rho_.get(),
                                             rot_gauge_M_);
    } else {
      rot_gauge_form_ = AssembleMassOperator(rho_, rot_gauge_M_);
    }
    rot_gauge_block_ = std::make_unique<BlockOperator>(offsets_);
    rot_gauge_block_->SetBlock(0, 0, rot_gauge_M_.Ptr());
    projected_->SetGauge(rot_gauge_block_.get());
  }

  if (!X_block_ || X_block_->Size() != offsets_.Last()) {
    X_block_ = std::make_unique<BlockVector>(offsets_);
    *X_block_ = 0.0;
  }
  B_block_ = std::make_unique<BlockVector>(offsets_);
}

namespace {

// K - B D^{-1} B^T on the two blocks' true dofs: the operator with a
// border eliminated, B's columns given by their two parts.
class CondensedBorderOperator : public Operator {
 public:
  CondensedBorderOperator(const Operator& K, int size_u,
                          const std::vector<Vector>& cols_u,
                          const std::vector<Vector>& cols_z,
                          const DenseMatrix& D_inverse,
                          std::function<real_t(const Vector&, const Vector&)> dot)
      : Operator(K.Height()),
        K_(K),
        size_u_(size_u),
        cols_u_(cols_u),
        cols_z_(cols_z),
        D_inverse_(D_inverse),
        dot_(std::move(dot)) {}

  void Mult(const Vector& x, Vector& y) const override {
    K_.Mult(x, y);
    const int n = static_cast<int>(cols_u_.size());
    Vector& xx = const_cast<Vector&>(x);
    const Vector x_u(xx.GetData(), size_u_);
    const Vector x_z(xx.GetData() + size_u_, x.Size() - size_u_);
    Vector y_u(y.GetData(), size_u_);
    Vector y_z(y.GetData() + size_u_, y.Size() - size_u_);
    Vector t(n), s(n);
    for (int k = 0; k < n; k++) {
      t[k] = dot_(cols_u_[k], x_u) + dot_(cols_z_[k], x_z);
    }
    D_inverse_.Mult(t, s);
    for (int k = 0; k < n; k++) {
      y_u.Add(-s[k], cols_u_[k]);
      y_z.Add(-s[k], cols_z_[k]);
    }
  }

 private:
  const Operator& K_;
  int size_u_;
  const std::vector<Vector>& cols_u_;
  const std::vector<Vector>& cols_z_;
  const DenseMatrix& D_inverse_;
  std::function<real_t(const Vector&, const Vector&)> dot_;
};

// The inverse of a small matrix by Gauss-Jordan elimination with full
// pivoting; false where a pivot is below 1e-12 of the largest (no
// inverse to rounding).
bool InvertSmall(const DenseMatrix& A, DenseMatrix& inverse) {
  const int n = A.Height();
  DenseMatrix M(A);
  inverse.SetSize(n);
  inverse = 0.0;
  for (int i = 0; i < n; i++) {
    inverse(i, i) = 1.0;
  }
  std::vector<int> column_of(n);
  std::vector<bool> row_used(n, false), column_used(n, false);
  real_t largest = 0.0;
  for (int step = 0; step < n; step++) {
    int pr = -1, pc = -1;
    real_t pivot = 0.0;
    for (int i = 0; i < n; i++) {
      for (int j = 0; j < n; j++) {
        if (!row_used[i] && !column_used[j] && std::abs(M(i, j)) > pivot) {
          pivot = std::abs(M(i, j));
          pr = i;
          pc = j;
        }
      }
    }
    largest = std::max(largest, pivot);
    if (pr < 0 || pivot <= 1e-12 * largest) {
      return false;
    }
    row_used[pr] = true;
    column_used[pc] = true;
    column_of[pr] = pc;
    const real_t scale = 1.0 / M(pr, pc);
    for (int j = 0; j < n; j++) {
      M(pr, j) *= scale;
      inverse(pr, j) *= scale;
    }
    for (int i = 0; i < n; i++) {
      if (i == pr) {
        continue;
      }
      const real_t factor = M(i, pc);
      for (int j = 0; j < n; j++) {
        M(i, j) -= factor * M(pr, j);
        inverse(i, j) -= factor * inverse(pr, j);
      }
    }
  }
  // Row pr of the reduced system gives the unknown column_of[pr].
  DenseMatrix ordered(n);
  for (int i = 0; i < n; i++) {
    for (int j = 0; j < n; j++) {
      ordered(column_of[i], j) = inverse(i, j);
    }
  }
  inverse = ordered;
  return true;
}

}  // namespace

void LinearQuasiStaticReferentialSelfGravitatingProblem::EliminatedBorders(
    std::vector<Vector>& cols_u, std::vector<Vector>& cols_z, DenseMatrix& D,
    Vector& r, Vector& no_u) {
  const int nf = profile_enabled_ ? profile_Db_.Height() : 0;
  const int nq = !spin_enabled_ ? 0 : spin_free_centre_ ? 6 : 3;
  const int ns = sea_enabled_ ? 1 : 0;  // the water's, last
  const int np = nf + nq + ns;
  if (spin_enabled_) {
    BuildSpinBorder();
  }
  cols_u.assign(np, Vector());
  cols_z.assign(np, Vector());
  D.SetSize(np);
  D = 0.0;
  r.SetSize(np);
  r = 0.0;
  if (sea_enabled_) {
    // The water's column has no part in the displacement, but with an
    // applied potential.
    no_u.SetSize(fes_->GetTrueVSize());
    no_u = 0.0;
    Vector& water_u = sea_cu_.Size() > 0 ? sea_cu_ : no_u;
    cols_u[nf + nq].MakeRef(water_u, 0, water_u.Size());
    cols_z[nf + nq].MakeRef(sea_czeta_, 0, sea_czeta_.Size());
    D(nf + nq, nf + nq) = -sea_m_;
    r[nf + nq] = sea_load_set_ ? sea_load_ : sea_Sd_;
    for (int k = 0; k < nq; k++) {
      D(nf + nq, nf + k) = D(nf + k, nf + nq) = sea_spin_cross_(k);
    }
  }
  for (int k = 0; k < nf; k++) {
    cols_u[k].MakeRef(profile_col_u_[k], 0, profile_col_u_[k].Size());
    cols_z[k].MakeRef(profile_col_z_[k], 0, profile_col_z_[k].Size());
    for (int l = 0; l < nf; l++) {
      D(k, l) = profile_Db_(k, l);
    }
  }
  if (nf > 0 && profile_border_load_.Size() > 0) {
    MFEM_VERIFY(profile_border_load_.Size() == nf,
                "SetProfileFluidBorderLoad: one for each coefficient.");
    for (int k = 0; k < nf; k++) {
      r[k] = profile_border_load_[k];
    }
  }
  for (int k = 0; k < nq; k++) {
    cols_u[nf + k].MakeRef(spin_col_u_[k], 0, spin_col_u_[k].Size());
    cols_z[nf + k].MakeRef(spin_col_z_[k], 0, spin_col_z_[k].Size());
    r[nf + k] = spin_load_.Size() == nq ? spin_load_[k] : spin_r_[k];
    for (int l = 0; l < nq; l++) {
      D(nf + k, nf + l) = spin_D_(k, l);
    }
    for (int i = 0; i < nf; i++) {
      D(nf + k, i) = D(i, nf + k) = spin_cross_(k, i);
    }
  }
}

bool LinearQuasiStaticReferentialSelfGravitatingProblem::
    SolveCondensedProfileBorder(const Vector& B, Vector& X, bool& done) {
  // The borders that are eliminated here: the profile fluids' and, with
  // the rate of rotation an unknown, the rate's (and the centre's), with
  // their block against the fluids'.
  const int nf = profile_enabled_ ? profile_Db_.Height() : 0;
  const int nq = !spin_enabled_ ? 0 : spin_free_centre_ ? 6 : 3;
  const int np = nf + nq + (sea_enabled_ ? 1 : 0);  // the water's, last
  std::vector<Vector> cols_u, cols_z;
  DenseMatrix D;
  Vector r, s(np), no_u;
  EliminatedBorders(cols_u, cols_z, D, r, no_u);
  // The borders' block and its inverse, where it has one to rounding.
  DenseMatrix D_inverse;
  done = InvertSmall(D, D_inverse);
  if (!done) {
    return false;
  }
  D_inverse.Mult(r, s);

  // b - B D^{-1} r. (In two dimensions the potential's part is balanced
  // by it: the right-hand side was made compatible with the border's
  // data, and the constant is null for the condensed operator.)
  B_block_->GetBlock(0) = B;
  B_block_->GetBlock(1) = B_zeta_;
  for (int k = 0; k < np; k++) {
    B_block_->GetBlock(0).Add(-s[k], cols_u[k]);
    B_block_->GetBlock(1).Add(-s[k], cols_z[k]);
  }

  CondensedBorderOperator condensed(
      *block_op_, offsets_[1], cols_u, cols_z, D_inverse,
      [this](const Vector& a, const Vector& b) { return Dot(a, b); });
  ProjectedOperator projected_operator(condensed, *projector_block_);
  auto krylov = MakeBlockKrylov();
  krylov->SetOperator(projected_operator);
  krylov->SetPreconditioner(*projected_prec_);
  krylov->SetRelTol(rel_tol_);
  krylov->SetAbsTol(0.0);
  krylov->SetMaxIter(10000);
  krylov->SetPrintLevel(print_level_);
  krylov->iterative_mode = true;
  ProjectedSolver projected(*projector_block_);
  projected.SetSolver(*krylov);
  projected.iterative_mode = true;
  if (block_projector_pairs_) {
    // The representative without a rigid displacement, by pairs.
    projected.SetGauge(disp_gauge_block_.get());
  }

  bool ok = true;
  if (!SetBlockKrylovTolerance(*krylov, *projected_prec_, *B_block_)) {
    X = 0.0;
    Zeta_true_ = 0.0;
    *X_block_ = 0.0;
    ok = WarmStartZeroLoad();
  } else {
    projected.Mult(*B_block_, *X_block_);
    ok = krylov->GetConverged();
    outer_its_ = krylov->GetNumIterations();
    NoteIterations(outer_its_);
    X = X_block_->GetBlock(0);
    if (!block_projector_pairs_) {
      projector_u_->Project(X);
    }
    Zeta_true_ = X_block_->GetBlock(1);
  }
  // y = D^{-1} (r - B^T x).
  Vector t(np), y(np);
  for (int k = 0; k < np; k++) {
    t[k] = r[k] - Dot(cols_u[k], X) - Dot(cols_z[k], Zeta_true_);
  }
  D_inverse.Mult(t, y);
  profile_gamma_.SetSize(nf);
  for (int k = 0; k < nf; k++) {
    profile_gamma_[k] = y[k];
  }
  for (int k = 0; k < nq; k++) {
    (k < 3 ? spin_omega_[k] : spin_centre_[k - 3]) = y[nf + k];
  }
  phi_g_ = sea_enabled_ ? y[nf + nq] : 0.0;
  DistributePotential(Zeta_true_);
  return ok;
}

bool LinearQuasiStaticReferentialSelfGravitatingProblem::SolveLinearSystem(const Vector& B,
                                                            Vector& X) {
  EnsureRigidPairs();
  if (!sea_enabled_ && !rot_enabled_ && !level_enabled_ &&
      !profile_enabled_ && !spin_enabled_) {
    return SolveUnbordered(B, X);
  }
  if (profile_condense_ && (profile_enabled_ || spin_enabled_) &&
      !rot_enabled_ && !level_enabled_ && !tisserand_gauge_) {
    bool done = false;
    const bool ok = SolveCondensedProfileBorder(B, X, done);
    if (done) {
      return ok;
    }
  }
  // The bordered solve, referential form (quasi_static_models.tex, the
  // referential sea-level subsection): the Phi_g column (0, c_zeta) —
  // the zeta-zeta collapse leaves no u component — and the omega
  // columns (t_k, -c^psi_k) with t_k the centrifugal volume loads;
  // dense block [[-m, m^psi], [m^psi, D - Pw]]; eliminated by the
  // shared engine with its version-keyed column cache.
  const int ns = sea_enabled_ ? 1 : 0;
  const int nw = rot_enabled_ ? static_cast<int>(rot_psi_.size()) : 0;
  const int nb0 = ns + nw;
  int nl = 0;
  for (const auto& L : level_) {
    nl += L.size;
  }
  const int np = profile_enabled_ ? profile_Db_.Height() : 0;
  const int nsp = !spin_enabled_ ? 0 : spin_free_centre_ ? 6 : 3;
  const int nb = nb0 + nl + np + nsp;
  if (spin_enabled_) {
    BuildSpinBorder();
  }
  bool ok = SolveUnbordered(B, X);
  if (!border_elim_) {
    border_elim_ = std::make_unique<BorderedElimination>(
        2,
        // zwork persists across calls: it holds the saved B_zeta_ during
        // a column solve, and its stale buffer is reused as the next
        // call's scratch.
        [this, zwork = Vector()](const BorderedElimination::State& rhs,
                                 BorderedElimination::State& xs) mutable {
          B_zeta_.Swap(zwork);
          B_zeta_ = rhs[1];
          // The columns are NOT given the compatibility gauge of two
          // dimensions (MakeCompatible), which the right-hand side has.
          // The only borders there are the level border and the profile
          // fluids'. With either, the potential's constant is not null
          // for the unbordered operator, whose fluid terms see the
          // potential's value; what is null is the constant in the
          // potential together with the border's own (the level's
          // values, or every region's shift), a vector of the bordered
          // system. The gauge would take from each column a uniform flux
          // through the outer circle in proportion to the border's
          // unknown, which is in no equation. With it (as the mixed
          // class has it, where the fluid's density changes by a
          // divergence and the constant is null) the response of a disc
          // to a uniform load was 13 per cent off an independent radial
          // calculation at the surface and 19 at the core's wall,
          // whatever the mesh, for both borders; without it 2e-5 and
          // 1e-6 for the profile fluid, 4e-5 and 2e-4 for the level
          // border.
          xs[0].SetSize(rhs[0].Size());
          xs[0] = 0.0;
          const bool converged = SolveUnbordered(rhs[0], xs[0]);
          xs[1] = Zeta_true_;
          B_zeta_.Swap(zwork);
          return converged;
        },
        [this](const Vector& a, const Vector& b) { return Dot(a, b); });
  }
  Vector zero_u(X.Size());
  zero_u = 0.0;
  Vector zero_z(fes_zeta_->GetTrueVSize());
  zero_z = 0.0;
  std::vector<BorderedElimination::State> columns(nb);
  if (sea_enabled_) {
    columns[0] = {sea_cu_.Size() > 0 ? sea_cu_ : zero_u, sea_czeta_};
  }
  for (int k = 0; k < nw; k++) {
    Vector cz(zero_z);
    if (sea_enabled_) {
      cz -= rot_cpsi_zeta_[k];
    }
    columns[ns + k] = {rot_tcol_[k], cz};
  }
  DenseMatrix Db(nb);
  Db = 0.0;
  Vector r(nb);
  r = 0.0;
  if (sea_enabled_) {
    Db(0, 0) = -sea_m_;
    r[0] = sea_load_set_ ? sea_load_ : sea_Sd_;
  }
  for (int k = 0; k < nw; k++) {
    r[ns + k] = rot_r_[k];
    for (int j = 0; j < nw; j++) {
      Db(ns + k, ns + j) = rot_D_(k, j);
      if (sea_enabled_) {
        Db(ns + k, ns + j) -= rot_Pw_(k, j);
      }
    }
    if (sea_enabled_) {
      Db(0, ns + k) = Db(ns + k, 0) = rot_mpsi_[k];
    }
  }
  // The level borders: the glue-conjugated nu columns, the wall
  // columns, and the dense blocks; the border rows carry no data.
  if (level_enabled_) {
    Vector zero_u2(X.Size());
    zero_u2 = 0.0;
    Vector zero_z2(fes_zeta_->GetTrueVSize());
    zero_z2 = 0.0;
    int off = nb0;
    for (const auto& L : level_) {
      for (int j = 0; j < L.size; j++) {
        columns[off + j] = {zero_u2, zero_z2};
      }
      for (int k = 0; k <= L.n; k++) {
        columns[off + L.onu + k] = {L.nu_u[k], L.nu_phi[k]};
      }
      for (size_t w = 0; w < L.wall_u.size(); w++) {
        columns[off + L.ol + static_cast<int>(w)] = {L.wall_u[w], zero_z2};
      }
      for (int i = 0; i < L.size; i++) {
        for (int j = 0; j < L.size; j++) {
          Db(off + i, off + j) = L.Db(i, j);
        }
      }
      off += L.size;
    }
  }

  // The profile fluids: for each coefficient of each region's gamma the
  // column (K_u gamma, K_zeta gamma), and the block K_gamma gamma; the
  // rows carry no data.
  for (int k = 0; k < np; k++) {
    if (profile_border_load_.Size() > 0) {
      MFEM_VERIFY(profile_border_load_.Size() == np,
                  "SetProfileFluidBorderLoad: one for each coefficient.");
      r[nb0 + nl + k] = profile_border_load_[k];
    }
    columns[nb0 + nl + k] = {profile_col_u_[k], profile_col_z_[k]};
    for (int l = 0; l < np; l++) {
      Db(nb0 + nl + k, nb0 + nl + l) = profile_Db_(k, l);
    }
  }

  // The rate of rotation: its three columns, its block, its block
  // against the profile fluids' border, and the loads' inertia (or the
  // data given) on its rows.
  for (int k = 0; k < nsp; k++) {
    const int row = nb0 + nl + np + k;
    columns[row] = {spin_col_u_[k], spin_col_z_[k]};
    r[row] = spin_load_.Size() == nsp ? spin_load_[k] : spin_r_[k];
    for (int l = 0; l < nsp; l++) {
      Db(row, nb0 + nl + np + l) = spin_D_(k, l);
    }
    for (int i = 0; i < np; i++) {
      Db(row, nb0 + nl + i) = Db(nb0 + nl + i, row) = spin_cross_(k, i);
    }
    if (sea_enabled_) {
      Db(row, 0) = Db(0, row) = sea_spin_cross_(k);
    }
  }

  BorderedElimination::State xs = {X, Zeta_true_};
  Vector y;
  ok = border_elim_->Eliminate(columns, Db, r, OperatorVersion(), RelTol(),
                               xs, y) &&
       ok;
  profile_gamma_.SetSize(np);
  for (int k = 0; k < np; k++) {
    profile_gamma_[k] = y[nb0 + nl + k];
  }
  for (int k = 0; k < nsp; k++) {
    (k < 3 ? spin_omega_[k] : spin_centre_[k - 3]) = y[nb0 + nl + np + k];
  }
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
  if (rot_enabled_) {
    static_cast<CentrifugalPotential*>(rot_psi_total_.get())
        ->SetAmplitudes(omega_);
  }
  X = xs[0];
  Zeta_true_ = xs[1];
  // The column solves distributed their own potentials; redistribute
  // the combined one.
  DistributePotential(Zeta_true_);
  return ok;
}

bool LinearQuasiStaticReferentialSelfGravitatingProblem::SolveUnbordered(const Vector& B,
                                                            Vector& X) {
  B_block_->GetBlock(0) = B;
  B_block_->GetBlock(1) = B_zeta_;
  bool ok = true;
  if (!SetBlockKrylovTolerance(*minres_, *projected_prec_, *B_block_)) {
    X = 0.0;
    Zeta_true_ = 0.0;
    *X_block_ = 0.0;
    ok = WarmStartZeroLoad() && ok;
  } else {
    if (GaugePreconditionerOnly() && gauge_plateau_ratio_ > 0.0) {
      // Chunked restarts with the stagnation stop (PlateauMult).
      bool conv = false;
      outer_its_ = PlateauMult(*projected_, *minres_, *B_block_, *X_block_,
                               conv);
      ok = conv;
    } else {
      projected_->Mult(*B_block_, *X_block_);
      ok = minres_->GetConverged();
      outer_its_ = minres_->GetNumIterations();
    }
    NoteIterations(outer_its_);
    X = X_block_->GetBlock(0);
    if (!tisserand_gauge_ && !block_projector_pairs_) {
      // Clean the rigid drift Euclidean-wise. With the Tisserand gauge
      // the block solver already chose the mass-weighted representative
      // (SetupSolver); a Euclidean re-projection would overwrite it. And
      // with the pairs projected the block solver has taken pairs out to
      // the same end (EnsureRigidPairs): the displacement alone taken
      // out here would leave the potential's part behind.
      projector_u_->Project(X);
    }
    Zeta_true_ = X_block_->GetBlock(1);
  }
  DistributePotential(Zeta_true_);
  return ok;
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::DistributePotential(
    const Vector& Z) {
  zeta_->SetFromTrueDofs(Z);
  if (!ball_wide_) {
    injection_->MultTranspose(*zeta_, *zeta_shadow_);
  }
}

// ---------------------------------------------------------------------------
// Diagnostics

// ---------------------------------------------------------------------------
// The potential's part of a rigid motion

void LinearQuasiStaticReferentialSelfGravitatingProblem::PotentialPartner(
    const Vector& u_true, const Vector* row, Vector& zeta_true) {
  EnsureOperator();
  const Operator& A_zu = block_op_->GetBlock(1, 0);
  const Operator& A_zz = block_op_->GetBlock(1, 1);
  const int nz = A_zz.Height();
  MFEM_VERIFY(u_true.Size() == A_zu.Width() && (!row || row->Size() == nz),
              "PotentialPartner: a displacement on true dofs, and a row of "
              "the potential's size.");
  Vector rhs(nz), scaled(nz);
  A_zu.Mult(u_true, rhs);
  if (row) {
    rhs += *row;
  }
  rhs.Neg();
  const bool warm = zeta_true.Size() == nz;
  if (!warm) {
    zeta_true.SetSize(nz);
    zeta_true = 0.0;
  }
  // Where the constant is null for the row (two dimensions, with nothing
  // in the row that sees the potential's value) the solve is off it on
  // both sides, as the class's own solve of the potential is.
  bool off_constant = false;
  if (dim_ == 2) {
    Vector on_constant(nz), probe(nz);
    A_zz.Mult(ones_, on_constant);
    A_zz.Mult(rhs, probe);
    off_constant = Dot(on_constant, on_constant) * Dot(rhs, rhs) <=
                   1e-16 * Dot(probe, probe) * Dot(ones_, ones_);
  }
  if (off_constant) {
    projector_c_->Project(rhs);
  }
  // The tolerance is of the load, in the norm the method stops in (the
  // preconditioned residual's), whatever the start.
  prec_zeta_->Mult(rhs, scaled);
  const real_t size = std::sqrt(Dot(scaled, scaled));
  partner_iterations_ = 0;
  if (!(size > 0.0)) {
    zeta_true = 0.0;
    return;
  }
  std::unique_ptr<GMRESSolver> solver;
#ifdef MFEM_USE_MPI
  if (pfes_zeta_) {
    solver = std::make_unique<GMRESSolver>(pfes_zeta_->GetComm());
  } else
#endif
  {
    solver = std::make_unique<GMRESSolver>();
  }
  // (By GMRES: with a fluid's or the water's term the block is not
  // definite.)
  std::unique_ptr<ProjectedOperator> projected_operator;
  std::unique_ptr<ProjectedSolver> projected_preconditioner;
  if (off_constant) {
    projected_operator =
        std::make_unique<ProjectedOperator>(A_zz, *projector_c_);
    projected_preconditioner = std::make_unique<ProjectedSolver>(*projector_c_);
    projected_preconditioner->SetSolver(*prec_zeta_);
    solver->SetOperator(*projected_operator);
    solver->SetPreconditioner(*projected_preconditioner);
    if (warm) {
      projector_c_->Project(zeta_true);
    }
  } else {
    solver->SetOperator(A_zz);
    solver->SetPreconditioner(*prec_zeta_);
  }
  solver->SetKDim(200);
  solver->SetRelTol(0.0);
  solver->SetAbsTol(partner_tol_ * size);
  solver->SetMaxIter(2000);
  solver->SetPrintLevel(-1);
  solver->iterative_mode = warm;
  solver->Mult(rhs, zeta_true);
  MFEM_VERIFY(solver->GetConverged(),
              "PotentialPartner: the solve of the potential's row did not "
              "converge.");
  partner_iterations_ = solver->GetNumIterations();
  if (off_constant) {
    projector_c_->Project(zeta_true);
  }
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::RigidBorderPart(
    int j, Vector& n) const {
  n.SetSize(0);
  if (!spin_enabled_) {
    return;
  }
  const auto& motion = rigid_motions_[j];
  n.SetSize(spin_free_centre_ ? 6 : 3);
  n = 0.0;
  Vector axis(3), turned(3);
  axis = 0.0;
  axis(motion.axis) = 1.0;
  if (motion.kind == 1) {
    // A rotation turns the rate and the centre with the body. (In the
    // usual theory's form, with the moments given, the model does not
    // turn and the rate has no part.)
    if (spin_moments_.Size() == 0) {
      axis.cross3D(spin_psi_->AngularVelocity(), turned);
      for (int k = 0; k < 3; k++) {
        n(k) = turned(k);
      }
    }
    if (spin_free_centre_) {
      axis.cross3D(spin_psi_->Centre(), turned);
      for (int k = 0; k < 3; k++) {
        n(3 + k) = turned(k);
      }
    }
  } else if (motion.kind == 0 && spin_free_centre_) {
    // A translation carries the point the axis passes through, across
    // the axis: along it the point is held, and the translation is null
    // without it.
    const Vector& rate = spin_psi_->AngularVelocity();
    const real_t along = rate(motion.axis) / (rate * rate);
    for (int k = 0; k < 3; k++) {
      n(3 + k) = axis(k) - along * rate(k);
    }
  }
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::
    ComputeRigidPartners() {
  EnsureOperator();
  const size_t count = rigid_motions_.size();
  if (rigid_partner_version_ == OperatorVersion() &&
      rigid_partner_.size() == count && rigid_border_.size() == count) {
    return;
  }
  MFEM_VERIFY(!rot_enabled_,
              "The potential's part of a rigid motion is not built with the "
              "older rotation borders (SetRotation).");
  if (spin_enabled_) {
    BuildSpinBorder();
  }
  const int nz = fes_zeta_->GetTrueVSize();
  // (What is there of the parts before is the start of each solve.)
  rigid_partner_.resize(count);
  rigid_border_.resize(count);
  partner_iterations_total_ = 0;
  Vector row(nz);
  for (size_t j = 0; j < count; j++) {
    RigidBorderPart(static_cast<int>(j), rigid_border_[j]);
    const Vector& n = rigid_border_[j];
    row = 0.0;
    for (int k = 0; k < n.Size(); k++) {
      row.Add(n(k), spin_col_z_[k]);
    }
    PotentialPartner(rigid_motions_[j].u, n.Size() > 0 ? &row : nullptr,
                     rigid_partner_[j]);
    partner_iterations_total_ += partner_iterations_;
  }
  rigid_partner_version_ = OperatorVersion();
}

const Vector&
LinearQuasiStaticReferentialSelfGravitatingProblem::RigidMotionBorder(int j) {
  ComputeRigidPartners();
  return rigid_border_[j];
}

const Vector&
LinearQuasiStaticReferentialSelfGravitatingProblem::RigidMotionPartner(int j) {
  ComputeRigidPartners();
  return rigid_partner_[j];
}

const std::vector<Vector>&
LinearQuasiStaticReferentialSelfGravitatingProblem::RigidMotionPartners() {
  ComputeRigidPartners();
  return rigid_partner_;
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::SetRigidPartners(
    bool on) {
  if (on == rigid_partners_) {
    return;
  }
  rigid_partners_ = on;
  if (!on && block_projector_pairs_) {
    ResetBlockProjector(false);
  }
  // (What was solved for the operator with the other projector, the
  // borders' columns among it, is not to be used again.)
  MarkOperatorDirty();
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::
    SetRigidPartnerTolerance(real_t tol) {
  MFEM_VERIFY(tol > 0.0, "SetRigidPartnerTolerance: a positive tolerance.");
  if (tol == partner_tol_) {
    return;
  }
  partner_tol_ = tol;
  // The parts there are become the start of the next making.
  rigid_partner_version_ = -1;
  if (rigid_partners_) {
    // (As in SetRigidPartners(): what was solved with the projector of
    // the parts before is not to be used again.)
    rigid_pairs_version_ = -1;
    MarkOperatorDirty();
  }
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::EnsureRigidPairs() {
  if (!rigid_partners_ ||
      (block_projector_pairs_ && rigid_pairs_version_ == OperatorVersion())) {
    return;
  }
  MFEM_VERIFY(soft_u_.empty(),
              "SetRigidPartners: not built with deflated soft modes "
              "(AddSoftRegionMotions).");
  ComputeRigidPartners();
  ResetBlockProjector(true);
  rigid_pairs_version_ = OperatorVersion();
  // The representative: the weighted one of the Tisserand gauge, or the
  // one whose displacement has no rigid part, each reached by taking
  // pairs out (ProjectedSolver::SetGauge, on the pairs now).
  if (tisserand_gauge_) {
    projected_->SetGauge(rot_gauge_block_.get());
  } else {
    if (!disp_gauge_block_) {
      disp_identity_ = std::make_unique<IdentityOperator>(fes_->GetTrueVSize());
      disp_gauge_block_ = std::make_unique<BlockOperator>(offsets_);
      disp_gauge_block_->SetBlock(0, 0, disp_identity_.get());
    }
    projected_->SetGauge(disp_gauge_block_.get());
  }
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::RigidMotionResidual(
    int j, real_t& alone, real_t& with_partner) {
  ComputeRigidPartners();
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
  const Vector& u = rigid_motions_[j].u;
  const Vector& border = rigid_border_[j];
  const real_t scale = a_max * std::sqrt(Dot(u, u));
  BlockVector n(offsets_), r(offsets_);
  const auto value = [&](const Vector* zeta) {
    n.GetBlock(0) = u;
    if (zeta) {
      n.GetBlock(1) = *zeta;
    } else {
      n.GetBlock(1) = 0.0;
    }
    block_op_->Mult(n, r);
    for (int k = 0; k < border.Size(); k++) {
      r.GetBlock(0).Add(border(k), spin_col_u_[k]);
      r.GetBlock(1).Add(border(k), spin_col_z_[k]);
    }
    return std::sqrt(Dot(r, r)) / scale;
  };
  alone = value(nullptr);
  with_partner = value(&rigid_partner_[j]);
}

real_t LinearQuasiStaticReferentialSelfGravitatingProblem::NullPairResidual(
    const Vector& u_true) {
  EnsureOperator();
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
  BlockVector n(offsets_), r(offsets_);
  n.GetBlock(0) = u_true;
  n.GetBlock(1) = 0.0;
  block_op_->Mult(n, r);
  const real_t norm = std::sqrt(Dot(u_true, u_true));
  return std::sqrt(Dot(r, r)) / (a_max * std::max(norm, real_t{1e-300}));
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::ApplyBlockOperator(
    const Vector& u_true, const Vector& z_true, Vector& r_u, Vector& r_z) {
  EnsureOperator();
  BlockVector n(offsets_), r(offsets_);
  n.GetBlock(0) = u_true;
  n.GetBlock(1) = z_true;
  block_op_->Mult(n, r);
  r_u = r.GetBlock(0);
  r_z = r.GetBlock(1);
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::ApplyBorderedOperator(
    const Vector& u_true, const Vector& z_true, const Vector& border,
    Vector& r_u, Vector& r_z, Vector& r_border) {
  MFEM_VERIFY(!rot_enabled_ && !level_enabled_,
              "ApplyBorderedOperator: not built with the older rotation "
              "borders or a level border.");
  EnsureOperator();
  std::vector<Vector> cols_u, cols_z;
  DenseMatrix D;
  Vector data, no_u;
  EliminatedBorders(cols_u, cols_z, D, data, no_u);
  const int nb = D.Height();
  MFEM_VERIFY(border.Size() == nb,
              "ApplyBorderedOperator: the borders have "
                  << nb << " unknowns here, and " << border.Size()
                  << " were given.");
  ApplyBlockOperator(u_true, z_true, r_u, r_z);
  r_border.SetSize(nb);
  D.Mult(border, r_border);
  for (int k = 0; k < nb; k++) {
    r_u.Add(border(k), cols_u[k]);
    r_z.Add(border(k), cols_z[k]);
    r_border(k) += Dot(cols_u[k], u_true) + Dot(cols_z[k], z_true);
  }
}

Vector LinearQuasiStaticReferentialSelfGravitatingProblem::BorderUnknowns()
    const {
  const int nf = profile_enabled_ ? profile_Db_.Height() : 0;
  const int nq = !spin_enabled_ ? 0 : spin_free_centre_ ? 6 : 3;
  Vector y(nf + nq + (sea_enabled_ ? 1 : 0));
  y = 0.0;
  for (int k = 0; k < nf && k < profile_gamma_.Size(); k++) {
    y(k) = profile_gamma_(k);
  }
  for (int k = 0; k < nq; k++) {
    y(nf + k) = k < 3 ? spin_omega_(k) : spin_centre_(k - 3);
  }
  if (sea_enabled_) {
    y(nf + nq) = phi_g_;
  }
  return y;
}

void LinearQuasiStaticReferentialSelfGravitatingProblem::ApplyPotentialColumn(
    const Vector& z_true, Vector& r_u, Vector& r_z) const {
  MFEM_VERIFY(!sea_enabled_ && !rot_enabled_ && !level_enabled_ &&
                  !glue_set_ && !profile_enabled_,
              "ApplyPotentialColumn: not built with the water load, "
              "rotation, a level border, an eliminated fluid's glue or a "
              "profile fluid.");
  r_u.SetSize(C_op_->Height());
  r_z.SetSize(A_zeta_->Height());
  C_op_->Mult(z_true, r_u);
  A_zeta_->Mult(z_true, r_z);
}

std::vector<real_t> LinearQuasiStaticReferentialSelfGravitatingProblem::RigidPairResiduals() {
  // The projector's basis is orthonormal, so NullPairResidual's norm
  // factor is one.
  EnsureOperator();
  std::vector<real_t> out;
  for (int i = 0; i < projector_u_->Size(); i++) {
    out.push_back(NullPairResidual(projector_u_->Basis(i)));
  }
  return out;
}

// ---------------------------------------------------------------------------
// LinearQuasiStaticReferentialSelfGravitatingSlipProblem

namespace {

/// rho * sym(D g0_h): the discrete grad-grad-zeta0 matrix coefficient of
/// the mismatch mass term, from the *projected* g0 field so that no
/// density or second potential derivatives are ever taken. Symmetrised
/// pointwise so the assembled mass matrix is exactly symmetric.
class RhoSymJacobianCoefficient : public MatrixCoefficient {
 public:
  RhoSymJacobianCoefficient(Coefficient& rho, const GridFunction& g0)
      : MatrixCoefficient(g0.FESpace()->GetMesh()->Dimension()),
        rho_(&rho),
        g0_(&g0) {}

  void Eval(DenseMatrix& M, ElementTransformation& T,
            const IntegrationPoint& ip) override {
    T.SetIntPoint(&ip);
    g0_->GetVectorGradient(T, D_);
    const real_t r = rho_->Eval(T, ip);
    M.SetSize(height);
    for (int i = 0; i < height; i++) {
      for (int j = 0; j < height; j++) {
        M(i, j) = 0.5 * r * (D_(i, j) + D_(j, i));
      }
    }
  }

 private:
  Coefficient* rho_;
  const GridFunction* g0_;
  DenseMatrix D_;
};

}  // namespace

LinearQuasiStaticReferentialSelfGravitatingSlipProblem::
    LinearQuasiStaticReferentialSelfGravitatingSlipProblem(
        FiniteElementSpace* fes_s, FiniteElementSpace* fes_f,
        FiniteElementSpace* fes_zeta, const ReferentialElasticRheology& rheology,
        Coefficient& density, Coefficient& interface_pressure,
        const Array<int>& interface_marker, real_t gravitational_constant,
        int dtn_degree, Coefficient* background_zeta0)
    : LinearQuasiStaticReferentialSelfGravitatingProblem(fes_s, fes_zeta, rheology, density,
                                          gravitational_constant, dtn_degree,
                                          background_zeta0),
      fes_f_(fes_f),
      pi_(&interface_pressure),
      interface_marker_(interface_marker) {
  MFEM_VERIFY(!ball_wide_,
              "LinearQuasiStaticReferentialSelfGravitatingSlipProblem: the solid space "
              "must live on a SubMesh of the ball.");
  MFEM_VERIFY(fes_f_->FEColl() == fes_->FEColl() &&
                  fes_f_->GetVDim() == dim_ &&
                  fes_f_->GetOrdering() == fes_->GetOrdering(),
              "LinearQuasiStaticReferentialSelfGravitatingSlipProblem: the fluid space "
              "must share the solid space's collection, vdim and ordering.");
  MFEM_VERIFY(
      interface_marker_.Size() == fes_->GetMesh()->bdr_attributes.Max(),
      "LinearQuasiStaticReferentialSelfGravitatingSlipProblem: the interface marker must "
      "be sized to the solid SubMesh's bdr_attributes.Max().");
#ifdef MFEM_USE_MPI
  pfes_f_ = dynamic_cast<ParFiniteElementSpace*>(fes_f_);
  MFEM_VERIFY((pfes_ != nullptr) == (pfes_f_ != nullptr),
              "LinearQuasiStaticReferentialSelfGravitatingSlipProblem: the solid and "
              "fluid spaces must both be serial or both be parallel.");
#endif

  u_f_ = detail::MakeGridFunction(fes_f_);
  *u_f_ = 0.0;

  // The interface pairing J = Pi_s^T Pi_f (solid x fluid; vdofs in
  // serial, true dofs in parallel) through a parent vector space, as for
  // the extension builders; and the fluid shadow of the potential space.
#ifdef MFEM_USE_MPI
  if (pfes_f_) {
    auto* fluid_sub = dynamic_cast<ParSubMesh*>(pfes_f_->GetParMesh());
    MFEM_VERIFY(fluid_sub &&
                    fluid_sub->GetParent() == pfes_zeta_->GetParMesh(),
                "LinearQuasiStaticReferentialSelfGravitatingSlipProblem: the fluid space "
                "must live on a ParSubMesh of the ball.");
    auto* solid_sub = dynamic_cast<ParSubMesh*>(pfes_->GetParMesh());
    ParFiniteElementSpace parent_fes(
        const_cast<ParMesh*>(
            static_cast<const ParMesh*>(solid_sub->GetParent())),
        const_cast<FiniteElementCollection*>(fes_->FEColl()), dim_,
        fes_->GetOrdering());
    SubMeshDofInjection inj_s(*pfes_, parent_fes);
    SubMeshDofInjection inj_f(*pfes_f_, parent_fes);
    pJ_ = NewSubMeshPairingTrueDofMatrix(inj_s, inj_f);
    pJt_.reset(pJ_->Transpose());
    op_J_ = pJ_.get();
    op_Jt_ = pJt_.get();
    shadow_zeta_fluid_ =
        SubMeshDofInjection::MakeShadowSpace(*pfes_zeta_, *fluid_sub);
  } else
#endif
  {
    auto* fluid_sub = dynamic_cast<SubMesh*>(fes_f_->GetMesh());
    MFEM_VERIFY(fluid_sub && fluid_sub->GetParent() == fes_zeta_->GetMesh(),
                "LinearQuasiStaticReferentialSelfGravitatingSlipProblem: the fluid space "
                "must live on a SubMesh of the ball.");
    auto* solid_sub = dynamic_cast<SubMesh*>(fes_->GetMesh());
    FiniteElementSpace parent_fes(
        const_cast<Mesh*>(static_cast<const Mesh*>(solid_sub->GetParent())),
        const_cast<FiniteElementCollection*>(fes_->FEColl()), dim_,
        fes_->GetOrdering());
    SubMeshDofInjection inj_s(*fes_, parent_fes);
    SubMeshDofInjection inj_f(*fes_f_, parent_fes);
    J_ = NewSubMeshPairingMatrix(inj_s, inj_f);
    Jt_.reset(Transpose(*J_));
    op_J_ = J_.get();
    op_Jt_ = Jt_.get();
    shadow_zeta_fluid_ =
        SubMeshDofInjection::MakeShadowSpace(*fes_zeta_, *fluid_sub);
  }

  // zeta0 and its gradient on the fluid.
  injection_fluid_ =
      std::make_unique<SubMeshDofInjection>(*shadow_zeta_fluid_, *fes_zeta_);
  zeta0_fluid_ = detail::MakeGridFunction(shadow_zeta_fluid_.get());
  grad_zeta0_fluid_ =
      std::make_unique<GradientGridFunctionCoefficient>(zeta0_fluid_.get());

  // The base class solved the background with the solid mass only; redo
  // it with the fluid included (unless zeta0 was prescribed).
  if (!background_zeta0) {
    RecomputeBackgroundPotential();
  }
  injection_fluid_->MultTranspose(*zeta0_, *zeta0_fluid_);

  SetupSlipRigidModes();
}

void LinearQuasiStaticReferentialSelfGravitatingSlipProblem::RecomputeBackgroundPotential() {
  // As the base class's background solve, with the fluid's referential
  // mass added to the source.
  Vector bL(fes_zeta_->GetVSize()), tmp(fes_zeta_->GetVSize()), B;
  {
    auto rho_form = detail::MakeLinearForm(shadow_zeta_.get());
    rho_form->AddDomainIntegrator(new DomainLFIntegrator(*rho_));
    rho_form->Assemble();
    injection_->Mult(*rho_form, bL);
  }
  {
    auto rho_form = detail::MakeLinearForm(shadow_zeta_fluid_.get());
    rho_form->AddDomainIntegrator(new DomainLFIntegrator(*rho_));
    rho_form->Assemble();
    injection_fluid_->Mult(*rho_form, tmp);
    bL += tmp;
  }
  ToTrueDofs(*fes_zeta_, bL, B);
  B *= -1.0;
  MakeCompatible(B);
  Vector Zeta0(B.Size());
  Zeta0 = 0.0;
  zeta_solver_->Mult(B, Zeta0);
  MFEM_VERIFY(cg_zeta_->GetConverged(),
              "LinearQuasiStaticReferentialSelfGravitatingSlipProblem: the background "
              "potential solve did not converge.");
  zeta0_->SetFromTrueDofs(Zeta0);
  injection_->MultTranspose(*zeta0_, *zeta0_shadow_);
  // The solid coupling was assembled from the solid-only zeta0: rebuild.
  SetupCoupling();
}

void LinearQuasiStaticReferentialSelfGravitatingSlipProblem::SetupSlipRigidModes() {
  offsets3_.SetSize(4);
  offsets3_[0] = 0;
  offsets3_[1] = fes_->GetTrueVSize();
  offsets3_[2] = fes_f_->GetTrueVSize();
  offsets3_[3] = fes_zeta_->GetTrueVSize();
  offsets3_.PartialSum();

  // Common translations, independent mapped rotations of shell and core
  // (a frictionless axisymmetric interface transmits no torque), the 2-D
  // potential constant; all with zero potential partners (near-null with
  // the tapered extensions, as for the vacuum extension).
#ifdef MFEM_USE_MPI
  if (pfes_) {
    projector3_ = std::make_unique<NullSpaceProjector>(pfes_->GetComm());
  } else
#endif
  {
    projector3_ = std::make_unique<NullSpaceProjector>();
  }
  auto gf_s = detail::MakeGridFunction(fes_);
  auto gf_f = detail::MakeGridFunction(fes_f_);
  Vector ts, tf;
  BlockVector n(offsets3_);
  for (int c = 0; c < dim_; c++) {
    Vector e(dim_);
    e = 0.0;
    e[c] = 1.0;
    VectorConstantCoefficient tc(e);
    gf_s->ProjectCoefficient(tc);
    gf_s->GetTrueDofs(ts);
    gf_f->ProjectCoefficient(tc);
    gf_f->GetTrueDofs(tf);
    n = 0.0;
    n.GetBlock(0) = ts;
    n.GetBlock(1) = tf;
    projector3_->Add(n);
  }
  auto& map = *ref_rheology_->EquilibriumMapping();
  const int nrot = (dim_ == 2) ? 1 : 3;
  for (int c = 0; c < nrot; c++) {
    MappedRotation rot(map, dim_ == 2 ? 2 : c);
    gf_s->ProjectCoefficient(rot);
    gf_s->GetTrueDofs(ts);
    n = 0.0;
    n.GetBlock(0) = ts;
    projector3_->Add(n);
    gf_f->ProjectCoefficient(rot);
    gf_f->GetTrueDofs(tf);
    n = 0.0;
    n.GetBlock(1) = tf;
    projector3_->Add(n);
  }
  if (dim_ == 2) {
    n = 0.0;
    n.GetBlock(2) = ones_;
    projector3_->Add(n);
  }
}

void LinearQuasiStaticReferentialSelfGravitatingSlipProblem::ResetSolution() {
  LinearQuasiStaticReferentialSelfGravitatingProblem::ResetSolution();
  if (X3_) {
    *X3_ = 0.0;
  }
  if (X4_) {
    *X4_ = 0.0;
  }
  if (Xk_) {
    *Xk_ = 0.0;
  }
  lambda_ = 0.0;
}

void LinearQuasiStaticReferentialSelfGravitatingSlipProblem::SetFluidExtension(
    const SparseMatrix& E) {
  MFEM_VERIFY(!ParallelPotential(),
              "SetFluidExtension: the sparse overload is for the serial "
              "problem.");
  MFEM_VERIFY(E.Height() == fes_f_->GetVSize() && E.Width() == fes_->GetVSize(),
              "SetFluidExtension: E must map solid vdofs to fluid vdofs.");
  Ef_ = std::make_unique<SparseMatrix>(E);
  MarkOperatorDirty();
}

#ifdef MFEM_USE_MPI
void LinearQuasiStaticReferentialSelfGravitatingSlipProblem::SetFluidExtension(
    const HypreParMatrix& E) {
  MFEM_VERIFY(ParallelPotential(),
              "SetFluidExtension: the hypre overload is for the parallel "
              "problem.");
  MFEM_VERIFY(E.Height() == pfes_f_->GetTrueVSize() &&
                  E.Width() == pfes_->GetTrueVSize(),
              "SetFluidExtension: E must map solid true dofs to fluid "
              "true dofs.");
  pEf_ = std::make_unique<HypreParMatrix>(E);
  MarkOperatorDirty();
}
#endif

void LinearQuasiStaticReferentialSelfGravitatingSlipProblem::
    SetGaugePreconditionerOnly(real_t eps_prec) {
  MFEM_VERIFY(eps_prec > 0.0,
              "SetGaugePreconditionerOnly: eps_prec must be positive.");
  MFEM_VERIFY(!kkt_,
              "SetGaugePreconditionerOnly: AL paths only; EnableKKT's "
              "augmented blocks are not split.");
  // The SetFluidGauge epsilon now scales the PRECONDITIONER matrix
  // only; the operator's fluid block drops eps Q_f, and the AL loop
  // drops the per-sweep Tikhonov term (no operator bias to remove).
  fluid_gauge_eps_ = eps_prec;
  gauge_prec_only_ = true;
  MarkOperatorDirty();
}

void LinearQuasiStaticReferentialSelfGravitatingSlipProblem::SetFluidGauge(
    Coefficient& mu_gauge, real_t epsilon) {
  MFEM_VERIFY(epsilon > 0.0, "SetFluidGauge: epsilon must be positive.");
  fluid_mu_gauge_ = &mu_gauge;
  fluid_gauge_eps_ = epsilon;
  MarkOperatorDirty();
}

void LinearQuasiStaticReferentialSelfGravitatingSlipProblem::SetConstraint(
    real_t theta, int al_iterations) {
  MFEM_VERIFY(theta > 0.0 && al_iterations >= 1,
              "SetConstraint: theta must be positive and al_iterations at "
              "least one.");
  theta_ = theta;
  al_iterations_ = al_iterations;
  MarkOperatorDirty();
}

void LinearQuasiStaticReferentialSelfGravitatingSlipProblem::ConfigureFluidOperator(
    const Array<int>&, Coefficient&, real_t, GaugePenalty,
    Diffeomorphism*) {
  MFEM_ABORT(
      "LinearQuasiStaticReferentialSelfGravitatingSlipProblem: the fluid has its own "
      "space here; use SetFluidGauge().");
}

namespace {

/// b = F^{-T} grad zeta0 for the broken-zeta constraint kernels: the
/// mapped background field on the interface, from the referential
/// gradient and the equilibrium mapping.
class MappedBackgroundField : public VectorCoefficient {
 public:
  MappedBackgroundField(VectorCoefficient& grad_zeta0, Diffeomorphism& map)
      : VectorCoefficient(grad_zeta0.GetVDim()),
        grad_zeta0_(&grad_zeta0),
        map_(&map),
        gz_(grad_zeta0.GetVDim()),
        F_(grad_zeta0.GetVDim()),
        Fi_(grad_zeta0.GetVDim()) {}

  void Eval(Vector& V, ElementTransformation& T,
            const IntegrationPoint& ip) override {
    grad_zeta0_->Eval(gz_, T, ip);
    map_->EvalGradient(F_, T, ip);
    CalcInverse(F_, Fi_);
    V.SetSize(GetVDim());
    Fi_.MultTranspose(gz_, V);
  }

 private:
  VectorCoefficient* grad_zeta0_;
  Diffeomorphism* map_;
  // Per-point work storage, reused across evaluations.
  Vector gz_;
  DenseMatrix F_, Fi_;
};

}  // namespace

void LinearQuasiStaticReferentialSelfGravitatingSlipProblem::EnableBrokenZeta(
    FiniteElementSpace* fes_zeta_outer, real_t theta_zeta) {
  MFEM_VERIFY(fes_zeta_outer && theta_zeta > 0.0,
              "EnableBrokenZeta: an outer scalar space and a positive "
              "penalty are required.");
  // EnableKKT refuses the broken organisation; the refusal must hold
  // in either call order.
  MFEM_VERIFY(!kkt_,
              "EnableBrokenZeta: the KKT enforcement supports the "
              "single-valued organisation only.");
  MFEM_VERIFY(fes_zeta_outer->FEColl() == fes_zeta_->FEColl() &&
                  fes_zeta_outer->GetVDim() == 1,
              "EnableBrokenZeta: the outer space must be a scalar shadow "
              "of the potential space (same collection).");
  fes_zo_ = fes_zeta_outer;
  theta_zeta_ = theta_zeta;
  broken_zeta_ = true;
  MarkOperatorDirty();

#ifdef MFEM_USE_MPI
  pfes_zo_ = dynamic_cast<ParFiniteElementSpace*>(fes_zo_);
  MFEM_VERIFY((pfes_ != nullptr) == (pfes_zo_ != nullptr),
              "EnableBrokenZeta: the outer space must match the problem's "
              "serial/parallel type.");
  if (pfes_zo_) {
    auto* outer_sub = dynamic_cast<ParSubMesh*>(pfes_zo_->GetParMesh());
    MFEM_VERIFY(outer_sub &&
                    outer_sub->GetParent() == pfes_zeta_->GetParMesh(),
                "EnableBrokenZeta: the outer space must live on a "
                "ParSubMesh of the ball.");
    auto* solid_sub = dynamic_cast<ParSubMesh*>(pfes_->GetParMesh());
    pfes_zs_solid_ =
        SubMeshDofInjection::MakeShadowSpace(*pfes_zeta_, *solid_sub);
    SubMeshDofInjection inj_zo(*pfes_zo_, *pfes_zeta_);
    SubMeshDofInjection inj_zs(*pfes_zs_solid_, *pfes_zeta_);
    pPzo_ = inj_zo.NewTrueDofMatrix();
    pPos_ = NewSubMeshPairingTrueDofMatrix(inj_zs, inj_zo);
    pJzsf_ = NewSubMeshPairingTrueDofMatrix(inj_zs, *injection_fluid_);
    pPosT_.reset(pPos_->Transpose());
    pJzsfT_.reset(pJzsf_->Transpose());
    op_Pzo_ = pPzo_.get();
    op_Pos_ = pPos_.get();
    op_PosT_ = pPosT_.get();
    op_Jzsf_ = pJzsf_.get();
    op_JzsfT_ = pJzsfT_.get();
  } else
#endif
  {
    auto* outer_sub = dynamic_cast<SubMesh*>(fes_zo_->GetMesh());
    MFEM_VERIFY(outer_sub && outer_sub->GetParent() == fes_zeta_->GetMesh(),
                "EnableBrokenZeta: the outer space must live on a SubMesh "
                "of the ball.");
    auto* solid_sub = dynamic_cast<SubMesh*>(fes_->GetMesh());
    fes_zs_solid_ =
        SubMeshDofInjection::MakeShadowSpace(*fes_zeta_, *solid_sub);
    SubMeshDofInjection inj_zo(*fes_zo_, *fes_zeta_);
    SubMeshDofInjection inj_zs(*fes_zs_solid_, *fes_zeta_);
    Pzo_ = inj_zo.NewSparseMatrix();
    Pos_ = NewSubMeshPairingMatrix(inj_zs, inj_zo);
    Jzsf_ = NewSubMeshPairingMatrix(inj_zs, *injection_fluid_);
    PosT_.reset(Transpose(*Pos_));
    JzsfT_.reset(Transpose(*Jzsf_));
    op_Pzo_ = Pzo_.get();
    op_Pos_ = Pos_.get();
    op_PosT_ = PosT_.get();
    op_Jzsf_ = Jzsf_.get();
    op_JzsfT_ = JzsfT_.get();
  }

  zeta_o_gf_ = detail::MakeGridFunction(fes_zo_);
  *zeta_o_gf_ = 0.0;
  zeta_f_gf_ = detail::MakeGridFunction(shadow_zeta_fluid_.get());
  *zeta_f_gf_ = 0.0;

  // 2-D compatibility data in the broken basis: the joint constant is
  // the null direction, and the sphere lies in the outer region.
  {
    auto ones_gf = detail::MakeGridFunction(fes_zo_);
    *ones_gf = 1.0;
    ones_gf->GetTrueDofs(ones_o_);
    auto ones_f_gf = detail::MakeGridFunction(shadow_zeta_fluid_.get());
    *ones_f_gf = 1.0;
    ones_f_gf->GetTrueDofs(ones_f_);
  }
  if (dim_ == 2) {
    L_outer_o_.SetSize(ones_o_.Size());
    op_Pzo_->MultTranspose(L_outer_, L_outer_o_);
    outer_length_o_ = Dot(L_outer_o_, ones_o_);
    MFEM_VERIFY(outer_length_o_ > 0.0,
                "EnableBrokenZeta: the outer region must carry the "
                "external boundary.");
  }

  SetupBrokenRigidModes();
}

void LinearQuasiStaticReferentialSelfGravitatingSlipProblem::SetupBrokenRigidModes() {
  offsets4_.SetSize(5);
  offsets4_[0] = 0;
  offsets4_[1] = fes_->GetTrueVSize();
  offsets4_[2] = fes_f_->GetTrueVSize();
  offsets4_[3] = fes_zo_->GetTrueVSize();
  offsets4_[4] = shadow_zeta_fluid_->GetTrueVSize();
  offsets4_.PartialSum();

  // Common translations, independent mapped rotations of shell and
  // core (zero potential partners: zeta1 = phi1 + b.v vanishes on the
  // rigid pairs), and in 2-D the joint potential constant.
#ifdef MFEM_USE_MPI
  if (pfes_) {
    projector4_ = std::make_unique<NullSpaceProjector>(pfes_->GetComm());
  } else
#endif
  {
    projector4_ = std::make_unique<NullSpaceProjector>();
  }
  auto gf_s = detail::MakeGridFunction(fes_);
  auto gf_f = detail::MakeGridFunction(fes_f_);
  Vector ts, tf;
  BlockVector n(offsets4_);
  for (int c = 0; c < dim_; c++) {
    Vector e(dim_);
    e = 0.0;
    e[c] = 1.0;
    VectorConstantCoefficient tc(e);
    gf_s->ProjectCoefficient(tc);
    gf_s->GetTrueDofs(ts);
    gf_f->ProjectCoefficient(tc);
    gf_f->GetTrueDofs(tf);
    n = 0.0;
    n.GetBlock(0) = ts;
    n.GetBlock(1) = tf;
    projector4_->Add(n);
  }
  auto& map = *ref_rheology_->EquilibriumMapping();
  const int nrot = (dim_ == 2) ? 1 : 3;
  for (int c = 0; c < nrot; c++) {
    MappedRotation rot(map, dim_ == 2 ? 2 : c);
    gf_s->ProjectCoefficient(rot);
    gf_s->GetTrueDofs(ts);
    n = 0.0;
    n.GetBlock(0) = ts;
    projector4_->Add(n);
    gf_f->ProjectCoefficient(rot);
    gf_f->GetTrueDofs(tf);
    n = 0.0;
    n.GetBlock(1) = tf;
    projector4_->Add(n);
  }
  if (dim_ == 2) {
    n = 0.0;
    n.GetBlock(2) = ones_o_;
    n.GetBlock(3) = ones_f_;
    projector4_->Add(n);
  }
}

void LinearQuasiStaticReferentialSelfGravitatingSlipProblem::AssembleBrokenBlocks(
    OperatorHandle& A) {
  MFEM_VERIFY(fluid_mu_gauge_,
              "LinearQuasiStaticReferentialSelfGravitatingSlipProblem: call "
              "SetFluidGauge() before the first Solve().");
  auto& map = *ref_rheology_->EquilibriumMapping();
  const real_t G_newton = G_;

  // Fluid elastic block and the fluid-region a'' gravity with the
  // fluid's OWN field: no extension, no folds, no mismatch terms.
  BilinearForm a_f(fes_f_);
  {
    auto stiffness = ref_rheology_->MakeStiffness();
    stiffness->AddIntegrators(a_f, nullptr);
  }
  a_f.Assemble();
  a_f.Finalize();
  BilinearForm g_f(fes_f_);
  g_f.AddDomainIntegrator(new ReferentialGravityIntegrator(
      map, *grad_zeta0_fluid_, 1.0 / (2.0 * four_pi_G_)));
  g_f.Assemble();
  g_f.Finalize();

  // Fluid a' coupling with the fluid's own potential (both fields on
  // the fluid SubMesh).
  MixedBilinearForm c_f(shadow_zeta_fluid_.get(), fes_f_);
  c_f.AddDomainIntegrator(new ReferentialGravityCouplingIntegrator(
      map, *grad_zeta0_fluid_, 1.0 / four_pi_G_));
  c_f.Assemble();
  c_f.Finalize();

  // Interface forms: B_Sigma as in the single-valued organisation, and
  // the broken-zeta gravity form G_Sigma with the vz couplings.
  auto B = NewSlipInterfaceMatrix(*fes_, *J_, interface_marker_, *pi_, map);
  auto GS = NewSlipGravityInterfaceMatrix(*fes_, *fes_zs_solid_, *J_, *Jzsf_,
                                          interface_marker_,
                                          *grad_zeta0_shadow_, G_newton, map);
  if (gs_scale_ != 1.0) {
    for (auto* m : {GS.ss.get(), GS.sf.get(), GS.fs.get(), GS.ff.get(),
                    GS.vz_ss.get(), GS.vz_sf.get(), GS.vz_fs.get(),
                    GS.vz_ff.get()}) {
      *m *= gs_scale_;
    }
  }

  // Constraint kernels on the solid side: normal jump (Bn) and the
  // scalar jump [[zeta]] = b.[[v]] (Mz, Kvz, Pb).
  MappedBackgroundField bC(*grad_zeta0_shadow_, map);
  mfem::VectorCoefficient& b_use =
      b_override_ ? *b_override_ : static_cast<mfem::VectorCoefficient&>(bC);
  OuterProductCoefficient bbC(b_use, b_use);
  {
    Array<int> marker(interface_marker_);
    BilinearForm bn(fes_);
    bn.AddBoundaryIntegrator(new BoundaryNormalNormalIntegrator(map), marker);
    bn.Assemble();
    bn.Finalize();
    Bn_ = std::make_unique<SparseMatrix>(bn.SpMat());

    BilinearForm mz(fes_zs_solid_.get());
    mz.AddBoundaryIntegrator(new MassIntegrator(), marker);
    mz.Assemble();
    mz.Finalize();
    Mz_ = std::make_unique<SparseMatrix>(mz.SpMat());

    BilinearForm pb(fes_);
    pb.AddBoundaryIntegrator(new VectorMassIntegrator(bbC), marker);
    pb.Assemble();
    pb.Finalize();
    Pb_ = std::make_unique<SparseMatrix>(pb.SpMat());

    MixedBilinearForm kb(fes_zs_solid_.get(), fes_);
    kb.AddBoundaryIntegrator(new BoundaryVectorScalarIntegrator(b_use),
                             marker);
    kb.Assemble();
    kb.Finalize();
    Kvz_ = std::make_unique<SparseMatrix>(kb.SpMat());
  }
  op_Bn_ = Bn_.get();
  op_Mz_ = Mz_.get();
  op_Kvz_ = Kvz_.get();
  op_Pb_ = Pb_.get();

  // Poisson blocks per region, 1/4piG; the DtN stays on the ball and
  // is folded through the outer injection.
  std::unique_ptr<SparseMatrix> K22, K33, M22, M33;
  {
    BilinearForm k(fes_zo_);
    k.AddDomainIntegrator(new TransformedDiffusionIntegrator(map));
    k.Assemble();
    k.Finalize();
    K22 = std::make_unique<SparseMatrix>(k.SpMat());
    *K22 *= 1.0 / four_pi_G_;
    BilinearForm m(fes_zo_);
    m.AddDomainIntegrator(new MassIntegrator());
    m.Assemble();
    m.Finalize();
    M22 = std::make_unique<SparseMatrix>(m.SpMat());
  }
  {
    BilinearForm k(shadow_zeta_fluid_.get());
    k.AddDomainIntegrator(new TransformedDiffusionIntegrator(map));
    k.Assemble();
    k.Finalize();
    K33 = std::make_unique<SparseMatrix>(k.SpMat());
    *K33 *= 1.0 / four_pi_G_;
    BilinearForm m(shadow_zeta_fluid_.get());
    m.AddDomainIntegrator(new MassIntegrator());
    m.Assemble();
    m.Finalize();
    M33 = std::make_unique<SparseMatrix>(m.SpMat());
  }
  dtn_fold_ = std::make_unique<RAPOperator>(*Pzo_, *dtn_op_, *Pzo_);

  // The fluid gauge penalty eps Q.
  {
    ConstantCoefficient eps_c(fluid_gauge_eps_);
    ProductCoefficient mu_eps(eps_c, *fluid_mu_gauge_);
    ProductCoefficient lambda_eps(-2.0 / dim_, mu_eps);
    IsotropicElasticTensorCoefficient Cdev(dim_, lambda_eps, mu_eps);
    auto& gmap = *ref_rheology_->EquilibriumMapping();
    BilinearForm qf(fes_f_);
    // The covariant penalty: the pulled-back deviatoric tensor, so the
    // mapped problem's gauge is the pull-back of the unmapped one (the
    // identity map included, for one integrator class on both sides of
    // a change-of-variables identity).
    qf.AddDomainIntegrator(new ElasticTensorIntegrator(Cdev, gmap));
    qf.Assemble();
    qf.Finalize();
    Qf_ = std::make_unique<SparseMatrix>(qf.SpMat());
  }
  op_Qf_ = Qf_.get();

  // Physical blocks.
  auto A00 = std::make_unique<SparseMatrix>(*A.As<SparseMatrix>());
  AssembleExtensionFold();
  if (ext_EtGE_) {
    A00.reset(Add(1.0, *A00, 1.0, *ext_EtGE_));
  }
  A00.reset(Add(1.0, *A00, 1.0, *B.ss));
  A00.reset(Add(1.0, *A00, 1.0, *GS.ss));
  std::unique_ptr<SparseMatrix> A10(Add(1.0, *B.fs, 1.0, *GS.fs));
  std::unique_ptr<SparseMatrix> A01(Transpose(*A10));
  auto A11 = std::make_unique<SparseMatrix>(a_f.SpMat());
  A11.reset(Add(1.0, *A11, 1.0, g_f.SpMat()));
  A11.reset(Add(1.0, *A11, 1.0, *B.ff));
  A11.reset(Add(1.0, *A11, 1.0, *GS.ff));
  // Couplings to the potentials: the base solid coupling restricted to
  // the outer columns, the fluid coupling direct, and the G_Sigma
  // vz blocks folded through the scalar transfers.
  const SparseMatrix& C_solid =
      ext_C_total_ ? *ext_C_total_ : *C_.As<SparseMatrix>();
  std::unique_ptr<SparseMatrix> A02(mfem::Mult(C_solid, *Pzo_));
  {
    std::unique_ptr<SparseMatrix> t(mfem::Mult(*GS.vz_ss, *Pos_));
    A02.reset(Add(1.0, *A02, 1.0, *t));
  }
  auto A03 = std::make_unique<SparseMatrix>(*GS.vz_sf);
  std::unique_ptr<SparseMatrix> A12(mfem::Mult(*GS.vz_fs, *Pos_));
  std::unique_ptr<SparseMatrix> A13(Add(1.0, c_f.SpMat(), 1.0, *GS.vz_ff));

  // Penalty folds. Normal jump: theta [Bn, -BnJ; -J^T Bn, J^T Bn J].
  // Scalar jump c = (Pos zo - Jz zf) - b.(us - J uf):
  //   theta_z [ Z^T Mz Z - 2 U^T Kvz Z + U^T Pb U ].
  std::unique_ptr<SparseMatrix> BnJ(mfem::Mult(*Bn_, *J_));
  std::unique_ptr<SparseMatrix> JtBn(Transpose(*BnJ));
  std::unique_ptr<SparseMatrix> JtBnJ(mfem::Mult(*Jt_, *BnJ));
  std::unique_ptr<SparseMatrix> PbJ(mfem::Mult(*Pb_, *J_));
  std::unique_ptr<SparseMatrix> JtPbJ(mfem::Mult(*Jt_, *PbJ));
  std::unique_ptr<SparseMatrix> KvzPos(mfem::Mult(*Kvz_, *Pos_));
  std::unique_ptr<SparseMatrix> KvzJz(mfem::Mult(*Kvz_, *Jzsf_));
  std::unique_ptr<SparseMatrix> JtKvzPos(mfem::Mult(*Jt_, *KvzPos));
  std::unique_ptr<SparseMatrix> JtKvzJz(mfem::Mult(*Jt_, *KvzJz));
  std::unique_ptr<SparseMatrix> MzPos(mfem::Mult(*Mz_, *Pos_));
  std::unique_ptr<SparseMatrix> MzJz(mfem::Mult(*Mz_, *Jzsf_));
  std::unique_ptr<SparseMatrix> PosMzPos(mfem::Mult(*PosT_, *MzPos));
  std::unique_ptr<SparseMatrix> PosMzJz(mfem::Mult(*PosT_, *MzJz));
  std::unique_ptr<SparseMatrix> JzMzJz(mfem::Mult(*JzsfT_, *MzJz));

  auto set = [&](int i, int j, std::unique_ptr<SparseMatrix> m) {
    bzS_[4 * i + j] = std::move(m);
  };
  {
    std::unique_ptr<SparseMatrix> s(Add(1.0, *A00, theta_, *Bn_));
    s.reset(Add(1.0, *s, theta_zeta_, *Pb_));
    set(0, 0, std::move(s));
  }
  {
    std::unique_ptr<SparseMatrix> s(Add(1.0, *A01, -theta_, *BnJ));
    s.reset(Add(1.0, *s, -theta_zeta_, *PbJ));
    set(0, 1, std::move(s));
    set(1, 0, std::unique_ptr<SparseMatrix>(Transpose(*bzS_[1])));
  }
  {
    std::unique_ptr<SparseMatrix> s(Add(1.0, *A11, theta_, *JtBnJ));
    s.reset(Add(1.0, *s, theta_zeta_, *JtPbJ));
    S11_noq_ = std::make_unique<SparseMatrix>(*s);
    s.reset(Add(1.0, *s, 1.0, *Qf_));
    set(1, 1, std::move(s));
  }
  set(0, 2, std::unique_ptr<SparseMatrix>(
                Add(1.0, *A02, -theta_zeta_, *KvzPos)));
  set(0, 3,
      std::unique_ptr<SparseMatrix>(Add(1.0, *A03, theta_zeta_, *KvzJz)));
  set(1, 2, std::unique_ptr<SparseMatrix>(
                Add(1.0, *A12, theta_zeta_, *JtKvzPos)));
  set(1, 3, std::unique_ptr<SparseMatrix>(
                Add(1.0, *A13, -theta_zeta_, *JtKvzJz)));
  set(2, 0, std::unique_ptr<SparseMatrix>(Transpose(*bzS_[2])));
  set(3, 0, std::unique_ptr<SparseMatrix>(Transpose(*bzS_[3])));
  set(2, 1, std::unique_ptr<SparseMatrix>(Transpose(*bzS_[6])));
  set(3, 1, std::unique_ptr<SparseMatrix>(Transpose(*bzS_[7])));
  set(2, 2, std::unique_ptr<SparseMatrix>(
                Add(1.0, *K22, theta_zeta_, *PosMzPos)));
  {
    auto s = std::make_unique<SparseMatrix>(*PosMzJz);
    *s *= -theta_zeta_;
    set(2, 3, std::move(s));
    set(3, 2, std::unique_ptr<SparseMatrix>(Transpose(*bzS_[11])));
  }
  set(3, 3,
      std::unique_ptr<SparseMatrix>(Add(1.0, *K33, theta_zeta_, *JzMzJz)));

  // The zeta_o solver block: sparse part + the folded DtN.
  S22_op_ = std::make_unique<SumOperator>(bzS_[10].get(), 1.0,
                                          dtn_fold_.get(),
                                          1.0 / four_pi_G_, false, false);

  // Preconditioner matrices for the two potential blocks (shifted).
  prec22_mat_.reset(
      Add(1.0, *bzS_[10], shift_ / four_pi_G_, *M22));
  prec33_mat_.reset(
      Add(1.0, *bzS_[15], shift_ / four_pi_G_, *M33));
  prec22_ = std::make_unique<GSSmoother>(*prec22_mat_);
  prec33_ = std::make_unique<GSSmoother>(*prec33_mat_);
  prec11_ = std::make_unique<GSSmoother>(*bzS_[5]);
}

#ifdef MFEM_USE_MPI
void LinearQuasiStaticReferentialSelfGravitatingSlipProblem::AssembleBrokenBlocksPar(
    OperatorHandle& A) {
  MFEM_VERIFY(fluid_mu_gauge_,
              "LinearQuasiStaticReferentialSelfGravitatingSlipProblem: call "
              "SetFluidGauge() before the first Solve().");
  auto& map = *ref_rheology_->EquilibriumMapping();
  const real_t G_newton = G_;
  Array<int> empty;
  auto* pshadow_zf = dynamic_cast<ParFiniteElementSpace*>(
      shadow_zeta_fluid_.get());
  MFEM_VERIFY(pshadow_zf, "AssembleBrokenBlocksPar: parallel spaces.");

  // Fluid elastic + own-field gravity.
  OperatorHandle Aff(Operator::Hypre_ParCSR), Gf(Operator::Hypre_ParCSR);
  ParBilinearForm a_f(pfes_f_);
  {
    auto stiffness = ref_rheology_->MakeStiffness();
    stiffness->AddIntegrators(a_f, nullptr);
  }
  a_f.Assemble();
  a_f.Finalize();
  a_f.FormSystemMatrix(empty, Aff);
  ParBilinearForm g_f(pfes_f_);
  g_f.AddDomainIntegrator(new ReferentialGravityIntegrator(
      map, *grad_zeta0_fluid_, 1.0 / (2.0 * four_pi_G_)));
  g_f.Assemble();
  g_f.Finalize();
  g_f.FormSystemMatrix(empty, Gf);

  // Fluid a' coupling with the fluid's own potential.
  OperatorHandle Cf(Operator::Hypre_ParCSR);
  ParMixedBilinearForm c_f(pshadow_zf, pfes_f_);
  c_f.AddDomainIntegrator(new ReferentialGravityCouplingIntegrator(
      map, *grad_zeta0_fluid_, 1.0 / four_pi_G_));
  c_f.Assemble();
  c_f.Finalize();
  c_f.FormRectangularSystemMatrix(empty, empty, Cf);

  // Interface forms.
  auto B = NewSlipInterfaceMatrix(*pfes_, *pJ_, interface_marker_, *pi_, map);
  auto GS = NewSlipGravityInterfaceMatrix(*pfes_, *pfes_zs_solid_, *pJ_,
                                          *pJzsf_, interface_marker_,
                                          *grad_zeta0_shadow_, G_newton, map);
  if (gs_scale_ != 1.0) {
    for (auto* m : {GS.ss.get(), GS.sf.get(), GS.fs.get(), GS.ff.get(),
                    GS.vz_ss.get(), GS.vz_sf.get(), GS.vz_fs.get(),
                    GS.vz_ff.get()}) {
      *m *= gs_scale_;
    }
  }

  // Constraint kernels on the solid side, on true dofs.
  MappedBackgroundField bC(*grad_zeta0_shadow_, map);
  mfem::VectorCoefficient& b_use =
      b_override_ ? *b_override_ : static_cast<mfem::VectorCoefficient&>(bC);
  OuterProductCoefficient bbC(b_use, b_use);
  {
    Array<int> marker(interface_marker_);
    OperatorHandle H(Operator::Hypre_ParCSR);
    ParBilinearForm bn(pfes_);
    bn.AddBoundaryIntegrator(new BoundaryNormalNormalIntegrator(map), marker);
    bn.Assemble();
    bn.Finalize();
    bn.FormSystemMatrix(empty, H);
    pBn_ = std::make_unique<HypreParMatrix>(*H.As<HypreParMatrix>());

    OperatorHandle Hm(Operator::Hypre_ParCSR);
    ParBilinearForm mz(pfes_zs_solid_.get());
    mz.AddBoundaryIntegrator(new MassIntegrator(), marker);
    mz.Assemble();
    mz.Finalize();
    mz.FormSystemMatrix(empty, Hm);
    pMz_ = std::make_unique<HypreParMatrix>(*Hm.As<HypreParMatrix>());

    OperatorHandle Hp(Operator::Hypre_ParCSR);
    ParBilinearForm pb(pfes_);
    pb.AddBoundaryIntegrator(new VectorMassIntegrator(bbC), marker);
    pb.Assemble();
    pb.Finalize();
    pb.FormSystemMatrix(empty, Hp);
    pPb_ = std::make_unique<HypreParMatrix>(*Hp.As<HypreParMatrix>());

    OperatorHandle Hk(Operator::Hypre_ParCSR);
    ParMixedBilinearForm kb(pfes_zs_solid_.get(), pfes_);
    kb.AddBoundaryIntegrator(new BoundaryVectorScalarIntegrator(b_use),
                             marker);
    kb.Assemble();
    kb.Finalize();
    kb.FormRectangularSystemMatrix(empty, empty, Hk);
    pKvz_ = std::make_unique<HypreParMatrix>(*Hk.As<HypreParMatrix>());
  }
  op_Bn_ = pBn_.get();
  op_Mz_ = pMz_.get();
  op_Kvz_ = pKvz_.get();
  op_Pb_ = pPb_.get();

  // Poisson blocks per region and the DtN fold.
  std::unique_ptr<HypreParMatrix> K22, K33, M22, M33;
  {
    OperatorHandle H(Operator::Hypre_ParCSR), Hm(Operator::Hypre_ParCSR);
    ParBilinearForm k(pfes_zo_);
    k.AddDomainIntegrator(new TransformedDiffusionIntegrator(map));
    k.Assemble();
    k.Finalize();
    k.FormSystemMatrix(empty, H);
    K22 = std::make_unique<HypreParMatrix>(*H.As<HypreParMatrix>());
    *K22 *= 1.0 / four_pi_G_;
    ParBilinearForm m(pfes_zo_);
    m.AddDomainIntegrator(new MassIntegrator());
    m.Assemble();
    m.Finalize();
    m.FormSystemMatrix(empty, Hm);
    M22 = std::make_unique<HypreParMatrix>(*Hm.As<HypreParMatrix>());
  }
  {
    OperatorHandle H(Operator::Hypre_ParCSR), Hm(Operator::Hypre_ParCSR);
    ParBilinearForm k(pshadow_zf);
    k.AddDomainIntegrator(new TransformedDiffusionIntegrator(map));
    k.Assemble();
    k.Finalize();
    k.FormSystemMatrix(empty, H);
    K33 = std::make_unique<HypreParMatrix>(*H.As<HypreParMatrix>());
    *K33 *= 1.0 / four_pi_G_;
    ParBilinearForm m(pshadow_zf);
    m.AddDomainIntegrator(new MassIntegrator());
    m.Assemble();
    m.Finalize();
    m.FormSystemMatrix(empty, Hm);
    M33 = std::make_unique<HypreParMatrix>(*Hm.As<HypreParMatrix>());
  }
  dtn_fold_ = std::make_unique<RAPOperator>(*pPzo_, *dtn_op_, *pPzo_);

  // The fluid gauge penalty.
  {
    OperatorHandle H(Operator::Hypre_ParCSR);
    ConstantCoefficient eps_c(fluid_gauge_eps_);
    ProductCoefficient mu_eps(eps_c, *fluid_mu_gauge_);
    ProductCoefficient lambda_eps(-2.0 / dim_, mu_eps);
    IsotropicElasticTensorCoefficient Cdev(dim_, lambda_eps, mu_eps);
    auto& gmap = *ref_rheology_->EquilibriumMapping();
    ParBilinearForm qf(pfes_f_);
    // The covariant penalty (see the serial block).
    qf.AddDomainIntegrator(new ElasticTensorIntegrator(Cdev, gmap));
    qf.Assemble();
    qf.Finalize();
    qf.FormSystemMatrix(empty, H);
    pQf_ = std::make_unique<HypreParMatrix>(*H.As<HypreParMatrix>());
  }
  op_Qf_ = pQf_.get();

  // Physical blocks.
  auto A00 = std::make_unique<HypreParMatrix>(*A.As<HypreParMatrix>());
  AssembleExtensionFold();
  if (pext_EtGE_) {
    A00.reset(mfem::Add(1.0, *A00, 1.0, *pext_EtGE_));
  }
  A00.reset(mfem::Add(1.0, *A00, 1.0, *B.ss));
  A00.reset(mfem::Add(1.0, *A00, 1.0, *GS.ss));
  std::unique_ptr<HypreParMatrix> A10(mfem::Add(1.0, *B.fs, 1.0, *GS.fs));
  std::unique_ptr<HypreParMatrix> A01(A10->Transpose());
  std::unique_ptr<HypreParMatrix> A11(
      mfem::Add(1.0, *Aff.As<HypreParMatrix>(), 1.0,
                *Gf.As<HypreParMatrix>()));
  A11.reset(mfem::Add(1.0, *A11, 1.0, *B.ff));
  A11.reset(mfem::Add(1.0, *A11, 1.0, *GS.ff));
  const HypreParMatrix& C_solid =
      pext_C_total_ ? *pext_C_total_ : *C_.As<HypreParMatrix>();
  std::unique_ptr<HypreParMatrix> A02(
      ParMult(const_cast<HypreParMatrix*>(&C_solid), pPzo_.get()));
  {
    std::unique_ptr<HypreParMatrix> t(ParMult(GS.vz_ss.get(), pPos_.get()));
    A02.reset(mfem::Add(1.0, *A02, 1.0, *t));
  }
  auto A03 = std::make_unique<HypreParMatrix>(*GS.vz_sf);
  std::unique_ptr<HypreParMatrix> A12(ParMult(GS.vz_fs.get(), pPos_.get()));
  std::unique_ptr<HypreParMatrix> A13(
      mfem::Add(1.0, *Cf.As<HypreParMatrix>(), 1.0, *GS.vz_ff));

  // Penalty folds.
  std::unique_ptr<HypreParMatrix> BnJ(ParMult(pBn_.get(), pJ_.get()));
  std::unique_ptr<HypreParMatrix> JtBnJ(mfem::RAP(pBn_.get(), pJ_.get()));
  std::unique_ptr<HypreParMatrix> PbJ(ParMult(pPb_.get(), pJ_.get()));
  std::unique_ptr<HypreParMatrix> JtPbJ(mfem::RAP(pPb_.get(), pJ_.get()));
  std::unique_ptr<HypreParMatrix> KvzPos(ParMult(pKvz_.get(), pPos_.get()));
  std::unique_ptr<HypreParMatrix> KvzJz(ParMult(pKvz_.get(), pJzsf_.get()));
  std::unique_ptr<HypreParMatrix> JtKvzPos(
      ParMult(pJt_.get(), KvzPos.get()));
  std::unique_ptr<HypreParMatrix> JtKvzJz(ParMult(pJt_.get(), KvzJz.get()));
  std::unique_ptr<HypreParMatrix> MzPos(ParMult(pMz_.get(), pPos_.get()));
  std::unique_ptr<HypreParMatrix> MzJz(ParMult(pMz_.get(), pJzsf_.get()));
  std::unique_ptr<HypreParMatrix> PosMzPos(
      ParMult(pPosT_.get(), MzPos.get()));
  std::unique_ptr<HypreParMatrix> PosMzJz(ParMult(pPosT_.get(), MzJz.get()));
  std::unique_ptr<HypreParMatrix> JzMzJz(ParMult(pJzsfT_.get(), MzJz.get()));

  auto set = [&](int i, int j, std::unique_ptr<HypreParMatrix> m) {
    pbzS_[4 * i + j] = std::move(m);
  };
  {
    std::unique_ptr<HypreParMatrix> s(mfem::Add(1.0, *A00, theta_, *pBn_));
    s.reset(mfem::Add(1.0, *s, theta_zeta_, *pPb_));
    set(0, 0, std::move(s));
  }
  {
    std::unique_ptr<HypreParMatrix> s(mfem::Add(1.0, *A01, -theta_, *BnJ));
    s.reset(mfem::Add(1.0, *s, -theta_zeta_, *PbJ));
    set(0, 1, std::move(s));
    set(1, 0, std::unique_ptr<HypreParMatrix>(pbzS_[1]->Transpose()));
  }
  {
    std::unique_ptr<HypreParMatrix> s(mfem::Add(1.0, *A11, theta_, *JtBnJ));
    s.reset(mfem::Add(1.0, *s, theta_zeta_, *JtPbJ));
    pS11_noq_ = std::make_unique<HypreParMatrix>(*s);
    s.reset(mfem::Add(1.0, *s, 1.0, *pQf_));
    set(1, 1, std::move(s));
  }
  set(0, 2, std::unique_ptr<HypreParMatrix>(
                mfem::Add(1.0, *A02, -theta_zeta_, *KvzPos)));
  set(0, 3, std::unique_ptr<HypreParMatrix>(
                mfem::Add(1.0, *A03, theta_zeta_, *KvzJz)));
  set(1, 2, std::unique_ptr<HypreParMatrix>(
                mfem::Add(1.0, *A12, theta_zeta_, *JtKvzPos)));
  set(1, 3, std::unique_ptr<HypreParMatrix>(
                mfem::Add(1.0, *A13, -theta_zeta_, *JtKvzJz)));
  set(2, 0, std::unique_ptr<HypreParMatrix>(pbzS_[2]->Transpose()));
  set(3, 0, std::unique_ptr<HypreParMatrix>(pbzS_[3]->Transpose()));
  set(2, 1, std::unique_ptr<HypreParMatrix>(pbzS_[6]->Transpose()));
  set(3, 1, std::unique_ptr<HypreParMatrix>(pbzS_[7]->Transpose()));
  set(2, 2, std::unique_ptr<HypreParMatrix>(
                mfem::Add(1.0, *K22, theta_zeta_, *PosMzPos)));
  {
    auto s = std::make_unique<HypreParMatrix>(*PosMzJz);
    *s *= -theta_zeta_;
    set(2, 3, std::move(s));
    set(3, 2, std::unique_ptr<HypreParMatrix>(pbzS_[11]->Transpose()));
  }
  set(3, 3, std::unique_ptr<HypreParMatrix>(
                mfem::Add(1.0, *K33, theta_zeta_, *JzMzJz)));

  S22_op_ = std::make_unique<SumOperator>(pbzS_[10].get(), 1.0,
                                          dtn_fold_.get(),
                                          1.0 / four_pi_G_, false, false);

  pprec22_mat_.reset(
      mfem::Add(1.0, *pbzS_[10], shift_ / four_pi_G_, *M22));
  pprec33_mat_.reset(
      mfem::Add(1.0, *pbzS_[15], shift_ / four_pi_G_, *M33));
  {
    auto amg = std::make_unique<HypreBoomerAMG>(*pprec22_mat_);
    amg->SetPrintLevel(0);
    prec22_ = std::move(amg);
    auto amg3 = std::make_unique<HypreBoomerAMG>(*pprec33_mat_);
    amg3->SetPrintLevel(0);
    prec33_ = std::move(amg3);
    auto amg1 = std::make_unique<HypreBoomerAMG>(*pbzS_[5]);
    // Fluid and solid spaces share the ordering (checked at construction).
    detail::SetSystemsAMGOptions(*amg1, *fes_);
    amg1->SetPrintLevel(0);
    prec11_ = std::move(amg1);
  }
}
#endif

void LinearQuasiStaticReferentialSelfGravitatingSlipProblem::SetupSolverBroken(
    OperatorHandle& A) {
#ifdef MFEM_USE_MPI
  if (pfes_) {
    AssembleBrokenBlocksPar(A);
  } else
#endif
  {
    AssembleBrokenBlocks(A);
  }

  block_op4_ = std::make_unique<BlockOperator>(offsets4_);
  for (int i = 0; i < 4; i++) {
    for (int j = 0; j < 4; j++) {
      const Operator* op = nullptr;
      if (i == 2 && j == 2) {
        op = S22_op_.get();
      } else if (i == 1 && j == 1 && gauge_prec_only_) {
        // SetGaugePreconditionerOnly: clean fluid block in the
        // operator; prec11_ stays on the +Q_f matrix bzS_[5].
#ifdef MFEM_USE_MPI
        op = pfes_ ? static_cast<const Operator*>(pS11_noq_.get())
                   : static_cast<const Operator*>(S11_noq_.get());
#else
        op = S11_noq_.get();
#endif
      } else {
#ifdef MFEM_USE_MPI
        if (pfes_) {
          op = pbzS_[4 * i + j].get();
        } else
#endif
        {
          op = bzS_[4 * i + j].get();
        }
      }
      block_op4_->SetBlock(i, j, const_cast<Operator*>(op));
    }
  }

  {
    OperatorHandle S00h;
#ifdef MFEM_USE_MPI
    if (pfes_) {
      S00h.Reset(pbzS_[0].get(), false);
    } else
#endif
    {
      S00h.Reset(bzS_[0].get(), false);
    }
    prec_stale_ = true;
    SetupDefaultPreconditioner(S00h);
  }
  block_prec4_ = std::make_unique<BlockDiagonalPreconditioner>(offsets4_);
  block_prec4_->SetDiagonalBlock(0, prec_.get());
  block_prec4_->SetDiagonalBlock(1, prec11_.get());
  block_prec4_->SetDiagonalBlock(2, prec22_.get());
  block_prec4_->SetDiagonalBlock(3, prec33_.get());

#ifdef MFEM_USE_MPI
  if (pfes_) {
    minres4_ = std::make_unique<MINRESSolver>(pfes_->GetComm());
  } else
#endif
  {
    minres4_ = std::make_unique<MINRESSolver>();
  }
  projected_op4_ =
      std::make_unique<ProjectedOperator>(*block_op4_, *projector4_);
  minres4_->SetOperator(*projected_op4_);
  projected_prec4_ = std::make_unique<ProjectedSolver>(*projector4_);
  projected_prec4_->SetSolver(*block_prec4_);
  minres4_->SetPreconditioner(*projected_prec4_);
  minres4_->SetRelTol(rel_tol_);
  minres4_->SetAbsTol(0.0);
  minres4_->SetMaxIter(10000);
  minres4_->SetPrintLevel(print_level_);
  minres4_->iterative_mode = true;

  projected4_ = std::make_unique<ProjectedSolver>(*projector4_);
  projected4_->SetSolver(*minres4_);
  projected4_->iterative_mode = true;

  if (!X4_ || X4_->Size() != offsets4_.Last()) {
    X4_ = std::make_unique<BlockVector>(offsets4_);
    *X4_ = 0.0;
  }
  B4_ = std::make_unique<BlockVector>(offsets4_);
  w_al4_ = std::make_unique<BlockVector>(offsets4_);
  *w_al4_ = 0.0;
}

bool LinearQuasiStaticReferentialSelfGravitatingSlipProblem::SolveLinearSystemBroken(
    const Vector& B, Vector& X) {
  B4_->GetBlock(0) = B;
  B4_->GetBlock(1) = 0.0;
  op_Pzo_->MultTranspose(B_zeta_, B4_->GetBlock(2));
  B4_->GetBlock(3) = 0.0;
  if (dim_ == 2) {
    // Re-balance against the joint constant in the broken basis.
    const real_t mass = Dot(B4_->GetBlock(2), ones_o_) +
                        Dot(B4_->GetBlock(3), ones_f_);
    B4_->GetBlock(2).Add(-mass / outer_length_o_, L_outer_o_);
  }
  jump_history_.clear();
  zeta_jump_history_.clear();
  *w_al4_ = 0.0;
  const real_t norm_b = std::sqrt(Dot(*B4_, *B4_));
  if (norm_b == 0.0) {
    *X4_ = 0.0;
    X = 0.0;
    Zeta_true_ = 0.0;
    *u_f_ = 0.0;
    *zeta_o_gf_ = 0.0;
    *zeta_f_gf_ = 0.0;
    DistributePotential(Zeta_true_);
    return true;
  }
  // Augmented-Lagrangian iterations for BOTH interface constraints
  // (normal jump and scalar jump), interleaved with the Tikhonov
  // refinement of the fluid gauge. Inexact sweeps with geometric
  // tightening and the final sweep at full tolerance, exactly as in the
  // single-valued loop (see SolveLinearSystem).
  const real_t loose = std::max(sweep_loose_rel_, rel_tol_);
  const real_t decay =
      al_iterations_ > 2
          ? std::pow(rel_tol_ / loose, real_t{1} / real_t(al_iterations_ - 2))
          : rel_tol_ / loose;
  bool ok = true;
  int outer = 0;
  real_t N0 = 0.0;
  BlockVector rhs(offsets4_);
  Vector js(offsets4_[1]), tmp_s(offsets4_[1]), Bjs(offsets4_[1]);
  Vector gU(offsets4_[1]);
  Vector tmp_f(fes_f_->GetTrueVSize());
  const int nzs = op_Mz_->Height();
  Vector Z(nzs), rz(nzs), tmp_z(nzs);
  Vector tmp_zo(fes_zo_->GetTrueVSize());
  Vector tmp_zf(shadow_zeta_fluid_->GetTrueVSize());
  for (int k = 0; k < al_iterations_; k++) {
    const bool last = k == al_iterations_ - 1;
    const bool plateau = gauge_prec_only_ && gauge_plateau_ratio_ > 0.0;
    if (plateau) {
      // The stagnation stop replaces the sweep tolerance schedule
      // (see the single-valued loop).
      minres4_->SetRelTol(rel_tol_);
      minres4_->SetAbsTol(0.0);
    } else if (k == 0) {
      minres4_->SetRelTol(last ? rel_tol_ : loose);
      minres4_->SetAbsTol(0.0);
    } else {
      const real_t tol =
          last ? rel_tol_ : std::max(rel_tol_, loose * std::pow(decay, k));
      minres4_->SetAbsTol(tol * N0);
      minres4_->SetRelTol(0.0);
    }
    rhs = *B4_;
    rhs -= *w_al4_;
    if (!gauge_prec_only_) {
      // The interleaved Tikhonov term of the regularised solve; the
      // clean-operator mode has no eps bias to remove.
      op_Qf_->AddMult(X4_->GetBlock(1), rhs.GetBlock(1));
    }
    if (plateau) {
      bool conv = false;
      outer += PlateauMult(*projected4_, *minres4_, rhs, *X4_, conv);
      ok = conv && ok;
    } else {
      projected4_->Mult(rhs, *X4_);
      ok = minres4_->GetConverged() && ok;
      outer += minres4_->GetNumIterations();
    }
    if (k == 0) {
      N0 = minres4_->GetInitialNorm();
    }

    // Normal jump: js = u_s - J u_f.
    js = X4_->GetBlock(0);
    op_J_->Mult(X4_->GetBlock(1), tmp_s);
    js -= tmp_s;
    op_Bn_->Mult(js, Bjs);
    jump_history_.push_back(std::sqrt(std::abs(Dot(js, Bjs))));
    w_al4_->GetBlock(0).Add(theta_, Bjs);
    op_Jt_->Mult(Bjs, tmp_f);
    w_al4_->GetBlock(1).Add(-theta_, tmp_f);

    // Scalar jump: Z = Pos zo - Jz zf, U = js; the constraint energy
    // (c, c) = Z^T Mz Z - 2 U^T Kvz Z + U^T Pb U and its gradients.
    op_Pos_->Mult(X4_->GetBlock(2), Z);
    op_Jzsf_->Mult(X4_->GetBlock(3), tmp_z);
    Z -= tmp_z;
    op_Mz_->Mult(Z, rz);
    real_t cc = Dot(Z, rz);
    op_Kvz_->Mult(Z, gU);  // Kvz Z (solid-u dual)
    cc -= 2.0 * Dot(js, gU);
    op_Pb_->Mult(js, tmp_s);
    cc += Dot(js, tmp_s);
    zeta_jump_history_.push_back(std::sqrt(std::abs(cc)));
    // gU := Pb U - Kvz Z; rz := Mz Z - Kvz^T U.
    gU *= -1.0;
    gU += tmp_s;
    op_Kvz_->MultTranspose(js, tmp_z);
    rz -= tmp_z;
    w_al4_->GetBlock(0).Add(theta_zeta_, gU);
    op_Jt_->Mult(gU, tmp_f);
    w_al4_->GetBlock(1).Add(-theta_zeta_, tmp_f);
    op_PosT_->Mult(rz, tmp_zo);
    w_al4_->GetBlock(2).Add(theta_zeta_, tmp_zo);
    op_JzsfT_->Mult(rz, tmp_zf);
    w_al4_->GetBlock(3).Add(-theta_zeta_, tmp_zf);
  }
  outer_its_ = outer;
  NoteIterations(outer);

  X = X4_->GetBlock(0);
  u_f_->SetFromTrueDofs(X4_->GetBlock(1));
  zeta_o_gf_->SetFromTrueDofs(X4_->GetBlock(2));
  zeta_f_gf_->SetFromTrueDofs(X4_->GetBlock(3));
  DistributeBrokenPotential();
  return ok;
}

void LinearQuasiStaticReferentialSelfGravitatingSlipProblem::DistributeBrokenPotential() {
  // Compose the ball potential for the observables: fluid first, outer
  // second, so the (double-valued) interface trace takes the solid-side
  // value -- zeta1 is extension- and organisation-invariant only on the
  // solid region anyway.
#ifdef MFEM_USE_MPI
  if (pfes_) {
    auto* zf = dynamic_cast<ParGridFunction*>(zeta_f_gf_.get());
    auto* zo = dynamic_cast<ParGridFunction*>(zeta_o_gf_.get());
    auto* zb = dynamic_cast<ParGridFunction*>(zeta_.get());
    MFEM_VERIFY(zf && zo && zb, "DistributeBrokenPotential: parallel grids.");
    ParSubMesh::Transfer(*zf, *zb);
    ParSubMesh::Transfer(*zo, *zb);
  } else
#endif
  {
    SubMesh::Transfer(*zeta_f_gf_, *zeta_);
    SubMesh::Transfer(*zeta_o_gf_, *zeta_);
  }
  zeta_->GetTrueDofs(Zeta_true_);
  DistributePotential(Zeta_true_);
}

void LinearQuasiStaticReferentialSelfGravitatingSlipProblem::AssembleSlipBlocks(
    OperatorHandle& A) {
  MFEM_VERIFY(Ef_,
              "LinearQuasiStaticReferentialSelfGravitatingSlipProblem: call "
              "SetFluidExtension() before the first Solve().");
  MFEM_VERIFY(fluid_mu_gauge_,
              "LinearQuasiStaticReferentialSelfGravitatingSlipProblem: call "
              "SetFluidGauge() before the first Solve().");
  auto& map = *ref_rheology_->EquilibriumMapping();
  MFEM_VERIFY(map.IsIdentity(),
              "LinearQuasiStaticReferentialSelfGravitatingSlipProblem: the single-valued "
              "organisation assembles its gravity MISMATCH pieces at "
              "phi_e = id only; for a mapped background use the "
              "broken-zeta organisation (EnableBrokenZeta), which is "
              "assembled mapped throughout.");
  std::unique_ptr<SparseMatrix> Eft(Transpose(*Ef_));

  // Fluid elastic block with the fluid's own field: material + geometric
  // (the dictionary mu_b = pi is the rheology's business).
  BilinearForm a_f(fes_f_);
  {
    auto stiffness = ref_rheology_->MakeStiffness();
    stiffness->AddIntegrators(a_f, nullptr);
  }
  a_f.Assemble();
  a_f.Finalize();

  // Fluid-region a'' gravity with the extension field, folded: E^T G_F E.
  BilinearForm g_f(fes_f_);
  g_f.AddDomainIntegrator(new ReferentialGravityIntegrator(
      map, *grad_zeta0_fluid_, 1.0 / (2.0 * four_pi_G_)));
  g_f.Assemble();
  g_f.Finalize();
  std::unique_ptr<SparseMatrix> GfE(mfem::Mult(g_f.SpMat(), *Ef_));
  std::unique_ptr<SparseMatrix> EtGfE(mfem::Mult(*Eft, *GfE));

  // Fluid-region a' coupling with the extension field: E^T C_F.
  SubMeshMixedBilinearForm c_f(fes_zeta_, fes_f_);
  c_f.AddDomainIntegrator(new ReferentialGravityCouplingIntegrator(
      map, *grad_zeta0_fluid_, 1.0 / four_pi_G_));
  c_f.Assemble();
  std::unique_ptr<SparseMatrix> EtCf(mfem::Mult(*Eft, c_f.SpMat()));

  // The mismatch pieces, assembled at
  // phi_e = id: hence the IsIdentity guard above. K_c = int_Bf rho w .
  // grad zeta1.
  SubMeshMixedBilinearForm kc(fes_zeta_, fes_f_);
  kc.AddDomainIntegrator(new DomainVectorGradScalarIntegrator(*rho_));
  kc.Assemble();
  const SparseMatrix& Kc = kc.SpMat();
  std::unique_ptr<SparseMatrix> EtKc(mfem::Mult(*Eft, Kc));

  // The projected g0 field, its rho sym(D g0) mass matrix, and the
  // product-rule form G_c = int rho w . grad(g0 . u).
  g0_fluid_gf_ = detail::MakeGridFunction(fes_f_);
  g0_fluid_gf_->ProjectDiscCoefficient(*grad_zeta0_fluid_,
                                       GridFunction::ARITHMETIC);
  RhoSymJacobianCoefficient hess_c(*rho_, *g0_fluid_gf_);
  BilinearForm m_f(fes_f_);
  m_f.AddDomainIntegrator(new VectorMassIntegrator(hess_c));
  m_f.Assemble();
  m_f.Finalize();
  const SparseMatrix& Mt = m_f.SpMat();
  VectorGridFunctionCoefficient g0_c(g0_fluid_gf_.get());
  BilinearForm gc_f(fes_f_);
  gc_f.AddDomainIntegrator(new DomainVectorGradVectorIntegrator(g0_c, *rho_));
  gc_f.Assemble();
  gc_f.Finalize();
  const SparseMatrix& Gc = gc_f.SpMat();

  // Gravity-mismatch folds: the Hessian contribution
  //   w^T Mt w - 2 w^T (Gc - Mt) vtil,   w = u_f - E u_s, vtil = E u_s,
  // collapses to the blocks
  //   (1,1) += Mt,  (1,0) += -Gc E,  (0,0) += E^T (Gc + Gc^T - Mt) E.
  std::unique_ptr<SparseMatrix> GcE(mfem::Mult(Gc, *Ef_));
  std::unique_ptr<SparseMatrix> fold00;
  {
    std::unique_ptr<SparseMatrix> Gct(Transpose(Gc));
    std::unique_ptr<SparseMatrix> S1(Add(1.0, Gc, 1.0, *Gct));
    std::unique_ptr<SparseMatrix> S2(Add(1.0, *S1, -1.0, Mt));
    std::unique_ptr<SparseMatrix> SE(mfem::Mult(*S2, *Ef_));
    fold00.reset(mfem::Mult(*Eft, *SE));
  }

  // The interface pressure form B_Sigma and the constraint penalty
  // pieces theta [Bn, -Bn J; -J^T Bn, J^T Bn J].
  auto B = NewSlipInterfaceMatrix(*fes_, *J_, interface_marker_, *pi_, map);
  {
    Array<int> marker(interface_marker_);
    BilinearForm bn(fes_);
    bn.AddBoundaryIntegrator(new BoundaryNormalNormalIntegrator(map), marker);
    bn.Assemble();
    bn.Finalize();
    Bn_ = std::make_unique<SparseMatrix>(bn.SpMat());
  }
  std::unique_ptr<SparseMatrix> BnJ(mfem::Mult(*Bn_, *J_));
  std::unique_ptr<SparseMatrix> JtBn(Transpose(*BnJ));
  std::unique_ptr<SparseMatrix> JtBnJ(mfem::Mult(*Jt_, *BnJ));

  // The fluid gauge penalty eps Q (solver operator only).
  {
    ConstantCoefficient eps_c(fluid_gauge_eps_);
    ProductCoefficient mu_eps(eps_c, *fluid_mu_gauge_);
    ProductCoefficient lambda_eps(-2.0 / dim_, mu_eps);
    IsotropicElasticTensorCoefficient Cdev(dim_, lambda_eps, mu_eps);
    auto& gmap = *ref_rheology_->EquilibriumMapping();
    BilinearForm qf(fes_f_);
    // The covariant penalty: the pulled-back deviatoric tensor, so the
    // mapped problem's gauge is the pull-back of the unmapped one (the
    // identity map included, for one integrator class on both sides of
    // a change-of-variables identity).
    qf.AddDomainIntegrator(new ElasticTensorIntegrator(Cdev, gmap));
    qf.Assemble();
    qf.Finalize();
    Qf_ = std::make_unique<SparseMatrix>(qf.SpMat());
  }

  // Physical blocks. Solid row: base stiffness (with the vacuum-extension
  // fold, as the base SetupSolver would apply it) + the fluid folds + the
  // interface form.
  {
    auto acc = std::make_unique<SparseMatrix>(*A.As<SparseMatrix>());
    AssembleExtensionFold();
    if (ext_EtGE_) {
      acc.reset(Add(1.0, *acc, 1.0, *ext_EtGE_));
    }
    acc.reset(Add(1.0, *acc, 1.0, *EtGfE));
    acc.reset(Add(1.0, *acc, 1.0, *fold00));
    acc.reset(Add(1.0, *acc, 1.0, *B.ss));
    A00_ = std::move(acc);
  }
  {
    auto acc = std::make_unique<SparseMatrix>(*B.fs);
    acc.reset(Add(1.0, *acc, -1.0, *GcE));
    A10_ = std::move(acc);
    A01_.reset(Transpose(*A10_));
  }
  {
    auto acc = std::make_unique<SparseMatrix>(a_f.SpMat());
    acc.reset(Add(1.0, *acc, 1.0, Mt));
    acc.reset(Add(1.0, *acc, 1.0, *B.ff));
    A11_ = std::move(acc);
  }
  {
    const SparseMatrix& C_solid =
        ext_C_total_ ? *ext_C_total_ : *C_.As<SparseMatrix>();
    auto acc = std::make_unique<SparseMatrix>(C_solid);
    acc.reset(Add(1.0, *acc, 1.0, *EtCf));
    acc.reset(Add(1.0, *acc, -1.0, *EtKc));
    A02_ = std::move(acc);
    A20_.reset(Transpose(*A02_));
  }
  A12_ = std::make_unique<SparseMatrix>(Kc);
  A21_.reset(Transpose(*A12_));

  // Solver blocks: physical + penalty (+ eps Q on the fluid diagonal).
  S00_.reset(Add(1.0, *A00_, theta_, *Bn_));
  S10_.reset(Add(1.0, *A10_, -theta_, *JtBn));
  S01_.reset(Transpose(*S10_));
  {
    std::unique_ptr<SparseMatrix> acc(Add(1.0, *A11_, theta_, *JtBnJ));
    S11_noq_ = std::make_unique<SparseMatrix>(*acc);
    A11_solve_.reset(Add(1.0, *acc, 1.0, *Qf_));
  }

  op_A00_ = A00_.get();
  op_A01_ = A01_.get();
  op_A10_ = A10_.get();
  op_A11_ = A11_.get();
  op_A02_ = A02_.get();
  op_A20_ = A20_.get();
  op_A12_ = A12_.get();
  op_A21_ = A21_.get();
  op_S00_ = S00_.get();
  op_S01_ = S01_.get();
  op_S10_ = S10_.get();
  // SetGaugePreconditionerOnly: clean fluid block in the operator, the
  // +Q_f matrix stays under the smoother.
  op_S11_ = gauge_prec_only_ ? S11_noq_.get() : A11_solve_.get();
  op_Qf_ = Qf_.get();
  op_Bn_ = Bn_.get();
  prec11_ = std::make_unique<GSSmoother>(*A11_solve_);
}

#ifdef MFEM_USE_MPI
void LinearQuasiStaticReferentialSelfGravitatingSlipProblem::AssembleSlipBlocksPar(
    OperatorHandle& A) {
  MFEM_VERIFY(pEf_,
              "LinearQuasiStaticReferentialSelfGravitatingSlipProblem: call "
              "SetFluidExtension() before the first Solve().");
  MFEM_VERIFY(fluid_mu_gauge_,
              "LinearQuasiStaticReferentialSelfGravitatingSlipProblem: call "
              "SetFluidGauge() before the first Solve().");
  auto& map = *ref_rheology_->EquilibriumMapping();
  MFEM_VERIFY(map.IsIdentity(),
              "LinearQuasiStaticReferentialSelfGravitatingSlipProblem: the single-valued "
              "organisation assembles its gravity MISMATCH pieces at "
              "phi_e = id only; for a mapped background use the "
              "broken-zeta organisation (EnableBrokenZeta), which is "
              "assembled mapped throughout.");
  Array<int> empty;
  std::unique_ptr<HypreParMatrix> Eft(pEf_->Transpose());

  // Fluid elastic block with the fluid's own field.
  OperatorHandle Aff(Operator::Hypre_ParCSR);
  ParBilinearForm a_f(pfes_f_);
  {
    auto stiffness = ref_rheology_->MakeStiffness();
    stiffness->AddIntegrators(a_f, nullptr);
  }
  a_f.Assemble();
  a_f.Finalize();
  a_f.FormSystemMatrix(empty, Aff);

  // Fluid-region a'' gravity with the extension field, folded E^T G_F E.
  std::unique_ptr<HypreParMatrix> EtGfE;
  {
    OperatorHandle Gf(Operator::Hypre_ParCSR);
    ParBilinearForm g_f(pfes_f_);
    g_f.AddDomainIntegrator(new ReferentialGravityIntegrator(
        map, *grad_zeta0_fluid_, 1.0 / (2.0 * four_pi_G_)));
    g_f.Assemble();
    g_f.Finalize();
    g_f.FormSystemMatrix(empty, Gf);
    EtGfE.reset(mfem::RAP(Gf.As<HypreParMatrix>(), pEf_.get()));
  }

  // Fluid-region a' coupling with the extension field: E^T C_F.
  std::unique_ptr<HypreParMatrix> EtCf;
  {
    OperatorHandle Cf(Operator::Hypre_ParCSR);
    ParSubMeshMixedBilinearForm c_f(pfes_zeta_, pfes_f_);
    c_f.AddDomainIntegrator(new ReferentialGravityCouplingIntegrator(
        map, *grad_zeta0_fluid_, 1.0 / four_pi_G_));
    c_f.Assemble();
    c_f.FormRectangularSystemMatrix(empty, empty, Cf);
    EtCf.reset(ParMult(Eft.get(), Cf.As<HypreParMatrix>()));
  }

  // Mismatch coupling K_c (phi_e = id, as in serial).
  std::unique_ptr<HypreParMatrix> Kc, EtKc;
  {
    OperatorHandle KcH(Operator::Hypre_ParCSR);
    ParSubMeshMixedBilinearForm kc(pfes_zeta_, pfes_f_);
    kc.AddDomainIntegrator(new DomainVectorGradScalarIntegrator(*rho_));
    kc.Assemble();
    kc.FormRectangularSystemMatrix(empty, empty, KcH);
    Kc = std::make_unique<HypreParMatrix>(*KcH.As<HypreParMatrix>());
    EtKc.reset(ParMult(Eft.get(), Kc.get()));
  }

  // The projected g0 field and the two w-term matrices.
  g0_fluid_gf_ = detail::MakeGridFunction(fes_f_);
  g0_fluid_gf_->ProjectDiscCoefficient(*grad_zeta0_fluid_,
                                       GridFunction::ARITHMETIC);
  OperatorHandle Mt(Operator::Hypre_ParCSR), Gc(Operator::Hypre_ParCSR);
  RhoSymJacobianCoefficient hess_c(*rho_, *g0_fluid_gf_);
  ParBilinearForm m_f(pfes_f_);
  m_f.AddDomainIntegrator(new VectorMassIntegrator(hess_c));
  m_f.Assemble();
  m_f.Finalize();
  m_f.FormSystemMatrix(empty, Mt);
  VectorGridFunctionCoefficient g0_c(g0_fluid_gf_.get());
  ParBilinearForm gc_f(pfes_f_);
  gc_f.AddDomainIntegrator(new DomainVectorGradVectorIntegrator(g0_c, *rho_));
  gc_f.Assemble();
  gc_f.Finalize();
  gc_f.FormSystemMatrix(empty, Gc);

  // Gravity-mismatch folds, as in serial:
  //   (1,1) += Mt, (1,0) += -Gc E, (0,0) += E^T (Gc + Gc^T - Mt) E.
  std::unique_ptr<HypreParMatrix> GcE(
      ParMult(Gc.As<HypreParMatrix>(), pEf_.get()));
  std::unique_ptr<HypreParMatrix> fold00;
  {
    std::unique_ptr<HypreParMatrix> Gct(Gc.As<HypreParMatrix>()->Transpose());
    std::unique_ptr<HypreParMatrix> S1(
        mfem::Add(1.0, *Gc.As<HypreParMatrix>(), 1.0, *Gct));
    std::unique_ptr<HypreParMatrix> S2(
        mfem::Add(1.0, *S1, -1.0, *Mt.As<HypreParMatrix>()));
    std::unique_ptr<HypreParMatrix> EtS2(ParMult(Eft.get(), S2.get()));
    fold00.reset(ParMult(EtS2.get(), pEf_.get()));
  }

  // The interface pressure form and the constraint penalty pieces.
  auto B = NewSlipInterfaceMatrix(*pfes_, *pJ_, interface_marker_, *pi_, map);
  {
    OperatorHandle BnH(Operator::Hypre_ParCSR);
    Array<int> marker(interface_marker_);
    ParBilinearForm bn(pfes_);
    bn.AddBoundaryIntegrator(new BoundaryNormalNormalIntegrator(map), marker);
    bn.Assemble();
    bn.Finalize();
    bn.FormSystemMatrix(empty, BnH);
    pBn_ = std::make_unique<HypreParMatrix>(*BnH.As<HypreParMatrix>());
  }
  std::unique_ptr<HypreParMatrix> BnJ(ParMult(pBn_.get(), pJ_.get()));
  std::unique_ptr<HypreParMatrix> JtBn(BnJ->Transpose());
  std::unique_ptr<HypreParMatrix> JtBnJ(mfem::RAP(pBn_.get(), pJ_.get()));

  // The fluid gauge penalty eps Q.
  {
    OperatorHandle QfH(Operator::Hypre_ParCSR);
    ConstantCoefficient eps_c(fluid_gauge_eps_);
    ProductCoefficient mu_eps(eps_c, *fluid_mu_gauge_);
    ProductCoefficient lambda_eps(-2.0 / dim_, mu_eps);
    IsotropicElasticTensorCoefficient Cdev(dim_, lambda_eps, mu_eps);
    auto& gmap = *ref_rheology_->EquilibriumMapping();
    ParBilinearForm qf(pfes_f_);
    // The covariant penalty (see the serial block).
    qf.AddDomainIntegrator(new ElasticTensorIntegrator(Cdev, gmap));
    qf.Assemble();
    qf.Finalize();
    qf.FormSystemMatrix(empty, QfH);
    pQf_ = std::make_unique<HypreParMatrix>(*QfH.As<HypreParMatrix>());
  }

  // Physical blocks (solid row with the vacuum-extension fold as the
  // base SetupSolver would apply it), then the solver blocks.
  {
    std::unique_ptr<HypreParMatrix> acc(
        mfem::Add(1.0, *A.As<HypreParMatrix>(), 1.0, *EtGfE));
    AssembleExtensionFold();
    if (pext_EtGE_) {
      acc.reset(mfem::Add(1.0, *acc, 1.0, *pext_EtGE_));
    }
    acc.reset(mfem::Add(1.0, *acc, 1.0, *fold00));
    pA00_.reset(mfem::Add(1.0, *acc, 1.0, *B.ss));
  }
  {
    std::unique_ptr<HypreParMatrix> acc(mfem::Add(1.0, *B.fs, -1.0, *GcE));
    pA10_ = std::move(acc);
    pA01_.reset(pA10_->Transpose());
  }
  {
    std::unique_ptr<HypreParMatrix> acc(
        mfem::Add(1.0, *Aff.As<HypreParMatrix>(), 1.0,
                  *Mt.As<HypreParMatrix>()));
    pA11_.reset(mfem::Add(1.0, *acc, 1.0, *B.ff));
  }
  {
    const HypreParMatrix& C_solid =
        pext_C_total_ ? *pext_C_total_ : *C_.As<HypreParMatrix>();
    std::unique_ptr<HypreParMatrix> acc(mfem::Add(1.0, C_solid, 1.0, *EtCf));
    pA02_.reset(mfem::Add(1.0, *acc, -1.0, *EtKc));
    pA20_.reset(pA02_->Transpose());
  }
  pA12_ = std::move(Kc);
  pA21_.reset(pA12_->Transpose());

  pS00_.reset(mfem::Add(1.0, *pA00_, theta_, *pBn_));
  pS10_.reset(mfem::Add(1.0, *pA10_, -theta_, *JtBn));
  pS01_.reset(pS10_->Transpose());
  {
    std::unique_ptr<HypreParMatrix> acc(
        mfem::Add(1.0, *pA11_, theta_, *JtBnJ));
    pS11_noq_ = std::make_unique<HypreParMatrix>(*acc);
    pA11_solve_.reset(mfem::Add(1.0, *acc, 1.0, *pQf_));
  }

  op_A00_ = pA00_.get();
  op_A01_ = pA01_.get();
  op_A10_ = pA10_.get();
  op_A11_ = pA11_.get();
  op_A02_ = pA02_.get();
  op_A20_ = pA20_.get();
  op_A12_ = pA12_.get();
  op_A21_ = pA21_.get();
  op_S00_ = pS00_.get();
  op_S01_ = pS01_.get();
  op_S10_ = pS10_.get();
  // SetGaugePreconditionerOnly: clean fluid block in the operator.
  op_S11_ = gauge_prec_only_ ? pS11_noq_.get() : pA11_solve_.get();
  op_Qf_ = pQf_.get();
  op_Bn_ = pBn_.get();
  {
    auto amg = std::make_unique<HypreBoomerAMG>(*pA11_solve_);
    // Fluid and solid spaces share the ordering (checked at construction).
    detail::SetSystemsAMGOptions(*amg, *fes_);
    amg->SetPrintLevel(0);
    prec11_ = std::move(amg);
  }
}
#endif

void LinearQuasiStaticReferentialSelfGravitatingSlipProblem::SetupSolver(OperatorHandle& A) {
  MFEM_VERIFY(rheology_->SymmetricStiffness(),
              "LinearQuasiStaticReferentialSelfGravitatingSlipProblem: not "
              "built for a stiffness that is not symmetric (its solves are "
              "by MINRES).");
  if (broken_zeta_) {
    SetupSolverBroken(A);
    return;
  }
#ifdef MFEM_USE_MPI
  if (pfes_) {
    AssembleSlipBlocksPar(A);
  } else
#endif
  {
    AssembleSlipBlocks(A);
  }

  block_op3_ = std::make_unique<BlockOperator>(offsets3_);
  block_op3_->SetBlock(0, 0, const_cast<Operator*>(op_S00_));
  block_op3_->SetBlock(0, 1, const_cast<Operator*>(op_S01_));
  block_op3_->SetBlock(1, 0, const_cast<Operator*>(op_S10_));
  block_op3_->SetBlock(1, 1, const_cast<Operator*>(op_S11_));
  block_op3_->SetBlock(0, 2, const_cast<Operator*>(op_A02_));
  block_op3_->SetBlock(2, 0, const_cast<Operator*>(op_A20_));
  block_op3_->SetBlock(1, 2, const_cast<Operator*>(op_A12_));
  block_op3_->SetBlock(2, 1, const_cast<Operator*>(op_A21_));
  block_op3_->SetBlock(2, 2, const_cast<Operator*>(A_zeta_));

  // Block-diagonal preconditioner: the base class's default on the solid
  // solver block (GS serial, elasticity BoomerAMG parallel), GS/AMG on
  // the fluid block (built by the assembly path), the shifted mapped
  // Laplacian on the potential.
  {
    OperatorHandle S00h;
#ifdef MFEM_USE_MPI
    if (pfes_) {
      S00h.Reset(pS00_.get(), false);
    } else
#endif
    {
      S00h.Reset(S00_.get(), false);
    }
    prec_stale_ = true;  // the solver block changes with every assembly
    SetupDefaultPreconditioner(S00h);
  }
  block_prec3_ = std::make_unique<BlockDiagonalPreconditioner>(offsets3_);
  block_prec3_->SetDiagonalBlock(0, prec_.get());
  block_prec3_->SetDiagonalBlock(1, prec11_.get());
  block_prec3_->SetDiagonalBlock(2, prec_zeta_.get());

#ifdef MFEM_USE_MPI
  if (pfes_) {
    minres3_ = std::make_unique<MINRESSolver>(pfes_->GetComm());
  } else
#endif
  {
    minres3_ = std::make_unique<MINRESSolver>();
  }
  projected_op3_ =
      std::make_unique<ProjectedOperator>(*block_op3_, *projector3_);
  minres3_->SetOperator(*projected_op3_);
  projected_prec3_ = std::make_unique<ProjectedSolver>(*projector3_);
  projected_prec3_->SetSolver(*block_prec3_);
  minres3_->SetPreconditioner(*projected_prec3_);
  minres3_->SetRelTol(rel_tol_);
  minres3_->SetAbsTol(0.0);
  minres3_->SetMaxIter(10000);
  minres3_->SetPrintLevel(print_level_);
  minres3_->iterative_mode = true;

  projected3_ = std::make_unique<ProjectedSolver>(*projector3_);
  projected3_->SetSolver(*minres3_);
  projected3_->iterative_mode = true;

  if (!X3_ || X3_->Size() != offsets3_.Last()) {
    X3_ = std::make_unique<BlockVector>(offsets3_);
    *X3_ = 0.0;
  }
  B3_ = std::make_unique<BlockVector>(offsets3_);
  w_al_ = std::make_unique<BlockVector>(offsets3_);
  *w_al_ = 0.0;

  if (kkt_) {
    SetupSolverKKT(A);
  }
}

bool LinearQuasiStaticReferentialSelfGravitatingSlipProblem::SolveLinearSystem(
    const Vector& B, Vector& X) {
  MFEM_VERIFY(!RigidPartners(),
              "SetRigidPartners: not built for the slip class.");
  if (broken_zeta_) {
    return SolveLinearSystemBroken(B, X);
  }
  if (kkt_) {
    return SolveLinearSystemKKT(B, X);
  }
  B3_->GetBlock(0) = B;
  B3_->GetBlock(1) = 0.0;
  B3_->GetBlock(2) = B_zeta_;
  jump_history_.clear();
  *w_al_ = 0.0;
  const real_t norm_b = std::sqrt(Dot(*B3_, *B3_));
  if (norm_b == 0.0) {
    *X3_ = 0.0;
    X = 0.0;
    Zeta_true_ = 0.0;
    *u_f_ = 0.0;
    DistributePotential(Zeta_true_);
    return true;
  }
  // Augmented-Lagrangian iterations for the normal-jump constraint,
  // interleaved with the Tikhonov refinement of the fluid gauge:
  //   S U_{k+1} = F - w_k + eps Q u_{f,k},   w_{k+1} = w_k + theta P U.
  //
  // Inexact sweeps: an
  // early sweep need only be solved roughly (the next multiplier update
  // perturbs the right-hand side anyway), so the inner tolerance
  // tightens geometrically from `loose` to the full rel_tol_ across the
  // sweeps, and the final sweep always runs at the full tolerance. The
  // tolerance must NOT follow the measured jump (it cannot fall below
  // the solver-error floor the loose tolerance itself sets - a
  // deadlock), and the late accurate sweeps let the AL contraction wash
  // out the early sweeps' multiplier error. Warm-started sweeps use an
  // ABSOLUTE target anchored to the first sweep's initial residual in
  // the solver's own norm (a relative one would chase each sweep's
  // shrinking initial residual). Every requested sweep runs: there is no
  // early exit on the measured jump, as each sweep is a multiplier
  // update the AL contraction needs. Inexact mode (SetSweepTolerance):
  // loose <= rel_tol_ means every sweep runs at the full tolerance (the
  // default).
  const real_t loose = std::max(sweep_loose_rel_, rel_tol_);
  const real_t decay =
      al_iterations_ > 2
          ? std::pow(rel_tol_ / loose, real_t{1} / real_t(al_iterations_ - 2))
          : rel_tol_ / loose;
  bool ok = true;
  int outer = 0;
  real_t N0 = 0.0;
  BlockVector rhs(offsets3_);
  Vector js(offsets3_[1]), tmp_s(offsets3_[1]), Bjs(offsets3_[1]);
  Vector tmp_f(fes_f_->GetTrueVSize());
  for (int k = 0; k < al_iterations_; k++) {
    const bool last = k == al_iterations_ - 1;
    const bool plateau = gauge_prec_only_ && gauge_plateau_ratio_ > 0.0;
    if (plateau) {
      // The stagnation stop replaces the sweep tolerance schedule: one
      // tight cap, the plateau fires first where one exists.
      minres3_->SetRelTol(rel_tol_);
      minres3_->SetAbsTol(0.0);
    } else if (k == 0) {
      minres3_->SetRelTol(last ? rel_tol_ : loose);
      minres3_->SetAbsTol(0.0);
    } else {
      const real_t tol =
          last ? rel_tol_ : std::max(rel_tol_, loose * std::pow(decay, k));
      minres3_->SetAbsTol(tol * N0);
      minres3_->SetRelTol(0.0);
    }
    rhs = *B3_;
    rhs -= *w_al_;
    if (!gauge_prec_only_) {
      // The interleaved Tikhonov term of the regularised solve; the
      // clean-operator mode has no eps bias to remove.
      op_Qf_->AddMult(X3_->GetBlock(1), rhs.GetBlock(1));
    }
    if (plateau) {
      bool conv = false;
      outer += PlateauMult(*projected3_, *minres3_, rhs, *X3_, conv);
      ok = conv && ok;
    } else {
      projected3_->Mult(rhs, *X3_);
      ok = minres3_->GetConverged() && ok;
      outer += minres3_->GetNumIterations();
    }
    if (k == 0) {
      N0 = minres3_->GetInitialNorm();
    }

    // js = u_s - J u_f; w += theta [Bn js; -J^T Bn js].
    js = X3_->GetBlock(0);
    op_J_->Mult(X3_->GetBlock(1), tmp_s);
    js -= tmp_s;
    op_Bn_->Mult(js, Bjs);
    jump_history_.push_back(std::sqrt(std::abs(Dot(js, Bjs))));
    w_al_->GetBlock(0).Add(theta_, Bjs);
    op_Jt_->Mult(Bjs, tmp_f);
    w_al_->GetBlock(1).Add(-theta_, tmp_f);
  }
  outer_its_ = outer;
  NoteIterations(outer);

  X = X3_->GetBlock(0);
  Zeta_true_ = X3_->GetBlock(2);
  u_f_->SetFromTrueDofs(X3_->GetBlock(1));
  DistributePotential(Zeta_true_);
  return ok;
}

namespace {

// The KKT constraint blocks: with N the (u test x scalar trial) kernel
// oint lam (nu . v) dS and R the restriction to the interface dofs,
// forward mode gives lam = sign * R N^T (pre x) and transpose mode
// u = sign * post(N E x). The four blocks of [S, C^T; C, 0] are the
// (pre = J / post = J^T, sign) combinations, exact adjoint pairs by
// construction.
class RestrictedNormalTrace : public Operator {
 public:
  RestrictedNormalTrace(const Operator& N, const Array<int>& dofs,
                        const Operator* other, real_t sign, bool transpose)
      : Operator(transpose ? (other ? other->Height() : N.Height())
                           : dofs.Size(),
                 transpose ? dofs.Size()
                           : (other ? other->Width() : N.Height())),
        N_(&N),
        dofs_(&dofs),
        other_(other),
        sign_(sign),
        transpose_(transpose),
        full_(N.Width()),
        u_(N.Height()) {}

  void Mult(const Vector& x, Vector& y) const override {
    if (transpose_) {
      full_ = 0.0;
      for (int i = 0; i < dofs_->Size(); i++) {
        full_((*dofs_)[i]) = x(i);
      }
      if (other_) {
        N_->Mult(full_, u_);
        other_->Mult(u_, y);
      } else {
        N_->Mult(full_, y);
      }
    } else {
      if (other_) {
        other_->Mult(x, u_);
        N_->MultTranspose(u_, full_);
      } else {
        N_->MultTranspose(x, full_);
      }
      for (int i = 0; i < dofs_->Size(); i++) {
        y(i) = sign_ * full_((*dofs_)[i]);
      }
      return;
    }
    y *= sign_;
  }

 private:
  const Operator* N_;
  const Array<int>* dofs_;
  const Operator* other_;
  real_t sign_;
  bool transpose_;
  mutable Vector full_, u_;
};

// Diagonal preconditioner of the multiplier block (theta-scaled lumped
// interface mass: the Schur complement of the theta-augmented system is
// spectrally close to M_Sigma / theta).
class DiagonalScaleSolver : public Solver {
 public:
  explicit DiagonalScaleSolver(const Vector& scale)
      : Solver(scale.Size()), d_(scale) {}
  void SetOperator(const Operator&) override {}
  void Mult(const Vector& x, Vector& y) const override {
    y.SetSize(x.Size());
    for (int i = 0; i < x.Size(); i++) {
      y(i) = d_(i) * x(i);
    }
  }

 private:
  Vector d_;
};

}  // namespace

void LinearQuasiStaticReferentialSelfGravitatingSlipProblem::EnableKKT(
    FiniteElementSpace* fes_scalar_solid) {
  MFEM_VERIFY(!broken_zeta_,
              "EnableKKT: single-valued organisation only (mutually "
              "exclusive with EnableBrokenZeta).");
  MFEM_VERIFY(!gauge_prec_only_,
              "EnableKKT: incompatible with SetGaugePreconditionerOnly "
              "(the KKT augmented blocks are not split).");
  MFEM_VERIFY(fes_scalar_solid, "EnableKKT: a scalar space is required.");
  kkt_ = true;
  fes_lam_ = fes_scalar_solid;
}

void LinearQuasiStaticReferentialSelfGravitatingSlipProblem::SetupSolverKKT(
    OperatorHandle&) {
  auto& map = *ref_rheology_->EquilibriumMapping();

  // The constraint kernel N (Nanson-exact flux form: covariant by
  // construction) and the multiplier's interface dof list.
#ifdef MFEM_USE_MPI
  if (pfes_) {
    auto* plam = dynamic_cast<ParFiniteElementSpace*>(fes_lam_);
    MFEM_VERIFY(plam,
                "EnableKKT: a parallel problem needs a parallel scalar "
                "space.");
    ParMixedBilinearForm n(plam, pfes_);
    n.AddBoundaryIntegrator(new BoundaryNormalScalarIntegrator(map),
                            interface_marker_);
    n.Assemble();
    n.Finalize();
    pNlam_.reset(n.ParallelAssemble());
    op_Nlam_ = pNlam_.get();
  } else
#endif
  {
    MixedBilinearForm n(fes_lam_, fes_);
    n.AddBoundaryIntegrator(new BoundaryNormalScalarIntegrator(map),
                            interface_marker_);
    n.Assemble();
    n.Finalize();
    Nlam_ = std::make_unique<SparseMatrix>(n.SpMat());
    op_Nlam_ = Nlam_.get();
  }
  fes_lam_->GetEssentialTrueDofs(interface_marker_, lam_dofs_);
  const int nlam = lam_dofs_.Size();

  // theta-scaled lumped interface mass of the multiplier space.
  Vector mdiag;
#ifdef MFEM_USE_MPI
  if (pfes_) {
    auto* plam = static_cast<ParFiniteElementSpace*>(fes_lam_);
    ParBilinearForm m(plam);
    m.AddBoundaryIntegrator(new MassIntegrator(), interface_marker_);
    m.Assemble();
    m.Finalize();
    std::unique_ptr<HypreParMatrix> M(m.ParallelAssemble());
    SparseMatrix d;
    M->GetDiag(d);
    d.GetDiag(mdiag);
  } else
#endif
  {
    BilinearForm m(fes_lam_);
    m.AddBoundaryIntegrator(new MassIntegrator(), interface_marker_);
    m.Assemble();
    m.Finalize();
    m.SpMat().GetDiag(mdiag);
  }
  // The Schur complement of the theta-augmented system is spectrally
  // close to M_Sigma / theta, so the preconditioner applies its inverse:
  // theta * M_lumped^{-1}.
  lam_mass_diag_.SetSize(nlam);
  for (int i = 0; i < nlam; i++) {
    lam_mass_diag_(i) = theta_ / mdiag(lam_dofs_[i]);
  }
  prec_lam_ = std::make_unique<DiagonalScaleSolver>(lam_mass_diag_);

  // Consistent augmentation: the solver blocks carry theta * N Mhat^{-1}
  // N^T in place of theta * Bn — the same kernel as the constraint row,
  // so the Schur complement clusters at M_lam / theta (Golub–Greif) and
  // prec_lam_ matches it. D = 1/mhat on the interface dofs (N's other
  // columns are zero, so D elsewhere is irrelevant).
  const mfem::Operator* op_SK00 = nullptr;
  const mfem::Operator* op_SK01 = nullptr;
  const mfem::Operator* op_SK10 = nullptr;
  const mfem::Operator* op_SK11 = nullptr;
#ifdef MFEM_USE_MPI
  if (pfes_) {
    auto* plam = static_cast<ParFiniteElementSpace*>(fes_lam_);
    Vector dinv(plam->GetTrueVSize());
    dinv = 0.0;
    for (int i = 0; i < nlam; i++) {
      dinv(lam_dofs_[i]) = 1.0 / mdiag(lam_dofs_[i]);
    }
    std::unique_ptr<HypreParMatrix> Nt(pNlam_->Transpose());
    Nt->ScaleRows(dinv);
    std::unique_ptr<HypreParMatrix> W(ParMult(pNlam_.get(), Nt.get()));
    pSK00_.reset(mfem::Add(1.0, *pA00_, theta_, *W));
    std::unique_ptr<HypreParMatrix> WJ(ParMult(W.get(), pJ_.get()));
    pSK01_.reset(mfem::Add(1.0, *pA01_, -theta_, *WJ));
    pSK10_.reset(pSK01_->Transpose());
    std::unique_ptr<HypreParMatrix> JtWJ(mfem::RAP(W.get(), pJ_.get()));
    std::unique_ptr<HypreParMatrix> acc(
        mfem::Add(1.0, *pA11_, theta_, *JtWJ));
    pSK11_.reset(mfem::Add(1.0, *acc, 1.0, *pQf_));
    op_SK00 = pSK00_.get();
    op_SK01 = pSK01_.get();
    op_SK10 = pSK10_.get();
    op_SK11 = pSK11_.get();
    auto amg = std::make_unique<HypreBoomerAMG>(*pSK11_);
    // Fluid and solid spaces share the ordering (checked at construction).
    detail::SetSystemsAMGOptions(*amg, *fes_);
    amg->SetPrintLevel(0);
    prec11_kkt_ = std::move(amg);
  } else
#endif
  {
    Vector dinv(fes_lam_->GetTrueVSize());
    dinv = 0.0;
    for (int i = 0; i < nlam; i++) {
      dinv(lam_dofs_[i]) = 1.0 / mdiag(lam_dofs_[i]);
    }
    std::unique_ptr<SparseMatrix> Nt(Transpose(*Nlam_));
    Nt->ScaleRows(dinv);
    std::unique_ptr<SparseMatrix> W(mfem::Mult(*Nlam_, *Nt));
    SK00_.reset(Add(1.0, *A00_, theta_, *W));
    std::unique_ptr<SparseMatrix> WJ(mfem::Mult(*W, *J_));
    SK01_.reset(Add(1.0, *A01_, -theta_, *WJ));
    SK10_.reset(Transpose(*SK01_));
    std::unique_ptr<SparseMatrix> JtWJ(mfem::Mult(*Jt_, *WJ));
    std::unique_ptr<SparseMatrix> acc(Add(1.0, *A11_, theta_, *JtWJ));
    SK11_.reset(Add(1.0, *acc, 1.0, *Qf_));
    op_SK00 = SK00_.get();
    op_SK01 = SK01_.get();
    op_SK10 = SK10_.get();
    op_SK11 = SK11_.get();
    prec11_kkt_ = std::make_unique<GSSmoother>(*SK11_);
  }
  {
    // The displacement-block preconditioner is rebuilt on the
    // consistently augmented block (the 3-block solver is unused in
    // KKT mode).
    OperatorHandle SK00h;
#ifdef MFEM_USE_MPI
    if (pfes_) {
      SK00h.Reset(pSK00_.get(), false);
    } else
#endif
    {
      SK00h.Reset(SK00_.get(), false);
    }
    prec_stale_ = true;
    SetupDefaultPreconditioner(SK00h);
  }

  offsets_kkt_.SetSize(5);
  offsets_kkt_[0] = 0;
  offsets_kkt_[1] = offsets3_[1] - offsets3_[0];
  offsets_kkt_[2] = offsets3_[2] - offsets3_[1];
  offsets_kkt_[3] = offsets3_[3] - offsets3_[2];
  offsets_kkt_[4] = nlam;
  offsets_kkt_.PartialSum();

  kkt_ops_.clear();
  kkt_ops_.push_back(std::make_unique<RestrictedNormalTrace>(
      *op_Nlam_, lam_dofs_, nullptr, 1.0, false));  // (3,0)
  kkt_ops_.push_back(std::make_unique<RestrictedNormalTrace>(
      *op_Nlam_, lam_dofs_, op_J_, -1.0, false));  // (3,1)
  kkt_ops_.push_back(std::make_unique<RestrictedNormalTrace>(
      *op_Nlam_, lam_dofs_, nullptr, 1.0, true));  // (0,3)
  kkt_ops_.push_back(std::make_unique<RestrictedNormalTrace>(
      *op_Nlam_, lam_dofs_, op_Jt_, -1.0, true));  // (1,3)

  block_op_kkt_ = std::make_unique<BlockOperator>(offsets_kkt_);
  block_op_kkt_->SetBlock(0, 0, const_cast<Operator*>(op_SK00));
  block_op_kkt_->SetBlock(0, 1, const_cast<Operator*>(op_SK01));
  block_op_kkt_->SetBlock(1, 0, const_cast<Operator*>(op_SK10));
  block_op_kkt_->SetBlock(1, 1, const_cast<Operator*>(op_SK11));
  block_op_kkt_->SetBlock(0, 2, const_cast<Operator*>(op_A02_));
  block_op_kkt_->SetBlock(2, 0, const_cast<Operator*>(op_A20_));
  block_op_kkt_->SetBlock(1, 2, const_cast<Operator*>(op_A12_));
  block_op_kkt_->SetBlock(2, 1, const_cast<Operator*>(op_A21_));
  block_op_kkt_->SetBlock(2, 2, const_cast<Operator*>(A_zeta_));
  block_op_kkt_->SetBlock(3, 0, kkt_ops_[0].get());
  block_op_kkt_->SetBlock(3, 1, kkt_ops_[1].get());
  block_op_kkt_->SetBlock(0, 3, kkt_ops_[2].get());
  block_op_kkt_->SetBlock(1, 3, kkt_ops_[3].get());

  // Null pairs: the three-block pairs with a zero multiplier component.
#ifdef MFEM_USE_MPI
  if (pfes_) {
    projector_kkt_ = std::make_unique<NullSpaceProjector>(pfes_->GetComm());
  } else
#endif
  {
    projector_kkt_ = std::make_unique<NullSpaceProjector>();
  }
  {
    BlockVector nb(offsets_kkt_);
    for (int i = 0; i < projector3_->Size(); i++) {
      nb = 0.0;
      Vector sub(nb.GetData(), offsets3_.Last());
      sub = projector3_->Basis(i);
      projector_kkt_->Add(nb);
    }
  }

  block_prec_kkt_ =
      std::make_unique<BlockDiagonalPreconditioner>(offsets_kkt_);
  block_prec_kkt_->SetDiagonalBlock(0, prec_.get());
  block_prec_kkt_->SetDiagonalBlock(1, prec11_kkt_.get());
  block_prec_kkt_->SetDiagonalBlock(2, prec_zeta_.get());
  block_prec_kkt_->SetDiagonalBlock(3, prec_lam_.get());

#ifdef MFEM_USE_MPI
  if (pfes_) {
    minres_kkt_ = std::make_unique<MINRESSolver>(pfes_->GetComm());
  } else
#endif
  {
    minres_kkt_ = std::make_unique<MINRESSolver>();
  }
  projected_op_kkt_ =
      std::make_unique<ProjectedOperator>(*block_op_kkt_, *projector_kkt_);
  minres_kkt_->SetOperator(*projected_op_kkt_);
  projected_prec_kkt_ = std::make_unique<ProjectedSolver>(*projector_kkt_);
  projected_prec_kkt_->SetSolver(*block_prec_kkt_);
  minres_kkt_->SetPreconditioner(*projected_prec_kkt_);
  minres_kkt_->SetRelTol(rel_tol_);
  minres_kkt_->SetAbsTol(0.0);
  minres_kkt_->SetMaxIter(30000);
  minres_kkt_->SetPrintLevel(print_level_);
  minres_kkt_->iterative_mode = true;

  projected_kkt_ = std::make_unique<ProjectedSolver>(*projector_kkt_);
  projected_kkt_->SetSolver(*minres_kkt_);
  projected_kkt_->iterative_mode = true;

  if (!Xk_ || Xk_->Size() != offsets_kkt_.Last()) {
    Xk_ = std::make_unique<BlockVector>(offsets_kkt_);
    *Xk_ = 0.0;
  }
  Bk_ = std::make_unique<BlockVector>(offsets_kkt_);
}

bool LinearQuasiStaticReferentialSelfGravitatingSlipProblem::SolveLinearSystemKKT(
    const Vector& B, Vector& X) {
  Bk_->GetBlock(0) = B;
  Bk_->GetBlock(1) = 0.0;
  Bk_->GetBlock(2) = B_zeta_;
  Bk_->GetBlock(3) = 0.0;
  jump_history_.clear();
  const real_t norm_b = std::sqrt(Dot(*Bk_, *Bk_));
  if (norm_b == 0.0) {
    *Xk_ = 0.0;
    X = 0.0;
    Zeta_true_ = 0.0;
    *u_f_ = 0.0;
    lambda_.SetSize(offsets_kkt_[4] - offsets_kkt_[3]);
    lambda_ = 0.0;
    DistributePotential(Zeta_true_);
    return true;
  }

  // The constraint is exact per solve; the outer loop is the fluid-gauge
  // Tikhonov refinement alone, bounded by SetConstraint()'s iteration
  // count, with the inexact-sweep schedule of the AL loop.
  const real_t loose = std::max(sweep_loose_rel_, rel_tol_);
  const real_t decay =
      al_iterations_ > 2
          ? std::pow(rel_tol_ / loose, real_t{1} / real_t(al_iterations_ - 2))
          : rel_tol_ / loose;
  bool ok = true;
  int outer = 0;
  real_t N0 = 0.0;
  BlockVector rhs(offsets_kkt_);
  Vector js(offsets_kkt_[1]), tmp_s(offsets_kkt_[1]), Bjs(offsets_kkt_[1]);
  for (int k = 0; k < al_iterations_; k++) {
    const bool last = k == al_iterations_ - 1;
    if (k == 0) {
      minres_kkt_->SetRelTol(last ? rel_tol_ : loose);
      minres_kkt_->SetAbsTol(0.0);
    } else {
      const real_t tol =
          last ? rel_tol_ : std::max(rel_tol_, loose * std::pow(decay, k));
      minres_kkt_->SetAbsTol(tol * N0);
      minres_kkt_->SetRelTol(0.0);
    }
    rhs = *Bk_;
    op_Qf_->AddMult(Xk_->GetBlock(1), rhs.GetBlock(1));
    projected_kkt_->Mult(rhs, *Xk_);
    ok = minres_kkt_->GetConverged() && ok;
    outer += minres_kkt_->GetNumIterations();
    if (k == 0) {
      N0 = minres_kkt_->GetInitialNorm();
    }

    // Normal-jump energy, as a diagnostic only (the multiplier enforces
    // the constraint within each solve).
    js = Xk_->GetBlock(0);
    op_J_->Mult(Xk_->GetBlock(1), tmp_s);
    js -= tmp_s;
    op_Bn_->Mult(js, Bjs);
    jump_history_.push_back(std::sqrt(std::abs(Dot(js, Bjs))));
  }
  outer_its_ = outer;
  NoteIterations(outer);

  X = Xk_->GetBlock(0);
  Zeta_true_ = Xk_->GetBlock(2);
  u_f_->SetFromTrueDofs(Xk_->GetBlock(1));
  lambda_ = Xk_->GetBlock(3);
  DistributePotential(Zeta_true_);
  return ok;
}

real_t LinearQuasiStaticReferentialSelfGravitatingSlipProblem::BlockNullPairResidual(
    const Vector& us_true, const Vector& uf_true) {
  MFEM_VERIFY(!broken_zeta_,
              "BlockNullPairResidual: not available in the broken-zeta "
              "organisation.");
  EnsureOperator();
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
  const real_t norm = std::sqrt(Dot(us_true, us_true) + Dot(uf_true, uf_true));

  // Physical residual (penalty and eps Q excluded).
  BlockVector r(offsets3_);
  op_A00_->Mult(us_true, r.GetBlock(0));
  op_A01_->AddMult(uf_true, r.GetBlock(0));
  op_A10_->Mult(us_true, r.GetBlock(1));
  op_A11_->AddMult(uf_true, r.GetBlock(1));
  op_A20_->Mult(us_true, r.GetBlock(2));
  op_A21_->AddMult(uf_true, r.GetBlock(2));
  return std::sqrt(Dot(r, r)) / (a_max * std::max(norm, real_t{1e-300}));
}

void LinearQuasiStaticReferentialSelfGravitatingSlipProblem::ApplyBrokenBlock(
    int i, int j, const Vector& x, Vector& y) {
  MFEM_VERIFY(broken_zeta_,
              "ApplyBrokenBlock: the broken-zeta organisation only "
              "(EnableBrokenZeta).");
  MFEM_VERIFY(i >= 0 && i < 4 && j >= 0 && j < 4,
              "ApplyBrokenBlock: slots are 0..3.");
  const Operator* op = nullptr;
#ifdef MFEM_USE_MPI
  if (pfes_) {
    op = pbzS_[4 * i + j].get();
  } else
#endif
  {
    op = bzS_[4 * i + j].get();
  }
  MFEM_VERIFY(op,
              "ApplyBrokenBlock: blocks not assembled — Solve() first.");
  y.SetSize(op->Height());
  op->Mult(x, y);
}

FiniteElementSpace&
LinearQuasiStaticReferentialSelfGravitatingSlipProblem::BrokenSpace(int i) {
  MFEM_VERIFY(broken_zeta_ && fes_zo_ && shadow_zeta_fluid_,
              "BrokenSpace: the broken-zeta organisation only "
              "(EnableBrokenZeta).");
  switch (i) {
    case 0:
      return *fes_;
    case 1:
      return *fes_f_;
    case 2:
      return *fes_zo_;
    case 3:
      return *shadow_zeta_fluid_;
    default:
      MFEM_ABORT("BrokenSpace: slots are 0..3.");
      return *fes_;
  }
}

void LinearQuasiStaticReferentialSelfGravitatingSlipProblem::ApplyBrokenKernel(
    const std::string& kernel, const Vector& x, Vector& y) {
  MFEM_VERIFY(broken_zeta_,
              "ApplyBrokenKernel: the broken-zeta organisation only "
              "(EnableBrokenZeta).");
  const Operator* op = nullptr;
  bool transpose = false;
  if (kernel == "Bn") {
    op = op_Bn_;
  } else if (kernel == "Pb") {
    op = op_Pb_;
  } else if (kernel == "Mz") {
    op = op_Mz_;
  } else if (kernel == "Kvz") {
    op = op_Kvz_;
  } else if (kernel == "KvzT") {
    op = op_Kvz_;
    transpose = true;
  } else {
    MFEM_ABORT("ApplyBrokenKernel: kernels are Bn, Pb, Mz, Kvz, KvzT.");
  }
  MFEM_VERIFY(op,
              "ApplyBrokenKernel: kernels not assembled — Solve() first.");
  if (transpose) {
    y.SetSize(op->Width());
    op->MultTranspose(x, y);
  } else {
    y.SetSize(op->Height());
    op->Mult(x, y);
  }
}

std::vector<real_t>
LinearQuasiStaticReferentialSelfGravitatingSlipProblem::SlipRigidPairResiduals() {
  EnsureOperator();
  std::vector<real_t> out;
  if (broken_zeta_) {
    // Residuals under the FULL four-block solver operator, penalties
    // included: on the rigid pairs both constraints vanish (nu and b
    // are physically radial against tangential rotations; translations
    // have no jump), so near-null must survive the penalties too.
    real_t a_max = 0.0;
#ifdef MFEM_USE_MPI
    if (pfes_) {
      real_t local = 0.0;
      for (const auto& m : pbzS_) {
        if (!m) {
          continue;
        }
        SparseMatrix diag, offd;
        HYPRE_BigInt* cmap = nullptr;
        m->GetDiag(diag);
        m->GetOffd(offd, cmap);
        local = std::max(local, std::max(diag.MaxNorm(), offd.MaxNorm()));
      }
      MPI_Allreduce(&local, &a_max, 1, MPITypeMap<real_t>::mpi_type,
                    MPI_MAX, pfes_->GetComm());
    } else
#endif
    {
      for (const auto& m : bzS_) {
        if (m) {
          a_max = std::max(a_max, m->MaxNorm());
        }
      }
    }
    BlockVector nb(offsets4_), r(offsets4_);
    for (int i = 0; i < projector4_->Size(); i++) {
      static_cast<Vector&>(nb) = projector4_->Basis(i);
      // Skip the 2-D potential constant: not a (u_s, u_f) pair.
      if (nb.GetBlock(0).Norml2() == 0.0 &&
          nb.GetBlock(1).Norml2() == 0.0) {
        continue;
      }
      block_op4_->Mult(nb, r);
      const real_t norm = std::sqrt(Dot(nb, nb));
      out.push_back(std::sqrt(Dot(r, r)) /
                    (a_max * std::max(norm, real_t{1e-300})));
    }
    return out;
  }
  BlockVector nb(offsets3_);
  for (int i = 0; i < projector3_->Size(); i++) {
    static_cast<Vector&>(nb) = projector3_->Basis(i);
    // Skip the 2-D potential constant: it is not a (u_s, u_f) pair.
    if (nb.GetBlock(0).Norml2() == 0.0 && nb.GetBlock(1).Norml2() == 0.0) {
      continue;
    }
    out.push_back(BlockNullPairResidual(nb.GetBlock(0), nb.GetBlock(1)));
  }
  return out;
}

void LinearQuasiStaticReferentialSelfGravitatingSlipProblem::RegisterFields(
    DataCollection& dc) {
  LinearQuasiStaticReferentialSelfGravitatingProblem::RegisterFields(dc);
  dc.RegisterField("fluid_displacement", u_f_.get());
  if (broken_zeta_) {
    dc.RegisterField("zeta_outer", zeta_o_gf_.get());
    dc.RegisterField("zeta_fluid", zeta_f_gf_.get());
  }
}

}  // namespace Calidore
