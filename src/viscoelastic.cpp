/**
 * @file viscoelastic.cpp
 * @brief Implementation of ViscoelasticOperator and the exponential ODE
 * solver adaptors.
 */

#include "Calidore/viscoelastic.hpp"

#include <algorithm>
#include <cmath>

#include "Calidore/bilininteg.hpp"
#include "Calidore/detail/fem_factory.hpp"
#include "Calidore/elastic_tensor.hpp"
#include "Calidore/relaxation_law.hpp"
#include "Calidore/rule_nodal_fe.hpp"

namespace Calidore {

using namespace mfem;

namespace detail {

void ExponentialTrapezoidWeights(real_t h, real_t& e, real_t& alpha,
                                 real_t& beta) {
  e = std::exp(-h);
  real_t phi1;  // (1 - e^{-h}) / h
  if (h < 1e-3) {
    phi1 =
        1.0 - h / 2.0 + h * h / 6.0 - h * h * h / 24.0 + h * h * h * h / 120.0;
  } else {
    phi1 = (1.0 - e) / h;
  }
  alpha = phi1 - e;
  beta = 1.0 - phi1;
}

}  // namespace detail

namespace {

// Block-diagonal inverse of the L2 mass matrix of a scalar space, as a
// sparse matrix (exact: the mass matrix is element-block-diagonal).
std::unique_ptr<SparseMatrix> BuildBlockMassInverse(FiniteElementSpace& sfes) {
  BilinearForm mass(&sfes);
  mass.AddDomainIntegrator(new MassIntegrator());
  auto Minv = std::make_unique<SparseMatrix>(sfes.GetVSize(), sfes.GetVSize());
  Array<int> dofs;
  DenseMatrix elmat, inv;
  for (int e = 0; e < sfes.GetNE(); e++) {
    sfes.GetElementDofs(e, dofs);
    mass.ComputeElementMatrix(e, elmat);
    DenseMatrixInverse elinv(elmat);
    elinv.GetInverseMatrix(inv);
    Minv->SetSubMatrix(dofs, dofs, inv, 0);
  }
  Minv->Finalize(0);
  return Minv;
}

// The inverse of the L2 mass matrix on the rule whose points are the
// space's nodes: diagonal, the reciprocal of weight times Jacobian.
std::unique_ptr<SparseMatrix> BuildCollocatedMassInverse(
    FiniteElementSpace& sfes, const IntegrationRule* ir) {
  const int n = sfes.GetVSize();
  auto Minv = std::make_unique<SparseMatrix>(n, n);
  Array<int> dofs;
  for (int e = 0; e < sfes.GetNE(); e++) {
    sfes.GetElementDofs(e, dofs);
    ElementTransformation& T = *sfes.GetElementTransformation(e);
    for (int i = 0; i < dofs.Size(); i++) {
      const IntegrationPoint& ip = ir->IntPoint(i);
      T.SetIntPoint(&ip);
      Minv->Set(dofs[i], dofs[i], 1.0 / (ip.weight * T.Weight()));
    }
  }
  Minv->Finalize(0);
  return Minv;
}

// y = A x for a finalized sparse matrix, on the host whatever the device:
// the operator's loops are host code, and a product on the device through
// aliases of a host vector would leave its host values stale.
void HostMult(const SparseMatrix& A, const real_t* x, real_t* y) {
  const int* I = A.HostReadI();
  const int* J = A.HostReadJ();
  const real_t* a = A.HostReadData();
  const int n = A.Height();
  for (int i = 0; i < n; i++) {
    real_t v = 0.0;
    for (int j = I[i]; j < I[i + 1]; j++) {
      v += a[j] * x[J[j]];
    }
    y[i] = v;
  }
}

// Inverse of the Frobenius metric G_{cc'} = E_c : E_{c'} of the symmetric
// basis tensors in the SymmetricComponentOrder layout (component (j, k),
// j >= k, lower triangle column-major) with the last diagonal entry dropped
// in the trace-free case. E = e_j e_k^T + e_k e_j^T off the
// diagonal; on it E = e_j e_j^T (full) or e_j e_j^T - e_{d-1} e_{d-1}^T
// (trace-free).
DenseMatrix MetricInverse(int dim, bool tracefree) {
  const int nc = tracefree ? SymmetricComponentOrder::TraceFreeCount(dim)
                           : SymmetricComponentOrder::Count(dim);
  std::vector<DenseMatrix> E;
  for (int k = 0; k < dim; k++) {
    for (int j = k; j < dim; j++) {
      if (tracefree && SymmetricComponentOrder::Offset(dim, j, k) ==
                           SymmetricComponentOrder::TraceFreeDropped(dim)) {
        continue;
      }
      DenseMatrix T(dim);
      T = 0.0;
      if (j == k) {
        T(j, j) = 1.0;
        if (tracefree) {
          T(dim - 1, dim - 1) = -1.0;
        }
      } else {
        T(j, k) = 1.0;
        T(k, j) = 1.0;
      }
      E.push_back(T);
    }
  }
  MFEM_VERIFY(static_cast<int>(E.size()) == nc, "symmetric basis size");
  DenseMatrix G(nc);
  for (int c = 0; c < nc; c++) {
    for (int cp = 0; cp < nc; cp++) {
      real_t s = 0.0;
      for (int i = 0; i < dim; i++) {
        for (int j = 0; j < dim; j++) {
          s += E[c](i, j) * E[cp](i, j);
        }
      }
      G(c, cp) = s;
    }
  }
  DenseMatrix Ginv(nc);
  DenseMatrixInverse inv(G);
  inv.GetInverseMatrix(Ginv);
  return Ginv;
}

// Nodal values of a coefficient at the L2 nodes of sfes.
Vector NodalValues(FiniteElementSpace& sfes, Coefficient& c) {
  GridFunction g(&sfes);
  g.ProjectCoefficient(c);
  Vector v(g);
  return v;
}

// Branch tensor C_k sampled at the L2 nodes of sfes, stored per node as the
// n_s x n_s matrix W acting on unscaled tensor components: sigma_s =
// sum_t W_st m_t, i.e. W_st = C^_st w_t / (a_s a_t) with the Mandel scales
// a and the multiplicity w_t (2 off the diagonal) of the symmetric pair.
template <class Eval>
Vector NodalTensors(FiniteElementSpace& sfes, Eval eval) {
  const int dim = sfes.GetMesh()->Dimension();
  const int ns = SymmetricTensorBasis::Size(dim);
  Vector W(sfes.GetVSize() * ns * ns);
  W = 0.0;
  std::vector<real_t> a(ns), w(ns);
  for (int s = 0; s < ns; s++) {
    int j, l;
    SymmetricTensorBasis::Component(dim, s, j, l);
    a[s] = SymmetricTensorBasis::Scale(j, l);
    w[s] = j == l ? 1.0 : 2.0;
  }
  DenseMatrix Cm(ns);
  Array<int> dofs;
  for (int e = 0; e < sfes.GetNE(); e++) {
    const FiniteElement* fe = sfes.GetFE(e);
    ElementTransformation* T = sfes.GetElementTransformation(e);
    const IntegrationRule& nodes = fe->GetNodes();
    sfes.GetElementDofs(e, dofs);
    for (int i = 0; i < dofs.Size(); i++) {
      const IntegrationPoint& ip = nodes.IntPoint(i);
      T->SetIntPoint(&ip);
      eval(*T, ip, Cm);
      real_t* Wp = W.GetData() + static_cast<std::size_t>(dofs[i]) * ns * ns;
      for (int s = 0; s < ns; s++) {
        for (int t = 0; t < ns; t++) {
          Wp[s * ns + t] = Cm(s, t) * w[t] / (a[s] * a[t]);
        }
      }
    }
  }
  return W;
}

Vector NodalBranchTensors(FiniteElementSpace& sfes, const Rheology& rh,
                          int k) {
  return NodalTensors(sfes, [&](ElementTransformation& T,
                                const IntegrationPoint& ip, DenseMatrix& C) {
    rh.BranchModulus(k, T, ip, C);
  });
}

Vector NodalUnrelaxedTensors(FiniteElementSpace& sfes, const Rheology& rh) {
  return NodalTensors(sfes, [&](ElementTransformation& T,
                                const IntegrationPoint& ip, DenseMatrix& C) {
    rh.UnrelaxedModulus(T, ip, C);
  });
}

}  // namespace

ViscoelasticOperator::ViscoelasticOperator(LinearQuasiStaticProblem& problem,
                                           int internal_order, StrainMap map,
                                           Coupling coupling,
                                           int quadrature_excess)
    : TimeDependentOperator(0, 0.0, TimeDependentOperator::EXPLICIT),
      problem_(problem),
      map_(map) {
  ufes_ = &problem_.DisplacementSpace();
  Mesh* mesh = ufes_->GetMesh();
  const int dim = mesh->Dimension();
  const auto& rh = problem_.Rheology();
  MFEM_VERIFY(rh.SpaceDim() == dim,
              "ViscoelasticOperator: rheology/mesh dimension mismatch.");
  // The operator assumes the problem carries the UNRELAXED modulus. A
  // previous operator may have left its effective modulus assembled in
  // the problem's stiffness; restore the assumption here (a no-op on a
  // clean problem).
  problem_.ClearRelaxationWeights();

  parallel_ = detail::IsParallel(*ufes_);
#ifdef MFEM_USE_MPI
  if (parallel_) {
    comm_ = static_cast<ParFiniteElementSpace*>(ufes_)->GetComm();
  }
#endif

  // Over all ranks: a rank may hold no element of the body (a body in a
  // buffer, cut by the partition), and the choices below must be one.
  int facts[4] = {ufes_->GetMaxElementOrder(),
                  mesh->HasGeometry(Geometry::SQUARE) ||
                      mesh->HasGeometry(Geometry::CUBE),
                  mesh->HasGeometry(Geometry::TRIANGLE) ||
                      mesh->HasGeometry(Geometry::TETRAHEDRON),
                  mesh->HasGeometry(Geometry::PRISM) ||
                      mesh->HasGeometry(Geometry::PYRAMID)};
#ifdef MFEM_USE_MPI
  if (parallel_) {
    MPI_Allreduce(MPI_IN_PLACE, facts, 4, MPI_INT, MPI_MAX, comm_);
  }
#endif
  const int p_u = facts[0];
  const bool has_tensor = facts[1] != 0;
  const bool has_simplex = facts[2] != 0;
  const bool has_other = facts[3] != 0;
  const bool tensor_only = has_tensor && !has_simplex && !has_other;
  const bool simplex_only = has_simplex && !has_tensor && !has_other;
  // The rule of the forms. Named here, that one. Else the problem's: of
  // its stiffness with no matrix, or of its assembled stiffness when
  // that has been put on a named rule. Else, on a mesh of one element
  // geometry with the internal order left to the operator, an assembled
  // stiffness is put on the rule of excess kDefaultExcess here, so that
  // the internal variables can be held at its points; otherwise the
  // integrators' own.
  auto* base = dynamic_cast<LinearQuasiStaticProblemBase*>(&problem_);
  MFEM_VERIFY(quadrature_excess >= kProblemRule,
              "ViscoelasticOperator: quadrature_excess is kProblemRule, "
              "kOwnRules or not negative.");
  const bool one_geometry = tensor_only || simplex_only;
  int excess = kOwnRules;
  if (quadrature_excess != kProblemRule) {
    excess = quadrature_excess;
  } else if (base && base->MatrixFree()) {
    excess = base->MatrixFreeOptions().quadrature_excess;
  } else if (base && base->StiffnessQuadrature() >= 0) {
    excess = base->StiffnessQuadrature();
  } else if (base && internal_order < 0 && one_geometry) {
    excess = kDefaultExcess;
    base->SetStiffnessQuadrature(excess);
  }
  // Collocation: on a mesh of one element geometry, with a named rule
  // and the order left to the operator, the internal nodes are the
  // points of the stiffness's rule. On quadrilaterals and hexahedra the
  // Gauss rule of n points a direction is the node set of the
  // Gauss-Legendre L2 basis of order n - 1; on triangles and tetrahedra
  // the element is made for the rule (RuleNodalElement).
  collocated_ =
      internal_order < 0 && excess >= 0 && one_geometry;
  excess_ = excess;

  // Default internal order: the smallest L2 order containing eps(u)
  // exactly, p - 1 on simplices and p on tensor-product elements (the
  // gradient of a Q_p field has Q_{p,p-1} components); collocated, the
  // rule's points a direction less one.
  int order = internal_order;
  if (collocated_) {
    order = (2 * p_u + excess) / 2;
  } else if (order < 0) {
    const int p = p_u;
    const bool tensor = mesh->HasGeometry(Geometry::SQUARE) ||
                        mesh->HasGeometry(Geometry::CUBE) ||
                        mesh->HasGeometry(Geometry::PRISM) ||
                        mesh->HasGeometry(Geometry::PYRAMID);
    order = tensor ? p : std::max(p - 1, 0);
#ifdef MFEM_USE_MPI
    if (parallel_) {
      int g = order;
      MPI_Allreduce(&order, &g, 1, MPI_INT, MPI_MAX, comm_);
      order = g;
    }
#endif
  }
  if (collocated_ && simplex_only) {
    const Geometry::Type simplex =
        dim == 3 ? Geometry::TETRAHEDRON : Geometry::TRIANGLE;
    fec_ = std::make_unique<RuleNodalCollection>(
        simplex, IntRules.Get(simplex, 2 * p_u + excess));
  } else {
    fec_ = std::make_unique<L2_FECollection>(order, dim,
                                             BasisType::GaussLegendre);
  }
  tracefree_ = rh.TraceFreeInternalVariables();
  ns_ = SymmetricComponentOrder::Count(dim);
  nc_ = tracefree_ ? SymmetricComponentOrder::TraceFreeCount(dim) : ns_;
  dfes_ = detail::MakeFESpace(*ufes_, fec_.get(), nc_, Ordering::byNODES);
  sfes_ = detail::MakeFESpace(*ufes_, fec_.get(), 1);
  nd_ = sfes_->GetVSize();
  MFEM_VERIFY(dfes_->GetVSize() == nd_ * nc_, "layout");

  // Geometric coupling, unit coefficient: all material weighting is
  // applied pointwise at the internal nodes. Trace-free deviatoric
  // strain for the isotropic body, the full strain otherwise.
  // With no matrix under a problem that holds its stiffness so (or when
  // asked): the same form by kernels. The rule: the stiffness's when
  // collocated; of order p + p' + excess for the two spaces' orders when
  // a rule is named otherwise; else the integrators' own.
  const IntegrationRule* ir = nullptr;
  if (excess >= 0 && mesh->GetNE() > 0) {
    ir = &IntRules.Get(mesh->GetTypicalElementGeometry(),
                       collocated_ ? 2 * p_u + excess : p_u + order + excess);
  }
  if (collocated_ && ir) {
    // The premise, checked: the L2 basis at the rule's points is the
    // identity.
    const FiniteElement& fe = *sfes_->GetTypicalFE();
    MFEM_VERIFY(fe.GetDof() == ir->GetNPoints(),
                "ViscoelasticOperator: the collocated space and the rule "
                "differ in size.");
    Vector shape(fe.GetDof());
    for (int i = 0; i < ir->GetNPoints(); i++) {
      fe.CalcShape(ir->IntPoint(i), shape);
      shape[i] -= 1.0;
      MFEM_VERIFY(shape.Normlinf() < 1e-10,
                  "ViscoelasticOperator: the internal nodes are not the "
                  "rule's points.");
    }
  }
  bool matrix_free = coupling == Coupling::MatrixFree;
  if (coupling == Coupling::Auto && base && base->MatrixFree() &&
      map_ == StrainMap::Galerkin && dim == 3) {
    Array<Geometry::Type> geoms;
    mesh->GetGeometries(dim, geoms);
    matrix_free = geoms.Size() <= 1;
  }
  if (matrix_free) {
    MFEM_VERIFY(map_ == StrainMap::Galerkin,
                "ViscoelasticOperator: Coupling::MatrixFree is for the "
                "Galerkin strain map.");
    B_mf_ = std::make_unique<StrainCouplingOperator>(*ufes_, *dfes_,
                                                     tracefree_, ir);
    coupled_.SetSize(nd_ * nc_);
    coupled_ = 0.0;
  } else {
    B_ = std::make_unique<MixedBilinearForm>(ufes_, dfes_.get());
    BilinearFormIntegrator* strain = nullptr;
    if (tracefree_) {
      strain = new DomainTraceFreeSymmetricMatrixDeviatoricStrainIntegrator();
    } else {
      strain = new DomainSymmetricMatrixStrainIntegrator();
    }
    if (ir) {
      strain->SetIntRule(ir);
    }
    B_->AddDomainIntegrator(strain);
    B_->Assemble();
    B_->Finalize();
  }

  if (map_ == StrainMap::Interpolation) {
    D_interp_ = std::make_unique<DiscreteLinearOperator>(ufes_, dfes_.get());
    if (tracefree_) {
      D_interp_->AddDomainInterpolator(new DeviatoricStrainInterpolator());
    } else {
      D_interp_->AddDomainInterpolator(new StrainInterpolator());
    }
    D_interp_->Assemble();
    D_interp_->Finalize();
  } else {
    Minv_ = collocated_ ? BuildCollocatedMassInverse(*sfes_, ir)
                        : BuildBlockMassInverse(*sfes_);
    Ginv_ = MetricInverse(dim, tracefree_);
  }

  // Material data sampled once at the internal nodes (L2 nodes are
  // element-interior, so attribute-wise data is sampled correctly), then
  // restricted to each branch's active nodes: all of them, or those of the
  // elements the rheology marks for the branch.
  const int K = rh.NumBranches();
  branch_modulus_.resize(K);
  itau0_.resize(K);
  itau_.resize(K);
  law_.resize(K, nullptr);
  law_params_.resize(K);
  num_params_.resize(K, 0);
  nodes_.resize(K);
  slot_.resize(K);
  Bk_.resize(K, nullptr);
  linear_ = rh.IsLinear();
  offsets_.SetSize(1);
  offsets_[0] = 0;
  const SparseMatrix* Bmat = B_ ? &B_->SpMat() : nullptr;
  int max_block = nd_ * nc_;
  bool all_marked = K > 0;
  for (int k = 0; k < K; k++) {
    const Array<int>* marker = rh.BranchMarker(k);
    Array<int>& nodes = nodes_[k];
    if (!marker) {
      all_marked = false;
      nodes.SetSize(nd_);
      for (int p = 0; p < nd_; p++) {
        nodes[p] = p;
      }
    } else {
      MFEM_VERIFY(marker->Size() >= mesh->attributes.Max(),
                  "ViscoelasticOperator: branch marker too small.");
      Array<int> dofs;
      for (int e = 0; e < mesh->GetNE(); e++) {
        if ((*marker)[mesh->GetAttribute(e) - 1]) {
          sfes_->GetElementDofs(e, dofs);
          nodes.Append(dofs);
        }
      }
    }
    const int ndk = nodes.Size();
    slot_[k].SetSize(nd_);
    slot_[k] = -1;
    for (int q = 0; q < ndk; q++) {
      slot_[k][nodes[q]] = q;
    }
    auto gather = [&](const Vector& full, int per_node) {
      Vector v(ndk * per_node);
      for (int q = 0; q < ndk; q++) {
        for (int i = 0; i < per_node; i++) {
          v[q * per_node + i] = full[nodes[q] * per_node + i];
        }
      }
      return v;
    };
    if (tracefree_) {
      branch_modulus_[k] =
          gather(NodalValues(*sfes_, rh.BranchShearModulus(k)), 1);
      branch_modulus_[k] *= 2.0;
    } else {
      branch_modulus_[k] = gather(NodalBranchTensors(*sfes_, rh, k), ns_ * ns_);
    }
    itau0_[k] = gather(NodalValues(*sfes_, rh.RelaxationTime(k)), 1);
    for (int q = 0; q < ndk; q++) {
      MFEM_VERIFY(itau0_[k][q] > 0.0,
                  "ViscoelasticOperator: relaxation times must be positive.");
      itau0_[k][q] = 1.0 / itau0_[k][q];
    }
    itau_[k] = itau0_[k];
    const RelaxationLaw* law = rh.Law(k);
    if (law && law->IsStateDependent()) {
      law_[k] = law;
      const int np = law->NumParameters();
      num_params_[k] = np;
      law_params_[k].SetSize(ndk * np);
      for (int i = 0; i < np; i++) {
        Vector v = NodalValues(*sfes_, law->Parameter(i));
        for (int q = 0; q < ndk; q++) {
          law_params_[k][q * np + i] = v[nodes[q]];
        }
      }
    }
    m_out_.push_back(detail::MakeGridFunction(dfes_.get()));
    *m_out_.back() = 0.0;
    offsets_.Append(offsets_.Last() + ndk * nc_);
    max_block = std::max(max_block, ndk * nc_);

    beta_.push_back(detail::MakeGridFunction(sfes_.get()));
    *beta_.back() = 1.0;
    beta_coef_.push_back(
        std::make_unique<GridFunctionCoefficient>(beta_.back().get()));
    // The weights are clamped to their exact bounds at evaluation: every
    // scheme's nodal beta lies in (0, 1], but the integrators read the
    // nodal field's polynomial INTERPOLANT at quadrature points, and on a
    // relaxation time varying by decades across one element it overshoots
    // those bounds — below zero, the assembled effective operator (and
    // anything built from the effective shear) loses definiteness.
    beta_clamped_.push_back(std::make_unique<TransformedCoefficient>(
        beta_coef_.back().get(), [](real_t b) {
          return std::min(std::max(b, real_t{0.0}), real_t{1.0});
        }));
    beta_ptrs_.push_back(beta_clamped_.back().get());

    // The rows of B for the branch's nodes (an L2 node's row involves its
    // own element only, so these are the rows a form assembled on the
    // region alone would have).
    if (!Bmat) {
      // With no matrix: the rows are picked out at the nodes.
    } else if (!marker) {
      Bk_[k] = Bmat;
    } else {
      auto Bk = std::make_unique<SparseMatrix>(ndk * nc_, Bmat->Width());
      Array<int> cols;
      Vector vals;
      for (int c = 0; c < nc_; c++) {
        for (int q = 0; q < ndk; q++) {
          Bmat->GetRow(c * nd_ + nodes[q], cols, vals);
          if (cols.Size() > 0) {
            Bk->AddRow(c * ndk + q, cols, vals);
          }
        }
      }
      Bk->Finalize();
      Bk_[k] = Bk.get();
      Bk_owned_.push_back(std::move(Bk));
    }
  }

  // When every branch is confined to a region, the per-step strain is
  // needed only at the union of the branch nodes. The union is
  // element-closed (branch nodes are gathered element-wise), so the row
  // restriction of the strain map reproduces the full map's values there
  // exactly: an L2 node's B and M rows involve its own element only, and
  // G^{-1} acts node-locally. Decided per rank in parallel — a rank whose
  // elements all carry branches keeps the whole-mesh path; no collectives
  // are involved either way.
  if (all_marked && Bmat) {
    Array<int> uni;
    for (int k = 0; k < K; k++) {
      uni.Append(nodes_[k]);
    }
    uni.Sort();
    uni.Unique();
    if (uni.Size() < nd_) {
      strain_restricted_ = true;
      union_nodes_ = uni;
      const int nu = union_nodes_.Size();
      if (nu > 0) {
        // Row restriction (columns unchanged): rows c nd_ + p -> c nu + q.
        auto restrict_rows = [&](const SparseMatrix& A) {
          auto R = std::make_unique<SparseMatrix>(nu * nc_, A.Width());
          Array<int> cols;
          Vector vals;
          for (int c = 0; c < nc_; c++) {
            for (int q = 0; q < nu; q++) {
              A.GetRow(c * nd_ + union_nodes_[q], cols, vals);
              if (cols.Size() > 0) {
                R->AddRow(c * nu + q, cols, vals);
              }
            }
          }
          R->Finalize();
          return R;
        };
        if (map_ == StrainMap::Interpolation) {
          D_union_ = restrict_rows(D_interp_->SpMat());
        } else {
          B_union_ = restrict_rows(*Bmat);
          // M^{-1} with rows and columns in union numbering; the columns
          // of a union row all lie in the union (element closure). GetRow
          // of a finalized matrix aliases its internal arrays, so the
          // columns are remapped in a copy.
          Array<int> uslot(nd_);
          uslot = -1;
          for (int q = 0; q < nu; q++) {
            uslot[union_nodes_[q]] = q;
          }
          auto Mu = std::make_unique<SparseMatrix>(nu, nu);
          Array<int> cols, mapped;
          Vector vals;
          for (int q = 0; q < nu; q++) {
            Minv_->GetRow(union_nodes_[q], cols, vals);
            mapped.SetSize(cols.Size());
            for (int i = 0; i < cols.Size(); i++) {
              mapped[i] = uslot[cols[i]];
              MFEM_VERIFY(mapped[i] >= 0,
                          "ViscoelasticOperator: branch-node union is not "
                          "element-closed.");
            }
            if (mapped.Size() > 0) {
              Mu->AddRow(q, mapped, vals);
            }
          }
          Mu->Finalize();
          Minv_union_ = std::move(Mu);
        }
      }
    }
  }

  if (!linear_) {
    CU_ = NodalUnrelaxedTensors(*sfes_, rh);
  }

  // Collocated on the rule of a problem that holds its stiffness with no
  // matrix: the effective modulus goes to the operator's data at the
  // points. The stiffness's points are the rule's, element by element;
  // here, the internal node of each.
  if (collocated_ && tracefree_ && dim == 3 && base && base->MatrixFree() &&
      base->MatrixFreeOptions().quadrature_excess == excess) {
    base_problem_ = base;
    moduli_at_points_ = true;
    Array<int> dofs;
    for (int e = 0; e < mesh->GetNE(); e++) {
      sfes_->GetElementDofs(e, dofs);
      point_node_.Append(dofs);
    }
  }

  d_.SetSize(nd_ * nc_);
  d_prev_.SetSize(nd_ * nc_);
  // The restricted strain path writes union rows only; the others must
  // read as zero.
  d_ = 0.0;
  d_prev_ = 0.0;
  dual_.SetSize(max_block);
  zeta_.SetSize(max_block);
  force_.SetSize(ufes_->GetVSize());

  height = width = offsets_.Last();
}

ViscoelasticOperator::ViscoelasticOperator(LinearQuasiStaticProblem& problem,
                                           const ViscoelasticOperator& like)
    : ViscoelasticOperator(
          problem, like.collocated_ ? -1 : like.fec_->GetOrder(), like.map_,
          like.B_mf_ ? Coupling::MatrixFree : Coupling::Assembled,
          like.excess_) {
  MFEM_VERIFY(collocated_ == like.collocated_ && Height() == like.Height(),
              "ViscoelasticOperator: the problem is not a twin of the "
              "operator's (the same spaces and rheology).");
  // The twin's assembled stiffness on the rule of like's problem's.
  auto* base = dynamic_cast<LinearQuasiStaticProblemBase*>(&problem_);
  auto* other =
      dynamic_cast<LinearQuasiStaticProblemBase*>(&like.problem_);
  if (base && other && !base->MatrixFree() && !other->MatrixFree() &&
      base->StiffnessQuadrature() != other->StiffnessQuadrature()) {
    base->SetStiffnessQuadrature(other->StiffnessQuadrature());
  }
}

Vector ViscoelasticOperator::Branch(const Vector& m, int k) const {
  Vector v;
  v.MakeRef(const_cast<Vector&>(m), BranchOffset(k), BranchSize(k));
  return v;
}

void ViscoelasticOperator::BranchToFull(const Vector& m, int k,
                                        Vector& full) const {
  full.SetSize(nd_ * nc_);
  full = 0.0;
  full.HostReadWrite();
  m.HostRead();
  const Vector b = Branch(m, k);
  const Array<int>& nodes = nodes_[k];
  const int ndk = nodes.Size();
  for (int c = 0; c < nc_; c++) {
    for (int q = 0; q < ndk; q++) {
      full[c * nd_ + nodes[q]] = b[c * ndk + q];
    }
  }
}

void ViscoelasticOperator::ComputeStrain(const GridFunction& u,
                                         Vector& d) const {
  d.SetSize(nd_ * nc_);
  if (map_ == StrainMap::Interpolation) {
    D_interp_->Mult(u, d);
    d.HostReadWrite();  // what follows a product is host code
    return;
  }
  // d = (G^{-1} (x) M^{-1}) B u: scalar mass inverse per component, then the
  // inverse basis-tensor metric across components.
  dual_.SetSize(nd_ * nc_);
  zeta_.SetSize(nd_ * nc_);
  ApplyCoupling(u, dual_);
  const real_t* dual = dual_.HostRead();
  real_t* zeta = zeta_.HostWrite();
  for (int c = 0; c < nc_; c++) {
    HostMult(*Minv_, dual + c * nd_, zeta + c * nd_);
  }
  d.HostWrite();
  for (int c = 0; c < nc_; c++) {
    for (int p = 0; p < nd_; p++) {
      real_t v = 0.0;
      for (int cp = 0; cp < nc_; cp++) {
        v += Ginv_(c, cp) * zeta_[cp * nd_ + p];
      }
      d[c * nd_ + p] = v;
    }
  }
}

void ViscoelasticOperator::ComputeStrainRestricted(const GridFunction& u,
                                                   Vector& d) const {
  MFEM_ASSERT(d.Size() == nd_ * nc_, "ComputeStrainRestricted: layout");
  const int nu = union_nodes_.Size();
  if (nu == 0) {
    return;  // no branch nodes on this rank; d stays zero
  }
  dual_.SetSize(nu * nc_);
  d.HostReadWrite();
  if (map_ == StrainMap::Interpolation) {
    D_union_->Mult(u, dual_);
    dual_.HostReadWrite();
    for (int c = 0; c < nc_; c++) {
      for (int q = 0; q < nu; q++) {
        d[c * nd_ + union_nodes_[q]] = dual_[c * nu + q];
      }
    }
    return;
  }
  // The union rows of d = (G^{-1} (x) M^{-1}) B u, as in ComputeStrain().
  zeta_.SetSize(nu * nc_);
  B_union_->Mult(u, dual_);
  const real_t* dual = dual_.HostRead();
  real_t* zeta = zeta_.HostWrite();
  for (int c = 0; c < nc_; c++) {
    HostMult(*Minv_union_, dual + c * nu, zeta + c * nu);
  }
  for (int c = 0; c < nc_; c++) {
    for (int q = 0; q < nu; q++) {
      real_t v = 0.0;
      for (int cp = 0; cp < nc_; cp++) {
        v += Ginv_(c, cp) * zeta_[cp * nu + q];
      }
      d[c * nd_ + union_nodes_[q]] = v;
    }
  }
}

void ViscoelasticOperator::ComputeCurrentStrain() const {
  if (strain_restricted_) {
    ComputeStrainRestricted(problem_.Displacement(), d_);
  } else {
    ComputeStrain(problem_.Displacement(), d_);
  }
}

void ViscoelasticOperator::ApplyBranchModulus(int k, const Vector& x,
                                              Vector& y) const {
  y.SetSize(x.Size());
  x.HostRead();
  y.HostWrite();
  const Vector& w = branch_modulus_[k];
  const int nd = nodes_[k].Size();
  MFEM_ASSERT(x.Size() == nd * nc_, "ApplyBranchModulus: branch layout");
  if (tracefree_) {
    for (int c = 0; c < nc_; c++) {
      const int o = c * nd;
      for (int q = 0; q < nd; q++) {
        y[o + q] = w[q] * x[o + q];
      }
    }
    return;
  }
  const int ns = ns_;
  for (int q = 0; q < nd; q++) {
    const real_t* Wq = w.GetData() + static_cast<std::size_t>(q) * ns * ns;
    for (int s = 0; s < ns; s++) {
      real_t v = 0.0;
      for (int t = 0; t < ns; t++) {
        v += Wq[s * ns + t] * x[t * nd + q];
      }
      y[s * nd + q] = v;
    }
  }
}

void ViscoelasticOperator::EvaluateRelaxationTimes(const Vector& d,
                                                   const Vector& m) const {
  if (linear_) {
    return;
  }
  d.HostRead();
  m.HostRead();
  const int dim = ufes_->GetMesh()->Dimension();
  const int ns = ns_, nc = nc_, nd = nd_;
  const int K = NumBranches();
  LocalState s(dim);
  std::vector<Vector> mk(K);
  for (int k = 0; k < K; k++) {
    // Deliberately an alias of m (no copy), as Branch() returns.
    mk[k].MakeRef(const_cast<Vector&>(m), BranchOffset(k), BranchSize(k));
  }
  // Index of the dropped diagonal component in the trace-free layout.
  const int last_diag = SymmetricComponentOrder::TraceFreeDropped(dim);
  auto complete = [&](Vector& full) {
    if (tracefree_) {
      real_t tr = 0.0;
      for (int j = 0; j < dim - 1; j++) {
        tr += full[SymmetricComponentOrder::Offset(dim, j, j)];
      }
      full[last_diag] = -tr;
    }
  };
  // Full-layout vector at node p; block of branch j at its position q.
  auto expand = [&](const Vector& x, int p, Vector& full) {
    for (int c = 0; c < nc; c++) {
      full[c] = x[c * nd + p];
    }
    complete(full);
  };
  auto expand_branch = [&](int j, int q, Vector& full) {
    const int ndj = nodes_[j].Size();
    for (int c = 0; c < nc; c++) {
      full[c] = mk[j][c * ndj + q];
    }
    complete(full);
  };
  Vector tmp(ns);
  for (int k = 0; k < K; k++) {
    if (!law_[k]) {
      continue;
    }
    const Array<int>& nodes = nodes_[k];
    for (int q = 0; q < nodes.Size(); q++) {
      const int p = nodes[q];
      expand(d, p, s.strain);
      // Stress at p: C_U eps - sum_j C_j m_j over the branches living at
      // p, through the nodal unrelaxed tensor and the branch moduli. With
      // trace-free variables the strain is dev(eps), so C_U eps is
      // 2 mu_U dev(eps) and the result is the full deviatoric stress
      // 2 mu_inf dev(eps) + sum_j 2 mu_j (dev(eps) - m_j); the branch
      // moduli are then the scalars 2 mu_j.
      const real_t* Wu =
          CU_.GetData() + static_cast<std::size_t>(p) * ns * ns;
      for (int a = 0; a < ns; a++) {
        real_t v = 0.0;
        for (int b = 0; b < ns; b++) {
          v += Wu[a * ns + b] * s.strain[b];
        }
        s.stress[a] = v;
      }
      for (int j = 0; j < K; j++) {
        const int qj = slot_[j][p];
        if (qj < 0) {
          continue;
        }
        expand_branch(j, qj, tmp);
        if (tracefree_) {
          const real_t two_mu = branch_modulus_[j][qj];
          for (int a = 0; a < ns; a++) {
            s.stress[a] -= two_mu * tmp[a];
          }
        } else {
          const real_t* Wj = branch_modulus_[j].GetData() +
                             static_cast<std::size_t>(qj) * ns * ns;
          for (int a = 0; a < ns; a++) {
            real_t v = 0.0;
            for (int b = 0; b < ns; b++) {
              v += Wj[a * ns + b] * tmp[b];
            }
            s.stress[a] -= v;
          }
        }
      }
      expand_branch(k, q, s.m);
      const real_t* params = law_params_[k].GetData() + q * num_params_[k];
      const real_t F = law_[k]->Factor(params, s);
      // Per node per evaluation, so checked in debug builds only.
      MFEM_ASSERT(F > 0.0, "relaxation law factor must be positive");
      itau_[k][q] = itau0_[k][q] / F;
      ApplyRelaxationTimeFloor(k, q);
    }
  }
  tau_version_++;
}

void ViscoelasticOperator::CheckSolve(bool ok, const char* where) const {
  if (ok) {
    return;
  }
  if (abort_on_failure_) {
    MFEM_ABORT(where << ": elastic solve failed (t = " << GetTime() << ").");
  }
  if (solve_failures_++ == 0) {
    first_failure_ =
        std::string(where) + ", step from t = " + std::to_string(GetTime());
  }
}

void ViscoelasticOperator::SetRelaxationTimeFloor(real_t tau_min) {
  MFEM_VERIFY(tau_min >= 0.0,
              "SetRelaxationTimeFloor: the floor must be non-negative.");
  tau_floor_ = tau_min;
  // Linear branches: re-derive from the model's times; state-dependent
  // ones are re-derived (and floored) at their next law update, and are
  // floored here meanwhile.
  for (int k = 0; k < NumBranches(); k++) {
    if (!law_[k]) {
      itau_[k] = itau0_[k];
    }
    for (int q = 0; q < itau_[k].Size(); q++) {
      ApplyRelaxationTimeFloor(k, q);
    }
  }
  tau_version_++;
}

real_t ViscoelasticOperator::RelaxationTimeChange(
    const std::vector<Vector>& old_itau) const {
  real_t change = 0.0;
  if (!linear_) {
    for (int k = 0; k < NumBranches(); k++) {
      for (int p = 0; p < itau_[k].Size(); p++) {
        const real_t a = old_itau[k][p], b = itau_[k][p];
        change = std::max(change, std::abs(b - a) / std::max(a, b));
      }
    }
  }
  return GlobalMax(change);
}

real_t ViscoelasticOperator::GlobalMax(real_t v) const {
#ifdef MFEM_USE_MPI
  if (parallel_) {
    real_t g = 0.0;
    MPI_Allreduce(&v, &g, 1, MPITypeMap<real_t>::mpi_type, MPI_MAX, comm_);
    return g;
  }
#endif
  return v;
}

void ViscoelasticOperator::ApplyCoupling(const Vector& u, Vector& dual) const {
  dual.SetSize(nd_ * nc_);
  if (B_mf_) {
    B_mf_->Mult(u, dual);
  } else {
    B_->Mult(u, dual);
  }
  dual.HostReadWrite();  // what follows is host code
}

void ViscoelasticOperator::ApplyCouplingTranspose(const Vector& zeta,
                                                  Vector& force) const {
  force.SetSize(ufes_->GetVSize());
  if (B_mf_) {
    B_mf_->MultTranspose(zeta, force);
  } else {
    B_->MultTranspose(zeta, force);
  }
  force.HostReadWrite();
}

void ViscoelasticOperator::ApplyStrainMapTranspose(const Vector& x,
                                                   Vector& force) const {
  MFEM_VERIFY(map_ == StrainMap::Galerkin,
              "ApplyStrainMapTranspose: the Galerkin strain map.");
  // G^{-1} across components, M^{-1} per component, then B^T.
  dual_.SetSize(nd_ * nc_);
  zeta_.SetSize(nd_ * nc_);
  const real_t* xh = x.HostRead();
  real_t* dual = dual_.HostWrite();
  for (int c = 0; c < nc_; c++) {
    for (int p = 0; p < nd_; p++) {
      real_t v = 0.0;
      for (int cp = 0; cp < nc_; cp++) {
        v += Ginv_(c, cp) * xh[cp * nd_ + p];
      }
      dual[c * nd_ + p] = v;
    }
  }
  real_t* zeta = zeta_.HostWrite();
  for (int c = 0; c < nc_; c++) {
    HostMult(*Minv_, dual + c * nd_, zeta + c * nd_);
  }
  ApplyCouplingTranspose(zeta_, force);
}

void ViscoelasticOperator::AddCoupledForce(int k, const Vector& zeta) const {
  if (B_mf_) {
    // Summed at the internal nodes; FlushCoupledForce() applies B^T.
    const Array<int>& nodes = nodes_[k];
    const int nd = nodes.Size();
    zeta.HostRead();
    coupled_.HostReadWrite();
    for (int c = 0; c < nc_; c++) {
      for (int q = 0; q < nd; q++) {
        coupled_[c * nd_ + nodes[q]] += zeta[c * nd + q];
      }
    }
    coupled_pending_ = true;
    return;
  }
  force_.SetSize(ufes_->GetVSize());
  Bk_[k]->MultTranspose(zeta, force_);
  force_.HostReadWrite();
  problem_.AddForce(force_);
}

void ViscoelasticOperator::FlushCoupledForce() const {
  if (!coupled_pending_) {
    return;
  }
  ApplyCouplingTranspose(coupled_, force_);
  problem_.AddForce(force_);
  coupled_ = 0.0;
  coupled_pending_ = false;
}

bool ViscoelasticOperator::ElasticUpdate(const Vector& m, real_t t) const {
  problem_.AssembleForce(t);
  if (force_hook_) {
    force_hook_(t);
  }
  m.HostRead();
  for (int k = 0; k < NumBranches(); k++) {
    ApplyBranchModulus(k, Branch(m, k), zeta_);
    AddCoupledForce(k, zeta_);
  }
  FlushCoupledForce();
  return problem_.Solve();
}

void ViscoelasticOperator::Rate(int k, const Vector& m_k, const Vector& d,
                                Vector& k_out) const {
  const Array<int>& nodes = nodes_[k];
  const int nd = nodes.Size();
  for (int c = 0; c < nc_; c++) {
    const int o = c * nd, of = c * nd_;
    for (int q = 0; q < nd; q++) {
      k_out[o + q] = (d[of + nodes[q]] - m_k[o + q]) * itau_[k][q];
    }
  }
}

void ViscoelasticOperator::LocalExponentialUpdate(int k, real_t dt, Vector& m_k,
                                                  const Vector& d) const {
  const Array<int>& nodes = nodes_[k];
  const int nd = nodes.Size();
  for (int q = 0; q < nd; q++) {
    const real_t a = std::exp(-dt * itau_[k][q]);
    const real_t b = 1.0 - a;
    const int p = nodes[q];
    for (int c = 0; c < nc_; c++) {
      m_k[c * nd + q] = a * m_k[c * nd + q] + b * d[c * nd_ + p];
    }
  }
}

void ViscoelasticOperator::SetEffectiveModulus(real_t dt, Scheme scheme) const {
  const bool values_ok = scheme == scheme_ && dt == effective_dt_ &&
                         effective_version_ == tau_version_;
  if (values_ok && relax_engaged_) {
    return;
  }
  MFEM_VERIFY(problem_.SupportsRelaxationWeights(),
              "ViscoelasticOperator: this scheme needs a quasi-static problem "
              "supporting SetRelaxationWeights(); use an explicit solver or "
              "ExponentialEulerSolver instead.");
  if (values_ok && problem_.RestoreRelaxationWeights()) {
    // The beta_ values still hold this (scheme, dt, tau) set and the
    // problem restored its cached effective-flavour operator.
    relax_engaged_ = true;
    return;
  }
  // Nodal weights beta_k: the effective modulus is C_inf + sum_k beta_k C_k
  // after eliminating m_k^{n+1}.
  if (scheme == Scheme::ExponentialTrapezoid) {
    EnsureTrapezoidWeights(dt);
  }
  for (int k = 0; k < NumBranches(); k++) {
    GridFunction& beta_k = *beta_[k];
    beta_k.HostReadWrite();
    const Array<int>& nodes = nodes_[k];
    for (int q = 0; q < nodes.Size(); q++) {
      if (scheme == Scheme::BackwardEuler) {
        beta_k[nodes[q]] = 1.0 / (1.0 + dt * itau_[k][q]);
      } else {
        beta_k[nodes[q]] = 1.0 - etw_beta_[k][q];
      }
    }
  }
  bool at_points = false;
  if (moduli_at_points_) {
    // sum_k (1 - beta_k) mu_k at the stiffness's points, from the nodal
    // values (the nodes are the points).
    const int np = point_node_.Size();
    shear_reduction_.SetSize(np);
    real_t* r = shear_reduction_.HostWrite();
    for (int i = 0; i < np; i++) {
      r[i] = 0.0;
    }
    for (int k = 0; k < NumBranches(); k++) {
      const real_t* beta = beta_[k]->HostRead();
      const real_t* two_mu = branch_modulus_[k].HostRead();
      const Array<int>& slot = slot_[k];
      for (int i = 0; i < np; i++) {
        const int node = point_node_[i];
        const int q = slot[node];
        if (q >= 0) {
          r[i] += (1.0 - beta[node]) * 0.5 * two_mu[q];
        }
      }
    }
    at_points = base_problem_->SetRelaxationWeightsAtPoints(beta_ptrs_,
                                                            shear_reduction_);
  }
  if (!at_points) {
    problem_.SetRelaxationWeights(beta_ptrs_);
  }
  scheme_ = scheme;
  effective_dt_ = dt;
  effective_version_ = tau_version_;
  relax_engaged_ = true;
}

void ViscoelasticOperator::EnsureTrapezoidWeights(real_t dt) const {
  if (dt == etw_dt_ && etw_version_ == tau_version_) {
    return;
  }
  const int K = NumBranches();
  etw_e_.resize(K);
  etw_alpha_.resize(K);
  etw_beta_.resize(K);
  for (int k = 0; k < K; k++) {
    const int nd = nodes_[k].Size();
    etw_e_[k].SetSize(nd);
    etw_alpha_[k].SetSize(nd);
    etw_beta_[k].SetSize(nd);
    for (int q = 0; q < nd; q++) {
      detail::ExponentialTrapezoidWeights(dt * itau_[k][q], etw_e_[k][q],
                                          etw_alpha_[k][q], etw_beta_[k][q]);
    }
  }
  etw_dt_ = dt;
  etw_version_ = tau_version_;
}

void ViscoelasticOperator::UseUnrelaxedOperator() const {
  // Keeps the weight memo (scheme_, effective_dt_): the beta_ values
  // are untouched, so switching back can restore the problem's cached
  // effective flavour.
  if (relax_engaged_) {
    problem_.ClearRelaxationWeights();
    relax_engaged_ = false;
  }
}

bool ViscoelasticOperator::CacheMatches(const Vector& m, real_t t) const {
  // Equal to round-off: an implicit step stores (m + h d) / (1 + h) as the
  // key, while the ODE solver forms m + dt k, and output times may be
  // accumulated by repeated addition; the two agree to a few ulps. A
  // relative tolerance far below any solver tolerance accepts them, so
  // the displacement is not solved again for the same state.
  constexpr real_t rel = 1e-12;
  m.HostRead();
  cached_m_.HostRead();
  int ok = cache_valid_ && m.Size() == cached_m_.Size() &&
           std::abs(t - cached_t_) <=
               rel * std::max<real_t>(1.0, std::abs(cached_t_));
  // The scale reduction is collective, so it runs on every rank whatever
  // the rank-local verdict so far.
  real_t scale = 0.0;
  for (int j = 0; j < cached_m_.Size(); j++) {
    scale = std::max(scale, std::abs(cached_m_[j]));
  }
#ifdef MFEM_USE_MPI
  if (parallel_) {
    MPI_Allreduce(MPI_IN_PLACE, &scale, 1, MPITypeMap<real_t>::mpi_type,
                  MPI_MAX, comm_);
  }
#endif
  if (ok) {
    const real_t tol = rel * scale;
    for (int j = 0; j < m.Size(); j++) {
      if (std::abs(m[j] - cached_m_[j]) > tol) {
        ok = 0;
        break;
      }
    }
  }
#ifdef MFEM_USE_MPI
  if (parallel_) {
    int g = 0;
    MPI_Allreduce(&ok, &g, 1, MPI_INT, MPI_LAND, comm_);
    ok = g;
  }
#endif
  return ok != 0;
}

void ViscoelasticOperator::UpdateCache(const Vector& m, real_t t) const {
  cached_m_ = m;
  cached_t_ = t;
  cache_valid_ = true;
}

// --- ODE interface -----------------------------------------------------------

void ViscoelasticOperator::Mult(const Vector& m, Vector& k) const {
  const real_t t = GetTime();
  UseUnrelaxedOperator();
  CheckSolve(ElasticUpdate(m, t), "ViscoelasticOperator::Mult");
  ComputeCurrentStrain();
  k.SetSize(m.Size());
  EvaluateRelaxationTimes(d_, m);
  m.HostRead();
  d_.HostRead();
  k.HostWrite();
  for (int b = 0; b < NumBranches(); b++) {
    Vector kb = Branch(k, b);
    Rate(b, Branch(m, b), d_, kb);
  }
  UpdateCache(m, t);
}

void ViscoelasticOperator::ImplicitSolve(real_t dt, const Vector& m,
                                         Vector& k) {
  const real_t t = GetTime();
  // Eliminating m^{n+1} = (m + h d^{n+1}) / (1 + h) leaves the effective
  // operator with the force sum_k B^T C_k m_k / (1 + h_k). With
  // state-dependent times the h_k of the end state are found by
  // predictor–corrector: the current (last evaluated) times first, then
  // those of the end state, repeated.
  k.SetSize(m.Size());
  cached_m_.SetSize(m.Size());
  last_passes_ = 0;
  for (int pass = 0;; pass++) {
    SetEffectiveModulus(dt, Scheme::BackwardEuler);
    problem_.AssembleForce(t);
    if (force_hook_) {
      force_hook_(t);
    }
    m.HostRead();
    for (int b = 0; b < NumBranches(); b++) {
      Vector mb = Branch(m, b);
      const int nd = nodes_[b].Size();
      dual_.SetSize(nd * nc_);
      dual_.HostWrite();
      for (int c = 0; c < nc_; c++) {
        const int o = c * nd;
        for (int q = 0; q < nd; q++) {
          const real_t h = dt * itau_[b][q];
          dual_[o + q] = mb[o + q] / (1.0 + h);
        }
      }
      ApplyBranchModulus(b, dual_, zeta_);
      AddCoupledForce(b, zeta_);
    }
    FlushCoupledForce();
    CheckSolve(problem_.Solve(), "ViscoelasticOperator::ImplicitSolve");
    ComputeCurrentStrain();

    m.HostRead();
    d_.HostRead();
    k.HostWrite();
    cached_m_.HostWrite();
    for (int b = 0; b < NumBranches(); b++) {
      Vector mb = Branch(m, b);
      Vector kb = Branch(k, b);
      Vector cb = Branch(cached_m_, b);
      const Array<int>& nodes = nodes_[b];
      const int nd = nodes.Size();
      for (int c = 0; c < nc_; c++) {
        const int o = c * nd, of = c * nd_;
        for (int q = 0; q < nd; q++) {
          const real_t h = dt * itau_[b][q];
          const real_t m_new =
              (mb[o + q] + h * d_[of + nodes[q]]) / (1.0 + h);
          kb[o + q] = (m_new - mb[o + q]) / dt;
          cb[o + q] = m_new;
        }
      }
    }
    last_passes_ = pass;
    bool more = false;
    if (!linear_ && pass < max_corrector_) {
      // Corrector: times at the end state (d^{n+1}, m^{n+1}).
      old_itau_ = itau_;
      EvaluateRelaxationTimes(d_, cached_m_);
      more = RelaxationTimeChange(old_itau_) >= corrector_tol_;
    }
    if (step_corrector_ && pass < step_corrector_cap_) {
      // Fired every pass (not short-circuited), so the load-law hook
      // tracks the latest state even when the time corrector already
      // demands another pass.
      const bool hook_more = step_corrector_(t);
      more = more || hook_more;
    }
    if (!more) {
      break;
    }
  }
  // The displacement is consistent with the new state m + dt k (exactly
  // when the internal order resolves eps(u), so that B^T beta C D =
  // K(beta C)).
  cached_t_ = t;
  cache_valid_ = true;
  if (stage_hook_) {
    stage_hook_(t, dt, m);
  }
}

void ViscoelasticOperator::BackwardEulerSlope(real_t dt, const Vector& m,
                                              const GridFunction& u,
                                              Vector& k) const {
  MFEM_VERIFY(linear_, "ViscoelasticOperator::BackwardEulerSlope: a linear "
                       "rheology.");
  Vector d;
  ComputeStrain(u, d);
  k.SetSize(m.Size());
  m.HostRead();
  d.HostRead();
  k.HostWrite();
  for (int b = 0; b < NumBranches(); b++) {
    const real_t* mb = m.GetData() + BranchOffset(b);
    real_t* kb = k.GetData() + BranchOffset(b);
    const Array<int>& nodes = nodes_[b];
    const int nd = nodes.Size();
    for (int c = 0; c < nc_; c++) {
      const int o = c * nd, of = c * nd_;
      for (int q = 0; q < nd; q++) {
        const real_t h = dt * itau_[b][q];
        const real_t m_new = (mb[o + q] + h * d[of + nodes[q]]) / (1.0 + h);
        kb[o + q] = (m_new - mb[o + q]) / dt;
      }
    }
  }
}

void ViscoelasticOperator::ExponentialEulerStep(Vector& m, real_t& t,
                                                real_t dt) {
  SetTime(t);
  if (!CacheMatches(m, t)) {
    UseUnrelaxedOperator();
    MFEM_VERIFY(ElasticUpdate(m, t),
                "ViscoelasticOperator::ExponentialEulerStep: elastic solve "
                "failed.");
    ComputeCurrentStrain();
  }
  EvaluateRelaxationTimes(d_, m);  // frozen over the step
  m.HostReadWrite();
  d_.HostRead();
  for (int b = 0; b < NumBranches(); b++) {
    Vector mb = Branch(m, b);
    LocalExponentialUpdate(b, dt, mb, d_);
  }
  t += dt;
  SetTime(t);
  cache_valid_ = false;  // u is not consistent with the new state
}

void ViscoelasticOperator::ExponentialTrapezoidStep(Vector& m, real_t& t,
                                                    real_t dt) {
  SetTime(t);
  // d^n = D u^n with the unrelaxed operator; reuse if the previous step (or
  // a SolveElastic) left it consistent.
  if (!CacheMatches(m, t)) {
    UseUnrelaxedOperator();
    CheckSolve(ElasticUpdate(m, t),
               "ViscoelasticOperator::ExponentialTrapezoidStep (start)");
    ComputeCurrentStrain();
  }
  d_prev_ = d_;
  EvaluateRelaxationTimes(d_prev_, m);  // predictor: start

  // ETD1 prediction of the step (times and strain frozen at the start),
  // kept for the error estimate.
  m_start_ = m;
  predictor_diff_ = m;
  m_scale_.SetSize(m.Size());
  predictor_diff_.HostReadWrite();
  d_prev_.HostRead();
  for (int b = 0; b < NumBranches(); b++) {
    Vector pb = Branch(predictor_diff_, b);
    LocalExponentialUpdate(b, dt, pb, d_prev_);
  }

  last_passes_ = 0;
  for (int pass = 0;; pass++) {
    SetEffectiveModulus(dt, Scheme::ExponentialTrapezoid);
    problem_.AssembleForce(t + dt);
    if (force_hook_) {
      force_hook_(t + dt);
    }
    EnsureTrapezoidWeights(dt);
    m_start_.HostRead();
    d_prev_.HostRead();
    for (int b = 0; b < NumBranches(); b++) {
      Vector mb = Branch(m_start_, b);
      const Array<int>& nodes = nodes_[b];
      const int nd = nodes.Size();
      dual_.SetSize(nd * nc_);
      dual_.HostWrite();
      for (int q = 0; q < nd; q++) {
        const real_t e = etw_e_[b][q], alpha = etw_alpha_[b][q];
        for (int c = 0; c < nc_; c++) {
          dual_[c * nd + q] =
              e * mb[c * nd + q] + alpha * d_prev_[c * nd_ + nodes[q]];
        }
      }
      ApplyBranchModulus(b, dual_, zeta_);
      AddCoupledForce(b, zeta_);
    }
    FlushCoupledForce();
    CheckSolve(problem_.Solve(),
               "ViscoelasticOperator::ExponentialTrapezoidStep");
    ComputeCurrentStrain();  // d^{n+1}

    m.HostReadWrite();
    m_start_.HostRead();
    d_prev_.HostRead();
    d_.HostRead();
    for (int b = 0; b < NumBranches(); b++) {
      Vector mb = Branch(m, b);
      Vector m0 = Branch(m_start_, b);
      const Array<int>& nodes = nodes_[b];
      const int nd = nodes.Size();
      for (int q = 0; q < nd; q++) {
        const real_t e = etw_e_[b][q], alpha = etw_alpha_[b][q],
                     beta = etw_beta_[b][q];
        const int p = nodes[q];
        for (int c = 0; c < nc_; c++) {
          const int idx = c * nd + q, full = c * nd_ + p;
          mb[idx] = e * m0[idx] + alpha * d_prev_[full] + beta * d_[full];
        }
      }
    }
    last_passes_ = pass;
    bool more = false;
    if (!linear_ && pass < max_corrector_) {
      // Corrector: times at the midpoint state.
      old_itau_ = itau_;
      m_mid_ = m;
      m_mid_ += m_start_;
      m_mid_ *= 0.5;
      d_mid_ = d_;
      d_mid_ += d_prev_;
      d_mid_ *= 0.5;
      EvaluateRelaxationTimes(d_mid_, m_mid_);
      more = RelaxationTimeChange(old_itau_) >= corrector_tol_;
    }
    if (step_corrector_ && pass < step_corrector_cap_) {
      // Fired every pass (not short-circuited), so the load-law hook
      // tracks the latest state even when the time corrector already
      // demands another pass.
      const bool hook_more = step_corrector_(t + dt);
      more = more || hook_more;
    }
    if (!more) {
      break;
    }
  }

  m.HostRead();
  m_start_.HostRead();
  predictor_diff_.HostReadWrite();
  m_scale_.HostWrite();
  for (int j = 0; j < m.Size(); j++) {
    predictor_diff_[j] = m[j] - predictor_diff_[j];
    m_scale_[j] = std::max(std::abs(m_start_[j]), std::abs(m[j]));
  }
  t += dt;
  SetTime(t);
  // By construction u^{n+1} satisfies K_U u = f + sum B^T C m^{n+1}
  // (exactly when the internal order resolves eps(u)).
  UpdateCache(m, t);
}

real_t ViscoelasticOperator::ErrorEstimate(real_t rtol, real_t atol) const {
  real_t sum = 0.0;
  predictor_diff_.HostRead();
  m_scale_.HostRead();
  for (int j = 0; j < predictor_diff_.Size(); j++) {
    const real_t w = atol + rtol * m_scale_[j];
    const real_t r = predictor_diff_[j] / w;
    sum += r * r;
  }
  real_t n = static_cast<real_t>(predictor_diff_.Size());
#ifdef MFEM_USE_MPI
  if (parallel_) {
    real_t buf[2] = {sum, n}, g[2] = {0.0, 0.0};
    MPI_Allreduce(buf, g, 2, MPITypeMap<real_t>::mpi_type, MPI_SUM, comm_);
    sum = g[0];
    n = g[1];
  }
#endif
  return n > 0.0 ? std::sqrt(sum / n) : 0.0;
}

// --- observation -------------------------------------------------------------

bool ViscoelasticOperator::SolveElastic(const Vector& m, real_t t) {
  SetTime(t);
  if (CacheMatches(m, t)) {
    return true;
  }
  UseUnrelaxedOperator();
  const bool ok = ElasticUpdate(m, t);
  if (ok) {
    ComputeCurrentStrain();
    UpdateCache(m, t);
  }
  return ok;
}

void ViscoelasticOperator::SyncFields(const Vector& m) {
  Vector full;
  for (int b = 0; b < NumBranches(); b++) {
    BranchToFull(m, b, full);
    *m_out_[b] = full;
  }
}

void ViscoelasticOperator::RegisterFields(DataCollection& dc) {
  problem_.RegisterFields(dc);
  // One branch with the default label keeps the plain name; otherwise the
  // rheology's label (e.g. "<region>_branch<j>" for a CompositeRheology).
  for (int b = 0; b < NumBranches(); b++) {
    std::string name = "internal_variable";
    const std::string label = problem_.Rheology().BranchLabel(b);
    if (NumBranches() > 1 || label != "branch0") {
      name += "_" + label;
    }
    dc.RegisterField(name, m_out_[b].get());
  }
}

real_t ViscoelasticOperator::MinRelaxationTime() const {
  real_t itau_max = 0.0;
  for (const auto& it : itau_) {
    if (it.Size() > 0) {
      itau_max = std::max(itau_max, it.Max());
    }
  }
#ifdef MFEM_USE_MPI
  if (parallel_) {
    real_t g = 0.0;
    MPI_Allreduce(&itau_max, &g, 1, MPITypeMap<real_t>::mpi_type, MPI_MAX,
                  comm_);
    itau_max = g;
  }
#endif
  return itau_max > 0.0 ? 1.0 / itau_max : infinity();
}

// --- ODESolver adaptors ------------------------------------------------------

void ExponentialEulerSolver::Init(TimeDependentOperator& f) {
  ODESolver::Init(f);
  op_ = dynamic_cast<ViscoelasticOperator*>(&f);
  MFEM_VERIFY(op_, "ExponentialEulerSolver requires a ViscoelasticOperator.");
}

void ExponentialEulerSolver::Step(Vector& x, real_t& t, real_t& dt) {
  op_->ExponentialEulerStep(x, t, dt);
}

void ExponentialTrapezoidSolver::Init(TimeDependentOperator& f) {
  ODESolver::Init(f);
  op_ = dynamic_cast<ViscoelasticOperator*>(&f);
  MFEM_VERIFY(op_,
              "ExponentialTrapezoidSolver requires a ViscoelasticOperator.");
}

void ExponentialTrapezoidSolver::Step(Vector& x, real_t& t, real_t& dt) {
  op_->ExponentialTrapezoidStep(x, t, dt);
}

void AdaptiveExponentialTrapezoidSolver::Init(TimeDependentOperator& f) {
  ODESolver::Init(f);
  op_ = dynamic_cast<ViscoelasticOperator*>(&f);
  MFEM_VERIFY(op_, "AdaptiveExponentialTrapezoidSolver requires a "
                   "ViscoelasticOperator.");
}

void AdaptiveExponentialTrapezoidSolver::Step(Vector& x, real_t& t,
                                              real_t& dt) {
  real_t h = std::min(dt, dt_max_);
  h = std::max(h, dt_min_);
  for (;;) {
    trial_ = x;
    real_t t_trial = t;
    op_->ExponentialTrapezoidStep(trial_, t_trial, h);
    last_err_ = op_->ErrorEstimate(rtol_, atol_);
    // A NaN estimate is a rejected step shrunk by the floor factor.
    const bool nan_err = std::isnan(last_err_);
    if ((!nan_err && last_err_ <= 1.0) || h <= dt_min_) {
      x = trial_;
      t = t_trial;
      accepted_++;
      break;
    }
    rejected_++;
    h = std::max(dt_min_,
                 h * (nan_err ? shrink_
                              : std::max(shrink_,
                                         safety_ / std::sqrt(last_err_))));
    MFEM_VERIFY(h > 0.0,
                "AdaptiveExponentialTrapezoidSolver: step size underflow.");
  }
  const real_t factor =
      std::isnan(last_err_) ? shrink_
      : last_err_ > 0.0
          ? std::min(grow_, std::max(shrink_, safety_ / std::sqrt(last_err_)))
          : grow_;
  dt = std::min(dt_max_, std::max(dt_min_, h * factor));
}

int AdaptiveExponentialTrapezoidSolver::Integrate(Vector& x, real_t& t,
                                                  real_t t_final, real_t& dt) {
  int steps = 0;
  while (t < t_final - 1e-14 * std::max<real_t>(1.0, std::abs(t_final))) {
    real_t h = std::min(dt, t_final - t);
    // Avoid a tiny last step: split the remainder in two if needed.
    if (t + h < t_final && t_final - (t + h) < 0.1 * h) {
      h = 0.5 * (t_final - t);
    }
    Step(x, t, h);
    dt = h;
    steps++;
  }
  return steps;
}

}  // namespace Calidore
