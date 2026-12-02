// The integrators' forms as libCEED operators; see
// Calidore/detail/ceed_operators.hpp. Without libCEED in mfem this file
// holds the functions' refusals alone.
#include "Calidore/detail/ceed_operators.hpp"

#include "Calidore/detail/pa_kernels.hpp"

#ifdef MFEM_USE_CEED
#include <ceed.h>

#include <string>

#include "displacement_block_qf.h"
#include "potential_block_qf.h"
#include "fem/ceed/interface/basis.hpp"
#include "fem/ceed/interface/restriction.hpp"

#define CALIDORE_CEED_CHECK(call) \
  MFEM_VERIFY((call) == CEED_ERROR_SUCCESS, "Calidore: a libCEED call failed.")
#endif

namespace Calidore::detail {

#ifdef MFEM_USE_CEED

bool HasCeed() { return true; }

namespace {

// A form on an H1 space whose work at the quadrature points is a
// QFunction of the reference gradients, with or without the values, and
// of data kept at the points.
class PointDataCeedOperator : public mfem::ceed::Operator {
 public:
  // source: the QFunction's file in CALIDORE_CEED_QFUNCTION_DIR and its name,
  // "file.h:Name". n: the data at a point. values: the QFunction takes
  // and gives values as well as gradients.
  PointDataCeedOperator(const mfem::FiniteElementSpace& fes,
                        const mfem::IntegrationRule& ir,
                        const mfem::Vector& data, int n,
                        CeedQFunctionUser function, const char* source,
                        bool values) {
    Ceed ceed = mfem::internal::ceed;
    const CeedInt ne = fes.GetNE();
    const CeedInt nq = ir.GetNPoints();
    const CeedInt vdim = fes.GetVDim();
    const CeedInt dim = fes.GetMesh()->Dimension();
    MFEM_VERIFY(data.Size() == static_cast<long long>(n) * nq * ne,
                "PointDataCeedOperator: size of the data.");
    n_ = n;
    points_ = static_cast<long long>(nq) * ne;

    // mfem's, and kept by mfem: not destroyed here.
    CeedBasis basis;
    CeedElemRestriction restriction;
    mfem::ceed::InitBasis(fes, ir, ceed, &basis);
    mfem::ceed::InitRestriction(fes, ceed, &restriction);

    // The data as they are laid out: component, point, element.
    const CeedInt strides[3] = {n, 1, n * nq};
    const CeedSize size = static_cast<CeedSize>(n) * nq * ne;
    CALIDORE_CEED_CHECK(CeedElemRestrictionCreateStrided(
        ceed, ne, nq, n, size, strides, &data_restriction_));
    CALIDORE_CEED_CHECK(CeedVectorCreate(ceed, size, &data_));
    CALIDORE_CEED_CHECK(CeedVectorSetArray(
        data_, CEED_MEM_HOST, CEED_COPY_VALUES,
        const_cast<CeedScalar*>(data.HostRead())));

    const std::string path =
        std::string(CALIDORE_CEED_QFUNCTION_DIR "/") + source;
    CALIDORE_CEED_CHECK(CeedQFunctionCreateInterior(ceed, 1, function,
                                                 path.c_str(), &qfunction_));
    if (values) {
      CALIDORE_CEED_CHECK(
          CeedQFunctionAddInput(qfunction_, "u", vdim, CEED_EVAL_INTERP));
    }
    CALIDORE_CEED_CHECK(
        CeedQFunctionAddInput(qfunction_, "du", vdim * dim, CEED_EVAL_GRAD));
    CALIDORE_CEED_CHECK(
        CeedQFunctionAddInput(qfunction_, "data", n, CEED_EVAL_NONE));
    if (values) {
      CALIDORE_CEED_CHECK(
          CeedQFunctionAddOutput(qfunction_, "v", vdim, CEED_EVAL_INTERP));
    }
    CALIDORE_CEED_CHECK(
        CeedQFunctionAddOutput(qfunction_, "dv", vdim * dim, CEED_EVAL_GRAD));

    CALIDORE_CEED_CHECK(CeedOperatorCreate(ceed, qfunction_, CEED_QFUNCTION_NONE,
                                        CEED_QFUNCTION_NONE, &oper));
    if (values) {
      CALIDORE_CEED_CHECK(CeedOperatorSetField(oper, "u", restriction, basis,
                                            CEED_VECTOR_ACTIVE));
      CALIDORE_CEED_CHECK(CeedOperatorSetField(oper, "v", restriction, basis,
                                            CEED_VECTOR_ACTIVE));
    }
    CALIDORE_CEED_CHECK(CeedOperatorSetField(oper, "du", restriction, basis,
                                          CEED_VECTOR_ACTIVE));
    CALIDORE_CEED_CHECK(CeedOperatorSetField(oper, "data", data_restriction_,
                                          CEED_BASIS_NONE, data_));
    CALIDORE_CEED_CHECK(CeedOperatorSetField(oper, "dv", restriction, basis,
                                          CEED_VECTOR_ACTIVE));
    CALIDORE_CEED_CHECK(CeedOperatorCheckReady(oper));

    height = width = fes.GetVSize();
    CALIDORE_CEED_CHECK(CeedVectorCreate(ceed, height, &v));
    CALIDORE_CEED_CHECK(CeedVectorCreate(ceed, width, &u));
  }

  // One component of the data, at every point: read, and written.
  void GetComponent(int c, mfem::Vector& out) const {
    out.SetSize(static_cast<int>(points_));
    mfem::real_t* o = out.HostWrite();
    const CeedScalar* a = nullptr;
    CALIDORE_CEED_CHECK(CeedVectorGetArrayRead(data_, CEED_MEM_HOST, &a));
    for (long long i = 0; i < points_; i++) {
      o[i] = a[n_ * i + c];
    }
    CALIDORE_CEED_CHECK(CeedVectorRestoreArrayRead(data_, &a));
  }
  void SetComponents(int c0, const mfem::Vector& in0, int c1,
                     const mfem::Vector& in1) {
    MFEM_VERIFY(in0.Size() == points_ && in1.Size() == points_,
                "PointDataCeedOperator: size of a component.");
    const mfem::real_t* i0 = in0.HostRead();
    const mfem::real_t* i1 = in1.HostRead();
    CeedScalar* a = nullptr;
    CALIDORE_CEED_CHECK(CeedVectorGetArray(data_, CEED_MEM_HOST, &a));
    for (long long i = 0; i < points_; i++) {
      a[n_ * i + c0] = i0[i];
      a[n_ * i + c1] = i1[i];
    }
    CALIDORE_CEED_CHECK(CeedVectorRestoreArray(data_, &a));
  }

  ~PointDataCeedOperator() override {
    CeedQFunctionDestroy(&qfunction_);
    CeedVectorDestroy(&data_);
    CeedElemRestrictionDestroy(&data_restriction_);
  }

 private:
  CeedQFunction qfunction_ = nullptr;
  CeedVector data_ = nullptr;
  CeedElemRestriction data_restriction_ = nullptr;
  int n_ = 0;
  long long points_ = 0;
};

}  // namespace

std::unique_ptr<mfem::ceed::Operator> MakeDisplacementBlockCeedOperator(
    const mfem::FiniteElementSpace& fes, const mfem::IntegrationRule& ir,
    const mfem::Vector& data, bool isotropic, int extras) {
  CeedQFunctionUser function = nullptr;
  const char* source = nullptr;
#define CALIDORE_QFUNCTION(name)            \
  {                                      \
    function = name;                     \
    source = "displacement_block_qf.h:" #name; \
  }
  if (extras == pa::kNoExtras) {
    if (isotropic) CALIDORE_QFUNCTION(CalidoreElasticIsotropic)
    else CALIDORE_QFUNCTION(CalidoreElasticGeneral)
  } else if (extras == pa::kMassExtras) {
    if (isotropic) CALIDORE_QFUNCTION(CalidoreElasticMassIsotropic)
    else CALIDORE_QFUNCTION(CalidoreElasticMassGeneral)
  } else if (extras == pa::kGravityExtras) {
    if (isotropic) CALIDORE_QFUNCTION(CalidoreElasticGravityIsotropic)
    else CALIDORE_QFUNCTION(CalidoreElasticGravityGeneral)
  } else {
    MFEM_ABORT("MakeDisplacementBlockCeedOperator: extras.");
  }
#undef CALIDORE_QFUNCTION
  return std::make_unique<PointDataCeedOperator>(
      fes, ir, data, pa::DataSize(isotropic, extras), function, source,
      extras != pa::kNoExtras);
}

std::unique_ptr<mfem::ceed::Operator> MakePotentialBlockCeedOperator(
    const mfem::FiniteElementSpace& fes, const mfem::IntegrationRule& ir,
    const mfem::Vector& data) {
  return std::make_unique<PointDataCeedOperator>(
      fes, ir, data, pa::kPotentialDataSize, CalidorePotential,
      "potential_block_qf.h:CalidorePotential", true);
}

void GetCeedPointData(const mfem::ceed::Operator& op, int c,
                      mfem::Vector& out) {
  const auto* point = dynamic_cast<const PointDataCeedOperator*>(&op);
  MFEM_VERIFY(point, "GetCeedPointData: not an operator of point data.");
  point->GetComponent(c, out);
}

void SetCeedPointData(mfem::ceed::Operator& op, int c0,
                      const mfem::Vector& in0, int c1,
                      const mfem::Vector& in1) {
  auto* point = dynamic_cast<PointDataCeedOperator*>(&op);
  MFEM_VERIFY(point, "SetCeedPointData: not an operator of point data.");
  point->SetComponents(c0, in0, c1, in1);
}

#else

bool HasCeed() { return false; }

std::unique_ptr<mfem::ceed::Operator> MakePotentialBlockCeedOperator(
    const mfem::FiniteElementSpace&, const mfem::IntegrationRule&,
    const mfem::Vector&) {
  MFEM_ABORT("Calidore: mfem was built without libCEED (MFEM_USE_CEED).");
  return nullptr;
}

std::unique_ptr<mfem::ceed::Operator> MakeDisplacementBlockCeedOperator(
    const mfem::FiniteElementSpace&, const mfem::IntegrationRule&,
    const mfem::Vector&, bool, int) {
  MFEM_ABORT("Calidore: mfem was built without libCEED (MFEM_USE_CEED).");
  return nullptr;
}

void GetCeedPointData(const mfem::ceed::Operator&, int, mfem::Vector&) {
  MFEM_ABORT("Calidore: mfem was built without libCEED (MFEM_USE_CEED).");
}

void SetCeedPointData(mfem::ceed::Operator&, int, const mfem::Vector&, int,
                      const mfem::Vector&) {
  MFEM_ABORT("Calidore: mfem was built without libCEED (MFEM_USE_CEED).");
}

#endif

}  // namespace Calidore::detail
