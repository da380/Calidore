#include <cstdlib>
#include <memory>
#include <numbers>

#include "TestCommon.hpp"

/*
  StrainCouplingOperator: (u, m) -> int m : eps(u) between a vector H1
  space and a space of symmetric tensors, with no matrix. Against the
  matrices of DomainSymmetricMatrixStrainIntegrator (six components) and
  DomainTraceFreeSymmetricMatrixDeviatoricStrainIntegrator (five): the
  action and the transpose's, on curved meshes of tetrahedra (the kernel
  dense in the element) and hexahedra (sum-factorised), the tensors of
  the order ViscoelasticOperator gives them and of another, with the
  default rule and with a given one.

  Set CALIDORE_TEST_DEVICE (e.g. to cuda) to run on a device.
*/

namespace {

constexpr double kPi = std::numbers::pi;

class DeviceEnvironment : public testing::Environment {
 public:
  void SetUp() override {
    const char* name = std::getenv("CALIDORE_TEST_DEVICE");
    device_ = std::make_unique<Device>(name ? name : "cpu");
  }
  void TearDown() override { device_.reset(); }

 private:
  std::unique_ptr<Device> device_;
};
const auto* const device_environment =
    testing::AddGlobalTestEnvironment(new DeviceEnvironment);

void Jiggle(const Vector& x, Vector& y) {
  y = x;
  const double s = 0.06;
  y[0] += s * std::sin(kPi * x[0]) * std::sin(kPi * x[1]);
  y[1] += s * std::cos(0.5 * kPi * x[0]) * std::sin(kPi * x[1]);
  y[2] += s * std::sin(kPi * x[2]) * std::cos(kPi * x[0]);
}

// hexahedra, trace-free, vector order, tensor order
using Param = std::tuple<bool, bool, int, int>;

class StrainCoupling : public testing::TestWithParam<Param> {};

TEST_P(StrainCoupling, IsTheMatrixOfTheStrainIntegrator) {
  const auto [hexahedra, tracefree, vector_order, tensor_order] = GetParam();
  auto mesh = Mesh::MakeCartesian3D(2, 2, 2,
                                    hexahedra ? Element::HEXAHEDRON
                                              : Element::TETRAHEDRON);
  mesh.SetCurvature(2);
  mesh.Transform(Jiggle);
  H1_FECollection vector_fec(vector_order, 3);
  L2_FECollection tensor_fec(tensor_order, 3);
  FiniteElementSpace vector_fes(&mesh, &vector_fec, 3);
  FiniteElementSpace tensor_fes(&mesh, &tensor_fec, tracefree ? 5 : 6,
                                Ordering::byNODES);

  for (const bool given_rule : {false, true}) {
    const IntegrationRule* ir =
        given_rule ? &IntRules.Get(mesh.GetTypicalElementGeometry(),
                                   vector_order + tensor_order + 1)
                   : nullptr;
    MixedBilinearForm a(&vector_fes, &tensor_fes);
    BilinearFormIntegrator* integ = nullptr;
    if (tracefree) {
      integ = new DomainTraceFreeSymmetricMatrixDeviatoricStrainIntegrator();
    } else {
      integ = new DomainSymmetricMatrixStrainIntegrator();
    }
    if (ir) {
      integ->SetIntRule(ir);
    }
    a.AddDomainIntegrator(integ);
    a.Assemble();
    a.Finalize();
    const double scale = a.SpMat().MaxNorm();

    StrainCouplingOperator B(vector_fes, tensor_fes, tracefree, ir);
    ASSERT_EQ(B.Height(), tensor_fes.GetVSize());
    ASSERT_EQ(B.Width(), vector_fes.GetVSize());
    for (int trial = 0; trial < 3; trial++) {
      auto u = RandomVector(vector_fes.GetVSize());
      Vector ma(tensor_fes.GetVSize()), mb(tensor_fes.GetVSize());
      a.SpMat().Mult(u, ma);
      B.Mult(u, mb);
      mb -= ma;
      EXPECT_LT(mb.Normlinf(), 1e-11 * scale * u.Normlinf());

      auto m = RandomVector(tensor_fes.GetVSize());
      Vector ua(vector_fes.GetVSize()), ub(vector_fes.GetVSize());
      a.SpMat().MultTranspose(m, ua);
      B.MultTranspose(m, ub);
      ub -= ua;
      EXPECT_LT(ub.Normlinf(), 1e-11 * scale * m.Normlinf());
    }
  }
}

INSTANTIATE_TEST_SUITE_P(
    Cases, StrainCoupling,
    testing::Values(Param{false, true, 2, 1}, Param{false, false, 2, 1},
                    Param{false, true, 3, 2}, Param{false, false, 3, 3},
                    Param{true, true, 2, 2}, Param{true, false, 2, 2},
                    Param{true, true, 3, 3}, Param{true, false, 3, 2},
                    Param{true, true, 4, 4}));

}  // namespace
