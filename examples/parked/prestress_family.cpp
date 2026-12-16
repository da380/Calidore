/******************************************************************************
## Does the response to a load depend on the equilibrium stress?

A body's density and shape do not fix its equilibrium stress: the stresses
in balance with its weight are an affine family, one particular member
plus any self-equilibrated stress, a stress with no divergence inside and
no traction on the surface (SelfEquilibratedStress). This example takes a
homogeneous self-gravitating ball (a disc in 2-D), whose minimum-deviatoric
equilibrium stress is its hydrostatic pressure, adds a multiple of a
self-equilibrated stress, and asks what that does to the response to a
surface load.

1.  The reference: the potential (EquilibriumPotential), the discrete loads
    of the reference state (AssembleReferenceLoad), and the stress in
    balance with them with the smallest deviator
    (ReferenceEquilibriumStress): the hydrostatic pressure, to the mesh's
    accuracy.

2.  A self-equilibrated stress. It is made from a field that is in
    balance with nothing: a lateral compression confined to a lid under
    the surface, S = -w(r) (1 - e_r e_r), as of a shell that has cooled
    less than what it rests on. The class takes from it the part that
    would load the body; what is left is the lid's compression with the
    radial stress beneath that holds it. It is scaled so that the largest
    deviatoric stress is one.

3.  The response. For each amplitude alpha the body with the stress
    T* + alpha T0 is loaded by a surface mass with a degree-2 part
    (QuasiStaticSelfGravitatingProblem; its first iteration is the linear
    problem), and the mean and the degree-2 part of the surface's radial
    displacement are tabulated. The stress enters through the geometric
    stiffness of the tangent: a compressed lid is easier to bend.

One source serves the serial and the parallel build.

---
### Output

  prestress_family.csv         the two parts of the response against the
      amplitude of the self-equilibrated stress, relative to the response
      without it.
  prestress_family_stress.csv  the self-equilibrated stress against the
      radius: its radial and lateral parts, and those of the field it was
      made from.
  prestress_family_map.csv     (two dimensions) the self-equilibrated
      stress over the body, for plot_field_map.py.

---
### Command-Line Options

Options (defaults in brackets):
  -m    mesh [../data/disc_buffer_2d.msh]: attribute 1 the body, of unit
        radius, 2 the buffer.
  -o    polynomial order [2].
  -r    uniform refinements [0].
  -mu, -la   the Lame moduli of the body [5, 5] (rho = G = 1).
  -lid  thickness of the lid [0.25].
  -amax, -na   the largest amplitude [1] and the number of amplitudes on
        each side of zero [4].
  -s    size of the load [0.02].
  -nl / -lin   the response at finite strain, or the linear one [-lin].
******************************************************************************/

#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <vector>

#include "mfem.hpp"
#include "Calidore.hpp"
#include "field_map.hpp"
#include "radial_means.hpp"
#include "visualisation.hpp"

using namespace std;
using namespace mfem;
using namespace Calidore;

namespace {

#ifdef MFEM_USE_MPI
using MeshType = ParMesh;
using SubMeshType = ParSubMesh;
using SpaceType = ParFiniteElementSpace;
using FormType = ParLinearForm;
using FieldType = ParGridFunction;
bool Root() { return Mpi::Root(); }
#else
using MeshType = Mesh;
using SubMeshType = SubMesh;
using SpaceType = FiniteElementSpace;
using FormType = LinearForm;
using FieldType = GridFunction;
bool Root() { return true; }
#endif

real_t Degree2(const Vector& x) {
  const real_t c = x[x.Size() - 1] / x.Norml2();
  return 3.0 * c * c - 1.0;
}

// The radial and the mean lateral part of a tensor at a point.
void RadialAndLateral(const DenseMatrix& T, const Vector& x, real_t& radial,
                      real_t& lateral) {
  const int dim = x.Size();
  const real_t r = x.Norml2();
  radial = 0.0;
  if (r > 0.0) {
    for (int i = 0; i < dim; i++) {
      for (int k = 0; k < dim; k++) {
        radial += x(i) * T(i, k) * x(k) / (r * r);
      }
    }
  } else {
    radial = T.Trace() / dim;
  }
  lateral = (T.Trace() - radial) / (dim - 1);
}

}  // namespace

int main(int argc, char* argv[]) {
#ifdef MFEM_USE_MPI
  Mpi::Init(argc, argv);
  Hypre::Init();
#endif

  const char* mesh_file = "../data/disc_buffer_2d.msh";
  int order = 2, refinements = 0, amplitudes = 4;
  real_t mu_value = 5.0, lambda_value = 5.0, lid = 0.25, alpha_max = 1.0;
  real_t load_size = 0.02;
  bool nonlinear = false;

  OptionsParser args(argc, argv);
  args.AddOption(&mesh_file, "-m", "--mesh", "Mesh file.");
  args.AddOption(&order, "-o", "--order", "Polynomial order.");
  args.AddOption(&refinements, "-r", "--refine", "Uniform refinements.");
  args.AddOption(&mu_value, "-mu", "--mu", "Shear modulus.");
  args.AddOption(&lambda_value, "-la", "--lambda", "First Lame modulus.");
  args.AddOption(&lid, "-lid", "--lid", "Thickness of the lid.");
  args.AddOption(&alpha_max, "-amax", "--largest-amplitude",
                 "Largest amplitude of the self-equilibrated stress.");
  args.AddOption(&amplitudes, "-na", "--amplitudes",
                 "Amplitudes on each side of zero.");
  args.AddOption(&load_size, "-s", "--load", "Size of the load.");
  args.AddOption(&nonlinear, "-nl", "--nonlinear", "-lin", "--linear",
                 "The response at finite strain, or the linear one.");
  args.Parse();
  if (!args.Good()) {
    if (Root()) {
      args.PrintUsage(cout);
    }
    return 1;
  }
  if (Root()) {
    args.PrintOptions(cout);
    cout << setprecision(6) << scientific;
  }

  Mesh serial_mesh(mesh_file, 1, 1);
  const int dim = serial_mesh.Dimension();
  for (int l = 0; l < refinements; l++) {
    serial_mesh.UniformRefinement();
  }
  Vector lo, hi;
  serial_mesh.GetBoundingBox(lo, hi);
  const real_t r_outer = hi.Normlinf(), G = 1.0;
#ifdef MFEM_USE_MPI
  auto mesh = ParMesh(MPI_COMM_WORLD, serial_mesh);
  serial_mesh.Clear();
#else
  auto& mesh = serial_mesh;
#endif
  Array<int> body_attr({1}), buffer_attr({2});
  auto body = SubMeshType::CreateFromDomain(mesh, body_attr);
  auto buffer = SubMeshType::CreateFromDomain(mesh, buffer_attr);
  H1_FECollection fec(order, dim), fec_p(order - 1, dim);
  SpaceType fes_zeta(&mesh, &fec), fes_u(&body, &fec, dim),
      fes_buffer(&buffer, &fec, dim), fes_p(&body, &fec_p);
  const int dtn_degree = dim == 2 ? 16 : 8;

  // ---- 1. The reference: potential, loads, minimum-deviatoric stress.
  Vector density_values(mesh.attributes.Max());
  density_values = 0.0;
  density_values(0) = 1.0;
  PWConstCoefficient rho_ball(density_values);
  EquilibriumPotential potential(fes_zeta, rho_ball, {}, G, dtn_degree);
  ConstantCoefficient zero(0.0);
  potential.SetStart(zero);  // no fluid: the problem is linear
  const bool found = potential.Solve();
  MFEM_VERIFY(found, "The reference potential was not found.");
  auto E = NewRadialVacuumExtension(fes_u, fes_buffer, 1.0, r_outer);
  auto load =
      AssembleReferenceLoad(fes_u, fes_buffer, *E, potential.Potential(), G, {});
  ReferenceEquilibriumStress T_star(fes_u, fes_p, load);

  // ---- 2. A self-equilibrated stress, from a compressed lid.
  MatrixFunctionCoefficient lid_stress(
      dim, [&](const Vector& x, DenseMatrix& S) {
        const real_t r = x.Norml2();
        const real_t t = (r - (1.0 - lid)) / lid;
        const real_t w = t > 0.0 ? t * t * (3.0 - 2.0 * t) : 0.0;
        S.SetSize(dim);
        for (int i = 0; i < dim; i++) {
          for (int k = 0; k < dim; k++) {
            S(i, k) = -w * ((i == k ? 1.0 : 0.0) -
                            (r > 0.0 ? x(i) * x(k) / (r * r) : 0.0));
          }
        }
      });
  SelfEquilibratedStress T0_raw(fes_u, fes_p, lid_stress, nullptr,
                                &T_star.Solver());

  // Its size: the largest deviatoric stress, by which it is scaled; and
  // its radial and lateral parts against the radius.
  const int bins = 40;
  examples::RadialMeans means(bins, 4, 1.0);
  real_t largest = 0.0, pressure_scale = 0.0;
  {
    DenseMatrix T, S, P;
    Vector x(dim);
    means.Add(body, body_attr, {0, 1, 2, 3},
              [&](ElementTransformation& Tr, const IntegrationPoint& ip,
                  Vector& out) {
                T0_raw.Eval(T, Tr, ip);
                Tr.SetIntPoint(&ip);
                lid_stress.Eval(S, Tr, ip);
                Tr.SetIntPoint(&ip);
                T_star.Eval(P, Tr, ip);
                Tr.SetIntPoint(&ip);
                Tr.Transform(ip, x);
                RadialAndLateral(T, x, out(0), out(1));
                RadialAndLateral(S, x, out(2), out(3));
                const real_t mean = T.Trace() / dim;
                real_t dev2 = 0.0;
                for (int i = 0; i < dim; i++) {
                  for (int k = 0; k < dim; k++) {
                    const real_t d = T(i, k) - (i == k ? mean : 0.0);
                    dev2 += d * d;
                  }
                }
                largest = max(largest, sqrt(dev2));
                pressure_scale = max(pressure_scale, abs(P.Trace() / dim));
              });
    means.Reduce();
#ifdef MFEM_USE_MPI
    MPI_Allreduce(MPI_IN_PLACE, &largest, 1, MPITypeMap<real_t>::mpi_type,
                  MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &pressure_scale, 1,
                  MPITypeMap<real_t>::mpi_type, MPI_MAX, MPI_COMM_WORLD);
#endif
  }
  if (Root()) {
    cout << "\nThe reference: central pressure " << pressure_scale
         << " (shear modulus " << mu_value << ").\nThe self-equilibrated "
         << "stress: largest deviatoric stress " << largest
         << " before scaling to one.\n";
  }
  {
    examples::CsvTable table(
        "prestress_family_stress.csv",
        {"r", "radial", "lateral", "field_radial", "field_lateral"});
    table.Meta("title", "A self-equilibrated stress from a compressed lid")
        .Meta("x", "r")
        .Meta("xlabel", "radius")
        .Meta("y", "radial,lateral|field_radial,field_lateral")
        .Meta("ylabel", "self-equilibrated stress|the field it was made from")
        .Meta("note", "means over spheres; scaled to a largest deviatoric "
                      "stress of one");
    for (int b = 0; b < bins; b++) {
      if (means.weight[b * 4] > 0.0) {
        table.Row({(b + 0.5) / bins, means.Mean(b, 0) / largest,
                   means.Mean(b, 1) / largest, means.Mean(b, 2) / largest,
                   means.Mean(b, 3) / largest});
      }
    }
  }

  // A picture of it (two dimensions).
  if (dim == 2) {
    examples::FieldMap map("prestress_family_map.csv",
                           {"lateral_stress", "radial_stress",
                            "deviatoric_stress"});
    DenseMatrix T;
    Vector x(dim);
    map.Add(body, body_attr,
            [&](ElementTransformation& Tr, const IntegrationPoint& ip,
                Vector& v) {
              T0_raw.Eval(T, Tr, ip);
              Tr.SetIntPoint(&ip);
              Tr.Transform(ip, x);
              RadialAndLateral(T, x, v(1), v(0));
              const real_t mean = T.Trace() / dim;
              real_t dev2 = 0.0;
              for (int i = 0; i < dim; i++) {
                for (int k = 0; k < dim; k++) {
                  const real_t d = T(i, k) - (i == k ? mean : 0.0);
                  dev2 += d * d;
                }
              }
              v(0) /= largest;
              v(1) /= largest;
              v(2) = sqrt(dev2) / largest;
            });
  }

  // ---- 3. The response against the amplitude.
  ConstantCoefficient lambda(lambda_value), mu(mu_value);
  IsotropicElasticTensorCoefficient Xi(dim, lambda, mu);
  FunctionCoefficient sigma([&](const Vector& x) {
    return load_size * (1.0 + 0.5 * Degree2(x));
  });
  Array<int> surface(body.bdr_attributes.Max());
  surface = 0;
  surface[body.bdr_attributes.Max() - 1] = 1;
  ConstantCoefficient one(1.0);
  FunctionCoefficient Y(Degree2);
  FormType mean_form(&fes_u), degree2_form(&fes_u);
  mean_form.AddBoundaryIntegrator(new VectorBoundaryFluxLFIntegrator(one),
                                  surface);
  degree2_form.AddBoundaryIntegrator(new VectorBoundaryFluxLFIntegrator(Y),
                                     surface);
  mean_form.Assemble();
  degree2_form.Assemble();

  auto respond = [&](real_t alpha, real_t& h0, real_t& h2) {
    MatrixSumCoefficient T(T_star, T0_raw, 1.0, alpha / largest);
    QuadraticMaterialLaw law(dim, Xi, &T);
    QuasiStaticSelfGravitatingProblem problem(&fes_u, &fes_zeta, &fes_buffer,
                                              *E, law, rho_ball, G, dtn_degree);
    problem.SetSurfaceLoad(sigma, surface);
    if (!nonlinear) {
      problem.Options().max_iterations = 1;
    }
    const bool ok = problem.Solve();
    if (nonlinear && !ok && Root()) {
      cout << "  (not converged at alpha = " << alpha << ")\n";
    }
    const auto& u = static_cast<const FieldType&>(problem.Displacement());
    h0 = mean_form(u);
    h2 = degree2_form(u);
  };

  real_t h0_ref, h2_ref;
  respond(0.0, h0_ref, h2_ref);
  examples::CsvTable table("prestress_family.csv",
                           {"alpha", "mean", "degree2"});
  table.Meta("title", string("Response to a surface load against the "
                             "amplitude of a self-equilibrated stress (") +
                          (nonlinear ? "finite strain" : "linear") + ")")
      .Meta("x", "alpha")
      .Meta("xlabel", "largest deviatoric stress of the self-equilibrated "
                      "part (shear modulus " +
                          to_string(static_cast<int>(mu_value)) + ")")
      .Meta("y", "mean|degree2")
      .Meta("ylabel", "mean radial displacement, relative|degree-2 radial "
                      "displacement, relative")
      .Meta("note", "relative to the response with the minimum-deviatoric "
                    "stress alone; positive alpha is a compressed lid");
  if (Root()) {
    cout << "\n      alpha     mean (rel.)  degree 2 (rel.)\n";
  }
  for (int i = -amplitudes; i <= amplitudes; i++) {
    const real_t alpha = amplitudes > 0 ? alpha_max * i / amplitudes : 0.0;
    real_t h0 = h0_ref, h2 = h2_ref;
    if (i != 0) {
      respond(alpha, h0, h2);
    }
    table.Row({alpha, h0 / h0_ref, h2 / h2_ref});
    if (Root()) {
      cout << "  " << alpha << "  " << h0 / h0_ref << "  " << h2 / h2_ref
           << "\n";
    }
  }
  return 0;
}
