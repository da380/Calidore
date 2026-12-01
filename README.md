# AdGIA: Forward and adjoint modelling of GIA

[![CI](https://github.com/da380/AdGIA/actions/workflows/ci.yml/badge.svg)](https://github.com/da380/AdGIA/actions/workflows/ci.yml)
[![Docs](https://github.com/da380/AdGIA/actions/workflows/docs.yml/badge.svg)](https://da380.github.io/AdGIA/)
[![License: BSD-3-Clause](https://img.shields.io/badge/License-BSD--3--Clause-blue.svg)](LICENSE)

An open-source finite-element library for modelling glacial isostatic
adjustment (GIA) and related processes of the solid Earth, such as
post-seismic deformation. It is built on [MFEM](https://mfem.org) and aims to
provide both the forward problem and its adjoints, to first and second order,
so that the sensitivity of observables to the Earth model, the load or the
source can be computed and used in inversion.

**Status.** The GIA forward problem is in place, in its traditional
form: quasi-static deformation of a self-gravitating, elastic or
viscoelastic body, with fluid regions, laterally varying and anisotropic
structure, general (non-hydrostatic, non-natural) reference states and
slipping fluid–solid interfaces; the sea-level equation solved
monolithically with the elastic operator, on the mixed and the referential
problems; rotational feedbacks (the traditional border and the generalised
Tisserand door); shoreline migration and the mesh refinement that follows
the shoreline; and ice histories read from the ICE-NG models — in serial
and in parallel (MPI). The first-order adjoints are in as well: static,
viscoelastic and gravitating, with the water and rotation feedbacks,
giving kernels for viscosity, ice load and moduli, each checked by
reciprocity and finite differences (`adjoint.hpp`), and the tangent-linear
problem along moduli, viscosity and load directions (`tangent.hpp`, gated
against finite differences and the adjoint), and the second-order adjoint,
the Hessian-vector product as the derivative of the kernels along a
direction (`second_order.hpp`, gated against finite differences of the
kernels); and the discrete flavour of both, the exact transpose of the
stepping and its derivative (`discrete_adjoint.hpp`,
`discrete_second_order.hpp`, gated by identities with the tangent and
by symmetry), the method a user option; and the measurement layer, each
observable yielding its value and its adjoint dual, so a data vector and
an adjoint force come from one definition (`measurement.hpp`,
`doc/methods/adjoints.md`). The library is under active development and is not yet
user-facing: interfaces move.

**Fluid regions.** For coupled elasto-gravity problems with fluid regions
on a hydrostatic background, Dahlen's mixed formulation closed by the
level border (`SetLevelBorder`, `doc/theory/dahlen_closure.tex`) is the static
method, at every degree and on any geometry with level walls. The Maxwell
relaxation of the fluid (`SetFluid`'s default treatment) is the general
dissipative route — any geometry, any stratification, any number of
regions — and the method where the hydrostatic assumption fails. The
gauge-penalty treatment is clean only for neutrally stratified fluids: at
N² ≠ 0 its semi-convergence is Rayleigh–Taylor growth, and answers are
defined only to the stratification band. The slipping and welded
formulations are finite idealisations of the dissipative completion and
serve as instruments.

## Quick start

```bash
# a minimal MFEM (see INSTALL.md, "Building a minimal MFEM first")
.github/ci/install_mfem.sh serial ~/mfem-serial

cmake -S . -B build -DMFEM_DIR=~/mfem-serial -DBUILD_EXAMPLES=ON
cmake --build build -j          # first build also generates the meshes
cd build/examples && ./love_numbers
```

`INSTALL.md` has the parallel build, every option, and the Python
pieces (mesh generation, benchmarks, earth-data tools).

## Library contents

The main pieces, by header in `include/AdGIA/` (`include/AdGIA.hpp`
includes them all), are

- the component ordering and node/component indexing of vector, matrix and
  symmetric tensor fields (`index.hpp`);
- integrators (`bilininteg.hpp`, `lininteg.hpp`): mixed bilinear/linear form
  integrators between vector, scalar and tensor nodal spaces and the strain
  interpolators; a general (anisotropic) elasticity integrator; the
  initial-stress stiffness split (material and geometric stiffness) and the
  referential gravity terms; the boundary integrators of fluid–solid and
  slipping interfaces; and the transformed diffusion integrator for Poisson
  problems on a reference domain. Most take an optional mapping and then
  assemble the pulled-back form. General-purpose coefficients are in
  `coefficient.hpp`;
- elastic tensor coefficients in the Mandel convention (`elastic_tensor.hpp`):
  isotropic, transversely isotropic (radially anisotropic), Voigt-matrix,
  rotated and deviatoric-projection tensors, the relabelling transformation of
  a tensor, and the conversion of seismological (PREM) moduli to the bare
  tensor of the general theory;
- the exterior Poisson machinery: a matrix-free Dirichlet-to-Neumann operator
  on a spherical outer boundary and multipole operators (`poisson.hpp`), built
  on real orthonormal harmonics on a circle or sphere, with synthesis of
  fields from coefficients and analysis of a finite-element field (scalar, or
  the radial or tangential part of a vector) on any spherical boundary
  (`spherical_harmonics.hpp`), and mesh queries (`mesh.hpp`);
- coupling of forms between a mesh and its `SubMesh`es through a signed dof
  injection, and the dof pairing of sibling SubMeshes (`submesh.hpp`);
- a linear quasi-static problem interface with traction and clamped
  reference implementations and the treatment of fluid regions by
  `SetFluid` — Maxwell relaxation by default, the gauge penalty for
  neutrally stratified fluids (`quasi_static_problem.hpp`); elastic and generalised Maxwell rheologies,
  isotropic or anisotropic, composite by region, with optional
  state-dependent relaxation (`rheology.hpp`, `relaxation_law.hpp`); and a
  viscoelastic time-dependent operator with explicit, implicit and
  exponential time stepping (`viscoelastic.hpp`);
- the self-gravitating problems, which implement the same interface so the
  viscoelastic layer runs on them unchanged: the mixed (Eulerian-potential)
  problem with Dahlen fluid regions or fluid regions treated by `SetFluid`
  (Maxwell relaxation or gauge penalty) (`mixed_problem.hpp`), and the
  fully referential problem about a general reference state, with its
  slipping-interface variant (`referential_problem.hpp`);
- bordered systems (`bordered.hpp`): block elimination of the scalar
  unknowns appended to a problem's system — the uniform sea-level term and
  the rotation vector — through a dense condensed border system, with the
  border-column solves cached across repeated solves;
- the adjoints (`adjoint.hpp`): the adjoint force (point-in-time and
  continuous terms), the forward trajectory store, kernel accumulators and
  the adjoint driver for static and viscoelastic problems, gravitating,
  with the water-load and rotation feedbacks; kernels for viscosity, ice
  load and moduli, and observation duals for displacement, potential,
  sea-level and rotation functionals;
- background states for the referential problems (`background.hpp`): the
  hydrostatic state of a radial model, its relabelled description, and
  minimum-norm and minimum-deviatoric equilibrium stress fields for
  aspherical bodies; the density feasibility functional of the
  equilibrium-figures programme and its adjoint-free derivative
  (`equilibrium_figures.hpp`);
- the sea-level machinery (`sea_level.hpp`, `rotation.hpp`,
  `centrifugal.hpp`): the water-load feedback and its uniform-term and
  angular-velocity borders on the mixed and the referential problems (`SetWaterLoad`,
  `SetRotation`, with elimination and monolithic solve routes),
  shoreline migration (`ShorelineMigration`), the surface layer
  (`SeaLevelOperator`: surface fields, sea-level postprocessing, the
  nodal CSV exchange format) and ice-history loading (`IceHistory`,
  fed by the pyslfp-backed scripts in `earth_data/`);
- the mapping (relabelling) layer (`mappings.hpp`): diffeomorphisms of the
  reference domain (identity, analytic, radial, tapered, grid-function),
  their interpolation, mapped meshes, and pull-back and Nanson coefficients;
- rigid-body and general null-space projectors and projected Krylov solvers
  for singular systems (`null_space.hpp`); Riesz maps identifying
  derivative duals with gradients in L2 and (iterated, vector-valued)
  Sobolev metrics (`riesz.hpp`), and the descent toolkit over them — the
  constrained metric and the projected nonlinear-CG and
  Levenberg–Marquardt Gauss–Newton loops (`descent.hpp`);
- the manifest that planetmodel writes beside a mesh, read by
  planetmodel's own C++ library, with the mesh and the fields of the
  model opened as it says and the attribute lists turned into the
  markers the problems take (`manifest.hpp`); a netCDF model file
  exported beside the mesh as MFEM coefficients, evaluated through
  planetmodel's interpolants at the integration points
  (`model_coefficient.hpp`), and fields on a mesh — sensitivity
  kernels — written back out as model files (`model_export.hpp`).

Serial and parallel (MPI) paths are provided throughout.
`examples/love_numbers.cpp` shows the self-gravitating machinery end to end:
load and tidal Love numbers read off one solve per degree.

## Documentation

The API is documented in the headers: the Doxygen pages are hosted at
[da380.github.io/AdGIA](https://da380.github.io/AdGIA/), rebuilt from `main`
by CI, and are built locally with `BUILD_DOCS`.

The practical documentation:

| Document | Subject |
|---|---|
| `INSTALL.md` | prerequisites, configuration, build options |
| `examples/README.md` | how to run the examples, and what each one does |
| `meshes/README.md` | mesh generation, the files written and the attribute conventions |
| `benchmarks/README.md` | the benchmark families: comparisons with independent reference solutions |
| `earth_data/README.md` | the earth-data tools: real-Earth datasets in, maps out (maps, NetCDF, ice-ng sampling, topography grids) |

The method, theory and benchmark notes are not yet settled and are
not kept in this repository.

## Installation

MFEM must be built first, and the Python tooling set up once; `INSTALL.md`
is the reference for both, for the serial and parallel configure lines,
every option with its default and installation.

## Examples

The programs in `examples/` demonstrate the library on small problems, most
of them checked against an exact solution, a closed form or a second
formulation. They are run from the build's `examples/` directory, show
their fields in [GLVis](https://glvis.org) and write their curves as CSV
tables plotted by the `plot_csv.py` script the build puts beside them.
**`examples/README.md`** explains how to run them and look at the results,
and describes each one.

### Meshes

The gmsh meshes the examples and tests read are not in the repository: they
are generated into the build's `data/` directory at build time by the short
Python scripts in `meshes/`, each with a JSON manifest saying which
attribute is which layer or interface. `meshes/README.md` lists the scripts,
the files they write, the attribute conventions, higher-resolution
regeneration and the coastline-refined Earth; `INSTALL.md` gives the
Python requirements.

## License

AdGIA is distributed under the BSD 3-clause license ([LICENSE](LICENSE)),
the same license as MFEM.
