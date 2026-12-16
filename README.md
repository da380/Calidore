# Calidore: Forward and adjoint modelling of GIA

[![CI](https://github.com/da380/Calidore/actions/workflows/ci.yml/badge.svg)](https://github.com/da380/Calidore/actions/workflows/ci.yml)
[![Docs](https://github.com/da380/Calidore/actions/workflows/docs.yml/badge.svg)](https://da380.github.io/Calidore/)
[![License: BSD-3-Clause](https://img.shields.io/badge/License-BSD--3--Clause-blue.svg)](LICENSE)

A finite-element library for glacial isostatic adjustment (GIA) and
related quasi-static deformation of the solid Earth, such as co- and
post-seismic deformation. It is built on [MFEM](https://mfem.org) and
provides the forward problem together with its derivatives — tangent,
first-order adjoint and second-order adjoint — so that the sensitivity
of observables to the Earth model and to the load can be computed and
used in inversion.

**Status.** Calidore is under active development and is not yet
user-facing: interfaces move, and parts of what is listed below are
more settled than others. The tests and benchmarks say what is checked.

## What is here

- **The forward problem.** Quasi-static deformation of a
  self-gravitating elastic or viscoelastic body, in three dimensions and
  with lateral variations: generalised Maxwell rheologies, isotropic or
  anisotropic, with optional state-dependent relaxation; fluid regions;
  hydrostatic and general reference states; fault sources. Several time
  steppers, explicit, implicit and exponential.
- **Sea level.** The sea-level equation solved together with the
  elastic operator, with rotational feedback, shoreline migration and
  mesh refinement along the shoreline, and ice histories read from the
  ICE-NG models.
- **Derivatives.** The tangent-linear problem; first-order adjoints
  giving kernels for viscosity, elastic moduli and the ice load; and
  second-order adjoints giving Hessian-vector products. The adjoints
  come in two flavours, a user's choice: the continuous equations
  discretised, and the exact transpose of the time stepping. Each is
  checked against finite differences and against the others.
- **Measurements.** Observables (displacement, potential, sea level,
  rotation) defined once, each yielding its value and its adjoint force.
- **Operators with no matrix.** The main operators can be applied
  without assembling a matrix, on the host or on a GPU (CUDA, directly
  or through libCEED), with matching preconditioners.
- **Earth models and meshes.** Meshes and model files come from
  [planetmodel](https://github.com/da380/planetmodel); kernels can be
  written back out as model files.

Serial and parallel (MPI) builds are supported throughout.

## Quick start

```bash
# a minimal MFEM (see INSTALL.md, "Building a minimal MFEM first")
.github/ci/install_mfem.sh serial ~/mfem-serial

cmake -S . -B build -DMFEM_DIR=~/mfem-serial -DBUILD_EXAMPLES=ON
cmake --build build -j          # first build also generates the meshes
cd build/examples && ./love_numbers
```

Calidore needs only MFEM's core, netCDF-C and, for the meshes, Python.
A parallel build needs hypre and METIS as well. Optional: kernels
compiled for the machine, libCEED, CUDA, and SUNDIALS (a reference
adjoint by CVODES). `INSTALL.md` covers all of it.

## Documentation

The API is documented in the headers (`include/Calidore/`;
`include/Calidore.hpp` includes them all). The Doxygen pages are hosted
at [da380.github.io/Calidore](https://da380.github.io/Calidore/), rebuilt
from `main` by CI, and are built locally with `-DBUILD_DOCS=ON`.

| Document | Subject |
|---|---|
| `INSTALL.md` | prerequisites, configuration, build options, optional dependencies |
| `examples/README.md` | the examples: a new set is being written, and where the former one is |
| `meshes/README.md` | mesh generation, the files written and the attribute conventions |
| `benchmarks/README.md` | the benchmark families: comparisons with independent reference solutions |
| `earth_data/README.md` | the earth-data tools: real-Earth datasets in, maps out |

The examples in `examples/` are being rebuilt; the former set is in
`examples/parked/`, not built. Until the new one lands the tests are the
working instances of every class.
The notes on method and theory are not yet settled and are not kept in
this repository.

## License

Calidore is distributed under the BSD 3-clause license ([LICENSE](LICENSE)),
the same license as MFEM.
