# Installing Calidore

## Building a minimal MFEM first

Calidore needs nothing of MFEM beyond its core: no PETSc, no SUNDIALS, no
GPU backends (some are optional additions, below). The quickest route is the script the CI uses, which runs
equally well on a workstation:

```bash
# serial: MFEM alone
.github/ci/install_mfem.sh serial  ~/mfem-serial

# parallel: hypre + MFEM with one MPI's wrappers; METIS from the system
sudo apt install libmetis-dev        # or set METIS_DIR
MPICC=mpicc MPICXX=mpicxx .github/ci/install_mfem.sh parallel ~/mfem-parallel
```

It builds the reference versions (MFEM v4.10, hypre 3.1.0; overridable
through `MFEM_VERSION`/`HYPRE_VERSION`) into the given prefix, which is
then the `MFEM_DIR` below. By hand, the minimum is:

- **serial** — MFEM with its defaults:
  `cmake -S mfem -B mfem/build -DCMAKE_BUILD_TYPE=Release` and build;
- **parallel** — hypre and MFEM compiled with the *same* MPI compiler
  wrappers (mixing MPIs is the usual cause of link and launch
  failures), plus a serial METIS 5:
  `cmake -S mfem -B mfem/build -DMFEM_USE_MPI=YES
  -DCMAKE_CXX_COMPILER=mpicxx -DHYPRE_DIR=<hypre prefix>
  -DMETIS_DIR=/usr`.

MFEM v4.10 is the reference (what the CI tests against); v4.9 is also
known to work — the full test suite passes on both.

### Optional: kernels for this machine, libCEED, MFEM for CUDA, SUNDIALS

None is needed: operators applied with no matrix (`SetMatrixFree`, the
integrators' partial assembly) run with MFEM alone, by kernels in
`src/kernels/`. Each of these adds to that:

- **`-DCALIDORE_NATIVE_KERNELS=ON`** — the kernel sources alone are compiled
  with `-march=native`. On a machine with AVX2 or AVX-512 the kernel for
  tetrahedra then works on a block of elements as one vector and is two
  to three times faster. The binaries need the machine they were built
  on, or one like it; off by default.

- **libCEED** — MFEM configured with `-DMFEM_USE_CEED=YES
  -DCEED_DIR=<libCEED>`. Calidore finds it through MFEM and then applies its
  forms as libCEED operators on the devices `ceed-cpu` or
  `ceed-cuda:/gpu/cuda/gen`, on tetrahedra as well as hexahedra. libCEED
  reads the sources in `src/ceed/` again at run time, from
  `CALIDORE_CEED_QFUNCTION_DIR` (a CMake cache path, the source directory by
  default): they have to be there when a program runs.
- **CUDA** — hypre and MFEM built for CUDA (`-DMFEM_USE_CUDA=YES`).
  Calidore's sources that hold device kernels (`src/kernels/`) are then
  compiled by the CUDA compiler, at C++20; the rest stays C++23.
  Configure Calidore with `-DCMAKE_NO_SYSTEM_FROM_IMPORTED=ON` if the MPI
  wrapper's own include directory holds another hypre's headers:
  otherwise Calidore is compiled against the wrong `HYPRE_config.h` and
  takes hypre to be on the host. The device is chosen at run time
  (`cpu`, `cuda`); the whole test suite runs on such a build on the host.

- **SUNDIALS** — a parallel MFEM configured with
  `-DMFEM_USE_SUNDIALS=YES -DSUNDIALS_DIR=<prefix>`, SUNDIALS built with
  the same MPI. Calidore finds it through MFEM and then builds the
  continuous adjoint integrated by CVODES (`cvodes_adjoint.hpp`), an
  adaptive reference for the fixed-step adjoints. Without it the class
  is left out and its test reports that there is nothing to test.

The tests that exercise the device routes read the device from the
environment, e.g. `CALIDORE_TEST_DEVICE=ceed-cpu ctest -R MatrixFree`.

## Prerequisites

1. **CMake** 3.26 or later.
2. **A C++23 compiler** (GCC 13, Clang 17 or later).
3. **MFEM**, built or installed. For the parallel build, a parallel MFEM
   (with hypre and METIS). See the [MFEM build
   instructions](https://mfem.org/building/). CMake needs the directory
   holding `MFEMConfig.cmake`, normally the MFEM build or install directory.
   The continuous integration tests against MFEM 4.10 and hypre 3.1.0;
   `.github/ci/install_mfem.sh serial|parallel <prefix>` builds and installs
   that MFEM (and hypre) with the MPI compiler wrappers it is given, and
   works on a workstation too.
4. **MPI** (optional), for the parallel build: the same MPI that hypre and
   MFEM were built with, for the compiler and for `mpiexec`.
5. **netCDF-C** (the development package, `libnetcdf-dev` on Ubuntu), for
   the model files of planetmodel's C++ library, which the build fetches
   automatically. When the MPI compiler's prefix ships its own libnetcdf
   (a PETSc install does, built against parallel HDF5), the parallel build
   links that copy instead of the system one.
6. **Python 3.12 or later** (examples, tests, benchmarks and earth-data
   tools only); see "The Python environment" below.
7. **Doxygen** (optional), for the API documentation.

## The Python environment

All of the Python tooling — the mesh generation in `meshes/`, the benchmark
scripts in `benchmarks/` (MPI builds only) and the earth-data tools in
`earth_data/` — shares **one** environment, the poetry project of the
repository root, made once:

```bash
cd <repo>
poetry env use python3.12   # only if your python3 is older than 3.12
poetry install              # planetmodel (gmsh, PyMFEM), pyslfp,
                            # matplotlib, netCDF4, ...
```

Poetry needs a Python ≥ 3.12 and does not pick one up by itself: on a
machine whose `python3` is older, the `poetry env use` line is needed
first — without it `poetry install` reports the mismatch and creates
nothing. The configure step finds the environment (the line
`Python tooling: the poetry environment ...`), so a build directory
configured before the environment existed is configured again
(`cmake .` there) to pick it up; until then the benchmark and
earth-data launchers refuse to run, with this recipe in their message.
`-DMESHES_PYTHON`, `-DBENCHMARKS_PYTHON` and `-DEARTH_DATA_PYTHON`
each override the shared environment with one of your own.

Mesh generation alone does not need poetry: without the environment, a
qualifying Python that CMake finds is used, and failing that a virtual
environment `meshes-venv` is created under the build directory and
`planetmodel[meshing,mfem]>=3.0.0,<4` installed there with pip
(`-DGENERATE_MESHES=OFF` skips generation). See `meshes/README.md`,
`benchmarks/README.md` and `earth_data/README.md`.

## Configure

In-source builds are refused; configure into a separate directory.

Serial:

```bash
cmake -S . -B build_serial \
      -DMFEM_DIR=/path/to/mfem_serial_build \
      -DBUILD_EXAMPLES=ON -DBUILD_TESTS=ON
```

Parallel:

```bash
cmake -S . -B build_parallel \
      -DUSE_MPI=ON \
      -DMFEM_DIR=/path/to/mfem_parallel_build \
      -DCMAKE_CXX_COMPILER=/path/to/mpic++ \
      -DMPI_C_COMPILER=/path/to/mpicc \
      -DMPI_CXX_COMPILER=/path/to/mpic++ \
      -DBUILD_EXAMPLES=ON -DBUILD_TESTS=ON
```

`CMAKE_PREFIX_PATH` may be given instead of `MFEM_DIR`. Naming the MPI
compiler wrappers matters when several MPI installations are present (use
those MFEM was built with). The launcher for the MPI tests and benchmarks is
`MPIEXEC_EXECUTABLE` if set; otherwise the `mpiexec` in the directory of the
C++ compiler (`CMAKE_CXX_COMPILER`) if there is one; otherwise whatever
CMake's `FindMPI` finds. Setting the C++ compiler to the MPI wrapper, as
above, therefore picks the `mpiexec` of the same MPI. `CMAKE_CXX_COMPILER`
takes effect only on a fresh build directory.

| Option | Default | Effect |
|---|---|---|
| `USE_MPI` | `OFF` | build against a parallel MFEM; enables the parallel classes, examples and tests |
| `BUILD_EXAMPLES` | `OFF` | build the programs in `examples/` (none at present: the set is being rebuilt, see `examples/README.md`) |
| `BUILD_TESTS` | `OFF` | build the test suite in `tests/` (googletest is fetched at configure time) |
| `BUILD_BENCHMARKS` | `OFF` | build the benchmark drivers and the launchers of their scripts into `<build>/benchmarks`; needs `USE_MPI` (skipped with a message otherwise) |
| `BENCHMARKS_PYTHON` | the root poetry environment | the Python interpreter the benchmark launchers use; falls back to `python3`, with a warning, when neither is available |
| `EARTH_DATA_PYTHON` | the root poetry environment | the Python interpreter the earth-data launchers use; falls back to `python3`, with a message, when neither is available |
| `BUILD_DOCS` | `OFF` | generate the Doxygen documentation (HTML in `<build>/doc/html`) as part of the build |
| `GENERATE_MESHES` | on with examples or tests | generate the gmsh meshes into `<build>/data` |
| `MESHES_PYTHON` | the root poetry environment, else found or created | the Python interpreter used for mesh generation |
| `MESHES_SCALE` | `1` | factor on every generated mesh's element sizes (smaller is finer); changing it regenerates the whole set |

The usual CMake variables (`CMAKE_BUILD_TYPE`, `CMAKE_INSTALL_PREFIX`)
apply.

## Build, test, install

```bash
cmake --build build_serial -j 8
(cd build_serial && ctest)             # if BUILD_TESTS=ON
cmake --install build_serial           # optional
```

A first build with examples or tests spends a few minutes generating
meshes; later builds regenerate a mesh only when its script changes. The MPI
tests run at 1, 2 and 4 ranks.

Installation puts the library in `lib/`, the headers in `include/`, and the
CMake package files in `lib/cmake/Calidore`. With `BUILD_DOCS` the
generated HTML pages, `<build>/doc/html`, are installed as
`share/Calidore/html`.

## Using the installed library

```cmake
find_package(Calidore REQUIRED)
target_link_libraries(my_program PRIVATE Calidore)
```
