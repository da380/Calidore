# Examples

The examples are being rebuilt as a set that follows the order of the
theory:

1. gravity alone: the potential of a body;
2. equilibrium: the reference state of a body, its figure and its stress;
3. deformation at finite strain, with and without gravity, fluids,
   rotation, an ocean and ice;
4. linear deformation;
5. viscoelasticity, at finite strain and then linear;
6. adjoints and sensitivity kernels.

Each program will solve one problem or show one feature, check itself
against a closed form or a second formulation, and run a small case
under the test suite.

The set so far (`-DBUILD_EXAMPLES=ON` builds it):

| program | what it shows |
|---|---|
| `rotating_reference_state` | The reference state of an Earth-like body of two layers turning at the Earth's rate, made whole: its hydrostatic figure, the potential, the stress that holds the mantle, and the general class of deformation set up on them. Checked against Clairaut's equation. The body is `earth_like_model.hpp`, the steps `earth_like_reference.hpp`, which later programs start from. |
| `rotating_earth_melting_ice` | The whole of the static physics in one solve, on that body: an ice sheet melts into an ocean whose shores move, the mantle elastic at finite strain, the core a fluid, the rate of rotation and its axis unknowns, the water's mass and the angular momentum kept. The geography is closed forms (`analytic_geography.hpp`). Prints the change of the sea level, of the day's length and of the axis. |
| `rotating_earth_sea_level_kernels` | What a measurement of the sea is sensitive to, on that body and state: one adjoint solve with the tangent at the state found, and from it the kernel of the ice on the land and of the mantle's shear modulus through the mantle. Checked against differences of the residual and by a Taylor test (the state found again). Then the second order, a Hessian on a vector by two solves more and the third variation of the functional, with what the shores' moving leaves of the remainder measured. Writes the kernels at points for figures. |

The former set is in [`parked/`](parked/README.md). It is not built and
not maintained: its sources are kept as they were on the day they were
parked, for reference while their replacements are written, and each is
removed when its replacement lands. Until then the tests (`tests/`) are
the working instances of every class, and the benchmarks
(`benchmarks/README.md`) of whole runs.
