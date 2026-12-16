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

Nothing of the new set is here yet, and `-DBUILD_EXAMPLES=ON` builds
nothing for the moment.

The former set is in [`parked/`](parked/README.md). It is not built and
not maintained: its sources are kept as they were on the day they were
parked, for reference while their replacements are written, and each is
removed when its replacement lands. Until then the tests (`tests/`) are
the working instances of every class, and the benchmarks
(`benchmarks/README.md`) of whole runs.
