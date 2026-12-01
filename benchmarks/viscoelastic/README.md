# Viscoelastic

Benchmarks of the viscoelastic time stepping (`ViscoelasticOperator`)
and of the rheologies, in four sub-families. Each has its own README,
and its launchers in `<build>/benchmarks/viscoelastic/<sub-family>/`.

| sub-family | what it tests | reference |
|---|---|---|
| [`box/`](box/README.md) | non-gravitating, solid-only problems on rectangular meshes, 2-D and 3-D: homogeneous bodies (the integrators alone), laterally uniform columns, Fourier-mode loading of layered slabs; general load histories, multi-branch rheologies, viscosity contrasts to 1e8 | exact: closed-form modes and convolutions, AAA + Talbot |
| [`sphere/`](sphere/README.md) | non-gravitating, solid-only layered balls (3-D) and discs (2-D) under surface loads of degree l; radial models, and smooth lateral viscosity contrasts to 1e4 for the integrators | exact for radial models (Euler-type radial system, AAA + Talbot); a much smaller step on the same mesh for lateral ones |
| [`love/`](love/README.md) | Maxwell load Love-number histories of gravitating spherical models (fluid cores, elastic lithosphere) | the time-stepped histories of pyslfp and sl3dpp, on the same steps |
| [`stepping/`](stepping/README.md) | the stepper survey on the clamped beam of `examples/viscoelastic_schemes` | RK4 at a small step |

The box and sphere sub-families separate the time integration and the
viscoelastic discretisation from gravity and fluids (and, for the box,
spherical geometry), which the quasi-static elastic benchmarks
(`love_numbers/`) test on their own; their references are exact to
~1e-10, so that a mismatch is the code's. The Love-number histories
remain the integrated test of the whole self-gravitating machinery.

The campaign runs the box
and sphere sub-families as its opt-in stages `viscoelastic_box` and
`viscoelastic_sphere`; the Love-number histories are run by hand
(`love/README.md`). Every script
here refuses to write into the source tree (`common/outputs.py`); run
them from the build tree.
