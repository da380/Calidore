# The disc family (2-D)

The 2-D testing ground of the slipping interface: its machinery against
exact references, at a cost that allows resolution ladders as a matter of
course. Three sub-families, in order of physics: the gravity-free disc and
its interface-shift leg and uniform-pre-pressure leg (finite-element
driver and checker), and the gravitating per-degree radial reference
(Python: reference modules and the `explore` tool; there is no
finite-element driver for the gravitating problem here).

## No gravity, no pre-stress

A fluid disc (bulk modulus `kappa_f` only) inside a plane-strain solid
annulus, loaded degree by degree with a normal traction
`-cos(l theta)` on the outer circle (at l = 1 the self-equilibrated
variant; see the note). The exact solution is closed form
(`disc_reference.py`): the fluid reduces to an area spring that is
inert for l >= 1, the annulus is a Michell problem, and the interface
derivative d(response)/d r_cmb is exact. Without gravity every
tangential slip is removable, so **welded == slip exactly**: the
welded-slip gap measures the constraint machinery and nothing else.

- `disc_reference.py` — the exact solutions and derivatives, with an
  internal validation suite (`python disc_reference.py`).
- `disc_benchmark.cpp` — the FE driver (one source, serial and
  parallel): `-method welded` (one continuous space on the body
  SubMesh, Tikhonov gauge refinements) or `-method slip`
  (broken spaces, nodal pairing, normal-jump penalty + augmented
  Lagrangian, as `examples/parked/sliding_fluid_ellipse.cpp`). Responses are
  extracted convention-free: the harmonic coefficient of the field
  divided by that of the known pattern on the same circle.
- `check.py` — runs the (order, refinement) ladder for both methods
  and checks: agreement with the reference converging down the
  ladder, and the welded-slip identity holding near solver tolerance
  on every ladder step. At l = 1 comparisons use the translation-invariant
  U + V per circle.

```
cd <build>/benchmarks/disc
./check --orders 2 3 --refinements 0 1 --lmax 4
```

The mesh is the canned `earth_fluidcore_2d.msh` (core
attribute 1, mantle 2, vacuum buffer 3 — the buffer stays outside the
displacement spaces), interface at r = 3483/6371.

## The shift leg

`-shift eps` solves the model with the interface at `r_cmb + eps`
through the mapped assembly on the same fixed mesh (the exact
`InterfaceShift` map of `benchmarks/common/relabelling.hpp`, with its
solid-side band at the kink): the covariant `ElasticTensorIntegrator`
volume forms, the Nanson constraint row, and the mapped rotation null
vectors. The map is the identity on and beyond the surface, so loads
and surface extraction are unmapped. `check --shift 0.02` runs both
methods at +/- eps and compares the central difference of the surface
responses against the exact interface derivative of the reference —
the welded run isolates the mapped volume operators under a jumping
F, the slip run adds the mapped constraint row on top.

## Uniform surface pressure

`-P0 p` solves about the pre-stressed reference state S_e = -P0 I
(uniform surface pressure, no gravity): bare moduli
(lam - P0, mu + P0), the geometric stiffness everywhere, mu_b = P0 in
the fluid, and B_Sigma with pi = P0 on the slip side
(NewSlipInterfaceMatrix) — an exact test of B_Sigma. The
reference collapses in effective variables: the
volume operator and interface conditions are the gravity-free ones, only
the loaded-surface rows change to the dead-traction amplitudes of
delta P . N. `check --P0 0.3` runs the ladder. Not combined with
`-shift`.

## Gravity: the per-degree radial reference

Two Python modules and an exploration tool, with no finite-element
side:

- `disc_models.py` — the gravitating twins in benchmark units (G = 1,
  radius 1): `fluid_core_2d` (uniform fluid core, N^2 < 0) and
  `aw_core_2d` (the closed-form Adams-Williamson core,
  rho = rho0 (1 - alpha x^2), kappa = -rho^2 g / rho', mass-matched so
  the mantle state is identical; N^2 = 0). Each carries rho, kappa, mu
  and the hydrostatic state (g, p0); `python disc_models.py` checks the
  AW identity, the mass match and the hydrostatic residual.
- `disc_radial.py` — `solve_degree(model, l, method=...)`: the
  theta-reduction of the code's weak forms under a dead surface
  traction, solved by 1-D hp-FEM, with three methods: `welded` (full
  fluid, continuous displacement), `slip` (full fluid, free-slip CMB
  with the B_Sigma and G_Sigma interface forms) and `dahlen` (the
  Eulerian mixed-class system with F1-F3, fluid displacement
  eliminated; at l = 0 closed by the level-mean border,
  verified against the welded solve). Degrees
  l = 0 and l >= 2 (not l = 1).
- `solve_degree_maxwell(model, l, ...)` — the Maxwell relaxation (the
  default `SetFluid` treatment of the library, here as a 1-D calculation), the secular time-stepping
  route: the core as an artificial Maxwell solid under a Heaviside
  load, backward Euler on the memory displacement, stopping on the
  SOLID displacement increment only (the fluid displacement does not
  converge and is not monitored). The trajectory is: elastic phase
  (~10 steps), configurational cascade of viscous gravitational
  relaxation modes (physical times 1e4+ tau — far beyond any
  "smallish multiple of tau"), and, at N^2 < 0, genuine
  Rayleigh-Taylor growth with no plateau window on `fluid_core_2d`.
  On stagnation the stepper escalates beta (L-stable backward Euler
  stabilises the growing modes; this is continuation in the per-step
  core shear gamma = mu_core/(1+beta) toward the static welded
  solve), converging in ~25-35 solves to the K0 fixed point — the
  welded eps -> 0 solution, independent of mu_core and the schedule
  exactly. `mode="plateau"` stops at the physical plateau instead;
  its gap to the limit (~3.5 % on fc l = 2) is a time-domain display
  of the N^2 ambiguity band.

The gate is the aw null test: on `aw_core_2d` the FOUR methods must
agree to solver precision (welded exact through the N^2 = 0
relabelling class, Dahlen exact because the reduction is the full
static fluid there, Maxwell because relaxation has nothing to select
at N^2 = 0); they agree to ~1e-10 at every degree, and every
interface-form sign is pinned by it. The validation also checks the
G -> 0 limit against the gravity-free reference (`disc_reference.py`), strict p-ladder
convergence on `aw_core_2d`, and records the `fluid_core_2d` p-ladder
drift, loosely bounded: on the non-neutral core the welded and slip
solves wander within a ~0.3 % envelope under refinement (a resolution
floor by physics; the Dahlen solve converges), so fixed-resolution
splits between the methods there are not decompositions.

```
cd benchmarks/disc
python disc_radial.py
```

### Exploring: `explore`

`explore.py` (launcher `<build>/benchmarks/disc/explore`) solves the
per-degree problems for any combination of model (`--model fc|aw`, with
`--kappa-scale` to stiffen the fc core and shrink N^2), degree, methods
(`welded`, `slip`, `dahlen`, `maxwell`, the last in `--maxwell-mode
converge` or `plateau`), element order (`--p`), element counts (`--nel`),
regulariser (`--eps-reg`) and gravity (`--G`, with `--no-gravity-reference` printing the
gravity-free closed form beside it). It prints the observables and the
splits between methods, with the Maxwell step and operator counts and the
physical plateau, and plots the radial profiles — the quickest way to see
the family's physics: all four methods coincide on the neutral core, while
on the non-neutral one the welded and slipping solves wander under
refinement, the Maxwell solve converges to its limit and the Dahlen solve
stands still.
