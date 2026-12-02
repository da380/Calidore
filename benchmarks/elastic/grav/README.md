# E2: the gravitating elastic tier

The second rung of the cross-code hierarchy (`../../README.md`): the
self-gravitating elastic response of spherical models — solid and
fluid–solid — compared across the three codes as conventional Love
numbers: the load numbers h' l' k' (Farrell's, referred to the load's
direct potential, geodetic sign) and the geodetic tidal numbers h l k
(NaN below degree 2). Degree 1 is in the centre-of-mass frame in every
code (k'_1 = -1 identically). Degree 0 of Calidore's Dahlen fluid is
benchmarked when the run closes the fluid by a border: the profile
border (`love_benchmark -profile-border <d>`, the default of the
love_numbers family's `run` script on the fluid models)
or the level border (`-level-border <n>`);
the naked reduction (no border; `run --level-border 0`) has a degree 0 that is wrong by
design, exhibited rather than benchmarked, and `from_results` writes it
as NaN. The Maxwell-core route also carries degree 0, at a cost.

**The reference here is pyslfp**: the most thoroughly tested of the
three (checked in its own suite against closed forms and an independent
Love-number code). There is no closed form for the compressible
gravitating ladder, so the tier is code-against-code with pyslfp as the
anchor; the incompressible homogeneous closed forms live in pyslfp's
own tests.

## Producing the exchange files

Columns `l hp lp kp hT lT kT`, dimensionless:

- **pyslfp** — from its checkout: `cd <pyslfp checkout> && poetry run python
  .../benchmarks/elastic/grav/pyslfp_reference.py --out <runs dir>`.
- **sl3dpp** — its `love_numbers` driver
  (`-DSL3DPP_BUILD_BENCHMARKS=ON`): `love_numbers <deck> <lmax>
  <out.txt>`, on the decks `common/decks.py` writes.
- **Calidore** — the existing `love_benchmark` (the love_numbers family,
  any method), converted: `./from_results results.json --out
  runs/e2_<model>_calidore.txt`. The JSON's numbers are already the
  conventional ones; the converter copies, never recomputes.

## Comparing

`./compare` (shared with E1). Measured at lmax 8:

- pyslfp ↔ sl3dpp (independent meshes, deck vs model object): at most
  5e-11 on homogeneous and two_solid — both converged.
- Calidore (dahlen, h 0.3, order 2, lmax 6) ↔ pyslfp: worst 2e-2 at the
  degree-resolution edge, ~1e-3 in the resolved channels; degree 1
  agrees at 1.4e-3 with k'_1 = -1 to rounding in both, a
  cross-code check of the centre-of-mass frame conventions.
- aw_core: 8.2e-8, entirely in h'_0; every degree l >= 1 below 1e-11,
  every other entry at most 3e-11 (k'_0). This is the deck, not the
  codes: aw_core's core has the closed-form Adams–Williamson vp, the one
  non-polynomial field of the ladder, so the default eight-knot deck
  reproduces the model only to spline accuracy (`decks.py` reports a
  round trip of 9.5e-7). Sixteen knots per layer (`decks.py aw_core
  --knots 16`, round trip 5.4e-8) bring h'_0 to 2.0e-9 with l >= 1
  unchanged: degree 0 is the channel sensitive to the core's
  compressibility profile, which is what the deck samples. Above degree
  0 every code makes the static-fluid reduction (the spectral codes'
  potential-only fluid regions as much as Calidore's Dahlen elimination),
  with a stratification term built from rho and drho/dr only, so kappa,
  the one field the deck approximates, enters only at degree 0, where
  the full compressible equations apply; the core's quadratic density
  the deck reproduces exactly. (Calidore meshes the model directly and
  never sees the deck.) Verdict: pyslfp (model object) and sl3dpp
  (deck) agree to the deck's own accuracy; write aw_core's deck with more
  knots when degree 0 is at stake, and quote `decks.py`'s round-trip
  error with the comparison.
- Calidore on aw_core (h 0.3, order 2, degrees 0–6, 8 ranks; the case by
  the love_numbers family's `run` script, `make_case aw_core --h 0.3
  --buffer 0.2 --angular 0.3 --thin 4 --lmax 10`, solved by
  `love_benchmark -o 2 -rt 1e-10 -s 1 -method dahlen|maxwell -lmin 0
  -lmax 6 -deg 16`). The Dahlen run is the NAKED reduction (no border):
  `from_results` leaves its degree 0 out (NaN) of the exchange file, so
  its worst is over l >= 1. The worst entry is h'_6 in both runs;
  seconds on 8 ranks:

  | route | worst | hp2 | hp1, lp1 | hp0 | s |
  |---|---|---|---|---|---|
  | dahlen | 3.6e-2 | 7.3e-3 | 1.8e-3, 1.7e-3 | – | 6.8 |
  | maxwell | 3.3e-2 | 1.4e-2 | 6.1e-4, 4.0e-5 | 4.4e-3 | 118.6 |

  The naked Dahlen degree 0 is wrong by design: h'_0 = −0.5223 against
  pyslfp's −0.12972, k'_0 = −2.20 against 0. The Maxwell core gets h'_0
  to 4.4e-3, at 17 times Dahlen's wall time. Closed by a border the
  Dahlen degree 0 is benchmarked (`../../love_numbers/README.md`).
