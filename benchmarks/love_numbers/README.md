# Love numbers

Load and tidal Love numbers of the spherically layered models, against
the radial solver of pyslfp, across formulations, solvers and CMB
treatments, with the response compared as fields as well. This README says
how to run it.

```
cd <build>/benchmarks/love_numbers
./run homogeneous --h 0.3 0.2 0.14 --order 2 3 --np 8
./run all --h 0.2 --order 2 3 --np 8 --field
./plot runs
```

`run.py` makes a case for each model and element size (the mesh, the model
on it and the reference, through `common/make_case.py`), runs the drivers
on it for each order, and skips what is already there (`--force` reruns,
`--remake` remakes the cases), so a sweep can be extended later or on
another machine. `all` is every model of `common/models.py`, including
`prem_6`, whose 21 km crust makes a mesh of millions of elements, and
`homogeneous_lithosphere`, meant for the viscoelastic family; name the
models to leave them out. `plot.py` prints the relative errors and writes
the figures, for one model or for all of them, with a summary in
`runs/summary.md`. On a larger machine only the numbers change:

```
./run inner_core prem_4 --h 0.1 0.07 0.05 --order 2 3 --np 128 --lmax 10 \
    --field --partition --out /scratch/love
./plot /scratch/love
```

With `--partition` each case is cut into the parts of the ranks beforehand
(`partition_case`, a serial program), and each rank reads its own; without
it every rank reads the whole mesh, which is simpler and costs each the
memory of the whole.

mfem can pair the entities that a `ParSubMesh` shares between ranks
wrongly when the mesh is read from parts, on some partitions
(`SharedEntityMismatch()` in `Calidore/submesh.hpp`). `check_submesh` says
whether a mesh and its parts are affected:

```
mpiexec -np 32 ../bin/check_submesh -p runs/inner_core/h0.3/parts_32
```

`run --partition` runs it on the parts it has had written and leaves a
case out whose parts are mismatched; the drivers check each SubMesh they
make and refuse to go on with one. Another number of ranks is the way
round it.

`--launcher-args` passes the MPI launcher further arguments (binding, host
files), `--mpiexec` names another launcher than the build's,
`--program-args` passes further options to the drivers (e.g.
`"-geps 1e-1"` or `"-kkt -kkt-order 1"`), and `--dry-run` prints the
commands of a sweep without running them. Each script has `--help`, and
so has each driver (`../bin/love_benchmark --help`).

## Outputs

```
runs/<model>/h<h>/                       the case: mesh, fields, manifest, reference
runs/<model>/h<h>/results_o<p><suffix>.json   love_benchmark (Love numbers, coefficients, radial functions, cost)
runs/<model>/h<h>/log_o<p><suffix>.txt
runs/<model>/h<h>/field_o<p><suffix>.json     field_benchmark, with --field
runs/<model>/h<h>/paraview_o<p><suffix>/      with --field --paraview
runs/<model>/h<h>/parts_<np>/                 with --partition
runs/<model>/*.png                       plot.py: errors, love_numbers, timing, profiles,
                                         field_<run>, field_spectrum, convergence, field_convergence
runs/summary.md                          plot.py: one row per run
runs/cmb_summary.md                      cmb_report.py
```

The suffix names the variant: `_<method>` for a method other than
`dahlen`, `_<cmb>` for a CMB treatment other than `full`, `_map<A>` for a
mapped run, `_schur` for the Schur solver, `_combined` for combined
solves.

## The buffer

The buffer shell is 0.4 of the radius by default (`--buffer`). At 0.2
the mesher makes it one layer of tetrahedra, each touching both spheres,
at every element size down to 0.14. The Eulerian methods do not mind:
their potential is smooth across it. The referential methods continue
the displacement across the buffer with a taper, and their potential
there carries the taper times the background gravity; with one
quadratic element across and the quadratic taper that was once the
default, the load Love numbers of every referential method had an
error of 1e-2 that the mesh did not reduce. The taper is now linear
(`-taper`; `-taper-radial 2` matches it to gravity as well). A case
made before the change keeps its buffer: `--remake` remakes it.

## The methods

`--method` sweeps the formulations over the same case, one results file
(and one series in every figure) each, with the wall times and iteration
counts compared in `timing.png` and in the summary:

```
./run aw_core --h 0.3 --order 2 --np 8 \
    --method dahlen gauged referential maxwell slip slip_broken --solver 1 0
./plot runs
```

| method | formulation |
|---|---|
| `dahlen` | Eulerian, fluid eliminated; `--cmb` picks its fluid-interface treatment |
| `dahlen` + `-profile-border <d>` (`run`'s default on the fluid models, d = 6) | the same with the degree-0 hole closed by the profile border: the perturbation of the fluid's pressure profile, one number on a neutral layer and a polynomial of degree d on a stratified one. The stratification of each fluid layer is the model's own, read from the case's model file (`bullen_excess`), and the border's layers end where it goes from neutral to stratified or jumps (`-profile-survey` leaves them to the border's own survey); a layer that states none is refused |
| `dahlen` + `-level-border <n>` (`run --level-border <n>`) | the same closure in its primal form, on an n-node grid in Phi_0 per fluid region |
| `referential` + `-level-border <n>` (love_benchmark directly) | the referential closure: the fluid eliminated through the potential glue with the wall seam and closed by the level border (identity mapping only; no tidal leg) |
| `referential` + `-profile-fluid <d>` (love_benchmark directly) | the fluid core by its pressure profile (`SetProfileFluid`): the profile from the case's radial model, the background the discrete equilibrium potential of that profile (`EquilibriumPotential`), the radial continuation over the core and the buffer. d = 0 a neutral core, one number; d > 0 a stratified one, gamma a polynomial of degree d in the level with the model's `bullen_excess`. One fluid region, of one layer of the model or several adjoining: a core in a solid shell, or a shell about an inner core (the continuation then from both walls, the inner core's rotations removed). With a degree the fluid is a stack of layers, neutral or stratified, whose breaks are the model's: the interfaces between its fluid layers, and the radii within a layer where its stratification changes. The models `*_split` have their fluid cut at those radii, so the mesh has interfaces there, which is the more accurate. `-profile-fluid-survey <bins>` finds further breaks from the profile's excess. `-eliminate-border` solves by eliminating the fluid's border in place of the fields (`SetProfileFluidCondensation`). With `-map <A>` the body is the same sphere relabelled (by the relabelling's formula; not with its interpolant or an interface shift); no tidal leg |
| `gauged` | Eulerian, the fluid in the displacement space with a gauge shear penalty |
| `referential` | the welded gauged referential formulation: bare moduli from the exported hydrostatic pressure `p0`, equilibrium stress `-p0 I` |
| `maxwell` | the referential formulation with the fluid by Maxwell relaxation (`SetFluid`'s default treatment, the general method): the core an artificial Maxwell solid relaxed to the secular static state; `-mxbeta` sets the physical-phase dt/tau |
| `slip` | the slipping fluid–solid interface, single-valued potential: broken displacement pair, normal-jump constraint by penalty and augmented Lagrangian, or by a KKT multiplier (`-kkt`) |
| `slip_broken` | the same with the potential broken per region as well |

`--solver 1 0` runs the Eulerian methods under both of their linear
solvers (block MINRES, and the Schur-complement CG with the `_schur`
suffix); the referential and slipping methods have their own solvers and
ignore the choice. The referential and maxwell methods take tidal
forcings through the referential tidal load; the slipping methods solve
the load problems only (no tidal numbers, no radial functions). All
need a case with the `p0` field; the slipping methods accept one fluid core inside
one solid shell, so no model with an inner core. The formulations
have driver options of their own (`-geps`, `-gref`, `-gauge-kkt`, `-theta`,
`-al`, `-sweep-tol`, `-kkt`, `-kkt-order`).

On a fluid core that is not neutrally stratified (the `bullen_core`
models, `bullen_mantle`, the PREM models) the compressible methods differ
from the Dahlen/pyslfp response by O(N²) at every degree, so converged
cross-method ladders split there; `aw_core`,
exactly neutral, is the model for comparing the methods. The
Maxwell relaxation resolves the secular limit there; the gauge-penalty
methods are defined only to the stratification band at N² ≠ 0.

`--map A` runs the referential methods from relabelled coordinates — the
relabelling family's benchmark, described in `../relabelling/README.md`.

## The CMB treatments

`--cmb full nomass uniform winkler` runs the Dahlen path under each
fluid-interface treatment, from the full stratified-fluid conditions to
the standard unmeshed-core condition of the GIA codes (`uniform`) and
buoyancy alone (`winkler`). `cmb_report.py` collates their
cost against their accuracy — setup and solve time, iterations and
potential unknowns, against the error relative to the reference and to
the full treatment on the same mesh (the approximation error alone) —
into `runs/cmb_summary.md`:

The upper three treatments coincide on a fluid of uniform density, which
no model here has (a unit test checks it,
`tests/TestMixedProblemFluid.cpp`), and separate on every model with a
fluid layer; the documented comparison runs `prem_4`:

```
./run prem_4 --h 0.2 --order 2 --lmax 5 --np 8 --cmb full nomass uniform winkler
./run prem_4 --h 0.2 --order 2 --lmax 5 --np 8 --method gauged
./cmb_report runs
```

The core stays meshed in every treatment, so the potential unknowns do
not change and the gain is solver-side only.

## The models

| name | layers |
|---|---|
| `homogeneous` | one uniform solid |
| `two_solid` | two uniform solids, every parameter jumping between them |
| `aw_core` | a neutrally stratified fluid core, a closed-form Adams–Williamson one (N² = 0 exactly), under a uniform solid mantle: the model for comparing the methods, shiftable with every member exactly neutral |
| `bullen_core_weak`, `bullen_core_strong` | `aw_core` with the core's bulk modulus raised by 2 % and by 50 %: the same density, gravity and mantle, and a stably stratified core whose Bullen parameter is 1.02 or 1.5 throughout, finite at the centre |
| `bullen_mantle` | a core of that kind (Bullen parameter 1.02) under a mantle that is itself stably stratified, every parameter of it linear in radius: stable throughout, the core weakly stratified as the Earth's is, and nothing singular at the centre |
| `bullen_mantle_stacked` | `bullen_mantle` with a core that is stably stratified below half its radius and neutral above: a fluid region that is a stack of layers, the transition a knot of the core and not an interface |
| `aw_mantle` | `aw_core`'s core under a mantle that is itself exactly neutral |
| `inner_core` | a uniform solid inner core, a neutrally stratified fluid outer core and a uniform mantle: the fluid a shell between two walls |
| `linear_solid` | one solid, density and velocities linear in radius |
| `bullen_mantle_stacked_split`, `prem_4_split` | the same bodies as `bullen_mantle_stacked` and `prem_4`, their fluid cut into layers of the model at the ends of its neutral stretches (two and four fluid layers) |
| `prem_4` | PREM without its ocean, isotropic, on four layers: inner core, outer core, lower mantle, upper mantle with the crust; its outer core made stable |
| `prem_6` | the same on six: the transition zone and the crust are layers of their own |
| `homogeneous_lithosphere` | `homogeneous` cut at 5700 km, so that the outer shell can stay elastic (viscoelastic family) |

A new model is a
function in `common/models.py` and an entry in `MODELS`. A solid layer
takes a constant or polynomial coefficients in the radius for each
parameter. A fluid layer is stably or neutrally stratified and is
described by its stratification: it holds its Bullen excess (the field
`bullen_excess`, zero where it is neutral), and its density is derived
from that, its P velocity and its mass (planetmodel's
`with_bullen_excess`). The PREM models keep the named boundaries and
merge what lies between them (`Model.coarsened`), each parameter within a
merged layer being the cubic closest to PREM's; PREM's outer core, which
is unstably stratified over part of its radius, is replaced by the stable
layer nearest to it (`Model.stabilised`), which takes about twenty
seconds each time such a model is built.

A case is solved in the units of `models.scales` (the outer radius, 5000
kg m^-3, and by default the time unit that makes G one);
`make_case --time-scale` sets another time unit, and G then takes the value
the manifest records, which is the one the driver uses.

## Radial functions and fields

`love_benchmark` writes, for the Eulerian methods, the radial functions
of each solution by layer (`-radial`, the default; `-no-radial` leaves
them out); `profiles.png` draws them over the reference's, with the
harmonic coefficients on the interfaces as points.

`--field` (or `--field-only`) runs `field_benchmark` as well, for the
Eulerian methods: an off-axis cap load summed over the degrees up to
`--field-lmax` (default 8), compared with the reference as fields (u over
the solid, phi over body and buffer). Its outputs give the maps
`field_<run>.png` and the error by degree `field_spectrum.png`;
`--paraview` writes the fields, the reference and their difference.
With a fluid layer and the naked Dahlen reduction the summed load
starts at degree 1 by default; `field_benchmark -lmin 0` (run by hand)
includes degree zero for either method and shows the naked Dahlen's
degree-zero difference from the reference.
Closed by a border (the profile border is the `run` script's default
on the fluid models) degree zero is included like any other.
The Love-number plots show the naked Dahlen's degree-zero point for the
same reason.

## Combined solves

`run.py --combined` runs `love_benchmark -combined`: one solve for the
sum of the unit loads of every degree from `lmin` to `lmax`, and one for
the sum of the tidal potentials of degree two and above, every degree's
numbers analysed from the one solution. The results,
`results_o<p>[_<method>]_combined.json`, keep their per-degree form with
`"combined": true`; the outer iterations and wall time of the two solves
are under `"combined_solves"`, and the per-degree counts and times are
null. The collating scripts read such files alongside those by degree
(`plot.py`; `cmb_report.py`, `campaign.py`'s scaling summary and
`talk_figures.py` through `common/costs.py`): a combined run's cost is
its one load solve for all the degrees, attributed once to the run and
labelled combined. `campaign.py --combined` runs the methods and CMB
stages this way (`../README.md`).

The discrete operator is not exactly rotationally invariant, so a load of
degree l leaks into the responses of the other degrees, which the solves
by degree discard and the combined solve adds to each degree's number. On
`aw_core` at h = 0.3, order 2, degrees 0 to 4, the difference is 2e-5 to
3.7e-3 relative, below the error against the reference in every entry.
The naked Dahlen fluid leaves degree zero out of the combined load,
since its degree-zero response differs from the reference by design (it
does not represent the fluid's compressibility there); closed by a
border it keeps it, as the other methods do.

## Resolution and h-refinement

The element size `--h` is that on every interface, in units of the outer
radius, capped at `--angular` (default 0.3) times the interface's radius,
so that a small inner core is still a sphere, and at `--thin` (default 4)
times the thickness of the layers it bounds; the size grows to twice
`--h` away from the interfaces. gmsh's Netgen optimiser removes the
slivers the mesher leaves. The geometry is of order two.

Each `--h` of a sweep is a case of its own, meshed afresh at that size:
refinement is by re-meshing, not by MFEM's uniform refinement, so a ladder
can take steps finer than a factor of two. `plot.py` draws the relative
error of each Love number against the element size at fixed order in
`convergence.png`, and of the cap-load fields in `field_convergence.png`,
with the observed rate fitted over the ladder and a table of the rates
printed alongside. The angular cap holds the elements of a deep interface
at a fixed size for every `--h` above it (0.165 on `aw_core`'s CMB), so
a convergence ladder is run with `--angular 1.0`:

```
./run aw_core --h 0.3 0.24 0.19 0.15 0.12 --order 2 3 --lmax 4 \
    --angular 1.0 --field --out ladder
./plot ladder
```
