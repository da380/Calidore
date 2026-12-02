# Benchmarks

Comparisons of the library's solvers with independent reference solutions.
An example shows how a class is used; a benchmark says how accurate the
answer is, and at what cost.

The benchmarks are organised by family, one directory each with its own
scripts, drivers and README; `common/` holds what they share (the models,
the case builder, the case and mapping layers of the drivers), and
`campaign.py` is the master script that runs the families through stages.
A new family is a directory and a campaign stage.

The READMEs here say how to run them.

| family | problem | reference |
|---|---|---|
| `love_numbers/` | load and tidal Love numbers of spherically layered, self-gravitating elastic bodies, across formulations, solvers and CMB treatments, with the response as fields | the radial solver of [pyslfp](https://github.com/da380/pyslfp) |
| `relabelling/` | the mapped (aspherical) machinery: the same spherical physics from relabelled coordinates, the discrete change-of-variables identity, an aspherical reference body | the same, exact under the relabelling |
| `perturbation/` | derivatives of the response with respect to the model: the degree-0 interface-shift check | pyslfp on the perturbed models |
| `disc/` | the 2-D testing ground of the slipping interface: the gravity-free disc (welded against slip, interface shift, uniform pre-pressure) and the gravitating per-degree radial reference with its `explore` tool | closed-form disc solutions; the 1-D hp-FEM radial reference |
| `viscoelastic/` | the viscoelastic time stepping, in four sub-families: non-gravitating box and sphere problems, the stepper survey, Maxwell Love-number histories | exact modal/Talbot references; RK4 at a small step; pyslfp through the correspondence principle |
| `sea_level/` | the monolithic sea-level solve (`SetWaterLoad`): elastic fingerprints, with rotation, shoreline-migration and timing legs, and `--earth` — the same comparison on the real ICE-7G geography and the coastline-refined mesh, melting Greenland or West Antarctica; not a campaign stage, run through its launchers | pyslfp's pseudo-spectral solution of the same problem |
| `elastic/nongrav/` | E1 of the cross-code hierarchy: traction numbers of solid spherical models with gravity off, compared across pyslfp, sl3dpp and this library's traction problem (`traction_benchmark`) | the exact piecewise-homogeneous propagator (`common/analytic.py`) |
| `elastic/manufactured/` | the method of manufactured solutions for the static self-gravitating elastic problem on a solid body: an exact pair (u*, φ*) with the loads derived symbolically from the class's weak form, so the discretisation is measured against a closed form, with the convergence rates in h and order (`manufactured_benchmark`, `run`) | the exact fields of `fields.hpp` (`manufacture.py`) |
| `elastic/grav/` | E2: conventional Love numbers (load primed, geodetic tidal) of solid and fluid–solid spherical models, across the three codes — `love_benchmark` results converted by `from_results` | pyslfp's radial solver (itself checked against closed forms and an independent code) |

## The cross-code hierarchy

Besides the families above, this directory is the home of the
cross-code benchmark programme against the two spectral codes,
[sl3dpp](https://github.com/da380/sl3dpp) (C++, 1D and laterally
varying viscosity) and [pyslfp](https://github.com/da380/pyslfp)
(Python, the elastic oracle and the 1D viscoelastic reference). The
programme climbs a hierarchy rather than jumping to full sea-level
solves: **elastic** spherical models first (non-gravitating, where the
piecewise-homogeneous ladder has closed forms, then gravitating; solid,
then fluid–solid), then **viscoelastic loading without the sea-level
equation** (gravity and rotation switched separately; laterally varying
viscosity for the two codes that have it), and only then the **sea
level** tiers. The internal families above are benchmarks of a
different kind — references that are exact or independent of any other
code — and stay as they are.

Three conventions carry the programme:

- **One model definition.** The spherical ladder of `common/models.py`
  is the model set. pyslfp consumes the planetmodel objects directly;
  sl3dpp reads the same models as full-precision elastic decks written
  by `common/decks.py` (for the polynomial layers the deck *is* the
  model to rounding); the FE side meshes the objects as the families
  do.
- **One exchange format.** Each code reduces its answer to a small text
  file of named scalars and one table — SI, `%.17g`, provenance lines
  first — written and read by `common/exchange.py` and reproduced by
  hand in the C++ drivers. Comparisons read two such files and report
  relative differences; they never need the producing code. Degree 1 is
  compared in the centre-of-mass frame; degree 0 of a Dahlen run is
  compared when the fluid is closed by a border (the profile border is
  the default static route) and excluded,
  by design, for the naked reduction.
- **Tiered tolerances.** Where two codes solve the identical discrete
  problem (pyslfp and sl3dpp on the same deck and mesh rule), near
  machine precision. Across discretisations (FEM against spectral),
  the discretisation level, measured by refinement. The physical
  yardstick throughout is observational error: the codes must be
  reliable against it, not against machine epsilon.

## Setting up

The scripts run in the shared poetry environment of the repository root
(one environment for the meshes, the benchmarks and the earth-data
tools), which is made once:

```
cd <repo>
poetry env use python3.12   # only if your python3 is older than 3.12
poetry install              # planetmodel (gmsh, PyMFEM), pyslfp, matplotlib, ...
```

The project needs Python 3.12; poetry does **not** pick a newer
interpreter by itself — on a machine whose `python3` is older it reports
the mismatch and creates no environment, hence the `poetry env use`
first. The environment is found when the build is configured, so on a
build directory that existed before the environment did, run `cmake .`
there afterwards and look for the line `Benchmarks: scripts run with
...` — until then the launchers hold a bare `python3` and refuse to run,
with this recipe in their message.

The drivers are parallel programs, built with the library when it is
configured with `-DUSE_MPI=ON -DBUILD_BENCHMARKS=ON`, into
`<build>/benchmarks/bin/`. A benchmark is run from the build tree, like
the examples: in `<build>/benchmarks/<family>/` the build puts launchers
of that family's scripts, which start them with the Python environment
found at configuration (`BENCHMARKS_PYTHON` names another), the drivers
and the MPI launcher of that build:

| directory under `<build>/benchmarks/` | launchers |
|---|---|
| `.` | `campaign`, `collect` |
| `love_numbers/` | `run`, `plot`, `cmb_report`, `make_case` |
| `relabelling/` | `plot` |
| `perturbation/` | `perturbation_check`, `plot` |
| `disc/` | `check`, `explore` |
| `viscoelastic/box/` | `cases`, `reference`, `compare`, `study` |
| `viscoelastic/sphere/` | `meshes`, `cases`, `reference`, `study` |
| `viscoelastic/love/` | `make_case`, `from_results` |
| `viscoelastic/stepping/` | `survey` |
| `sea_level/` | `run`, `make_case` |

What a script writes goes where it is started, or to `--out`: `runs/`
beside the Love-number launchers for the sweeps, `runs_campaign/` for the
campaign, one directory per model holding its cases, results and figures.
Run the launchers in the build tree so that the outputs stay there; every
script refuses an output path inside the source tree (`common/outputs.py`).
The reference histories in `viscoelastic/love/references/` are committed
reference data, not outputs: they are updated by copying in a
regeneration written to the build tree.

## The master script

`<build>/benchmarks/campaign` runs the families stage by stage, behind two
profiles whose every default is a flag:

```
cd <build>/benchmarks
./campaign --profile local                    # rehearsal on this machine
./campaign --profile server --out /scratch/love
./campaign --profile server --stages methods field --lmax 20
./campaign --profile server --stages scaling --dry-run
./campaign --profile local --stages viscoelastic plot
./campaign --profile local --stages methods cmb plot --combined
```

- `--profile local`: the models `homogeneous`, `two_solid` and
  `aw_core`, h = 0.3, order 2, degrees 0–4, 8 ranks; the default stages
  run end to end in about an hour — the shape to validate before a server
  run.
- `--profile server`: six models (`homogeneous`, `two_solid`,
  `linear_solid`, `aw_core`, `inner_core`, `prem_4`), an h-ladder 0.2/0.15/0.1 at orders 2 and 3,
  degrees to 16, 100 ranks (sized for a 128-core shared-memory machine),
  both Eulerian solvers, and a weak-scaling stage whose rungs hold the
  unknowns per rank roughly constant (h ~ np^(-1/3)); consider
  `--partition` so that no rank reads a whole fine mesh.

The default stages are `methods`, `cmb`, `field`, `mapped`, `identity`,
`aspherical`, `perturbation`, `scaling` and `plot`. The stages
`viscoelastic` (Maxwell Love-number histories), `viscoelastic_box` and
`viscoelastic_sphere` (every study of those sub-families at the campaign's
profile) are opt-in: they run only when named with `--stages`. Everything
delegates to the family scripts, which skip work whose results exist, so
an interrupted campaign resumes where it stopped. The tree mirrors the
families:

```
<out>/love_numbers/<model>/h<h>/    cases, Love and field results
<out>/love_numbers/<model>/*.png    the family's figures (plot.py)
<out>/love_numbers/cmb_summary.md   the CMB cost-accuracy tables
<out>/relabelling/                  identity logs, aspherical results, aspherical.png
<out>/perturbation/<model>/         shifted profiles, references, runs, figures
<out>/scaling/                      the weak-scaling rungs
<out>/scaling_summary.md            their timings
<out>/viscoelastic_box/<study>/     (opt-in) the box studies, summaries and figures
<out>/viscoelastic_sphere/<study>/  (opt-in) the sphere studies
<out>/campaign_log.md               every command and stage outcome (appended)
```

`--combined` (opt-in) runs the Love numbers of the `methods` and `cmb`
stages combined (`run.py --combined`, `love_numbers/README.md`: one load
solve for all the degrees and one tidal solve), the results suffixed
`_combined` beside, not over, those by degree. It leaves the other stages
as they are: `field` has no Love solve, `mapped` checks an agreement of
the order of the combined solves' leakage between degrees, `perturbation`
differences exact solves by degree, `identity` and `aspherical` run other
drivers, and `scaling` times the solves by degree. The collating scripts
(`plot.py`, `cmb_report.py`, the scaling summary, `talk_figures.py`)
read either kind; a combined run's cost is its one load solve for all
the degrees, shown once and labelled combined, and `cmb_report.py`
tabulates the combined treatments apart from those by degree.

The campaign does not make every run:
the all-model sweep at h = 0.2, the uncapped `aw_core` h-ladder, the
`prem_4` CMB runs and the dense viscoelastic histories are made with the
family scripts.

## Bringing server runs home

`<build>/benchmarks/collect` packages a run tree as one tar.gz for
transfer, in tiers: by default the results alone (`*.json`, `*.md`,
`*.txt`, `*.csv`, `*.png`) — everything the collating scripts read,
tens of MB even for a server campaign, since it scales with the number
of runs and not with the meshes; `--figures` for the figures and
summaries only; `--with-cases` to add the case meshes and model fields;
`--full` for the whole tree. The archive's paths start with the tree's
name and a manifest records the host, date and source commit, so at the
other end it unpacks straight into a build tree and the collating
scripts work on it unchanged:

```
# on the server
cd <build>/benchmarks
./collect                       # runs_campaign_<host>_<date>.tar.gz

# at home
scp <server>:<build>/benchmarks/runs_campaign_*.tar.gz .
tar -xzf runs_campaign_*.tar.gz -C <build>/benchmarks
```

Unpacking overlays the tree onto any results already there; for repeated
pulls from a long campaign, rsync with the same suffix filters does the
incremental equivalent.

## Figures for talks and for the documentation

`talk_figures.py` draws single-message figures (`methods.png`,
`cmb.png`, `identity.png`, `derivative.png`, `aspherical.png`,
`ladder.png`, `models.png`, `viscoelastic.png`, `fieldmap.png`) from the
build-tree runs; every input is a flag whose default is the campaign's
location, so it is started from `<build>/benchmarks` with the poetry
environment's Python:

```
cd <build>/benchmarks
poetry -P <repo> run python <repo>/benchmarks/talk_figures.py --out talk
```

`talk_render.py` is a ParaView render of a cap-load solve, run with
`pvbatch` on the output of `run.py --field --paraview`.

## What the benchmarks establish

In brief:

- Every formulation agrees with the radial reference at the
  discretisation level on its domain of validity, and the cross-method
  spread at coarse resolution is mesh error, not physics. The welded
  mapped assembly passes a solver-level change-of-variables identity to
  ~1e-6; the slipping-interface forms under a mapping are not verified.
- On hydrostatic (spherical) models the Dahlen path closed by the
  profile border (`-profile-border <d>`)
  is the default static route: the cheapest here, as accurate as anything
  at l >= 1, and with the border its degree zero is right too (the naked
  reduction leaves degree zero to an arbitrary function, exhibited as the
  defect). The level border (`-level-border <n>`) is the primal form of the same closure
  and runs on request.
  The dearer formulations buy the slipping interface and the referential
  family's mapped machinery. None buys non-neutral core stratification:
  at N² ≠ 0 the gauged and referential (gauge-penalty) methods are
  band-limited, their answers defined only to the stratification band,
  and their semi-convergence there is Rayleigh–Taylor growth; the
  Maxwell relaxation (method `maxwell`) is physically right for any
  geometry and stratification but cannot resolve the displacement of a
  stratified fluid, which collapses to zero length scale at the
  boundary, so it is not the reference either. The slipping and welded
  formulations are finite idealisations of the dissipative completion
  and serve as instruments. The gauged and referential methods cost
  several times the Dahlen path per load solve, the slipping methods one
  to two orders of magnitude more.
- The standard unmeshed-core CMB condition (`uniform`) is safe for
  loading at l >= 2 (h' within 0.1 %, l'_2 and k'_2 ~0.3 %), about ten
  times worse on tides and so on the rotational feedback, which runs
  through the degree-2 tidal response; buoyancy alone (`winkler`) is safe
  for neither. At degree zero every naked Dahlen-family treatment is
  wrong; the profile and level borders (full treatment only) and the
  gauged method are right.

## The shared pieces (`common/`)

| file | what it does |
|---|---|
| `models.py` | the models, as planetmodel models in SI, and the units they are solved in |
| `analytic.py` | exact non-gravitating solutions of piecewise-homogeneous spheres: the E1 reference |
| `decks.py` | the ladder models as full-precision elastic decks: the bridge to sl3dpp |
| `exchange.py` | the cross-code exchange format: named scalars and one table, SI, with provenance |
| `make_case.py` | one case: mesh, fields and manifest through planetmodel, reference through pyslfp |
| `benchmark_case.hpp` | what the Love-number drivers share: a case set up as a problem, the analysis of its solution, the common options |
| `relabelling.hpp` | the mapped layer of the drivers: relabellings, interface shifts, exact radial profiles |
| `reference_field.hpp` | the reference solution as fields on the mesh |
| `viscoelastic_common.hpp` | what the box and sphere drivers share: the step grid, the schemes, the cost bookkeeping |
| `costs.py` | the cost of a run (by degree or combined) for the collating scripts |
| `drivers.py` | where a build's drivers are, and how the scripts run and log commands |
| `outputs.py` | the guard that keeps every script's output out of the source tree |

A model is defined once, in `models.py`, and both solvers are given that
object. planetmodel meshes its skeleton, with a buffer shell outside the
surface, and writes the density and the bulk and shear moduli as L2
GridFunctions on the mesh, so that a discontinuity at an interface stays
one; the manifest beside the mesh names the layers and interfaces, records
the units and G, says which layers are fluid, and holds the model's exact
one-sided field values on each interface. The driver reads all of it
through `planetmodel::MeshManifest` and sets nothing about the
model itself. pyslfp solves the same model on its own radial mesh.

Two delivery routes carry the material onto the problem. A case holds
the model as a netCDF model file (`case.model.nc`), and the Eulerian
methods build the constitutive coefficients from it by default
(`model_coefficient.hpp`: planetmodel's own interpolants evaluated at
the integration points), which is also the delivery route of models that
exist only as files. The `.gf` fields are the FE-exact route (a
discontinuity at an interface stays one): the referential methods read
them, and the Eulerian ones with `-gf-fields` or on a case without a
model file. The two routes agree to the solver tolerance on the
piecewise-polynomial models. The model file also carries what the mesh
fields cannot: the stratification of each fluid layer, its Bullen excess
(`bullen_excess`), where the model states it. Dahlen's fluid takes its
density gradient from that, with no derivative on the mesh, and the
profile border its layers; the driver refuses the profile border on a
fluid layer that states none. The viscoelastic sphere family's
`model_file.py` and the driver's `-model` flag do the same for a
(possibly lateral) viscosity, `tau = eta / mu` per Maxwell branch.
