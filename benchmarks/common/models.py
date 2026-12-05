"""The spherically symmetric models of the Love-number benchmark.

A ladder of models of increasing complexity on an Earth-sized body, each
a planetmodel `Model` in SI:

  homogeneous      one solid layer of constant density and moduli
  homogeneous_lithosphere
                   the same body cut into an interior and an outer shell
                   (the viscoelastic benchmark's elastic lithosphere)
  two_solid        two solid layers with a jump in every parameter
  aw_core          a neutrally stratified fluid core, a closed-form
                   Adams-Williamson one (N^2 = 0 exactly), under a uniform
                   solid mantle
  inner_core       a uniform solid inner core, a neutrally stratified
                   fluid outer core and a uniform mantle: the fluid shell
                   between two walls
  linear_solid     one solid layer, density and velocities linear in radius
  bullen_core_weak, bullen_core_strong
                   aw_core with the core's bulk modulus raised so that its
                   Bullen parameter is 1.02 or 1.5 throughout: a stably
                   stratified core of uniform, finite stratification
  bullen_mantle    a core of that kind (Bullen parameter 1.02) under a
                   mantle that is itself stably stratified, every
                   parameter of it linear in radius: stable throughout,
                   weakly in the core, smooth at the centre
  bullen_mantle_stacked
                   bullen_mantle with a core that is stably stratified in
                   its lower half and neutral above: a fluid region that
                   is a stack of layers
  bullen_mantle_stacked_split, prem_4_split
                   the same bodies as bullen_mantle_stacked and prem_4,
                   their fluid cut into layers at the ends of its neutral
                   stretches, so that the mesh has interfaces there
  aw_mantle        aw_core's core under a mantle that is itself exactly
                   neutral
  prem_4           PREM without its ocean, isotropic, on four layers: inner
                   core, outer core, lower mantle, and the upper mantle
                   with the crust; its outer core made stable
  prem_6           the same on six: the transition zone and the crust are
                   layers of their own

The PREM models keep the named boundaries and merge what lies between
them (`Model.coarsened`): within a merged layer each parameter is the
cubic closest to PREM's, so that the model is smooth within its layers,
as the mesh takes it to be.

Every fluid layer is stably or neutrally stratified and is described by
its stratification: it holds its Bullen excess (the field
`bullen_excess`, zero where it is neutral), and its density is derived
from that, its P velocity and its mass
(`SelfGravitating.with_bullen_excess`).

The solid layers take a constant or the coefficients of a polynomial in
r / RADIUS for each parameter. The values are round numbers of the
Earth's order, so that the ratio rho g a / mu of gravitational to elastic
forces is of order one, as in the Earth. `model(name)` returns the model in SI and `scaled(model)`
the same model in the benchmark's units, in which the mesh is built and
the finite-element problem solved: lengths in units of the model's outer
radius, densities in units of `DENSITY_SCALE`, and times in units of
`time_scale`, by default the one that makes G equal to one.
"""
from __future__ import annotations

import functools
import math
from collections.abc import Callable, Sequence

import numpy as np
from planetmodel import (DENSITY, PREM, SCALAR, Elastic, Geometry,
                         LayeredIsotropicElastic, Model, PolynomialLayer,
                         RadialField, SelfGravitating, Skeleton,
                         as_layer_function, constant_field, gravity, kappa_mu,
                         polynomial_fit, polynomial_layer)
from scipy.interpolate import PPoly
from planetmodel.units import G_SI, Scales

#: The outer radius of the constructed models, in metres.
RADIUS = 6371.0e3

#: The density scale of the benchmark's units, in kg m^-3.
DENSITY_SCALE = 5000.0

#: Radii of the internal boundaries, in metres.
ICB = 1200.0e3
CMB = 3500.0e3
MID_MANTLE = 5000.0e3
#: The base of the elastic lithosphere of the viscoelastic benchmark's
#: homogeneous_lithosphere: thick (~670 km) so that coarse meshes resolve
#: it, the point being an elastic layer that survives the relaxed limit.
LITHOSPHERE_BASE = 5700.0e3


def homogeneous() -> Model:
    return LayeredIsotropicElastic(
        [0.0, RADIUS], rho=[5500.0], vp=[10000.0], vs=[5500.0],
        layer_names=["body"], interface_names=["surface"], name="homogeneous")


def homogeneous_lithosphere(base: float = LITHOSPHERE_BASE) -> Model:
    """The homogeneous body cut in two at `base`: elastically the same
    body, but the outer shell is a layer of its own, so that the
    viscoelastic benchmark can keep it elastic (an elastic lithosphere
    over a Maxwell interior; viscoelastic/README.md)."""
    return LayeredIsotropicElastic(
        [0.0, base, RADIUS], rho=[5500.0, 5500.0], vp=[10000.0, 10000.0],
        vs=[5500.0, 5500.0], layer_names=["interior", "lithosphere"],
        interface_names=["lithosphere_base", "surface"],
        name="homogeneous_lithosphere")


def two_solid(discontinuity: float = MID_MANTLE) -> Model:
    """The two-solid model; `discontinuity` moves the interface (the
    degree-0 perturbation benchmark shifts it)."""
    return LayeredIsotropicElastic(
        [0.0, discontinuity, RADIUS], rho=[6500.0, 3500.0],
        vp=[12000.0, 8500.0], vs=[6500.0, 4500.0],
        layer_names=["lower", "upper"],
        interface_names=["discontinuity", "surface"], name="two_solid")


class _CallableIsotropicElastic(Elastic, SelfGravitating, Model):
    """LayeredIsotropicElastic with callables admitted per parameter: a
    number is a constant, a sequence polynomial coefficients in
    r / scale, and a callable the field itself (aw_core's vp)."""

    def __init__(self, boundaries: Sequence[float], *,
                 rho: Sequence, vp: Sequence, vs: Sequence,
                 scale: float = 1.0,
                 layer_names: Sequence[str | None] | None = None,
                 interface_names: Sequence[str | None] | None = None,
                 name: str | None = None) -> None:
        sk = Skeleton(boundaries)
        geometry = Geometry(sk, layer_names=layer_names,
                            interface_names=interface_names)
        values = {"rho": rho, "vp": vp, "vs": vs}
        layers = []
        for i in range(sk.nlayers):
            iv = sk.interval(i)
            fields = {}
            for key, character in (("rho", DENSITY), ("vp", SCALAR),
                                   ("vs", SCALAR)):
                value = values[key][i]
                if callable(value):
                    fields[key] = RadialField(iv, as_layer_function(iv, value),
                                              character=character, name=key)
                elif np.isscalar(value):
                    fields[key] = constant_field(iv, float(value),
                                                 character=character, name=key)
                else:
                    fields[key] = RadialField(
                        iv, polynomial_layer(iv, value, scale=scale),
                        character=character, name=key)
            layers.append(fields)
        super().__init__(geometry, layers, name=name)


#: aw_core: density falloff alpha and the central density for which the
#: mean density of the core is 11000, rho0 (1 - 3 alpha / 5) = 11000.
AW_ALPHA = 0.2
AW_RHO0 = 11000.0 / (1.0 - 3.0 * AW_ALPHA / 5.0)


def aw_core(cmb: float = CMB) -> Model:
    """A neutrally stratified fluid core under a uniform mantle: a
    closed-form Adams-Williamson core (N^2 = 0 exactly). `cmb` moves the
    interface (the degree-0 perturbation benchmark shifts it by a small
    amount).

    The density is the one free profile; kappa follows from the
    neutrality identity kappa = -rho^2 g / rho' with the core's own
    enclosed-mass gravity, all closed form.  With x = r / cmb:

        rho(r)   = rho0 (1 - alpha x^2)
        g(r)     = (4 pi G rho0 / 3) r (1 - (3 alpha / 5) x^2)
        kappa(r) = (2 pi G rho0^2 cmb^2 / 3 alpha)
                     (1 - alpha x^2)^2 (1 - (3 alpha / 5) x^2)

    kappa is bounded away from zero on the core (its zero sits at
    x = 1 / sqrt(alpha)); the limit alpha -> 0 recovers the uniform
    core with kappa -> infinity, the statement that a uniform-density
    core cannot be neutral at finite kappa.  Shifting `cmb` re-derives
    kappa at the new radius with rho0 and alpha frozen, so every member
    of the interface-shift family is itself exactly neutral.

    The core's vp = sqrt(kappa / rho) is not polynomial, so the layer
    is built from callable fields rather than LayeredIsotropicElastic's
    polynomial ones; kappa and mu then derive from it exactly as for
    every other model. The core is then stated as neutral
    (`with_bullen_excess`), which derives the same density again."""
    rho0, alpha = AW_RHO0, AW_ALPHA
    kappa0 = 2.0 * math.pi * G_SI * rho0 ** 2 * cmb ** 2 / (3.0 * alpha)

    def vp_core(r):
        x2 = (np.asarray(r, dtype=float) / cmb) ** 2
        kappa = kappa0 * (1.0 - alpha * x2) ** 2 \
            * (1.0 - 0.6 * alpha * x2)
        rho = rho0 * (1.0 - alpha * x2)
        return np.sqrt(kappa / rho)

    return _CallableIsotropicElastic(
        [0.0, cmb, RADIUS],
        rho=[(rho0, 0.0, -rho0 * alpha * (RADIUS / cmb) ** 2), 4500.0],
        vp=[vp_core, 11000.0], vs=[0.0, 6000.0], scale=RADIUS,
        layer_names=["core", "mantle"], interface_names=["cmb", "surface"],
        name="aw_core").with_bullen_excess("core", 0.0)


def inner_core() -> Model:
    """A uniform solid inner core and a uniform mantle about a fluid
    outer core that is neutrally stratified: a P velocity of 9000 m/s and
    the mass of a uniform layer of 11000 kg/m^3, its density (about 12500
    at the ICB, 10000 at the CMB) derived from those. The fluid is a
    shell between two walls and holds no centre."""
    return LayeredIsotropicElastic(
        [0.0, ICB, CMB, RADIUS], rho=[13000.0, 11000.0, 4500.0],
        vp=[11000.0, 9000.0, 11000.0], vs=[3500.0, 0.0, 6000.0],
        layer_names=["inner_core", "outer_core", "mantle"],
        interface_names=["icb", "cmb", "surface"],
        name="inner_core").with_bullen_excess("outer_core", 0.0)


def linear_solid() -> Model:
    return LayeredIsotropicElastic(
        [0.0, RADIUS], rho=[(8000.0, -4500.0)], vp=[(12500.0, -5000.0)],
        vs=[(7000.0, -3000.0)], scale=RADIUS, layer_names=["body"],
        interface_names=["surface"], name="linear_solid")


def bullen_core(excess: float, name: str) -> Model:
    """aw_core with the bulk modulus of its core raised by the factor
    1 + excess: the same density, gravity and mantle, and a core whose
    Bullen parameter -kappa rho' / (rho^2 g) is 1 + excess throughout,
    stably stratified for excess > 0 and aw_core itself at excess = 0.
    The stratification is uniform and stays finite at the centre, where
    the density is smooth, so the family isolates the strength of the
    stratification: Earth's outer core departs from neutrality by a few
    hundredths."""
    rho_core, vp_core = _bullen_core_fields(AW_RHO0, AW_ALPHA, CMB, excess)
    return _CallableIsotropicElastic(
        [0.0, CMB, RADIUS], rho=[rho_core, 4500.0],
        vp=[vp_core, 11000.0], vs=[0.0, 6000.0], scale=RADIUS,
        layer_names=["core", "mantle"], interface_names=["cmb", "surface"],
        name=name).with_bullen_excess("core", excess)


def _bullen_core_fields(rho0: float, alpha: float, cmb: float,
                        excess: float):
    """The density (coefficients in r / RADIUS) and the vp (a callable) of
    a core of density rho0 (1 - alpha (r / cmb)^2) whose Bullen parameter
    is 1 + excess throughout: aw_core's closed forms, with the neutral
    bulk modulus multiplied by 1 + excess."""
    kappa0 = (1.0 + excess) * 2.0 * math.pi * G_SI * rho0 ** 2 * cmb ** 2 \
        / (3.0 * alpha)

    def vp_core(r):
        x2 = (np.asarray(r, dtype=float) / cmb) ** 2
        kappa = kappa0 * (1.0 - alpha * x2) ** 2 * (1.0 - 0.6 * alpha * x2)
        return np.sqrt(kappa / (rho0 * (1.0 - alpha * x2)))

    return (rho0, 0.0, -rho0 * alpha * (RADIUS / cmb) ** 2), vp_core


def bullen_core_weak() -> Model:
    """bullen_core at an excess of 0.02, the size of Earth's outer core's
    departure from neutrality."""
    return bullen_core(0.02, "bullen_core_weak")


def bullen_core_strong() -> Model:
    """bullen_core at an excess of 0.5."""
    return bullen_core(0.5, "bullen_core_strong")


#: bullen_mantle: the excess of the core's Bullen parameter over one, the
#: size of the departure of Earth's outer core from neutrality.
BULLEN_MANTLE_EXCESS = 0.02


def _bullen_mantle(name: str) -> Model:
    """bullen_mantle before its core is described by its stratification."""
    # The core's mean density, 13000 - 6000 CMB / RADIUS.
    mean = 13000.0 - 6000.0 * CMB / RADIUS
    rho0 = mean / (1.0 - 0.6 * AW_ALPHA)
    rho_core, vp_core = _bullen_core_fields(rho0, AW_ALPHA, CMB,
                                            BULLEN_MANTLE_EXCESS)
    return _CallableIsotropicElastic(
        [0.0, CMB, RADIUS], rho=[rho_core, (9000.0, -5500.0)],
        vp=[vp_core, (15500.0, -6500.0)], vs=[0.0, (8000.0, -3000.0)],
        scale=RADIUS, layer_names=["core", "mantle"],
        interface_names=["cmb", "surface"], name=name)


def bullen_mantle() -> Model:
    """A body that is stably stratified everywhere, weakly in the core as
    the Earth's is, with nothing singular at the centre.

    The core has the density rho0 (1 - alpha (r / cmb)^2) and a Bullen
    parameter of 1.02 throughout (bullen_core's closed forms), with a mean
    density of 13000 - 6000 CMB / RADIUS. The mantle is linear in radius
    in every parameter: density 9000 - 5500 r / RADIUS (5975 to
    3500 kg/m^3), vp 15500 - 6500 r / RADIUS and vs 8000 - 3000 r / RADIUS,
    for which rho' is 1.23 to 1.35 times the adiabatic gradient
    -rho^2 g / kappa, so that N^2 > 0 throughout and the body has no
    growing mode at any effective shear."""
    return _bullen_mantle("bullen_mantle").with_bullen_excess(
        "core", BULLEN_MANTLE_EXCESS)


def bullen_mantle_stacked() -> Model:
    """bullen_mantle with a core that is a stack of two layers in the
    level: a Bullen parameter of 1.02 below half the core's radius and
    neutral above, as a core made stable by the least mixing is in
    pieces. The core keeps bullen_mantle's P velocity and mass, so
    gravity in the mantle and the mantle itself are bullen_mantle's; its
    density follows from the stratification and differs from
    bullen_mantle's by up to 2e-3. The transition is a knot of the core,
    not an interface, and is not meshed."""
    excess = PolynomialLayer(
        (0.0, CMB), PPoly(np.array([[BULLEN_MANTLE_EXCESS, 0.0]]),
                          np.array([0.0, 0.5 * CMB, CMB])))
    return _bullen_mantle("bullen_mantle_stacked").with_bullen_excess(
        "core", excess)


#: aw_mantle: the mantle density, linear in r, under which kappa follows
#: from neutrality with the body's own gravity.
AW_MANTLE_RHO = (7000.0, -3000.0)


def aw_mantle() -> Model:
    """aw_core's Adams-Williamson core under a mantle that is itself exactly
    neutral, N^2 = 0 throughout the body, so that the relaxed limit
    neither grows nor decays and discrete growth rates can be read
    directly against zero.

    As in aw_core the density is the free profile and kappa follows from
    the neutrality identity kappa = -rho^2 g / rho', with the body's own
    enclosed-mass gravity, all closed form. The mantle density is linear,
    rho = a - b r (7000 - 3000 r/R), so rho' = -b and

        kappa(r) = rho(r)^2 g(r) / b,
        g(r)     = G (M_core + 4 pi [a (r^3 - c^3)/3 - b (r^4 - c^4)/4]) / r^2,

    with M_core aw_core's core mass and c the CMB. vs is
    8000 - 3000 r/R; vp = sqrt(kappa / rho + 4 vs^2 / 3)
    is a callable field. kappa runs from about 6e11 at the CMB to 3e11 at
    the surface, PREM-like at depth and high above 670 km, the price of a
    linear density with a single neutral kappa."""
    rho0, alpha = AW_RHO0, AW_ALPHA
    cmb = CMB
    kappa0 = 2.0 * math.pi * G_SI * rho0 ** 2 * cmb ** 2 / (3.0 * alpha)

    def vp_core(r):
        x2 = (np.asarray(r, dtype=float) / cmb) ** 2
        kappa = kappa0 * (1.0 - alpha * x2) ** 2 * (1.0 - 0.6 * alpha * x2)
        rho = rho0 * (1.0 - alpha * x2)
        return np.sqrt(kappa / rho)

    m_core = 4.0 * math.pi * rho0 * cmb ** 3 * (1.0 / 3.0 - 0.2 * alpha)
    a, b_over_R = AW_MANTLE_RHO
    b = -b_over_R / RADIUS  # rho = a - b r, b > 0

    def rho_mantle(r):
        return a - b * np.asarray(r, dtype=float)

    def vs_mantle(r):
        return 8000.0 - 3000.0 * np.asarray(r, dtype=float) / RADIUS

    def vp_mantle(r):
        r = np.asarray(r, dtype=float)
        mass = m_core + 4.0 * math.pi * (a * (r ** 3 - cmb ** 3) / 3.0
                                         - b * (r ** 4 - cmb ** 4) / 4.0)
        g = G_SI * mass / r ** 2
        rho = rho_mantle(r)
        kappa = rho ** 2 * g / b
        return np.sqrt(kappa / rho + 4.0 * vs_mantle(r) ** 2 / 3.0)

    return _CallableIsotropicElastic(
        [0.0, cmb, RADIUS],
        rho=[(rho0, 0.0, -rho0 * alpha * (RADIUS / cmb) ** 2), rho_mantle],
        vp=[vp_core, vp_mantle], vs=[0.0, vs_mantle], scale=RADIUS,
        layer_names=["core", "mantle"], interface_names=["cmb", "surface"],
        name="aw_mantle").with_bullen_excess("core", 0.0)


def prem_like(keep: Sequence[str], layers: Sequence[str], *,
              name: str, degree: int = 3) -> Model:
    """PREM without its ocean, isotropic, with every interior interface
    but `keep` (PREM's own names) merged away: within a merged layer each
    parameter is the polynomial of `degree` closest to PREM's, refit
    through the velocities so the elastic relations hold exactly, and a
    fluid layer never merges with a solid one. `layers` names the coarse
    layers, centre outward.

    PREM's outer core is unstably stratified over part of its radius. It
    is replaced by the stable layer nearest to it (`Model.stabilised`),
    which keeps its P velocity, mass and moment of inertia, is neutral
    over most of its radius and changes its density by a few parts in
    1e4."""
    coarse, _ = PREM(ocean=False).isotropic().coarsened(keep=list(keep),
                                                        degree=degree)
    coarse = coarse.renamed(layers=list(layers)).replaced(name=name,
                                                          check=False)
    stable, _ = coarse.stabilised(layers=["outer_core"])
    return stable


@functools.cache
def prem_4() -> Model:
    return prem_like(
        ["icb", "cmb", "d670"],
        ["inner_core", "outer_core", "lower_mantle", "upper_mantle"],
        name="prem_4")


@functools.cache
def prem_6() -> Model:
    """Six-layer PREM. Elastic runs only for now: the cubic refits across
    the merged discontinuities give density inversions (rho increasing
    outward over parts of the transition zone, upper mantle and crust),
    which are Rayleigh-Taylor unstable at any effective shear once
    relaxed and are not a property of PREM. Refit with a monotone
    constraint, or keep more interfaces, before relaxed-regime use."""
    return prem_like(
        ["icb", "cmb", "d670", "d400", "moho"],
        ["inner_core", "outer_core", "lower_mantle", "transition_zone",
         "upper_mantle", "crust"], name="prem_6")


#: The field in which a fluid layer holds its stratification.
BULLEN_EXCESS = "bullen_excess"


def split_fluid(model: Model, name: str) -> Model:
    """`model` with each fluid layer cut where its Bullen excess passes
    between a neutral stretch and a stratified one: those knots of the
    layer become interfaces of the model (`Model.refined`), which the
    mesh then follows, and a solver that takes the fluid as a stack of
    layers finds its layers' ends on element faces. Nothing else
    changes: the parts keep the layer's fields, and the density is
    continuous across the cuts. A model without such knots is returned
    under the new name."""
    cuts = []
    for layer in model.layers:
        if BULLEN_EXCESS not in layer:
            continue
        excess = layer[BULLEN_EXCESS]
        pieces = excess.radial_pieces()
        if pieces is None:
            raise ValueError(
                f"the Bullen excess of layer {layer.index} of {model.name} "
                "is not piecewise polynomial: its neutral stretches are "
                "not known")
        knots = np.asarray(pieces[0], dtype=float)
        middles = 0.5 * (knots[:-1] + knots[1:])
        neutral = [float(np.asarray(excess(r)).ravel()[0]) == 0.0
                   for r in middles]
        cuts += [float(knots[k]) for k in range(1, len(knots) - 1)
                 if neutral[k - 1] != neutral[k]]
    if cuts:
        model = model.refined(cuts)
    return model.replaced(name=name, check=False)


@functools.cache
def bullen_mantle_stacked_split() -> Model:
    """bullen_mantle_stacked with the knot of its core an interface: the
    same body, its core two fluid layers (`split_fluid`)."""
    return split_fluid(bullen_mantle_stacked(), "bullen_mantle_stacked_split")


@functools.cache
def prem_4_split() -> Model:
    """prem_4 with its outer core cut at the ends of its neutral
    stretches (`split_fluid`): four fluid layers, stratified, neutral,
    stratified, neutral from the inner core outwards."""
    return split_fluid(prem_4(), "prem_4_split")


#: Models whose single interior interface the perturbation benchmark can
#: shift, with the keyword that moves it (SI metres).
SHIFTABLE: dict[str, str] = {
    "aw_core": "cmb",
    "two_solid": "discontinuity",
}

MODELS: dict[str, Callable[[], Model]] = {
    "homogeneous": homogeneous,
    "homogeneous_lithosphere": homogeneous_lithosphere,
    "two_solid": two_solid,
    "aw_core": aw_core,
    "inner_core": inner_core,
    "linear_solid": linear_solid,
    "aw_mantle": aw_mantle,
    "bullen_core_weak": bullen_core_weak,
    "bullen_core_strong": bullen_core_strong,
    "bullen_mantle": bullen_mantle,
    "bullen_mantle_stacked": bullen_mantle_stacked,
    "bullen_mantle_stacked_split": bullen_mantle_stacked_split,
    "prem_4": prem_4,
    "prem_4_split": prem_4_split,
    "prem_6": prem_6,
}


def model(name: str) -> Model:
    """The named model, in SI."""
    if name not in MODELS:
        raise KeyError(f"no model named {name!r}; models are {sorted(MODELS)}")
    return MODELS[name]()


def scales(radius: float, *, time_scale: float | None = None) -> Scales:
    """The benchmark's units: the model's outer `radius`, `DENSITY_SCALE`
    and a time scale in seconds, by default 1 / sqrt(G DENSITY_SCALE), for
    which G is one."""
    if time_scale is None:
        time_scale = 1.0 / math.sqrt(G_SI * DENSITY_SCALE)
    return Scales(length=radius, mass=DENSITY_SCALE * radius ** 3,
                  time=float(time_scale))


def scaled(si: Model, *, time_scale: float | None = None) -> Model:
    """`si` in the benchmark's units, in which its outer radius is one,
    with the bulk and shear moduli attached to every layer as the fields
    `kappa` and `mu`."""
    radius = float(si.skeleton.boundaries[-1])
    out = si.converted(scales(radius, time_scale=time_scale))
    for i, layer in enumerate(out.layers):
        kappa, mu = kappa_mu(layer)
        for name, field in (("kappa", kappa), ("mu", mu)):
            if name not in layer.fields:
                out = out.with_field(i, name, field)
    return out


def with_pressure(model: Model, *, degree: int = 12,
                  quadrature: int = 64) -> Model:
    """The model with its hydrostatic pressure attached to every layer as
    the field `p0`: p(r) = int_r^a rho g dr, zero at the surface, in the
    model's own units. The equilibrium pressure the referential solvers
    need (bare moduli, S_e = -p0 I, and the interface pressure of the
    slipping methods).

    Per layer the integrand rho g is smooth (the enclosed-mass 1/r^2 of g
    stays off the centre wherever it has a coefficient), so a Gauss-
    Legendre rule of `quadrature` points per segment and a polynomial fit
    of `degree` per layer hold it to close to machine accuracy for the
    polynomial models here."""
    b = np.asarray(model.skeleton.boundaries, dtype=float)
    x_gl, w_gl = np.polynomial.legendre.leggauss(quadrature)

    def integrand(i: int, r: np.ndarray) -> np.ndarray:
        return np.asarray(model.layers[i].fields["rho"](r),
                          dtype=float) * gravity(model, r)

    def segment(i: int, lo: np.ndarray | float, hi: float) -> np.ndarray:
        lo = np.atleast_1d(np.asarray(lo, dtype=float))
        mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
        # nodes[q, j] over the segments [lo_j, hi]
        nodes = mid[None, :] + half[None, :] * x_gl[:, None]
        values = integrand(i, nodes.ravel()).reshape(nodes.shape)
        return half * np.einsum("q,qj->j", w_gl, values)

    # The pressure at the top of each layer, surface down.
    n = len(model.layers)
    p_top = np.zeros(n)
    for i in range(n - 2, -1, -1):
        p_top[i] = p_top[i + 1] + float(segment(i + 1, b[i + 1],
                                                b[i + 2])[0])

    out = model
    for i in range(n):
        lo, hi = float(b[i]), float(b[i + 1])
        top = p_top[i]

        def p(r: np.ndarray, i=i, hi=hi, top=top) -> np.ndarray:
            return top + segment(i, r, hi)

        fit = polynomial_fit((lo, hi), p, degree=degree)
        out = out.with_field(i, "p0", RadialField((lo, hi), fit, name="p0"),
                             replace=True)
    return out
