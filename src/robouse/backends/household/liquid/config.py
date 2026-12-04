"""The `liquid` block of a household package's episode.json (liquid contracts 1.0.0, 1.1.0 and 1.2.0), validated
strictly.

Every value is explicit: there are no defaults, so a package states its whole liquid condition (material, solver,
geometry, sources, absorbers, settling, sleep, threads, backend) and any change to it is visible in the package
identity. Errors name fields, never paths or task names.

    {"contract": "1.0.0" | "1.1.0" | "1.2.0",
     "backend": "splishsplash-2.19.0-tree-f32-avx2-v1",       a pin in backends/<id>.json
     "threads": 4,                                              SPlisHSPlasH OpenMP threads (results depend on it)
     "material": {"particle_radius_m": 0.00125, "density_kg_m3": 1000, "viscosity_m2_s": 1e-4,
                  "boundary_viscosity_m2_s": 1e-3,
                  "surface_tension": {"method": "none", "coefficient": 0, "boundary_adhesion": 0},
                  "rgba": [1, 0.56, 0.1, 0.93]},
     "solver": {"cfl": 0.5, "dt_min_s": 5e-5, "dt_max_s": 0.002, "max_density_error_pct": 0.05,
                "max_divergence_error_pct": 0.1, "max_iterations": 100},
     "domain": {"static_box_geoms": ["room/floor", "counter/top", ...], "floor_geom": "room/floor"},
     "containers": [{"name": "cup", "body": "cup", "boundary_geoms": ["cup/glass"],
                     "inside_profile": [[r, z], ...], "slack_m": 0.0015}],
     "boundaries": [{"name": "sponge", "body": "sponge", "geoms": ["sponge/foam"], "animated": true}],
     "surface": {"geom": "counter/top", "centre_xy": [x, y], "half_extent_m": 0.22, "film_m": 0.02} | null,
     "sources": [{"name": "juice", "container": "cup", "fill_ml": 150},
                 {"name": "spill", "puddle": {"polygon_xy": [[x, y], ...], "volume_ml": 40}}],
                (1.1.0 only: a source may add "rgba": [r, g, b, a], see below)
     "absorbers": [{"boundary": "sponge", "capacity_ml": 100, "contact_m": 0.0025}],
     "settle": {"seconds": 0.3, "damping": 0.9},
     "sleep": "none" | "puddle" | "containers" | "containers_after_reset",
     "initial_state": null | {"file": "liquid/initial_state.npy", "sha256": "...", "frame": "world"}}

Contract 1.1.0 is 1.0.0 plus an optional per-source colour: `"rgba": [r, g, b, a]` (each in [0, 1]) on any source.
Physics, accounting and queries are identical. When no source gives an rgba, the liquid renders exactly as under
1.0.0: one surface mesh `liquid/surface` in `material.rgba`. When at least one does, every source gets its own surface
mesh, material and geom (`liquid/surface/<source>`), reconstructed from that source's free particles only and drawn
in its rgba (`material.rgba` for a source without one). Particles keep their source for the whole episode, so a
mixed liquid is coloured by origin: where two sources mix their two surfaces overlap. A 1.0.0 block refuses a source
rgba.

Contract 1.2.0 is 1.1.0 (per-source rgba allowed) with the DFSPH integration on a CUDA GPU: `backend` must be a GPU
backend (GPU_BACKENDS: an NVIDIA Warp re-implementation of the same SPlisHSPlasH 2.19.0 DFSPH with Akinci boundaries
and Weiler 2018 viscosity, gpu/solver.py) and the package's `compute.device` must be "gpu". Domain, continuous contact,
validity guards, time-step schedule, absorbers, accounting, queries and the rendered surface are the CPU contract's and
run on the host. `threads` is the host CPU thread count the condition reserves (the GPU solver uses no OpenMP). The GPU
solver implements surface tension methods "none" and "jeske2023" without boundary adhesion; others are refused. A GPU
backend under 1.0.0 or 1.1.0, or a CPU backend under 1.2.0, is refused: the contract names the device. The GPU
backend id versions the numerics within 1.2.0: `warp-1.19.0-dfsph-cuda-f32-v1` samples mesh boundaries as the vendored
sampler does (coincident samples stack at the pole of a revolved vessel and overflow the boundary neighbour list);
`warp-1.19.0-dfsph-cuda-f32-v2` thins each mesh boundary's samples to a minimum spacing (gpu/thinning.py);
`warp-1.19.0-dfsph-cuda-f32-v3` is v2 whose implicit surface-tension and viscosity solves start every particle without
fluid neighbours at its row's exact solution and always take at least one conjugate-gradient iteration
(gpu/decoupled.py): under v1 and v2 a particle without fluid neighbours or in a weakly coupled droplet keeps its
warm-start error, which the global residual test does not see before the first iteration, and re-adds the previous
step's velocity change every step until the time step falls below dt_min. All stay loadable; a package names the one it was validated on.

Sleep `containers_after_reset` (any contract) is `containers` armed at the end of the reset settling instead of at
the extension's construction. `containers` takes its rest poses before the reset settling, so a container that settles
on its support by even a few micrometres wakes the liquid on the first substep and the liquid then never sleeps. Under
`containers_after_reset` the liquid stays frozen through the reset settling while each owning container moves less
than RESET_SETTLE_M (translation plus extent x rotation); at the end of the reset its particles are carried rigidly by
their container's net settling motion and the rest poses are taken there. A larger motion during the reset wakes the
liquid exactly as `containers` does. After the reset the wake rule is `containers`'s.

Optional `domain.max_contacts` (any contract; absent = 4, the fixed limit before the option) is the number of
sequential static contacts a particle may resolve in one SPH step, an integer in (4, MAX_MAX_CONTACTS]. A step whose
motion is still in contact after them raises "unresolved multiple static contacts", as before. A particle in the
seam of two tiled boxes, sliding between one box's face and the neighbouring box's exposed side face, removes a
shrinking inward residue on each contact and can need a fifth. A package without the key runs bit-identically to a
robouse without it; a robouse without it refuses the key as an unknown domain field.

Optional `domain.contact_tolerance_m` (any contract; absent = 0 = the exact test) is the static contact's shell
tolerance in metres, in (0, MAX_CONTACT_TOLERANCE_M]. A particle centre already within one radius of a static box
(its shell) is in contact when its step moves inward along the nearest face normal; the exact test is `< 0`. After a
contact the remaining motion is projected onto the face's tangent plane, and the projection's float rounding can
leave an inward component of about -1e-17 m that never changes: the same face is then hit again on every sequential
contact until the four-contact limit raises "unresolved multiple static contacts" (seen where a particle slides along
a wall of tiled boxes and enters a neighbouring tile's shell). With a tolerance, an inward component above
-contact_tolerance_m counts as tangent. Penetration still cannot exceed SOLID_TOLERANCE_M unnoticed (validate raises),
and an unresolved step still raises. A package without the key runs bit-identically to a robouse without it; a
robouse without it refuses the key as an unknown domain field.

Optional `domain.floor_friction` (any contract; absent = 0 = no floor friction, the behaviour before the option) is a
dimensionless Coulomb coefficient in (0, MAX_FLOOR_FRICTION] for free liquid touching the floor box. After each SPH
step's static contacts (StaticDomain.resolve), a particle whose centre is above the floor's footprint and within
FLOOR_CONTACT_BAND radii of its top loses floor_friction * g * dt of its speed along the floor, never reversing it;
its normal velocity is unchanged. dt is the step's duration, recovered from its fastest particle (the native
integrators move every particle by dt * v), so the backends' solver sources are unchanged. The static domain is
otherwise frictionless: a lone particle (a stray drop, with no neighbours to give it viscosity) keeps its speed on
the floor and slides across the room, out of an open side. A real drop of a few microlitres on tile or sealed
concrete is held by contact line pinning (contact angle hysteresis): it does not run on a level floor, and on a
tilted one it starts only past its sliding angle, commonly some tens of degrees for small water drops on ceramic
or concrete, so the retention force is a sizeable fraction of its weight (m g sin 30 deg = 0.5 m g). A coefficient
of 0.5 stops a drop moving at 1 m/s within v^2 / (2 mu g) = 0.1 m. A package without the key runs bit-identically to
a robouse without it (the friction is skipped); a robouse without it refuses the key as an unknown domain field.

Optional `domain.crease_contacts` (any contract; only `true`; absent = the newest-plane projection) changes how a
particle's sequential static contacts in one SPH step combine. Without it each contact projects the remaining motion
and the velocity onto the newest contact plane alone. In an acute crease of two boxes (a wedge whose faces' outward
normals n1, n2 have n1 . n2 = -cos(a), opening angle a) the projection onto one face points back into the other, and
each contact removes only a factor of about cos(a) of the inward motion: a particle pressed into a 20 degree crease
(seen where a toilet bowl's tiled outer skin meets the box of its rear body) still moves inward after the sixteenth
contact and raises "unresolved multiple static contacts". With it, the remaining motion and the velocity are projected
onto the cone of every distinct plane the particle touched in the step (the three newest): a first contact is the
same tangent-plane projection, in a crease the motion keeps only its component along the crease line, and in a
corner it stops, so a crease resolves in two contacts and a corner in three. Contacts still remove inward motion
only (zero restitution, no added tangential damping), and a step still in contact after max_contacts still raises.
A package without the key runs bit-identically to a robouse without it; a robouse without it refuses the key as an
unknown domain field.

Optional top-level `surface_max_verts` (any contract; absent = DEFAULT_SURFACE_MAX_VERTS = 120002, the fixed capacity
before the option) is the vertex capacity of every rendered liquid surface mesh (the single `liquid/surface`, or each
source's own `liquid/surface/<source>`), an integer in [DEFAULT_SURFACE_MAX_VERTS, MAX_SURFACE_MAX_VERTS] with
(V - 2) % 64 == 0 (the compiled placeholder is a 64-segment UV sphere with exactly V vertices). A reconstructed surface
with more vertices than the capacity is still an error: a truncated surface is never shown. A large spill (a whole
bottle spread thinly over a counter and the floor) can reconstruct to more than 120002 vertices; a scene that can make
one opts in to a larger capacity. Below the default capacity the drawn surface is the same: unused capacity is faces
collapsed onto one vertex (zero area, not drawn). A package without the key compiles and renders bit-identically to a
robouse without it; a robouse without it refuses the key as an unknown field of the liquid block.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

CONTRACT = "1.2.0"  # the newest liquid contract this backend implements
CONTRACTS = ("1.0.0", "1.1.0", "1.2.0")  # 1.1.0 = 1.0.0 + optional per-source rgba (rendering only); 1.2.0 = GPU
GPU_CONTRACTS = ("1.2.0",)
GPU_BACKENDS = (
    "warp-1.19.0-dfsph-cuda-f32-v1",
    "warp-1.19.0-dfsph-cuda-f32-v2",
    "warp-1.19.0-dfsph-cuda-f32-v3",
)  # backends/<id>.json, "device": "cuda"
GPU_TENSION = ("none", "jeske2023")
TENSION_METHODS = {"none": 0, "becker2007": 1, "akinci2013": 2, "he2014": 3, "jeske2023": 4}
SLEEP = ("none", "puddle", "containers", "containers_after_reset")
MAX_THREADS = 64
DEFAULT_MAX_CONTACTS = 4  # sequential static contacts per particle and SPH step (domain.max_contacts absent)
MAX_MAX_CONTACTS = 16
MAX_CONTACT_TOLERANCE_M = 1e-6  # upper bound of the opt-in domain.contact_tolerance_m (static shell contact)
MAX_FLOOR_FRICTION = 2.0  # upper bound of the opt-in domain.floor_friction (Coulomb coefficient)
FLOOR_CONTACT_BAND = 1.1  # a particle centre within this many radii of the floor top touches the floor
DEFAULT_SURFACE_MAX_VERTS = 64 * 1875 + 2  # 120002: surface mesh capacity when surface_max_verts is absent
MAX_SURFACE_MAX_VERTS = 64 * 31250 + 2  # 2000002: upper bound of the opt-in surface_max_verts
_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.\-/]{0,127}")
_FILE = re.compile(r"liquid/[A-Za-z0-9_.\-]{1,96}\.npy")


class LiquidConfigError(ValueError):
    """The liquid block does not satisfy its liquid contract."""


def _fail(msg: str):
    raise LiquidConfigError(f"liquid: {msg}")


def _obj(v, what: str, keys: set[str], optional: set[str] = frozenset()) -> dict:
    if not isinstance(v, dict):
        _fail(f"{what} must be an object")
    if missing := keys - set(v):
        _fail(f"{what} is missing {sorted(missing)}")
    if extra := set(v) - keys - set(optional):
        _fail(f"{what} has unknown fields {sorted(extra)}")
    return v


def _num(v, what: str, lo: float | None = None, hi: float | None = None, lo_open=False) -> float:
    if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v):
        _fail(f"{what} must be a finite number")
    v = float(v)
    if lo is not None and (v < lo or (lo_open and v == lo)):
        _fail(f"{what} must be {'>' if lo_open else '>='} {lo}")
    if hi is not None and v > hi:
        _fail(f"{what} must be <= {hi}")
    return v


def _int(v, what: str, lo: int, hi: int) -> int:
    if not isinstance(v, int) or isinstance(v, bool) or not lo <= v <= hi:
        _fail(f"{what} must be an integer in [{lo}, {hi}]")
    return int(v)


def _name(v, what: str) -> str:
    if not isinstance(v, str) or not _NAME.fullmatch(v) or v.startswith("robot/") or v.startswith("liquid/"):
        _fail(f"{what} must be a scene element name (not robot/... or liquid/...)")
    return v


def _names(v, what: str, nonempty=True) -> list[str]:
    if not isinstance(v, list) or (nonempty and not v):
        _fail(f"{what} must be a {'nonempty ' if nonempty else ''}list of names")
    out = [_name(x, what) for x in v]
    if len(set(out)) != len(out):
        _fail(f"{what} has duplicates")
    return out


def _vec(v, n: int, what: str) -> list[float]:
    if not isinstance(v, list) or len(v) != n:
        _fail(f"{what} must be a list of {n} numbers")
    return [_num(x, what) for x in v]


def _rgba(v, what: str) -> list[float]:
    rgba = _vec(v, 4, what)
    if any(not 0 <= x <= 1 for x in rgba):
        _fail(f"{what} values must be in [0, 1]")
    return rgba


@dataclass(frozen=True)
class Material:
    particle_radius: float
    density: float
    viscosity: float
    boundary_viscosity: float
    tension_method: str
    tension: float
    adhesion: float
    rgba: tuple

    @property
    def spacing(self) -> float:
        return 2 * self.particle_radius

    @property
    def particle_volume(self) -> float:
        """Liquid volume one particle stands for, m^3: (2r)^3 (a cubic lattice of pitch 2r is at rest density)."""
        return self.spacing**3

    @property
    def particle_ml(self) -> float:
        return self.particle_volume * 1e6


@dataclass(frozen=True)
class Solver:
    cfl: float
    dt_min: float
    dt_max: float
    max_error: float
    max_error_v: float
    max_iterations: int


@dataclass(frozen=True)
class Container:
    name: str
    body: str
    boundary_geoms: tuple
    profile: tuple  # ((r, z), ...) body frame, z increasing
    slack: float


@dataclass(frozen=True)
class Boundary:
    name: str
    body: str
    geoms: tuple
    animated: bool


@dataclass(frozen=True)
class Surface:
    geom: str
    centre_xy: tuple
    half_extent: float
    film: float


@dataclass(frozen=True)
class Source:
    name: str
    container: str | None
    fill_ml: float | None
    polygon_xy: tuple | None
    puddle_ml: float | None
    rgba: tuple | None = None  # contract 1.1.0: this source's surface colour (None: material.rgba)


@dataclass(frozen=True)
class Absorber:
    boundary: str
    capacity_ml: float
    contact_m: float


@dataclass(frozen=True)
class InitialState:
    file: str
    sha256: str


@dataclass(frozen=True)
class LiquidConfig:
    contract: str
    backend: str
    threads: int
    material: Material
    solver: Solver
    static_box_geoms: tuple
    floor_geom: str
    containers: tuple
    boundaries: tuple
    surface: Surface | None
    sources: tuple
    absorbers: tuple
    settle_seconds: float
    settle_damping: float
    sleep: str
    initial_state: InitialState | None
    max_contacts: int = DEFAULT_MAX_CONTACTS  # opt-in domain.max_contacts; absent = 4
    contact_tolerance_m: float = 0.0  # opt-in domain.contact_tolerance_m; 0 is the exact shell contact test
    floor_friction: float = 0.0  # opt-in domain.floor_friction; 0 is no floor friction (step skipped)
    crease_contacts: bool = False  # opt-in domain.crease_contacts; False is the newest-plane projection
    surface_max_verts: int = DEFAULT_SURFACE_MAX_VERTS  # opt-in surface_max_verts; each surface mesh's capacity

    @property
    def device(self) -> str:
        """ "gpu" under a GPU liquid contract (1.2.0), else "cpu": the package's compute.device must equal it."""
        return "gpu" if self.contract in GPU_CONTRACTS else "cpu"

    def boundary_names(self) -> list[str]:
        return [c.name for c in self.containers] + [b.name for b in self.boundaries]

    @property
    def per_source_colour(self) -> bool:
        """True when some source gives its own rgba: each source then renders as its own surface."""
        return any(s.rgba is not None for s in self.sources)

    def source_rgba(self) -> dict:
        """{source name: rgba} in source order, a source without its own rgba taking material.rgba."""
        return {s.name: s.rgba if s.rgba is not None else self.material.rgba for s in self.sources}


KEYS = {
    "contract",
    "backend",
    "threads",
    "material",
    "solver",
    "domain",
    "containers",
    "boundaries",
    "surface",
    "sources",
    "absorbers",
    "settle",
    "sleep",
    "initial_state",
}


def parse(d) -> LiquidConfig:
    """The validated configuration, or LiquidConfigError naming the first problem."""
    d = _obj(d, "the liquid block", KEYS, {"surface_max_verts"})
    if d["contract"] not in CONTRACTS:
        _fail(f"contract must be one of {list(CONTRACTS)} (the liquid contracts this backend implements)")
    contract = d["contract"]
    if not isinstance(d["backend"], str) or not re.fullmatch(r"[a-z0-9][a-z0-9.\-]{0,95}", d["backend"]):
        _fail("backend must be a backend id")
    if (contract in GPU_CONTRACTS) != (d["backend"] in GPU_BACKENDS):
        if contract in GPU_CONTRACTS:
            _fail(f"contract {contract} needs a GPU backend ({', '.join(GPU_BACKENDS)})")
        _fail(f"contract {contract} runs on the CPU: a GPU backend needs contract {GPU_CONTRACTS[-1]}")
    threads = _int(d["threads"], "threads", 1, MAX_THREADS)

    m = _obj(
        d["material"],
        "material",
        {
            "particle_radius_m",
            "density_kg_m3",
            "viscosity_m2_s",
            "boundary_viscosity_m2_s",
            "surface_tension",
            "rgba",
        },
    )
    st = _obj(m["surface_tension"], "material.surface_tension", {"method", "coefficient", "boundary_adhesion"})
    if st["method"] not in TENSION_METHODS:
        _fail(f"material.surface_tension.method must be one of {sorted(TENSION_METHODS)}")
    tension = _num(st["coefficient"], "material.surface_tension.coefficient", 0, 1)
    adhesion = _num(st["boundary_adhesion"], "material.surface_tension.boundary_adhesion", 0, 1)
    if st["method"] == "none" and (tension or adhesion):
        _fail("material.surface_tension: method none needs coefficient and boundary_adhesion 0")
    if st["method"] != "none" and not (tension or adhesion):
        _fail("material.surface_tension: a method needs a nonzero coefficient or boundary_adhesion")
    if contract in GPU_CONTRACTS and (st["method"] not in GPU_TENSION or adhesion):
        _fail(f"material.surface_tension: contract {contract} implements methods {list(GPU_TENSION)} without adhesion")
    rgba = _rgba(m["rgba"], "material.rgba")
    material = Material(
        particle_radius=_num(m["particle_radius_m"], "material.particle_radius_m", 0.0005, 0.005),
        density=_num(m["density_kg_m3"], "material.density_kg_m3", 100, 5000),
        viscosity=_num(m["viscosity_m2_s"], "material.viscosity_m2_s", 0, 1),
        boundary_viscosity=_num(m["boundary_viscosity_m2_s"], "material.boundary_viscosity_m2_s", 0, 1),
        tension_method=st["method"],
        tension=tension,
        adhesion=adhesion,
        rgba=tuple(rgba),
    )

    s = _obj(
        d["solver"],
        "solver",
        {"cfl", "dt_min_s", "dt_max_s", "max_density_error_pct", "max_divergence_error_pct", "max_iterations"},
    )
    solver = Solver(
        cfl=_num(s["cfl"], "solver.cfl", 0, 1, lo_open=True),
        dt_min=_num(s["dt_min_s"], "solver.dt_min_s", 0, 0.002, lo_open=True),
        dt_max=_num(s["dt_max_s"], "solver.dt_max_s", 0, 0.002, lo_open=True),
        max_error=_num(s["max_density_error_pct"], "solver.max_density_error_pct", 0, 10, lo_open=True),
        max_error_v=_num(s["max_divergence_error_pct"], "solver.max_divergence_error_pct", 0, 10, lo_open=True),
        max_iterations=_int(s["max_iterations"], "solver.max_iterations", 1, 10000),
    )
    if solver.dt_min > solver.dt_max:
        _fail("solver.dt_min_s must not exceed solver.dt_max_s")

    dom = _obj(
        d["domain"],
        "domain",
        {"static_box_geoms", "floor_geom"},
        {"max_contacts", "contact_tolerance_m", "floor_friction", "crease_contacts"},
    )
    boxes = _names(dom["static_box_geoms"], "domain.static_box_geoms")
    floor = _name(dom["floor_geom"], "domain.floor_geom")
    if floor not in boxes:
        _fail("domain.floor_geom must be one of domain.static_box_geoms")
    max_contacts = DEFAULT_MAX_CONTACTS
    if "max_contacts" in dom:
        max_contacts = _int(dom["max_contacts"], "domain.max_contacts", DEFAULT_MAX_CONTACTS + 1, MAX_MAX_CONTACTS)
    contact_tolerance = 0.0
    if "contact_tolerance_m" in dom:
        contact_tolerance = _num(
            dom["contact_tolerance_m"], "domain.contact_tolerance_m", 0, MAX_CONTACT_TOLERANCE_M, lo_open=True
        )
    floor_friction = 0.0
    if "floor_friction" in dom:
        floor_friction = _num(dom["floor_friction"], "domain.floor_friction", 0, MAX_FLOOR_FRICTION, lo_open=True)
    crease_contacts = False
    if "crease_contacts" in dom:
        if dom["crease_contacts"] is not True:
            _fail("domain.crease_contacts must be true when present")
        crease_contacts = True

    if not isinstance(d["containers"], list):
        _fail("containers must be a list")
    containers = []
    for i, c in enumerate(d["containers"]):
        w = f"containers[{i}]"
        c = _obj(c, w, {"name", "body", "boundary_geoms", "inside_profile", "slack_m"})
        prof = c["inside_profile"]
        if not isinstance(prof, list) or len(prof) < 2:
            _fail(f"{w}.inside_profile must list at least two [r, z] points")
        pts = [tuple(_vec(p, 2, f"{w}.inside_profile")) for p in prof]
        if any(r < 0 for r, _ in pts) or any(b[1] <= a[1] for a, b in zip(pts, pts[1:], strict=False)):
            _fail(f"{w}.inside_profile needs r >= 0 and strictly increasing z")
        if max(r for r, _ in pts) <= 0:
            _fail(f"{w}.inside_profile has no opening")
        containers.append(
            Container(
                name=_name(c["name"], f"{w}.name"),
                body=_name(c["body"], f"{w}.body"),
                boundary_geoms=tuple(_names(c["boundary_geoms"], f"{w}.boundary_geoms")),
                profile=tuple(pts),
                slack=_num(c["slack_m"], f"{w}.slack_m", 0, 0.01),
            )
        )

    if not isinstance(d["boundaries"], list):
        _fail("boundaries must be a list")
    boundaries = []
    for i, b in enumerate(d["boundaries"]):
        w = f"boundaries[{i}]"
        b = _obj(b, w, {"name", "body", "geoms", "animated"})
        if not isinstance(b["animated"], bool):
            _fail(f"{w}.animated must be true or false")
        boundaries.append(
            Boundary(
                name=_name(b["name"], f"{w}.name"),
                body=_name(b["body"], f"{w}.body"),
                geoms=tuple(_names(b["geoms"], f"{w}.geoms")),
                animated=b["animated"],
            )
        )
    names = [c.name for c in containers] + [b.name for b in boundaries]
    if len(set(names)) != len(names):
        _fail("container and boundary names must be unique together")
    if "surface" in names:
        _fail("`surface` is reserved for the work surface's boundary")

    surface = None
    if d["surface"] is not None:
        sf = _obj(d["surface"], "surface", {"geom", "centre_xy", "half_extent_m", "film_m"})
        surface = Surface(
            geom=_name(sf["geom"], "surface.geom"),
            centre_xy=tuple(_vec(sf["centre_xy"], 2, "surface.centre_xy")),
            half_extent=_num(sf["half_extent_m"], "surface.half_extent_m", 0, 2, lo_open=True),
            film=_num(sf["film_m"], "surface.film_m", 0, 0.2, lo_open=True),
        )

    if not isinstance(d["sources"], list) or not d["sources"]:
        _fail("sources must be a nonempty list")
    sources = []
    cnames = {c.name for c in containers}
    colour = {"rgba"} if contract != "1.0.0" else set()
    for i, s in enumerate(d["sources"]):
        w = f"sources[{i}]"
        if not isinstance(s, dict):
            _fail(f"{w} must be an object")
        if "rgba" in s and not colour:
            _fail(f"{w}.rgba needs liquid contract 1.1.0 or later")
        src_rgba = tuple(_rgba(s["rgba"], f"{w}.rgba")) if "rgba" in s else None
        if "container" in s:
            s = _obj(s, w, {"name", "container", "fill_ml"}, colour)
            if s["container"] not in cnames:
                _fail(f"{w}.container must name one of the containers")
            sources.append(
                Source(
                    _name(s["name"], f"{w}.name"),
                    s["container"],
                    _num(s["fill_ml"], f"{w}.fill_ml", 0, 5000, lo_open=True),
                    None,
                    None,
                    src_rgba,
                )
            )
        else:
            s = _obj(s, w, {"name", "puddle"}, colour)
            p = _obj(s["puddle"], f"{w}.puddle", {"polygon_xy", "volume_ml"})
            poly = p["polygon_xy"]
            if not isinstance(poly, list) or len(poly) < 3:
                _fail(f"{w}.puddle.polygon_xy must list at least three [x, y] points")
            if surface is None:
                _fail(f"{w}: a puddle source needs a surface")
            sources.append(
                Source(
                    _name(s["name"], f"{w}.name"),
                    None,
                    None,
                    tuple(tuple(_vec(q, 2, f"{w}.puddle.polygon_xy")) for q in poly),
                    _num(p["volume_ml"], f"{w}.puddle.volume_ml", 0, 5000, lo_open=True),
                    src_rgba,
                )
            )
    if len({s.name for s in sources}) != len(sources):
        _fail("source names must be unique")

    if not isinstance(d["absorbers"], list):
        _fail("absorbers must be a list")
    absorbers = []
    for i, a in enumerate(d["absorbers"]):
        w = f"absorbers[{i}]"
        a = _obj(a, w, {"boundary", "capacity_ml", "contact_m"})
        animated = {b.name for b in boundaries if b.animated} | cnames
        if a["boundary"] not in animated:
            _fail(f"{w}.boundary must name an animated boundary or a container")
        absorbers.append(
            Absorber(
                a["boundary"],
                _num(a["capacity_ml"], f"{w}.capacity_ml", 0, 5000, lo_open=True),
                _num(a["contact_m"], f"{w}.contact_m", 0, 0.05),
            )
        )
    if len({a.boundary for a in absorbers}) != len(absorbers):
        _fail("a boundary has at most one absorber")

    se = _obj(d["settle"], "settle", {"seconds", "damping"})
    sleep = d["sleep"]
    if sleep not in SLEEP:
        _fail(f"sleep must be one of {list(SLEEP)}")
    if sleep == "puddle" and any(s.container for s in sources):
        _fail("sleep puddle needs puddle sources only")
    if sleep in ("containers", "containers_after_reset") and any(s.container is None for s in sources):
        _fail(f"sleep {sleep} needs container sources only")

    surface_max_verts = DEFAULT_SURFACE_MAX_VERTS
    if "surface_max_verts" in d:
        surface_max_verts = _int(
            d["surface_max_verts"], "surface_max_verts", DEFAULT_SURFACE_MAX_VERTS, MAX_SURFACE_MAX_VERTS
        )
        if (surface_max_verts - 2) % 64:
            _fail("surface_max_verts must be 2 more than a multiple of 64")

    init = None
    if d["initial_state"] is not None:
        it = _obj(d["initial_state"], "initial_state", {"file", "sha256", "frame"})
        if not isinstance(it["file"], str) or not _FILE.fullmatch(it["file"]):
            _fail("initial_state.file must be liquid/<name>.npy in the package")
        if not isinstance(it["sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", it["sha256"]):
            _fail("initial_state.sha256 must be a sha256")
        if it["frame"] != "world":
            _fail("initial_state.frame must be world")
        init = InitialState(it["file"], it["sha256"])

    return LiquidConfig(
        contract=contract,
        backend=d["backend"],
        threads=threads,
        material=material,
        solver=solver,
        static_box_geoms=tuple(boxes),
        floor_geom=floor,
        max_contacts=max_contacts,
        contact_tolerance_m=contact_tolerance,
        floor_friction=floor_friction,
        crease_contacts=crease_contacts,
        surface_max_verts=surface_max_verts,
        containers=tuple(containers),
        boundaries=tuple(boundaries),
        surface=surface,
        sources=tuple(sources),
        absorbers=tuple(absorbers),
        settle_seconds=_num(se["seconds"], "settle.seconds", 0, 10),
        settle_damping=_num(se["damping"], "settle.damping", 0, 1, lo_open=True),
        sleep=sleep,
        initial_state=init,
    )
