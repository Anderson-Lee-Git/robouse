"""The opt-in static shell contact tolerance (liquid `domain.contact_tolerance_m`): absent or 0 is bit-identical to
robouse before the option, and a tolerance resolves the wall-slide trap in which a particle in a rotated box's shell,
its motion projected onto the face, keeps an inward rounding residue (about -1e-17 m) and is re-hit by the same face
until the four-contact limit raises. Unit level: no SPH backend."""

from __future__ import annotations

import copy
import hashlib

import numpy as np
import pytest

from robouse.backends.household.liquid import config as C
from robouse.backends.household.liquid import testscene as T
from robouse.backends.household.liquid.domain import (
    SOLID_TOLERANCE_M,
    LiquidValidityError,
    SolidBox,
    StaticDomain,
    make_domain,
)

R_P = 0.00125
# sha256 of the resolve outputs below on the synthetic pour scene, measured with robouse 5a20a77 (before the option)
DEFAULT_SHA256 = "d080a8713a7721ac94efceacb2a38ccab5e115e19bf20a76a6e9149fe40183ee"


def _resolve_digest(dom, mod_error=LiquidValidityError):
    rng = np.random.default_rng(7)
    h = hashlib.sha256()
    for _ in range(200):
        n = 64
        start = np.column_stack(
            [rng.uniform(0.2, 1.0, n), rng.uniform(-0.65, 0.65, n), T.TOP + rng.uniform(-0.002, 0.04, n)]
        )
        keep = []
        for i in range(n):
            try:
                dom.validate(start[i : i + 1])
                keep.append(i)
            except mod_error:
                pass
        start = start[keep]
        vel = rng.normal(0, 0.8, (len(start), 3)) + [0, 0, -0.8]
        end = start + vel * 2e-3
        try:
            x, v = dom.resolve(start, end, vel)
            h.update(x.tobytes())
            h.update(v.tobytes())
        except mod_error as e:
            h.update(str(e).encode())
    h.update(repr(sorted(dom.contacts.items())).encode())
    return h.hexdigest()


@pytest.mark.parametrize("kw", [{}, {"contact_tolerance": 0.0}])
def test_default_is_bitwise_unchanged_on_the_test_scene(kw):
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string(T.scene_xml("embedded"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    boxes = T.liquid_block("embedded")["domain"]["static_box_geoms"]
    dom = make_domain(model, data, boxes, "room/floor", R_P, **kw)
    assert _resolve_digest(dom) == DEFAULT_SHA256


def _rot(a, b):
    ca, sa, cb, sb = np.cos(a), np.sin(a), np.cos(b), np.sin(b)
    rz = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, cb, -sb], [0, sb, cb]])
    return rz @ rx


def _wall_case(n=2000):
    """A thin rotated wall tile; particles in its +x shell moving inward and along the face."""
    rot = _rot(0.3, 0.2)
    wall = SolidBox("wall", [0.3, -0.2, 0.4], rot, [0.002, 0.03, 0.02])
    floor = SolidBox("floor", [0, 0, -0.05], np.eye(3), [2, 2, 0.05])
    nrm, t1, t2 = rot[:, 0], rot[:, 1], rot[:, 2]
    rng = np.random.default_rng(0)
    start = (
        wall.centre
        + nrm * (0.002 + R_P * rng.uniform(0.2, 0.9, n))[:, None]
        + t1 * rng.uniform(-0.02, 0.02, n)[:, None]
        + t2 * rng.uniform(-0.01, 0.01, n)[:, None]
    )
    move = (
        -nrm * rng.uniform(1e-5, 5e-4, n)[:, None]
        + t1 * rng.uniform(-1e-3, 1e-3, n)[:, None]
        + t2 * rng.uniform(-1e-3, 1e-3, n)[:, None]
    )
    return wall, floor, start, move


# one particle of _wall_case (index 5) that the exact test traps
TRAP_START = np.array([[0.3014128695599947, -0.1942511704892414, 0.40006266715583855]])
TRAP_MOVE = np.array([[-0.00042373293930410695, -0.00019918345490555677, 0.0002063523239050128]])


def test_exact_test_keeps_the_wall_slide_raise():
    wall, floor, _, _ = _wall_case(1)
    with pytest.raises(LiquidValidityError, match="unresolved multiple static contacts"):
        StaticDomain([floor, wall], R_P, "floor").resolve(TRAP_START, TRAP_START + TRAP_MOVE, TRAP_MOVE / 5e-4)


@pytest.mark.parametrize("tol", [1e-12, 1e-10])
def test_tolerance_resolves_the_wall_slide_trap(tol):
    wall, floor, start, move = _wall_case()
    trapped = 0
    for i in range(len(start)):
        try:
            StaticDomain([floor, wall], R_P, "floor").resolve(
                start[i : i + 1], start[i : i + 1] + move[i : i + 1], move[i : i + 1] / 5e-4
            )
        except LiquidValidityError:
            trapped += 1
    assert trapped > 100  # the exact test traps a large share of these tangent slides

    dom = StaticDomain([floor, wall], R_P, "floor", contact_tolerance=tol)
    vel = move / 5e-4
    x, v = dom.resolve(start, start + move, vel)
    local = (x - wall.centre) @ wall.rotation
    # nothing passed into the wall: every particle stays outside the solid and the domain stays valid
    assert np.all(local[:, 0] >= wall.half[0] - SOLID_TOLERANCE_M)
    dom.validate(x)
    # only the inward normal velocity is removed (zero restitution, tangent kept)
    vn = v @ wall.rotation[:, 0]
    assert np.all(vn >= -1e-12)
    tangent = vel - (vel @ wall.rotation[:, 0])[:, None] * wall.rotation[:, 0]
    np.testing.assert_allclose(v - vn[:, None] * wall.rotation[:, 0], tangent, atol=1e-9)
    assert dom.contacts["wall"] == len(start)


def test_tolerance_bounds():
    wall, floor, _, _ = _wall_case(1)
    for bad in (-1e-12, 2e-6, float("nan")):
        with pytest.raises(ValueError):
            StaticDomain([floor, wall], R_P, "floor", contact_tolerance=bad)


def test_config_contact_tolerance_is_optional():
    block = T.liquid_block("pour")
    assert C.parse(copy.deepcopy(block)).contact_tolerance_m == 0.0
    d = copy.deepcopy(block)
    d["domain"]["contact_tolerance_m"] = 1e-10
    assert C.parse(d).contact_tolerance_m == 1e-10
    for bad in (0, 0.0, -1e-10, 2e-6, "1e-10", True):
        d = copy.deepcopy(block)
        d["domain"]["contact_tolerance_m"] = bad
        with pytest.raises(C.LiquidConfigError):
            C.parse(d)
    d = copy.deepcopy(block)
    d["domain"]["contact_tolerance"] = 1e-10
    with pytest.raises(C.LiquidConfigError, match="unknown fields"):
        C.parse(d)
