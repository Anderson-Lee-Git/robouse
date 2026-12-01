"""The opt-in crease contacts (liquid `domain.crease_contacts`): absent is bit-identical to robouse before the option,
and the option resolves a particle pressed into an acute crease of two static boxes, which the newest-plane projection
leaves moving inward after every sequential contact until max_contacts raises. Unit level: no SPH backend."""

from __future__ import annotations

import copy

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
    project_cone,
)

from test_household_liquid_contact_tolerance import DEFAULT_SHA256, R_P, _resolve_digest

DT = 1e-3


def test_default_is_bitwise_unchanged_on_the_test_scene():
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string(T.scene_xml("embedded"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    boxes = T.liquid_block("embedded")["domain"]["static_box_geoms"]
    assert _resolve_digest(make_domain(model, data, boxes, "room/floor", R_P, crease_contacts=False)) == DEFAULT_SHA256


def test_crease_contacts_leave_single_contacts_unchanged_on_the_test_scene():
    """Away from creases (a floor, counter slabs and walls meeting at right angles) the option resolves exactly as
    the newest-plane projection: a first contact is the same tangent-plane projection."""
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string(T.scene_xml("pour"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    boxes = T.liquid_block("pour")["domain"]["static_box_geoms"]
    a = make_domain(model, data, boxes, "room/floor", R_P)
    b = make_domain(model, data, boxes, "room/floor", R_P, crease_contacts=True)
    rng = np.random.default_rng(3)
    start = np.column_stack(
        [rng.uniform(0.2, 1.0, 4000), rng.uniform(-0.65, 0.65, 4000), T.TOP + R_P * rng.uniform(0.3, 1.0, 4000)]
    )
    vel = rng.normal(0, 0.8, (len(start), 3)) + [0, 0, -0.8]
    xa, va = a.resolve(start, start + vel * DT, vel)
    xb, vb = b.resolve(start, start + vel * DT, vel)
    assert sum(a.contacts.values()) > 1000
    np.testing.assert_array_equal(xa, xb)
    np.testing.assert_array_equal(va, vb)


def _wedge(angle_deg: float):
    """A floor and a slab leaning over it: the slab's lower face and the floor top meet in a crease of `angle_deg`
    along +x at the origin; fluid lies in the wedge between them (y > 0)."""
    a = np.radians(angle_deg)
    floor = SolidBox("floor", [0, 0, -0.05], np.eye(3), [1, 1, 0.05])
    # slab: its local -z face passes through the crease line, rising at angle a over +y
    rot = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    half = np.array([0.2, 0.2, 0.01])
    centre = rot @ np.array([0, half[1], half[2]])  # the face's edge at the origin
    slab = SolidBox("slab", centre, rot, half)
    return floor, slab, a


def _in_wedge(a, n=500, seed=0):
    """Particles near the crease of the radius-expanded faces, moving into it (inward along both faces)."""
    rng = np.random.default_rng(seed)
    nface = np.array([0, np.sin(a), -np.cos(a)])  # the slab's lower face outward normal
    y_c = R_P * (1 + np.cos(a)) / np.sin(a)  # the expanded faces meet at z = R_P, y = y_c
    out = []
    while len(out) < n:
        y = y_c + rng.uniform(0.0, 1e-3)
        z = R_P + rng.uniform(1e-6, 3e-4)
        if np.array([0, y, z]) @ nface > R_P + 1e-7:  # outside both expanded solids
            out.append([rng.uniform(-0.1, 0.1), y, z])
    start = np.array(out)
    vel = np.column_stack([rng.uniform(-0.3, 0.3, n), -rng.uniform(0.2, 1.0, n), -rng.uniform(0.2, 1.0, n)])
    return start, vel


@pytest.mark.parametrize("angle", [10.0, 20.0, 35.0])
def test_newest_plane_projection_raises_in_an_acute_crease(angle):
    floor, slab, a = _wedge(angle)
    start, vel = _in_wedge(a, 200)
    raised = 0
    for i in range(len(start)):
        try:
            StaticDomain([floor, slab], R_P, "floor", max_contacts=16).resolve(
                start[i : i + 1], start[i : i + 1] + vel[i : i + 1] * DT, vel[i : i + 1]
            )
        except LiquidValidityError:
            raised += 1
    assert raised > 0


@pytest.mark.parametrize("angle", [10.0, 20.0, 35.0, 60.0, 90.0])
def test_crease_contacts_resolve_an_acute_crease(angle):
    floor, slab, a = _wedge(angle)
    start, vel = _in_wedge(a, 500)
    dom = StaticDomain([floor, slab], R_P, "floor", crease_contacts=True)  # the default four contacts suffice
    x, v = dom.resolve(start, start + vel * DT, vel)
    dom.validate(x)
    for box in (floor, slab):  # nothing passed into either solid
        local = (x - box.centre) @ box.rotation
        assert not np.any(np.all(box.half - np.abs(local) > SOLID_TOLERANCE_M, axis=1))
    # only inward velocity is removed: the motion along the crease line (x, in both faces) is kept, and particles
    # that reached the crease keep that motion alone
    np.testing.assert_allclose(v[:, 0], vel[:, 0], atol=1e-12)
    pressed = np.abs(v[:, 1]) + np.abs(v[:, 2]) < 1e-9
    assert pressed.sum() > 50


def test_project_cone():
    n1 = np.array([0.0, 0.0, 1.0])
    d = np.array([0.3, -0.2, -1.0])
    np.testing.assert_array_equal(project_cone(d, [n1]), d - (d @ n1) * n1)
    np.testing.assert_array_equal(project_cone(d * [1, 1, -1], [n1]), d * [1, 1, -1])  # already feasible
    n2 = np.array([0.0, -np.sin(0.3), -np.cos(0.3)])  # a 0.3 rad wedge with n1
    d = np.array([0.3, 0.5, -1.0])  # into both faces' tangent projections: only the crease line is left
    c = project_cone(d, [n1, n2])
    np.testing.assert_allclose(c, [0.3, 0.0, 0.0], atol=1e-12)  # the crease line is x
    n3 = np.array([-1.0, 0.0, 0.0])
    np.testing.assert_allclose(project_cone(d, [n1, n2, n3]), 0.0, atol=1e-12)  # a corner stops it
    for k in range(200):  # the result is feasible and no feasible candidate is closer
        rng = np.random.default_rng(k)
        ns = [q / np.linalg.norm(q) for q in rng.normal(size=(3, 3))]
        d = rng.normal(size=3)
        c = project_cone(d, ns)
        assert np.all(np.array(ns) @ c >= -1e-12)
        for _ in range(50):
            y = c + 0.05 * rng.normal(size=3)
            if np.all(np.array(ns) @ y >= 0):
                assert np.linalg.norm(y - d) >= np.linalg.norm(c - d) - 1e-12


def test_config_crease_contacts_is_optional():
    block = T.liquid_block("pour")
    assert C.parse(copy.deepcopy(block)).crease_contacts is False
    d = copy.deepcopy(block)
    d["domain"]["crease_contacts"] = True
    assert C.parse(d).crease_contacts is True
    for bad in (False, 1, "true", None):
        d = copy.deepcopy(block)
        d["domain"]["crease_contacts"] = bad
        with pytest.raises(C.LiquidConfigError):
            C.parse(d)
    with pytest.raises(ValueError):
        floor, slab, _ = _wedge(20)
        StaticDomain([floor, slab], R_P, "floor", crease_contacts=1)
