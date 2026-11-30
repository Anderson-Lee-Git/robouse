"""The opt-in Coulomb floor friction of free liquid (liquid `domain.floor_friction`): absent leaves the static domain
frictionless and bit-identical to robouse before the option, and with it a lone particle sliding on the floor stops within
a short distance with it. Unit level: no SPH backend."""

from __future__ import annotations

import copy

import numpy as np
import pytest
from test_household_liquid_max_contacts import DEFAULT_SHA256, R_P, _resolve_digest

from robouse.backends.household.liquid import config as C
from robouse.backends.household.liquid import testscene as T
from robouse.backends.household.liquid.domain import SolidBox, StaticDomain, make_domain

G = 9.81
DT = 1e-3
FLOOR = SolidBox("floor", [0, 0, -0.05], np.eye(3), [2, 2, 0.05])
WALL = SolidBox("wall", [0, 2.05, 1.0], np.eye(3), [2, 0.05, 1.0])


@pytest.mark.parametrize("kw", [{}, {"floor_friction": 0.0}])
def test_default_is_bitwise_unchanged(kw):
    """Without the option (or at 0) the friction is skipped: the resolve digest of robouse 5a20a77 holds."""
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string(T.scene_xml("embedded"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    boxes = T.liquid_block("embedded")["domain"]["static_box_geoms"]
    dom = make_domain(model, data, boxes, "room/floor", R_P, **kw)
    assert dom.floor_friction == kw.get("floor_friction", 0.0)
    assert _resolve_digest(dom) == DEFAULT_SHA256


def _slide(dom, v0, seconds=2.0):
    """A lone particle resting on the floor, launched along it at v0 (m/s): gravity, contact, friction per step."""
    x = np.array([[0.0, 0.0, R_P + 1e-6]])
    v = np.array([v0], float)
    for _ in range(int(seconds / DT)):
        v[:, 2] -= G * DT
        x, v = dom.resolve(x, x + v * DT, v)  # contacts, then the friction over the step's inferred duration
        dom.validate(x)
    return x, v


def test_lone_particle_stops_on_the_floor():
    dom = StaticDomain([FLOOR, WALL], R_P, "floor", floor_friction=0.5)
    x, v = _slide(dom, [1.0, 0.0, 0.0])
    assert np.all(v == 0)
    # v^2 / (2 mu g) = 0.102 m, plus at most one step of travel
    assert 0.09 < x[0, 0] < 0.102 + 1.0 * DT
    assert abs(x[0, 2] - (R_P + 1e-6)) < 1e-5  # still resting on the floor top


def test_without_the_option_the_particle_keeps_sliding():
    dom = StaticDomain([FLOOR, WALL], R_P, "floor")
    x, v = _slide(dom, [1.0, 0.0, 0.0], seconds=1.0)
    assert v[0, 0] == pytest.approx(1.0)
    assert x[0, 0] == pytest.approx(1.0, abs=2 * DT)


def test_only_particles_touching_the_floor_slow():
    dom = StaticDomain([FLOOR, WALL], R_P, "floor", floor_friction=0.5)
    x = np.array(
        [
            [0.0, 0.0, R_P + 1e-6],  # on the floor
            [0.0, 0.0, 1.2 * R_P],  # above the contact band
            [0.0, 0.0, 0.3],  # in the air
            [2.1, 0.0, R_P + 1e-6],  # beyond the floor's footprint
        ]
    )
    v = np.tile([0.4, -0.3, -0.2], (4, 1))
    out = dom.apply_floor_friction(x, v, DT, G)
    assert np.array_equal(out[1:], v[1:])
    assert out[0, 2] == v[0, 2]  # normal velocity unchanged
    assert np.linalg.norm(out[0, :2]) == pytest.approx(0.5 - 0.5 * G * DT)
    assert np.allclose(out[0, :2] / np.linalg.norm(out[0, :2]), [0.8, -0.6])  # direction kept
    slow = dom.apply_floor_friction(x[:1], np.array([[1e-4, 0.0, 0.0]]), DT, G)
    assert np.array_equal(slow, [[0.0, 0.0, 0.0]])  # never reversed


def test_step_time_is_recovered_from_the_motion():
    rng = np.random.default_rng(3)
    start = rng.uniform(-1, 1, (50, 3)).astype(np.float32).astype(float)
    vel = rng.normal(0, 0.5, (50, 3)).astype(np.float32).astype(float)
    end = (start + np.float32(7e-4) * vel).astype(np.float32).astype(float)  # float32 world positions, as natively
    assert StaticDomain.step_time(start, end, vel) == pytest.approx(7e-4, rel=1e-5)
    assert StaticDomain.step_time(start, start, np.zeros_like(vel)) == 0.0


def test_friction_applies_only_with_the_option():
    """resolve with the option equals the frictionless resolve followed by the friction step."""
    on = StaticDomain([FLOOR, WALL], R_P, "floor", floor_friction=0.5)
    off = StaticDomain([FLOOR, WALL], R_P, "floor")
    start = np.array([[0.0, 0.0, R_P + 1e-6], [0.5, 0.5, 0.4]])
    vel = np.array([[0.6, 0.2, -0.01], [0.0, -0.1, -1.0]])
    end = start + DT * vel
    x0, v0 = off.resolve(start, end, vel)
    x1, v1 = on.resolve(start, end, vel)
    assert np.array_equal(x0, x1)
    assert np.allclose(v1, on.apply_floor_friction(x0, v0, DT, G))
    assert np.array_equal(v1[1], v0[1]) and np.linalg.norm(v1[0, :2]) < np.linalg.norm(v0[0, :2])


def test_zero_friction_is_the_identity():
    dom = StaticDomain([FLOOR], R_P, "floor")
    v = np.array([[0.4, 0.1, 0.0]])
    assert np.array_equal(dom.apply_floor_friction(np.array([[0.0, 0.0, R_P]]), v, DT), v)


def test_floor_friction_bounds():
    for bad in (-0.1, 2.5, float("nan")):
        with pytest.raises(ValueError):
            StaticDomain([FLOOR], R_P, "floor", floor_friction=bad)


def test_config_floor_friction_is_optional():
    block = T.liquid_block("pour")
    assert C.parse(copy.deepcopy(block)).floor_friction == 0.0
    d = copy.deepcopy(block)
    d["domain"]["floor_friction"] = 0.5
    assert C.parse(d).floor_friction == 0.5
    for bad in (0, -0.5, 2.5, "0.5", True, float("inf")):
        d = copy.deepcopy(block)
        d["domain"]["floor_friction"] = bad
        with pytest.raises(C.LiquidConfigError):
            C.parse(d)
