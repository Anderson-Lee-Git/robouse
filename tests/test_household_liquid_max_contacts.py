"""The opt-in per-step sequential static contact limit (liquid `domain.max_contacts`): absent is the fixed limit of
four, bit-identical to robouse before the option, and a higher limit resolves the seam steps that raised with four.
Unit level: no SPH backend."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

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
# three SPH steps that raised with four contacts: a particle in the seam of a tiled bowl wall alternating between one
# tile's face and the neighbouring tile's exposed side face (boxes near the particle, plus the floor)
SEAM = json.loads((Path(__file__).parent / "fixtures" / "liquid_seam_contacts.json").read_text())["cases"]


def _resolve_digest(dom):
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
            except LiquidValidityError:
                pass
        start = start[keep]
        vel = rng.normal(0, 0.8, (len(start), 3)) + [0, 0, -0.8]
        end = start + vel * 2e-3
        try:
            x, v = dom.resolve(start, end, vel)
            h.update(x.tobytes())
            h.update(v.tobytes())
        except LiquidValidityError as e:
            h.update(str(e).encode())
    h.update(repr(sorted(dom.contacts.items())).encode())
    return h.hexdigest()


@pytest.mark.parametrize("kw", [{}, {"max_contacts": 4}])
def test_default_is_bitwise_unchanged_on_the_test_scene(kw):
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string(T.scene_xml("embedded"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    boxes = T.liquid_block("embedded")["domain"]["static_box_geoms"]
    dom = make_domain(model, data, boxes, "room/floor", R_P, **kw)
    assert _resolve_digest(dom) == DEFAULT_SHA256


def _seam(case, max_contacts=None):
    boxes = [SolidBox(b["name"], b["centre"], b["rotation"], b["half"]) for b in case["boxes"]]
    kw = {} if max_contacts is None else {"max_contacts": max_contacts}
    dom = StaticDomain(boxes, case["radius"], boxes[0].name, **kw)
    return dom, boxes, *(np.array(case[k]) for k in ("start", "end", "velocity"))


@pytest.mark.parametrize("case", range(len(SEAM)))
def test_four_contacts_keep_the_seam_raise(case):
    dom, _, start, end, vel = _seam(SEAM[case])
    with pytest.raises(LiquidValidityError, match="unresolved multiple static contacts"):
        dom.resolve(start, end, vel)


@pytest.mark.parametrize("case", range(len(SEAM)))
def test_eight_contacts_resolve_the_seam(case):
    dom, boxes, start, end, vel = _seam(SEAM[case], 8)
    x, v = dom.resolve(start, end, vel)
    dom.validate(x)
    for b in boxes:  # every final position is outside every solid
        local = (x - b.centre) @ b.rotation
        assert not np.any(np.all(b.half - np.abs(local) > SOLID_TOLERANCE_M, axis=1))
    assert np.all(np.isfinite(v)) and np.all(np.linalg.norm(v, axis=1) <= np.linalg.norm(vel, axis=1) + 1e-12)
    # four contacts and then a fifth pass that finds the motion free: the old limit raised before that pass
    assert sum(dom.contacts.values()) >= 4 * len(start)


def test_max_contacts_bounds():
    floor = SolidBox("floor", [0, 0, -0.05], np.eye(3), [2, 2, 0.05])
    for bad in (3, 17, 8.0, True):
        with pytest.raises(ValueError):
            StaticDomain([floor], R_P, "floor", bad)


def test_config_max_contacts_is_optional():
    block = T.liquid_block("pour")
    assert C.parse(copy.deepcopy(block)).max_contacts == 4
    d = copy.deepcopy(block)
    d["domain"]["max_contacts"] = 8
    assert C.parse(d).max_contacts == 8
    for bad in (4, 3, 17, 8.0, "8", True):
        d = copy.deepcopy(block)
        d["domain"]["max_contacts"] = bad
        with pytest.raises(C.LiquidConfigError):
            C.parse(d)
    d = copy.deepcopy(block)
    d["domain"].update(max_contacts=8, contact_tolerance_m=1e-10)
    cfg = C.parse(d)
    assert (cfg.max_contacts, cfg.contact_tolerance_m) == (8, 1e-10)


# three later SPH steps from the same bowl: a particle in one tile's shell re-hit by that face on every contact by the
# projection's rounding residue (shell trap); eight contacts alone do not resolve them, the shell tolerance does
TRAP = json.loads((Path(__file__).parent / "fixtures" / "liquid_shell_trap_contacts.json").read_text())["cases"]


@pytest.mark.parametrize("case", range(len(TRAP)))
def test_shell_trap_needs_the_tolerance(case):
    c = TRAP[case]
    boxes = [SolidBox(b["name"], b["centre"], b["rotation"], b["half"]) for b in c["boxes"]]
    start, end, vel = (np.array(c[k]) for k in ("start", "end", "velocity"))
    with pytest.raises(LiquidValidityError, match="unresolved multiple static contacts"):
        StaticDomain(boxes, c["radius"], boxes[0].name, max_contacts=8).resolve(start, end, vel)
    dom = StaticDomain(boxes, c["radius"], boxes[0].name, max_contacts=8, contact_tolerance=1e-10)
    x, _ = dom.resolve(start, end, vel)
    dom.validate(x)
    for b in boxes:
        local = (x - b.centre) @ b.rotation
        assert not np.any(np.all(b.half - np.abs(local) > SOLID_TOLERANCE_M, axis=1))


@pytest.mark.parametrize("case", range(len(SEAM)))
def test_seam_resolves_with_both_options(case):
    c = SEAM[case]
    boxes = [SolidBox(b["name"], b["centre"], b["rotation"], b["half"]) for b in c["boxes"]]
    dom = StaticDomain(boxes, c["radius"], boxes[0].name, max_contacts=8, contact_tolerance=1e-10)
    x, _ = dom.resolve(*(np.array(c[k]) for k in ("start", "end", "velocity")))
    dom.validate(x)
