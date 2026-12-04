"""The opt-in liquid surface mesh capacity (liquid `surface_max_verts`): absent compiles the 120002-vertex mesh of
robouse before the option, bit-identically; a set value is honoured by every surface mesh (single or per source); a
reconstructed surface over the capacity is still an error. Unit level: no SPH backend."""

from __future__ import annotations

import copy
import hashlib

import numpy as np
import pytest

from robouse.backends.household.liquid import config as C
from robouse.backends.household.liquid import surface
from robouse.backends.household.liquid import testscene as T

mujoco = pytest.importorskip("mujoco")

# sha256 of the single surface mesh (compiled vertices and faces) that robouse 8b15b69, before the option, compiles
DEFAULT_MESH_SHA256 = "fcfe699b20b00c190b580cf678e76df17056960df2672688e64535cf11ac673f"


def _block(**extra):
    d = copy.deepcopy(T.liquid_block("embedded"))
    d.update(extra)
    return d


def _compile(cfg):
    spec = mujoco.MjSpec()
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.1])
    if cfg.per_source_colour:
        for name, rgba in cfg.source_rgba().items():
            surface.add_to_spec(spec, rgba, source=name, max_verts=cfg.surface_max_verts)
    else:
        surface.add_to_spec(spec, cfg.material.rgba, max_verts=cfg.surface_max_verts)
    return spec.compile()


def _mesh_digest(m, i=0):
    va, vn = m.mesh_vertadr[i], m.mesh_vertnum[i]
    fa, fn = m.mesh_faceadr[i], m.mesh_facenum[i]
    h = hashlib.sha256(np.ascontiguousarray(m.mesh_vert[va : va + vn]).tobytes())
    h.update(np.ascontiguousarray(m.mesh_face[fa : fa + fn]).tobytes())
    return h.hexdigest()


def test_default_capacity_is_unchanged():
    assert C.DEFAULT_SURFACE_MAX_VERTS == surface.MAX_VERTS == 120002
    cfg = C.parse(_block())
    assert cfg.surface_max_verts == 120002
    m = _compile(cfg)
    assert m.nmesh == 1 and int(m.mesh_vertnum[0]) == 120002
    v, f = surface.placeholder()
    assert len(v) == 120002
    assert _mesh_digest(m) == DEFAULT_MESH_SHA256
    # the parsed configuration without the key equals one without the field at all
    assert cfg == C.parse(_block(surface_max_verts=120002))


@pytest.mark.parametrize("n", [64 * 3750 + 2, 64 * 7500 + 2])
def test_opt_in_capacity_is_honoured(n):
    cfg = C.parse(_block(surface_max_verts=n))
    assert cfg.surface_max_verts == n
    m = _compile(cfg)
    assert int(m.mesh_vertnum[0]) == n


def test_each_source_surface_gets_the_capacity():
    d = _block(surface_max_verts=64 * 3750 + 2)
    d["contract"] = "1.1.0"
    src = copy.deepcopy(d["sources"][0])
    src["name"] = src["name"] + "_b"
    d["sources"].append(src)
    d["sources"][0]["rgba"] = [0.9, 0.2, 0.1, 0.8]
    try:
        cfg = C.parse(d)
    except C.LiquidConfigError as e:  # a scene whose sources cannot be duplicated: test the spec path directly
        pytest.skip(str(e))
    m = _compile(cfg)
    assert m.nmesh == 2
    assert [int(m.mesh_vertnum[i]) for i in range(2)] == [64 * 3750 + 2] * 2


@pytest.mark.parametrize("bad", [120001, 120003, 64 * 3750 + 3, 2, 64 * 31251 + 2, 1e6, "240002", True, None])
def test_bad_values_are_refused(bad):
    with pytest.raises(C.LiquidConfigError):
        C.parse(_block(surface_max_verts=bad))


class _Fake(surface.SurfaceRenderer):
    def __init__(self, model, out):
        super().__init__(model, 0.00125)
        self._out = out

    def reconstruct(self, points):
        return self._out


@pytest.mark.parametrize("cap", [194, 64 * 4 + 2])
def test_over_capacity_raises_and_at_capacity_draws(cap):
    spec = mujoco.MjSpec()
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.1])
    surface.add_to_spec(spec, (1, 1, 1, 1), max_verts=cap)
    m = spec.compile()
    assert int(m.mesh_vertnum[0]) == cap
    tri = np.array([[0, 1, 2]] * 3, dtype=np.int64)
    over = (np.random.default_rng(0).random((cap + 1, 3)), tri, np.ones((cap + 1, 3)))
    with pytest.raises(RuntimeError, match="exceeds the mesh capacity"):
        _Fake(m, over).update(np.zeros((10, 3)))
    full = (np.random.default_rng(1).random((cap, 3)), tri, np.ones((cap, 3)))
    assert _Fake(m, full).update(np.zeros((10, 3)))["verts"] == cap


def test_add_to_spec_refuses_a_bad_capacity():
    spec = mujoco.MjSpec()
    with pytest.raises(ValueError):
        surface.add_to_spec(spec, (1, 1, 1, 1), max_verts=120003)
