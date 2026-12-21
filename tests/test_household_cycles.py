"""The opt-in Blender Cycles renderer of the household backend (backends/household/cycles).

Off (the default) must leave rendering exactly as it was: the Cycles package is not even imported, and every image is
MuJoCo's own renderer's, byte for byte. On, the scene description must be what MuJoCo draws, with the camera's own
frustum. The Blender render tests run only with ROBOUSE_HOUSEHOLD_BLENDER set (the pinned Blender executable).
"""

from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from robouse.backends.household import assets  # noqa: E402

try:
    assets.model_root()
except FileNotFoundError as e:  # pragma: no cover - depends on the machine
    pytest.skip(f"household models not fetched: {e}", allow_module_level=True)

from robouse.backends.household import package as P  # noqa: E402
from robouse.backends.household import testscene  # noqa: E402
from robouse.backends.household.backend import HouseholdBackend  # noqa: E402
from robouse.backends.household.robot import RENDER  # noqa: E402

CYCLES_MODULES = "robouse.backends.household.cycles"
needs_blender = pytest.mark.skipif(
    not os.environ.get("ROBOUSE_HOUSEHOLD_BLENDER"), reason="ROBOUSE_HOUSEHOLD_BLENDER (the Blender executable) unset"
)


@pytest.fixture(scope="module")
def pkg(tmp_path_factory):
    return testscene.write(tmp_path_factory.mktemp("pkgs") / "neutral" / "package", behaviour=True)


def make(pkg, **kw) -> HouseholdBackend:
    b = HouseholdBackend({"backend": "household", "package": str(pkg), "control": "joint", **kw})
    b.reset(0)
    return b


def test_off_by_default_never_imports_cycles(pkg, monkeypatch):
    monkeypatch.delenv("ROBOUSE_HOUSEHOLD_RENDERER", raising=False)
    for name in [m for m in sys.modules if m.startswith(CYCLES_MODULES)]:
        monkeypatch.delitem(sys.modules, name)
    b = make(pkg)
    try:
        assert b.renderer == "osmesa" and b.sim.cycles is None
        b.camera = "camera_1"
        b.render()
        b.step([*np.add(testscene.HOME, 0.05), 1.0])
        b.camera = "camera_2"
        b.render()
        assert not [m for m in sys.modules if m.startswith(CYCLES_MODULES)]
        assert b.session_summary()["render"] == dict(RENDER)
    finally:
        b.close()


def test_off_images_are_mujocos_renderer_byte_for_byte(pkg, monkeypatch):
    """The default path is mujoco.Renderer on the episode's own model, unchanged: an independent renderer on the same
    model and state gives the same bytes for both cameras."""
    monkeypatch.delenv("ROBOUSE_HOUSEHOLD_RENDERER", raising=False)
    b = make(pkg)
    try:
        w, h = b.render_size
        for k in range(3):
            if k:
                for _ in range(10):
                    b.step([*np.add(testscene.HOME, 0.05 * k), 1.0])
            for cam in ("camera_1", "camera_2"):
                got = b.sim.render(cam, w, h)
                with mujoco.Renderer(b.sim.model, height=h, width=w) as r:
                    r.update_scene(b.sim.data, camera=cam)
                    want = r.render()
                assert got.dtype == np.uint8 and got.shape == (h, w, 3)
                assert np.array_equal(got, want), cam
    finally:
        b.close()


def test_renderer_choice(pkg, monkeypatch):
    from robouse.backends.household.backend import _renderer

    monkeypatch.delenv("ROBOUSE_HOUSEHOLD_RENDERER", raising=False)
    assert _renderer({}) == "osmesa"
    assert _renderer({"renderer": "osmesa"}) == "osmesa"
    assert _renderer({"renderer": {"name": "cycles"}}) == "cycles"
    monkeypatch.setenv("ROBOUSE_HOUSEHOLD_RENDERER", "cycles")
    assert _renderer({}) == "cycles"
    assert _renderer({"renderer": "osmesa"}) == "osmesa"  # the spec wins
    with pytest.raises(ValueError):
        _renderer({"renderer": "egl"})


def test_condition_leaves_the_device_out(monkeypatch):
    from robouse.backends.household import cycles

    monkeypatch.setenv("ROBOUSE_HOUSEHOLD_CYCLES_DEVICE", "gpu")
    gpu = cycles.condition()
    monkeypatch.setenv("ROBOUSE_HOUSEHOLD_CYCLES_DEVICE", "cpu")
    assert cycles.condition() == gpu  # the device is recorded beside the condition, never in it
    assert "device" not in gpu and gpu["version"] == cycles.CYCLES_VERSION


def test_cycles_refuses_extensions_that_draw(pkg, monkeypatch):
    from robouse.backends.household.package import PackageError
    from robouse.backends.household.sim import HouseholdSim

    sim = HouseholdSim(P.load(pkg))

    class Drawing:
        def before_render(self, world, renderer):  # pragma: no cover - never called
            pass

    sim.ext_classes = {"liquid": Drawing}
    with pytest.raises(PackageError, match="extensions that draw"):
        sim.use_cycles(lambda: None)
    sim.close()


def test_scene_capture_is_what_mujoco_draws(pkg, tmp_path, monkeypatch):
    from robouse.backends.household.cycles.scene import SceneWriter

    monkeypatch.delenv("ROBOUSE_HOUSEHOLD_RENDERER", raising=False)
    b = make(pkg)
    try:
        m, d = b.sim.model, b.sim.data
        wr = SceneWriter(m, tmp_path / "scene")
        for cam in ("camera_1", "camera_2"):
            cap = wr.capture(d, cam)
            opt, scn = mujoco.MjvOption(), mujoco.MjvScene(m, maxgeom=10000)
            mc = mujoco.MjvCamera()
            mc.type, mc.fixedcamid = mujoco.mjtCamera.mjCAMERA_FIXED, m.camera(cam).id
            mujoco.mjv_updateScene(m, d, opt, mujoco.MjvPerturb(), mc, mujoco.mjtCatBit.mjCAT_ALL, scn)
            assert len(cap["objects"]) == scn.ngeom  # every drawn geom (the test scene has no unsupported type)
            for (okey, _, _), T, i in zip(cap["objects"], cap["matrices"], range(scn.ngeom), strict=True):
                g = scn.geoms[i]
                assert okey.startswith(f"{int(g.objtype)}:{int(g.objid)}:")
                np.testing.assert_allclose(T[:3, 3], g.pos, atol=1e-6)
                np.testing.assert_allclose(T[:3, :3], np.asarray(g.mat).reshape(3, 3), atol=1e-6)
            fr = cap["camera"]["frustum"]
            fovy = math.degrees(2 * math.atan((fr["top"] - fr["bottom"]) / 2 / fr["near"]))
            assert fovy == pytest.approx(float(m.cam_fovy[m.camera(cam).id]), abs=1e-4)
            assert fr["near"] == pytest.approx(RENDER["near_clip_m"], rel=1e-5)
            np.testing.assert_allclose(cap["camera"]["pos"], d.cam_xpos[m.camera(cam).id], atol=1e-6)
            assert any(L["headlight"] for L in cap["lights"]) and len(cap["lights"]) == scn.nlight
        chunk = wr.write_chunk([(cap, 64, 48, str(tmp_path / "x.png"))])
        head = json.loads(chunk.read_text())
        assert head["format"] == "robouse-cycles-scene" and len(head["frames"]) == 1
        assert head["meshes"] and head["materials"]
        assert all((tmp_path / "scene" / f).is_file() for f in head["meshes"].values())
        again = json.loads(wr.write_chunk([(cap, 64, 48, str(tmp_path / "y.png"))]).read_text())
        assert again["meshes"] == {} and again["materials"] == {}  # definitions are written once
    finally:
        b.close()


def test_primitive_meshes_face_outwards():
    from robouse.backends.household.cycles.scene import primitive

    for gtype, size in (
        (mujoco.mjtGeom.mjGEOM_BOX, (0.1, 0.2, 0.3)),
        (mujoco.mjtGeom.mjGEOM_CYLINDER, (0.05, 0.1, 0)),
        (mujoco.mjtGeom.mjGEOM_CAPSULE, (0.05, 0.1, 0)),
        (mujoco.mjtGeom.mjGEOM_SPHERE, (0.07, 0, 0)),
    ):
        v, f, n, uv = primitive(int(gtype), size)
        tri = v[f]
        geo = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        centre = tri.mean(axis=1)
        keep = np.linalg.norm(geo, axis=1) > 1e-12
        assert np.all(np.einsum("ij,ij->i", geo[keep], centre[keep]) > -1e-12), gtype
        assert len(n) == len(uv) == 3 * len(f)


@needs_blender
def test_cycles_renders_both_cameras_deterministically(pkg, tmp_path, monkeypatch):
    from robouse.backends.household import cycles

    monkeypatch.setitem(cycles.SETTINGS, "samples", 4)
    monkeypatch.setenv("ROBOUSE_HOUSEHOLD_CYCLES_THREADS", "2")
    b = make(pkg, renderer="cycles")
    try:
        b.attach_run_dir(tmp_path / "run")
        assert b.renderer == "cycles" and b.sim.cycles is not None
        a1 = b.sim.render("camera_1", 64, 48)
        a2 = b.sim.render("camera_2", 64, 48)
        for img in (a1, a2):
            assert img.dtype == np.uint8 and img.shape == (48, 64, 3) and img.std() > 1
        assert b.sim.cycles.renderer.timing["frames"] == 2
        assert np.array_equal(b.sim.render("camera_1", 64, 48), a1)  # cached: nothing changed
        b.sim.cycles.cache.clear()
        assert np.array_equal(b.sim.render("camera_1", 64, 48), a1)  # rendered again: fixed seed, same image
        summary = b.session_summary()["render"]
        assert summary["renderer"] == "cycles" and summary["cycles"]["version"] == cycles.CYCLES_VERSION
    finally:
        b.close()
    assert not (tmp_path / "run" / "cycles-work").exists()  # scratch removed with the episode
