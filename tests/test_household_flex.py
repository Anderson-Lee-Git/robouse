"""Deformable objects in household packages (spec 1.4): `trace.flexes` is read and checked, and the physical-state
trace (2.1.0) records the flex's vertices.
Needs the vendored Menagerie models (`python -m robouse.backends.household.assets fetch`); skips without them.
"""

from __future__ import annotations

import gzip
import json
import shutil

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

CLOTH = """    <body name="cloth" pos="0.55 0.0 0.756">
      <flexcomp name="cloth/sheet" type="grid" dim="2" count="4 3 1" spacing="0.03 0.03 0.01" radius="0.005"
                mass="0.05" rgba=".3 .5 .6 1">
        <contact condim="3" friction="0.4 0.005 0.0001" selfcollide="none"/>
        <edge equality="true"/>
      </flexcomp>
    </body>
  </worldbody>"""


def edit_episode(root, fn) -> None:
    d = json.loads((root / "episode.json").read_text())
    fn(d)
    (root / "episode.json").write_text(json.dumps(d))
    P.write_files_map(root)


def cloth_pkg(root, *, version="1.4.0", flexes=None):
    """The test scene with a 4 x 3 cloth (object `cloth`, flex `cloth/sheet`) traced as a deformable object."""
    root = testscene.write(root)
    xml = (root / "scene.xml").read_text().replace("  </worldbody>", CLOTH, 1)
    (root / "scene.xml").write_text(xml)

    def ep(d):
        d["format_version"] = version
        d["trace"]["objects"] = ["cube", "cloth"]
        d["trace"]["flexes"] = {"cloth": "cloth/sheet"} if flexes is None else flexes

    edit_episode(root, ep)
    return root


@pytest.fixture(scope="module")
def pkg(tmp_path_factory):
    return cloth_pkg(tmp_path_factory.mktemp("pkgs") / "flex" / "package")


def test_flex_package_loads(pkg):
    ep = P.load(pkg)
    assert ep.format_version == "1.4.0" and ep.trace["flexes"] == {"cloth": "cloth/sheet"}
    b = HouseholdBackend({"package": str(pkg), "control": "eef"})
    b.reset(0)
    m = b.sim.world.model
    assert m.nflex == 1 and int(m.flex_vertnum[0]) == 12


def test_package_without_flexes_is_unchanged(tmp_path):
    root = testscene.write(tmp_path / "plain")
    assert "flexes" not in P.load(root).trace


@pytest.mark.parametrize(
    "version,flexes",
    [
        ("1.3.0", None),  # trace.flexes needs format 1.4
        ("1.4.0", {}),  # an empty map
        ("1.4.0", {"cube": "cube/sheet"}),  # an object whose flex is not in the scene
        ("1.4.0", {"lamp": "lamp/sheet"}),  # not a traced object
        ("1.4.0", {"cloth": "towel/sheet"}),  # another object's prefix
        ("1.4.0", ["cloth"]),
    ],
)
def test_bad_flexes_refused(tmp_path, version, flexes):
    root = cloth_pkg(tmp_path / "p", version=version, flexes=flexes)
    with pytest.raises(P.PackageError):
        HouseholdBackend({"package": str(root), "control": "eef"})


def test_flex_outside_its_object_refused(tmp_path):
    root = cloth_pkg(tmp_path / "p")
    # the flexcomp moves to another body: its vertices no longer sit under the `cloth` body
    xml = (
        (root / "scene.xml")
        .read_text()
        .replace(
            '<body name="cloth" pos="0.55 0.0 0.756">',
            '<body name="cloth" pos="0.55 0.0 0.756"/>\n    <body name="other">',
        )
    )
    (root / "scene.xml").write_text(xml)
    P.write_files_map(root)
    with pytest.raises(P.PackageError, match="outside its object"):
        HouseholdBackend({"package": str(root), "control": "eef"})


def test_state_trace_records_flex_vertices(tmp_path):
    from robouse.core.session import Episode

    root = cloth_pkg(tmp_path / "pkg")
    run = tmp_path / "trial" / "episode"
    ep = Episode({"backend": "household", "package": str(root), "control": "eef", "id": "ep-flex"}, run)
    r = ep.handle({"op": "move_to", "pos": [0.55, 0.0, 0.95]})
    assert r["ok"], r
    ep.handle({"op": "done", "text": ""})
    ep.close()
    shutil.copy(run / "state-trace.jsonl.gz", tmp_path / "t.gz")
    with gzip.open(tmp_path / "t.gz", "rt") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    head = rows[0]
    assert head["version"] == "2.1.0"
    assert head["objects"]["cloth"]["flex"] == {"name": "cloth/sheet", "vertices": 12, "radius": 0.005}
    assert "flex" not in head["objects"]["cube"]
    states = [r for r in rows if r["kind"] == "state"]
    for s in (states[0], states[-1]):
        cl = s["objects"]["cloth"]
        v = cl["flex"]
        assert len(v) == 12 and all(len(p) == 3 for p in v)
        lo, hi = cl["box"]
        assert all(lo[k] <= min(p[k] for p in v) - 0.0049 for k in range(3))
        assert all(hi[k] >= max(p[k] for p in v) + 0.0049 for k in range(3))
        # the cloth lies on the table: its vertices rest a radius above the top
        assert abs(min(p[2] for p in v) - (testscene.TABLE_TOP + 0.005)) < 0.003
    # the vertex bodies are the cloth itself, not parts or other objects
    assert not any(k.startswith("cloth/") for k in states[-1]["objects"])
