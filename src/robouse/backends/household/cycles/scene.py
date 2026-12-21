"""MuJoCo state -> Cycles scene description (host side; needs mujoco and numpy, never Blender).

`SceneWriter(model, root)` captures what `mujoco.Renderer` would draw for a camera (`capture`) and writes it as a
chunk the Blender worker renders (`write_chunk`):

  root/mesh_<key>.npz    a mesh, once: v (n, 3) float32 vertices in the geom frame, f (m, 3) int32 triangles,
                         n (3m, 3) float32 corner normals, uv (3m, 2) float32 corner texture coordinates (optional)
  root/tex_<id>.npz      an RGB(A) 2D texture, once: data (h, w, c) uint8, rows from v = 0 upwards (as OpenGL reads it)
  root/chunk_<i>.json    {"format", "version", "materials": {id: material} (new ones), "meshes": {key: file} (new
                         ones), "textures": {id: file} (new ones), "frames": [{"objects": [[object key, mesh key,
                         material id], ...], "matrices": npz key, "lights": [...], "camera": {...}, "width",
                         "height", "out": png path}]}
  root/chunk_<i>.npz     each frame's object matrices (k, 4, 4) float32, world from geom

Objects are keyed by MuJoCo's own identity of a drawn geom (object type, object id, geom type, data id), so a geom
keeps its Blender object from frame to frame. Materials are keyed by everything that colours a drawn geom (rgba,
emission, specular, shininess, reflectance, texture, texrepeat, texuniform, texture coordinates), so a geom whose
colour a plugin changes gets the material of its new colour.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import mujoco
import numpy as np

FORMAT = "robouse-cycles-scene"
VERSION = "1.0.0"
G = mujoco.mjtGeom
SUPPORTED = {
    int(G.mjGEOM_PLANE),
    int(G.mjGEOM_SPHERE),
    int(G.mjGEOM_CAPSULE),
    int(G.mjGEOM_ELLIPSOID),
    int(G.mjGEOM_CYLINDER),
    int(G.mjGEOM_BOX),
    int(G.mjGEOM_MESH),
}
PLANE_INFINITE_M = 50.0  # half size drawn for a plane of size 0 (MuJoCo's infinite plane)
SEGMENTS = 32


class UnsupportedScene(ValueError):
    """The model holds something the Cycles renderer cannot draw (raised before an episode starts)."""


def check_model(model) -> None:
    """Refuse models with visual elements the scene description does not cover: height fields, skins, flexes."""
    m = model
    hf = [i for i in range(m.ngeom) if int(m.geom_type[i]) == int(G.mjGEOM_HFIELD)]
    if hf:
        raise UnsupportedScene("height fields are not supported by the Cycles renderer")
    if m.nskin:
        raise UnsupportedScene("skins are not supported by the Cycles renderer")
    if m.nflex:
        raise UnsupportedScene("flexes are not supported by the Cycles renderer")


# ---- primitive meshes ------------------------------------------------------------------------------------------------
def _box(s):
    hx, hy, hz = (float(v) for v in s[:3])
    v, f, n, uv = [], [], [], []
    ab = ((-1, -1), (1, -1), (1, 1), (-1, 1))
    for axis in range(3):
        for sign in (1.0, -1.0):
            u_ax, v_ax = (axis + 1) % 3, (axis + 2) % 3  # u x v = +axis: counter-clockwise seen from outside
            if sign < 0:
                u_ax, v_ax = v_ax, u_ax
            c = np.zeros(3)
            c[axis] = sign
            base = len(v)
            for a, b in ab:
                p = c.copy()
                p[u_ax], p[v_ax] = a, b
                v.append(p * (hx, hy, hz))
            for tri in ((0, 1, 2), (0, 2, 3)):
                f.append([base + t for t in tri])
                n.extend([c] * 3)
                uv.extend([((ab[t][0] + 1) / 2, (ab[t][1] + 1) / 2) for t in tri])
    return np.array(v), np.array(f), np.array(n), np.array(uv)


def _grid(nu, nv, point, normal, uvfn):
    """A (nu+1) x (nv+1) parametric patch as triangles with corner normals and uvs."""
    us, vs = np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1)
    P = np.array([[point(u, w) for u in us] for w in vs])
    N = np.array([[normal(u, w) for u in us] for w in vs])
    UV = np.array([[uvfn(u, w) for u in us] for w in vs])
    idx = np.arange((nu + 1) * (nv + 1)).reshape(nv + 1, nu + 1)
    f = []
    for j in range(nv):
        for i in range(nu):
            a, b, c, d = idx[j, i], idx[j, i + 1], idx[j + 1, i + 1], idx[j + 1, i]
            f.extend([(a, b, c), (a, c, d)])
    f = np.array(f)
    v, nn, uu = P.reshape(-1, 3), N.reshape(-1, 3), UV.reshape(-1, 2)
    return v, f, nn[f].reshape(-1, 3), uu[f].reshape(-1, 2)


def _ellipsoid(r):
    r = np.asarray(r[:3], float)

    def point(u, w):
        th, ph = 2 * math.pi * u, math.pi * (w - 0.5)
        return r * (math.cos(ph) * math.cos(th), math.cos(ph) * math.sin(th), math.sin(ph))

    def normal(u, w):
        p = point(u, w) / (r * r)
        return p / max(np.linalg.norm(p), 1e-12)

    return _grid(SEGMENTS, SEGMENTS // 2, point, normal, lambda u, w: (u, w))


def _cylinder(radius, half, caps=True, hemis=False):
    parts = []

    def side_point(u, w):
        th = 2 * math.pi * u
        return (radius * math.cos(th), radius * math.sin(th), half * (2 * w - 1))

    def side_normal(u, w):
        th = 2 * math.pi * u
        return (math.cos(th), math.sin(th), 0.0)

    parts.append(_grid(SEGMENTS, 1, side_point, side_normal, lambda u, w: (u, w)))
    for sign in (1.0, -1.0):
        if hemis:

            def hp(u, w, sign=sign):
                th, ph = 2 * math.pi * u, (math.pi / 2) * w
                return (
                    radius * math.cos(ph) * math.cos(th),
                    radius * math.cos(ph) * math.sin(th),
                    sign * (half + radius * math.sin(ph)),
                )

            def hn(u, w, sign=sign):
                th, ph = 2 * math.pi * u, (math.pi / 2) * w
                return (math.cos(ph) * math.cos(th), math.cos(ph) * math.sin(th), sign * math.sin(ph))

            v, f, n, uv = _grid(SEGMENTS, SEGMENTS // 4, hp, hn, lambda u, w: (u, w))
        elif caps:

            def cp(u, w, sign=sign):
                th = 2 * math.pi * u
                return (radius * w * math.cos(th), radius * w * math.sin(th), sign * half)

            v, f, n, uv = _grid(SEGMENTS, 1, cp, lambda u, w, sign=sign: (0.0, 0.0, sign), lambda u, w: (u, w))
        else:
            continue
        if (sign < 0) == hemis:  # outward winding (a flat cap's grid faces -z, a hemisphere's grid outward)
            f = f[:, ::-1]
            n = n.reshape(-1, 3, 3)[:, ::-1].reshape(-1, 3)
            uv = uv.reshape(-1, 3, 2)[:, ::-1].reshape(-1, 2)
        parts.append((v, f, n, uv))
    vs, fs, ns, uvs, off = [], [], [], [], 0
    for v, f, n, uv in parts:
        vs.append(v)
        fs.append(f + off)
        ns.append(n)
        uvs.append(uv)
        off += len(v)
    return np.concatenate(vs), np.concatenate(fs), np.concatenate(ns), np.concatenate(uvs)


def _plane(s):
    hx = float(s[0]) or PLANE_INFINITE_M
    hy = float(s[1]) or PLANE_INFINITE_M
    v = np.array([(-hx, -hy, 0), (hx, -hy, 0), (hx, hy, 0), (-hx, hy, 0)], float)
    f = np.array([(0, 1, 2), (0, 2, 3)])
    n = np.tile((0.0, 0.0, 1.0), (6, 1))
    uvc = np.array([(0, 0), (1, 0), (1, 1), (0, 1)], float)
    return v, f, n, uvc[f].reshape(-1, 2)


def primitive(gtype: int, size) -> tuple:
    """(v, f, n, uv) of a primitive geom of MuJoCo's `size` in its own frame."""
    s = [float(x) for x in size]
    if gtype == int(G.mjGEOM_BOX):
        return _box(s)
    if gtype == int(G.mjGEOM_SPHERE):
        return _ellipsoid([s[0]] * 3)
    if gtype == int(G.mjGEOM_ELLIPSOID):
        return _ellipsoid(s)
    if gtype == int(G.mjGEOM_CYLINDER):
        return _cylinder(s[0], s[1])
    if gtype == int(G.mjGEOM_CAPSULE):
        return _cylinder(s[0], s[1], caps=False, hemis=True)
    if gtype == int(G.mjGEOM_PLANE):
        return _plane(s)
    raise UnsupportedScene(f"geom type {gtype} is not supported by the Cycles renderer")


def model_mesh(m, mesh_id: int) -> tuple:
    """(v, f, n, uv) of a model mesh, in its geom frame (as MuJoCo draws it)."""
    va, vn = int(m.mesh_vertadr[mesh_id]), int(m.mesh_vertnum[mesh_id])
    fa, fn = int(m.mesh_faceadr[mesh_id]), int(m.mesh_facenum[mesh_id])
    v = np.asarray(m.mesh_vert[va : va + vn], dtype=np.float32)
    f = np.asarray(m.mesh_face[fa : fa + fn], dtype=np.int32)
    na = int(m.mesh_normaladr[mesh_id])
    nidx = np.asarray(m.mesh_facenormal[fa : fa + fn], dtype=np.int64) + na
    n = np.asarray(m.mesh_normal, dtype=np.float32)[nidx.reshape(-1)]
    uv = None
    if int(m.mesh_texcoordnum[mesh_id]) > 0:
        ta = int(m.mesh_texcoordadr[mesh_id])
        tidx = np.asarray(m.mesh_facetexcoord[fa : fa + fn], dtype=np.int64) + ta
        uv = np.asarray(m.mesh_texcoord, dtype=np.float32)[tidx.reshape(-1)]
    return v, f, n, uv


def _mat4(pos, mat9) -> np.ndarray:
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = np.asarray(mat9, dtype=np.float32).reshape(3, 3)
    T[:3, 3] = np.asarray(pos, dtype=np.float32)
    return T


def _r(x, nd=5) -> list[float]:
    return [round(float(v), nd) for v in np.asarray(x).ravel()]


class SceneWriter:
    """Captures MuJoCo's visual scene for a camera and writes chunks for the Blender worker (module docstring)."""

    def __init__(self, model, root: Path | str, maxgeom: int = 10000):
        self.m = model
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.opt = mujoco.MjvOption()  # mujoco.Renderer's default: geom groups 0-2, no sites, no decorations
        self.pert = mujoco.MjvPerturb()
        self.cam = mujoco.MjvCamera()
        self.scn = mujoco.MjvScene(model, maxgeom=maxgeom)  # mujoco.Renderer's default size
        self.mesh_files: dict[str, str] = {}
        self.tex_files: dict[int, str] = {}
        self.materials: dict[tuple, int] = {}
        self._new_meshes: dict[str, str] = {}
        self._new_textures: dict[str, str] = {}
        self._new_materials: dict[str, dict] = {}
        self.chunks = 0
        self.skipped: dict[int, int] = {}  # geom type -> drawn geoms not supported (skipped)

    # ---- capture -----------------------------------------------------------------------------------------------------
    def camera_id(self, camera: str | int) -> int:
        if isinstance(camera, int):
            return camera
        i = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, camera)
        if i < 0:
            raise ValueError(f"no camera {camera!r}")
        return int(i)

    def capture(self, data, camera: str | int) -> dict:
        """What mujoco.Renderer.update_scene(data, camera) would draw: objects, lights and the camera frustum."""
        m = self.m
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        self.cam.fixedcamid = self.camera_id(camera)
        mujoco.mjv_updateScene(m, data, self.opt, self.pert, self.cam, mujoco.mjtCatBit.mjCAT_ALL, self.scn)
        scn = self.scn
        objects, mats = [], []
        for i in range(scn.ngeom):
            g = scn.geoms[i]
            gt = int(g.type)
            if gt not in SUPPORTED:
                self.skipped[gt] = self.skipped.get(gt, 0) + 1
                continue
            if gt == int(G.mjGEOM_MESH):
                mk = f"m{int(g.dataid) // 2}"
                self._mesh(mk, lambda g=g: model_mesh(m, int(g.dataid) // 2))
            else:
                mk = f"p{gt}_" + "_".join(f"{float(v):.6g}" for v in g.size)
                self._mesh(mk, lambda g=g, gt=gt: primitive(gt, g.size))
            okey = f"{int(g.objtype)}:{int(g.objid)}:{gt}:{int(g.dataid)}"
            objects.append([okey, mk, self._material(g)])
            mats.append(_mat4(g.pos, g.mat))
        lights = []
        for i in range(scn.nlight):
            L = scn.lights[i]
            lights.append(
                {
                    "type": int(L.type),
                    "headlight": bool(L.headlight),
                    "pos": _r(L.pos),
                    "dir": _r(L.dir),
                    "diffuse": _r(L.diffuse),
                    "specular": _r(L.specular),
                    "ambient": _r(L.ambient),
                    "attenuation": _r(L.attenuation),
                    "cutoff": float(L.cutoff),
                    "exponent": float(L.exponent),
                    "castshadow": bool(L.castshadow),
                    "bulbradius": float(L.bulbradius),
                }
            )
        # the two eye cameras are offset by half the interpupillary distance each; a mono image (mjr_render without
        # stereo, as mujoco.Renderer draws) uses their average
        c = mujoco.mjv_averageCamera(scn.camera[0], scn.camera[1])
        camera = {
            "pos": _r(c.pos, 7),
            "forward": _r(c.forward, 7),
            "up": _r(c.up, 7),
            "frustum": {
                "center": float(c.frustum_center),
                "width": float(c.frustum_width),
                "bottom": float(c.frustum_bottom),
                "top": float(c.frustum_top),
                "near": float(c.frustum_near),
                "far": float(c.frustum_far),
            },
            "orthographic": bool(c.orthographic),
        }
        return {
            "objects": objects,
            "matrices": np.stack(mats) if mats else np.zeros((0, 4, 4), np.float32),
            "lights": lights,
            "camera": camera,
        }

    def _mesh(self, key: str, make) -> None:
        if key in self.mesh_files:
            return
        v, f, n, uv = make()
        name = f"mesh_{key}.npz"
        arrays = {
            "v": np.asarray(v, np.float32),
            "f": np.asarray(f, np.int32),
            "n": np.asarray(n, np.float32),
        }
        if uv is not None:
            arrays["uv"] = np.asarray(uv, np.float32)
        np.savez(self.root / name, **arrays)
        self.mesh_files[key] = name
        self._new_meshes[key] = name

    def _texture(self, texid: int) -> str | None:
        m = self.m
        if texid < 0 or int(m.tex_type[texid]) != int(mujoco.mjtTexture.mjTEXTURE_2D):
            return None
        key = str(texid)
        if texid not in self.tex_files:
            w, h, c = int(m.tex_width[texid]), int(m.tex_height[texid]), int(m.tex_nchannel[texid])
            a = int(m.tex_adr[texid])
            data = np.asarray(m.tex_data[a : a + w * h * c], dtype=np.uint8).reshape(h, w, c)
            name = f"tex_{texid}.npz"
            np.savez(self.root / name, data=data)
            self.tex_files[texid] = name
            self._new_textures[key] = name
        return key

    def _material(self, g) -> int:
        tex = self._texture(int(g.texid))
        sig = (
            tuple(round(float(v), 4) for v in g.rgba),
            round(float(g.emission), 4),
            round(float(g.specular), 4),
            round(float(g.shininess), 4),
            round(float(g.reflectance), 4),
            tex,
            tuple(round(float(v), 4) for v in g.texrepeat) if tex is not None else None,
            bool(g.texuniform) if tex is not None else None,
            bool(g.texcoord) if tex is not None else None,
        )
        i = self.materials.get(sig)
        if i is None:
            i = self.materials[sig] = len(self.materials)
            self._new_materials[str(i)] = {
                "rgba": list(sig[0]),
                "emission": sig[1],
                "specular": sig[2],
                "shininess": sig[3],
                "reflectance": sig[4],
                "texture": tex,
                "texrepeat": list(sig[6]) if sig[6] else [1.0, 1.0],
                "texuniform": bool(sig[7]),
                "texcoord": bool(sig[8]),
            }
        return i

    # ---- chunks ------------------------------------------------------------------------------------------------------
    def write_chunk(self, frames: list[tuple[dict, int, int, str]]) -> Path:
        """Write one chunk of frames, each (capture, width, height, output png path); returns the chunk's json."""
        i = self.chunks
        self.chunks += 1
        arrays, out = {}, []
        for k, (cap, w, h, png) in enumerate(frames):
            arrays[f"f{k}"] = np.asarray(cap["matrices"], np.float32)
            out.append(
                {
                    "objects": cap["objects"],
                    "matrices": f"f{k}",
                    "lights": cap["lights"],
                    "camera": cap["camera"],
                    "width": int(w),
                    "height": int(h),
                    "out": str(png),
                }
            )
        np.savez(self.root / f"chunk_{i}.npz", **arrays)
        header = {
            "format": FORMAT,
            "version": VERSION,
            "materials": self._new_materials,
            "meshes": self._new_meshes,
            "textures": self._new_textures,
            "frames": out,
            "arrays": f"chunk_{i}.npz",
        }
        self._new_materials, self._new_meshes, self._new_textures = {}, {}, {}
        path = self.root / f"chunk_{i}.json"
        path.write_text(json.dumps(header))
        return path
