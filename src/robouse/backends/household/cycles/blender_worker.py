"""Blender side of the household Cycles renderer: runs inside Blender's own Python (bpy, numpy), imports nothing else.

  blender -b --factory-startup -noaudio --python-exit-code 1 --python blender_worker.py -- \
      --settings SETTINGS.json [--serve | --chunks CHUNK.json ...]

SETTINGS.json: {"settings": cycles.SETTINGS, "lights": cycles.LIGHT_MAPPING, "device": "cpu" | "gpu", "threads": N,
"blender": the required release}. `--serve` reads one JSON request per stdin line ({"chunk": path} or {"quit": true})
and answers each on stdout with a line `@@CYCLES@@ <json>` ({"ok": true, "outputs": [...], "seconds": s} or {"ok":
false, "error": ...}); everything else Blender prints is noise to the host. `--chunks` renders the given chunks in
order and exits (replays). Chunk format: scene.py. The scene is built incrementally: meshes, textures and materials
the chunk adds, one object per MuJoCo geom key (hidden when a frame does not draw it), lights per frame, the camera
per frame.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix

TAG = "@@CYCLES@@"
LIGHT_SPOT, LIGHT_DIRECTIONAL, LIGHT_POINT = 0, 1, 2


def say(obj: dict) -> None:
    sys.stdout.write(TAG + " " + json.dumps(obj) + "\n")
    sys.stdout.flush()


def srgb_to_linear(c: float) -> float:
    c = min(max(float(c), 0.0), 1.0)
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


class Worker:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        s = cfg["settings"]
        self.ref_d = float(cfg["lights"]["reference_distance_m"])
        self.sun_angle = math.radians(float(cfg["lights"]["sun_angle_deg"]))
        want = cfg.get("blender")
        have = ".".join(str(v) for v in bpy.app.version)
        if want and have != want:
            raise RuntimeError(f"Blender {want} required, this is {have}")
        bpy.ops.wm.read_factory_settings(use_empty=True)
        sc = self.scene = bpy.context.scene
        sc.render.engine = "CYCLES"
        cy = sc.cycles
        cy.samples = int(s["samples"])
        cy.use_adaptive_sampling = bool(s["adaptive_sampling"])
        cy.adaptive_threshold = float(s["adaptive_threshold"])
        cy.use_denoising = s["denoiser"] is not None
        if cy.use_denoising:
            cy.denoiser = s["denoiser"]
            cy.denoising_input_passes = s["denoising_input_passes"]
            cy.denoising_prefilter = "ACCURATE"
            cy.denoising_use_gpu = False  # the same denoiser on every device
        cy.seed = int(s["seed"])
        cy.use_animated_seed = False
        cy.max_bounces = int(s["max_bounces"])
        cy.diffuse_bounces = int(s["diffuse_bounces"])
        cy.glossy_bounces = int(s["glossy_bounces"])
        cy.transmission_bounces = int(s["transmission_bounces"])
        cy.transparent_max_bounces = int(s["transparent_max_bounces"])
        cy.caustics_reflective = cy.caustics_refractive = bool(s["caustics"])
        cy.pixel_filter_type = s["pixel_filter"]
        cy.filter_width = float(s["filter_width_px"])
        sc.render.use_persistent_data = True
        sc.render.resolution_percentage = 100
        sc.render.pixel_aspect_x = sc.render.pixel_aspect_y = 1.0
        sc.render.film_transparent = False
        sc.render.use_compositing = False
        sc.render.use_sequencer = False
        sc.render.threads_mode = "FIXED"
        sc.render.threads = max(1, int(cfg.get("threads") or 1))
        sc.view_settings.view_transform = s["view_transform"]
        sc.view_settings.look = s["look"]
        sc.view_settings.exposure = float(s["exposure"])
        sc.view_settings.gamma = float(s["gamma"])
        sc.display_settings.display_device = "sRGB"
        img = sc.render.image_settings
        img.file_format = "PNG"
        img.color_mode = s["png"]["color_mode"]
        img.color_depth = str(s["png"]["color_depth"])
        img.compression = 15
        self.device = self._device(cfg.get("device", "cpu"))
        world = bpy.data.worlds.new("world")
        world.use_nodes = True
        world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
        world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0
        sc.world = world
        cam_data = bpy.data.cameras.new("camera")
        cam_data.sensor_fit = "VERTICAL"
        self.camera = bpy.data.objects.new("camera", cam_data)
        sc.collection.objects.link(self.camera)
        sc.camera = self.camera
        self.meshes: dict[str, bpy.types.Mesh] = {}
        self.textures: dict[str, bpy.types.Image] = {}
        self.materials: dict[str, bpy.types.Material] = {}
        self.objects: dict[str, bpy.types.Object] = {}
        self.visible: set[str] = set()
        self.lights: list[bpy.types.Object] = []
        self.placeholder = bpy.data.materials.new("placeholder")

    def _device(self, dev: str) -> str:
        sc = self.scene
        if dev != "gpu":
            sc.cycles.device = "CPU"
            return "cpu"
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for kind in ("OPTIX", "CUDA"):
            try:
                prefs.compute_device_type = kind
            except TypeError:
                continue
            prefs.get_devices()
            gpus = [d for d in prefs.devices if d.type == kind]
            if gpus:
                for d in prefs.devices:
                    d.use = d.type == kind
                sc.cycles.device = "GPU"
                return f"gpu:{kind.lower()}:" + ",".join(d.name for d in gpus)
        raise RuntimeError("no OptiX or CUDA device for Cycles")

    # ---- definitions -------------------------------------------------------------------------------------------------
    def add_mesh(self, key: str, path: str) -> None:
        a = np.load(path)
        v, f, n = a["v"], a["f"], a["n"]
        me = bpy.data.meshes.new(key)
        me.vertices.add(len(v))
        me.vertices.foreach_set("co", v.astype(np.float32).ravel())
        nl = 3 * len(f)
        me.loops.add(nl)
        me.loops.foreach_set("vertex_index", f.astype(np.int32).ravel())
        me.polygons.add(len(f))
        me.polygons.foreach_set("loop_start", np.arange(0, nl, 3, dtype=np.int32))
        me.polygons.foreach_set("use_smooth", np.ones(len(f), dtype=bool))
        if "uv" in a.files:
            uv = me.uv_layers.new(name="UVMap")
            uv.data.foreach_set("uv", a["uv"].astype(np.float32).ravel())
        me.update(calc_edges=True)
        if len(f):
            nn = n.astype(np.float64)
            nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-12)
            me.normals_split_custom_set([tuple(x) for x in nn])
        me.materials.append(self.placeholder)
        self.meshes[key] = me

    def add_texture(self, key: str, path: str) -> None:
        data = np.load(path)["data"]
        h, w, c = data.shape
        img = bpy.data.images.new(f"tex{key}", width=w, height=h, alpha=c == 4)
        img.colorspace_settings.name = "sRGB"  # MuJoCo texels are display values, as its colours; set before the
        # pixels: changing a generated image's colour space regenerates (blanks) it
        px = np.ones((h, w, 4), dtype=np.float32)
        px[..., : min(c, 3)] = data[..., : min(c, 3)].astype(np.float32) / 255.0
        if c == 1:
            px[..., 1] = px[..., 2] = px[..., 0]
        if c == 4:
            px[..., 3] = data[..., 3] / 255.0
        img.pixels.foreach_set(px.ravel())  # rows from the bottom, as MuJoCo's texture data
        self.textures[key] = img

    def add_material(self, key: str, d: dict) -> None:
        mat = bpy.data.materials.new(f"mat{key}")
        mat.use_nodes = True
        nt = mat.node_tree
        bsdf = nt.nodes["Principled BSDF"]
        rgba = d["rgba"]
        base = (*[srgb_to_linear(c) for c in rgba[:3]], 1.0)
        bsdf.inputs["Base Color"].default_value = base
        bsdf.inputs["Alpha"].default_value = float(rgba[3])
        shin = max(float(d["shininess"]), 0.0)
        bsdf.inputs["Roughness"].default_value = (2.0 / (128.0 * shin + 2.0)) ** 0.25
        bsdf.inputs["Specular IOR Level"].default_value = min(max(float(d["specular"]), 0.0), 1.0)
        bsdf.inputs["Metallic"].default_value = 0.0
        refl = float(d["reflectance"])
        if refl > 0:
            bsdf.inputs["Coat Weight"].default_value = min(refl, 1.0)
            bsdf.inputs["Coat Roughness"].default_value = 0.03
        em = float(d["emission"])
        if em > 0:
            bsdf.inputs["Emission Color"].default_value = base
            bsdf.inputs["Emission Strength"].default_value = em
        tex = d.get("texture")
        if tex is not None and tex in self.textures:
            ti = nt.nodes.new("ShaderNodeTexImage")
            ti.image = self.textures[tex]
            ti.interpolation = "Linear"
            ti.extension = "REPEAT"
            coord = nt.nodes.new("ShaderNodeTexCoord")
            mapping = nt.nodes.new("ShaderNodeMapping")
            rep = d.get("texrepeat") or [1.0, 1.0]
            mapping.inputs["Scale"].default_value = (float(rep[0]), float(rep[1]), 1.0)
            nt.links.new(coord.outputs["UV" if d.get("texcoord") else "Object"], mapping.inputs["Vector"])
            nt.links.new(mapping.outputs["Vector"], ti.inputs["Vector"])
            mix = nt.nodes.new("ShaderNodeMix")
            mix.data_type = "RGBA"
            mix.blend_type = "MULTIPLY"
            mix.inputs["Factor"].default_value = 1.0
            mix.inputs[6].default_value = base  # A
            nt.links.new(ti.outputs["Color"], mix.inputs[7])  # B
            nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])
            if em > 0:
                nt.links.new(mix.outputs[2], bsdf.inputs["Emission Color"])
        self.materials[key] = mat

    def object(self, okey: str, mkey: str) -> bpy.types.Object:
        ob = self.objects.get(okey)
        if ob is None:
            ob = bpy.data.objects.new(okey, self.meshes[mkey])
            ob.material_slots[0].link = "OBJECT"
            self.scene.collection.objects.link(ob)
            self.objects[okey] = ob
        return ob

    # ---- frames ------------------------------------------------------------------------------------------------------
    def set_lights(self, lights: list[dict]) -> None:
        while len(self.lights) < len(lights):
            ld = bpy.data.lights.new(f"light{len(self.lights)}", "POINT")
            ob = bpy.data.objects.new(ld.name, ld)
            self.scene.collection.objects.link(ob)
            self.lights.append(ob)
        for i, ob in enumerate(self.lights):
            if i >= len(lights):
                ob.hide_render = True
                continue
            L = lights[i]
            if L["type"] not in (LIGHT_SPOT, LIGHT_DIRECTIONAL) and not L["headlight"]:
                ob.hide_render = True  # MuJoCo 4's classic renderer draws no point or image light
                continue
            ob.hide_render = False
            dif = np.asarray(L["diffuse"], float)
            mean = float(dif.mean())
            colour = tuple(dif / mean) if mean > 0 else (1.0, 1.0, 1.0)
            kind = "SUN" if L["type"] == LIGHT_DIRECTIONAL or L["headlight"] else "SPOT"
            if ob.data.type != kind:
                ob.data.type = kind
            ld = ob.data
            ld.color = colour
            ld.use_shadow = bool(L["castshadow"]) and not L["headlight"]
            spec = float(np.mean(L["specular"]))
            ld.specular_factor = min(1.0, spec / mean) if mean > 0 else 0.0
            if kind == "SUN":
                ld.energy = math.pi * mean
                ld.angle = self.sun_angle
            else:
                ld.energy = 4.0 * math.pi**2 * mean * self.ref_d**2
                ld.shadow_soft_size = max(float(L.get("bulbradius", 0.02)), 0.0)
            if kind == "SPOT":
                ld.spot_size = min(math.radians(2.0 * float(L["cutoff"])), math.pi)
                ld.spot_blend = min(max(1.0 - float(L["exponent"]) / 128.0, 0.0), 1.0)
            d = np.asarray(L["dir"], float)
            d /= max(np.linalg.norm(d), 1e-12)
            z = -d  # a Blender light shines along its local -Z
            x = np.cross((0.0, 0.0, 1.0), z) if abs(z[2]) < 0.999 else np.array([1.0, 0.0, 0.0])
            x /= np.linalg.norm(x)
            y = np.cross(z, x)
            M = np.eye(4)
            M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, y, z, L["pos"]
            ob.matrix_world = Matrix(M.tolist())

    def set_camera(self, c: dict, width: int, height: int) -> None:
        sc = self.scene
        sc.render.resolution_x, sc.render.resolution_y = int(width), int(height)
        fr = c["frustum"]
        cd = self.camera.data
        if c.get("orthographic"):
            raise RuntimeError("orthographic cameras are not supported")
        near = float(fr["near"])
        half = (float(fr["top"]) - float(fr["bottom"])) / 2.0
        cd.type = "PERSP"
        cd.sensor_fit = "VERTICAL"
        cd.angle_y = 2.0 * math.atan(half / near)
        cd.shift_y = ((float(fr["top"]) + float(fr["bottom"])) / 2.0) / (2.0 * half)
        cd.shift_x = float(fr["center"]) / (2.0 * half)
        cd.clip_start = near
        cd.clip_end = float(fr["far"])
        f = np.asarray(c["forward"], float)
        u = np.asarray(c["up"], float)
        r = np.cross(f, u)
        M = np.eye(4)
        M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = r, u, -f, c["pos"]
        self.camera.matrix_world = Matrix(M.tolist())

    def render_chunk(self, path: str) -> list[str]:
        root = os.path.dirname(path)
        with open(path) as fh:
            ch = json.load(fh)
        for k, name in ch["textures"].items():
            self.add_texture(k, os.path.join(root, name))
        for k, name in ch["meshes"].items():
            self.add_mesh(k, os.path.join(root, name))
        for k, d in ch["materials"].items():
            self.add_material(k, d)
        arrays = np.load(os.path.join(root, ch["arrays"]))
        outs = []
        for fr in ch["frames"]:
            mats = arrays[fr["matrices"]]
            now = set()
            for (okey, mkey, mid), T in zip(fr["objects"], mats, strict=True):
                ob = self.object(okey, mkey)
                ob.matrix_world = Matrix(T.astype(float).tolist())
                mat = self.materials[str(mid)]
                if ob.material_slots[0].material is not mat:
                    ob.material_slots[0].material = mat
                now.add(okey)
            for okey in self.visible - now:
                self.objects[okey].hide_render = True
            for okey in now - self.visible:
                self.objects[okey].hide_render = False
            self.visible = now
            self.set_lights(fr["lights"])
            self.set_camera(fr["camera"], fr["width"], fr["height"])
            out = fr["out"]
            part = out + ".partial.png"
            self.scene.render.filepath = part
            bpy.ops.render.render(write_still=True)
            os.replace(part, out)
            outs.append(out)
        return outs


def main(argv: list[str]) -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", required=True)
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--chunks", nargs="*", default=[])
    a = ap.parse_args(argv)
    with open(a.settings) as fh:
        cfg = json.load(fh)
    try:
        w = Worker(cfg)
    except Exception as e:  # noqa: BLE001 - reported to the host
        say({"ready": False, "error": f"{type(e).__name__}: {e}"})
        return 2
    say({"ready": True, "blender": bpy.app.version_string, "device": w.device, "threads": w.scene.render.threads})
    if not a.serve:
        for c in a.chunks:
            t0 = time.time()
            outs = w.render_chunk(c)
            say({"ok": True, "chunk": c, "outputs": len(outs), "seconds": round(time.time() - t0, 3)})
        return 0
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        if req.get("quit"):
            break
        t0 = time.time()
        try:
            outs = w.render_chunk(req["chunk"])
            say({"ok": True, "outputs": outs, "seconds": round(time.time() - t0, 4)})
        except Exception as e:  # noqa: BLE001 - reported to the host, which decides
            import traceback

            say({"ok": False, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-2000:]})
    return 0


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    sys.exit(main(args))
