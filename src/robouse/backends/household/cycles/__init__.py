"""Blender Cycles rendering of household camera views: an opt-in alternative to MuJoCo's OSMesa renderer.

Off by default. With it off (no `renderer` in the task spec and ROBOUSE_HOUSEHOLD_RENDERER unset or `osmesa`) the
household backend renders exactly as before, through `mujoco.Renderer`; nothing in this package is imported.

On (`renderer: cycles` in the spec, or ROBOUSE_HOUSEHOLD_RENDERER=cycles), every image the backend renders (the
policy's `camera_1` and `camera_2` views and the episode video) comes from Cycles instead:

  scene.py          MuJoCo -> scene description. Each render takes MuJoCo's own visual scene (`mjv_updateScene` with
                    the default `MjvOption`, exactly what `mujoco.Renderer` draws: the same geom groups, geoms,
                    poses, colours and lights) plus the camera's frustum, and writes the parts Blender has not seen
                    yet (meshes, textures, materials) and the frame (geom transforms, lights, camera) to files.
  blender_worker.py runs inside Blender (`blender -b --python blender_worker.py -- ...`), builds the scene once and
                    renders frames: as a server for the backend (stdin/stdout) or in batch for replays.
  client.py         `CyclesRenderer`: the backend side; starts and talks to the Blender process.

Cameras keep MuJoCo's intrinsics and extrinsics: the vertical field of view, the near clipping distance (1 cm) and
the far plane come from the same frustum MuJoCo renders with, the pose from the same camera frame, and the image
size is the backend's (640x480). Projection matrices given to the policy are unchanged.

The Cycles settings below are a versioned rendering condition (`CYCLES_VERSION`): changing any of them, or the
Blender release, is a new version. The device (CPU or GPU) is recorded with each episode but is not part of the
condition: it changes render time, not the condition's version. Lights are mapped from MuJoCo's fixed-function lights by `LIGHT_MAPPING`; MuJoCo's
ambient term has no counterpart (Cycles' global illumination replaces it). Not supported: packages whose physics
extensions draw into the renderer (`before_render`, e.g. a liquid surface), height fields, skins and flexes; the
backend refuses them before the episode starts.

Settings (environment; researcher-only, never passed to agents):
  ROBOUSE_HOUSEHOLD_RENDERER        `cycles` turns it on (spec `renderer` takes precedence); unset/`osmesa`: off
  ROBOUSE_HOUSEHOLD_BLENDER         the Blender executable (required when on)
  ROBOUSE_HOUSEHOLD_CYCLES_DEVICE   `cpu` (default) or `gpu` (OptiX, else CUDA)
  ROBOUSE_HOUSEHOLD_CYCLES_THREADS  CPU render threads (default: the CPUs this process may use)
  ROBOUSE_HOUSEHOLD_CYCLES_WORKDIR  scratch folder for the scene files (default: `cycles-work/` in the episode's run
                                    folder, else a temporary folder); removed when the episode closes
"""

from __future__ import annotations

import os
from pathlib import Path

CYCLES_VERSION = "1.0.0"  # the rendering condition: Blender release, SETTINGS, LIGHT_MAPPING, MATERIAL_MAPPING
BLENDER_VERSION = "4.5.18"  # LTS; the worker refuses any other release
RENDERERS = ("osmesa", "cycles")

SETTINGS: dict = {
    "samples": 64,
    "adaptive_sampling": True,
    "adaptive_threshold": 0.01,
    "denoiser": "OPENIMAGEDENOISE",
    "denoising_input_passes": "RGB_ALBEDO_NORMAL",
    "seed": 0,
    "max_bounces": 8,
    "diffuse_bounces": 3,
    "glossy_bounces": 3,
    "transmission_bounces": 8,
    "transparent_max_bounces": 16,
    "caustics": False,
    "pixel_filter": "BLACKMAN_HARRIS",
    "filter_width_px": 1.5,
    "view_transform": "Standard",
    "look": "None",
    "exposure": 0.0,
    "gamma": 1.0,
    "png": {"color_depth": 8, "color_mode": "RGB"},
}

# MuJoCo's lights are fixed-function (Phong, no units, no fall-off unless `attenuation` says so); Cycles' are physical.
# A light of diffuse d is mapped so that a white Lambertian surface facing it reflects radiance d (scene-linear), as
# MuJoCo's diffuse term would, at `reference_distance_m` for lights with a position (spot and point fall off with the
# inverse square in Cycles, never in MuJoCo with attenuation [1, 0, 0]).
LIGHT_MAPPING: dict = {
    "directional": "SUN, strength = pi * mean(diffuse) W/m^2, colour = diffuse / mean(diffuse)",
    "spot": "SPOT, power = 4 pi^2 * mean(diffuse) * reference_distance^2 W, spot size = 2 * cutoff, blend from exponent",
    "point": "not drawn, as MuJoCo 4's classic renderer draws no point or image light",
    "headlight": "SUN along the camera's view direction, no shadow (MuJoCo's headlight casts none)",
    "specular": "light specular factor = min(1, mean(specular) / mean(diffuse))",
    "shadows": "castshadow",
    "reference_distance_m": 1.5,
    "sun_angle_deg": 0.5,
    "ambient": "not mapped: global illumination replaces MuJoCo's ambient term",
}
MATERIAL_MAPPING: dict = {
    "colour": "MuJoCo rgba (and texture texels) are display (sRGB) values: linearized for the Principled BSDF",
    "alpha": "rgba alpha",
    "roughness": "(2 / (128 * shininess + 2)) ** 0.25 (Blinn-Phong exponent to GGX)",
    "specular_ior_level": "specular",
    "coat": "reflectance (coat roughness 0.03)",
    "emission": "base colour, strength = emission",
    "textures": "RGB-role 2D textures, mesh texture coordinates scaled by texrepeat; geoms without texture "
    "coordinates use object coordinates; cube and skybox textures are not drawn",
}


def renderer_name(spec_value) -> str:
    """The renderer of an episode: the spec's `renderer` (a name or {"name": ...}), else ROBOUSE_HOUSEHOLD_RENDERER,
    else `osmesa`. Raises ValueError for an unknown name."""
    from robouse import config

    v = spec_value.get("name") if isinstance(spec_value, dict) else spec_value
    name = str(v or config.env("ROBOUSE_HOUSEHOLD_RENDERER") or "osmesa").strip().lower()
    if name not in RENDERERS:
        raise ValueError(f"renderer must be one of {', '.join(RENDERERS)}, not {name!r}")
    return name


def blender_executable() -> Path:
    from robouse import config

    v = config.env("ROBOUSE_HOUSEHOLD_BLENDER").strip()
    if not v:
        raise RuntimeError("Cycles rendering needs ROBOUSE_HOUSEHOLD_BLENDER (the Blender executable)")
    p = Path(v).expanduser()
    if not p.is_file() or not os.access(p, os.X_OK):
        raise RuntimeError(f"ROBOUSE_HOUSEHOLD_BLENDER is not an executable file: {p}")
    return p


def device() -> str:
    from robouse import config

    d = (config.env("ROBOUSE_HOUSEHOLD_CYCLES_DEVICE") or "cpu").strip().lower()
    if d not in ("cpu", "gpu"):
        raise ValueError(f"ROBOUSE_HOUSEHOLD_CYCLES_DEVICE must be cpu or gpu, not {d!r}")
    return d


def threads() -> int:
    from robouse import config

    v = config.env("ROBOUSE_HOUSEHOLD_CYCLES_THREADS").strip()
    if v:
        n = int(v)
        if n < 1:
            raise ValueError("ROBOUSE_HOUSEHOLD_CYCLES_THREADS must be at least 1")
        return n
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:  # pragma: no cover - not Linux
        return max(1, os.cpu_count() or 1)


def condition() -> dict:
    """The rendering condition of a Cycles episode (session summary `render.cycles`; the launcher's protocol record
    carries its name and version). The device is not part of it: the session summary records it beside it."""
    return {
        "renderer": "cycles",
        "version": CYCLES_VERSION,
        "blender": BLENDER_VERSION,
        "settings": dict(SETTINGS),
        "lights": dict(LIGHT_MAPPING),
        "materials": dict(MATERIAL_MAPPING),
    }
