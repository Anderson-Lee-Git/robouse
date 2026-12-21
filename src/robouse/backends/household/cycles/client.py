"""`CyclesRenderer`: the backend side of the household Cycles renderer (package docstring).

    r = CyclesRenderer(model, workdir)          # starts Blender lazily, on the first render
    img = r.render(data, "camera_1", 640, 480)  # uint8 (480, 640, 3), top row first, as mujoco.Renderer.render()
    r.close()

One Blender process per renderer serves every camera; the scene is built once and only transforms, lights and the
camera change between frames. A failure raises `CyclesError` with Blender's last output for the researcher; the
backend turns it into a neutral infrastructure error before anything reaches the policy.
"""

from __future__ import annotations

import collections
import json
import shutil
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

from . import BLENDER_VERSION, LIGHT_MAPPING, SETTINGS, blender_executable, device, threads
from .scene import SceneWriter

WORKER = Path(__file__).with_name("blender_worker.py")
TAG = "@@CYCLES@@"
START_TIMEOUT_S = 300.0
RENDER_TIMEOUT_S = 1800.0


class CyclesError(RuntimeError):
    pass


def settings_file(path: Path, dev: str, n_threads: int) -> Path:
    path.write_text(
        json.dumps(
            {
                "settings": SETTINGS,
                "lights": LIGHT_MAPPING,
                "device": dev,
                "threads": n_threads,
                "blender": BLENDER_VERSION,
            }
        )
    )
    return path


def blender_command(blender: Path, settings: Path, *args: str) -> list[str]:
    return [
        str(blender),
        "-b",
        "--factory-startup",
        "-noaudio",
        "--python-exit-code",
        "1",
        "--python",
        str(WORKER),
        "--",
        "--settings",
        str(settings),
        *args,
    ]


class CyclesRenderer:
    def __init__(self, model, workdir: Path | str, dev: str | None = None, n_threads: int | None = None):
        self.model = model
        self.workdir = Path(workdir).resolve()
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.writer = SceneWriter(model, self.workdir / "scene")
        self.device = dev or device()
        self.threads = n_threads or threads()
        self.proc: subprocess.Popen | None = None
        self.info: dict = {}
        self._tail: collections.deque[str] = collections.deque(maxlen=60)
        self._replies: collections.deque[dict] = collections.deque()
        self._cv = threading.Condition()
        self._frames = 0
        self.timing = {"frames": 0, "render_s": 0.0, "capture_s": 0.0, "start_s": 0.0}

    # ---- process -----------------------------------------------------------------------------------------------------
    def _start(self) -> None:
        t0 = time.time()
        cfg = settings_file(self.workdir / "settings.json", self.device, self.threads)
        self.proc = subprocess.Popen(
            blender_command(blender_executable(), cfg, "--serve"),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            cwd=self.workdir,
        )
        threading.Thread(target=self._read, daemon=True).start()
        ready = self._reply(START_TIMEOUT_S)
        if not ready.get("ready"):
            raise CyclesError(f"Blender did not start: {ready.get('error')}\n" + self.tail())
        self.info = ready
        self.timing["start_s"] = round(time.time() - t0, 3)

    def _read(self) -> None:
        assert self.proc is not None and self.proc.stdout is not None
        for line in self.proc.stdout:
            if line.startswith(TAG):
                try:
                    msg = json.loads(line[len(TAG) :])
                except ValueError:
                    msg = {"ok": False, "error": "unreadable reply"}
                with self._cv:
                    self._replies.append(msg)
                    self._cv.notify_all()
            else:
                self._tail.append(line.rstrip())
        with self._cv:
            self._replies.append({"ok": False, "ready": False, "error": "Blender exited"})
            self._cv.notify_all()

    def _reply(self, timeout: float) -> dict:
        deadline = time.time() + timeout
        with self._cv:
            while not self._replies:
                left = deadline - time.time()
                if left <= 0:
                    raise CyclesError(f"Blender did not answer within {timeout:.0f} s\n" + self.tail())
                self._cv.wait(left)
            return self._replies.popleft()

    def tail(self) -> str:
        return "\n".join(self._tail)

    # ---- rendering ---------------------------------------------------------------------------------------------------
    def render(self, data, camera: str | int, width: int, height: int) -> np.ndarray:
        """The camera's view of `data` (uint8 height x width x 3, top row first)."""
        from PIL import Image

        if self.proc is None:
            self._start()
        t0 = time.time()
        cap = self.writer.capture(data, camera)
        self._frames += 1
        png = self.workdir / f"frame_{self._frames}.png"
        chunk = self.writer.write_chunk([(cap, width, height, str(png))])
        t1 = time.time()
        assert self.proc is not None and self.proc.stdin is not None
        try:
            self.proc.stdin.write(json.dumps({"chunk": str(chunk)}) + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError) as e:
            raise CyclesError(f"Blender is gone: {e}\n" + self.tail()) from None
        r = self._reply(RENDER_TIMEOUT_S)
        if not r.get("ok"):
            raise CyclesError(f"Cycles render failed: {r.get('error')}\n{r.get('trace', '')}\n" + self.tail())
        img = np.asarray(Image.open(png).convert("RGB"), dtype=np.uint8)
        for p in (png, chunk, chunk.with_suffix(".npz")):
            p.unlink(missing_ok=True)
        self.timing["frames"] += 1
        self.timing["capture_s"] += t1 - t0
        self.timing["render_s"] += time.time() - t1
        if img.shape[:2] != (height, width):
            raise CyclesError(f"Cycles rendered {img.shape[1]}x{img.shape[0]}, not {width}x{height}")
        return img

    def summary(self) -> dict:
        n = max(self.timing["frames"], 1)
        return {
            **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in self.timing.items()},
            "mean_render_s": round(self.timing["render_s"] / n, 3),
            "device": self.info.get("device", self.device),
            "threads": self.info.get("threads", self.threads),
            "blender": self.info.get("blender"),
            **({"skipped_geom_types": dict(self.writer.skipped)} if self.writer.skipped else {}),
        }

    def close(self, remove: bool = True) -> None:
        p, self.proc = self.proc, None
        if p is not None:
            try:
                if p.stdin:
                    p.stdin.write(json.dumps({"quit": True}) + "\n")
                    p.stdin.flush()
                p.wait(timeout=30)
            except Exception:  # noqa: BLE001
                p.kill()
        if remove:
            shutil.rmtree(self.workdir, ignore_errors=True)
