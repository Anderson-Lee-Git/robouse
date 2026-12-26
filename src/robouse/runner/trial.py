"""Run trials: task x harness x model -> a BenchFlow trial directory (what the BenchFlow viewer reads).

<job>/<task>__<harness>__<id>/     (<id>: 6 random hex characters)
  config.json                 task, harness, model, seed, timeouts, and the files the agent's workspace held at start
  result.json                 result (reward, timing, agent info, exception)
  agent/stdout.jsonl          raw harness output (stream-json / codex --json / text)
  agent/stderr.txt
  agent/trajectory.json       ATIF trajectory converted from the raw output (see atif.py)
  agent/mini_traj.json        mini-swe-agent's own trajectory (mini-swe-agent only)
  episode/                    trusted episode server output (result.json, trace.jsonl, frames.jsonl)
  verifier/reward.txt         0 or 1, written by the task's verifier/test.sh
  verifier/test-stdout.txt
  artifacts/recording.mp4     episode video
  artifacts/recording_index.json   video time for each trajectory step
"""

from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .. import harnesses
from ..core.protocol import RUNNER_PREFIX, verify_result
from ..harnesses import interface as iface
from ..lib.text import clip
from ..tasks import Task
from . import sandbox
from .cost import trial_cost

AGENT_CLI = Path(__file__).resolve().parents[1] / "agent_cli.py"
MCP_SERVER = Path(__file__).resolve().parents[1] / "mcp_server.py"
SRC = Path(__file__).resolve().parents[2]  # the folder holding the robouse package


def provenance() -> dict:
    """What produced this trial: Robo Use version and git revision, Python, key simulator package versions."""
    import importlib.metadata as md
    import platform

    from .. import __version__

    out: dict[str, Any] = {"robouse": __version__, "python": platform.python_version(), "platform": platform.platform()}
    try:
        root = SRC.parent
        rev = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5)
        dirty = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if rev.returncode == 0:
            out["git_commit"] = rev.stdout.strip()
            out["git_dirty"] = bool(dirty.stdout.strip())
    except Exception:  # noqa: BLE001
        pass
    for pkg in ("mujoco", "numpy", "metaworld", "robosuite", "gymnasium-robotics"):
        try:
            out[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            pass
    return out


def _variant(task: Task, split: str | None, extra: str, learnings: str | None) -> Task:
    """The same task with a placement split, an extra instruction or prior learnings appended (recorded in config.json)."""
    import copy

    meta = copy.deepcopy(task.meta)
    body = task.body
    if split:
        meta.setdefault("robouse", {})["placement"] = {**(meta["robouse"].get("placement") or {}), "split": split}
    if learnings:
        body += "\n\n## Notes from earlier attempts\n\n" + Path(learnings).read_text().strip() + "\n"
    if extra:
        body += "\n\n" + extra.strip() + "\n"
    return Task(task.path, meta, body)


def now() -> str:
    return datetime.now(UTC).isoformat()


def _workspace_files(ws: Path, limit: int = 500) -> list[str]:
    """What a workspace holds, relative to it, folders with a trailing slash (the `robo` client in .robouse/bin, the
    socket path, harness files, observations/ and the images a task starts with), at most `limit` entries."""
    files = sorted(str(p.relative_to(ws)) + ("/" if p.is_dir() else "") for p in ws.rglob("*"))
    return files[:limit] + ([f"... {len(files) - limit} more"] if len(files) > limit else [])


def _make_workspace(task: Task) -> Path:
    ws = Path(tempfile.mkdtemp(prefix=f"robouse-ws-{task.id[:24]}-"))
    (ws / ".robouse" / "bin").mkdir(parents=True)
    shim = ws / ".robouse" / "bin" / "robo"
    shim.write_text("#!/usr/bin/env python3\n" + AGENT_CLI.read_text())
    shim.chmod(0o755)
    # `robo mcp` (the MCP front end) and the client module it builds requests with, next to the shim
    (ws / ".robouse" / "bin" / "robo_mcp.py").write_text(MCP_SERVER.read_text())
    (ws / ".robouse" / "bin" / "robo_cli.py").write_text(AGENT_CLI.read_text())
    (ws / "observations").mkdir()
    return ws


def _wait_ready(p: Path, proc: subprocess.Popen, timeout: float = 120, log: Path | None = None) -> None:
    t = time.time() + timeout
    while time.time() < t:
        if p.exists():
            return
        if proc.poll() is not None:
            last = ""
            if (
                log is not None and log.exists()
            ):  # the server's last line usually names the cause (e.g. a missing simulator)
                from ..core.gl import explain

                content = log.read_text(errors="replace")
                lines = [l for l in content.splitlines() if l.strip()]
                last = f": {clip(lines[-1], 1000)}" if lines else ""
                if rendering_error := explain(content):
                    last = f": {rendering_error}"
            raise RuntimeError(f"episode server exited early ({proc.returncode}){last}")
        time.sleep(0.2)
    raise TimeoutError("episode server did not start")


def _verdict(path: Path, key: str) -> tuple[dict, bool]:
    """The episode server's result.json and whether it carries the server's signature (the agent cannot forge it)."""
    try:
        episode = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}, False
    return episode, verify_result(episode, key)


def _verify(task: Task, episode: dict, tdir: Path) -> float:
    """The task's verifier/test.sh turns the verdict into reward.txt. It reads a private copy of the checked verdict
    (outside the trial folder), and a reward that contradicts the verdict is not taken."""
    with tempfile.TemporaryDirectory(prefix="robouse-verdict-") as private:
        (Path(private) / "result.json").write_text(json.dumps(episode))
        vt = subprocess.run(
            ["bash", str(task.verifier_script)],
            capture_output=True,
            text=True,
            env={
                **without_provider_keys(os.environ),
                "ROBOUSE_EPISODE_DIR": private,
                "ROBOUSE_VERIFIER_DIR": str(tdir / "verifier"),
            },
            check=False,
        )
    (tdir / "verifier" / "test-stdout.txt").write_text(vt.stdout + vt.stderr)
    rf = tdir / "verifier" / "reward.txt"
    reward = float(rf.read_text().strip()) if rf.exists() and rf.read_text().strip() else 0.0
    if reward > 0 and not episode.get("success"):
        (tdir / "verifier" / "test-stdout.txt").write_text(
            vt.stdout + vt.stderr + "\nreward ignored: the episode server's verdict is not a success\n"
        )
        return 0.0
    return reward


# harnesses that drive a language model (the others run scripted code or a VLA policy)
LLM_HARNESSES = (
    "claude-code",
    "codex",
    "gemini-cli",
    "antigravity-cli",
    "mini-swe-agent",
    "dimcode",
    "kinex",
    "show-harness",
    "aspire",
    "aspire-codex",
    "program",
    "program-codex",
)
# harnesses that may also drive a self-hosted model named without a provider prefix (no gateway; images always sent)
SELF_HOSTED_HARNESSES = ("show-harness",)


def image_input_plan(harness: str, model: str) -> dict:
    """The canonical harness and model of a trial, and whether its model gets image input (`image_input`), with the
    reason. Every task is open to every harness and model; this only records what the model could see.

    No image input when the harness never passes images to its model (mini-swe-agent), the model registry lists the
    model as text-only or does not describe it (harnesses/models.py), or ROBOUSE_AGENT_IMAGES=0 turns images off for
    the run. The trial's model gateway then replaces every image part before it reaches the provider. The task itself
    is unchanged: the agent's workspace still holds the camera images as files (code may read their pixels), and a
    vision task never falls back to the object state it hides. Harnesses without a language model record None, and
    jev records False: its client sends TypeSafe's Jev the text state only.

    Refused (ValueError): a legacy -glm harness name or a baseten/ model (recorded trials only), show-harness
    through the gateway with a model the registry does not list as reading images (its policy is the model's reading
    of the camera images, which the gateway would remove), and gemini-cli with a model that is not a Gemini API model
    (it does not use the gateway).

    A plugin harness that names a built-in harness as its `robouse_base` (harnesses.base_of) is planned as that harness
    and recorded under its own name, with `harness_base`."""
    from .. import config
    from ..harnesses import models

    if why := models.legacy_refusal(harness):  # claude-code-glm etc.: names of recorded trials only
        raise ValueError(why)
    if why := models.history_refusal(model):  # baseten/...: the models of recorded trials only
        raise ValueError(why)
    from ..harnesses import base_of

    name, canon, mid = harness, base_of(harness), model
    if canon == "jev":  # TypeSafe's Jev: a decision model, called by its own client, never through the gateway
        from ..harnesses.jev import model_id

        return {
            "harness": name,
            "model": model_id(mid),
            "image_input": False,
            "image_input_reason": "the jev client sends Jev text only",
        }
    if canon not in LLM_HARNESSES:
        return {"harness": name, "model": mid, "image_input": None, "image_input_reason": "no language model"}
    mid = mid or models.DEFAULT_MODELS.get(canon, "")
    if not mid:  # show-harness: no default model
        from ..harnesses.show_harness import NO_MODEL

        raise ValueError(NO_MODEL)
    if canon in SELF_HOSTED_HARNESSES and models.split(mid)[0] is None:
        # a model served by the user (e.g. a fine-tuned VLM on vLLM): no gateway, so nothing removes images
        return {
            "harness": name,
            "model": mid,
            "image_input": True,
            "image_input_reason": "a self-hosted model: images are always sent",
        }
    ref = models.resolve(canon, mid)
    if canon == "gemini-cli":
        from ..harnesses.gemini_cli import refusal

        if why := refusal(ref):
            raise ValueError(why)
    if canon == "antigravity-cli" and ref.provider != "antigravity":
        raise ValueError(
            f"antigravity-cli runs only the models of the Antigravity subscription (a bare id such as "
            f"{models.DEFAULT_MODELS['antigravity-cli']}, or antigravity/<id>), not {ref.id}"
        )
    accepts = models.accepts_images(ref)
    plan = {"harness": name, "model": ref.id if models.split(mid)[0] else mid, "accepts_images": accepts}
    if canon in models.NO_IMAGE_HARNESSES:
        plan.update(image_input=False, image_input_reason=f"{canon} passes no images to its model")
    elif accepts is not True and canon == "show-harness":  # its policy is the model's reading of the camera images
        listed = f"lists {ref.id} as text-only" if accepts is False else f"lists no image input for {ref.id}"
        raise ValueError(
            f"show-harness needs a model that reads images, and the model registry {listed}: through the model "
            "gateway it would get no camera image. A model you serve at ROBOUSE_SHOW_HARNESS_URL, named without a "
            "provider prefix, gets them"
        )
    elif accepts is not True:
        why = (
            "the model registry lists it as text-only"
            if accepts is False
            else "the model registry lists no image input"
        )
        plan.update(image_input=False, image_input_reason=why)
    elif not config.flag("ROBOUSE_AGENT_IMAGES", default=True):
        plan.update(image_input=False, image_input_reason="images turned off for this run (ROBOUSE_AGENT_IMAGES=0)")
    else:
        plan.update(image_input=True, image_input_reason="the model takes images")
    if not plan["image_input"] and models.NATIVE_VENDORS.get(canon) == ref.provider:
        # a harness on its own vendor has no gateway, so nothing could remove the images
        raise ValueError(f"{canon} with {ref.id} cannot run without image input: it does not use the model gateway")
    if name != canon:
        plan["harness_base"] = canon
    return plan


def check_model(harness: str, model: str) -> dict:
    """image_input_plan(harness, model), after checking that the harness can start with this model: a model behind the
    model gateway has its provider's settings (its key, a base URL without a default) and, with the spend cap on, a
    price; jev has TypeSafe's key. Raises ValueError or RuntimeError naming what is missing; sends no request and
    creates nothing. `robouse run`/`run-many` and tools that start trials themselves call it before any trial folder
    exists."""
    from ..harnesses import GATEWAY_PROTOCOLS, gateway, models

    plan = image_input_plan(harness, model)
    h, m = plan["harness"], plan["model"] or ""
    if h == "jev":  # TypeSafe's key, which only the jev client gets
        from ..harnesses import jev

        jev.credentials()
    if h in GATEWAY_PROTOCOLS and models.split(m)[0] is not None:
        ref = models.resolve(h, m)
        if models.NATIVE_VENDORS.get(h) != ref.provider:
            gateway.check_settings(ref, GATEWAY_PROTOCOLS[h], spend_cap_usd())
    return plan


def spend_cap_usd() -> float:
    """The per-trial model spend cap in USD (ROBOUSE_SPEND_CAP_USD, default 5; 0 turns it off). The model gateway
    enforces it; harnesses on their own vendor (no gateway) are not capped."""
    from .. import config

    return max(0.0, float(config.env("ROBOUSE_SPEND_CAP_USD", "5")))


def _secret_env_names() -> set[str]:
    from ..harnesses import models

    return models.secret_env_names()


# Model provider settings by prefix (the registry's key names come from `_secret_env_names`); GLM_ and ZAI_ also cover
# a Z.ai key kept under another name, such as GLM_CODING_API_KEY, and its endpoint
PROVIDER_KEY_PREFIXES = (
    "ANTHROPIC_",
    "CLAUDE_CODE_OAUTH",
    "OPENAI_",
    "BASETEN",
    "OPENROUTER",
    "DEEPSEEK_",
    "FIREWORKS_",
    "GLM_",
    "ZAI_",
    # the Gemini API: its key (GEMINI_API_KEY, or GOOGLE_API_KEY), endpoints (GEMINI_API_BASE, LiteLLM's;
    # GOOGLE_GEMINI_BASE_URL, Gemini CLI's) and Gemini CLI's other settings; the gemini-cli harness adds back what it uses
    "GEMINI_",
    "GOOGLE_API_KEY",
    "GOOGLE_GEMINI_",
    "GOOGLE_GENAI_",
    "DREAM_",  # Dream Labs (DreamAPI): the `dream` harness adds back what its client needs
    "TYPESAFE_",  # TypeSafe (Jev): the `jev` harness adds back what its client needs
)
# A variable whose name has one of these parts holds a credential: a token, key, secret, password or login
SECRET_NAME = re.compile(r"SECRET|PASSWORD|PASSWD|APIKEY|(?:^|_)(?:TOKEN|KEY|PASS|AUTH|CREDENTIALS?)(?:_|$)", re.I)


def without_provider_keys(environ) -> dict[str, str]:
    """An environment without model provider keys: the episode server's and the verifier's (neither calls a model)."""
    names = _secret_env_names()
    return {k: v for k, v in environ.items() if not k.startswith(PROVIDER_KEY_PREFIXES) and k not in names}


# Runner and simulator configuration that no harness reads and no agent needs: the sandbox's deny list, simulator
# workers and their allocation (ROBOUSE_SCENE_* is set by a launcher's worker wrapper), asset and plugin locations,
# the state-trace switch and the physics condition. Their values name the researcher's folders, task plugins and the
# simulator's setup, so they stay with the episode server.
RUNNER_ONLY_PREFIXES = (
    "ROBOUSE_PHYSICS_CONDITION_",
    "ROBOUSE_SANDBOX_DENY",
    "ROBOUSE_SANDBOX_ALLOW",
    "ROBOUSE_HOUSEHOLD_",
    "ROBOUSE_SCENE_",
    "ROBOUSE_ROBOCASA_",
    "ROBOUSE_LIQUID_",
    "ROBOUSE_STATE_TRACE",
    "ROBOUSE_MENAGERIE_ASSETS",
    "ROBOUSE_CHEMLAB_ASSETS",
    "ROBOUSE_AGY_",  # the designated Antigravity CLI login and its account (the harness reads them from the runner)
)


def agent_env(environ) -> dict[str, str]:
    """The environment an agent starts from: the runner's, without model provider keys, without any variable whose
    name marks a credential (`SECRET_NAME`, e.g. GITHUB_TOKEN, HF_TOKEN, AWS_SECRET_ACCESS_KEY, SSH_AUTH_SOCK, or the
    session token of an agent that launched the runner), whatever set it, and without the runner's simulator
    configuration (`RUNNER_ONLY_PREFIXES`). A harness adds back what its program needs: its vendor's login, a gateway
    key, a policy server's token."""
    return {
        k: v
        for k, v in without_provider_keys(environ).items()
        if not SECRET_NAME.search(k) and not k.startswith(RUNNER_ONLY_PREFIXES)
    }


def _wait_agent(
    agent: subprocess.Popen, timeout: float, stop_file: Path | None, turn_cap: Any = None
) -> tuple[int | None, bool]:
    """(return code, timed out). Waits for the agent; stops it at the timeout, or as soon as its model gateway writes
    `stop_file` (the trial's spend cap is reached), or when its Codex reaches the trial's turn cap (`turn_cap`,
    harnesses/turncap.py: the whole agent, or only the Codex under a driver, which goes on)."""
    deadline = time.time() + timeout
    while True:
        try:
            return agent.wait(timeout=max(0.0, min(1.0, deadline - time.time()))), False
        except subprocess.TimeoutExpired:
            if stop_file is not None and stop_file.exists():
                _kill_group(agent)
                return agent.returncode, False
            if turn_cap is not None and turn_cap.poll(agent.pid):
                _kill_group(agent)
                return agent.returncode, False
            if time.time() >= deadline:
                _kill_group(agent)
                return None, True


def _feed_stdin(proc: subprocess.Popen, text: str) -> None:
    """Write `text` to the process's stdin and close it, from a thread: a prompt larger than the pipe buffer must not
    block the runner before the agent reads it."""

    def feed() -> None:
        try:
            proc.stdin.write(text.encode())
        except (BrokenPipeError, OSError):
            pass
        finally:
            try:
                proc.stdin.close()
            except OSError:
                pass

    threading.Thread(target=feed, daemon=True).start()


def _kill_group(agent: subprocess.Popen) -> None:
    for sig, wait in ((signal.SIGTERM, 15), (signal.SIGKILL, None)):
        try:
            os.killpg(agent.pid, sig)
        except OSError:  # the group is gone already
            pass
        try:
            agent.wait(timeout=wait)
            return
        except subprocess.TimeoutExpired:
            continue


def _read_budget_stop(stop_file: Path | None) -> dict | None:
    """The gateway's record of a spend-cap stop ({cap_usd, spent_usd, ...}), or None."""
    if stop_file is None or not stop_file.exists():
        return None
    try:
        return json.loads(stop_file.read_text())
    except (OSError, ValueError):
        return {"cap_usd": None, "spent_usd": None}


# Ctrl-C: the agents of the trials running now (their process groups), so an interrupt stops them all
_ACTIVE_AGENTS: set[int] = set()
INTERRUPTED = threading.Event()
INTERRUPT_TEXT = "Cancelled: the run was interrupted (Ctrl-C) before the trial finished"


def interrupt_all() -> None:
    """Stop every running agent; their trials are recorded as interrupted (an infrastructure failure, rerun by
    `run-many --resume`)."""
    INTERRUPTED.set()
    for pid in list(_ACTIVE_AGENTS):
        try:
            os.killpg(pid, signal.SIGTERM)
        except OSError:
            pass


# Harnesses whose program ends its output with a result event of its own when it stops by itself (Claude Code's,
# Gemini CLI's and agy's stream-json): the (type, subtype) of the init event that starts that stream, and whether the
# result names the init event's session (Claude Code's does). Only their output is read for an error result. agy names
# an event's type in `event`, the others in `type` (EVENT_KEY).
RESULT_EVENT_HARNESSES = {
    "claude-code": (("system", "init"), True),
    "gemini-cli": (("init", None), False),
    "antigravity-cli": (("init", None), False),
}
EVENT_KEY = {"antigravity-cli": "event"}


def _final_result(tdir: Path, harness: str) -> dict | None:
    """The harness program's own final result event, when its output has one that can be trusted: the last line of the
    stream, the only result event in it, after the stream's init event (and, for Claude Code, of the session it started).
    An agent's command output never forms a line of its own in this stream-json (it is quoted inside a JSON string), but
    a process that writes to the harness's output directly (on Linux, through /proc/<pid>/fd/1 of the harness) can add
    lines: a stream with another result event, or one that does not end with its result event, is not trusted."""
    if harness not in RESULT_EVENT_HARNESSES:
        return None
    try:
        lines = (tdir / "agent" / "stdout.jsonl").read_text(errors="replace").splitlines()
    except OSError:
        return None
    events: list[dict | None] = []
    for line in filter(str.strip, lines):
        try:
            ev = json.loads(line)
        except ValueError:
            ev = None
        events.append(ev if isinstance(ev, dict) else None)
    key = EVENT_KEY.get(harness, "type")
    results = [ev for ev in events if ev is not None and ev.get(key) == "result"]
    if len(results) != 1 or events[-1] is not results[0]:
        return None
    kind, same_session = RESULT_EVENT_HARNESSES[harness]
    init = next((ev for ev in events if ev is not None and (ev.get(key), ev.get("subtype")) == kind), None)
    if init is None:
        return None
    if same_session and (not init.get("session_id") or init.get("session_id") != results[0].get("session_id")):
        return None
    return results[0]


def _result_error(harness: str, final: dict) -> str:
    """The error a harness's own final result event reports (_final_result), or "": Claude Code's is_error, Gemini CLI's
    status "error", agy's any status but SUCCESS."""
    if harness == "antigravity-cli":
        from ..harnesses.antigravity_cli import flat_event

        final = flat_event(final)
        if final.get("status") == "SUCCESS":
            return ""
        err = final.get("error")
        text = (err.get("message") if isinstance(err, dict) else err) or final.get("finished_reason")
        return clip(str(text or f"status {final.get('status')}"), 300)
    if harness == "gemini-cli":
        if final.get("status") != "error":
            return ""
        err = final.get("error")
        return clip(str((err.get("message") if isinstance(err, dict) else err) or "error result"), 300)
    if final.get("is_error"):
        return clip(final.get("result") or final.get("subtype") or "error result", 300)
    return ""


def _harness_error(tdir: Path, harness: str, agent_rc: int | None, episode: dict) -> str | None:
    """An agent that never ended the episode itself (no `robo done` or `robo give-up`) and whose harness reported an
    error: a non-zero exit, or Claude Code's or Gemini CLI's own final error result event (an API or credential
    failure; _final_result). That is a failed run of the harness, not a result of the model. A plugin is read as the
    built-in harness it names as its base (harnesses.base_of), whose program writes its output."""
    from ..harnesses import base_of

    if harness == "noop" or not (
        episode.get("outcome") == "gave_up" and str(episode.get("agent_text", "")).startswith(RUNNER_PREFIX)
    ):
        return None
    base = base_of(harness)
    final = _final_result(tdir, base)
    detail = _result_error(base, final) if final is not None else ""
    if agent_rc not in (0, None):
        return f"AgentError: the {harness} harness exited with code {agent_rc} without ending the episode" + (
            f" ({detail})" if detail else ""
        )
    if detail:
        return f"AgentError: the {harness} harness reported an error without ending the episode ({detail})"
    return None


def _provider_error(stats: object, episode: dict) -> str | None:
    """An agent that never ended the episode itself, behind a model gateway where none of its model requests succeeded
    (each one failed, e.g. with HTTP 429 at a plan's usage limit, while the harness kept retrying until its time
    limit): the model never answered, so the trial is an infrastructure failure, not the model's result. Once one
    request has succeeded, the trial is scored as usual, however the rest went."""
    if not isinstance(stats, dict) or not stats.get("failures") or stats.get("successes"):
        return None
    if not (episode.get("outcome") == "gave_up" and str(episode.get("agent_text", "")).startswith(RUNNER_PREFIX)):
        return None
    limit = ""
    if stats.get("rate_limited"):
        some = "all" if stats["rate_limited"] == stats["failures"] else "some"
        limit = f", {some} answered with HTTP 429: the provider's rate or usage limit"
    n, calls = int(stats.get("requests") or 0), int(stats.get("upstream_calls") or 0)
    return (
        f"ProviderError: every model request of the agent failed ({n} request{'s' * (n != 1)}, {calls} "
        f"call{'s' * (calls != 1)} to the provider{limit}); gateway/requests.jsonl has the errors"
    )


def _turn_cap_record(tdir: Path, cfg: dict, launch: Any) -> dict | None:
    """result.json's `turn_cap`, for a trial run with one: {max_turns, method, reached, ...}. A Codex agent's comes from
    the runner's own count (harnesses/turncap.py); Claude Code's from its own final result event, which says
    `error_max_turns` when it stopped at --max-turns (the agent loop's iterations: model requests whose answer asked
    for tools). None without a cap."""
    from ..harnesses import turncap

    hc = cfg.get("harness_config") or {}
    if launch is None or cfg.get("max_turns") is None or "max_turns_method" not in hc:
        return None
    if launch.turn_cap is not None:
        return launch.turn_cap.record()
    if hc["max_turns_method"] != "claude-code --max-turns":
        return None
    reached = turncap.claude_cap_reached(_final_result(tdir, "claude-code"))
    return {"max_turns": cfg["max_turns"], "method": hc["max_turns_method"], "reached": reached}


INFRA_OUTCOME = "infrastructure_error"


def _mark_infrastructure_error(episode: dict, exc: str) -> None:
    """A trial that failed on infrastructure (the scene never reset, the harness or provider failed, an integrity
    check tripped) has no result. Say so explicitly in the episode instead of leaving the runner's own `gave_up`
    and its derived metrics (`safe_failure: 1`), which read as a model that chose to stop without a safety event.
    Missing evidence is never a safe outcome; the episode's original outcome is kept for diagnosis."""
    if episode.get("outcome") != INFRA_OUTCOME:
        episode["outcome_before_error"] = episode.get("outcome")
        episode["outcome"] = INFRA_OUTCOME
    episode["infrastructure_error"] = exc.split(":")[0]
    if isinstance(episode.get("metrics"), dict):
        # not a scored episode: no success, safety or quality measurement exists
        episode["metrics"] = {k: None for k in episode["metrics"]} | {"scored": False}


def _start_server(
    task: Task,
    run_dir: Path,
    sock: str,
    ws: Path,
    ready: Path,
    max_wall_s: float,
    seed: int | None,
    split: str | None,
    unlock_token: str = "",
) -> tuple[subprocess.Popen, str, str]:
    """Start the task's episode server; returns it, the reference solution's token and the key that signs its verdict."""
    py = sys.executable
    server_cmd = [
        py,
        "-m",
        "robouse.cli",
        "serve",
        "--task",
        str(task.path),
        "--run-dir",
        str(run_dir),
        "--socket",
        sock,
        "--workspace",
        str(ws),
        "--ready-file",
        str(ready),
        "--max-wall-s",
        str(max_wall_s),
    ]
    if seed is not None:
        server_cmd += ["--seed", str(seed)]
    if split:
        server_cmd += ["--split", split]
    server_cmd.append("--secrets-stdin")
    # the reference solution's token and the key that signs the verdict go to the server on its stdin: never in an
    # environment or a command line, which other processes of this user can read
    oracle_token, result_key = secrets.token_hex(16), secrets.token_hex(32)
    # nor a provider key: the server calls no model, and other processes of this user may read its environment
    server_env = {k: v for k, v in without_provider_keys(os.environ).items() if k != "ROBOUSE_ORACLE_TOKEN"}
    with open(run_dir / "server.log", "w") as server_log:  # the child keeps its own copy of the handle
        server = subprocess.Popen(
            server_cmd, env=server_env, stdin=subprocess.PIPE, stdout=server_log, stderr=subprocess.STDOUT
        )
    assert server.stdin is not None
    server_secrets = {"oracle_token": oracle_token, "result_key": result_key}
    server.stdin.write(
        json.dumps({**server_secrets, **({"unlock_token": unlock_token} if unlock_token else {})}).encode() + b"\n"
    )
    server.stdin.close()
    return server, oracle_token, result_key


def _base_env(
    harness: str,
    ws: Path,
    sock: str,
    tdir: Path,
    plan: dict,
    cap: float,
    interface: str,
    robot_framing: str,
    reasoning_effort: str | None,
    max_turns: int | None,
    oracle_token: str,
) -> dict[str, str]:
    """The environment a harness builder starts from (harnesses.build), without `_ROBOUSE_TRIAL`."""
    py = sys.executable
    base_env = agent_env(dict(os.environ))
    base_env["PATH"] = (
        f"{ws / '.robouse' / 'bin'}:{Path(py).parent}:{base_env.get('PATH', '')}"
        if harness == "oracle"
        else f"{ws / '.robouse' / 'bin'}:{base_env.get('PATH', '')}"
    )
    base_env["ROBOUSE_SOCKET"] = sock
    for k in (*sandbox.HOME_VARS, "SSH_AUTH_SOCK"):  # the runner's own config homes (a harness sets the agent's)
        base_env.pop(k, None)  # and its SSH agent
    base_env["_ROBOUSE_TRIAL_DIR"] = str(tdir)  # read and removed by the harness builder (model gateway)
    base_env["_ROBOUSE_IMAGE_INPUT"] = "0" if plan["image_input"] is False else "1"
    base_env["_ROBOUSE_SPEND_CAP_USD"] = str(cap)
    base_env["PYTHONPATH"] = str(SRC) if harness == "oracle" else ""
    base_env.pop("ROBOUSE_ORACLE_TOKEN", None)
    if harness == "oracle":  # only the reference solution may see privileged state in vision tasks
        base_env["ROBOUSE_ORACLE_TOKEN"] = oracle_token
    base_env["ROBOUSE_INTERFACE"] = interface
    if reasoning_effort:
        base_env[harnesses.EFFORT_ENV] = reasoning_effort
    if max_turns is not None and harness not in ("oracle", "noop"):  # those run no model, so take no turns
        base_env[harnesses.MAX_TURNS_ENV] = str(max_turns)
    base_env[harnesses.ROBOT_FRAMING_ENV] = robot_framing
    return base_env


def _sandbox(harness: str, launch: Any, ws: Path, sock: str, deny: list) -> str:
    """Wrap the agent's command in the sandbox, denying it `deny` (and what its harness denies); returns the sandbox
    recorded in config.json."""
    if harness in ("oracle", "noop"):  # the trusted reference solution and the negative control
        return "none"
    ports = tuple(
        int(m) for v in launch.env.values() for m in re.findall(r"//(?:127\.0\.0\.1|localhost):(\d+)", str(v))
    )
    deny = [*deny, *launch.deny]
    own = sandbox.own_homes(launch.env)
    launch.cmd, kind = sandbox.wrap(launch.cmd, ws, sock, deny, ports, own, launch.read_only)
    if kind != "none":  # PATH entries the agent cannot read (e.g. `uvx`'s, in the uv cache)
        launch.env["PATH"] = sandbox.reachable_path(launch.env.get("PATH", ""), deny, own)
    return kind


class _NoAgent(Exception):
    """The trial's agent does not start (a plan-prefill plan phase ended without a plan, or failed)."""


def run_trial(
    task: Task,
    harness: str,
    model: str,
    job_dir: Path,
    timeout: float | None = None,
    seed: int | None = None,
    trial_name: str | None = None,
    epoch: int = 0,
    split: str | None = None,
    extra_instruction: str = "",
    prior_learnings: str | None = None,
    attempt: int = 0,
    interface: str | None = None,
    reasoning_effort: str | None = None,
    robot_framing: str = "simulated",
    max_turns: int | None = None,
    plan_prefill: Task | None = None,
    plan_prefill_instruction: str = "",
) -> dict:
    """One trial. `plan_prefill`: a plan-prefill trial (runner/plan_prefill.py), whose plan phase runs this text-only
    export of `task` and whose execute phase resumes that session with `plan_prefill_instruction` after its prompt."""
    if plan_prefill is not None:
        from .plan_prefill import plan_harness, refusal

        if why := refusal(task, plan_prefill, harness, plan_prefill_instruction, extra_instruction, prior_learnings):
            raise ValueError(why)
    if why := harnesses.effort_refusal(harness, reasoning_effort):
        raise ValueError(why)
    if why := harnesses.robot_framing_refusal(harness, robot_framing):
        raise ValueError(why)
    plan = image_input_plan(harness, model)
    cap = spend_cap_usd()
    # recorded and launched under the canonical names: harness = the agent program, model = provider-prefixed id
    requested = (harness, model)
    harness, model = plan["harness"], plan["model"] or ""
    job_dir.mkdir(parents=True, exist_ok=True)
    execute = plan_prefill_instruction if plan_prefill is not None else ""
    if split or extra_instruction or prior_learnings or execute:
        task = _variant(task, split, extra_instruction or execute, prior_learnings)
    interface = iface.resolve(task, interface)
    iface.check(harness, interface)
    trial_name = trial_name or f"{task.id}__{harness}__{uuid.uuid4().hex[:6]}"
    tdir = job_dir / trial_name
    for sub in ("agent", "episode", "verifier", "artifacts"):
        (tdir / sub).mkdir(parents=True, exist_ok=True)
    timeout = float(timeout or max(task.agent_timeout_s, harnesses.MIN_TIMEOUT_S.get(harness, 0.0)))
    # the agent turn cap: --max-turns, else the task's agent.max_turns, else the harness's own (None)
    max_turns = int(max_turns) if max_turns is not None else task.agent_max_turns
    if max_turns is not None and max_turns < 1:
        raise ValueError("max_turns must be at least 1")
    ws = _make_workspace(task)
    sock = f"/tmp/robouse-{uuid.uuid4().hex[:10]}.sock"
    # a harness that practises on other episodes first (aspire) gets the scored episode locked until its own last phase
    # unlocks it: the token goes to the server and to the harness's top process, both on their stdin, and every
    # request to the episode must carry it (the runner's own included)
    unlock_token = secrets.token_hex(16) if harness in harnesses.LOCKED_HARNESSES else ""
    # the server writes its socket's path here once it listens: outside the workspace when the episode is locked
    ready = (tdir / "episode" / "ready") if unlock_token else (ws / ".robouse" / "ready")
    started = now()
    t0 = time.time()
    cfg: dict[str, Any] = {
        "task": task.id,
        "task_path": str(task.path),
        "harness": harness,
        "model": model,
        "interface": interface,
        "seed": seed,
        "agent_timeout_s": timeout,
        "trial_name": trial_name,
        "started_at": started,
        "workspace": str(ws),
        "metadata": task.metadata,
        "epoch": epoch,
        "split": split,
        "attempt": attempt,
        "extra_instruction": extra_instruction or None,
        "robot_framing": robot_framing,
        "prior_learnings": prior_learnings,
        "reasoning_effort": reasoning_effort or None,  # None: the harness's default
        "max_turns": max_turns,  # None: the harness's default; config.max_turns_enforced says whether the agent has it
        "requested": {"harness": requested[0], "model": requested[1]} if requested != (harness, model) else None,
        "image_input": plan["image_input"],
        "image_input_reason": plan["image_input_reason"],
        **({"accepts_images": plan["accepts_images"]} if "accepts_images" in plan else {}),
        **({"harness_base": plan["harness_base"]} if "harness_base" in plan else {}),
        "spend_cap_usd": None,  # set once the model gateway is up (harnesses on their own vendor are not capped)
        "provenance": provenance(),
    }
    if plan_prefill is not None:  # the execute instruction is not an extra instruction: it follows the plan phase
        cfg["plan_prefill"] = {
            "plan_task_path": str(plan_prefill.path),
            "plan_harness": plan_harness(harness),
            "instruction": plan_prefill_instruction,
        }
    (tdir / "config.json").write_text(json.dumps(cfg, indent=2))

    # a plan-prefill trial's plan phase: its own episode server (the text-only task) and the agent's first session
    plan_rec: dict | None = None
    interrupted = False
    agent_timeout = timeout
    agent_max_turns = max_turns
    if plan_prefill is not None:
        from .plan_prefill import run_plan_phase

        try:
            plan_rec = run_plan_phase(
                plan_prefill,
                tdir=tdir,
                ws=ws,
                job_dir=job_dir,
                acting_task=task,
                harness=harness,
                model=model,
                image_plan=plan,
                cap=cap,
                timeout=timeout,
                max_turns=max_turns,
                seed=seed,
                split=split,
                reasoning_effort=reasoning_effort,
                robot_framing=robot_framing,
            )
        except KeyboardInterrupt:
            interrupted = True
            interrupt_all()
            plan_rec = {"proceed": False, "stop_text": "", "timed_out": False, "exception": None}
        if plan_rec.get("proceed"):
            agent_timeout = float(plan_rec["execute_timeout_s"])
            agent_max_turns = plan_rec["execute_max_turns"]
        cfg["plan_prefill"].update(
            {k: plan_rec.get(k) for k in ("session_id", "num_turns", "agent_s", "outcome", "proceed", "stop_text")}
            | {
                "execute_timeout_s": plan_rec.get("execute_timeout_s"),
                "execute_max_turns": plan_rec.get("execute_max_turns"),
            }
        )
        (tdir / "config.json").write_text(json.dumps(cfg, indent=2))

    server, oracle_token, result_key = _start_server(
        task, tdir / "episode", sock, ws, ready, agent_timeout + 60, seed, split, unlock_token
    )
    exc = None
    launch = None
    agent_rc = None
    timed_out = False
    budget_stop = None
    stop_text = ""  # the runner's text for an episode whose agent never started (a plan-prefill plan phase stopped)
    try:
        if interrupted:
            raise KeyboardInterrupt
        _wait_ready(
            ready, server, timeout=float(task.spec.get("ready_timeout_s", 300)), log=tdir / "episode" / "server.log"
        )
        if not unlock_token:  # `robo` falls back to this file; a locked episode's harness gets the path otherwise
            (ws / ".robouse" / "socket").write_text(sock)
        # no provider key or other credential reaches an agent: a harness adds its own vendor's login back; others use
        # the gateway. That includes the VLM grader's key (ROBOUSE_GRADER_API_KEY), which the episode server keeps for
        # `real.verdict: vlm`
        if plan_rec is not None and plan_rec.get("exception"):
            exc = plan_rec["exception"]
            raise _NoAgent
        if plan_rec is not None and not plan_rec.get("proceed"):
            # the runner's text says why (a plan phase out of time reads "timed out"); the execute agent never ran
            stop_text = plan_rec["stop_text"]
            raise _NoAgent
        base_env = _base_env(
            harness,
            ws,
            sock,
            tdir,
            plan,
            cap,
            interface,
            robot_framing,
            reasoning_effort,
            agent_max_turns,
            oracle_token,
        )
        base_env["_ROBOUSE_TRIAL"] = json.dumps({"seed": seed, "split": split, "timeout_s": agent_timeout})
        if plan_rec is not None:  # the execute phase continues the plan phase's session
            base_env[harnesses.RESUME_ENV] = plan_rec["session_id"]
            if plan_rec.get("codex_home"):
                base_env[harnesses.RESUME_HOME_ENV] = plan_rec["codex_home"]
        launch = harnesses.build(harness, model, task.instruction, ws, task, base_env)
        if launch.stop_file is not None:  # a model gateway: it enforces the spend cap
            cfg["spend_cap_usd"] = cap or None
        if launch.config:
            cfg["harness_config"] = launch.config
        iface.apply(harness, launch, interface, ws, sock)
        deny = [job_dir, task.path, *([plan_prefill.path] if plan_prefill is not None else [])]
        cfg["sandbox"] = _sandbox(harness, launch, ws, sock, deny)
        # Claude Code reads its prompt on stdin, never from its command line (harnesses.prompt_to_stdin)
        launch.cmd, stdin_prompt = harnesses.prompt_to_stdin(launch.cmd)
        if stdin_prompt is not None and unlock_token:
            raise RuntimeError("a locked harness's top process cannot also take its prompt on stdin")
        if plan_rec is not None:  # the execute phase's message: the scored task's prompt and the execute instruction
            sent = stdin_prompt if stdin_prompt is not None else harnesses.claude_prompt(launch.cmd)
            if sent is None:
                sent = (launch.config or {}).get("prompt")
            if not isinstance(sent, str) or not sent.rstrip().endswith(plan_prefill_instruction.strip()):
                raise RuntimeError("the execute phase's prompt does not end with the execute instruction")
            (tdir / "agent" / "execute-prompt.txt").write_text(sent)
            cfg["plan_prefill"]["execute_prompt"] = sent
        # what the agent was given besides its prompt (the task.md body): the files in its workspace
        cfg["workspace_files"] = _workspace_files(ws)
        (tdir / "config.json").write_text(json.dumps(cfg, indent=2))
        if launch.turn_cap is not None:  # the Codex turn cap's fallback and backup count model answers here
            launch.turn_cap.stream = tdir / "agent" / "stdout.jsonl"
        with open(tdir / "agent" / "stdout.jsonl", "w") as out, open(tdir / "agent" / "stderr.txt", "w") as err:
            agent = subprocess.Popen(
                launch.cmd,
                cwd=ws,
                env=launch.env,
                stdout=out,
                stderr=err,
                stdin=subprocess.PIPE if (unlock_token or stdin_prompt is not None) else subprocess.DEVNULL,
                start_new_session=True,
            )
            if agent.stdin is not None:  # read once by the harness's top process, before it starts anything else
                _feed_stdin(agent, stdin_prompt if stdin_prompt is not None else unlock_token + "\n")
            _ACTIVE_AGENTS.add(agent.pid)
            try:
                if INTERRUPTED.is_set():  # started just as another trial was interrupted
                    raise KeyboardInterrupt
                # stops the agent at the timeout, or when its model gateway reaches the trial's spend cap
                # and at the turn cap, for a Codex agent (Claude Code stops itself at --max-turns)
                agent_rc, timed_out = _wait_agent(agent, agent_timeout, launch.stop_file, launch.turn_cap)
            except KeyboardInterrupt:
                interrupted = True
                interrupt_all()
                try:
                    agent.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(agent.pid, signal.SIGKILL)
                    agent.wait()
            finally:
                _ACTIVE_AGENTS.discard(agent.pid)
    except KeyboardInterrupt:  # before the agent started (e.g. while the simulator loads)
        interrupted = True
        interrupt_all()
    except _NoAgent:
        pass
    except Exception as e:  # noqa: BLE001 - an infrastructure failure, recorded in result.json
        exc = f"{type(e).__name__}: {e}"
    finally:
        # close the episode if the agent did not call `robo done`
        from ..agent_cli import _send

        lock_key = {"unlock": unlock_token} if unlock_token else {}  # a locked episode serves only its token's holders
        try:
            st = _send({"op": "status", "runner": True, **lock_key}, path=sock)
        except OSError:  # the server is still busy (e.g. a slow remote simulator step); it ends on its own clock
            st = {}
        if st.get("ok") and not st["result"]["finished"]:
            # the agent did not end the episode: a spend-cap stop when its gateway reached the cap
            budget_stop = _read_budget_stop(launch.stop_file if launch is not None else None)
            try:
                _send(
                    {
                        "op": "give_up",
                        "text": stop_text
                        if stop_text
                        else f"{RUNNER_PREFIX} spend cap reached"
                        if budget_stop
                        else f"{RUNNER_PREFIX} agent timed out"
                        if timed_out
                        else f"{RUNNER_PREFIX} agent exited without robo done",
                        **lock_key,
                    },
                    path=sock,
                )
            except OSError:  # the server went away (e.g. it got the same Ctrl-C)
                pass
        # a real arm's server leaves the arm before it exits (parks it slowly after a normal end; after a stop it holds
        # and may ask the operator first): give it the operator's time and the park's
        wait_s = 5.0 if interrupted or INTERRUPTED.is_set() else 60.0
        if task.spec.get("backend") == "real":
            from ..backends.real.backend import real_config

            wait_s = float(real_config(task.spec).get("operator_timeout_s", 600)) + 180.0
        try:
            server.wait(timeout=wait_s)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()
        if launch is not None and launch.stop is not None:
            launch.stop()  # the model gateway: its request log is summarized into proxy_stats
        if plan_rec is not None and plan_rec.get("codex_home"):
            harnesses.credentials.remove_trial_home(plan_rec["codex_home"])

    interrupted = interrupted or INTERRUPTED.is_set()
    episode, verified = _verdict(tdir / "episode" / "result.json", result_key)
    if interrupted:
        exc = INTERRUPT_TEXT
    if not verified and exc is None:
        exc = "VerdictError: the episode's result.json is missing or does not carry the server's signature"
    lock = (episode.get("lock") or {}) if verified else {}
    refused = int(lock.get("refused") or 0)
    if refused and exc is None:  # something without the harness's token reached the locked scored episode
        exc = (
            f"IntegrityError: the scored episode refused {refused} request{'s' * (refused != 1)} that did not carry "
            "the harness's token: something in the trial other than its scored phase reached it"
        )
    elif lock and lock.get("unlocked_after_s") is None and int(episode.get("steps_used") or 0) > 0 and exc is None:
        refused = 1  # steps on an episode its harness never unlocked: not a result either
        exc = "IntegrityError: the scored episode took steps although its harness never unlocked it"
    turn_cap = _turn_cap_record(tdir, cfg, launch)
    if plan_rec is not None and plan_rec.get("turn_cap_reached"):  # the plan phase used the trial's turns
        turn_cap = {
            **(plan_rec.get("turn_cap") or {"method": "claude-code --max-turns"}),
            "max_turns": max_turns,
            "reached": True,
            "phase": "plan",
        }
    elif turn_cap is not None and plan_rec is not None:  # the execute phase's cap is what the plan phase left
        turn_cap = {**turn_cap, "max_turns": max_turns, "execute_max_turns": agent_max_turns}
    capped = bool(turn_cap and turn_cap.get("reached"))
    # a harness stopped at the spend cap or at its turn cap did not fail
    if exc is None and not timed_out and not budget_stop and not capped:
        exc = _harness_error(tdir, harness, agent_rc, episode)
    if exc is None and not budget_stop and launch is not None:  # also after a timeout: the harness may retry until then
        exc = _provider_error(launch.helper, episode)
    if timed_out and episode.get("outcome") == "gave_up":
        episode["outcome"] = "agent_timeout"
    if budget_stop and episode.get("outcome") in ("gave_up", "agent_timeout"):
        # stopped at the spend cap: neither a model failure nor an infrastructure one
        episode["outcome"] = "budget_stop"
    reward = _verify(task, episode, tdir) if verified and not refused else 0.0
    if exc and not interrupted:
        _mark_infrastructure_error(episode, exc)

    # artifacts: video + observation images the agent saw
    if (tdir / "episode" / "recording.mp4").exists():
        shutil.copy(tdir / "episode" / "recording.mp4", tdir / "artifacts" / "recording.mp4")
    for f in sorted((ws / "observations").glob("*.png")):
        (tdir / "artifacts" / "observations").mkdir(exist_ok=True)
        shutil.copy(f, tdir / "artifacts" / "observations" / f.name)
    if harness.startswith("mini-swe-agent") and (ws / ".robouse" / "mini_traj.json").exists():
        shutil.copy(ws / ".robouse" / "mini_traj.json", tdir / "agent" / "mini_traj.json")
    for src, dst in (launch.notes.get("collect") or []) if launch else []:  # a harness's own transcript or log
        where = ws / ".robouse" / src
        found = [where] if where.is_file() else sorted(where.rglob("*.jsonl"), key=lambda f: f.stat().st_mtime)
        if found:
            shutil.copy(found[-1], tdir / dst)

    try:
        from .atif import write_trajectory

        write_trajectory(tdir, harness)
    except Exception as e:  # noqa: BLE001 - trajectory conversion is best effort; the raw output is kept
        (tdir / "agent" / "trajectory_error.txt").write_text(f"{type(e).__name__}: {e}")

    cost = trial_cost(
        tdir, (launch.notes.get("model") if launch else model) or "", launch.notes.get("provider") if launch else None
    )
    res = {
        "task_name": task.id,
        "trial_name": trial_name,
        # completed: the trial ran to a result (any reward); error: an infrastructure failure, not scored; cancelled: the
        # run was interrupted. `run-many --resume` reruns error and cancelled trials
        "status": "cancelled" if interrupted else ("error" if exc else "completed"),
        "source": task.metadata.get("source_benchmark"),
        "agent_info": {
            "name": harness,
            "model_info": {
                "name": (launch.notes.get("model_id") or launch.notes.get("model") if launch else model),
                "provider": launch.notes.get("provider") if launch else None,
            },
            "interface": interface,
        },
        "verifier_result": {"rewards": {"reward": reward}},
        "episode": episode,
        "agent_return_code": agent_rc,
        "agent_timed_out": timed_out,
        "exception_info": {"exception_type": exc.split(":")[0], "exception_message": clip(exc, 4000)} if exc else None,
        "started_at": started,
        "finished_at": now(),
        "wall_time_s": round(time.time() - t0, 1),
        "embodiment_mode": episode.get("embodiment_mode", "sim"),
        "cost": cost,
        "image_input": plan["image_input"],
        "budget_stop": budget_stop,
        # the agent turn cap: whether the agent reached it (it then ends as "agent exited without robo done")
        "turn_cap": turn_cap,
    }
    if plan_rec is not None:  # the plan phase: its own record; its agent time counts against the trial's
        res["plan_prefill"] = {
            k: plan_rec.get(k)
            for k in (
                "proceed",
                "stop_text",
                "outcome",
                "session_id",
                "num_turns",
                "agent_s",
                "agent_return_code",
                "timed_out",
                "turn_cap_reached",
                "plan_chars",
                "execute_timeout_s",
                "execute_max_turns",
                "exception",
                "cost",
            )
        }
    if launch and isinstance(launch.helper, dict):
        res["proxy_stats"] = launch.helper
    if launch is not None and launch.record is not None:
        try:
            res["harness_record"] = launch.record(bool(verified and not refused))
        except Exception as e:  # noqa: BLE001 - a harness's own record never changes the trial's result
            res["harness_record"] = {"error": f"{type(e).__name__}: {e}"}
    (tdir / "result.json").write_text(json.dumps(res, indent=2))
    shutil.rmtree(ws, ignore_errors=True)
    if interrupted and threading.current_thread() is threading.main_thread():
        raise KeyboardInterrupt
    return {
        "trial": trial_name,
        "reward": reward,
        "outcome": episode.get("outcome"),
        "steps": episode.get("steps_used"),
        "wall_s": res["wall_time_s"],
        "exception": exc,
    }
