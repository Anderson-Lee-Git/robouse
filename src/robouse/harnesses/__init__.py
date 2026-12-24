"""Harness launchers: the command, environment and helper process for one trial's agent.

The agent process gets: its prompt (PROMPT_PREFIX + the task.md body), cwd = an isolated workspace (observations/),
PATH with a standard-library `robo` shim first, and ROBOUSE_SOCKET. Credentials come from the environment
(`credentials.py`).

Harnesses
  oracle                 the task's reference solution (oracle/solve.sh)
  noop                   calls `robo done` immediately (negative control)
  claude-code            Claude Code CLI; model: a bare Claude id (Anthropic, own credentials) or any provider-prefixed
                         id, e.g. glm/glm-5.3, reached through the trial's model gateway (gateway.py)
  codex                  Codex CLI; model: a bare OpenAI id (own credentials or the account pool) or a provider-prefixed
                         id through the gateway (a provider with a Responses endpoint)
  gemini-cli             Gemini CLI; model: a Gemini API model, bare or gemini/<id> (default gemini-4-argon), on its own
                         vendor with GEMINI_API_KEY, never through the gateway; see gemini_cli.py
  antigravity-cli        Google's Antigravity CLI (agy) on the user's Google Account login (a subscription, never an
                         API key); model: an Antigravity model, bare or antigravity/<id> (default gemini-4-neon); the
                         designated login in $ROBOUSE_AGY_HOME and $ROBOUSE_AGY_ACCOUNT; see antigravity_cli.py
  mini-swe-agent         mini-swe-agent; model: a provider-prefixed id, always through the gateway (default
                         glm/glm-5.3: GLM-5.3 on the Z.ai Coding Plan)
  dimcode                Dimensional's dimcode (built on Pi); model: a provider-prefixed id, always through the
                         gateway (default glm/glm-5.3); see dimcode.py
  kinex                  Kinex (built on Pi), with the robot as Kinex devices served by a RoboEnv-compatible bridge;
                         model: a provider-prefixed id, always through the gateway (default glm/glm-5.3); see kinex/
  show-harness           NUS Show Lab's Show-Harness: a VLM picks one parameter-free action unit at a time
                         (MV_FWD, GRASP, ...) and an interpreter grounds it; model (required): a provider-prefixed id
                         through the gateway (zero-shot mode) or a self-hosted fine-tuned model at
                         $ROBOUSE_SHOW_HARNESS_URL; see show_harness/
  (claude-code-glm, codex-glm and mini-swe-agent-glm: the September 2026 runs' names for the first three with a
  Baseten model; read in their trial folders, refused for a new run)
  molmoact2              MolmoAct2 VLA policy: molmoact2/client.py drives `robo` with action chunks from a policy
                         server at $ROBOUSE_MOLMOACT2_URL; model e.g. allenai/MolmoAct2-LIBERO-LeRobot
  vla                    any served VLA (vla/client.py): --model is a preset from vla/presets.json; server at
                         $ROBOUSE_VLA_URL; overrides from $ROBOUSE_VLA_POLICY_CONFIG (JSON file)
  dream                  Dream Labs' Dream-1 through DreamAPI (dream/client.py, Dream's own client library); model
                         dreamlabs/dream-1-beta (default) or dreamlabs/dream-1-beta-flash; drives the `yam` suite
  jev                    TypeSafe's Jev, a System One model: typed decisions over each observation, executed through
                         `robo` (jev/client.py, standard library only, on the runner's Python); model typesafe/jev-latest
                         (default) or another Jev; key in $TYPESAFE_API_KEY; drives the `nav` suite (Dimensional's "Can
                         Jev Nav?" protocol)
  aspire                 NVIDIA's ASPIRE workflow (its iterative-debugging and evosearch skills, vendored) run by
                         Claude Code: practice episodes on other seeds, then the selected program on the scored
                         episode; model as for claude-code; see aspire/
  aspire-codex           the same, run by Codex; model as for codex
  program                code as policy, run by Claude Code: the agent develops solution/solve.py:solve(robo) on fresh
                         resets of the task's scene (robo-dev) and submits it; the last submission runs once on the
                         scored episode, with no model in the loop; model as for claude-code; see program/
  program-codex          the same, run by Codex; model as for codex
Third-party harnesses register a callable with `build`'s signature under the `robouse.harnesses` entry point group.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .. import config
from . import credentials

# the only built-in tools Claude Code offers its model (`--tools`); the robo MCP tools come on top with --interface
# mcp or both. Without an allowlist it also offered web, scheduling, messaging, worktree and workflow tools
CLAUDE_TOOLS = "Bash,Read,Write,Edit,Glob,Grep"
# Codex offers its model a web search tool unless told not to (0.155 and later: on by default)
CODEX_WEB_SEARCH = 'web_search="disabled"'
# reasoning effort (`--reasoning-effort`): only harnesses that explicitly forward and record the setting take it
EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")
EFFORT_HARNESSES = ("claude-code", "program", "antigravity-cli", "codex")
ROBOT_FRAMING_ENV = "_ROBOUSE_ROBOT_FRAMING"  # runner to builder only
ROBOT_FRAMINGS = ("simulated", "real")
ROBOT_FRAMING_HARNESSES = ("claude-code", "codex", "program", "program-codex", "antigravity-cli")
EFFORT_ENV = "_ROBOUSE_REASONING_EFFORT"  # runner to builder; never in the agent's environment
# the agent turn cap (`--max-turns`, or the task's agent.max_turns): runner to builder; never in the agent's environment.
# Claude Code enforces it (`--max-turns`, also as the inner agent of program and aspire, overriding their own caps);
# Codex has no such option: the runner enforces the same count through Codex's model-request hooks (turncap.py), or,
# without them, approximately from its --json stream (recorded as not enforced)
MAX_TURNS_ENV = "_ROBOUSE_MAX_TURNS"
# a plan-prefill trial's execute phase (runner/plan_prefill.py): the plan session, resumed by Claude Code `--resume`,
# agy `--conversation`, or Codex `exec resume`. Runner to builder only; never in the agent's environment
RESUME_ENV = "_ROBOUSE_RESUME_SESSION"
RESUME_HOME_ENV = "_ROBOUSE_RESUME_CODEX_HOME"
# what else sets Claude Code's effort or thinking: never inherited from the runner's shell, so a trial's effort is the
# one its config.json records (Claude Code's default when none is given)
CLAUDE_THINKING_VARS = (
    "CLAUDE_CODE_EFFORT_LEVEL",
    "CLAUDE_CODE_ALWAYS_ENABLE_EFFORT",
    "CLAUDE_CODE_DISABLE_THINKING",
    "CLAUDE_CODE_DISABLE_ADAPTIVE_THINKING",
    "MAX_THINKING_TOKENS",
)

PROMPT_PREFIX = (
    "You are controlling a simulated robot. Read the task below, then solve it by running the `robo` command "
    "in your shell (start with `robo info` and `robo observe`). Keep going until the task is done, then call "
    "`robo done` once. Do not stop to ask questions; there is no human to answer.\n\n"
)


@dataclass
class Launch:
    cmd: list[str]
    env: dict[str, str]
    helper: object | None = None  # e.g. a proxy's statistics, recorded in result.json
    stop: Callable[[], None] | None = None  # stops a helper process (the model gateway) after the agent exits
    stop_file: Path | None = None  # written by the model gateway when the trial's spend cap is reached
    notes: dict[str, Any] = field(default_factory=dict)
    deny: list[Path] = field(default_factory=list)  # more paths the agent may neither read nor write (sandbox)
    read_only: list[Path] = field(default_factory=list)  # paths the agent may read but not write (sandbox)
    config: dict[str, Any] = field(default_factory=dict)  # the harness's settings, recorded in config.json
    # what the harness did, recorded in result.json once it has stopped; it is told whether the trial's verdict is a
    # verified result (signed by the episode server, no integrity failure)
    record: Callable[[bool], dict] | None = None
    # a Codex agent's turn cap (turncap.CodexTurnCap): the runner watches it while the agent runs, stops Codex at the
    # cap and records it in result.json (`turn_cap`)
    turn_cap: Any = None


Builder = Callable[[str, str, Path, Any, dict], Launch]  # (model, prompt, workspace, task, env) -> Launch


def _claude_cmd(
    prompt: str,
    model: str,
    prefix: str = PROMPT_PREFIX,
    tools: str = CLAUDE_TOOLS,
    max_turns: int = 400,
    effort: str = "",
    resume: str = "",
) -> list[str]:
    return [
        "claude",
        "-p",
        prefix + prompt,
        "--model",
        model,
        "--output-format",
        "stream-json",
        "--verbose",
        "--dangerously-skip-permissions",
        "--max-turns",
        str(max_turns),
        "--tools",
        tools,
        *(["--effort", effort] if effort else []),
        *(["--resume", resume] if resume else []),
    ]


def _codex_cmd(
    prompt: str,
    model: str,
    workspace: Path,
    extra: tuple[str, ...] | list[str] = (),
    prefix: str = PROMPT_PREFIX,
    resume: str = "",
) -> list[str]:
    return [
        "codex",
        "exec",
        *(["resume"] if resume else []),
        "--json",
        "--skip-git-repo-check",
        "--dangerously-bypass-approvals-and-sandbox",
        "-c",
        CODEX_WEB_SEARCH,
        *extra,
        "-m",
        model,
        *([resume] if resume else ["-C", str(workspace)]),
        prefix + prompt,
    ]


def _oracle(model, prompt, workspace, task, env) -> Launch:
    return Launch(["bash", str(task.oracle_script)], env, notes={"model": "scripted"})


def _noop(model, prompt, workspace, task, env) -> Launch:
    return Launch(["robo", "done", "noop control"], env, notes={"model": "none"})


# runner to builder only: the trial folder, the image-input decision, the spend cap, and the trial's seed, split and
# agent time (JSON), which a harness that runs more than one episode needs
PRIVATE_ENV = ("_ROBOUSE_TRIAL_DIR", "_ROBOUSE_IMAGE_INPUT", "_ROBOUSE_SPEND_CAP_USD", "_ROBOUSE_TRIAL")
# the protocol each harness speaks to its model gateway (claude-code and codex only for a model not of their own vendor)
GATEWAY_PROTOCOLS = {
    "claude-code": "anthropic-messages",
    "codex": "openai-responses",
    "mini-swe-agent": "openai-completions",
    "dimcode": "anthropic-messages",
    "kinex": "anthropic-messages",
    "show-harness": "openai-completions",
    "aspire": "anthropic-messages",  # Claude Code
    "aspire-codex": "openai-responses",  # Codex
    "program": "anthropic-messages",  # Claude Code
    "program-codex": "openai-responses",  # Codex
}


def _gateway(ref, env: dict, protocol: str, effort: str | None = None):
    """Start this trial's model gateway (harnesses/gateway.py). The runner passes the trial folder, the image-input
    decision and the spend cap in private variables, removed here so the agent never sees them."""
    from . import gateway

    run_dir = Path(env.pop("_ROBOUSE_TRIAL_DIR"))
    images = env.pop("_ROBOUSE_IMAGE_INPUT", "1") == "1"
    cap = float(env.pop("_ROBOUSE_SPEND_CAP_USD", "0") or 0)
    return gateway.start(ref, run_dir, images=images, protocol=protocol, spend_cap_usd=cap, effort=effort)


def _gateway_launch(gw, ref, cmd: list[str], env: dict) -> Launch:
    return Launch(
        cmd,
        env,
        helper=gw.stats,
        stop=gw.stop,
        stop_file=gw.stop_file,
        notes={"model": ref.bare, "model_id": ref.id, "provider": ref.provider},
    )


def gateway_effort(ref, effort: str | None) -> str | None:
    """The reasoning effort for a model reached through the gateway: None without one; the effort itself when the
    model's metadata lists it (`efforts`, e.g. deepseek/deepseek-flash: low, high, max), which Claude Code is given as
    --effort and the gateway sets on every request (output_config.effort); otherwise a ValueError."""
    if not effort:
        return None
    listed = list((getattr(ref, "meta", None) or {}).get("efforts") or [])
    if not listed:
        raise ValueError(
            "--reasoning-effort applies to gateway models declaring efforts or Claude models on Claude Code's own login only"
        )
    if effort not in listed:
        raise ValueError(f"{ref.id} takes --reasoning-effort {', '.join(listed)}, not {effort}")
    return effort


def _via_gateway(harness: str, model: str) -> object | None:
    """The resolved model when `harness` should reach it through the gateway, else None (the harness's own vendor)."""
    from . import models

    ref = models.resolve(harness, model)
    return None if models.NATIVE_VENDORS.get(harness) == ref.provider else ref


def _claude_code(
    model, prompt, workspace, task, env, prefix: str = PROMPT_PREFIX, tools: str = CLAUDE_TOOLS, max_turns: int = 400
) -> Launch:
    if turns := env.pop(MAX_TURNS_ENV, ""):  # the trial's cap wins over the harness's own
        max_turns = int(turns)
    prefix = frame_prompt(prefix, env.pop(ROBOT_FRAMING_ENV, "simulated"))
    effort = env.pop(EFFORT_ENV, "")
    resume = env.pop(RESUME_ENV, "")
    for k in CLAUDE_THINKING_VARS:
        env.pop(k, None)
    if model and (ref := _via_gateway("claude-code", model)) is not None:
        effort = gateway_effort(ref, effort)
        if resume:
            raise ValueError("a plan-prefill trial resumes Claude models on Claude Code's own login only")
        home = credentials.clean_claude_home(workspace)
        gw = _gateway(ref, env, GATEWAY_PROTOCOLS["claude-code"], **({"effort": effort} if effort else {}))
        env.update(
            {
                "ANTHROPIC_BASE_URL": gw.url,
                "ANTHROPIC_AUTH_TOKEN": gw.key,
                "ANTHROPIC_MODEL": gw.model,
                "ANTHROPIC_DEFAULT_OPUS_MODEL": gw.model,
                "ANTHROPIC_DEFAULT_SONNET_MODEL": gw.model,
                "ANTHROPIC_DEFAULT_HAIKU_MODEL": gw.model,
                "ANTHROPIC_SMALL_FAST_MODEL": gw.model,
                "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
                "CLAUDE_CONFIG_DIR": home,
            }
        )
        return _gateway_launch(gw, ref, _claude_cmd(prompt, gw.model, prefix, tools, max_turns, effort or ""), env)
    m = (model or "claude-sonnet-5").removeprefix("anthropic/")
    env.update(credentials.claude_auth())
    env["CLAUDE_CONFIG_DIR"] = credentials.clean_claude_home(workspace)
    return Launch(_claude_cmd(prompt, m, prefix, tools, max_turns, effort, resume), env, notes={"model": m})


def _codex(model, prompt, workspace, task, env, prefix: str = PROMPT_PREFIX) -> Launch:
    import os

    prefix = frame_prompt(prefix, env.pop(ROBOT_FRAMING_ENV, "simulated"))
    turns = env.pop(MAX_TURNS_ENV, "")
    resume = env.pop(RESUME_ENV, "")
    resume_home = env.pop(RESUME_HOME_ENV, "")
    effort = env.pop(EFFORT_ENV, "")
    effort_flags = ["-c", f'model_reasoning_effort="{effort}"'] if effort else []
    if model and (ref := _via_gateway("codex", model)) is not None:
        if resume:
            raise ValueError("a plan-prefill trial resumes Codex on its own login only")
        home = credentials.clean_codex_home("# model provider: the trial's gateway, set on the command line\n")
        try:
            gw = _gateway(ref, env, GATEWAY_PROTOCOLS["codex"])
        except BaseException:
            credentials.remove_trial_home(home)
            raise
        env["ROBOUSE_GATEWAY_KEY"] = gw.key
        env["ROBOUSE_GATEWAY_URL"] = gw.url  # also lets the macOS sandbox allow this local port
        env["CODEX_HOME"] = home
        cfg = [
            "-c",
            'model_providers.robouse.name="Robo Use gateway"',
            "-c",
            f'model_providers.robouse.base_url="{gw.url}/v1"',
            "-c",
            'model_providers.robouse.env_key="ROBOUSE_GATEWAY_KEY"',
            "-c",
            'model_providers.robouse.wire_api="responses"',
            "-c",
            'model_provider="robouse"',
        ]
        # the provider's own Responses endpoint, the request passed through unchanged (reasoning effort and earlier
        # reasoning kept); the gateway moves any image out of a tool result into the next user message
        try:
            tc, flags = _codex_turn_cap(turns, home, env)
        except BaseException:
            gw.stop()
            credentials.remove_trial_home(home)
            raise
        launch = _gateway_launch(
            gw, ref, _codex_cmd(prompt, gw.model, workspace, [*cfg, *flags, *effort_flags], prefix), env
        )
        launch.config["effort"] = effort or None
        launch.stop = _removing(home, launch.stop, tc)
        return _with_turn_cap(launch, tc, home)
    m = (model or "gpt-6-astra").removeprefix("openai/")
    key = os.environ.get("OPENAI_API_KEY", "")
    if resume:
        if key or not resume_home or Path(resume_home).parent != credentials.trial_homes():
            raise ValueError("Codex resume requires the same private subscription home")
        if not (Path(resume_home) / "auth.json").is_file():
            raise ValueError("the planning phase's Codex home is unavailable")
        home = resume_home
    else:
        home = credentials.clean_codex_home(api_key=key)
    env["CODEX_HOME"] = home
    if key:
        env["CODEX_API_KEY"] = key
    try:
        tc, flags = _codex_turn_cap(turns, home, env)
    except BaseException:
        credentials.remove_trial_home(home)
        raise
    launch = Launch(
        _codex_cmd(prompt, m, workspace, [*flags, *effort_flags], prefix=prefix, resume=resume),
        env,
        stop=_removing(home, None, tc),
        notes={"model": m},
        config={"prompt": prefix + prompt, "resume": resume or None, "effort": effort or None},
    )
    return _with_turn_cap(launch, tc, home)


def _codex_turn_cap(turns: str, home: str, env: dict) -> tuple[Any, list[str]]:
    """The trial's Codex turn cap (turncap.py), started, and the flags Codex needs for it; (None, []) without a cap."""
    if not turns:
        return None, []
    from . import turncap

    pool = Path(home).parent != credentials.trial_homes()
    tc = turncap.plan(int(turns), home, env.get("PATH"), pool)
    tc.start()
    return tc, [turncap.BYPASS_TRUST] if tc.method == turncap.METHOD_HOOKS else []


def _with_turn_cap(launch: Launch, tc: Any, home: str) -> Launch:
    if tc is not None:
        launch.turn_cap = tc
        if tc.sock:  # the agent may read its hooks, never change them
            launch.read_only.append(Path(home) / "hooks.json")
    return launch


def _removing(home: str, stop: Callable[[], None] | None = None, turn_cap: Any = None) -> Callable[[], None]:
    """The turn cap's server closed, `stop`, then the removal of the trial's own Codex home (`remove_trial_home`
    leaves a pool home alone)."""

    def run() -> None:
        try:
            if turn_cap is not None:
                turn_cap.close()
        finally:
            try:
                if stop is not None:
                    stop()
            finally:
                credentials.remove_trial_home(home)

    return run


def mini_exe() -> str | None:
    """mini-swe-agent's `mini`: on PATH, else next to this Python (`pip install mini-swe-agent` into Robo Use's own
    environment, not activated), else in ~/.local/bin (a `uv tool` or `pipx` install). None when it is not installed:
    mini-swe-agent is not a dependency of robouse."""
    import os
    import sys

    here = os.pathsep.join([str(Path(sys.executable).parent), str(Path.home() / ".local" / "bin")])
    return shutil.which("mini") or shutil.which("mini", path=here)


def _mini_swe_agent(model, prompt, workspace, task, env) -> Launch:
    from . import models

    ref = models.resolve("mini-swe-agent", model or models.DEFAULT_MODELS["mini-swe-agent"])
    exe = mini_exe()
    if exe is None:  # before the gateway starts: nothing to stop
        raise RuntimeError(
            "mini-swe-agent is not installed: no `mini` on PATH, next to this Python or in ~/.local/bin "
            "(pip install mini-swe-agent)"
        )
    gw = _gateway(ref, env, GATEWAY_PROTOCOLS["mini-swe-agent"])
    env.update(
        {
            "OPENAI_API_KEY": gw.key,
            "OPENAI_API_BASE": f"{gw.url}/v1",
            "MSWEA_CONFIGURED": "true",
            "MSWEA_COST_TRACKING": "ignore_errors",
            # its global .env (which may hold provider keys) is per trial: the user's is never loaded
            "MSWEA_GLOBAL_CONFIG_DIR": str(workspace / ".robouse" / "mini-config"),
        }
    )
    cmd = [
        exe,
        "-y",
        "--exit-immediately",
        "-l",
        "0",
        "-m",
        f"openai/{gw.model}",
        "-t",
        PROMPT_PREFIX + prompt,
        "-o",
        str(workspace / ".robouse" / "mini_traj.json"),
    ]
    return _gateway_launch(gw, ref, cmd, env)


def _task_language(task) -> str:
    """The instruction a VLA gets: the source benchmark's own language instruction, else the task description."""
    return str(
        task.metadata.get("language_instruction")
        or task.meta.get("real", {}).get("goal_text")
        or task.spec.get("real", {}).get("goal_text")
        or task.meta.get("task", {}).get("description", "")
    )


def _molmoact2(model, prompt, workspace, task, env) -> Launch:
    url = config.env("ROBOUSE_MOLMOACT2_URL")
    if not url:
        raise RuntimeError("molmoact2 needs ROBOUSE_MOLMOACT2_URL (the URL of a MolmoAct2 policy server)")
    client = workspace / ".robouse" / "molmoact2_client.py"
    client.write_text((Path(__file__).parent / "molmoact2" / "client.py").read_text())
    if config.env("ROBOUSE_MOLMOACT2_TOKEN"):  # the runner passes no credential on its own
        env["ROBOUSE_MOLMOACT2_TOKEN"] = config.env("ROBOUSE_MOLMOACT2_TOKEN")
    env["ROBOUSE_TASK_LANGUAGE"] = _task_language(task)
    m = model or "allenai/MolmoAct2-LIBERO-LeRobot"
    return Launch(["python3", str(client)], env, notes={"model": m, "server": url})


def _vla(model, prompt, workspace, task, env) -> Launch:
    from . import vla

    url = config.env("ROBOUSE_VLA_URL")
    over_file = config.env("ROBOUSE_VLA_POLICY_CONFIG")
    cfg = vla.resolve(model or "openpi/pi05_libero", json.loads(Path(over_file).read_text()) if over_file else {})
    if not url and not cfg.get("url"):
        raise RuntimeError("vla needs ROBOUSE_VLA_URL (the policy server, e.g. ws://gpu-box:8000 for openpi)")
    client = workspace / ".robouse" / "vla_client.py"
    client.write_text(vla.CLIENT.read_text())
    env["ROBOUSE_VLA_CONFIG"] = json.dumps(cfg)
    env["ROBOUSE_VLA_URL"] = url or cfg["url"]
    if config.env("ROBOUSE_VLA_TOKEN"):
        env["ROBOUSE_VLA_TOKEN"] = config.env("ROBOUSE_VLA_TOKEN")
    env["ROBOUSE_TASK_LANGUAGE"] = _task_language(task)
    return Launch(
        [config.env("ROBOUSE_VLA_PYTHON", "python3"), str(client)],
        env,
        notes={"model": cfg["preset"], "wire": cfg["wire"], "server": env["ROBOUSE_VLA_URL"], "provider": "vla"},
    )


def _dream(model, prompt, workspace, task, env) -> Launch:
    from . import dream

    return dream.build(model, prompt, workspace, task, env)


def _jev(model, prompt, workspace, task, env) -> Launch:
    from . import jev

    return jev.build(model, prompt, workspace, task, env)


def _dimcode(model, prompt, workspace, task, env) -> Launch:
    from . import dimcode

    return dimcode.build(model, prompt, workspace, task, env)


def _gemini_cli(model, prompt, workspace, task, env) -> Launch:
    from . import gemini_cli

    return gemini_cli.build(model, prompt, workspace, task, env)


def _antigravity_cli(model, prompt, workspace, task, env) -> Launch:
    from . import antigravity_cli

    return antigravity_cli.build(model, prompt, workspace, task, env)


def _kinex(model, prompt, workspace, task, env) -> Launch:
    from . import kinex

    return kinex.build(model, prompt, workspace, task, env)


def _show_harness(model, prompt, workspace, task, env) -> Launch:
    from . import show_harness

    return show_harness.build(model, prompt, workspace, task, env)


def _aspire(model, prompt, workspace, task, env) -> Launch:
    from . import aspire

    return aspire.build("aspire", model, prompt, workspace, task, env)


def _aspire_codex(model, prompt, workspace, task, env) -> Launch:
    from . import aspire

    return aspire.build("aspire-codex", model, prompt, workspace, task, env)


def _program(model, prompt, workspace, task, env) -> Launch:
    from . import program

    return program.build("program", model, prompt, workspace, task, env)


def _program_codex(model, prompt, workspace, task, env) -> Launch:
    from . import program

    return program.build("program-codex", model, prompt, workspace, task, env)


# harnesses whose trial needs more agent time than a task's own limit when --timeout is not given: an ASPIRE campaign
# for one task (practice episodes, a verifier, then Stage 2)
MIN_TIMEOUT_S = {"aspire": 4 * 3600.0, "aspire-codex": 4 * 3600.0, "program": 2 * 3600.0, "program-codex": 2 * 3600.0}
# harnesses whose scored episode stays locked until their own last phase unlocks it: they practise on other episodes
# first, and their top process (the driver of aspire and program) gets the unlock token on its stdin before it starts
# the agent
LOCKED_HARNESSES = ("aspire", "aspire-codex", "program", "program-codex")


HARNESSES: dict[str, Builder] = {
    "oracle": _oracle,
    "noop": _noop,
    "claude-code": _claude_code,
    "codex": _codex,
    "gemini-cli": _gemini_cli,
    "antigravity-cli": _antigravity_cli,
    "mini-swe-agent": _mini_swe_agent,
    "molmoact2": _molmoact2,
    "vla": _vla,
    "dream": _dream,
    "jev": _jev,
    "dimcode": _dimcode,
    "kinex": _kinex,
    "show-harness": _show_harness,
    "aspire": _aspire,
    "aspire-codex": _aspire_codex,
    "program": _program,
    "program-codex": _program_codex,
}


def plugin(harness: str) -> Callable | None:
    """The builder a `robouse.harnesses` entry point registers under `harness`, or None."""
    from importlib.metadata import entry_points

    return next((ep.load() for ep in entry_points(group="robouse.harnesses") if ep.name == harness), None)


def base_of(harness: str) -> str:
    """The built-in harness that `harness` runs: itself when built in; for a plugin, the harness its builder names in a
    `robouse_base` attribute (e.g. claude-code, for a plugin that extends claude-code's launch), else the plugin's own
    name. The trial's model and image input are planned as for that harness (runner/trial.py image_input_plan). Raises
    ValueError when a plugin names a harness that is not built in."""
    if harness in HARNESSES:
        return harness
    base = getattr(plugin(harness), "robouse_base", None)
    if base is None:
        return harness
    if base not in HARNESSES:
        raise ValueError(f"harness {harness!r} names robouse_base {base!r}, which is not a built-in harness")
    return base


def build(harness: str, model: str, prompt: str, workspace: Path, task, base_env: dict) -> Launch:
    """The launch for one trial. Raises KeyError for an unknown harness, ValueError for a legacy name or a missing
    model, and RuntimeError for missing credentials."""
    from . import models

    if why := models.legacy_refusal(harness):  # claude-code-glm etc.: names of recorded trials only
        raise ValueError(why)
    framing = base_env.get(ROBOT_FRAMING_ENV, "simulated")
    if why := robot_framing_refusal(harness, framing):
        raise ValueError(why)
    env = dict(base_env)
    fn = HARNESSES.get(harness)
    if fn is None:
        fn = plugin(harness)
        if fn is None:
            raise KeyError(f"unknown harness {harness!r}; harnesses: {', '.join(HARNESSES)}")
        for k in PRIVATE_ENV:
            env.pop(k, None)
        launch = fn(harness, model, prompt, workspace, task, env)
    else:
        launch = fn(model, prompt, workspace, task, env)
    if framing == "real":
        if base_of(harness) in ("program", "program-codex"):
            # The driver already persisted its inner command; program.build frames it before writing.
            text = launch.config.get("prompt", "")
            if not text.startswith("You are writing a program that controls a real robot."):
                raise RuntimeError(f"{harness} did not apply real robot framing to its program prompt")
        else:
            found = False
            for i, arg in enumerate(launch.cmd):
                if arg.startswith("You are controlling a simulated robot."):
                    launch.cmd[i] = frame_prompt(arg, framing)
                    found = True
                elif arg.startswith("You are controlling a real robot."):
                    found = True  # a base builder (possibly through a plugin) already framed it
            if not found:
                raise RuntimeError(f"{harness}: expected simulated robot prompt phrase not found")
            if isinstance(launch.config.get("prompt"), str):
                if not launch.config["prompt"].startswith("You are controlling a real robot."):
                    launch.config["prompt"] = frame_prompt(launch.config["prompt"], framing)
    for k in (*PRIVATE_ENV, EFFORT_ENV, ROBOT_FRAMING_ENV, MAX_TURNS_ENV, RESUME_ENV, RESUME_HOME_ENV):
        launch.env.pop(k, None)
    if resume := base_env.get(RESUME_ENV):  # a plan-prefill execute phase: the agent continues the plan's session
        resumed = _flag(launch.cmd, "--resume") or _flag(launch.cmd, "--conversation") or launch.config.get("resume")
        if resumed != resume:
            raise RuntimeError(f"{harness} did not resume the plan phase's session")
    if turns := base_env.get(MAX_TURNS_ENV):
        check_max_turns(harness, launch, int(turns))
    # a harness whose top process is a driver (program) records the effort it passed to its agent in its config
    passed = _flag(launch.cmd, "--effort") or launch.config.get("effort")
    if (effort := base_env.get(EFFORT_ENV)) and passed != effort:
        raise RuntimeError(f"{harness} did not pass reasoning effort {effort!r} to its agent")
    return launch


def check_max_turns(harness: str, launch: Launch, turns: int) -> None:
    """Make sure the launch runs its agent with the trial's turn cap, and record it in config.json (`max_turns`,
    `max_turns_method`, `max_turns_enforced`). Claude Code agents carry `--max-turns` (the top command, or a driver's
    `agent_cmd`); a Codex agent carries the runner's turn cap (`Launch.turn_cap`, turncap.py), enforced through Codex's
    model-request hooks or, without them, counted from its --json stream (not enforced: approximate, and the request
    after the cap has been sent); an agy agent (antigravity-cli) carries it the same way, enforced by agy's
    PreInvocation hook; anything else that runs an agent without the cap is refused."""
    from . import turncap

    top = Path(str(launch.cmd[0])).name if launch.cmd else ""
    if top in ("claude", "codex"):
        agent, passed = ("claude-code" if top == "claude" else "codex"), _flag(launch.cmd, "--max-turns")
    else:  # a driver (program, aspire) records the agent it starts and that agent's cap
        agent, passed = launch.config.get("agent"), launch.config.get("agent_max_turns")
    if agent == "claude-code":
        if passed is None or int(passed) != turns:
            raise RuntimeError(f"{harness} did not pass --max-turns {turns} to Claude Code")
        method = "claude-code --max-turns"
    elif agent == "codex":
        tc = launch.turn_cap
        if tc is None or tc.cap != turns:
            raise RuntimeError(f"{harness} did not give its Codex agent the turn cap {turns}")
        if top == "codex" and tc.method == turncap.METHOD_HOOKS and turncap.BYPASS_TRUST not in launch.cmd:
            raise RuntimeError(f"{harness} did not let Codex run the turn cap's hooks ({turncap.BYPASS_TRUST})")
        method = tc.method
        launch.config.update(turncap.describe(tc))
    elif agent == "antigravity-cli":
        from .antigravity_cli import METHOD

        tc = launch.turn_cap
        if tc is None or tc.cap != turns or passed is None or int(passed) != turns:
            raise RuntimeError(f"{harness} did not give its agy agent the turn cap {turns}")
        method = METHOD
    else:
        raise RuntimeError(f"{harness} cannot enforce an agent turn cap (--max-turns {turns})")
    launch.config["max_turns"] = turns
    launch.config["max_turns_method"] = method
    launch.config["max_turns_enforced"] = method in ("claude-code --max-turns", turncap.METHOD_HOOKS, "agy-hooks")


def prompt_to_stdin(cmd: list[str]) -> tuple[list[str], str | None]:
    """A Claude Code command without its `-p` prompt argument, and the prompt, which the caller writes to the agent's
    stdin (`claude -p` reads its prompt there when none is given). The prompt then never appears in the agent's
    command line, so a process match in the agent's own shell (`pkill -f "robo-dev run"`) cannot hit the agent itself:
    a Code trial killed its own Claude Code that way (exit 143). Applied last, where the process starts, because
    framing, the interface swap and MCP flags rewrite the prompt argument in place before then. Other commands are
    returned unchanged with None."""
    if not cmd or Path(str(cmd[0])).name != "claude" or "-p" not in cmd:
        return cmd, None
    i = cmd.index("-p")
    if i + 1 >= len(cmd) or str(cmd[i + 1]).startswith("--"):
        return cmd, None
    return [*cmd[: i + 1], *cmd[i + 2 :]], str(cmd[i + 1])


def claude_prompt(cmd: list[str], programs: tuple[str, ...] = ("claude", "agy")) -> str | None:
    """The `-p` prompt argument of the Claude Code (or agy) command inside `cmd` (bare, behind agy's terminal driver, or
    wrapped in the sandbox), or None."""
    i = next((j for j, a in enumerate(cmd) if Path(str(a)).name in programs), None)
    if i is None or "-p" not in cmd[i:]:
        return None
    k = cmd.index("-p", i)
    return None if k + 1 >= len(cmd) or str(cmd[k + 1]).startswith("--") else str(cmd[k + 1])


def _flag(cmd: list[str], name: str) -> str | None:
    """The value after the last `name` in a command, or None."""
    i = max((j for j, a in enumerate(cmd[:-1]) if a == name), default=None)
    return None if i is None else cmd[i + 1]


def effort_refusal(harness: str, effort: str | None) -> str | None:
    """Why `harness` cannot run at reasoning effort `effort`, or None (also None when no effort is asked for)."""
    if not effort:
        return None
    if effort not in EFFORT_LEVELS:
        return f"--reasoning-effort must be one of {', '.join(EFFORT_LEVELS)}, not {effort!r}"
    try:
        base = base_of(harness)
    except ValueError as e:
        return str(e)
    if base not in EFFORT_HARNESSES:
        return (
            f"--reasoning-effort applies to {', '.join(EFFORT_HARNESSES)} (and plugins that extend it), not {harness}"
        )
    return None


def robot_framing_refusal(harness: str, framing: str = "simulated") -> str | None:
    """Refuse a recorded framing that the harness cannot apply."""
    if framing not in ROBOT_FRAMINGS:
        return f"--robot-framing must be one of {', '.join(ROBOT_FRAMINGS)}, not {framing!r}"
    if framing == "simulated":
        return None
    try:
        base = base_of(harness)
    except ValueError as e:
        return str(e)
    if base not in ROBOT_FRAMING_HARNESSES:
        return f"--robot-framing real applies to {', '.join(ROBOT_FRAMING_HARNESSES)} (and plugins that extend them), not {harness}"
    return None


def frame_prompt(text: str, framing: str = "simulated", *, program: bool = False) -> str:
    """Change exactly the opening robot phrase; the default is byte-identical."""
    if framing == "simulated":
        return text
    if framing != "real":
        raise ValueError(f"unknown robot framing {framing!r}")
    old = "a program that controls a simulated robot." if program else "You are controlling a simulated robot."
    new = old.replace("simulated", "real")
    if old not in text:
        raise ValueError(f"expected prompt phrase {old!r} not found for real robot framing")
    return text.replace(old, new, 1)
