"""The antigravity-cli harness (Google's Antigravity CLI, `agy`, on a Google Account subscription): its refusal of API
keys and Application Default Credentials, the designated login and its account check, the per-trial home (a private
copy of the login, the trial's settings, config and hooks, read-only to the agent) and the sandbox's deny list, the
PreToolUse and PreInvocation hooks (tool allowlist and turn cap), the pseudo-terminal driver (agy's print mode without
a terminal, stray output, a hang), the stream-json trajectory and error result, and whole trials with a stand-in `agy`
program: one that ends the episode, one stopped at the turn cap, one stopped at the wall clock. No request leaves this
machine and no real agy runs."""

from __future__ import annotations

import base64
import json
import os
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

from robouse import harnesses
from robouse.harnesses import EFFORT_ENV, MAX_TURNS_ENV, ROBOT_FRAMING_ENV
from robouse.harnesses import antigravity_cli as agy

ROOT = Path(__file__).resolve().parents[1]
VISION = ROOT / "tasks" / "vision" / "arc-gravity-vision"
ACCOUNT = "robot.tester@example.com"
SECRET = "ya29.not-a-real-access-token"
REFRESH = "1//not-a-real-refresh-token"


def _jwt(claims: dict) -> str:
    enc = lambda d: base64.urlsafe_b64encode(json.dumps(d).encode()).rstrip(b"=").decode()
    return f"{enc({'alg': 'none'})}.{enc(claims)}.sig"


def _login(home: Path, token: dict) -> Path:
    (home / agy.TOKEN).parent.mkdir(parents=True, exist_ok=True)
    (home / agy.TOKEN).write_text(json.dumps(token))
    (home / agy.SCOPE).parent.mkdir(parents=True, exist_ok=True)
    (home / agy.SCOPE).write_text("user-scope")
    return home


TOKEN = {"access_token": SECRET, "refresh_token": REFRESH, "id_token": _jwt({"email": ACCOUNT}), "expiry": "x"}


# A stand-in for agy. It insists on a terminal (as agy's print mode may hang without one), checks what the harness gave
# it, runs its hooks as agy does (PreToolUse before each tool, PreInvocation before each model request), ends the
# episode with `robo done` unless FAKE_AGY_TURNS asks for more model requests than that, and prints stream-json with
# terminal noise around it (colour codes, CRLF line ends, a line that is not JSON).
FAKE_AGY = r'''#!/usr/bin/env python3
import json, os, subprocess, sys, time
args = sys.argv[1:]
if args == ["--version"]:
    print("1.5.20")
    sys.exit(0)
if not (os.isatty(0) and os.isatty(1)):
    time.sleep(3600)  # the print-mode hang without a terminal
home = os.environ["HOME"]
hooks = json.load(open(os.path.join(home, ".gemini", "config", "hooks.json")))["robouse"]
settings = json.load(open(os.path.join(home, ".gemini", "antigravity-cli", "settings.json")))
mode = os.environ.get("FAKE_AGY_MODE", "done")
def hook(event, payload):
    entry = hooks[event][0]
    cmd = entry["hooks"][0]["command"] if "hooks" in entry else entry["command"]
    out = subprocess.run(cmd, shell=True, input=json.dumps(payload), capture_output=True, text=True).stdout
    return json.loads(out or "{}")
def emit(ev):
    sys.stdout.write("\x1b[2K\r" + json.dumps(ev) + "\r\n")
    sys.stdout.flush()
emit({"event": "init", "cwd": os.getcwd(), "tools": [], "permission_mode": "always-proceed",
      "model": args[args.index("--model") + 1]})
sys.stdout.write("\x1b[32mSigning in as a test account\x1b[0m\r\n")
sys.stdout.flush()
prompt = args[args.index("-p") + 1]
emit({"event": "step_update", "conversation_id": "c", "step_index": 0, "state": "DONE", "step_type": "user_input",
      "text_delta": prompt})
if mode == "hang":
    time.sleep(3600)
facts = {
    "model": args[args.index("--model") + 1],
    "effort": args[args.index("--effort") + 1] if "--effort" in args else None,
    "tty": os.isatty(0) and os.isatty(1),
    "home": home.endswith(os.path.join(".robouse", "agy-home")),
    "token": os.path.isfile(os.path.join(home, ".gemini", "antigravity-cli", "antigravity-oauth-token")),
    "no_credits": settings["useG1Credits"] is False and settings["modelProvider"] == "",
    "keys": sorted(k for k in os.environ if k.startswith(("GEMINI", "GOOGLE", "AGY", "ROBOUSE_AGY"))),
    "web_denied": hook("PreToolUse", {"toolCall": {"name": "search_web", "args": {}}})["decision"],
}
step, turns = 1, int(os.environ.get("FAKE_AGY_TURNS", "1"))
for n in range(1000):
    if mode == "slow":
        time.sleep(1)
    out = hook("PreInvocation", {"invocationNum": n, "initialNumSteps": step})
    if out.get("terminationBehavior") == "terminate":
        msg = out["injectSteps"][0]["errorMessage"]["userMessage"]
        emit({"event": "result", "conversation_id": "c", "status": "ERROR", "error": {"message": msg},
              "num_turns": n, "usage": {"input_tokens": 10, "output_tokens": 5}})
        sys.exit(1)
    emit({"event": "step_update", "conversation_id": "c", "step_index": step, "state": "ACTIVE",
          "step_type": "agent_response", "text_delta": json.dumps(facts) if n == 0 else "again"})
    emit({"event": "step_update", "conversation_id": "c", "step_index": step, "state": "DONE",
          "step_type": "agent_response", "usage": {"input_tokens": 100, "output_tokens": 20}})
    step += 1
    last = n + 1 >= turns and mode == "done"
    cmd = "robo done stub" if last else "robo info"
    assert hook("PreToolUse", {"toolCall": {"name": "run_command", "args": {"CommandLine": cmd}}})["decision"] == "allow"
    info = {"name": "run_command", "parameters": {"CommandLine": cmd}}
    emit({"event": "step_update", "conversation_id": "c", "step_index": step, "state": "ACTIVE", "step_type": "tool",
          "tool_name": "run_command", "tool_info": info})
    res = subprocess.run(cmd.split(), capture_output=True, text=True)
    emit({"event": "step_update", "conversation_id": "c", "step_index": step, "state": "DONE", "step_type": "tool",
          "tool_name": "run_command", "tool_info": {**info, "output": res.stdout[-2000:]}})
    step += 1
    if last:
        break
emit({"event": "result", "conversation_id": "c", "status": "SUCCESS", "response": "done", "num_turns": n + 1,
      "usage": {"input_tokens": 1000, "output_tokens": 200, "thinking_tokens": 300, "cache_read_tokens": 400}})
'''


@pytest.fixture
def agy_env(tmp_path, monkeypatch) -> Path:
    """A stand-in `agy` on PATH, a designated login for ACCOUNT, and no API keys; returns the login home."""
    for var in (*agy.API_KEY_VARS, "GOOGLE_APPLICATION_CREDENTIALS", "ROBOUSE_AGY_BIN", "ROBOUSE_AGY_STALL_S"):
        monkeypatch.delenv(var, raising=False)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    exe = bin_dir / "agy"
    exe.write_text(FAKE_AGY)
    exe.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    login = _login(tmp_path / "agy-login", TOKEN)
    monkeypatch.setenv(agy.HOME_VAR, str(login))
    monkeypatch.setenv(agy.ACCOUNT_VAR, ACCOUNT)
    return login


def _base(tmp_path: Path, **extra: str) -> dict:
    return {"PATH": os.environ["PATH"], "_ROBOUSE_TRIAL_DIR": str(tmp_path), "_ROBOUSE_IMAGE_INPUT": "1", **extra}


# ---- credentials ----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("var", agy.API_KEY_VARS)
def test_an_api_key_or_adc_is_refused(agy_env, monkeypatch, tmp_path, var) -> None:
    monkeypatch.setenv(var, "not-a-real-key")
    with pytest.raises(RuntimeError, match=f"never on API keys.*unset {var}"):
        harnesses.build("antigravity-cli", "", "TASK", tmp_path / "ws", None, _base(tmp_path))
    assert agy.main([]) == 2


def test_the_account_is_verified_and_no_token_is_shown(agy_env, monkeypatch, tmp_path, capsys) -> None:
    assert agy.verify_account(online=False) == (agy_env, "token file")
    assert agy.main(["--offline"]) == 0
    assert "ok:" in capsys.readouterr().out
    monkeypatch.setenv(agy.ACCOUNT_VAR, "someone.else@example.com")
    with pytest.raises(RuntimeError, match="different Google Account.*never switches accounts") as e:
        agy.verify_account(online=False)
    assert ACCOUNT not in str(e.value) and SECRET not in str(e.value)
    assert agy.main(["--offline"]) == 1
    assert SECRET not in capsys.readouterr().err
    monkeypatch.setenv(agy.ACCOUNT_VAR, ACCOUNT.upper())  # an email's case does not matter
    agy.verify_account(online=False)
    # a token file that names no account: unverified, refused (online, the userinfo endpoint would be asked)
    _login(agy_env, {"access_token": SECRET})
    with pytest.raises(RuntimeError, match="cannot verify which Google Account"):
        agy.verify_account(online=False)
    _login(agy_env, {"token": {"email": ACCOUNT}})  # an email field anywhere in it
    agy.verify_account(online=False)
    monkeypatch.setattr(agy, "_userinfo_email", lambda tok, timeout=15.0: ACCOUNT if tok == SECRET else None)
    _login(agy_env, {"access_token": SECRET})
    assert agy.verify_account() == (agy_env, "userinfo")
    monkeypatch.delenv(agy.ACCOUNT_VAR)
    with pytest.raises(RuntimeError, match="needs ROBOUSE_AGY_ACCOUNT"):
        agy.verify_account()
    monkeypatch.setenv(agy.HOME_VAR, str(tmp_path / "nowhere"))
    with pytest.raises(RuntimeError, match="no agy login under ROBOUSE_AGY_HOME"):
        agy.verify_account()
    monkeypatch.delenv(agy.HOME_VAR)
    with pytest.raises(RuntimeError, match="needs ROBOUSE_AGY_HOME"):
        agy.verify_account()


# ---- the launch -----------------------------------------------------------------------------------------------------


def test_the_launch_has_its_own_home_settings_hooks_and_deny_list(agy_env, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", "/x.json")
    ws = tmp_path / "ws"
    (ws / ".robouse").mkdir(parents=True)
    base = _base(tmp_path, **{MAX_TURNS_ENV: "7", EFFORT_ENV: "high", ROBOT_FRAMING_ENV: "real"})
    base.update({"GOOGLE_APPLICATION_CREDENTIALS": "/x.json", "AGY_SOMETHING": "1", "DBUS_SESSION_BUS_ADDRESS": "u"})
    launch = harnesses.build("antigravity-cli", "", "TASK", ws, None, base)
    home = ws / ".robouse" / "agy-home"
    driver = home / "robouse-agy-driver.py"
    assert launch.cmd[:5] == [sys.executable, "-I", str(driver), str(float(agy.DEFAULT_STALL_S)), "--"]
    rest = launch.cmd[5:]
    assert Path(rest[0]).name == "agy" and rest[1] == "-p"
    assert rest[2].startswith("You are controlling a real robot.") and rest[2].endswith("TASK")  # framed
    assert rest[3:] == [
        "--output-format",
        "stream-json",
        "--dangerously-skip-permissions",
        "--disable-slash-commands",
        "--model",
        "gemini-4-neon",
        "--effort",
        "high",
    ]
    env = launch.env
    assert env["HOME"] == str(home) and env["XDG_CONFIG_HOME"] == str(home / ".config")
    assert not any(k.startswith(("_ROBOUSE", "AGY_", "GOOGLE_", "GEMINI_", "DBUS_", "ROBOUSE_AGY")) for k in env)
    # the private copy of the login: the two files only, 0600, and nothing else of the designated home
    for rel in (agy.TOKEN, agy.SCOPE):
        assert (home / rel).read_bytes() == (agy_env / rel).read_bytes()
        assert stat.S_IMODE((home / rel).stat().st_mode) == 0o600
    settings = json.loads((home / ".gemini" / "antigravity-cli" / "settings.json").read_text())
    assert settings == agy.SETTINGS and settings["useG1Credits"] is False and settings["modelProvider"] == ""
    assert {"read_url(*)", "execute_url(*)", "mcp(*)"} <= set(settings["permissions"]["deny"])
    assert json.loads((home / ".gemini" / "config" / "config.json").read_text())["plugins"]["swarm"]["enabled"] is False
    hooks = json.loads((home / ".gemini" / "config" / "hooks.json").read_text())["robouse"]
    assert set(hooks) == {"PreInvocation", "PreToolUse"} and hooks["PreToolUse"][0]["matcher"] == ".*"
    # the agent may read its settings, hooks and scripts, never change them; the designated login is denied
    ro = {Path(p) for p in launch.read_only}
    assert {home / ".gemini" / "config" / "hooks.json", driver, home / "robouse-hook.py", ws / ".agents"} <= ro
    assert home / ".gemini" / "antigravity-cli" / "settings.json" in ro
    assert set(launch.deny) == {agy_env / ".gemini", agy_env / ".config" / "antigravity"}
    assert launch.config["max_turns"] == 7 and launch.config["max_turns_method"] == "agy-hooks"
    assert launch.config["max_turns_enforced"] is True and launch.config["effort"] == "high"
    assert launch.notes == {"model": "gemini-4-neon", "agy_version": "1.5.20", "account_verified_by": "token file"}
    assert launch.turn_cap is not None and launch.turn_cap.cap == 7
    text = json.dumps(launch.cmd) + json.dumps(launch.env) + json.dumps(launch.config) + json.dumps(launch.notes)
    assert SECRET not in text and REFRESH not in text and ACCOUNT not in text


def test_models_and_harness_lists(agy_env, tmp_path) -> None:
    from robouse.harnesses import models
    from robouse.runner.trial import image_input_plan

    assert harnesses.effort_refusal("antigravity-cli", "max") is None
    assert harnesses.robot_framing_refusal("antigravity-cli", "real") is None
    plan = image_input_plan("antigravity-cli", "antigravity/gemini-4-carbon")
    assert (plan["model"], plan["image_input"]) == ("antigravity/gemini-4-carbon", True)
    assert image_input_plan("antigravity-cli", "")["model"] == "gemini-4-neon"
    with pytest.raises(ValueError, match="only the models of the Antigravity subscription"):
        image_input_plan("antigravity-cli", "gemini/gemini-4-argon")
    assert models.canonical("antigravity-cli", "antigravity/gemini-4-neon") == ("antigravity-cli", "gemini-4-neon")
    with pytest.raises(ValueError, match="no MCP client"):
        from robouse.harnesses import interface

        interface.check("antigravity-cli", "mcp")


def test_the_sandbox_and_agent_environment_never_hold_the_login(agy_env, monkeypatch) -> None:
    from robouse.runner import sandbox, trial

    denied = sandbox.home_denied()
    assert str(agy_env / ".gemini") in denied and str(agy_env / ".config" / "antigravity") in denied
    assert str(Path.home() / ".config" / "antigravity") in denied and str(Path.home() / ".gemini") in denied
    environ = {
        "ROBOUSE_AGY_HOME": str(agy_env),
        "ROBOUSE_AGY_ACCOUNT": ACCOUNT,
        "GEMINI_API_KEY": "k",
        "GOOGLE_API_KEY": "k",
        "GOOGLE_GENAI_API_KEY": "k",
        "PATH": "/bin",
    }
    assert trial.agent_env(environ) == {"PATH": "/bin"}


# ---- hooks and the turn cap -----------------------------------------------------------------------------------------


def _hook(home: Path, event: str, payload: dict, cap: int = 3) -> dict:
    hook, log = home / "hook.py", home / agy.HOOK_LOG
    hook.write_text(agy.HOOK_SOURCE)
    cmd = agy.hooks_json(hook, cap, log)["robouse"][event][0]
    cmd = cmd["hooks"][0]["command"] if "hooks" in cmd else cmd["command"]
    out = subprocess.run(cmd, shell=True, input=json.dumps(payload), capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def test_hooks_allow_only_the_shell_and_file_tools_and_stop_at_the_cap(tmp_path) -> None:
    for name in agy.TOOLS:
        assert _hook(tmp_path, "PreToolUse", {"toolCall": {"name": name}}) == {"decision": "allow"}
    for name in ("search_web", "read_url_content", "invoke_subagent", "browser_click", "mcp_x_y", "ask_question"):
        assert _hook(tmp_path, "PreToolUse", {"toolCall": {"name": name}})["decision"] == "deny"
    tc = agy.AgyTurnCap(3, tmp_path / agy.HOOK_LOG)
    for n in range(3):  # model requests 1..3 go ahead
        assert _hook(tmp_path, "PreInvocation", {"invocationNum": n}) == {}
    assert tc.poll(0) is False and tc.invocations == 3 and not tc.reached
    out = _hook(tmp_path, "PreInvocation", {"invocationNum": 3})  # the 4th is stopped before it is sent
    assert out["terminationBehavior"] == "terminate"
    assert agy.CAP_MARKER in out["injectSteps"][0]["errorMessage"]["userMessage"]
    assert tc.poll(0) is False and tc.reached and tc.reached_by == "agy-hooks"  # agy stops itself first
    tc.reached_at -= 11
    assert tc.poll(0) is True  # still running 10 s on: the runner stops it
    rec = tc.record()
    assert rec["max_turns"] == 3 and rec["reached"] and rec["model_requests_started"] == 4
    assert len(rec["denied_tools"]) == 6


def test_the_stream_backs_up_hooks_that_never_fire(tmp_path) -> None:
    stream = tmp_path / "stdout.jsonl"
    rows = [
        {"event": "step_update", "conversation_id": "c", "step_index": i, "step_type": "agent_response", "state": s}
        for i in range(4)
        for s in ("ACTIVE", "DONE")
    ]
    stream.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tc = agy.AgyTurnCap(3, tmp_path / agy.HOOK_LOG)
    tc.stream = stream
    assert tc.poll(0) is True and tc.reached_by == "json-stream (hooks never fired)" and tc.responses == 4


# ---- the pseudo-terminal driver -------------------------------------------------------------------------------------


def _driver(tmp_path: Path, program: str, stall: float = 0, timeout: float = 60) -> subprocess.CompletedProcess:
    drv, prog = tmp_path / "driver.py", tmp_path / "prog.py"
    drv.write_text(agy.DRIVER_SOURCE)
    prog.write_text(program)
    return subprocess.run(
        [sys.executable, "-I", str(drv), str(stall), "--", sys.executable, str(prog)],
        capture_output=True,
        timeout=timeout,
        stdin=subprocess.DEVNULL,
    )


def test_the_driver_gives_agy_a_terminal_and_keeps_only_its_events(tmp_path) -> None:
    prog = r"""
import json, os, sys
assert os.isatty(0) and os.isatty(1) and os.isatty(2)
sys.stdout.write("\x1b[1mhello\x1b[0m\r\n")
sys.stdout.write("\x1b[2K\r" + json.dumps({"event": "init", "model": "m"}) + "\r\n")
sys.stdout.write(json.dumps({"not": "an event"}) + "\n")
sys.stdout.write(json.dumps({"event": "result", "status": "SUCCESS"}) + "\n")
sys.exit(3)
"""
    out = _driver(tmp_path, prog)
    events = [json.loads(line) for line in out.stdout.decode().splitlines()]
    assert [e["event"] for e in events] == ["init", "result"] and all("robouse_t" in e for e in events)
    assert b"hello" in out.stderr and b'"not"' in out.stderr and b"\x1b" not in out.stderr
    assert out.returncode == 3


def test_the_driver_stops_a_silent_agy(tmp_path) -> None:
    t0 = time.time()
    out = _driver(tmp_path, "import time\nprint('{\"event\": \"init\"}', flush=True)\ntime.sleep(600)\n", stall=2)
    assert out.returncode == 124 and time.time() - t0 < 30
    assert b"printed nothing for 2 s" in out.stderr


def test_a_terminal_is_what_the_stand_in_needs(tmp_path) -> None:
    """Without the driver the stand-in hangs, as agy's print mode may: the driver is what makes it run."""
    exe = tmp_path / "agy"
    exe.write_text(FAKE_AGY)
    exe.chmod(0o755)
    with pytest.raises(subprocess.TimeoutExpired):
        subprocess.run([str(exe), "-p", "x"], capture_output=True, timeout=3, stdin=subprocess.DEVNULL)


# ---- the trajectory and the result ----------------------------------------------------------------------------------


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_an_agy_error_result_is_a_harness_failure(tmp_path) -> None:
    from robouse.core.protocol import RUNNER_PREFIX
    from robouse.runner.trial import _harness_error

    init = {"event": "init", "model": "gemini-4-neon"}
    error = {"event": "result", "status": "ERROR", "error": {"message": "quota exhausted for this plan"}}
    _write(tmp_path / "agent" / "stdout.jsonl", [init, error])
    episode = {"outcome": "gave_up", "agent_text": f"{RUNNER_PREFIX} agent exited without robo done"}
    assert _harness_error(tmp_path, "antigravity-cli", 0, episode) == (
        "AgentError: the antigravity-cli harness reported an error without ending the episode "
        "(quota exhausted for this plan)"
    )
    ok = {"event": "result", "status": "SUCCESS"}
    _write(tmp_path / "agent" / "stdout.jsonl", [init, ok])
    assert _harness_error(tmp_path, "antigravity-cli", 0, episode) is None
    _write(tmp_path / "agent" / "stdout.jsonl", [init, ok, error])  # a second result line is not trusted
    assert _harness_error(tmp_path, "antigravity-cli", 0, episode) is None


def test_agy_stream_json_becomes_a_trajectory(tmp_path) -> None:
    from robouse.runner import atif

    rows = [
        {"event": "init", "model": "gemini-4-neon", "robouse_t": 1.0},
        {
            "event": "step_update",
            "conversation_id": "c",
            "step_index": 0,
            "step_type": "user_input",
            "state": "DONE",
            "text_delta": "do it",
        },
        {
            "event": "step_update",
            "conversation_id": "c",
            "step_index": 1,
            "step_type": "agent_response",
            "state": "ACTIVE",
            "text_delta": "Look",
            "robouse_t": 2.0,
        },
        {
            "event": "step_update",
            "conversation_id": "c",
            "step_index": 1,
            "step_type": "agent_response",
            "state": "DONE",
            "text_delta": "ing.",
        },
        {
            "event": "step_update",
            "conversation_id": "c",
            "step_index": 2,
            "step_type": "tool",
            "state": "ACTIVE",
            "tool_info": {"name": "run_command", "parameters": {"CommandLine": "robo observe"}},
            "robouse_t": 3.0,
        },
        {
            "event": "step_update",
            "conversation_id": "c",
            "step_index": 2,
            "step_type": "tool",
            "state": "DONE",
            "tool_info": {"name": "run_command", "parameters": {"CommandLine": "robo observe"}, "output": "ok"},
            "robouse_t": 4.0,
        },
        {
            "event": "step_update",
            "conversation_id": "c",
            "step_index": 3,
            "step_type": "tool",
            "state": "DONE",
            "tool_info": {"name": "view_file", "parameters": {}, "error": {"type": "E", "message": "no such file"}},
        },
        {
            "event": "result",
            "status": "SUCCESS",
            "num_turns": 1,
            "usage": {"input_tokens": 50, "output_tokens": 7, "thinking_tokens": 3, "cache_read_tokens": 20},
        },
    ]
    steps, meta = atif._parse_agy(rows, tmp_path)
    assert [s["source"] for s in steps] == ["user", "agent"]
    assert steps[0]["message"] == "do it" and steps[1]["message"] == "Looking."
    a, b = steps[1]["calls"]
    assert (a["name"], a["command"], a["output"], a["is_error"]) == ("run_command", "robo observe", "ok", False)
    assert (a["epoch_start"], a["epoch_end"]) == (3.0, 4.0)
    assert (b["name"], b["output"], b["is_error"]) == ("view_file", "no such file", True)
    fm = atif._agy_final(meta)
    assert fm["total_prompt_tokens"] == 50 and fm["total_completion_tokens"] == 10 and fm["total_cached_tokens"] == 20


# ---- whole trials ---------------------------------------------------------------------------------------------------


def _trial(job: Path, **kw) -> tuple[dict, Path]:
    pytest.importorskip("mujoco")
    from robouse.runner import run_trial
    from robouse.tasks import load_task

    res = run_trial(load_task(VISION), "antigravity-cli", "", job, **kw)
    return res, job / res["trial"]


def test_a_whole_antigravity_cli_trial(agy_env, monkeypatch, tmp_path) -> None:
    """robouse run's whole path with the stand-in agy: real framing, effort and the protocol's turn cap, the
    pseudo-terminal, the episode, the trajectory and the record (no gateway, no spend cap: a subscription)."""
    monkeypatch.setenv("ROBOUSE_SANDBOX", "0")  # the stand-in lives in tmp_path; the sandbox has its own tests
    res, d = _trial(tmp_path / "job", timeout=120, reasoning_effort="medium", robot_framing="real", max_turns=400)
    assert res["exception"] is None and res["outcome"] == "done", res
    cfg, result = (json.loads((d / f).read_text()) for f in ("config.json", "result.json"))
    assert (cfg["harness"], cfg["model"], cfg["image_input"]) == ("antigravity-cli", "gemini-4-neon", True)
    assert cfg["max_turns"] == 400 and cfg["harness_config"]["max_turns_method"] == "agy-hooks"
    traj = json.loads((d / "agent" / "trajectory.json").read_text())
    agent_steps = [s for s in traj["steps"] if s["source"] == "agent"]
    facts = json.loads(agent_steps[0]["message"])
    assert facts == {
        "model": "gemini-4-neon",
        "effort": "medium",
        "tty": True,
        "home": True,
        "token": True,
        "no_credits": True,
        "keys": [],
        "web_denied": "deny",
    }
    assert traj["steps"][0]["message"].startswith("You are controlling a real robot.")
    assert result["turn_cap"]["reached"] is False and result["turn_cap"]["denied_tools"] == ["search_web"]
    everything = "".join(p.read_text(errors="replace") for p in d.rglob("*") if p.is_file() and p.stat().st_size < 1e7)
    assert SECRET not in everything and REFRESH not in everything
    assert not (d / "agent" / "workspace").exists() or not any((d / "agent" / "workspace").rglob("*oauth-token"))


def test_a_trial_stops_at_the_turn_cap(agy_env, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("ROBOUSE_SANDBOX", "0")
    monkeypatch.setenv("FAKE_AGY_TURNS", "50")  # it would go on far past the cap
    res, d = _trial(tmp_path / "job", timeout=120, max_turns=3)
    result = json.loads((d / "result.json").read_text())
    assert result["turn_cap"]["reached"] is True and result["turn_cap"]["model_requests_started"] == 4
    assert res["outcome"] != "done" and res["exception"] is None, res  # scored as the model's own result


def test_a_trial_stops_at_the_wall_clock(agy_env, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("ROBOUSE_SANDBOX", "0")
    monkeypatch.setenv("FAKE_AGY_MODE", "slow")
    monkeypatch.setenv("FAKE_AGY_TURNS", "1000")
    t0 = time.time()
    res, d = _trial(tmp_path / "job", timeout=8, max_turns=400)
    assert time.time() - t0 < 90
    result = json.loads((d / "result.json").read_text())
    assert res["outcome"] != "done" and result["turn_cap"]["reached"] is False, res
