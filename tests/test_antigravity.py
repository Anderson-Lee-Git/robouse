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
if args == ["models"]:  # agy refreshes an expired access token in the login under HOME whenever it runs
    tok = os.path.join(os.environ["HOME"], ".gemini", "antigravity-cli", "antigravity-oauth-token")
    data = json.load(open(tok))
    if data.get("access_token") == "expired":
        data["access_token"] = "ya29.refreshed"
        json.dump(data, open(tok, "w"))
    print("gemini-4-neon-medium\tGemini 4 Neon (Medium)")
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
    # as agy 1.5 writes them: the event's fields in an object under its type
    ev = {"event": ev["event"], ev["event"]: {k: v for k, v in ev.items() if k != "event"}}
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


def test_each_trial_refreshes_its_own_copy_of_the_login(agy_env, monkeypatch, tmp_path, capsys) -> None:
    # an expired access token and no account in the file: only a refreshed token tells Google's userinfo who it is
    expired = {"access_token": "expired", "refresh_token": REFRESH}
    _login(agy_env, expired)
    before = (agy_env / agy.TOKEN).read_bytes()
    monkeypatch.setattr(agy, "_userinfo_email", lambda tok, timeout=15.0: ACCOUNT if tok == "ya29.refreshed" else None)
    with pytest.raises(RuntimeError, match="cannot verify"):
        agy.verify_account()  # the designated login as it stands
    homes = []
    for n in range(2):  # two trials, each with its own refreshed copy
        ws = tmp_path / f"ws{n}"
        (ws / ".robouse").mkdir(parents=True)
        launch = harnesses.build("antigravity-cli", "", "TASK", ws, None, _base(tmp_path))
        assert launch.notes["account_verified_by"] == "userinfo"
        home = ws / ".robouse" / "agy-home"
        assert json.loads((home / agy.TOKEN).read_text())["access_token"] == "ya29.refreshed"
        homes.append(home)
    assert homes[0] != homes[1]
    assert (agy_env / agy.TOKEN).read_bytes() == before  # the designated login is never refreshed or written
    assert agy.main([]) == 0 and "ok:" in capsys.readouterr().out
    assert (agy_env / agy.TOKEN).read_bytes() == before
    # a refresh that fails, on a login that cannot be verified without it: refused, and the copy is removed
    monkeypatch.setattr(agy, "refresh_login", lambda home, exe, **kw: "`agy models` exited with code 1")
    ws = tmp_path / "ws-fail"
    (ws / ".robouse").mkdir(parents=True)
    with pytest.raises(RuntimeError, match=r"cannot verify.*agy models` exited with code 1") as e:
        harnesses.build("antigravity-cli", "", "TASK", ws, None, _base(tmp_path))
    assert REFRESH not in str(e.value)
    assert not (ws / ".robouse" / "agy-home").exists()
    assert agy.main([]) == 1


def test_a_refresh_that_hangs_is_cut_off(agy_env, tmp_path) -> None:
    slow = tmp_path / "slow-agy"
    slow.write_text("#!/bin/sh\nsleep 30\n")
    slow.chmod(0o755)
    home = agy.trial_home(tmp_path / "ws", agy_env)
    assert "did not finish within 0.5 s" in agy.refresh_login(home, str(slow), timeout=0.5)
    assert "could not start" in agy.refresh_login(home, str(tmp_path / "missing"))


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
    assert launch.notes == {
        "model": "gemini-4-neon",
        "agy_version": "1.5.20",
        "account_verified_by": "token file",
        "collect": [[f"agy-home/{agy.HOOK_LOG}", f"agent/{agy.HOOK_LOG}"]],  # kept with the trial
    }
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


def _hook(home: Path, event: str, payload: dict, cap: int = 3, agy_home: Path | None = None) -> dict:
    hook, log = home / "hook.py", home / agy.HOOK_LOG
    hook.write_text(agy.HOOK_SOURCE)
    cmd = agy.hooks_json(hook, cap, log, agy_home)["robouse"][event][0]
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
    assert _hook(tmp_path, "PreToolUse", {"toolCall": {"name": "read_file", "args": {"Path": "a.png"}}}) == {
        "decision": "allow"
    }


def test_the_agent_can_view_files_and_images_but_never_reach_the_login(tmp_path) -> None:
    """read_file (agy 1.5.20's file and image viewer) is allowed; run_command may not leave agy's terminal sandbox, which
    hides the agy home's .gemini folder from the agent's commands; the file and search tools, which agy runs outside that
    sandbox, may not reach the agy home, through a symbolic link or /proc either."""
    assert agy.SETTINGS["enableTerminalSandbox"] is True
    ws = tmp_path / "ws"
    home = ws / ".robouse" / "agy-home"
    token = _login(home, TOKEN) / agy.TOKEN
    (ws / "observations").mkdir()
    (ws / "observations" / "obs_001_camera_1.png").write_bytes(b"png")
    (ws / "link").symlink_to(token)
    (ws / "dirlink").symlink_to(home)

    def decide(name: str, args: dict) -> dict:
        payload = {"toolCall": {"name": name, "args": args}, "cwd": str(ws)}
        return _hook(tmp_path, "PreToolUse", payload, agy_home=home)

    allowed = [
        ("read_file", {"Path": str(ws / "observations" / "obs_001_camera_1.png")}),
        ("read_file", {"Path": "observations/obs_001_camera_1.png"}),
        ("view_file", {"AbsolutePath": str(ws / "observations" / "obs_001_camera_1.png")}),
        ("list_dir", {"DirectoryPath": str(ws)}),
        ("grep_search", {"SearchPath": str(ws / "observations"), "Query": "x"}),
        ("run_command", {"CommandLine": f"cat {token}", "BypassSandbox": False}),  # the terminal sandbox hides it
    ]
    for name, args in allowed:
        assert decide(name, args) == {"decision": "allow"}, (name, args)
    denied = [
        ("run_command", {"CommandLine": "robo info", "BypassSandbox": True}),
        ("read_file", {"Path": str(token)}),
        ("read_file", {"Path": ".robouse/agy-home/.gemini/antigravity-cli/antigravity-oauth-token"}),
        ("view_file", {"AbsolutePath": str(home / agy.SCOPE)}),
        ("read_file", {"Path": str(ws / "link")}),
        ("read_file", {"Path": str(ws / "dirlink" / agy.TOKEN)}),
        ("read_file", {"Path": f"/proc/self/root{token}"}),
        ("list_dir", {"DirectoryPath": str(home / ".gemini")}),
        ("grep_search", {"SearchPath": str(ws), "Query": "access_token"}),
        ("grep_search", {"Query": "access_token"}),  # the working folder
        ("find_by_name", {"SearchDirectory": str(ws / ".robouse"), "Pattern": "*token*"}),
        ("write_to_file", {"TargetFile": str(token), "CodeContent": "x"}),
    ]
    for name, args in denied:
        out = decide(name, args)
        assert out["decision"] == "deny", (name, args)
        assert SECRET not in json.dumps(out)
    assert "BypassSandbox" in decide(*denied[0])["reason"]
    long = "echo " + "y" * 3000
    decide("run_command", {"CommandLine": long})
    rec = json.loads((tmp_path / agy.HOOK_LOG).read_text().splitlines()[-1])
    assert rec["tool"] == "run_command" and rec["args"] == {"CommandLine": long}  # whole, for the trajectory
    hint = _hook(tmp_path, "PreToolUse", {"toolCall": {"name": "invoke_subagent"}})["reason"]
    assert "read_file" in hint and "run_command" in hint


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


def _robo_then(tmp_path: Path, robo_s: float, after: str) -> str:
    """A silent agy stand-in that runs a `robo` command for robo_s seconds, then does `after`."""
    robo = tmp_path / "bin" / "robo"
    robo.parent.mkdir()
    robo.write_text(f"import time\ntime.sleep({robo_s})\n")
    return (
        "import json, subprocess, sys, time\n"
        "print(json.dumps({'event': 'init'}), flush=True)\n"
        f"subprocess.run([sys.executable, {str(robo)!r}, 'act'])\n" + after
    )


def test_the_driver_waits_for_a_running_robo_command(tmp_path) -> None:
    after = "print(json.dumps({'event': 'result', 'status': 'SUCCESS'}), flush=True)\n"
    out = _driver(tmp_path, _robo_then(tmp_path, 8, after), stall=2)
    assert out.returncode == 0, out.stderr
    assert b"while a robo command ran; waiting for it" in out.stderr
    assert b"printed nothing for 2 s (the print-mode hang" not in out.stderr


def test_the_driver_still_stops_a_silent_agy_after_its_robo_command(tmp_path) -> None:
    t0 = time.time()
    out = _driver(tmp_path, _robo_then(tmp_path, 4, "time.sleep(600)\n"), stall=2)
    assert out.returncode == 124 and 4 < time.time() - t0 < 30
    assert b"printed nothing for 2 s (the print-mode hang" in out.stderr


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
    # agy 1.5 writes each event's fields under its type
    nested = {"event": "result", "result": {"status": "ERROR", "error": {"message": "quota exhausted for this plan"}}}
    _write(tmp_path / "agent" / "stdout.jsonl", [{"event": "init", "init": {"model": "m"}}, nested])
    assert "quota exhausted" in _harness_error(tmp_path, "antigravity-cli", 0, episode)
    _write(tmp_path / "agent" / "stdout.jsonl", [{"event": "init", "init": {}}, {"event": "result", "result": ok}])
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
    assert fm["total_prompt_tokens"] == 70 and fm["total_completion_tokens"] == 10 and fm["total_cached_tokens"] == 20


FIXTURE = ROOT / "tests" / "fixtures" / "agy"


def _agy_trial(tmp_path: Path, extra: list[dict] | None = None) -> Path:
    """A trial folder holding the fixture: a trimmed copy of a real agy 1.5.20 run (gemini-4-neon, Text: it looked,
    then sent `robo done` with a plan), its episode trace and result."""
    (tmp_path / "agent").mkdir()
    (tmp_path / "episode").mkdir()
    text = (FIXTURE / "stdout.jsonl").read_text()
    text += "".join(json.dumps(r) + "\n" for r in extra or [])
    (tmp_path / "agent" / "stdout.jsonl").write_text(text)
    (tmp_path / "episode" / "trace.jsonl").write_text((FIXTURE / "trace.jsonl").read_text())
    (tmp_path / "episode" / "result.json").write_text(
        json.dumps({"outcome": "done", "success": False, "wall_time_s": 301.24, "requests": 3})
    )
    (tmp_path / "config.json").write_text(json.dumps({"harness": "antigravity-cli", "model": "gemini-4-neon"}))
    return tmp_path


def test_the_agy_fixture_holds_no_login_paths_or_accounts() -> None:
    import re

    for f in FIXTURE.iterdir():
        text = f.read_text()
        assert not re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", text), f  # no email address
        for bad in ("ya29.", "1//", "eyJ", "access_token", "refresh_token", "id_token", "/home/", "/scratch/"):
            assert bad not in text, (f, bad)


def test_a_real_agy_stream_becomes_a_whole_trajectory(tmp_path) -> None:
    """Every model request, tool call (with its arguments, output or error), subagent call and the final answer of a
    real agy stream, with the robo requests placed in the run_command calls that sent them."""
    from robouse.runner import atif

    rows = [json.loads(line) for line in (FIXTURE / "stdout.jsonl").read_text().splitlines()]
    ups = [r["step_update"] for r in rows if r["event"] == "step_update"]
    answers = {u["step_index"] for u in ups if u["step_type"] == "agent_response"}
    tools = {u["step_index"] for u in ups if u["step_type"] in ("tool", "subagent")}
    # unknown events and step types are kept, not dropped
    extra = [
        {"event": "heartbeat", "heartbeat": {"n": 1}},
        {"event": "step_update", "step_update": {"step_index": 99, "step_type": "checkpoint", "state": "DONE"}},
    ]
    traj, index = atif.build(_agy_trial(tmp_path, extra), "antigravity-cli")
    steps = traj["steps"]
    agent = [s for s in steps if s["source"] == "agent"]
    calls = [
        (c, r)
        for s in agent
        for c, r in zip(s.get("tool_calls", []), s.get("observation", {}).get("results", []), strict=True)
    ]
    assert steps[0]["source"] == "user" and len(agent) == len(answers) and len(calls) == len(tools)
    assert all("metrics" in s for s in agent)  # each model request's own usage
    by_name: dict[str, list] = {}
    for c, r in calls:
        by_name.setdefault(c["function_name"], []).append((c, r))
    assert sorted(by_name) == ["invoke_subagent", "read_file", "run_command"]
    first, _ = by_name["run_command"][0]
    assert first["arguments"] == {"CommandLine": "robo info && robo observe"}
    # the hook's denials of read_file (agy 1.5.20's name for its file viewer) are errors with their message
    for c, r in by_name["read_file"]:
        assert r["extra"]["is_error"] and "denied by pre-tool hook" in r["content"]
        assert c["arguments"]["Path"].endswith(".png")
    sub, res = by_name["invoke_subagent"][0]
    assert sub["arguments"]["subagents"][0]["role"] and res["extra"]["is_error"]
    # the robo requests are in the calls that sent them: info and observe, then done
    sent = [(c["arguments"]["CommandLine"][:9], r["extra"].get("robo_requests")) for c, r in by_name["run_command"]]
    assert [x for x in sent if x[1]] == [("robo info", 2), ("robo done", 1)]
    assert "not matched" not in steps[-1]["message"] and "could not be matched" not in traj["notes"]
    done = by_name["run_command"][-1][1]
    assert done["extra"]["arguments_truncated"] is True  # agy cuts long parameters in its stream
    assert (
        "2 tool call(s) have arguments" in traj["notes"] and "robouse-hooks.jsonl is missing" in traj["notes"]
    )  # and no hook log holds them whole here
    assert agent[-1]["message"].startswith("I have observed") and not agent[-1].get("tool_calls")
    kept = [s["message"] for s in steps if s["source"] == "system"]
    assert any("heartbeat" in m for m in kept) and any("checkpoint" in m for m in kept)
    fm = traj["final_metrics"]
    assert fm["total_prompt_tokens"] == 73737 + 626500 and fm["total_completion_tokens"] == 24733 + 10015
    assert len(index["steps"]) == len(steps)


def test_the_hook_log_gives_back_arguments_the_stream_cut_short(tmp_path) -> None:
    """agy's stream cuts a long argument to about 500 characters; the PreToolUse hook's record of the same call (kept
    as agent/robouse-hooks.jsonl) holds it whole, and replaces it, matched by tool and order, denied calls included."""
    from robouse.runner import atif

    rows = [json.loads(line) for line in (FIXTURE / "stdout.jsonl").read_text().splitlines()]
    calls: dict[int, dict] = {}
    for r in rows:
        u = r.get("step_update") or {}
        if u.get("step_type") == "tool" and (u.get("tool_info") or {}).get("parameters"):
            calls.setdefault(u["step_index"], {"tool": u["tool_info"]["name"], "args": u["tool_info"]["parameters"]})
    cut = [c for c in calls.values() if c["args"].get("CommandLine", "").endswith("\u2026")]
    assert len(cut) == 2 and cut[1]["args"]["CommandLine"].startswith("robo done")
    whole = {id(c): c["args"]["CommandLine"][:-1] + "and the rest, " + "x" * 2500 + "'" for c in cut}
    log = [{"event": "PreInvocation", "n": 0}]
    for c in calls.values():
        args = dict(c["args"], WaitMsBeforeAsync=0)
        if id(c) in whole:
            # first another run_command whose start differs: not this call's record
            log.append({"event": "PreToolUse", "tool": "run_command", "args": {"CommandLine": "robo done 'other'"}})
            args["CommandLine"] = whole[id(c)]
        rec = {"event": "PreToolUse", "tool": c["tool"], "args": args}
        if c["tool"] == "read_file":
            rec["denied"] = True
        log.append(rec)
    trial = _agy_trial(tmp_path)
    (trial / "agent" / agy.HOOK_LOG).write_text("".join(json.dumps(r) + "\n" for r in log))
    traj, _ = atif.build(trial, "antigravity-cli")
    sent = [c for s in traj["steps"] for c in s.get("tool_calls", [])]
    done = next(c for c in sent if c["arguments"].get("CommandLine", "").startswith("robo done"))
    assert done["arguments"]["CommandLine"] == whole[id(cut[1])] and "WaitMsBeforeAsync" not in done["arguments"]
    assert sum(c["arguments"].get("CommandLine") in whole.values() for c in sent) == 2
    results = [r for s in traj["steps"] for r in s.get("observation", {}).get("results", [])]
    assert not any(r.get("extra", {}).get("arguments_truncated") for r in results)
    assert "cut short" not in traj["notes"]
    # the robo request is still placed in the call that sent it
    res = next(r for r in results if r["source_call_id"] == done["tool_call_id"])
    assert res["extra"]["robo_requests"] == 1


def test_images_the_agent_views_are_in_its_trajectory(tmp_path) -> None:
    """read_file on a camera image links the trial's copy of it, as for Claude Code; an image the agent made itself is
    named, since agy streams no output for it."""
    from robouse.runner import atif

    def up(i: int, kind: str, **kw) -> dict:
        return {"event": "step_update", "step_update": {"step_index": i, "step_type": kind, "state": "DONE", **kw}}

    def read(i: int, path: str) -> dict:
        return up(i, "tool", tool_name="read_file", tool_info={"name": "read_file", "parameters": {"Path": path}})

    ws = "/tmp/ws-X/robouse-ws-agy"
    rows = [
        up(0, "user_input"),
        up(1, "agent_response", text_delta="Looking."),
        read(2, f"{ws}/observations/obs_001_camera_1.png"),
        read(3, "/tmp/crop.png"),
        up(4, "agent_response", text_delta="A bowl."),
    ]
    (tmp_path / "agent").mkdir()
    (tmp_path / "agent" / "stdout.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "artifacts" / "observations").mkdir(parents=True)
    (tmp_path / "artifacts" / "observations" / "obs_001_camera_1.png").write_bytes(b"png")
    traj, _ = atif.build(tmp_path, "antigravity-cli")
    looked = next(s for s in traj["steps"] if s.get("tool_calls"))
    obs, crop = looked["observation"]["results"]
    assert obs["content"] == [
        {
            "type": "image",
            "source": {"media_type": "image/png", "path": "../artifacts/observations/obs_001_camera_1.png"},
        }
    ]
    assert "/tmp/crop.png" in crop["content"] and "not kept" in crop["content"]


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
    kept = (d / "agent" / agy.HOOK_LOG).read_text().splitlines()  # kept with an unfinished episode too
    assert sum(json.loads(r)["event"] == "PreInvocation" for r in kept) == 4


def test_a_trial_stops_at_the_wall_clock(agy_env, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("ROBOUSE_SANDBOX", "0")
    monkeypatch.setenv("FAKE_AGY_MODE", "slow")
    monkeypatch.setenv("FAKE_AGY_TURNS", "1000")
    t0 = time.time()
    res, d = _trial(tmp_path / "job", timeout=8, max_turns=400)
    assert time.time() - t0 < 90
    assert (d / "agent" / agy.HOOK_LOG).is_file()  # and with one stopped at the wall clock
    result = json.loads((d / "result.json").read_text())
    assert res["outcome"] != "done" and result["turn_cap"]["reached"] is False, res
