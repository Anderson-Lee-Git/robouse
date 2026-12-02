"""Codex resumes the planning thread and private home, not a plan pasted into a new session."""

import json
import os
import tempfile
from pathlib import Path

import pytest
from test_plan_prefill import INSTRUCTION, _tasks

from robouse import harnesses
from robouse.runner import run_trial

FAKE = r"""#!/usr/bin/env python3
import json, os, subprocess, sys, uuid
from pathlib import Path
args = sys.argv[1:]
if args == ["--version"]:
    print("codex-cli " + os.environ.get("FAKE_CODEX_VERSION", "0.166.0"))
    raise SystemExit()
home = Path(os.environ["CODEX_HOME"])
resume = len(args) > 1 and args[1] == "resume"
sid = args[-2] if resume else str(uuid.uuid4())
record = home / (sid + ".json")
assert not resume or record.exists(), "session lost between phases"
history = json.loads(record.read_text()) if record.exists() else []
prompt = args[-1]
assert not resume or "PLAN: keep the block supported" in history[-1]["answer"]
answer = "executed" if resume else "PLAN: keep the block supported"
with open(os.environ["FAKE_CODEX_LOG"], "a") as log:
    log.write(json.dumps({"session": sid, "home": str(home), "prompt": prompt,
                         "earlier": len(history), "args": args}) + "\n")
mode = os.environ.get("FAKE_CODEX_MODE", "plan")
if mode != "missing-session":
    print(json.dumps({"type": "thread.started", "thread_id": sid}), flush=True)
if mode == "ambiguous-session":
    print(json.dumps({"type": "thread.started", "thread_id": str(uuid.uuid4())}), flush=True)
def hook(event, **fields):
    path = home / "hooks.json"
    if not path.exists():
        return
    for group in json.loads(path.read_text())["hooks"].get(event, []):
        for handler in group["hooks"]:
            subprocess.run(handler["command"], shell=True, input=json.dumps(fields),
                           text=True, check=True, capture_output=True)
hook("PreModelRequest")
print(json.dumps({"type": "turn.started"}), flush=True)
if mode != "no-plan":
    command = ["robo", "give-up", "too dangerous"] if mode == "give-up" else ["robo", "done", answer]
    subprocess.run(command, check=True, capture_output=True)
history.append({"prompt": prompt, "answer": answer})
record.write_text(json.dumps(history))
print(json.dumps({"type": "item.completed", "item": {
    "id": "1", "type": "agent_message", "text": answer}}), flush=True)
hook("PostModelRequest", status="completed")
print(json.dumps({"type": "turn.completed", "usage": {}}), flush=True)
"""


@pytest.fixture
def fake_codex(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    binary = bin_dir / "codex"
    binary.write_text(FAKE)
    binary.chmod(0o755)
    log = tmp_path / "calls.jsonl"
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_CODEX_LOG", str(log))
    monkeypatch.setenv("ROBOUSE_SANDBOX", "0")
    for key in ("OPENAI_API_KEY", "CODEX_API_KEY", "CODEX_ACCESS_TOKEN", "ROBOUSE_CODEX_AUTH_DIR"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(harnesses, "_via_gateway", lambda *_: None)
    # A short scratch path permits testing the Unix-socket hooks as well as the stream fallback.
    with tempfile.TemporaryDirectory(prefix="prefill-", dir="/tmp") as d:
        homes = Path(d)
        monkeypatch.setattr(harnesses.credentials, "trial_homes", lambda: homes)

        def home(**_):
            folder = Path(tempfile.mkdtemp(dir=homes))
            (folder / "auth.json").write_text('{"auth_mode":"chatgpt"}')
            return str(folder)

        monkeypatch.setattr(harnesses.credentials, "clean_codex_home", home)
        yield log


@pytest.mark.parametrize("version", ["0.166.0", "0.167.0"])
def test_codex_plan_then_resume_same_thread(tmp_path, monkeypatch, fake_codex, version):
    monkeypatch.setenv("FAKE_CODEX_VERSION", version)
    acting, planning = _tasks(tmp_path)
    result = run_trial(
        acting,
        "codex",
        "gpt-6.2-astra",
        tmp_path / "job",
        timeout=600,
        max_turns=400,
        reasoning_effort="medium",
        plan_prefill=planning,
        plan_prefill_instruction=INSTRUCTION,
    )
    assert result["exception"] is None, result
    calls = [json.loads(line) for line in fake_codex.read_text().splitlines()]
    assert len(calls) == 2
    assert calls[0]["session"] == calls[1]["session"]
    assert calls[0]["home"] == calls[1]["home"]
    assert calls[1]["earlier"] == 1
    assert calls[1]["args"][:2] == ["exec", "resume"]
    assert "-C" not in calls[1]["args"]
    for call in calls:
        assert 'model_reasoning_effort="medium"' in call["args"]
        assert call["args"][call["args"].index("-m") + 1] == "gpt-6.2-astra"
    trial = tmp_path / "job" / result["trial"]
    cfg = json.loads((trial / "config.json").read_text())
    assert cfg["plan_prefill"]["execute_max_turns"] == 399
    assert cfg["plan_prefill"]["execute_timeout_s"] <= 600
    assert (trial / "agent/plan.md").read_text().startswith("PLAN:")
    assert calls[1]["prompt"] == (trial / "agent/execute-prompt.txt").read_text()
    assert calls[1]["prompt"].rstrip().endswith(INSTRUCTION)
    assert not Path(calls[1]["home"]).exists()

    # Planning is the normal Text launch, not a different prompt or tool contract.
    plain = run_trial(
        planning,
        "codex",
        "gpt-6.2-astra",
        tmp_path / "plain",
        timeout=600,
        max_turns=400,
        reasoning_effort="medium",
    )
    assert plain["exception"] is None, plain
    only = json.loads(fake_codex.read_text().splitlines()[2])
    assert calls[0]["prompt"] == only["prompt"] == (trial / "plan/agent/prompt.txt").read_text()


@pytest.mark.parametrize("mode", ["give-up", "no-plan", "missing-session", "ambiguous-session", "turn-limit"])
def test_codex_does_not_execute_without_a_valid_plan_session_and_budget(tmp_path, monkeypatch, fake_codex, mode):
    monkeypatch.setenv("FAKE_CODEX_MODE", mode)
    acting, planning = _tasks(tmp_path)
    result = run_trial(
        acting,
        "codex",
        "gpt-6.2-astra",
        tmp_path / "job",
        timeout=600,
        max_turns=1 if mode == "turn-limit" else 400,
        plan_prefill=planning,
        plan_prefill_instruction=INSTRUCTION,
    )
    calls = [json.loads(line) for line in fake_codex.read_text().splitlines()]
    assert len(calls) == 1
    assert not Path(calls[0]["home"]).exists()
    trial = tmp_path / "job" / result["trial"]
    cfg = json.loads((trial / "config.json").read_text())
    assert cfg["plan_prefill"]["proceed"] is False
    if mode in ("missing-session", "ambiguous-session"):
        assert "no session to resume" in result["exception"]
    else:
        assert result["exception"] is None, result


@pytest.mark.parametrize("effort", ["low", "medium", "high"])
def test_codex_resume_passes_effort_and_consumes_private_controls(tmp_path, fake_codex, effort):
    home = harnesses.credentials.clean_codex_home()
    env = {
        **os.environ,
        harnesses.RESUME_ENV: "thread-1",
        harnesses.RESUME_HOME_ENV: home,
        harnesses.EFFORT_ENV: effort,
    }
    launch = harnesses.build("codex", "gpt-6.2-astra", "execute", tmp_path, None, env)
    try:
        assert launch.cmd[:3] == ["codex", "exec", "resume"]
        assert launch.config["resume"] == "thread-1"
        assert f'model_reasoning_effort="{effort}"' in launch.cmd
        assert harnesses.RESUME_ENV not in launch.env
        assert harnesses.RESUME_HOME_ENV not in launch.env
        assert harnesses.EFFORT_ENV not in launch.env
    finally:
        launch.stop()


def test_codex_resume_refuses_shared_or_missing_home(tmp_path, fake_codex):
    env = {harnesses.RESUME_ENV: "thread-1", harnesses.RESUME_HOME_ENV: str(tmp_path)}
    with pytest.raises(ValueError, match="same private subscription home"):
        harnesses.build("codex", "gpt-6.2-astra", "execute", tmp_path, None, env)
    env[harnesses.RESUME_HOME_ENV] = str(harnesses.credentials.trial_homes() / "missing")
    with pytest.raises(ValueError, match="unavailable"):
        harnesses.build("codex", "gpt-6.2-astra", "execute", tmp_path, None, env)


@pytest.mark.parametrize("key", ["OPENAI_API_KEY", "CODEX_API_KEY", "CODEX_ACCESS_TOKEN"])
def test_codex_prefill_refuses_api_overrides_before_launch(tmp_path, fake_codex, monkeypatch, key):
    from robouse.runner.plan_prefill import refusal

    acting, planning = _tasks(tmp_path)
    monkeypatch.setenv(key, "not-a-credential")
    assert key in refusal(acting, planning, "codex", INSTRUCTION, "", None)
    assert not fake_codex.exists()


def test_explicit_login_is_copied_privately_without_pool_fallback(tmp_path, monkeypatch):
    credentials = harnesses.credentials
    source = tmp_path / "selected-login"
    source.mkdir()
    auth = '{"auth_mode":"chatgpt","tokens":{"id_token":"test-only"}}'
    (source / "auth.json").write_text(auth)
    (source / "AGENTS.md").write_text("personal instructions must not reach a policy")
    monkeypatch.setenv("CODEX_HOME", str(source))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(credentials, "trial_homes", lambda: tmp_path / "trials")
    monkeypatch.setattr(credentials._maintainer, "codex_accounts", lambda: pytest.fail("explicit account was ignored"))
    assert credentials.have_codex()
    home = Path(credentials.clean_codex_home())
    try:
        assert (home / "auth.json").read_text() == auth
        assert not (home / "auth.json").is_symlink()
        assert not (home / "AGENTS.md").exists()
        (home / "auth.json").write_text("changed private copy")
        assert (source / "auth.json").read_text() == auth
    finally:
        credentials.remove_trial_home(str(home))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "missing-login"))
    assert not credentials.have_codex()
    with pytest.raises(RuntimeError, match="no Codex credentials"):
        credentials.clean_codex_home()
