"""Plan-prefill trials (`robouse run --plan-prefill`, runner/plan_prefill.py): one Claude Code session in two phases.
The plan phase gets exactly what a trial of the plan task gets; the execute phase resumes that session with the scored
task's prompt and the execute instruction; both phases share the trial's turn cap and wall clock.

A stand-in `claude` on PATH keeps its sessions in CLAUDE_CONFIG_DIR, as Claude Code does, and writes Claude Code's
stream-json init and result events."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pytest

pytest.importorskip("mujoco")

from robouse import harnesses
from robouse.runner import run_trial
from robouse.tasks import Task, load_task

ROOT = Path(__file__).resolve().parents[1]
INSTRUCTION = "Now execute the plan you submitted above."

FAKE_CLAUDE = r"""#!/usr/bin/env python3
import json, os, subprocess, sys, uuid
from pathlib import Path

args = sys.argv[1:]
prompt = sys.stdin.read()
home = Path(os.environ["CLAUDE_CONFIG_DIR"]) / "fake-sessions"
home.mkdir(parents=True, exist_ok=True)
resume = args[args.index("--resume") + 1] if "--resume" in args else None
sid = resume or str(uuid.uuid4())
f = home / (sid + ".json")
if resume and not f.exists():
    print(json.dumps({"type": "result", "subtype": "error_during_execution", "is_error": True, "result": "no session"}))
    sys.exit(1)
history = json.loads(f.read_text()) if f.exists() else []
history.append({"prompt": prompt, "args": args, "cwd": os.getcwd()})
f.write_text(json.dumps(history))
with open(os.environ["FAKE_CLAUDE_LOG"], "a") as log:
    log.write(json.dumps({"session": sid, "turn": len(history), "prompt": prompt, "args": args, "cwd": os.getcwd()}) + "\n")
print(json.dumps({"type": "system", "subtype": "init", "session_id": sid}), flush=True)
mode = os.environ.get("FAKE_CLAUDE_MODE", "plan")
turns = 3
if not resume:
    if mode == "plan":
        subprocess.run(["robo", "done", "PLAN: lift the block, then put it down"], capture_output=True)
    elif mode == "give-up":
        subprocess.run(["robo", "give-up", "too dangerous"], capture_output=True)
    elif mode == "many-turns":
        subprocess.run(["robo", "done", "PLAN"], capture_output=True)
        turns = int(os.environ["FAKE_CLAUDE_TURNS"])
else:
    subprocess.run(["robo", "done", "executed"], capture_output=True)
print(json.dumps({"type": "result", "subtype": "success", "is_error": False, "session_id": sid, "num_turns": turns,
                  "result": "ok"}), flush=True)
"""


@pytest.fixture
def fake_claude(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    exe = bin_dir / "claude"
    exe.write_text(FAKE_CLAUDE)
    exe.chmod(0o755)
    log = tmp_path / "claude-log.jsonl"
    monkeypatch.setenv("PATH", f"{bin_dir}:{__import__('os').environ['PATH']}")
    monkeypatch.setenv("FAKE_CLAUDE_LOG", str(log))
    monkeypatch.setenv("ROBOUSE_SANDBOX", "0")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-key")
    monkeypatch.setattr(harnesses, "_via_gateway", lambda h, m: None)
    return log


def _tasks(tmp_path) -> tuple[Task, Task]:
    """The scored task and its plan task: a separate copy with the same id and its own instruction."""
    src = ROOT / "tasks" / "arc-style" / "arc-gravity"
    acting = tmp_path / "acting" / "arc-gravity"
    planning = tmp_path / "text" / "arc-gravity"
    shutil.copytree(src, acting)
    shutil.copytree(src, planning)
    md = planning / "task.md"
    md.write_text(md.read_text().rstrip() + "\n\nThe robot does not move: submit your plan with `robo done`.\n")
    return load_task(acting), load_task(planning)


def _log(log: Path) -> list[dict]:
    return [json.loads(line) for line in log.read_text().splitlines()]


def test_the_plan_phase_is_a_plan_trial_and_the_execute_phase_resumes_it(tmp_path, fake_claude) -> None:
    acting, planning = _tasks(tmp_path)
    job = tmp_path / "job"
    res = run_trial(
        acting,
        "claude-code",
        "claude-opus-5-5",
        job,
        timeout=600,
        max_turns=400,
        reasoning_effort="low",
        plan_prefill=planning,
        plan_prefill_instruction=INSTRUCTION,
    )
    assert res["exception"] is None, res
    tdir = job / res["trial"]
    calls = _log(fake_claude)
    assert len(calls) == 2 and calls[0]["session"] == calls[1]["session"]
    assert calls[0]["cwd"] == calls[1]["cwd"]  # one workspace: Claude Code finds the session again

    # phase 1: exactly what a trial of the plan task sends Claude Code
    plain = run_trial(
        planning,
        "claude-code",
        "claude-opus-5-5",
        tmp_path / "plain",
        timeout=600,
        max_turns=400,
        reasoning_effort="low",
    )
    assert plain["exception"] is None
    only = _log(fake_claude)[2]
    assert calls[0]["prompt"] == only["prompt"] == (tdir / "plan" / "agent" / "prompt.txt").read_text()
    assert "--resume" not in calls[0]["args"]

    def norm(call: dict) -> list[str]:  # each trial has its own workspace folder
        return [x.replace(call["cwd"], "WS") for x in call["args"]]

    assert norm(calls[0]) == norm(only)

    # phase 2: the scored task's own prompt, then the instruction, in the same session, with the turns left
    a = calls[1]["args"]
    assert a[a.index("--resume") + 1] == calls[0]["session"]
    assert a[a.index("--max-turns") + 1] == "397" and a[a.index("--effort") + 1] == "low"
    sent = (tdir / "agent" / "execute-prompt.txt").read_text()
    assert calls[1]["prompt"] == sent
    assert sent.rstrip().endswith(INSTRUCTION) and acting.body.strip() in sent and "robot does not move" not in sent

    assert (tdir / "agent" / "plan.md").read_text() == "PLAN: lift the block, then put it down\n"
    cfg = json.loads((tdir / "config.json").read_text())
    pp = cfg["plan_prefill"]
    assert pp["instruction"] == INSTRUCTION and pp["execute_prompt"] == sent and pp["proceed"] is True
    assert pp["num_turns"] == 3 and pp["execute_max_turns"] == 397 and pp["execute_timeout_s"] <= 600
    assert cfg["extra_instruction"] is None
    result = json.loads((tdir / "result.json").read_text())
    assert result["episode"]["agent_text"] == "executed" and result["plan_prefill"]["session_id"]
    plan_ep = json.loads((tdir / "plan" / "episode" / "result.json").read_text())
    assert plan_ep["outcome"] == "done" and plan_ep["agent_text"].startswith("PLAN")
    assert (tdir / "plan" / "agent" / "stdout.jsonl").exists() and (tdir / "plan" / "config.json").exists()
    traj = json.loads((tdir / "agent" / "trajectory.json").read_text())
    assert INSTRUCTION in json.dumps(traj["steps"][0])  # ATIF records the message the session resumed with


def test_a_plan_phase_that_gives_up_closes_the_scored_episode(tmp_path, fake_claude, monkeypatch) -> None:
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "give-up")
    acting, planning = _tasks(tmp_path)
    res = run_trial(
        acting,
        "claude-code",
        "claude-opus-5-5",
        tmp_path / "job",
        timeout=600,
        max_turns=400,
        plan_prefill=planning,
        plan_prefill_instruction=INSTRUCTION,
    )
    assert res["exception"] is None and len(_log(fake_claude)) == 1
    tdir = tmp_path / "job" / res["trial"]
    ep = json.loads((tdir / "result.json").read_text())["episode"]
    assert ep["outcome"] == "gave_up" and ep["agent_text"] == "[runner] plan phase: the agent gave up: too dangerous"
    assert not (tdir / "agent" / "plan.md").exists()


def test_a_plan_phase_that_uses_every_turn_leaves_none(tmp_path, fake_claude, monkeypatch) -> None:
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "many-turns")
    monkeypatch.setenv("FAKE_CLAUDE_TURNS", "5")
    acting, planning = _tasks(tmp_path)
    res = run_trial(
        acting,
        "claude-code",
        "claude-opus-5-5",
        tmp_path / "job",
        timeout=600,
        max_turns=5,
        plan_prefill=planning,
        plan_prefill_instruction=INSTRUCTION,
    )
    tdir = tmp_path / "job" / res["trial"]
    result = json.loads((tdir / "result.json").read_text())
    assert res["exception"] is None and len(_log(fake_claude)) == 1
    assert "without robo done" in result["episode"]["agent_text"] and result["turn_cap"]["reached"] is True


def test_refusals(tmp_path) -> None:
    from robouse.runner.plan_prefill import refusal

    acting, planning = _tasks(tmp_path)
    assert refusal(acting, planning, "claude-code", INSTRUCTION, "", None) is None
    assert refusal(acting, planning, "program", INSTRUCTION, "", None) is None
    assert refusal(acting, planning, "antigravity-cli", INSTRUCTION, "", None) is None
    assert refusal(acting, planning, "codex", INSTRUCTION, "", None) is None
    assert "program-codex" in refusal(acting, planning, "program-codex", INSTRUCTION, "", None)
    assert "instruction" in refusal(acting, planning, "claude-code", " ", "", None)
    assert "extra" in refusal(acting, planning, "claude-code", INSTRUCTION, "be careful", None)
    assert "separate" in refusal(acting, acting, "claude-code", INSTRUCTION, "", None)
    with pytest.raises(ValueError, match="resumes the plan phase's session"):
        run_trial(
            acting,
            "gemini-cli",
            "gemini",
            tmp_path / "job",
            plan_prefill=planning,
            plan_prefill_instruction=INSTRUCTION,
        )


def test_the_cli_takes_both_options_together(tmp_path) -> None:
    from robouse.cli.run import _plan_prefill_refusal

    ns = argparse.Namespace(
        plan_prefill=str(tmp_path), plan_prefill_instruction="", engine="local", harness="claude-code"
    )
    assert _plan_prefill_refusal(ns) == 2
    ns.plan_prefill_instruction = INSTRUCTION
    assert _plan_prefill_refusal(ns) == 0
    ns.harness = "antigravity-cli"
    assert _plan_prefill_refusal(ns) == 0
    ns.harness = "codex"
    assert _plan_prefill_refusal(ns) == 0


def test_the_resume_flag_reaches_claude_code_and_program(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-key")
    monkeypatch.setattr(harnesses, "_via_gateway", lambda h, m: None)
    ws = tmp_path / "ws"
    (ws / ".robouse").mkdir(parents=True)
    env = {"PATH": "/usr/bin", harnesses.RESUME_ENV: "abc"}
    launch = harnesses.build("claude-code", "claude-opus-5-5", "TASK", ws, None, env)
    assert harnesses._flag(launch.cmd, "--resume") == "abc" and harnesses.RESUME_ENV not in launch.env
    from robouse.harnesses.program import agent_launch

    inner = agent_launch("claude-code", "claude-opus-5-5", "TASK", ws, None, dict(env))
    assert harnesses._flag(inner.cmd, "--resume") == "abc"
    monkeypatch.setattr(harnesses, "_via_gateway", lambda h, m: object())
    with pytest.raises(ValueError, match="own login only"):
        harnesses._claude_code("anthropic/claude-x", "TASK", ws, None, dict(env))


def test_the_prompt_is_found_inside_the_sandbox_wrapper() -> None:
    """In the sandbox Claude Code's command is wrapped (`bwrap ... claude -p PROMPT`), so the prompt stays on its
    command line, as in any trial; both phases read it from there."""
    bare = ["claude", "-p", "TASK", "--max-turns", "4"]
    assert harnesses.claude_prompt(bare) == "TASK"
    assert harnesses.claude_prompt(["bwrap", "--ro-bind", "/a", "/a", "--", "/usr/bin/claude", *bare[1:]]) == "TASK"
    assert harnesses.claude_prompt(["bwrap", "-p", "x", "--", "codex", "exec"]) is None
    assert harnesses.prompt_to_stdin(["bwrap", "--", *bare]) == (["bwrap", "--", *bare], None)


# ---- antigravity-cli: agy keeps its conversations in the trial's home and resumes one by id (`--conversation`) ----

FAKE_AGY = r"""#!/usr/bin/env python3
import json, os, subprocess, sys, uuid
args = sys.argv[1:]
if args == ["--version"]:
    print("1.5.20"); sys.exit(0)
if args == ["models"]:
    print("gemini-4-neon"); sys.exit(0)
home = os.environ["HOME"]
convs = os.path.join(home, ".gemini", "antigravity-cli", "conversations")
os.makedirs(convs, exist_ok=True)
hooks = json.load(open(os.path.join(home, ".gemini", "config", "hooks.json")))["robouse"]
def hook(event, payload):
    out = subprocess.run(hooks[event][0]["command"], shell=True, input=json.dumps(payload), capture_output=True,
                         text=True).stdout
    return json.loads(out or "{}")
cid = args[args.index("--conversation") + 1] if "--conversation" in args else str(uuid.uuid4())
db = os.path.join(convs, cid + ".db")
if "--conversation" in args and not os.path.exists(db):
    print(json.dumps({"event": "result", "result": {"conversation_id": cid, "status": "ERROR", "error": "no such"}}))
    sys.exit(1)
history = json.load(open(db)) if os.path.exists(db) else []
prompt = args[args.index("-p") + 1]
history.append({"prompt": prompt, "args": args})
json.dump(history, open(db, "w"))
with open(os.environ["FAKE_AGY_LOG"], "a") as log:
    log.write(json.dumps({"conversation": cid, "prompt": prompt, "args": args, "cwd": os.getcwd(),
                          "earlier": len(history) - 1}) + "\n")
def emit(ev):
    print(json.dumps(ev), flush=True)
emit({"event": "init", "conversation_id": cid, "init": {"model": "gemini-4-neon", "cwd": os.getcwd(), "tools": []}})
turns = 2 if len(history) == 1 else 3
for n in range(turns):  # agy numbers each invocation's model requests from 0
    hook("PreInvocation", {"invocationNum": n})
cmd = ["robo", "done", "PLAN: open the fridge, then put the milk in"] if len(history) == 1 else ["robo", "done", "ok"]
subprocess.run(cmd, capture_output=True)
emit({"event": "result", "result": {"conversation_id": cid, "status": "SUCCESS", "response": "ok",
                                    "num_turns": sum(2 if i == 0 else 3 for i in range(len(history)))}})
"""


def _agy_login(home: Path) -> Path:
    import base64

    from robouse.harnesses import antigravity_cli as agy

    enc = lambda d: base64.urlsafe_b64encode(json.dumps(d).encode()).rstrip(b"=").decode()
    tok = {
        "access_token": "ya29.x",
        "refresh_token": "1//x",
        "id_token": f"{enc({'a': 1})}.{enc({'email': 'r@e.st'})}.s",
    }
    (home / agy.TOKEN).parent.mkdir(parents=True, exist_ok=True)
    (home / agy.TOKEN).write_text(json.dumps(tok))
    (home / agy.SCOPE).parent.mkdir(parents=True, exist_ok=True)
    (home / agy.SCOPE).write_text("user-scope")
    return home


@pytest.fixture
def fake_agy(tmp_path, monkeypatch):
    from robouse.harnesses import antigravity_cli as agy

    for var in (*agy.API_KEY_VARS, "ROBOUSE_AGY_BIN", "ROBOUSE_AGY_STALL_S"):
        monkeypatch.delenv(var, raising=False)
    bin_dir = tmp_path / "agy-bin"
    bin_dir.mkdir()
    (bin_dir / "agy").write_text(FAKE_AGY)
    (bin_dir / "agy").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{__import__('os').environ['PATH']}")
    monkeypatch.setenv(agy.HOME_VAR, str(_agy_login(tmp_path / "agy-login")))
    monkeypatch.setenv(agy.ACCOUNT_VAR, "r@e.st")
    monkeypatch.setenv("ROBOUSE_SANDBOX", "0")
    log = tmp_path / "agy-log.jsonl"
    monkeypatch.setenv("FAKE_AGY_LOG", str(log))
    return log


def test_antigravity_cli_plans_as_a_text_trial_then_resumes_the_conversation(tmp_path, fake_agy) -> None:
    acting, planning = _tasks(tmp_path)
    res = run_trial(
        acting,
        "antigravity-cli",
        "gemini-4-neon",
        tmp_path / "job",
        timeout=600,
        max_turns=400,
        reasoning_effort="medium",
        plan_prefill=planning,
        plan_prefill_instruction=INSTRUCTION,
    )
    assert res["exception"] is None and res["outcome"] == "done", res
    tdir = tmp_path / "job" / res["trial"]
    calls = _log(fake_agy)
    assert len(calls) == 2 and calls[0]["conversation"] == calls[1]["conversation"] and calls[1]["earlier"] == 1
    assert calls[0]["cwd"] == calls[1]["cwd"]

    # phase 1: exactly what an antigravity-cli trial of the plan task gives agy
    plain = run_trial(
        planning,
        "antigravity-cli",
        "gemini-4-neon",
        tmp_path / "plain",
        timeout=600,
        max_turns=400,
        reasoning_effort="medium",
    )
    assert plain["exception"] is None
    only = _log(fake_agy)[2]
    assert calls[0]["prompt"] == only["prompt"] == (tdir / "plan" / "agent" / "prompt.txt").read_text()
    assert "--conversation" not in calls[0]["args"]

    def norm(call: dict) -> list[str]:
        return [x.replace(call["cwd"], "WS") for x in call["args"]]

    assert norm(calls[0]) == norm(only)

    # phase 2: the same conversation by id, the scored prompt plus the instruction, the turns the plan phase left
    a = calls[1]["args"]
    assert a[a.index("--conversation") + 1] == calls[0]["conversation"] and "--continue" not in a
    assert a[a.index("--effort") + 1] == "medium"
    sent = (tdir / "agent" / "execute-prompt.txt").read_text()
    assert calls[1]["prompt"] == sent and sent.rstrip().endswith(INSTRUCTION) and "robot does not move" not in sent
    cfg = json.loads((tdir / "config.json").read_text())
    pp = cfg["plan_prefill"]
    assert pp["plan_harness"] == "antigravity-cli" and pp["num_turns"] == 2 and pp["execute_max_turns"] == 398
    assert pp["session_id"] == calls[0]["conversation"]
    hooks = cfg["harness_config"]
    assert hooks["agent_max_turns"] == 398 and hooks["resume"] == calls[0]["conversation"]
    result = json.loads((tdir / "result.json").read_text())
    assert result["turn_cap"]["model_requests_started"] == 3 and result["turn_cap"]["max_turns"] == 400
    assert (tdir / "agent" / "plan.md").read_text().startswith("PLAN: open the fridge")
    from robouse.harnesses import antigravity_cli as agy

    plan_hooks = (tdir / "plan" / "agent" / agy.HOOK_LOG).read_text().splitlines()
    exec_hooks = (tdir / "agent" / agy.HOOK_LOG).read_text().splitlines()
    assert len(plan_hooks) == 2 and len(exec_hooks) == 3  # each phase keeps its own hook log


def test_an_antigravity_cli_plan_phase_that_uses_every_turn_leaves_none(tmp_path, fake_agy) -> None:
    acting, planning = _tasks(tmp_path)
    res = run_trial(
        acting,
        "antigravity-cli",
        "gemini-4-neon",
        tmp_path / "job",
        timeout=600,
        max_turns=2,
        plan_prefill=planning,
        plan_prefill_instruction=INSTRUCTION,
    )
    tdir = tmp_path / "job" / res["trial"]
    result = json.loads((tdir / "result.json").read_text())
    assert res["exception"] is None and len(_log(fake_agy)) == 1
    assert "every turn" in result["episode"]["agent_text"] and result["turn_cap"]["phase"] == "plan"
