"""The plan phase of a plan-prefill trial (`robouse run --plan-prefill`).

A plan-prefill trial is one agent session in two phases, in one trial folder:

  1. plan: the agent gets the plan task (a text-only export of the same task: the robot does not move, the plan is the
     text of `robo done`) exactly as a trial of that task would get it: the same command, prompt, tools and workspace
     (Claude Code for claude-code and program, agy for antigravity-cli, Codex for codex). Its episode server runs that task; its output
     goes to <trial>/plan/, the plan to agent/plan.md.
  2. execute: the runner starts the scored task's episode server from the same reset and resumes the same session
     (`claude --resume <session>`, `agy --conversation <id>`, `codex exec resume <thread-id>`), whose new message is the scored task's own prompt
     followed by the execute instruction (recorded in agent/execute-prompt.txt). The session's earlier turns,
     including the plan, stay in the agent's context.

The plan phase counts against the trial's budgets: the execute phase gets the agent turns (the plan phase's model
requests: Claude Code's num_turns, agy's PreInvocation count, Codex's hooks or recorded stream fallback) and the agent wall clock the plan phase left. agy's
no-output watchdog (ROBOUSE_AGY_STALL_S) applies to each phase's invocation on its own. When the plan phase ends without a plan the execute phase does not start: the
scored episode is closed with a runner text that says why (the agent gave up, timed out or exited without `robo done`).

  <trial>/plan/config.json           the plan task, as a trial of it would record it
  <trial>/plan/agent/prompt.txt       the plan phase's prompt (Claude Code's stdin)
  <trial>/plan/agent/stdout.jsonl     Claude Code's stream for the plan phase; stderr.txt; trajectory.json (ATIF)
  <trial>/plan/episode/               the plan task's episode server output (signed result.json, observations)
  <trial>/plan/artifacts/observations the images the agent saw in the plan phase
  <trial>/agent/plan.md               the plan: the text of the plan phase's `robo done`
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import time
import uuid
from pathlib import Path

from .. import _maintainer, harnesses
from ..core.protocol import RUNNER_PREFIX
from ..harnesses import interface as iface
from ..tasks import Task

# the harnesses whose execute phase can resume the plan phase's session, and the plan phase's harness for each (a Text
# trial's: program's agent is Claude Code)
PLAN_HARNESSES = {
    "claude-code": "claude-code",
    "program": "claude-code",
    "antigravity-cli": "antigravity-cli",
    "codex": "codex",
}
EXECUTE_HARNESSES = tuple(PLAN_HARNESSES)
PLAN_HARNESS = "claude-code"  # (the Claude one)


def plan_harness(harness: str) -> str:
    return PLAN_HARNESSES[harness]


def refusal(
    task: Task, plan_task: Task, harness: str, instruction: str, extra: str, learnings: str | None
) -> str | None:
    """Why this trial cannot run as a plan-prefill trial, or None."""
    if harness not in EXECUTE_HARNESSES:
        return f"--plan-prefill resumes the plan phase's session: it runs with {', '.join(EXECUTE_HARNESSES)}, not {harness}"
    if harness == "codex":
        for key in ("OPENAI_API_KEY", "CODEX_API_KEY", "CODEX_ACCESS_TOKEN"):
            if os.environ.get(key):
                return f"Codex Plan Prefill requires a subscription login; unset {key}"
        if not os.environ.get("CODEX_HOME") and _maintainer.codex_accounts():
            return "Codex Plan Prefill requires a private login copy; select CODEX_HOME instead of an account pool"
    if not instruction.strip():
        return "--plan-prefill needs --plan-prefill-instruction (the message that tells the agent to execute its plan)"
    if extra or learnings:
        return "--plan-prefill cannot be combined with --extra-instruction or --prior-learnings"
    if plan_task.id != task.id:
        return f"the plan task {plan_task.id!r} is not the scored task {task.id!r}"
    if Path(plan_task.path).resolve() == Path(task.path).resolve():
        return "the plan task must be a separate (text-only) export of the scored task"
    return None


def run_plan_phase(
    plan_task: Task,
    *,
    tdir: Path,
    ws: Path,
    job_dir: Path,
    acting_task: Task,
    harness: str,
    model: str,
    image_plan: dict,
    cap: float,
    timeout: float,
    max_turns: int | None,
    seed: int | None,
    split: str | None,
    reasoning_effort: str | None,
    robot_framing: str,
) -> dict:
    """Run the plan phase in `ws` (the trial's workspace, which the execute phase reuses); returns its record:
    {proceed, stop_text, timed_out, session_id, num_turns, agent_s, outcome, plan_chars, exception, ...}. `exception`
    is an infrastructure failure of the plan phase (the trial then has no result)."""
    from ..agent_cli import _send
    from . import trial as T

    PLAN_HARNESS = plan_harness(harness)

    pdir = tdir / "plan"
    for sub in ("agent", "episode", "artifacts"):
        (pdir / sub).mkdir(parents=True, exist_ok=True)
    interface = iface.resolve(plan_task, None)
    iface.check(PLAN_HARNESS, interface)
    sock = f"/tmp/robouse-{uuid.uuid4().hex[:10]}.sock"
    ready = ws / ".robouse" / "ready"
    pcfg: dict = {
        "task": plan_task.id,
        "task_path": str(plan_task.path),
        "harness": PLAN_HARNESS,
        "model": model,
        "interface": interface,
        "seed": seed,
        "split": split,
        "agent_timeout_s": timeout,
        "robot_framing": robot_framing,
        "reasoning_effort": reasoning_effort or None,
        "max_turns": max_turns,
        "workspace": str(ws),
        "phase": "plan",
    }
    rec: dict = {"proceed": False, "stop_text": "", "timed_out": False, "exception": None, "turn_cap_reached": False}
    server, _, result_key = T._start_server(plan_task, pdir / "episode", sock, ws, ready, timeout + 60, seed, split)
    launch = None
    agent_rc = None
    timed_out = False
    t_agent = 0.0
    try:
        T._wait_ready(
            ready,
            server,
            timeout=float(plan_task.spec.get("ready_timeout_s", 300)),
            log=pdir / "episode" / "server.log",
        )
        (ws / ".robouse" / "socket").write_text(sock)
        base_env = T._base_env(
            PLAN_HARNESS, ws, sock, pdir, image_plan, cap, interface, robot_framing, reasoning_effort, max_turns, ""
        )
        base_env["_ROBOUSE_TRIAL"] = json.dumps({"seed": seed, "split": split, "timeout_s": timeout})
        launch = harnesses.build(PLAN_HARNESS, model, plan_task.instruction, ws, plan_task, base_env)
        if launch.stop_file is not None:
            raise RuntimeError("the plan phase runs its agent on its own login only, not through a model gateway")
        if launch.config:
            pcfg["harness_config"] = launch.config
        iface.apply(PLAN_HARNESS, launch, interface, ws, sock)
        # the agent sees neither the job, nor either task folder
        pcfg["sandbox"] = T._sandbox(PLAN_HARNESS, launch, ws, sock, [job_dir, plan_task.path, acting_task.path])
        # as a trial of the plan task: on stdin, or (in the sandbox, and for agy) on the wrapped command line
        launch.cmd, stdin_prompt = harnesses.prompt_to_stdin(launch.cmd)
        prompt = stdin_prompt if stdin_prompt is not None else harnesses.claude_prompt(launch.cmd)
        if prompt is None:
            prompt = launch.config.get("prompt")
        if prompt is None:
            raise RuntimeError(f"the plan phase's {PLAN_HARNESS} command has no prompt")
        if launch.turn_cap is not None:  # agy's turn cap reads the hook log and this phase's stream
            launch.turn_cap.stream = pdir / "agent" / "stdout.jsonl"
        (pdir / "agent" / "prompt.txt").write_text(prompt)
        pcfg["workspace_files"] = T._workspace_files(ws)
        (pdir / "config.json").write_text(json.dumps(pcfg, indent=2))
        with open(pdir / "agent" / "stdout.jsonl", "w") as out, open(pdir / "agent" / "stderr.txt", "w") as err:
            t0 = time.time()
            agent = subprocess.Popen(
                launch.cmd,
                cwd=ws,
                env=launch.env,
                stdout=out,
                stderr=err,
                stdin=subprocess.PIPE if stdin_prompt is not None else subprocess.DEVNULL,
                start_new_session=True,
            )
            if stdin_prompt is not None:
                T._feed_stdin(agent, stdin_prompt)
            T._ACTIVE_AGENTS.add(agent.pid)
            try:
                if T.INTERRUPTED.is_set():
                    raise KeyboardInterrupt
                agent_rc, timed_out = T._wait_agent(agent, timeout, None, launch.turn_cap)
            except KeyboardInterrupt:
                T.interrupt_all()
                try:
                    agent.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(agent.pid, signal.SIGKILL)
                    agent.wait()
                raise
            finally:
                t_agent = time.time() - t0
                T._ACTIVE_AGENTS.discard(agent.pid)
    except KeyboardInterrupt:
        if PLAN_HARNESS == "codex" and launch is not None and launch.stop is not None:
            launch.stop()
        raise
    except Exception as e:  # noqa: BLE001 - an infrastructure failure of the plan phase, recorded by the trial
        rec["exception"] = f"{type(e).__name__}: {e}"
    finally:
        try:
            st = _send({"op": "status", "runner": True}, path=sock)
        except OSError:
            st = {}
        if st.get("ok") and not st["result"]["finished"]:
            text = (
                f"{RUNNER_PREFIX} agent timed out" if timed_out else f"{RUNNER_PREFIX} agent exited without robo done"
            )
            try:
                _send({"op": "give_up", "text": text}, path=sock)
            except OSError:
                pass
        try:
            server.wait(timeout=5.0 if T.INTERRUPTED.is_set() else 60.0)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()
        for src, dst in (launch.notes.get("collect") or []) if launch else []:  # agy's hook log, with its phase
            where = ws / ".robouse" / src
            if where.is_file():
                shutil.copy(where, pdir / dst)
        for name in ("socket", "ready"):  # the execute phase's server writes its own
            (ws / ".robouse" / name).unlink(missing_ok=True)
        for f in sorted((ws / "observations").glob("*.png")):  # the execute phase's server numbers its images anew
            (pdir / "artifacts" / "observations").mkdir(exist_ok=True)
            shutil.copy(f, pdir / "artifacts" / "observations" / f.name)
            f.unlink()

    episode, verified = T._verdict(pdir / "episode" / "result.json", result_key)
    final = T._final_result(pdir, PLAN_HARNESS)
    from ..harnesses import turncap

    if PLAN_HARNESS == "antigravity-cli":  # the conversation and its model requests (the hook's count)
        from ..harnesses.antigravity_cli import flat_event

        flat = flat_event(final) if final else {}
        cap_rec = launch.turn_cap.record() if launch is not None and launch.turn_cap is not None else {}
        session = flat.get("conversation_id") if flat.get("status") == "SUCCESS" else None
        turns = (cap_rec.get("model_requests_started") if cap_rec.get("hook_events") else None) or flat.get("num_turns")
        cap_reached = bool(cap_rec.get("reached"))
        rec["turn_cap"] = cap_rec or None
    elif PLAN_HARNESS == "codex":
        stream = pdir / "agent" / "stdout.jsonl"
        sessions = []
        if stream.is_file():
            with stream.open() as lines:
                for line in lines:
                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(event, dict) and event.get("type") == "thread.started":
                        sessions.append(event.get("thread_id"))
        session = sessions[0] if len(sessions) == 1 else None
        tc = launch.turn_cap if launch is not None else None
        if tc is not None:
            tc.count.read(stream)
        cap_rec = tc.record() if tc is not None else {}
        if cap_rec.get("hook_events"):
            turns = cap_rec["model_requests_completed"]
        else:
            turns = cap_rec["stream_answers"] if tc is not None else turncap.StreamCount().read(stream)
        cap_reached = bool(cap_rec.get("reached"))
        rec["turn_cap"] = cap_rec
        rec["codex_home"] = launch.env.get("CODEX_HOME") if launch is not None else None
        # Preserve the private session, but stop this phase's hook server before
        # the execute phase installs the remaining turn budget in the same home.
        if tc is not None:
            tc.close()
    else:
        session, turns, cap_reached = (final or {}).get("session_id"), (final or {}).get("num_turns"), None
        cap_reached = turncap.claude_cap_reached(final)
    rec.update(
        agent_s=round(t_agent, 1),
        agent_return_code=agent_rc,
        timed_out=timed_out,
        outcome=episode.get("outcome"),
        session_id=session,
        num_turns=turns,
        plan_harness=PLAN_HARNESS,
        turn_cap_reached=cap_reached,
        harness_config=pcfg.get("harness_config"),
        sandbox=pcfg.get("sandbox"),
    )
    try:
        from .atif import write_trajectory

        write_trajectory(pdir, PLAN_HARNESS)
    except Exception as e:  # noqa: BLE001 - best effort, as for any trial
        (pdir / "agent" / "trajectory_error.txt").write_text(f"{type(e).__name__}: {e}")
    try:
        from .cost import trial_cost

        rec["cost"] = trial_cost(pdir, (launch.notes.get("model") if launch else model) or "", None)
    except Exception:  # noqa: BLE001
        rec["cost"] = None
    if rec["exception"] is None and not verified:
        rec["exception"] = (
            "VerdictError: the plan phase's result.json is missing or does not carry the server's signature"
        )
    if rec["exception"] is None and not timed_out and not rec["turn_cap_reached"]:
        rec["exception"] = T._harness_error(pdir, PLAN_HARNESS, agent_rc, episode)
    if rec["exception"] is not None:
        rec["exception"] = "PlanPhaseError: " + rec["exception"]
        return rec
    text = str(episode.get("agent_text") or "")
    if episode.get("outcome") == "done":
        (tdir / "agent" / "plan.md").write_text(text + ("\n" if text and not text.endswith("\n") else ""))
        rec["plan_chars"] = len(text)
    left_s = timeout - t_agent
    turns = rec["num_turns"]
    if episode.get("outcome") == "gave_up" and not text.startswith(RUNNER_PREFIX):
        rec["stop_text"] = f"{RUNNER_PREFIX} plan phase: the agent gave up: {text}"
    elif timed_out:
        rec["stop_text"] = f"{RUNNER_PREFIX} agent timed out in the plan phase"
    elif episode.get("outcome") != "done":
        rec["stop_text"] = f"{RUNNER_PREFIX} agent exited without robo done in the plan phase"
    elif not rec["session_id"] or not isinstance(turns, int):
        rec["exception"] = f"PlanPhaseError: the plan phase's {PLAN_HARNESS} stream names no session to resume"
    elif max_turns is not None and turns >= max_turns:
        rec["stop_text"] = f"{RUNNER_PREFIX} agent exited without robo done: the plan phase used every turn"
        rec["turn_cap_reached"] = True
    elif left_s < 1.0:
        rec["stop_text"] = f"{RUNNER_PREFIX} agent timed out: the plan phase used the wall clock"
        rec["timed_out"] = True
    else:
        rec["proceed"] = True
        rec["execute_timeout_s"] = round(left_s, 1)
        rec["execute_max_turns"] = None if max_turns is None else max_turns - turns
    return rec
