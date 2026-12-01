"""Convert raw harness output into an ATIF trajectory (agent/trajectory.json) and a video index
(artifacts/recording_index.json). See docs/viewer.md.

Inputs (all optional; missing or malformed files degrade to fewer steps, never to an exception):
  agent/stdout.jsonl       Claude Code stream-json, `codex exec --json` events, Gemini CLI stream-json, or plain text
  agent/mini_traj.json     mini-swe-agent trajectory
  agent/pi_session.jsonl   Pi session file (dimcode, kinex)
  agent/stdout.jsonl       show-harness client events (start, plan, decision, end), each with the robo requests it made
  agent/stdout.jsonl       jev client events (start, decision, end): Jev's answers to each decision's questions
  episode/trace.jsonl      every robo request the episode server handled: {t, steps, req, resp}
  episode/frames.jsonl     one line per video frame: {i, t, step}; the video plays them at FPS
  episode/result.json      outcome, agent_text, wall_time_s

Outputs
  agent/trajectory.json    ATIF-v1.7 (the agent trajectory format the BenchFlow viewer and trainer read). One user step with the
                           prompt, then one step per assistant message (Claude Code), per item (Codex), per
                           assistant turn (mini-swe-agent, Gemini CLI), per decision (show-harness, jev) or per group
                           of robo requests (oracle, noop).
  artifacts/recording_index.json
                           the BenchFlow viewer's recording index: for every trajectory step, the video
                           time span of the robo requests it made ({index, action, t_video_start_s,
                           t_video_end_s, ...}).

Aligning LLM tool calls with the trace. Neither Claude Code nor Codex timestamps its events, so tool calls
are matched to trace entries by order: each shell command consumes as many trace entries as it made robo
requests. That count is the larger of the `robo <subcommand>` invocations written in the command and the
result blocks in its output (loops print one block per call); then the state printed last in the output
(hand_pos and steps_used) is looked up in the trace to correct the end point. Requests the runner made
itself (status, the closing give_up) are not the agent's and become a final system step. A call of a `robo` MCP
tool (Claude Code `mcp__robo__act`, Codex `robo.act`, dimcode `dimos_robo_act_<hash>`) is treated as the equivalent
`robo` command: it made exactly one request, and its text result is what that command prints.

Kinex (a Pi session) timestamps every tool call and its result, and most of its robo requests come from its device
bridge, not from commands it wrote: each request goes to the tool call that was running when the episode server got it
(between the end of the previous call and the call's own result). Requests outside every call, such as the bridge's
first `robo info` and observation before Kinex starts, go to the final system step.

  python -m robouse.runner.atif TRIAL_DIR [TRIAL_DIR ...]     (re)build both files for existing trials
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
from bisect import bisect_right
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..core.protocol import is_runner_request
from .robo_calls import unexplained

FPS = 30
OBS_LIMIT = 4000  # characters kept of one tool result (head and tail)
MSG_LIMIT = 20000
ORACLE_ACTS_PER_STEP = 10
# History: what the harnesses ran in the trial folders whose config.json leaves the model empty (robouse 0.4.0 and
# earlier, when Baseten served the provider-prefixed defaults). A newer trial records its model, so these never change.
DEFAULT_MODELS = {
    "claude-code": "claude-opus-5-5",
    "codex": "gpt-6-astra",
    "claude-code-glm": "zai-org/GLM-5.3",
    "codex-glm": "zai-org/GLM-5.3",
    "mini-swe-agent-glm": "zai-org/GLM-5.3",
    "mini-swe-agent": "baseten/zai-org/GLM-5.3",
    "dimcode": "baseten/zai-org/GLM-5.3",
    "show-harness": "baseten/zai-org/GLM-5.3",
    "oracle": "scripted",
    "noop": "none",
}
ROBO_SUBCOMMANDS = ("info", "observe", "act", "move-to", "move_to", "grip", "skill", "done", "give-up", "give_up")
ROBO_RE = re.compile(r"(?:^|[^\w.-])robo\s+(" + "|".join(re.escape(s) for s in ROBO_SUBCOMMANDS) + r")(?![\w-])", re.M)
SCRIPT_RE = re.compile(r"(?:^|[\s;&|(])(?:python\d?(?:\.\d+)?|bash|sh|zsh|node|\./)", re.M)
LOOP_RE = re.compile(r"(?:^|[\s;&|(])(?:for|while|until)\s|\bxargs\b|\bseq\b", re.M)
RESULT_MARK_RE = re.compile(r'^(?:steps_used: |outcome: |error: |\{"ok": )', re.M)
HAND_RE = re.compile(r'(?<![\w"])"?hand_pos"?:\s*(\[[^\]]*\])')  # not left_hand_pos / right_hand_pos (two-arm robots)
STEPS_RE = re.compile(r'"?steps_used"?:\s*(\d+)')


# ---------------------------------------------------------------------------------------------
# small helpers


def _read_json(p: Path) -> Any:
    try:
        return json.loads(p.read_text(errors="replace"))
    except (OSError, ValueError):
        return None


def _read_jsonl(p: Path) -> list[dict]:
    out: list[dict] = []
    try:
        lines = p.read_text(errors="replace").splitlines()
    except OSError:
        return out
    for line in lines:
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if isinstance(d, dict):
            out.append(d)
    return out


def _clip(text: str, limit: int = OBS_LIMIT) -> str:
    if len(text) <= limit:
        return text
    head = int(limit * 0.7)
    tail = limit - head
    return f"{text[:head]}\n[... {len(text) - limit} characters omitted ...]\n{text[-tail:]}"


def _iso(epoch: float | None) -> str | None:
    if epoch is None:
        return None
    return datetime.fromtimestamp(epoch, tz=UTC).isoformat().replace("+00:00", "Z")


def _parse_iso(s: Any) -> float | None:
    if not isinstance(s, str):
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _text_of(content: Any) -> str:
    """Plain text of a tool result / message content (str, list of blocks, or anything else)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for b in content:
            if isinstance(b, dict):
                if b.get("type") == "text":
                    parts.append(str(b.get("text", "")))
                elif b.get("type") == "image":
                    parts.append("[image]")
                elif "text" in b:
                    parts.append(str(b["text"]))
            elif isinstance(b, str):
                parts.append(b)
        return "\n".join(parts)
    if isinstance(content, dict):
        return str(content.get("text") or json.dumps(content)[:OBS_LIMIT])
    return str(content)


def _unwrap_shell(cmd: str) -> str:
    """`/bin/zsh -lc 'robo info'` -> `robo info` (Codex wraps every command)."""
    m = re.match(r"^\S*/(?:ba|z)?sh\s+-l?c\s+(['\"])(.*)\1\s*$", cmd.strip(), re.S)
    if m:
        inner = m.group(2)
        return inner.replace("'\\''", "'") if m.group(1) == "'" else inner
    return cmd


def _label(cmd: str, limit: int = 90) -> str:
    one = " ".join(cmd.split())
    return one if len(one) <= limit else one[: limit - 1] + "…"


# ---------------------------------------------------------------------------------------------
# intermediate representation: a list of steps, each a dict
#   {source, message, reasoning, calls: [{id, name, args, command, output, is_error, images}],
#    model, metrics, epoch, extra}


def _step(source: str, message: str = "", **kw) -> dict:
    return {
        "source": source,
        "message": message,
        "reasoning": kw.get("reasoning"),
        "calls": kw.get("calls") or [],
        "model": kw.get("model"),
        "metrics": kw.get("metrics"),
        "epoch": kw.get("epoch"),
        "extra": kw.get("extra") or {},
        "notes": kw.get("notes") or [],
    }


def _call(cid: str, name: str, args: dict, command: str | None = None) -> dict:
    return {
        "id": cid,
        "name": name,
        "args": args if isinstance(args, dict) else {"input": args},
        "command": command,
        "output": None,
        "is_error": None,
        "images": [],
        "trace": [],
        "epoch_start": None,  # when the agent made the call (Claude Code stamps its events)
        "epoch_end": None,
    }


# ---------------------------------------------------------------------------------------------
# Claude Code stream-json


def _event_epoch(ev: dict) -> float | None:
    """The time Claude Code stamped on a stream-json event (ISO 8601), or None."""
    ts = ev.get("timestamp")
    if not isinstance(ts, str):
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _parse_claude(events: list[dict], trial: Path) -> tuple[list[dict], dict]:
    steps: list[dict] = []
    by_msg: dict[str, dict] = {}
    by_call: dict[str, dict] = {}
    meta: dict[str, Any] = {"events": len(events)}
    for ev in events:
        et = ev.get("type")
        if et == "system" and ev.get("subtype") == "init":
            meta.update(
                {
                    k: ev.get(k)
                    for k in ("session_id", "model", "cwd", "claude_code_version", "permissionMode")
                    if ev.get(k)
                }
            )
            meta["tools"] = ev.get("tools")
        elif et == "system":
            # api retries, compaction and similar notices: keep them visible
            sub = ev.get("subtype") or "system"
            txt = ev.get("message") or ev.get("error") or ev.get("content") or ""
            if sub not in ("init",) and (txt or sub in ("api_retry", "compact_boundary")):
                steps.append(
                    _step("system", _clip(f"[{sub}] {_text_of(txt) if not isinstance(txt, str) else txt}".strip()))
                )
        elif et == "assistant":
            msg = ev.get("message") or {}
            mid = msg.get("id") or f"anon-{len(steps)}"
            st = by_msg.get(mid)
            if st is None:
                st = _step("agent", model=msg.get("model"))
                by_msg[mid] = st
                steps.append(st)
                u = msg.get("usage") or {}
                if u:
                    cached = int(u.get("cache_read_input_tokens") or 0)
                    prompt = int(u.get("input_tokens") or 0) + cached + int(u.get("cache_creation_input_tokens") or 0)
                    st["metrics"] = {
                        "prompt_tokens": prompt,
                        "completion_tokens": int(u.get("output_tokens") or 0),
                        "cached_tokens": cached,
                    }
            texts, thinks = [], []
            for b in msg.get("content") or []:
                if not isinstance(b, dict):
                    continue
                bt = b.get("type")
                if bt == "text":
                    texts.append(str(b.get("text", "")))
                elif bt == "thinking":
                    if b.get("thinking"):
                        thinks.append(str(b["thinking"]))
                elif bt == "redacted_thinking":
                    thinks.append("[redacted thinking]")
                elif bt in ("tool_use", "server_tool_use"):
                    inp = b.get("input") if isinstance(b.get("input"), dict) else {"input": b.get("input")}
                    name = str(b.get("name") or "tool")
                    cmd = inp.get("command") if name == "Bash" and isinstance(inp.get("command"), str) else None
                    c = _call(str(b.get("id") or f"call-{len(by_call)}"), name, inp, cmd)
                    c["epoch_start"] = _event_epoch(ev)
                    st["calls"].append(c)
                    by_call[c["id"]] = c
            if texts:
                st["message"] = "\n\n".join(x for x in [st["message"], *texts] if x)
            if thinks:
                st["reasoning"] = "\n\n".join(x for x in [st["reasoning"] or "", *thinks] if x)
            if ev.get("error"):
                st["extra"]["error"] = ev.get("error")
        elif et == "user":
            msg = ev.get("message") or {}
            content = msg.get("content")
            if isinstance(content, str):
                if content.strip():
                    steps.append(_step("user", _clip(content, MSG_LIMIT)))
                continue
            for b in content or []:
                if not isinstance(b, dict):
                    continue
                if b.get("type") == "tool_result":
                    c = by_call.get(str(b.get("tool_use_id")))
                    out = b.get("content")
                    text = _text_of(out)
                    if c is None:
                        steps.append(_step("system", _clip(f"[tool result without a matching call] {text}")))
                        continue
                    c["output"] = text
                    c["is_error"] = bool(b.get("is_error"))
                    c["epoch_end"] = _event_epoch(ev)
                    if isinstance(out, list):
                        c["images"] += [x for x in out if isinstance(x, dict) and x.get("type") == "image"]
                elif b.get("type") == "text" and str(b.get("text", "")).strip():
                    steps.append(_step("user", _clip(str(b["text"]), MSG_LIMIT)))
        elif et == "result":
            meta["result"] = {
                k: ev.get(k)
                for k in (
                    "subtype",
                    "is_error",
                    "num_turns",
                    "duration_ms",
                    "duration_api_ms",
                    "total_cost_usd",
                    "stop_reason",
                    "usage",
                    "modelUsage",
                    "result",
                    "api_error_status",
                )
                if ev.get(k) is not None
            }
        elif et == "rate_limit_event":
            info = ev.get("rate_limit_info") or {}
            if info.get("status") not in (None, "allowed", "allowed_warning"):
                steps.append(_step("system", f"[rate limit] {json.dumps(info)[:500]}"))
    # Read of an observation image: point the image at the saved copy instead of embedding base64
    for c in by_call.values():
        if c["images"]:
            fp = str(c["args"].get("file_path") or "")
            name = os.path.basename(fp)
            if name and (trial / "artifacts" / "observations" / name).is_file():
                c["image_paths"] = [f"../artifacts/observations/{name}"]
    return steps, meta


def _claude_final(meta: dict) -> dict | None:
    r = meta.get("result") or {}
    u = r.get("usage") or {}
    if not r:
        return None
    cached = int(u.get("cache_read_input_tokens") or 0)
    prompt = int(u.get("input_tokens") or 0) + cached + int(u.get("cache_creation_input_tokens") or 0)
    completion = u.get("output_tokens")
    mu = r.get("modelUsage")
    if isinstance(mu, dict) and mu:  # the whole session, subagents included; `usage` covers the main thread only
        tot = lambda k: sum(int((m or {}).get(k) or 0) for m in mu.values() if isinstance(m, dict))
        cached = tot("cacheReadInputTokens")
        prompt = tot("inputTokens") + cached + tot("cacheCreationInputTokens")
        completion = tot("outputTokens")
    fm: dict[str, Any] = {
        "total_prompt_tokens": prompt or None,
        "total_completion_tokens": completion,
        "total_cached_tokens": cached or None,
        "total_cost_usd": r.get("total_cost_usd"),
    }
    fm["extra"] = {k: r[k] for k in ("subtype", "num_turns", "duration_ms", "stop_reason", "is_error") if k in r}
    return {k: v for k, v in fm.items() if v is not None}


# ---------------------------------------------------------------------------------------------
# Codex exec --json


def _parse_codex(events: list[dict], trial: Path) -> tuple[list[dict], dict]:
    steps: list[dict] = []
    meta: dict[str, Any] = {"events": len(events), "usage": []}
    pending_reasoning: list[str] = []

    def add(st: dict) -> None:
        if pending_reasoning and st["source"] == "agent":
            st["reasoning"] = "\n\n".join(pending_reasoning)
            pending_reasoning.clear()
        steps.append(st)

    items: dict[str, dict] = {}
    seq: list[Any] = []  # item ids (first-seen order) and system steps, in stream order
    for ev in events:
        et = ev.get("type")
        if et == "thread.started":
            meta["session_id"] = ev.get("thread_id")
        elif et in ("item.started", "item.updated", "item.completed"):
            it = ev.get("item") or {}
            iid = str(it.get("id") or f"item-{len(seq)}")
            if iid not in items:
                seq.append(iid)
            prev = items.get(iid, {})
            items[iid] = {**prev, **it, "_done": et == "item.completed" or prev.get("_done", False)}
        elif et == "turn.completed":
            meta["usage"].append(ev.get("usage") or {})
        elif et in ("turn.failed", "error"):
            err = ev.get("error") or ev.get("message") or ev
            seq.append(_step("system", _clip(f"[{et}] {err if isinstance(err, str) else json.dumps(err)}")))
    for s in seq:
        if isinstance(s, dict):
            add(s)
            continue
        it = items[s]
        typ = it.get("type")
        if typ == "reasoning":
            if it.get("text"):
                pending_reasoning.append(str(it["text"]))
        elif typ == "agent_message":
            add(_step("agent", _clip(str(it.get("text", "")), MSG_LIMIT)))
        elif typ == "command_execution":
            raw = str(it.get("command", ""))
            cmd = _unwrap_shell(raw)
            c = _call(str(it.get("id")), "shell", {"command": cmd}, cmd)
            c["output"] = (
                it.get("aggregated_output")
                if it.get("_done")
                else (it.get("aggregated_output") or "[no result: command did not finish]")
            )
            c["is_error"] = it.get("exit_code") not in (0, None) or it.get("status") == "failed"
            c["exit_code"] = it.get("exit_code")
            add(_step("agent", calls=[c]))
        elif typ == "file_change":
            c = _call(str(it.get("id")), "apply_patch", {"changes": it.get("changes")})
            c["output"] = it.get("status")
            add(_step("agent", calls=[c]))
        elif typ == "mcp_tool_call":
            c = _call(str(it.get("id")), f"{it.get('server')}.{it.get('tool')}", it.get("arguments") or {})
            c["output"] = _text_of(
                (it.get("result") or {}).get("content") if isinstance(it.get("result"), dict) else it.get("result")
            ) or it.get("error")
            add(_step("agent", calls=[c]))
        elif typ == "web_search":
            c = _call(str(it.get("id")), "web_search", {"query": it.get("query")})
            add(_step("agent", calls=[c]))
        elif typ == "todo_list":
            items_txt = "\n".join(
                f"[{'x' if t.get('completed') else ' '}] {t.get('text')}"
                for t in it.get("items") or []
                if isinstance(t, dict)
            )
            add(_step("agent", f"(plan)\n{items_txt}"))
        elif typ == "error":
            add(_step("system", _clip(f"[codex] {it.get('message', '')}")))
        else:
            add(_step("agent", _clip(f"[{typ}] {json.dumps({k: v for k, v in it.items() if not k.startswith('_')})}")))
    if pending_reasoning:
        steps.append(_step("agent", "", reasoning="\n\n".join(pending_reasoning)))
    return steps, meta


def _codex_final(meta: dict) -> dict | None:
    us = meta.get("usage") or []
    if not us:
        return None
    tot = lambda k: sum(int(u.get(k) or 0) for u in us)
    fm = {
        "total_prompt_tokens": tot("input_tokens"),
        "total_completion_tokens": tot("output_tokens"),
        "total_cached_tokens": tot("cached_input_tokens"),
    }
    fm["extra"] = {"reasoning_output_tokens": tot("reasoning_output_tokens"), "turns": len(us)}
    return fm


# ---------------------------------------------------------------------------------------------
# Gemini CLI stream-json (`gemini --output-format stream-json`): init, message (the user's prompt, then the
# assistant's text in deltas), tool_use and tool_result (matched by tool_id), error, and a final result with the
# session's token totals. One agent step per model turn: its text and the tool calls it made before their results.


def _parse_gemini(events: list[dict], trial: Path) -> tuple[list[dict], dict]:
    steps: list[dict] = []
    by_call: dict[str, dict] = {}
    meta: dict[str, Any] = {"events": len(events)}
    cur: dict | None = None  # the current model turn's step

    def turn(epoch: float | None, after_results: bool) -> dict:
        """The current turn's step, or a new one when there is none or (after_results) its calls have results."""
        nonlocal cur
        if cur is None or (after_results and any(c["output"] is not None for c in cur["calls"])):
            cur = _step("agent", epoch=epoch)
            steps.append(cur)
        return cur

    for ev in events:
        et = ev.get("type")
        epoch = _parse_iso(ev.get("timestamp"))
        if et == "init":
            meta.update({k: ev.get(k) for k in ("session_id", "model") if ev.get(k)})
        elif et == "message" and ev.get("role") == "user":
            steps.append(_step("user", _clip(str(ev.get("content") or ""), MSG_LIMIT), epoch=epoch))
            cur = None
        elif et == "message":
            st = turn(epoch, after_results=bool(cur and cur["calls"]))  # text after tool calls is the next turn
            st["message"] += str(ev.get("content") or "")
        elif et == "tool_use":
            args = ev.get("parameters") if isinstance(ev.get("parameters"), dict) else {"input": ev.get("parameters")}
            name = str(ev.get("tool_name") or "tool")
            cmd = args.get("command") if name == "run_shell_command" and isinstance(args.get("command"), str) else None
            c = _call(str(ev.get("tool_id") or f"call-{len(by_call)}"), name, args, cmd)
            turn(epoch, after_results=True)["calls"].append(c)
            by_call[c["id"]] = c
        elif et == "tool_result":
            c = by_call.get(str(ev.get("tool_id")))
            err = ev.get("error") if isinstance(ev.get("error"), dict) else {}
            text = str(ev.get("output") or err.get("message") or "")
            if c is None:
                steps.append(_step("system", _clip(f"[tool result without a matching call] {text}"), epoch=epoch))
                continue
            c["output"] = text
            c["is_error"] = ev.get("status") == "error"
            c["epoch_end"] = epoch
            name = os.path.basename(str(c["args"].get("file_path") or ""))
            if c["name"] == "read_file" and name and (trial / "artifacts" / "observations" / name).is_file():
                c["image_paths"] = [f"../artifacts/observations/{name}"]
        elif et == "error":
            steps.append(
                _step("system", _clip(f"[{ev.get('severity') or 'error'}] {ev.get('message', '')}"), epoch=epoch)
            )
        elif et == "result":
            meta["result"] = {k: ev.get(k) for k in ("status", "error", "stats") if ev.get(k) is not None}
            if ev.get("status") == "error":
                err = ev.get("error")
                text = err.get("message") if isinstance(err, dict) else err
                steps.append(_step("system", _clip(f"[result: error] {text or ''}".strip()), epoch=epoch))
    for st in steps:
        if st["source"] == "agent":
            st["message"] = _clip(st["message"], MSG_LIMIT)
    return steps, meta


def _gemini_final(meta: dict) -> dict | None:
    stats = (meta.get("result") or {}).get("stats") or {}
    if not stats:
        return None
    prompt, total, out = (int(stats.get(k) or 0) for k in ("input_tokens", "total_tokens", "output_tokens"))
    return {
        "total_prompt_tokens": prompt,
        # output_tokens counts the answer only; the total adds the thinking tokens, which Google bills as output
        "total_completion_tokens": max(total - prompt, out),
        "total_cached_tokens": int(stats.get("cached") or 0),
        "extra": {
            "output_tokens": out,
            "thinking_tokens": max(total - prompt - out, 0),
            **{k: stats[k] for k in ("duration_ms", "tool_calls", "models") if k in stats},
        },
    }


# ---------------------------------------------------------------------------------------------
# Antigravity CLI stream-json (`agy -p --output-format stream-json`). Each line names its type in `event` and carries
# its fields in an object under that name ({"event": "step_update", "step_update": {...}}; flat lines, as older builds
# and stand-ins write, are read too: harnesses.antigravity_cli.flat_event):
#   init         model, cwd, tools, permission_mode (and the conversation_id)
#   step_update  one update of one step of the conversation (conversation_id, step_index), state ACTIVE then DONE or
#                ERROR, by step_type:
#                  user_input      the prompt (agy 1.5.20 sends no text for it: the trial's prompt is used instead)
#                  agent_response  one model request: its text in `text_delta` pieces over the ACTIVE and DONE updates,
#                                  its token usage and duration on DONE
#                  tool            a tool call (tool_name; tool_info {name, parameters, output, error}), which the
#                                  agent_response before it asked for
#                  subagent        a subagent call (tool_name invoke_subagent; subagent_info)
#   result       status, response (the final answer), duration_seconds, num_turns, usage, error
# The harness's pseudo-terminal driver stamps each line with `robouse_t` (epoch seconds), so a tool call spans its first
# update to its last and robo requests are placed in the calls by time (_align_by_call_times).
# One agent step per agent_response, holding its text, its usage and the tool and subagent calls that follow it. Any
# other step type or event becomes a step of its own with its fields, so nothing agy reports is lost.

AGY_RUNNING = ("ACTIVE", "PENDING", "RUNNING", "WAITING", "")
AGY_EXIT_RE = re.compile(r"Command exited with code (-?\d+)")
AGY_PATH_ARGS = ("AbsolutePath", "Path", "FilePath", "file_path", "path", "TargetFile")


def _agy_epoch(ev: dict) -> float | None:
    t = ev.get("robouse_t")
    return float(t) if _finite(t) else None


def _agy_text(x: Any) -> str:
    if x is None:
        return ""
    return (x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)).replace("\r\n", "\n")


def _agy_brief(d: dict) -> str:
    keep = {k: v for k, v in d.items() if k not in ("event", "robouse_t", "conversation_id")}
    return _clip(json.dumps(keep, ensure_ascii=False))


def _parse_agy(events: list[dict], trial: Path) -> tuple[list[dict], dict]:
    from ..harnesses.antigravity_cli import flat_event

    steps: list[dict] = []
    meta: dict[str, Any] = {"events": len(events), "usage": [], "step_types": {}}
    by_key: dict[tuple, dict] = {}  # (conversation, step_index) -> its step (agent, user, other) or call
    cur: dict | None = None  # the latest agent step: tool calls after it are its own

    def agent(epoch: float | None) -> dict:
        nonlocal cur
        if cur is None:
            cur = _step("agent", epoch=epoch)
            steps.append(cur)
        return cur

    for raw in events:
        ev = flat_event(raw)
        et = ev.get("event")
        epoch = _agy_epoch(ev)
        if et == "init":
            meta.update({k: ev.get(k) for k in ("model", "cwd", "permission_mode", "tools") if ev.get(k)})
            if ev.get("conversation_id"):
                meta["session_id"] = ev["conversation_id"]
            continue
        if et == "result":
            meta["result"] = {
                k: ev.get(k)
                for k in ("status", "error", "usage", "num_turns", "duration_seconds", "finished_reason")
                if ev.get(k) is not None
            }
            if isinstance(ev.get("response"), str) and ev["response"]:
                meta["result"]["result"] = ev["response"]
            if ev.get("status") not in (None, "SUCCESS"):
                err = ev.get("error")
                text = (err.get("message") if isinstance(err, dict) else err) or ev.get("finished_reason") or ""
                steps.append(_step("system", _clip(f"[result: {ev.get('status')}] {text}".strip()), epoch=epoch))
            continue
        if et != "step_update":
            steps.append(_step("system", f"[agy {et or 'event'}] {_agy_brief(ev)}", epoch=epoch))
            continue
        kind = str(ev.get("step_type") or "")
        state = str(ev.get("state") or "")
        meta["step_types"][kind] = meta["step_types"].get(kind, 0) + (state not in AGY_RUNNING)
        key = (ev.get("conversation_id"), ev.get("step_index"))
        delta = ev.get("text_delta") if isinstance(ev.get("text_delta"), str) else ""
        think = next((ev[k] for k in ("thinking_delta", "thinking") if isinstance(ev.get(k), str)), "")
        done = state not in AGY_RUNNING
        if kind == "user_input":
            st = by_key.get(key)
            if st is None:
                st = by_key[key] = _step("user", epoch=epoch)
                st["_agy_user"] = True
                steps.append(st)
            st["message"] += delta or (ev.get("text") if isinstance(ev.get("text"), str) else "")
            cur = None
        elif kind == "agent_response":
            st = by_key.get(key)
            if st is None:
                st = by_key[key] = cur = _step("agent", epoch=epoch)
                steps.append(st)
            st["message"] += delta
            if think:
                st["reasoning"] = (st["reasoning"] or "") + think
            u = ev.get("usage")
            if done and isinstance(u, dict):
                meta["usage"].append(u)
                cached = int(u.get("cache_read_tokens") or 0)
                st["metrics"] = {
                    "prompt_tokens": int(u.get("input_tokens") or 0) + cached,
                    "completion_tokens": int(u.get("output_tokens") or 0) + int(u.get("thinking_tokens") or 0),
                    "cached_tokens": cached,
                }
                if u.get("thinking_tokens"):
                    st["extra"]["thinking_tokens"] = int(u["thinking_tokens"])
            if done and _finite(ev.get("duration_seconds")):
                st["extra"]["duration_s"] = round(float(ev["duration_seconds"]), 3)
            if isinstance(ev.get("error"), (dict, str)) or state == "ERROR":
                st["extra"]["error"] = ev.get("error") or state
        elif kind in ("tool", "subagent") or isinstance(ev.get("tool_info"), dict):
            info = ev.get("tool_info") if isinstance(ev.get("tool_info"), dict) else {}
            sub = ev.get("subagent_info") if isinstance(ev.get("subagent_info"), dict) else None
            name = str(info.get("name") or ev.get("tool_name") or kind or "tool")
            if sub is not None:
                params = sub
            elif isinstance(info.get("parameters"), dict):
                params = info["parameters"]
            elif "parameters" in info:
                params = {"input": info["parameters"]}
            else:
                params = {}
            c = by_key.get(key)
            if c is None:
                c = by_key[key] = _call(f"step-{key[1]}", name, dict(params))
                c["epoch_start"] = epoch
                c["agy_step_type"] = kind
                agent(epoch)["calls"].append(c)
            elif params and not c["args"]:
                c["args"] = dict(params)
            elif sub is not None and done and params and params != c["args"]:
                c["subagent_result"] = params  # the subagents' state when the call ended
            cmd = c["args"].get("CommandLine") if name == "run_command" else None
            if isinstance(cmd, str):
                c["command"] = cmd
            # agy cuts a long parameter in the stream to about 500 characters ending in "…"
            if any(_agy_cut(v) for v in c["args"].values()):
                c["args_truncated"] = True
            err = info.get("error") if info.get("error") is not None else ev.get("error")
            if info.get("output") is not None:
                c["output"] = _agy_text(info["output"])
            if err is not None:
                msg = err.get("message") if isinstance(err, dict) else err
                c["output"] = "\n".join(x for x in (c["output"], _agy_text(msg or err)) if x)
                c["is_error"] = True
            if done:
                c["epoch_end"] = epoch
                if state == "ERROR":
                    c["is_error"] = True
                elif c["is_error"] is None:
                    c["is_error"] = False
                if c["output"] is None:
                    said = _agy_text(c["subagent_result"]) if c.get("subagent_result") else ""
                    if state == "ERROR":
                        said = f"[{name} ended in state ERROR without a message] {said}".strip()
                    c["output"] = said
                if _finite(ev.get("duration_seconds")):
                    c["duration_s"] = round(float(ev["duration_seconds"]), 3)
                m = AGY_EXIT_RE.search(c["output"] or "") if c["command"] else None
                if m:
                    c["exit_code"] = int(m.group(1))
                    c["is_error"] = c["is_error"] or c["exit_code"] != 0
                path = next((c["args"][k] for k in AGY_PATH_ARGS if isinstance(c["args"].get(k), str)), "")
                base = os.path.basename(path)
                if not c["is_error"] and base.lower().endswith((".png", ".jpg", ".jpeg")):
                    if (trial / "artifacts" / "observations" / base).is_file():
                        c["image_paths"] = [f"../artifacts/observations/{base}"]
                    elif not c["output"]:
                        # an image the agent made itself (a crop, say): agy shows it to the model but streams no output
                        c["output"] = f"[image {path}, shown to the model; not kept with the trial]"
        else:
            # a step type this converter does not know: kept, with everything its latest update says
            st = by_key.get(key)
            if st is None:
                st = by_key[key] = _step("system", epoch=epoch)
                steps.append(st)
            st["message"] = f"[agy step {kind or '?'} {state}] {_agy_brief(ev)}"
    for st in steps:
        if st["source"] in ("agent", "user"):
            st["message"] = _clip(st["message"], MSG_LIMIT)
    # agy sends no text for the prompt: an empty user step is dropped, and the trial's own prompt goes first instead
    steps = [st for st in steps if not (st.pop("_agy_user", False) and not st["message"].strip())]
    meta["step_types"] = {k: v for k, v in meta["step_types"].items() if v}
    meta["full_arguments"] = _agy_full_args([c for st in steps for c in st.get("calls", [])], trial)
    return steps, meta


def _agy_cut(v: Any) -> bool:
    return isinstance(v, str) and len(v) >= 400 and v.endswith("\u2026")


def _agy_full_args(calls: list[dict], trial: Path) -> int | None:
    """Put back the arguments agy's stream cut short, from the PreToolUse hook's records of the same calls (the
    trial's agent/robouse-hooks.jsonl), which hold them whole; the number put back, or None without the log. The
    stream names no call id: a call takes the next record of its tool whose arguments agree with the stream's, a cut
    one where the whole value starts as the stream's does. A call none agrees with keeps `args_truncated`."""
    from ..harnesses.antigravity_cli import HOOK_LOG

    try:
        lines = (trial / "agent" / HOOK_LOG).read_text().splitlines()
    except OSError:
        return None
    recs: dict[str, list[dict]] = {}
    for line in lines:
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if isinstance(r, dict) and r.get("event") == "PreToolUse" and isinstance(r.get("args"), dict):
            recs.setdefault(str(r.get("tool") or ""), []).append(r["args"])

    def agrees(mine: dict, whole: dict) -> bool:
        shared = [k for k in mine if k in whole]
        for k in shared:
            v, w = mine[k], whole[k]
            if _agy_cut(v):
                if not (isinstance(w, str) and w.startswith(v[:-1].rstrip())):
                    return False
            elif v != w and str(v) != str(w):
                return False
        return bool(shared) or not mine

    pos: dict[str, int] = {}
    restored = 0
    for c in calls:
        if c.get("agy_step_type") != "tool":
            continue
        mine, queue = recs.get(c["name"], []), pos.get(c["name"], 0)
        j = next((j for j in range(queue, len(mine)) if agrees(c["args"], mine[j])), None)
        if j is None:
            continue
        pos[c["name"]] = j + 1
        if not c.get("args_truncated"):
            continue
        whole = mine[j]
        for k, v in list(c["args"].items()):
            if _agy_cut(v) and isinstance(whole.get(k), str):
                c["args"][k] = whole[k]
        if c["name"] == "run_command" and isinstance(c["args"].get("CommandLine"), str):
            c["command"] = c["args"]["CommandLine"]
        if not any(_agy_cut(v) for v in c["args"].values()):
            c.pop("args_truncated", None)
            restored += 1
    return restored


def _agy_final(meta: dict) -> dict | None:
    usage = (meta.get("result") or {}).get("usage") or {}
    if (not isinstance(usage, dict) or not usage) and meta.get("usage"):
        # no final result (agy was stopped): the sum of each model request's own usage
        usage = {
            k: sum(int((u or {}).get(k) or 0) for u in meta["usage"])
            for k in ("input_tokens", "output_tokens", "thinking_tokens", "cache_read_tokens")
        }
        meta.setdefault("result", {})
    if not isinstance(usage, dict) or not usage:
        return None
    n = lambda k: int(usage.get(k) or 0)
    return {
        # agy's input_tokens leaves out the cached part (total_tokens = input + output); the prompt is both
        "total_prompt_tokens": n("input_tokens") + n("cache_read_tokens"),
        "total_completion_tokens": n("output_tokens") + n("thinking_tokens"),
        "total_cached_tokens": n("cache_read_tokens"),
        "extra": {
            "output_tokens": n("output_tokens"),
            "thinking_tokens": n("thinking_tokens"),
            **{k: meta["result"][k] for k in ("num_turns", "duration_seconds") if k in meta["result"]},
        },
    }


# ---------------------------------------------------------------------------------------------
# mini-swe-agent (mini_traj.json, trajectory_format mini-swe-agent-1.x)


def _parse_mini(data: dict) -> tuple[list[dict], dict]:
    steps: list[dict] = []
    meta: dict[str, Any] = {"info": {k: v for k, v in (data.get("info") or {}).items() if k != "config"}}
    by_call: dict[str, dict] = {}
    last_agent: dict | None = None
    msgs = data.get("messages") or []
    for i, m in enumerate(msgs):
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        ex = m.get("extra") or {}
        epoch = ex.get("timestamp") if isinstance(ex.get("timestamp"), (int, float)) else None
        content = _text_of(m.get("content"))
        if role == "system":
            continue  # the harness's own system prompt; the task is the first user message
        if role == "assistant":
            st = _step("agent", _clip(content, MSG_LIMIT), epoch=epoch, model=None)
            st["reasoning"] = m.get("reasoning_content") or None
            tcs = m.get("tool_calls") or []
            for tc in tcs:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") or {}
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except ValueError:
                    args = {"raw": fn.get("arguments")}
                cmd = args.get("command") if isinstance(args, dict) else None
                c = _call(
                    str(tc.get("id") or f"call-{i}"),
                    str(fn.get("name") or "bash"),
                    args,
                    cmd if isinstance(cmd, str) else None,
                )
                st["calls"].append(c)
                by_call[c["id"]] = c
            if not tcs:  # text-based format: actions parsed from ```bash blocks
                for k, a in enumerate(ex.get("actions") or []):
                    if isinstance(a, dict) and isinstance(a.get("command"), str):
                        c = _call(f"call-{i}-{k}", "bash", {"command": a["command"]}, a["command"])
                        st["calls"].append(c)
            u = (ex.get("response") or {}).get("usage") if isinstance(ex.get("response"), dict) else None
            if isinstance(u, dict):
                st["metrics"] = {
                    "prompt_tokens": u.get("prompt_tokens"),
                    "completion_tokens": u.get("completion_tokens"),
                    "cost_usd": ex.get("cost"),
                }
            steps.append(st)
            last_agent = st
        elif role == "tool" or (role == "user" and last_agent is not None and "raw_output" in ex):
            c = by_call.get(str(m.get("tool_call_id")))
            if c is None and last_agent is not None:
                c = next((x for x in last_agent["calls"] if x["output"] is None), None)
            if c is None:
                steps.append(_step("system", _clip(content), epoch=epoch))
                continue
            c["output"] = ex.get("raw_output") if isinstance(ex.get("raw_output"), str) else content
            c["is_error"] = ex.get("returncode") not in (0, None)
            c["epoch_end"] = epoch
        elif role == "user":
            steps.append(_step("user", _clip(content, MSG_LIMIT), epoch=epoch))
        elif role == "exit":
            steps.append(_step("system", f"[exit] {content} {json.dumps(ex)[:500] if ex else ''}".strip(), epoch=epoch))
    return steps, meta


# ---------------------------------------------------------------------------------------------
# Pi session file (dimcode, kinex): {"type": "session"} header, then {"type": "message", "message": AgentMessage} entries

PI_HARNESSES = ("dimcode", "kinex")


def _parse_pi(entries: list[dict], trial: Path) -> tuple[list[dict], dict]:
    steps: list[dict] = []
    by_call: dict[str, dict] = {}
    meta: dict[str, Any] = {"events": len(entries), "usage": []}
    for ev in entries:
        et = ev.get("type")
        if et == "session":
            meta.update({"session_id": ev.get("id"), "cwd": ev.get("cwd")})
            continue
        if et == "compaction":
            steps.append(_step("system", _clip(f"[compaction] {ev.get('summary', '')}")))
            continue
        if et == "model_change":
            if steps:  # the first one is the session's initial model, not a change
                steps.append(_step("system", f"[model change] {ev.get('provider')}/{ev.get('modelId')}"))
            else:
                meta["model"] = f"{ev.get('provider')}/{ev.get('modelId')}"
            continue
        if et not in ("message", "custom_message"):
            continue
        m = ev.get("message") if et == "message" else {"role": "custom", "content": ev.get("content")}
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        ts = m.get("timestamp")
        epoch = ts / 1000 if isinstance(ts, (int, float)) else _parse_iso(ev.get("timestamp"))
        if role == "user":
            steps.append(_step("user", _clip(_text_of(m.get("content")), MSG_LIMIT), epoch=epoch))
        elif role == "assistant":
            st = _step("agent", model=m.get("model"), epoch=epoch)
            texts, thinks = [], []
            for b in m.get("content") or []:
                if not isinstance(b, dict):
                    continue
                if b.get("type") == "text":
                    texts.append(str(b.get("text", "")))
                elif b.get("type") == "thinking" and b.get("thinking"):
                    thinks.append(str(b["thinking"]))
                elif b.get("type") == "toolCall":
                    args = b.get("arguments") if isinstance(b.get("arguments"), dict) else {"input": b.get("arguments")}
                    name = str(b.get("name") or "tool")
                    cmd = args.get("command") if name == "bash" and isinstance(args.get("command"), str) else None
                    c = _call(str(b.get("id") or f"call-{len(by_call)}"), name, args, cmd)
                    st["calls"].append(c)
                    by_call[c["id"]] = c
            st["message"] = _clip("\n\n".join(texts), MSG_LIMIT)
            st["reasoning"] = "\n\n".join(thinks) or None
            u = m.get("usage") or {}
            if u:
                meta["usage"].append(u)
                cached = int(u.get("cacheRead") or 0)
                st["metrics"] = {
                    "prompt_tokens": int(u.get("input") or 0) + cached + int(u.get("cacheWrite") or 0),
                    "completion_tokens": int(u.get("output") or 0),
                    "cached_tokens": cached,
                }
            if m.get("errorMessage"):
                st["extra"]["error"] = m["errorMessage"]
            if m.get("stopReason"):
                st["extra"]["stop_reason"] = m["stopReason"]
            steps.append(st)
        elif role == "toolResult":
            c = by_call.get(str(m.get("toolCallId")))
            text = _text_of(m.get("content"))
            if c is None:
                steps.append(_step("system", _clip(f"[tool result without a matching call] {text}"), epoch=epoch))
                continue
            c["output"] = text
            c["is_error"] = bool(m.get("isError"))
            c["epoch_end"] = epoch
            imgs = [x for x in m.get("content") or [] if isinstance(x, dict) and x.get("type") == "image"]
            name = os.path.basename(str(c["args"].get("path") or ""))
            if imgs and name and (trial / "artifacts" / "observations" / name).is_file():
                c["image_paths"] = [f"../artifacts/observations/{name}"]
        elif role in ("custom", "bashExecution", "branchSummary", "compactionSummary"):
            txt = m.get("command") or m.get("summary") or _text_of(m.get("content"))
            steps.append(_step("system", _clip(f"[{role}] {txt}"), epoch=epoch))
    return steps, meta


def _pi_final(meta: dict) -> dict | None:
    us = meta.get("usage") or []
    if not us:
        return None
    tot = lambda k: sum(int(u.get(k) or 0) for u in us)
    return {
        "total_prompt_tokens": tot("input") + tot("cacheRead") + tot("cacheWrite"),
        "total_completion_tokens": tot("output"),
        "total_cached_tokens": tot("cacheRead"),
        "extra": {"turns": len(us)},
    }


# ---------------------------------------------------------------------------------------------
# show-harness client events (agent/stdout.jsonl): start, plan, decision, end, error. Each event lists the robo
# requests it made in order, so its step owns the next that many agent entries of the trace, one to one.


def _trace_call(prefix: str, j: int, trace: list[dict]) -> dict:
    """The tool call for agent entry `j` of the trace: the robo request and what the episode server answered."""
    e = trace[j]
    req = e.get("req") or {}
    c = _call(f"{prefix}-{j}", "robo", req, _req_label(req))
    c["output"] = _resp_text(e.get("resp") or {})
    c["is_error"] = not (e.get("resp") or {}).get("ok", False)
    c["trace"] = [j]
    return c


def _sh_usage(calls: list[dict]) -> dict:
    tot = {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0}
    for c in calls:
        for k in tot:
            tot[k] += int((c.get("usage") or {}).get(k) or 0)
    return tot


def _sh_head(ev: dict) -> str:
    """One line on what a decision did: the unit, where it came from, and what the interpreter measured."""
    unit, src, res = ev.get("unit"), ev.get("source") or "model", ev.get("result") or {}
    bits = [str(src)]
    if res.get("kind") == "move":
        step = res.get("step_m")
        if step is None and isinstance(res.get("commanded"), list):  # trials recorded before moves carried step_m
            step = sum(float(c) ** 2 for c in res["commanded"]) ** 0.5
        bits.append(
            f"{round(float(step or 0) * 100, 2):g} cm step, {res.get('control_steps')} control steps, "
            f"moved {float(res.get('moved_m') or 0) * 100:.1f} cm"
            + (", stopped: the hand was blocked" if res.get("stalled") else "")
        )
    elif res.get("kind") == "gripper" and res.get("width_m") is not None:
        bits.append(
            f"width {float(res['width_m']) * 100:.1f} cm" + (", empty: reopened" if res.get("grasp_empty") else "")
        )
    elif res.get("interrupted"):
        bits.append(str(res["interrupted"]))
    if (ev.get("recovery") or {}).get("event"):
        bits.append(f"recovery: {ev['recovery']['event']}")
    return f"-> {unit or ev.get('error') or 'no unit'} ({'; '.join(bits)})"


def _parse_show_harness(
    events: list[dict], agent_entries: list[int], trace: list[dict]
) -> tuple[list[dict], dict, list[int]]:
    steps: list[dict] = []
    meta: dict[str, Any] = {"events": len(events), "model_calls": 0, "usage": {}}
    pos = 0

    def own(st: dict, ev: dict) -> None:
        nonlocal pos
        for _ in ev.get("requests") or []:
            if pos >= len(agent_entries):
                break
            st["calls"].append(_trace_call("sh", agent_entries[pos], trace))
            pos += 1
        imgs = [str(n) for n in ev.get("images") or []]
        first_obs = next((c for c in st["calls"] if (c["args"] or {}).get("op") == "observe"), None)
        if imgs and first_obs is not None:  # the pictures the model was shown (the camera contract's views)
            first_obs["image_paths"] = [f"../artifacts/observations/{n}" for n in dict.fromkeys(imgs)]

    def model_step(ev: dict, message: str) -> dict:
        calls = [c for c in ev.get("calls") or [] if isinstance(c, dict) and c.get("usage") is not None]
        st = _step("agent", _clip(message, MSG_LIMIT), epoch=ev.get("t"))
        thinking = [str(c.get("reasoning") or "").strip() for c in calls]
        st["reasoning"] = "\n\n".join(t for t in thinking if t) or None
        st["llm_call_count"] = len(calls)
        if calls:
            st["metrics"] = _sh_usage(calls)
            meta["model_calls"] += len(calls)
        return st

    for ev in events:
        typ = ev.get("type")
        if typ == "start":
            meta.update({k: ev.get(k) for k in ("mode", "model", "dialect", "profile", "backend", "units", "settings")})
            if ev.get("task"):
                steps.append(_step("user", _clip(str(ev["task"]), MSG_LIMIT), epoch=ev.get("t")))
            st = _step(
                "agent",
                f"show-harness, {ev.get('mode')} mode, {ev.get('profile')} conventions; units: "
                f"{', '.join(ev.get('units') or [])}; AgentView camera {ev.get('agentview')}, wrist camera "
                f"{ev.get('wrist')}. The model is shown the camera images and the prompt in each step's message, "
                "not the state that `observe` returns below.",
                epoch=ev.get("t"),
            )
            st["llm_call_count"] = 0
        elif typ == "plan":
            sgs = ev.get("subgoals") or []
            lines = [
                f"{k}. {sg.get('motion')}: {sg.get('target')} (done when: {sg.get('completion')})"
                for k, sg in enumerate(sgs, 1)
                if isinstance(sg, dict)
            ]
            st = model_step(ev, f"Subtask plan ({ev.get('route')}):\n" + "\n".join(lines))
        elif typ == "decision":
            calls = ev.get("calls") or []
            reply = str((calls[-1] or {}).get("content") or "").strip() if calls else ""
            st = model_step(ev, (reply + "\n\n" if reply else "") + _sh_head(ev))
            st["extra"] = {
                "show_harness": {
                    k: ev.get(k)
                    for k in ("i", "unit", "source", "stage", "stage_motion", "target_in_wrist", "result", "recovery")
                    if ev.get(k) is not None
                }
            }
        elif typ in ("end", "error"):
            text = ev.get("reason") if typ == "end" else ev.get("error")
            if ev.get("claimed_done") is True:
                text = f"{text} (robo done: the model chose DONE)"
            elif ev.get("claimed_done") is False and not ev.get("episode"):
                text = f"{text} (no robo done: the runner closes the episode)"
            st = _step("agent", _clip(f"show-harness {typ}: {text}", MSG_LIMIT), epoch=ev.get("t"))
            st["llm_call_count"] = 0
        else:
            continue
        own(st, ev)
        steps.append(st)
    meta["usage"] = {
        k: sum(int((s.get("metrics") or {}).get(k) or 0) for s in steps)
        for k in ("prompt_tokens", "completion_tokens", "cached_tokens")
    }
    return steps, meta, agent_entries[pos:]


def _show_harness_final(meta: dict) -> dict | None:
    u = meta.get("usage") or {}
    if not meta.get("model_calls"):
        return None
    return {
        "total_prompt_tokens": u.get("prompt_tokens", 0),
        "total_completion_tokens": u.get("completion_tokens", 0),
        "total_cached_tokens": u.get("cached_tokens", 0),
        "extra": {"model_calls": meta["model_calls"]},
    }


# ---------------------------------------------------------------------------------------------
# jev client events (agent/stdout.jsonl): start (the questions asked at every decision), decision (the state Jev saw,
# its answers with their probabilities and confidence, usage and cost), retry, end, error. Like show-harness's, each
# event lists the robo requests it made, so its step owns the next that many agent entries of the trace.


def _jev_head(ev: dict) -> str:
    """One line on a decision: the command it made, then each answer with its probability."""
    bits = []
    for qid, a in (ev.get("answers") or {}).items():
        if not isinstance(a, dict):
            continue
        if a.get("type") == "noul":
            bits.append(f"{qid} {float(a.get('noul') or 0):.2f}")
            continue
        p = (a.get("probabilities") or {}).get(a.get("choice"))
        bits.append(f"{qid} {a.get('choice')}" + (f" {float(p):.2f}" if isinstance(p, (int, float)) else ""))
    return f"{ev.get('command') or 'no command'} ({'; '.join(bits) or 'no answers'})"


def _parse_jev(events: list[dict], agent_entries: list[int], trace: list[dict]) -> tuple[list[dict], dict, list[int]]:
    steps: list[dict] = []
    meta: dict[str, Any] = {"model_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0}
    priced = True
    pos = 0

    def own(st: dict, ev: dict) -> None:
        nonlocal pos
        for _ in ev.get("requests") or []:
            if pos >= len(agent_entries):
                break
            st["calls"].append(_trace_call("jev", agent_entries[pos], trace))
            pos += 1

    for ev in events:
        typ = ev.get("type")
        if typ == "start":
            meta.update({k: ev.get(k) for k in ("model", "profile", "server")})
            if ev.get("goal"):
                steps.append(_step("user", _clip(str(ev["goal"]), MSG_LIMIT), epoch=ev.get("t")))
            qs = ev.get("questions") or {}
            st = _step(
                "agent",
                f"jev, {ev.get('profile')} profile: TypeSafe's Jev ({ev.get('model')}) answers {len(qs)} questions per "
                f"decision ({', '.join(qs)}) about the state built from `robo observe`, one decision per "
                f"{ev.get('seconds_per_decision')} s of simulated time. Each step's extra.jev has the state Jev saw and "
                "its answers; the questions are in this step's extra.",
                epoch=ev.get("t"),
            )
            st["llm_call_count"] = 0
            st["extra"] = {"jev": {"questions": qs, "model": ev.get("model"), "server": ev.get("server")}}
        elif typ == "decision":
            st = _step("agent", _clip(_jev_head(ev), MSG_LIMIT), epoch=ev.get("t"))
            usage = ev.get("usage") or {}
            st["llm_call_count"] = 1
            st["model"] = ev.get("model") or None
            st["metrics"] = {
                "prompt_tokens": usage.get("input_tokens"),
                "completion_tokens": usage.get("output_tokens"),
                "cost_usd": ev.get("cost_usd"),
            }
            st["extra"] = {
                "jev": {
                    k: ev.get(k)
                    for k in ("i", "model", "answers", "command", "latency_s", "attempts", "usage", "cost_usd", "state")
                    if ev.get(k) is not None
                }
            }
            meta["model_calls"] += 1
            meta["prompt_tokens"] += int(usage.get("input_tokens") or 0)
            meta["completion_tokens"] += int(usage.get("output_tokens") or 0)
            if ev.get("cost_usd") is None:
                priced = False
            else:
                meta["cost_usd"] += float(ev["cost_usd"])
        elif typ in ("end", "error"):
            text = ev.get("reason") if typ == "end" else ev.get("error")
            if ev.get("claimed_done") is True:
                text = f"{text} (robo done: Jev answered finished)"
            elif typ == "end" and not ev.get("episode"):
                text = f"{text} (no robo done: the runner closes the episode)"
            st = _step("agent", _clip(f"jev {typ}: {text}", MSG_LIMIT), epoch=ev.get("t"))
            st["llm_call_count"] = 0
        else:  # retry: a request TypeSafe will answer later; the decision that follows records the attempts
            continue
        own(st, ev)
        steps.append(st)
    meta["priced"] = priced
    return steps, meta, agent_entries[pos:]


def _jev_final(meta: dict) -> dict | None:
    if not meta.get("model_calls"):
        return None
    return {
        "total_prompt_tokens": meta["prompt_tokens"],
        "total_completion_tokens": meta["completion_tokens"],
        "total_cached_tokens": 0,
        "total_cost_usd": round(meta["cost_usd"], 10) if meta.get("priced") else None,
        "extra": {"model_calls": meta["model_calls"]},
    }


# Harnesses whose client reports its own events on stdout, each listing the robo requests it made: the parser, the
# final metrics, and the trajectory's note
CLIENT_EVENTS = {
    "show-harness": (
        _parse_show_harness,
        _show_harness_final,
        "show-harness: one step per decision; each owns the robo requests the client made for it.",
    ),
    "jev": (
        _parse_jev,
        _jev_final,
        "jev: one step per decision, with Jev's answers and their probabilities; each owns the robo requests the client "
        "made for it.",
    ),
}


# ---------------------------------------------------------------------------------------------
# robo MCP tool calls, as the equivalent `robo` command

MCP_TOOL_RES = (
    re.compile(r"^mcp__robo__(\w+)$"),  # Claude Code
    re.compile(r"^robo\.(\w+)$"),  # Codex (server.tool)
    re.compile(r"^dimos_robo_(\w+?)_[0-9a-f]{10}$"),  # dimcode
)


def _mcp_tool(name: str) -> str | None:
    for rx in MCP_TOOL_RES:
        m = rx.match(name)
        if m:
            return m.group(1)
    return None


def _mcp_commands(steps: list[dict], trial: Path | None = None) -> None:
    """Give each robo MCP tool call the command line the CLI would have run, so it aligns like one, and point the
    images it returned at the trial's saved copies."""
    import shlex

    from ..mcp_server import ArgError, tool_argv

    for st in steps:
        for c in st["calls"]:
            tool = _mcp_tool(str(c.get("name") or ""))
            if tool is None or c.get("command"):
                continue
            c["mcp"] = True
            if str(c.get("output") or "").startswith("error: bad arguments"):
                continue  # rejected before any request was sent
            try:
                cmd, rest = tool_argv(tool, c.get("args") or {})
                c["command"] = "robo " + " ".join(shlex.quote(x) for x in [cmd, *rest])
            except (ArgError, KeyError, TypeError, ValueError):
                c["command"] = f"robo {tool.replace('_', '-')}"
            if trial is not None and not c.get("image_paths"):
                names = [os.path.basename(x) for x in re.findall(r"[\w./-]+\.png", str(c.get("output") or ""))]
                saved = [n for n in dict.fromkeys(names) if (trial / "artifacts" / "observations" / n).is_file()]
                if saved:
                    c["image_paths"] = [f"../artifacts/observations/{n}" for n in saved]


# ---------------------------------------------------------------------------------------------
# no-LLM harnesses: steps straight from the trace


def _req_label(req: dict) -> str:
    op = req.get("op")
    if op == "act":
        a = req.get("action") or []
        r = req.get("repeat", 1)
        return f"robo act {' '.join(f'{x:.2f}' if isinstance(x, (int, float)) else str(x) for x in a)}" + (
            f" --repeat {r}" if r and r != 1 else ""
        )
    if op == "move_to":
        p = req.get("pos") or []
        return f"robo move-to {' '.join(str(x) for x in p)}" + (
            f" --grip {req['grip']}" if req.get("grip") is not None else ""
        )
    if op == "grip":
        return f"robo grip {req.get('value')}"
    if op == "observe":
        return "robo observe" + (" --image" if req.get("image") else "")
    if op == "skill":
        args = req.get("args")
        return " ".join(["robo skill", str(req.get("name")), *map(str, args if isinstance(args, list) else [])])
    if op in ("done", "give_up"):
        return (
            f"robo {op.replace('_', '-')} {json.dumps(req.get('text', ''))}"
            if req.get("text")
            else f"robo {op.replace('_', '-')}"
        )
    return f"robo {op}"


def _resp_text(resp: dict) -> str:
    if not isinstance(resp, dict):
        return str(resp)
    if not resp.get("ok"):
        return f"error: {resp.get('error')}"
    r = resp.get("result")
    if not isinstance(r, dict):
        return str(r)
    lines = []
    for k, v in r.items():
        if k == "state" and isinstance(v, dict):
            lines.append("state: " + ", ".join(f"{a}={b}" for a, b in v.items()))
        else:
            lines.append(f"{k}: {v}")
    return "\n".join(lines)


def _steps_from_trace(entries: list[int], trace: list[dict], harness: str) -> list[dict]:
    """Group the agent's trace entries: up to ORACLE_ACTS_PER_STEP motion requests (and the observes around
    them) per step; done/give_up get their own step."""
    steps: list[dict] = []
    cur: list[int] = []
    acts = 0

    def flush() -> None:
        nonlocal cur, acts
        if not cur:
            return
        st = _step("agent", "")
        st["llm_call_count"] = 0
        for j in cur:
            e = trace[j]
            c = _call(f"trace-{j}", "robo", e.get("req") or {}, _req_label(e.get("req") or {}))
            c["output"] = _resp_text(e.get("resp") or {})
            c["is_error"] = not (e.get("resp") or {}).get("ok", False)
            c["trace"] = [j]
            st["calls"].append(c)
        ops = [trace[j].get("req", {}).get("op") for j in cur]
        motion = [o for o in ops if o in ("act", "move_to", "grip")]
        st["message"] = (
            f"{harness}: {len(motion)} motion request(s)" if motion else f"{harness}: {', '.join(str(o) for o in ops)}"
        )
        if any(o in ("done", "give_up") for o in ops):
            txt = next(
                (trace[j]["req"].get("text") for j in cur if trace[j].get("req", {}).get("op") in ("done", "give_up")),
                "",
            )
            st["message"] = f"{harness}: {ops[-1]}" + (f" ({txt})" if txt else "")
        steps.append(st)
        cur, acts = [], 0

    for j in entries:
        op = (trace[j].get("req") or {}).get("op")
        if op in ("done", "give_up"):
            flush()
            cur = [j]
            flush()
            continue
        if op in ("act", "move_to", "grip"):
            if acts >= ORACLE_ACTS_PER_STEP:
                flush()
            acts += 1
        cur.append(j)
    flush()
    return steps


# ---------------------------------------------------------------------------------------------
# aligning tool calls with trace entries


def _is_runner_entry(e: dict, legacy: bool = False) -> bool:
    """The runner's request, not the agent's. Traces written before the runner marked its status check (`legacy`) take
    every status request as the runner's."""
    req = e.get("req") or {}
    return is_runner_request(req) or (legacy and req.get("op") == "status")


def _entry_sig(e: dict) -> tuple | None:
    """What `robo` prints for this request that is specific enough to find it again: the hand position
    (and steps_used) of a state, or the error text."""
    resp = e.get("resp") or {}
    if not resp.get("ok", True):
        return ("error", str(resp.get("error", "")).strip())
    r = resp.get("result")
    if not isinstance(r, dict):
        return None
    st = r.get("state")
    hp = st.get("hand_pos") if isinstance(st, dict) else None
    if hp is None:
        return None
    return ("state", json.dumps(hp).replace(" ", ""), int(r.get("steps_used") or 0))


ERROR_LINE_RE = re.compile(r'^error: (.+)$|"error": "((?:[^"\\]|\\.)*)"', re.M)


def _output_sig(out: str) -> tuple[tuple, int] | None:
    """Signature of the last recognisable robo result printed in a tool result (a state's hand_pos with
    steps_used when shown, or an error line), and how many result blocks follow it. Agents often filter
    robo output with grep, so steps_used may be missing; hand_pos alone (4 decimals, changes whenever the
    arm moves) still matches."""
    hs = list(HAND_RE.finditer(out))
    es = list(ERROR_LINE_RE.finditer(out))
    last_h = hs[-1] if hs else None
    last_e = es[-1] if es else None
    if last_h is None and last_e is None:
        return None
    if last_e is not None and (last_h is None or last_e.start() > last_h.start()):
        sig: tuple = ("error", (last_e.group(1) or last_e.group(2) or "").strip())
        anchor = last_e.end()
    else:
        ss = [m for m in STEPS_RE.finditer(out) if m.start() > last_h.end()]
        steps = int(ss[0].group(1)) if ss else None
        sig = ("state", last_h.group(1).replace(" ", ""), steps)
        anchor = ss[0].end() if ss else last_h.end()
    after = sum(1 for m in RESULT_MARK_RE.finditer(out) if m.start() > anchor)
    return sig, after


def _sig_match(entry_sig: tuple | None, osig: tuple) -> bool:
    if entry_sig is None or entry_sig[0] != osig[0]:
        return False
    if osig[0] == "error":
        return entry_sig[1] == osig[1]
    return entry_sig[1] == osig[1] and (osig[2] is None or entry_sig[2] == osig[2])


def _align(steps: list[dict], agent_entries: list[int], trace: list[dict]) -> list[int]:
    """Assign agent trace entries to tool calls (call['trace']), in order. Returns the entries left over.

    Each shell call is expected to own k consecutive entries (k = robo invocations in the command, or the
    result blocks in its output when that is larger). The last result it printed is then looked up in the
    trace to fix the end point. A script (python, bash, ...) whose output shows no robo results owns the
    entries between the previous matched call and the next one."""
    sigs = [_entry_sig(trace[j]) for j in agent_entries]
    n = len(agent_entries)
    calls = [c for st in steps for c in st["calls"] if isinstance(c.get("command"), str)]
    k_static = [len(ROBO_RE.findall(c["command"])) for c in calls]
    need_after = [sum(k_static[i + 1 :]) for i in range(len(calls))]
    pos = 0
    pending: dict | None = None  # an earlier call that may have made more requests than we could see
    blind = False  # True when that call showed no robo results at all (a script)
    for i, c in enumerate(calls):
        if pos >= n:
            break
        cmd, out = c["command"], c.get("output") or ""
        scripty = bool(SCRIPT_RE.search(cmd))
        ks = k_static[i]
        k_out = max(len(RESULT_MARK_RE.findall(out)), len(HAND_RE.findall(out))) if (ks or scripty) else 0
        k = max(ks, k_out)
        end = pos + k - 1 if k else None
        found = _output_sig(out) if (ks or scripty) else None
        if found is not None:
            osig, after = found
            hi = min(n, pos + max(k, 1) + 400)
            cands = [q for q in range(pos, hi) if _sig_match(sigs[q], osig) and q + after <= n - 1 - need_after[i]] or [
                q for q in range(pos, hi) if _sig_match(sigs[q], osig)
            ]
            if cands:
                if pending is not None and blind:
                    best = max(cands)  # a script made requests we could not see: take the latest fit
                else:
                    target = (end - after) if end is not None else pos
                    best = min(cands, key=lambda q: (abs(q - target), q))
                end = best + after
        if end is None:
            if scripty and not ks:
                pending, blind = c, True
            continue
        end = min(max(end, pos), n - 1)
        start = pos
        own_start = max(pos, end - max(k, 1) + 1)
        if pending is not None and own_start > pos:
            # requests before this command's own ones: the earlier script or loop made them without printing
            pending["trace"] = (pending.get("trace") or []) + agent_entries[pos:own_start]
            start = own_start
        c["trace"] = agent_entries[start : end + 1]
        pos = end + 1
        pending, blind = (c, False) if (scripty or LOOP_RE.search(cmd)) else (None, False)
    rest = agent_entries[pos:]
    if rest and pending is not None:
        pending["trace"] = (pending.get("trace") or []) + rest
        rest = []
    return rest


def _finite(x: Any) -> bool:
    return isinstance(x, int | float) and not isinstance(x, bool) and math.isfinite(x)


def _offset_intervals(
    times: dict[int, float], spans: list[tuple[float, float]]
) -> tuple[int, list[tuple[float, float]]]:
    """The clock offsets (the epoch of the episode's t = 0) that put the most trace entries inside some span: that
    count, and every interval of offsets that does (several when the calls are short and evenly spaced)."""
    events = sorted((x - t, kind, j) for j, t in times.items() for a, b in spans for x, kind in ((a, 0), (b, 1)))

    def sweep(want: int | None) -> tuple[int, list[tuple[float, float]]]:
        inside: dict[int, int] = {}
        covered = best = 0
        out: list[tuple[float, float]] = []
        for k, (x, kind, j) in enumerate(events):
            before = inside.get(j, 0)
            inside[j] = before + (1 if kind == 0 else -1)
            if kind == 0 and before == 0:
                covered += 1
            elif kind == 1 and inside[j] == 0:
                covered -= 1
            best = max(best, covered)
            if want is not None and covered == want:
                out.append((x, events[k + 1][0] if k + 1 < len(events) else x))
        return best, out

    most, _ = sweep(None)
    merged: list[tuple[float, float]] = []
    for lo, hi in sorted(sweep(most)[1]):
        if merged and lo <= merged[-1][1] + 1e-9:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return most, merged


def _align_by_call_times(
    steps: list[dict], agent_entries: list[int], trace: list[dict], anchor: float | None
) -> list[int] | None:
    """Assign agent trace entries to the shell calls that sent them, by the transcript's own timestamps (Claude Code
    stamps the event that makes each tool call and the one that returns its result). Counting the robo commands a
    call wrote, as _align does, cannot see the requests of a loop or of a script the agent wrote; the clock can.

    The trace's t counts from the episode's start; the start is put on the transcript's clock by the offset that places
    every entry inside exactly one shell call. When several offsets do (short, evenly spaced calls), the one under which
    every call's robo commands explain its entries wins (robo_calls.unexplained: a literal command matches its own
    request), then the one nearest `anchor` (the episode's start as its result file's time gives it). Returns [] with
    every entry assigned (call['trace']), or None when the calls have no timestamps or no offset fits every entry: the
    caller then falls back to _align. A call without a result (the agent was stopped while it ran) runs to the end."""
    calls = [c for st in steps for c in st["calls"] if isinstance(c.get("command"), str)]
    if not calls or not agent_entries:
        return None
    if any(c.get("epoch_start") is None for c in calls):
        return None
    # a call without a result (the agent was stopped while it ran) runs on to the end
    spans = [
        (float(c["epoch_start"]), math.inf if c.get("epoch_end") is None else float(c["epoch_end"])) for c in calls
    ]
    times = {j: float(trace[j].get("t") or 0.0) for j in agent_entries}
    most, intervals = _offset_intervals(times, spans)
    if most < len(agent_entries):
        return None
    best: tuple[tuple[int, float], dict[int, list[int]]] | None = None
    for lo, hi in intervals:
        off = (lo + hi) / 2 if math.isfinite(hi) else max(lo, anchor if anchor is not None else lo)
        owner: dict[int, list[int]] = {}
        for j in agent_entries:
            inside = [i for i, (a, b) in enumerate(spans) if a <= off + times[j] <= b]
            if len(inside) != 1:
                break
            owner.setdefault(inside[0], []).append(j)
        else:
            bad = sum(
                unexplained(calls[i]["command"], [trace[j].get("req") or {} for j in js])
                for i, js in owner.items()
                if not calls[i].get("args_truncated")  # the transcript cut the command short: it cannot be checked
            )
            dist = 0.0 if anchor is None or lo <= anchor <= hi else min(abs(anchor - lo), abs(anchor - hi))
            if best is None or (bad, dist) < best[0]:
                best = ((bad, dist), owner)
    if best is None or best[0][0] > 0:
        return None
    for i, c in enumerate(calls):
        c["trace"] = list(best[1].get(i, []))
    return []


def _align_by_time(steps: list[dict], agent_entries: list[int], trace: list[dict], epoch0: float) -> list[int]:
    """Assign agent trace entries to the tool calls running when the episode server got them, for transcripts that
    timestamp each call's result (Pi sessions): a call owns the entries after the previous call's result (or after its
    own message, for the first call) up to its own result. A call without a result (the harness was stopped) owns the
    entries after it to the end. Returns the entries outside every call.

    The episode's clock starts at `epoch0`, estimated from result.json's time, which is late by the time the server
    spent on the episode's metrics; requests that carry the time they were sent (`sent`, the Kinex device bridge's)
    give the offset exactly, and are used instead when there are any."""
    sent = [
        float(e["req"]["sent"]) - float(e.get("t") or 0.0) for e in trace if _finite((e.get("req") or {}).get("sent"))
    ]
    if sent:
        epoch0 = sorted(sent)[len(sent) // 2]
    when = {j: epoch0 + float(trace[j].get("t") or 0.0) for j in agent_entries}
    rest = list(agent_entries)
    after: float | None = None
    for st in steps:
        for c in st["calls"]:
            start = after if after is not None else st.get("epoch")
            end = c.get("epoch_end")
            if start is None:
                continue
            mine = [j for j in rest if start < when[j] and (end is None or when[j] <= end)]
            if mine:
                c["trace"] = (c.get("trace") or []) + mine
                taken = set(mine)
                rest = [j for j in rest if j not in taken]
            after = end if end is not None else after
    return rest


# ---------------------------------------------------------------------------------------------
# video time


class Video:
    def __init__(self, frames: list[dict], fps: int = FPS):
        fr = [f for f in frames if isinstance(f.get("t"), (int, float))]
        self.frames = fr
        self.ts = [float(f["t"]) for f in fr]
        self.fps = fps
        self.n = len(fr)

    def idx_at(self, t: float) -> int:
        """Index of the last frame recorded at or before wall time t (0 if none)."""
        return max(0, bisect_right(self.ts, t + 1e-6) - 1)

    def span(self, t0: float, t1: float | None) -> tuple[float, float, float | None]:
        """Video seconds for the frames recorded in [t0, t1): start shows the state just before t0."""
        if not self.n:
            return 0.0, 0.0, None
        a = self.idx_at(t0)
        if t1 is None:
            b = self.n - 1
        else:
            b = max(a, bisect_right(self.ts, t1 - 1e-6) - 1)
        real = (self.ts[b] - t0) if b > a else None
        return (
            round(a / self.fps, 3),
            round((b + 1) / self.fps, 3),
            (round(real, 3) if real is not None and real >= 0 else None),
        )

    @property
    def duration(self) -> float:
        return round(self.n / self.fps, 3)


# ---------------------------------------------------------------------------------------------
# main entry


def _episode_epoch(trial: Path, episode: dict) -> float | None:
    """Wall-clock epoch of the episode's t = 0: episode/result.json is written at t = wall_time_s."""
    p = trial / "episode" / "result.json"
    try:
        mt = p.stat().st_mtime
    except OSError:
        return None
    w = episode.get("wall_time_s")
    if not isinstance(w, (int, float)):
        return None
    return mt - float(w)


# harnesses without an LLM transcript: their steps come from the episode server's trace
TRACE_HARNESSES = ("oracle", "noop", "molmoact2", "vla")
# harnesses whose transcript is another harness's agent program's: aspire runs Claude Code, aspire-codex Codex
TRANSCRIPT_OF = {"aspire": "claude-code", "aspire-codex": "codex", "program": "claude-code", "program-codex": "codex"}


def _prompt(trial: Path, cfg: dict, harness: str) -> str:
    own = (cfg.get("harness_config") or {}).get("prompt")
    if isinstance(own, str) and own:  # a harness that words its own prompt records it (aspire)
        return own
    sent = (cfg.get("plan_prefill") or {}).get("execute_prompt")
    if isinstance(sent, str) and sent:  # a plan-prefill trial's execute phase: the message it resumed its session with
        return sent
    instr = ""
    tp = cfg.get("task_path")
    if tp:
        try:
            from ..tasks import load_task

            instr = load_task(tp).instruction
        except (OSError, ValueError, KeyError):  # the task folder moved or changed since the trial
            instr = ""
    if harness in TRACE_HARNESSES or harness in CLIENT_EVENTS:  # no robo CLI prefix: the client words its own prompt
        return instr or f"task {cfg.get('task')}"
    if harness == "kinex":
        from ..harnesses.kinex import PROMPT_PREFIX

        return PROMPT_PREFIX + instr if instr else f"(prompt not recorded) task {cfg.get('task')}"
    from ..harnesses.interface import prompt_prefix

    if instr and cfg.get("extra_instruction"):
        instr += "\n\n" + cfg["extra_instruction"].strip() + "\n"
    return (
        prompt_prefix(cfg.get("interface") or "cli", cfg.get("robot_framing", "simulated")) + instr
        if instr
        else f"(prompt not recorded) task {cfg.get('task')}"
    )


def _to_atif_step(sid: int, st: dict, default_model: str | None) -> dict:
    out: dict[str, Any] = {"step_id": sid, "source": st["source"]}
    if st.get("epoch"):
        out["timestamp"] = _iso(st["epoch"])
    msg = st.get("message") or ""
    out["message"] = msg
    if st["source"] == "agent":
        if st.get("model") and st["model"] != default_model:
            out["model_name"] = st["model"]
        if st.get("reasoning") and st.get("llm_call_count") != 0:
            out["reasoning_content"] = st["reasoning"]
        if st["calls"]:
            out["tool_calls"] = [
                {"tool_call_id": c["id"], "function_name": c["name"], "arguments": c["args"]} for c in st["calls"]
            ]
            results = []
            for c in st["calls"]:
                content: Any = (
                    _clip(c["output"])
                    if isinstance(c.get("output"), str)
                    else ("" if c.get("output") is None else _clip(json.dumps(c["output"])))
                )
                if c.get("image_paths"):
                    content = ([{"type": "text", "text": content}] if content else []) + [
                        {"type": "image", "source": {"media_type": "image/png", "path": p}} for p in c["image_paths"]
                    ]
                r: dict[str, Any] = {"source_call_id": c["id"], "content": content}
                ex = {}
                if c.get("is_error"):
                    ex["is_error"] = True
                if c.get("exit_code") is not None:
                    ex["exit_code"] = c["exit_code"]
                if c.get("trace"):
                    ex["robo_requests"] = len(c["trace"])
                if c.get("args_truncated"):
                    ex["arguments_truncated"] = True
                if ex:
                    r["extra"] = ex
                results.append(r)
            out["observation"] = {"results": results}
        if st.get("metrics") and st.get("llm_call_count") != 0:
            out["metrics"] = {k: v for k, v in st["metrics"].items() if v is not None}
        if st.get("llm_call_count") is not None:
            out["llm_call_count"] = st["llm_call_count"]
    extra = dict(st.get("extra") or {})
    if st.get("video"):
        extra["video"] = st["video"]
    if extra:
        out["extra"] = extra
    return out


def build(trial: Path, harness: str | None = None) -> tuple[dict, dict]:
    """Return (trajectory, recording_index) for one trial directory without writing anything."""
    trial = Path(trial)
    cfg = _read_json(trial / "config.json") or {}
    res = _read_json(trial / "result.json") or {}
    harness = harness or cfg.get("harness") or ((res.get("agent_info") or {}).get("name")) or "unknown"
    episode = _read_json(trial / "episode" / "result.json") or res.get("episode") or {}
    trace = _read_jsonl(trial / "episode" / "trace.jsonl")
    frames = _read_jsonl(trial / "episode" / "frames.jsonl")
    video = Video(frames)
    epoch0 = _episode_epoch(trial, episode)
    model = (
        ((res.get("agent_info") or {}).get("model_info") or {}).get("name")
        or cfg.get("model")
        or DEFAULT_MODELS.get(harness)
    )
    notes: list[str] = []

    legacy = not any((e.get("req") or {}).get("runner") for e in trace)
    runner_entries = [j for j, e in enumerate(trace) if _is_runner_entry(e, legacy)]
    agent_entries = [j for j, e in enumerate(trace) if not _is_runner_entry(e, legacy)]

    meta: dict[str, Any] = {}
    fm: dict | None = None
    raw = trial / "agent" / "stdout.jsonl"
    if harness in TRACE_HARNESSES:
        steps = _steps_from_trace(agent_entries, trace, harness)
        leftover: list[int] = []
        notes.append(
            f"{harness} harness: no LLM; steps are the episode server's trace of robo requests "
            f"(up to {ORACLE_ACTS_PER_STEP} motion requests per step)."
        )
    elif harness in CLIENT_EVENTS:
        parse, final, note = CLIENT_EVENTS[harness]
        steps, meta, leftover = parse(_read_jsonl(raw), agent_entries, trace)
        fm = final(meta)
        notes.append(note)
        if not steps:
            notes.append("agent/stdout.jsonl is empty or missing")
        if leftover:
            notes.append(f"{len(leftover)} robo request(s) in the trace were not reported by the client")
    else:
        if harness in PI_HARNESSES and (trial / "agent" / "pi_session.jsonl").is_file():
            steps, meta = _parse_pi(_read_jsonl(trial / "agent" / "pi_session.jsonl"), trial)
            fm = _pi_final(meta)
        elif harness.startswith("mini-swe-agent") and (trial / "agent" / "mini_traj.json").is_file():
            data = _read_json(trial / "agent" / "mini_traj.json")
            steps, meta = _parse_mini(data if isinstance(data, dict) else {})
            if not isinstance(data, dict):
                notes.append("agent/mini_traj.json is not valid JSON")
            # the first user message is mini's rendering of the task; keep it as the prompt
        else:
            events = _read_jsonl(raw)
            program = TRANSCRIPT_OF.get(harness, harness)
            if program.startswith("codex"):
                steps, meta = _parse_codex(events, trial)
                fm = _codex_final(meta)
            elif program.startswith("claude-code"):
                steps, meta = _parse_claude(events, trial)
                fm = _claude_final(meta)
            elif harness == "gemini-cli":
                steps, meta = _parse_gemini(events, trial)
                fm = _gemini_final(meta)
            elif harness == "antigravity-cli":
                steps, meta = _parse_agy(events, trial)
                fm = _agy_final(meta)
                cut = sum(1 for st in steps for c in st.get("calls", []) if c.get("args_truncated"))
                if cut:
                    notes.append(
                        f"{cut} tool call(s) have arguments agy's stream cut short (arguments_truncated)"
                        + ("; agent/robouse-hooks.jsonl is missing" if meta.get("full_arguments") is None else "")
                        + "."
                    )
            else:
                steps, meta = [], {}
            if not events:
                try:
                    txt = raw.read_text(errors="replace")
                except OSError:
                    txt = ""
                if txt.strip():
                    steps.append(_step("agent", _clip(txt, MSG_LIMIT)))
                    notes.append("agent/stdout.jsonl has no JSON events; kept as one text step")
                else:
                    notes.append("agent/stdout.jsonl is empty or missing")
            n_bad = 0
            try:
                n_bad = sum(
                    1 for line in raw.read_text(errors="replace").splitlines() if line.strip().startswith("{")
                ) - len(events)
            except OSError:
                pass
            if n_bad > 0:
                notes.append(f"{n_bad} malformed JSON line(s) in agent/stdout.jsonl skipped")
        _mcp_commands(steps, trial)
        if harness == "kinex" and epoch0 is not None:
            leftover = _align_by_time(steps, agent_entries, trace, epoch0)
        else:
            timed = _align_by_call_times(steps, agent_entries, trace, epoch0)
            if timed is not None:
                leftover = timed
                notes.append(
                    "Each robo request is placed in the tool call that sent it by the transcript's timestamps."
                )
            else:
                leftover = _align(steps, agent_entries, trace)
        if leftover:
            notes.append(
                f"{len(leftover)} robo request(s) in the trace could not be matched to a tool call; "
                "listed in the last system step"
            )

    # prompt step first (unless the harness recorded its own user message first)
    if not steps or steps[0]["source"] != "user":
        steps.insert(0, _step("user", _prompt(trial, cfg, harness), epoch=epoch0))

    # the final system step: runner requests, unmatched requests, the episode's verdict
    tail_lines = []
    if leftover:
        tail_lines.append(
            "robo requests not matched to a tool call:\n"
            + "\n".join(
                f"  t={trace[j].get('t')}s {_req_label(trace[j].get('req') or {})} -> {_resp_text(trace[j].get('resp') or {})[:200]}"
                for j in leftover
            )
        )
    for j in runner_entries:
        req = trace[j].get("req") or {}
        if req.get("op") == "give_up":
            tail_lines.append(f"runner closed the episode: {req.get('text')}")
    if episode:
        tail_lines.append(
            f"episode: outcome={episode.get('outcome')} success={episode.get('success')} "
            f"steps_used={episode.get('steps_used')}/{episode.get('max_steps')}"
        )
    rw = ((res.get("verifier_result") or {}).get("rewards") or {}).get("reward")
    if rw is None:
        try:
            rw = float((trial / "verifier" / "reward.txt").read_text().strip())
        except (OSError, ValueError):
            rw = None
    if rw is not None:
        tail_lines.append(f"verifier reward: {rw}")
    sys_step = _step("system", "\n".join(tail_lines)) if tail_lines else None
    if sys_step is not None:
        sys_step["_trace"] = leftover + runner_entries
        steps.append(sys_step)

    # timing: a step with robo requests spans the video frames recorded while they ran; a step without any
    # sits at the previous step's end. Video time is monotone over steps.
    last_end = 0.0
    index_rows = []
    for sid, st in enumerate(steps, start=1):
        ents = sorted({j for c in st["calls"] for j in c.get("trace") or []} | set(st.get("_trace") or []))
        row: dict[str, Any] = {"index": sid, "action": _step_label(st)}
        if ents and trace:
            t_first = float(trace[ents[0]].get("t") or 0.0)
            last = ents[-1]
            nxt = next((float(trace[q].get("t") or 0.0) for q in range(last + 1, len(trace))), None)
            a, b, real = video.span(t_first, nxt)
            a = max(a, last_end)
            b = max(a, b)
            if epoch0 is not None and not st.get("epoch"):
                st["epoch"] = epoch0 + t_first
            s0 = max(0, int(trace[ents[0]].get("steps") or 0) - _env_steps_of(trace[ents[0]]))
            s1 = int(trace[last].get("steps") or 0)
            st["video"] = {
                "t_video_start_s": a,
                "t_video_end_s": b,
                "episode_t_s": t_first,
                "env_steps": [s0, s1],
                "robo_requests": len(ents),
                "trace_lines": [ents[0] + 1, last + 1],
            }
            row.update(
                {
                    "t_video_start_s": a,
                    "t_video_end_s": b,
                    "real_duration_s": real,
                    "episode_t_s": t_first,
                    "env_steps": [s0, s1],
                    "robo_requests": len(ents),
                }
            )
            last_end = b
        else:
            row.update(
                {"t_video_start_s": round(last_end, 3), "t_video_end_s": round(last_end, 3), "real_duration_s": None}
            )
        index_rows.append(row)

    atif_steps = [_to_atif_step(i, st, model) for i, st in enumerate(steps, start=1)]
    agent = {"name": harness, "version": str(meta.get("claude_code_version") or "unknown"), "model_name": model}
    agent_extra = {k: meta[k] for k in ("cwd", "session_id") if meta.get(k)}
    if meta.get("tools"):
        agent_extra["tools"] = meta["tools"]
    if agent_extra:
        agent["extra"] = agent_extra
    traj: dict[str, Any] = {
        "schema_version": "ATIF-v1.7",
        "session_id": str(meta.get("session_id") or cfg.get("trial_name") or trial.name),
        "agent": {k: v for k, v in agent.items() if v is not None},
        "steps": atif_steps,
        "notes": " ".join(["Converted by robouse.atif from " + _source_name(trial, harness) + "."] + notes),
        "extra": {
            "robouse": {
                "task": cfg.get("task") or res.get("task_name"),
                "harness": harness,
                "episode_outcome": episode.get("outcome"),
                "episode_success": episode.get("success"),
                "robo_requests": episode.get("requests")
                if isinstance(episode.get("requests"), int)
                else len(agent_entries),
                "runner_requests": len(runner_entries),
                "recording_index": "artifacts/recording_index.json",
            }
        },
    }
    fm = dict(fm or {})
    fm["total_steps"] = len(atif_steps)
    if harness.startswith("mini-swe-agent"):
        # mini reports no totals: sum its per-step usage, so runner/cost.py can price the trial. Its own
        # instance_cost is 0.0 for models litellm has no price for (the Baseten ones), so a zero is not kept.
        for key in ("prompt_tokens", "completion_tokens", "cached_tokens"):
            vals = [(st.get("metrics") or {}).get(key) for st in atif_steps]
            vals = [v for v in vals if isinstance(v, (int, float))]
            if vals and fm.get(f"total_{key}") is None:
                fm[f"total_{key}"] = int(sum(vals))
        ms = (meta.get("info") or {}).get("model_stats") or {}
        if ms.get("instance_cost"):
            fm["total_cost_usd"] = ms["instance_cost"]
    traj["final_metrics"] = {k: v for k, v in fm.items() if v is not None}
    if meta.get("result", {}).get("result") and not any(
        s["source"] == "agent" and s.get("message") for s in atif_steps[-3:]
    ):
        traj["extra"]["final_result_text"] = _clip(str(meta["result"]["result"]), MSG_LIMIT)

    size = _video_size(trial / "artifacts" / "recording.mp4")
    index = {
        "synthesised": False,
        "source": "robouse episode server: MuJoCo offscreen render of the simulator, one frame every few env steps "
        "while the robot moves (episode/frames.jsonl)",
        "time_axis": "video time runs only while the simulator steps; the agent's thinking time between robo "
        "requests is not in the video",
        "fps": FPS,
        "size": size,
        "n_frames": video.n,
        "duration_s": video.duration,
        "recording_start_epoch": round(epoch0, 3) if epoch0 is not None else None,
        "harness": harness,
        "steps": index_rows,
    }
    return traj, index


def _video_size(mp4: Path) -> list[int] | None:
    import shutil
    import subprocess

    probe = shutil.which("ffprobe") or (
        "/opt/homebrew/bin/ffprobe" if Path("/opt/homebrew/bin/ffprobe").exists() else None
    )
    if not probe or not mp4.is_file():
        return None
    try:
        r = subprocess.run(
            [
                probe,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height",
                "-of",
                "csv=p=0",
                str(mp4),
            ],
            capture_output=True,
            text=True,
            timeout=20,
        )
        w, h = (int(x) for x in r.stdout.strip().split(",")[:2])
        return [w, h]
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _env_steps_of(e: dict) -> int:
    r = (e.get("resp") or {}).get("result")
    if isinstance(r, dict) and isinstance(r.get("executed_steps"), int):
        return int(r["executed_steps"])
    return 0


def _step_label(st: dict) -> str:
    if st["source"] == "user":
        return "task"
    if st["source"] == "system":
        return "system: " + _label((st.get("message") or "").split("\n", 1)[0], 70)
    if st["calls"]:
        c = st["calls"][0]
        more = f" (+{len(st['calls']) - 1})" if len(st["calls"]) > 1 else ""
        if c.get("command"):
            return _label(c["command"]) + more
        arg = next((v for v in c["args"].values() if isinstance(v, str)), "")
        return _label(f"{c['name']} {arg}".strip()) + more
    if st.get("message"):
        return "message: " + _label(st["message"], 70)
    if st.get("reasoning"):
        return "thinking"
    return "step"


def _source_name(trial: Path, harness: str) -> str:
    if harness in TRACE_HARNESSES:
        return "episode/trace.jsonl"
    if harness.startswith("mini-swe-agent") and (trial / "agent" / "mini_traj.json").is_file():
        return "agent/mini_traj.json"
    if harness in PI_HARNESSES and (trial / "agent" / "pi_session.jsonl").is_file():
        return "agent/pi_session.jsonl (Pi session)"
    if harness in CLIENT_EVENTS:
        return f"agent/stdout.jsonl ({harness} client events)"
    return (
        "agent/stdout.jsonl ("
        + (
            "Codex exec --json"
            if harness.startswith("codex")
            else "Claude Code stream-json"
            if harness.startswith("claude-code")
            else "Gemini CLI stream-json"
            if harness == "gemini-cli"
            else "Antigravity CLI stream-json"
            if harness == "antigravity-cli"
            else "raw output"
        )
        + ")"
    )


def write_trajectory(trial_dir: Path, harness: str) -> None:
    trial = Path(trial_dir)
    traj, index = build(trial, harness)
    (trial / "agent").mkdir(parents=True, exist_ok=True)
    (trial / "artifacts").mkdir(parents=True, exist_ok=True)
    (trial / "agent" / "trajectory.json").write_text(json.dumps(traj, indent=1, ensure_ascii=False))
    (trial / "artifacts" / "recording_index.json").write_text(json.dumps(index, indent=1))
    err = trial / "agent" / "trajectory_error.txt"
    if err.exists():
        err.unlink()


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    rc = 0
    for a in args:
        p = Path(a)
        cfg = _read_json(p / "config.json") or {}
        try:
            write_trajectory(p, cfg.get("harness") or "unknown")
            t = _read_json(p / "agent" / "trajectory.json") or {}
            print(f"{p}: {len(t.get('steps', []))} steps")
        except Exception as e:  # noqa: BLE001 - keep going over many trials
            rc = 1
            print(f"{p}: {type(e).__name__}: {e}", file=sys.stderr)
    return rc


if __name__ == "__main__":
    sys.exit(main())
