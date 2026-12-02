"""The `antigravity-cli` harness: Google's Antigravity CLI (`agy`), headless through
`agy -p PROMPT --output-format stream-json`, with every tool call approved (`--dangerously-skip-permissions`).

Subscription only. agy runs on the Google Account login it caches (a personal Free, Pro or Ultra plan), never on a
Gemini API key, Application Default Credentials or AI credits:
  - `refusal_env` refuses to start while GEMINI_API_KEY, GOOGLE_API_KEY, GOOGLE_GENAI_API_KEY or AGY_ADC_AUTH is set in
    the runner's environment (agy would use them), and the agent's environment never has them (runner/trial.py
    agent_env, and `STRIPPED` here);
  - the trial's settings leave `modelProvider` empty (Google Account login) and turn `useG1Credits` off, so a plan
    whose quota runs out fails the trial instead of spending AI credits.

The login is the one the user designated: ROBOUSE_AGY_HOME names a home folder under which the user signed in once
with `HOME=$ROBOUSE_AGY_HOME agy` (on a machine without a desktop keyring agy keeps the login in files there:
.gemini/antigravity-cli/antigravity-oauth-token and .config/antigravity/credential-user-scope), and
ROBOUSE_AGY_ACCOUNT names the Google Account it must be. Every trial copies the login files into its own home and has
agy refresh that copy (`refresh_login`: agy renews an expired one-hour access token whenever it runs; Google keeps the
refresh token, so trials refreshing in parallel do not disturb each other), then `verify_account` reads the account of
the refreshed copy and refuses a different one (or one it cannot read), so a trial never runs on another account and the
runner never logs in, out or switches accounts. The designated login itself is only read, never refreshed or written.
Nothing prints a token. `python -m robouse.harnesses.antigravity_cli`
runs the same check by hand.

Isolation: everything agy reads or writes is per trial, inside the workspace's `.robouse/agy-home/` (HOME and the XDG
folders): a private copy of the two login files (0600), and the trial's own
  - settings (`SETTINGS`): no API-key provider, no AI credits, agy's own terminal sandbox around the agent's commands
    (inside the runner's sandbox, which wraps agy whole), every tool call approved, no tips, surveys, notifications,
    slash commands or prompt history, and web, browser and MCP actions denied;
  - config (`CONFIG`): no plugins (the default swarm plugin off) and no MCP servers;
  - hooks (`hooks_json`): PreToolUse allows only the shell, task, file and search tools (`TOOLS`) and denies the rest
    (web search and fetch, subagents, scheduling, messaging, questions, permissions, image generation, browser and MCP
    tools), a command that asks to bypass the terminal sandbox, and a file or search tool aimed at the agy home;
    PreInvocation enforces the trial's turn cap.
The settings, config, hooks and their scripts, and the workspace's own (empty) .agents and .gemini folders, are
read-only to the agent (Launch.read_only); the designated home's .gemini and .config/antigravity are denied
(Launch.deny), as ~/.gemini and ~/.config/antigravity are (runner/sandbox.py).

The trial's own copy of the login: agy itself must read it, the agent must not. The commands the agent runs
(run_command) run in agy's terminal sandbox, which hides the agy home's .gemini folder from them (agy's sandbox nests in
the runner's bubblewrap); PreToolUse refuses run_command with BypassSandbox, which agy would otherwise run outside it, and
refuses agy's own file and search tools (which agy runs itself, outside that sandbox) any path inside the agy home,
following symbolic links. What remains: a link the agent swaps between the hook's check and agy's read. The workspace,
the copy with it, is removed when the trial ends.

Turn cap: agy has no --max-turns. The PreInvocation hook stops agy before model request N+1 (agy's `invocationNum`,
0-indexed, reaches the cap) with an error step naming `CAP_MARKER`; the runner watches the hook's log (`AgyTurnCap`)
and stops the agent once the hook has fired, and counts agent responses in the stream as a backup.

TTY: agy's print mode has been reported to hang, or drop its stdout, without a terminal (agy issues #76 and #318).
agy therefore runs under a pseudo-terminal (`DRIVER_SOURCE`): a small stdlib driver gives it one, copies its
stream-json events to the trial's stdout (each stamped with `robouse_t`, its arrival time) and everything else to
stderr, ends it once it has printed its result, and
stops it after ROBOUSE_AGY_STALL_S seconds (default 900; 0 turns it off) without any output while no `robo` command it
started is running. agy runs a long command in the background and prints nothing while it waits, and a single `robo`
command can legitimately take longer than that (an `act` while the liquid solver works through a spill), so the time a
`robo` descendant of agy, or a `robo` process working in agy's directory, is alive does not count as silence; the agent
wall clock still bounds the episode. The driver notes on stderr when it waited for one.

The trajectory is agy's stream-json output (agent/stdout.jsonl), converted by runner/atif.py.

Resuming (a plan-prefill execute phase, runner/plan_prefill.py): agy keeps its conversations in the trial's home
(.gemini/antigravity-cli/conversations/<id>.db and brain/<id>/). With the runner's RESUME_ENV set, `build` keeps that
home, copies the login files into it afresh (refreshed and verified as for any trial), rewrites the settings, config,
hooks and driver, starts a new hook log, and adds `--conversation <id>`: the explicit conversation, never agy's "most
recent" (`--continue`). agy numbers the model requests of each invocation from 0 (`invocationNum`), so the
PreInvocation hook caps the resumed invocation at the turns the runner gives it; its result's `num_turns` counts the
whole conversation. The driver's no-output watchdog (ROBOUSE_AGY_STALL_S) is per invocation.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REFRESH_TIMEOUT_S = 90.0  # `agy models`, which refreshes an expired access token in a trial's login copy
HOME_VAR = "ROBOUSE_AGY_HOME"  # the designated login home (a HOME under which the user ran `agy` and signed in)
ACCOUNT_VAR = "ROBOUSE_AGY_ACCOUNT"  # the Google Account that login must be
BIN_VAR = "ROBOUSE_AGY_BIN"  # agy's path, when it is not `agy` on PATH
STALL_VAR = "ROBOUSE_AGY_STALL_S"
TOKEN = Path(".gemini") / "antigravity-cli" / "antigravity-oauth-token"
SCOPE = Path(".config") / "antigravity" / "credential-user-scope"
# variables agy would authenticate with instead of the subscription login: refused when set
API_KEY_VARS = ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_GENAI_API_KEY", "AGY_ADC_AUTH")
# variable prefixes agy or Google's libraries read that never reach the agent (agent_env strips GEMINI_ and GOOGLE_API_KEY)
STRIPPED = ("AGY_", "GOOGLE_APPLICATION_CREDENTIALS", "GOOGLE_CLOUD_", "CLOUDSDK_", "DBUS_SESSION_BUS_ADDRESS")
# the built-in tools agy may run (PreToolUse allows these and denies every other tool). agy 1.5.20 lists its file viewer
# as view_file in its init event but gives it to the model, and to the hooks, as read_file: the tool that reads a file
# and shows an image (a PNG) to the model
TOOLS = [
    "run_command",
    "manage_task",
    "read_file",
    "view_file",
    "write_to_file",
    "replace_file_content",
    "multi_replace_file_content",
    "list_dir",
    "find_by_name",
    "grep_search",
]
SETTINGS = {
    "modelProvider": "",
    "useG1Credits": False,
    "agentMode": "",
    "toolPermission": "always-proceed",
    "artifactReviewPolicy": "always-proceed",
    # agy's own terminal sandbox around run_command: the commands the agent runs cannot see the agy home's .gemini
    # folder, which holds the trial's copy of the login (PreToolUse refuses BypassSandbox)
    "enableTerminalSandbox": True,
    "allowNonWorkspaceAccess": False,
    "showTips": False,
    "showFeedbackSurvey": False,
    "notifications": False,
    "disableSlashCommands": True,
    "historySize": 0,
    "permissions": {"deny": ["read_url(*)", "execute_url(*)", "download_url(*)", "mcp(*)"]},
}
CONFIG = {"plugins": {"swarm": {"enabled": False}}}
CAP_MARKER = "Robo Use turn cap reached"
HOOK_LOG = "robouse-hooks.jsonl"
METHOD = "agy-hooks"
DEFAULT_STALL_S = 900
USERINFO_URL = "https://openidconnect.googleapis.com/v1/userinfo"

# The hook program agy runs (stdlib only, `python -I`): `hook.py EVENT CAP LOG`, the event's JSON on stdin, the
# decision as JSON on stdout. Every call is appended to LOG, which the runner reads (AgyTurnCap) and keeps as the
# trial's agent/robouse-hooks.jsonl; a tool call's record holds its whole arguments.
HOOK_SOURCE = r'''
import json, os, sys, time
event, cap, log = sys.argv[1], int(sys.argv[2]), sys.argv[3]
TOOLS = set(json.loads(sys.argv[4]))
MARKER = sys.argv[5]
SEARCH = {"grep_search", "find_by_name"}
HOME = os.path.realpath(sys.argv[6]) if len(sys.argv) > 6 and sys.argv[6] else ""
try:
    msg = json.loads(sys.stdin.read() or "{}")
except ValueError:
    msg = {}
out, rec = {}, {"event": event, "t": time.time()}
def private(args, cwd, search=False):
    """A path argument in the trial's agy home (its login copy, settings, conversation), or (`search`: a tool that
    searches a folder's files) a folder holding it. Symbolic links and /proc links are followed."""
    if not HOME:
        return False
    vals = [v for v in (args.values() if isinstance(args, dict) else ()) if isinstance(v, str) and v]
    paths = [os.path.realpath(os.path.join(cwd or "/", os.path.expanduser(v))) for v in vals
             if len(v) <= 4096 and "\n" not in v]
    if search and not any(os.path.isdir(p) for p in paths):
        paths.append(os.path.realpath(cwd or "/"))  # a search without a folder searches the working folder
    for p in paths:
        if p == HOME or p.startswith(HOME + os.sep) or (search and HOME.startswith(p.rstrip(os.sep) + os.sep)):
            return True
    return False
if event == "PreInvocation":
    n = int(msg.get("invocationNum") or 0)
    rec["n"] = n
    if cap and n >= cap:
        rec["reached"] = True
        out = {"injectSteps": [{"errorMessage": {"userMessage": f"{MARKER}: {cap} model requests"}}],
               "terminationBehavior": "terminate"}
elif event == "PreToolUse":
    call = msg.get("toolCall") or {}
    name, args = str(call.get("name") or ""), call.get("args")
    rec["tool"] = name
    # the call's whole arguments, which agy's stream cuts at about 500 characters (atif uses them in their place);
    # they are the model's own, and the rules below keep the login out of anything it could have read
    rec["args"] = args
    if call.get("id") is not None:
        rec["id"] = call.get("id")
    if name not in TOOLS:
        why = (f"the tool {name} is not available here; use run_command for commands and read_file to read a file or "
               "look at an image")
    elif name == "run_command" and isinstance(args, dict) and args.get("BypassSandbox"):
        why = "commands run in the sandbox here; run it again without BypassSandbox"
    elif name != "run_command" and private(args, msg.get("cwd"), name in SEARCH):
        why = ("that path is not available here (it holds .robouse/agy-home); use the files in the workspace, and "
               "search a folder such as observations/")
    else:
        why = None
    if why is None:
        out = {"decision": "allow"}
    else:
        rec["denied"] = True
        out = {"decision": "deny", "reason": why}
with open(log, "a") as f:
    f.write(json.dumps(rec) + "\n")
print(json.dumps(out), flush=True)
'''

# The pseudo-terminal driver (stdlib only, `python -I`): `driver.py STALL_S -- AGY ARGS...`.
DRIVER_SOURCE = r'''
import json, os, pty, re, select, signal, subprocess, sys, termios, time, tty
stall = float(sys.argv[1])
argv = sys.argv[sys.argv.index("--") + 1:]
ANSI = re.compile(rb"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_])")
master, slave = pty.openpty()
tty.setraw(slave)
try:
    import fcntl, struct
    fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 50, 1000, 0, 0))
except OSError:
    pass
proc = subprocess.Popen(argv, stdin=slave, stdout=slave, stderr=slave, close_fds=True)
os.close(slave)
def stop(*_):
    if proc.poll() is None:
        proc.terminate()
signal.signal(signal.SIGTERM, lambda *a: (stop(), sys.exit(143)))
signal.signal(signal.SIGINT, lambda *a: (stop(), sys.exit(130)))
out, err = sys.stdout.buffer, sys.stderr.buffer
buf, last, result_at, note = b"", time.time(), None, None
busy, scanned, waited = 0.0, 0.0, False
gap = min(10.0, stall / 2)
here = os.getcwd()
def robo_running():
    """A `robo` command started by agy (its descendant, or working in agy's directory) is still running."""
    parent, robo = {}, []
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        p = int(name)
        try:
            with open(f"/proc/{p}/stat", "rb") as f:
                stat = f.read()
            parent[p] = int(stat[stat.rindex(b")") + 2 :].split()[1])
            with open(f"/proc/{p}/cmdline", "rb") as f:
                argv = f.read().split(b"\0")[:2]
        except (OSError, ValueError, IndexError):
            continue
        if any(os.path.basename(a) == b"robo" for a in argv):
            robo.append(p)
    for p in robo:
        q, hops = parent.get(p), 0
        while q and hops < 64:
            if q == proc.pid:
                return True
            q, hops = parent.get(q), hops + 1
        try:
            cwd = os.readlink(f"/proc/{p}/cwd")
        except OSError:
            continue
        if cwd == here or cwd.startswith(here.rstrip("/") + "/"):
            return True
    return False
def line_out(raw):
    global result_at
    text = ANSI.sub(b"", raw).replace(b"\r", b"").strip()
    if not text:
        return
    if text.startswith(b"{"):
        try:
            ev = json.loads(text)
        except ValueError:
            ev = None
        if isinstance(ev, dict) and "event" in ev:
            ev["robouse_t"] = round(time.time(), 3)
            out.write(json.dumps(ev, ensure_ascii=False).encode() + b"\n")
            out.flush()
            if ev.get("event") == "result" and result_at is None:
                result_at = time.time()
            return
    err.write(text + b"\n")
    err.flush()
while True:
    r, _, _ = select.select([master], [], [], 1.0)
    if r:
        try:
            chunk = os.read(master, 65536)
        except OSError:
            chunk = b""
        if not chunk:
            break
        last = time.time()
        buf += chunk
        *lines, buf = buf.split(b"\n")
        for raw in lines:
            line_out(raw)
    elif proc.poll() is not None:
        break
    now = time.time()
    if result_at is not None and now - result_at > 30 and proc.poll() is None:
        note = "robouse: agy printed its result but did not exit within 30 s; stopped"
        stop()
        result_at = now + 1e9
    if stall > 0 and result_at is None and now - last > gap and now - scanned >= gap:
        scanned = now
        if robo_running():
            busy = now
            if not waited and now - last > stall:
                waited = True
                err.write(f"robouse: agy printed nothing for {int(stall)} s while a robo command ran; waiting for it\n".encode())
                err.flush()
    if stall > 0 and result_at is None and now - max(last, busy) > stall and proc.poll() is None:
        note = f"robouse: agy printed nothing for {int(stall)} s (the print-mode hang without a terminal?); stopped"
        stop()
        last = now + 1e9
if buf:
    line_out(buf)
try:
    rc = proc.wait(timeout=10)
except subprocess.TimeoutExpired:
    proc.kill()
    rc = proc.wait()
if note:
    err.write(note.encode() + b"\n")
    err.flush()
    if result_at is None:
        sys.exit(124)
sys.exit(rc if rc >= 0 else 128 - rc)
'''


# ---- the stream ------------------------------------------------------------------------------------------------


def flat_event(ev: dict) -> dict:
    """One stream-json line with its fields at the top level. agy 1.5 writes each event's fields in an object under its
    type ({"event": "step_update", "step_update": {...}}); a flat line (older builds, stand-ins) is returned as it is."""
    et = ev.get("event")
    inner = ev.get(et) if isinstance(et, str) else None
    if not isinstance(inner, dict):
        return ev
    return {**{k: v for k, v in ev.items() if k != et}, **inner}


# ---- credentials -------------------------------------------------------------------------------------------------


def refusal_env(environ=None) -> str | None:
    """Why agy cannot run on its subscription login in this environment (an API key or ADC is set), or None."""
    environ = os.environ if environ is None else environ
    found = [k for k in API_KEY_VARS if environ.get(k)]
    if not found:
        return None
    return (
        f"antigravity-cli runs only on the Google Account login (a subscription), never on API keys or Application "
        f"Default Credentials; unset {', '.join(found)} before running it"
    )


def login_home(environ=None) -> Path:
    """The designated login home (ROBOUSE_AGY_HOME), which must hold agy's login files."""
    environ = os.environ if environ is None else environ
    raw = environ.get(HOME_VAR, "")
    if not raw:
        raise RuntimeError(
            f"antigravity-cli needs {HOME_VAR}: the home folder under which you signed in to agy "
            f"(run `HOME=<that folder> agy` once, interactively), and {ACCOUNT_VAR}: that Google Account"
        )
    home = Path(raw).expanduser()
    if not (home / TOKEN).is_file():
        raise RuntimeError(
            f"no agy login under {HOME_VAR} ({home / TOKEN} is missing): sign in with `HOME={home} agy` interactively"
        )
    return home


def _jwt_email(token: str) -> str | None:
    try:
        part = token.split(".")[1]
        claims = json.loads(base64.urlsafe_b64decode(part + "=" * (-len(part) % 4)))
    except (IndexError, ValueError):
        return None
    return claims.get("email") if isinstance(claims, dict) and isinstance(claims.get("email"), str) else None


def _find_email(obj: Any, depth: int = 0) -> str | None:
    """An account email in agy's token file: an email-like field, or the email claim of an id_token."""
    if depth > 4:
        return None
    if isinstance(obj, dict):
        for k in ("email", "user_email", "userEmail", "account", "account_email", "accountEmail"):
            v = obj.get(k)
            if isinstance(v, str) and "@" in v:
                return v
        for k in ("id_token", "idToken"):
            if isinstance(obj.get(k), str) and (e := _jwt_email(obj[k])):
                return e
        for v in obj.values():
            if (e := _find_email(v, depth + 1)) is not None:
                return e
    elif isinstance(obj, list):
        for v in obj:
            if (e := _find_email(v, depth + 1)) is not None:
                return e
    return None


def _access_token(obj: Any) -> str | None:
    if isinstance(obj, dict):
        for k in ("access_token", "accessToken"):
            if isinstance(obj.get(k), str) and obj[k]:
                return obj[k]
        for v in obj.values():
            if (t := _access_token(v)) is not None:
                return t
    return None


def _userinfo_email(access_token: str, timeout: float = 15.0) -> str | None:
    """The account Google's OpenID userinfo endpoint names for this access token (None when it does not answer)."""
    import urllib.request

    req = urllib.request.Request(USERINFO_URL, headers={"Authorization": f"Bearer {access_token}"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read())
    except Exception:  # noqa: BLE001 (any failure: unknown account)
        return None
    return data.get("email") if isinstance(data, dict) and isinstance(data.get("email"), str) else None


def login_account(home: Path, online: bool = True) -> tuple[str | None, str]:
    """(the Google Account of the login under `home`, how it was read): the token file's own email field or id_token,
    else (online) Google's userinfo endpoint for its access token. (None, why) when neither says."""
    try:
        data = json.loads((home / TOKEN).read_text())
    except (OSError, ValueError):
        return None, "agy's token file is not JSON"
    if email := _find_email(data):
        return email, "token file"
    if not online:
        return None, "the token file names no account"
    tok = _access_token(data)
    if not tok:
        return None, "the token file names no account and holds no access token"
    if email := _userinfo_email(tok):
        return email, "userinfo"
    return None, "the token file names no account and Google's userinfo endpoint did not name one (expired token?)"


def verify_account(environ=None, online: bool = True, home: Path | None = None) -> tuple[Path, str]:
    """(the login home, how the account was verified). Raises RuntimeError unless the login under `home` (default: the
    designated login home) belongs to ROBOUSE_AGY_ACCOUNT. Never prints or returns a token."""
    environ = os.environ if environ is None else environ
    home = login_home(environ) if home is None else home
    want = environ.get(ACCOUNT_VAR, "").strip().lower()
    if not want:
        raise RuntimeError(f"antigravity-cli needs {ACCOUNT_VAR}: the Google Account the login under {HOME_VAR} is")
    got, how = login_account(home, online)
    if got is None:
        raise RuntimeError(
            f"cannot verify which Google Account the agy login under {HOME_VAR} is ({how}); refusing to run on an "
            f"unverified account. If the login has expired or was revoked, sign in again with `HOME=<{HOME_VAR}> agy`"
        )
    if got.strip().lower() != want:
        raise RuntimeError(
            f"the agy login under {HOME_VAR} is a different Google Account than {ACCOUNT_VAR}; refusing to run. "
            "Sign in to the designated account in that home yourself (the runner never switches accounts)"
        )
    return home, how


def trial_home(workspace: Path, login: Path, keep: bool = False) -> Path:
    """A fresh per-trial agy home inside the workspace, holding a private copy of the login files only. `keep`: the
    trial's existing home (and the conversations in it) is kept and only its login copy is replaced."""
    home = Path(workspace) / ".robouse" / "agy-home"
    if home.exists() and not keep:
        shutil.rmtree(home)
    for rel in (TOKEN, SCOPE):
        src = login / rel
        if not src.is_file():
            continue
        dst = home / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(src.read_bytes())
    return home


def refresh_login(home: Path, exe: str, environ=None, timeout: float = REFRESH_TIMEOUT_S) -> str:
    """Have agy refresh the login copy in a trial's private home: `agy models` (no terminal needed) renews the access
    token there when it has expired and writes it back to that copy only. Returns "" or why it did not finish; the
    account check that follows (verify_account on the same home) decides. The designated login is never touched, and
    nothing agy prints is kept (it holds no token, but it is not needed)."""
    environ = os.environ if environ is None else environ
    env = {
        "PATH": environ.get("PATH", os.defpath),
        "HOME": str(home),
        "XDG_CONFIG_HOME": str(home / ".config"),
        "XDG_CACHE_HOME": str(home / ".cache"),
        "XDG_DATA_HOME": str(home / ".local" / "share"),
        "XDG_STATE_HOME": str(home / ".local" / "state"),
        "NO_COLOR": "1",
        "TERM": "dumb",
    }
    try:
        out = subprocess.run(
            [exe, "models"], env=env, stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout, check=False
        )
    except subprocess.TimeoutExpired:
        return f"`agy models` did not finish within {timeout:g} s"
    except OSError as e:
        return f"`agy models` could not start ({type(e).__name__})"
    return "" if out.returncode == 0 else f"`agy models` exited with code {out.returncode}"


def fresh_login(workspace: Path, exe: str, online: bool = True, keep: bool = False) -> tuple[Path, str]:
    """(a trial home holding a private, refreshed copy of the designated login, how its account was verified). The copy
    is removed again when the account check refuses it. `keep`: reuse the trial's home (trial_home)."""
    home = trial_home(workspace, login_home(), keep=keep)
    why = refresh_login(home, exe) if online else ""
    try:
        _, how = verify_account(online=online, home=home)
    except RuntimeError as e:
        shutil.rmtree(home, ignore_errors=True)
        raise RuntimeError(f"{e}" + (f" ({why})" if why else "")) from None
    return home, how


# ---- the turn cap ------------------------------------------------------------------------------------------------


class AgyTurnCap:
    """One trial's agy turn cap: the PreInvocation hook stops agy before model request cap+1, and the runner reads the
    hook's log while the agent runs (runner/trial.py _wait_agent). Same interface as turncap.CodexTurnCap."""

    def __init__(self, cap: int, log: Path) -> None:
        self.cap = int(cap)
        self.method = METHOD
        self.log = Path(log)
        self.stream: Path | None = None  # set by the runner: the trial's agent/stdout.jsonl
        self.invocations = 0
        self.denied: list[str] = []
        self.hook_events = 0
        self.reached = False
        self.reached_by: str | None = None
        self.reached_at: float | None = None
        self.responses = 0
        self._pos = 0
        self._seen_steps: set = set()
        self._spos = 0
        self.sock = None  # (CodexTurnCap's; harnesses._with_turn_cap reads it)

    def start(self) -> None:
        pass

    def close(self) -> None:
        pass

    def _read_log(self) -> None:
        try:
            with open(self.log, "rb") as f:
                f.seek(self._pos)
                chunk = f.read()
        except OSError:
            return
        end = chunk.rfind(b"\n") + 1
        self._pos += end
        for line in chunk[:end].splitlines():
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if not isinstance(rec, dict):
                continue
            self.hook_events += 1
            if rec.get("event") == "PreInvocation":
                self.invocations = max(self.invocations, int(rec.get("n") or 0) + 1)
                if rec.get("reached") and not self.reached:
                    self.reached, self.reached_by, self.reached_at = True, METHOD, time.time()
            elif rec.get("denied"):
                self.denied.append(str(rec.get("tool")))

    def _read_stream(self) -> None:
        if self.stream is None:
            return
        try:
            with open(self.stream, "rb") as f:
                f.seek(self._spos)
                chunk = f.read()
        except OSError:
            return
        end = chunk.rfind(b"\n") + 1
        self._spos += end
        for line in chunk[:end].splitlines():
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            if not isinstance(ev, dict):
                continue
            ev = flat_event(ev)
            if ev.get("event") == "step_update" and ev.get("step_type") == "agent_response":
                self._seen_steps.add((ev.get("conversation_id"), ev.get("step_index")))
        self.responses = len(self._seen_steps)

    def poll(self, agent_pid: int) -> bool:
        """True when the runner should stop the agent now: 10 s after the hook stopped agy (it normally exits by
        itself first), or, if the hook never fired, once the stream shows more agent responses than the cap."""
        self._read_log()
        self._read_stream()
        if not self.reached and self.hook_events == 0 and self.responses > self.cap:
            self.reached, self.reached_by, self.reached_at = True, "json-stream (hooks never fired)", time.time()
            return True
        return self.reached and time.time() - (self.reached_at or 0) > 10

    def record(self) -> dict:
        self._read_log()
        self._read_stream()
        return {
            "max_turns": self.cap,
            "method": self.method,
            "reached": self.reached,
            "reached_by": self.reached_by,
            "model_requests_started": self.invocations,
            "stream_answers": self.responses,
            "hook_events": self.hook_events,
            "denied_tools": self.denied,
        }


# ---- the launch --------------------------------------------------------------------------------------------------


def hooks_json(hook: Path, cap: int, log: Path, home: Path | None = None) -> dict:
    """agy's hooks for a trial; `home`: the trial's agy home, which the file tools may not reach."""

    def cmd(event: str) -> str:
        import shlex

        args = [sys.executable, "-I", str(hook), event, str(cap), str(log), json.dumps(TOOLS), CAP_MARKER]
        args.append(str(home) if home is not None else "")
        return " ".join(shlex.quote(a) for a in args)

    return {
        "robouse": {
            "PreInvocation": [{"type": "command", "command": cmd("PreInvocation"), "timeout": 30}],
            "PreToolUse": [
                {"matcher": ".*", "hooks": [{"type": "command", "command": cmd("PreToolUse"), "timeout": 30}]}
            ],
        }
    }


def agy_exe(environ=None) -> str:
    environ = os.environ if environ is None else environ
    exe = environ.get(BIN_VAR) or shutil.which("agy", path=environ.get("PATH"))
    if not exe or not os.access(exe, os.X_OK):
        raise RuntimeError(
            "antigravity-cli is not installed: no `agy` on PATH (install it from antigravity.google/docs/cli, or set "
            f"{BIN_VAR})"
        )
    return exe


def agy_version(exe: str) -> str | None:
    try:
        out = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=30, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip().splitlines()[0] if out.returncode == 0 and out.stdout.strip() else None


def _write(path: Path, text: str, mode: int = 0o644) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)  # a resumed trial's home holds the earlier, read-only copy
    path.write_text(text)
    path.chmod(mode)
    return path


def build(model, prompt, workspace: Path, task, env: dict):
    from . import EFFORT_ENV, MAX_TURNS_ENV, PROMPT_PREFIX, RESUME_ENV, Launch, models

    ref = models.resolve("antigravity-cli", model or models.DEFAULT_MODELS["antigravity-cli"])
    if ref.provider != "antigravity":
        raise ValueError(
            f"antigravity-cli runs only the models of the Antigravity subscription (a bare id such as "
            f"{models.DEFAULT_MODELS['antigravity-cli']}, or antigravity/<id>), not {ref.id}"
        )
    if why := refusal_env():
        raise RuntimeError(why)
    exe = agy_exe()
    login = login_home()
    if not os.environ.get(ACCOUNT_VAR, "").strip():
        verify_account()  # the missing-account message, before anything is copied
    resume = env.pop(RESUME_ENV, "")
    home, how = fresh_login(workspace, exe, keep=bool(resume))
    turns = env.pop(MAX_TURNS_ENV, "")
    effort = env.pop(EFFORT_ENV, "")
    for k in list(env):
        if k.startswith(STRIPPED) or k in API_KEY_VARS:
            env.pop(k)
    gem = home / ".gemini"
    settings = _write(gem / "antigravity-cli" / "settings.json", json.dumps(SETTINGS, indent=2))
    config = _write(gem / "config" / "config.json", json.dumps(CONFIG, indent=2))
    mcp = _write(gem / "config" / "mcp_config.json", json.dumps({"mcpServers": {}}, indent=2))
    hook = _write(home / "robouse-hook.py", HOOK_SOURCE)
    driver = _write(home / "robouse-agy-driver.py", DRIVER_SOURCE)
    log = home / HOOK_LOG
    log.write_text("")  # this invocation's own log (a resumed trial's earlier one was collected with its phase)
    cap = int(turns) if turns else 0
    hooks = _write(gem / "config" / "hooks.json", json.dumps(hooks_json(hook, cap, log, home), indent=2))
    # the workspace's own agy customization folders, empty and read-only: the agent cannot add hooks, MCP servers or
    # plugins that agy would load next to the trial's
    custom = [Path(workspace) / ".agents", Path(workspace) / ".gemini"]
    for d in custom:
        d.mkdir(exist_ok=True)
    for p in (settings, config, mcp, hook, driver, hooks):
        p.chmod(p.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    env.update(
        {
            "HOME": str(home),
            "XDG_CONFIG_HOME": str(home / ".config"),
            "XDG_CACHE_HOME": str(home / ".cache"),
            "XDG_DATA_HOME": str(home / ".local" / "share"),
            "XDG_STATE_HOME": str(home / ".local" / "state"),
            "NO_COLOR": "1",
            "TERM": "dumb",
        }
    )
    stall = os.environ.get(STALL_VAR, str(DEFAULT_STALL_S))
    cmd = [
        sys.executable,
        "-I",
        str(driver),
        str(float(stall)),
        "--",
        exe,
        "-p",
        PROMPT_PREFIX + prompt,
        "--output-format",
        "stream-json",
        "--dangerously-skip-permissions",
        "--disable-slash-commands",
        "--model",
        ref.bare,
    ]
    if effort:
        cmd += ["--effort", effort]
    if resume:  # the plan-prefill execute phase: this conversation, by id, never the most recent one
        cmd += ["--conversation", resume]
    tc = AgyTurnCap(cap, log) if cap else None
    launch = Launch(
        cmd,
        env,
        notes={"model": ref.bare, "agy_version": agy_version(exe), "account_verified_by": how},
        deny=[login / ".gemini", login / ".config" / "antigravity"],
        read_only=[settings, config, mcp, hook, driver, hooks, *custom],
        config={"agent": "antigravity-cli", "effort": effort or None, **({"resume": resume} if resume else {})},
        turn_cap=tc,
    )
    if tc is not None:
        launch.config["agent_max_turns"] = cap
    # the hook log, kept with the trial however it ends: the tool calls' whole arguments (atif)
    launch.notes["collect"] = [[f"agy-home/{HOOK_LOG}", f"agent/{HOOK_LOG}"]]
    return launch


def main(argv: list[str] | None = None) -> int:
    """`python -m robouse.harnesses.antigravity_cli`: check the designated login without starting a trial."""
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--offline", action="store_true", help="read the account from the token file only")
    args = ap.parse_args(argv)
    if why := refusal_env():
        print(f"refused: {why}", file=sys.stderr)
        return 2
    import tempfile

    try:
        exe = agy_exe()
        with tempfile.TemporaryDirectory(prefix="robouse-agy-check-") as tmp:  # a refreshed private copy, then gone
            _, how = fresh_login(Path(tmp), exe, online=not args.offline)
    except RuntimeError as e:
        print(f"refused: {e}", file=sys.stderr)
        return 1
    print(f"ok: the agy login under {HOME_VAR} is {ACCOUNT_VAR} (verified from the {how}); agy {agy_version(exe)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
