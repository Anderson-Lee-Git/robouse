"""No model calls: null timeouts must not acquire a fallback; explicit stops remain effective."""

import argparse
import subprocess
from types import SimpleNamespace

import pytest

from robouse.cli.run import _wall_seconds
from robouse.runner import trial
from robouse.tasks import Task


@pytest.mark.parametrize("agent,expected", [({}, 900), ({"timeout_sec": 12}, 12), ({"timeout_sec": None}, None)])
def test_task_timeout_default_is_not_null(tmp_path, agent, expected):
    assert Task(tmp_path, {"agent": agent}).agent_timeout_s == expected


@pytest.mark.parametrize("value", ["none", "None", "NONE"])
def test_server_cli_accepts_no_deadline(value):
    assert _wall_seconds(value) is None
    assert _wall_seconds("12") == 12


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf"])
def test_server_cli_rejects_fake_infinite_limits(value):
    with pytest.raises(argparse.ArgumentTypeError):
        _wall_seconds(value)


def test_wait_without_deadline_still_honors_spending_stop(tmp_path, monkeypatch):
    stop = tmp_path / "stop"
    calls = []
    agent = SimpleNamespace(pid=1234, returncode=None)

    def wait(timeout):
        assert timeout == 1
        stop.touch()
        raise subprocess.TimeoutExpired("stand-in", timeout)

    agent.wait = wait
    monkeypatch.setattr(trial, "_kill_group", lambda proc: calls.append(proc.pid))
    # Any accidental deadline computation is a test failure.
    monkeypatch.setattr(trial.time, "time", lambda: pytest.fail("unbounded wait read wall clock"))
    assert trial._wait_agent(agent, None, stop) == (None, False)
    assert calls == [1234]


def test_wait_without_deadline_returns_on_agent_exit(monkeypatch):
    agent = SimpleNamespace(wait=lambda timeout: 0)
    monkeypatch.setattr(trial.time, "time", lambda: pytest.fail("unbounded wait read wall clock"))
    assert trial._wait_agent(agent, None, None) == (0, False)
