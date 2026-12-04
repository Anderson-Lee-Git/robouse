"""The policy's `robo done` / `robo give-up` text is recorded whole in result.json (agent_text)."""

from __future__ import annotations

import json

import pytest
from fakes import FakeBackend

from robouse.core import session as S


@pytest.fixture(autouse=True)
def fake_backend(monkeypatch):
    monkeypatch.setattr(S, "make_backend", FakeBackend)


@pytest.mark.parametrize("op, outcome", [("done", "done"), ("give_up", "gave_up")])
def test_long_final_text_is_kept_whole(tmp_path, op, outcome):
    text = "Plan:\n" + "\n".join(f"{i}. {'step ' * 30}" for i in range(80)) + "\nLast: close the doors."
    assert len(text) > 10_000
    ep = S.Episode({"id": "t", "backend": "fake"}, tmp_path / "run")
    reply = ep.handle({"op": op, "text": text})
    ep.close()
    assert reply["ok"] and ep.result["outcome"] == outcome
    assert ep.result["agent_text"] == text
    assert json.loads((tmp_path / "run/result.json").read_text())["agent_text"] == text
