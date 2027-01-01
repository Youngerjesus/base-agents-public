import json
import os
from concurrent.futures import ThreadPoolExecutor
from stat import S_IMODE

import pytest

from youngerjesus_base_agents import AIAgent, ToolCall, ToolRegistry, Transcript, TranscriptError
from youngerjesus_base_agents.agent.transcript import streamed
from youngerjesus_base_agents.paths import cli_home, project_home


pytestmark = pytest.mark.skipif(os.name != "posix", reason="File-backed transcripts require POSIX permissions.")


def read(log):
    return [json.loads(s) for s in log.path.read_text().splitlines()]


def test_project_and_legacy_override(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_CLONE_HOME", raising=False)
    repo = tmp_path / "research"
    (repo / ".git").mkdir(parents=True)
    assert cli_home(repo / "sub", None) == project_home("research") == tmp_path / ".research/base_agents"
    monkeypatch.setenv("HERMES_CLONE_HOME", str(tmp_path / "legacy"))
    assert cli_home(repo, "other") == project_home("other")
    assert cli_home(repo, None) == tmp_path / "legacy"
    for invalid in ("", "..", "../other", "/tmp", "a\\b", "x\0y"):
        with pytest.raises(ValueError):
            project_home(invalid)
    agent = AIAgent(lambda _: "ok", 1, project_name="other")
    assert agent.run_conversation("hello") == "ok"
    assert agent.transcript.path.is_relative_to(project_home("other"))
    assert not project_home("research").exists()
    assert not (tmp_path / "legacy").exists()


def test_direct_specialists_and_rejected_draft(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    root = Transcript.for_project("charts")
    specialists = [root.child(f"expert-{n}") for n in range(6)]
    lead, judge, match = [root.child(role) for role in ("lead", "judge", "match")]

    def evaluate(log):
        with log.run():
            return AIAgent(lambda _: log.role, 1).run_conversation("input")

    with root.run():
        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(evaluate, specialists))
        for approved in (False, True):
            draft = "revised" if approved else "first draft"
            answer = AIAgent(lambda _: draft, 1, transcript=lead).run_conversation(str(results))
            with judge.run():
                reason = judge.call({"draft": answer}, lambda _: "ok" if approved else "source missing")
                judge.validation(answer, accepted=approved, reason=reason)
        evaluate(match)

    children = specialists + [lead, judge, match]
    assert set((root.path.parent / "subagents").glob("*.jsonl")) == {c.path for c in children}
    for child in children:
        rows = read(child)
        assert all(r["session_id"] == root.session_id and r["parent_id"] == "main" for r in rows)
        assert all(r["role"] == child.role and r["agent_id"] == child.agent_id for r in rows)
        assert any(r["event"] == "ModelRequest" for r in rows)
        assert S_IMODE(child.path.stat().st_mode) == 0o600
    assert len({r["run_id"] for r in read(lead)}) == 2
    assert [r["data"] for r in read(judge) if r["event"] == "Validation"] == [
        {"draft": "first draft", "accepted": False, "reason": "source missing"},
        {"draft": "revised", "accepted": True, "reason": "ok"},
    ]


def test_no_secrets_and_partial_stream(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    log = Transcript.for_project("secrets")
    body = {"password": "do-not-keep", "input": 'line\napi_key=hidden-value\nok', "note": "keep"}
    with pytest.raises(KeyboardInterrupt), log.run():
        log.call(body, lambda b: {"arguments": json.dumps(b)})
        with streamed([{"delta": "password="}, {"delta": "fragment-secret"}]) as stream:
            list(stream)
            raise KeyboardInterrupt
    data = log.path.read_text()
    assert all(value not in data for value in ("do-not-keep", "hidden-value", "fragment-secret"))
    assert "keep" in data and "ModelStream" in data and read(log)[-1]["event"] == "Interrupted"
    assert body["password"] == "do-not-keep"


def test_write_failure_stops_tool_and_model(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    log = Transcript.for_project("blocked")
    calls = []
    tools = ToolRegistry()
    tools.register("action", "action", {}, lambda: calls.append("tool") or "done")

    def model(_):
        calls.append("model")
        log.path.chmod(0o644)
        return ToolCall("c", "action", {})

    agent = AIAgent(model, 2, registry=tools, transcript=log)
    with pytest.raises(TranscriptError):
        agent.run_conversation("go")
    with pytest.raises(TranscriptError):
        agent.run_conversation("again")
    assert calls == ["model"]
    target = tmp_path / "target"
    target.write_text("unchanged")
    log.path.unlink()
    log.path.symlink_to(target)
    with pytest.raises(TranscriptError):
        agent.run_conversation("again")
    assert target.read_text() == "unchanged"


@pytest.mark.parametrize("provider", ["gemini", "anthropic"])
def test_native_request_and_returned_thinking(tmp_path, monkeypatch, provider):
    import httpx
    from youngerjesus_base_agents import ResponsesModel

    monkeypatch.setenv("HOME", str(tmp_path))
    log = Transcript.for_project("native")
    requests = []
    if provider == "gemini":
        model = "gemini-4-neon"
        data = {"candidates": [{"finishReason": "STOP", "content": {"parts": [
            {"thought": True, "text": "visible summary"}, {"text": "answer"}]}}]}
    else:
        model = "claude-opus-5-6"
        data = {"stop_reason": "end_turn", "content": [
            {"type": "thinking", "thinking": "visible summary"}, {"type": "text", "text": "answer"}]}

    def respond(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=data)

    with httpx.Client(base_url="https://example.invalid/", headers={"x-api-key": "header-canary"},
                      transport=httpx.MockTransport(respond)) as client:
        client.max_output = 100
        tools = ToolRegistry()
        adapter = ResponsesModel(client, model, tools, print, provider=provider)
        agent = AIAgent(adapter, 1, registry=tools, transcript=log)
        assert agent.run_conversation("hello") == "answer"
    assert [r["data"]["body"] for r in read(log) if r["event"] == "ModelRequest"] == requests
    assert [r["data"]["body"] for r in read(log) if r["event"] == "ModelResponse"] == [data]
    assert "header-canary" not in log.path.read_text()
