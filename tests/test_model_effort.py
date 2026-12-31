"""The public SDK must pass the requested effort to the native API."""

import json

import httpx
import pytest

from youngerjesus_base_agents import Question, ResponsesModel, ToolRegistry
from youngerjesus_base_agents.agent.agent_init_fallback import Route
from youngerjesus_base_agents.agent.context_compressor_summary import summary_input

NEON = "gemini-4-neon"
OPUS = "claude-opus-5-6"
FABLE = "claude-fable-5-2"


@pytest.mark.parametrize("model", [NEON, OPUS, FABLE])
@pytest.mark.parametrize("effort", [None, "low", "medium", "high", "xhigh", "max"])
def test_native_effort_and_summary(model, effort):
    provider = "gemini" if model == NEON else "anthropic"
    bodies = []

    def respond(request):
        body = json.loads(request.content)
        bodies.append(body)
        if model == NEON:
            assert request.url.path.endswith(f"/models/{model}:generateContent")
            thinking = body.get("generationConfig", {}).get("thinkingConfig")
            assert thinking == ({"thinkingLevel": effort.upper()} if effort else None)
            data = {"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "ok"}]}}]}
        else:
            assert body["model"] == model
            assert body.get("thinking") == ({"type": "adaptive"} if effort else None)
            assert body.get("output_config") == ({"effort": effort} if effort else None)
            data = {"stop_reason": "end_turn", "content": [{"type": "text", "text": "ok"}]}
        return httpx.Response(200, json=data)

    with httpx.Client(base_url="https://example.invalid/", transport=httpx.MockTransport(respond)) as client:
        client.max_output = 100
        if model == NEON and effort == "max":
            with pytest.raises(ValueError, match="reasoning_effort"):
                ResponsesModel(client, model, ToolRegistry(), print, effort, provider=provider)
            assert not bodies
            return
        agent = ResponsesModel(client, model, ToolRegistry(), print, effort, provider=provider)
        assert agent((Question("test"),)) == "ok"
        assert agent.summarize(summary_input("", (Question("example"),)), 50) == "ok"
        assert len(bodies) == 2


@pytest.mark.parametrize("model", [NEON, OPUS, FABLE])
def test_streaming_uses_the_fallback_effort(model):
    provider = "gemini" if model == NEON else "anthropic"

    def respond(request):
        body = json.loads(request.content)
        if model == NEON:
            assert "streamGenerateContent" in request.url.path
            assert body["generationConfig"]["thinkingConfig"]["thinkingLevel"] == "XHIGH"
            events = [{"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "ok"}]}}]}]
        else:
            assert body["stream"] and body["output_config"]["effort"] == "xhigh"
            events = [{"type": "message_start", "message": {}},
                      {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                      {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok"}},
                      {"type": "content_block_stop", "index": 0},
                      {"type": "message_delta", "delta": {"stop_reason": "end_turn"}},
                      {"type": "message_stop"}]
        return httpx.Response(200, text="".join("data: " + json.dumps(event) + "\n\n" for event in events))

    with httpx.Client(base_url="https://example.invalid/", transport=httpx.MockTransport(respond)) as client:
        client.max_output = 100
        first = ResponsesModel(None, "test", ToolRegistry(), print, "low", preview=print,
                               fallbacks=(Route(provider, model, "xhigh", client),))
        assert first.failover()((Question("hello"),)) == "ok"
