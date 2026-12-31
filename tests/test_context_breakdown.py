import pytest

from youngerjesus_base_agents.agent.context_breakdown import ContextLimits, breakdown, estimate
from youngerjesus_base_agents.agent.context_engine import ContextEngine
from youngerjesus_base_agents.agent.messages import Question, ToolCall, TurnError
from youngerjesus_base_agents.tools.registry import ToolRegistry


def test_estimate_covers_replayed_items_and_inclusive_budget():
    registry = ToolRegistry()
    items = ({"encrypted_content": "abc" * 100}, {"type": "function_call", "arguments": "{}"})
    history = (Question("질문"), ToolCall("test", "tool", {}, items))
    counts = breakdown(history, registry)
    assert counts["도구 호출"] == sum(map(estimate, items))
    total = sum(counts.values())
    assert ContextEngine(ContextLimits(total + 1, 1), registry, None).prepare(history) == (history, 0)
    with pytest.raises(TurnError):
        ContextEngine(ContextLimits(total, 1), registry, None).prepare(history)


@pytest.mark.parametrize("window,reserve", [(10, 10), (9, 10), (True, 1), (20, 0), (100, 1.2)])
def test_invalid_limit(window, reserve):
    with pytest.raises(ValueError):
        ContextLimits(window, reserve)
