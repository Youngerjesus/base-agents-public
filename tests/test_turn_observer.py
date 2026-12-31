from unittest.mock import Mock

import pytest

from youngerjesus_base_agents import AIAgent, ToolCall
from youngerjesus_base_agents.agent.turn_observer_lifecycle import TurnObserver, current_turn, observe_turn
from youngerjesus_base_agents.evals.single_run import Task, single_run
from youngerjesus_base_agents.tools.registry import ToolRegistry


def test_repeated_requests_ignore_argument_order_and_call_id():
    tools = ToolRegistry()
    handler = Mock(return_value="ok")
    tools.register("search_files", "찾기", {"a": {}, "b": {}}, handler)
    model = Mock(side_effect=[
        ToolCall("a", "search_files", {"a": 1, "b": 2}),
        ToolCall("b", "search_files", {"a": 3, "b": 2}),
        ToolCall("c", "search_files", {"b": 2, "a": 1}),
        "완료",
    ])
    result = single_run(AIAgent(model, 4, registry=tools),
                        Task("질문"), "offline", None)
    assert result.metrics["repeated_calls"] == 1
    assert result.metrics["tool_successes"] == handler.call_count == 3
    assert result.metrics["task_success"] is None


def test_interrupted_observation_restores_outer_scope():
    outer = TurnObserver()
    with observe_turn(outer):
        with pytest.raises(KeyboardInterrupt):
            single_run(AIAgent(Mock(side_effect=KeyboardInterrupt), 1), Task("질문"), "offline", None)
        assert current_turn.get() is outer
    assert current_turn.get() is None
