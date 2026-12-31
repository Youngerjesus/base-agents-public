from unittest.mock import Mock

import pytest

from youngerjesus_base_agents import AIAgent, ToolCall, ToolErrorType, ToolResult, TurnError, run_turn
from youngerjesus_base_agents.tools.registry import ToolRegistry


def test_count_same_arguments_independent_of_order_and_id_then_allow_change():
    handler = Mock(side_effect=[FileNotFoundError(), FileNotFoundError(), "ok"])
    tools = ToolRegistry()
    tools.register("find", "검색", {"a": {}, "b": {}}, handler)
    model = Mock(side_effect=[
        ToolCall("1", "find", {"a": 1, "b": 2}),
        ToolCall("2", "find", {"b": 2, "a": 1}),
        ToolCall("3", "find", {"a": 1, "b": 2}),
        ToolCall("4", "find", {"a": 2, "b": 1}),
        "답",
    ])
    assert run_turn("질문", model, max_model_calls=5, registry=tools, max_identical_failures=2) == "답"
    assert handler.call_count == 3
    history = model.call_args.args[0]
    first, second, skipped, success = history[2::2]
    assert first.error_type == second.error_type == ToolErrorType.FILE_NOT_FOUND
    assert "방법을 바꾸세요" in second.content and "방법을 바꾸세요" not in first.content
    assert skipped.error_type == ToolErrorType.REPEATED_FAILURE
    assert success == ToolResult("4", "ok") and success.success


def test_new_turn_has_own_failure_count():
    handler = Mock(side_effect=[FileNotFoundError(), "found"])
    tools = ToolRegistry()
    tools.register("get", "조회", {}, handler)
    call = ToolCall("same", "get", {})
    model = Mock(side_effect=[call, "없음", call, "있음"])
    agent = AIAgent(model, 2, registry=tools, max_identical_failures=1)
    assert agent.run_conversation("첫 질문") == "없음"
    assert agent.run_conversation("둘째 질문") == "있음"
    assert model.call_args.args[0][-1] == ToolResult("same", "found")
    assert handler.call_count == 2


@pytest.mark.parametrize("error", [PermissionError(), OSError(), RuntimeError(), ValueError()])
def test_fatal_errors_do_not_reenter_model(error):
    tools = ToolRegistry()
    tools.register("get", "조회", {}, Mock(side_effect=error))
    model = Mock(return_value=ToolCall("first", "get", {}))
    with pytest.raises(TurnError, match="first"):
        run_turn("질문", model, max_model_calls=4, registry=tools)
    assert model.call_count == 1


@pytest.mark.parametrize("limit", [0, -1, True, 1.5])
def test_invalid_limit_stops_before_model_call(limit):
    model = Mock()
    with pytest.raises(ValueError, match="max_identical_failures"):
        run_turn("질문", model, max_model_calls=4, registry=ToolRegistry(), max_identical_failures=limit)
    model.assert_not_called()
