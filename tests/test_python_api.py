"""다른 프로젝트가 공개 API로 업무 도구를 연결하는 한 턴을 확인한다."""

from types import SimpleNamespace

import pytest

from youngerjesus_base_agents import AIAgent, ResponsesModel, ToolRegistry, build_system_prompt


@pytest.mark.parametrize("name", [
    "stock", "process", "process_manage", "web_search", "web_extract", "execute_code",
    "delegate_task", "session_search", "read_tool_result", "memory", "skill_view",
    "read_file", "terminal", "todo_list", "run_tests", "tool_call",
])
def test_custom_tool_round_trip(name):
    tools = ToolRegistry()
    tools.register(name, "재고 조회", {"sku": {"type": "string"}}, lambda sku: f"{sku} 7개")
    tools.prompt = build_system_prompt(tools, identity="재고 담당자")
    requests = []

    def create(**request):
        requests.append(request)
        if len(requests) == 1:
            item = {"type": "function_call", "name": name, "call_id": "lookup", "arguments": '{"sku":"A1"}'}
            return SimpleNamespace(usage=None, status="completed", output=[SimpleNamespace(
                **item, status="completed", model_dump=lambda **kwargs: item)], output_text="")
        return SimpleNamespace(usage=None, status="completed", output=[SimpleNamespace(type="message", content=[])],
                               output_text="7개")

    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    model = ResponsesModel(client, "demo", tools, trace=lambda _: None)
    agent = AIAgent(model, max_model_calls=2, registry=tools)
    from youngerjesus_base_agents.agent.turn_observer_lifecycle import TurnObserver, observe_turn

    with observe_turn(TurnObserver()):
        assert agent.run_conversation("A1 재고는?") == "7개"
    first, second = requests
    assert "재고 담당자" in first["instructions"]
    assert [t["name"] for t in first["tools"]] == [name]
    assert second["input"][-1] == {"type": "function_call_output", "call_id": "lookup", "output": "A1 7개"}


def test_custom_tool_schema_is_enforced():
    tools = ToolRegistry()
    tools.register("process", "process an item", {"sku": {"type": "string"}}, lambda sku: sku)
    with pytest.raises(ValueError):
        tools.execute("process", {"sku": 7})
    with pytest.raises(ValueError):
        tools.register("process", "duplicate", {}, lambda: "")
    assert tools.execute("process", {"sku": "A1"}) == "A1"
