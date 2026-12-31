"""대화 이력과 사용 가능한 도구를 Responses API 입력으로 만든다."""

from ..tools.registry import ToolRegistry
from .messages import Answer, History, Question, Summary, ToolCall, ToolResult, TurnError
from .subdirectory_hints import tool_output
from .system_prompt import instructions


def eligible_tools(history: History, registry: ToolRegistry) -> list[dict]:
    hidden = set()
    if not registry.cross_session and not any(isinstance(item, Summary) for item in history):
        hidden.add("session_search")
    if registry.result_budget and not registry.result_budget.available:
        hidden.add("read_tool_result")
    if registry.reports and not registry.reports.available:
        hidden.add("read_delegation_result")
    can_control = registry.background and registry.background.jobs and (registry.remaining_calls or 0) > 1
    if not registry.spawn_slots and not can_control:
        hidden.add("delegate_task")
    if registry.skills and not registry.skills.entries:
        hidden.update({"skill_view", "skills_list"})
    visible = []
    for tool in registry.definitions:
        if not registry.is_builtin(tool["name"]):
            visible.append(tool)
            continue
        if tool["name"] in hidden:
            continue
        if tool["name"] == "delegate_task":
            # 요청마다 남은 몫이 다르다. 등록된 명세를 바꾸면 다음 턴에도 작은 값이 남는다.
            parameters = tool["parameters"]
            tasks = parameters["properties"]["tasks"]
            limit = min(tasks["maxItems"], registry.spawn_slots)
            if not limit:
                properties = parameters["properties"] | {
                    "action": {"type": "string", "enum": ["list", "steer", "stop"]}}
                tool = tool | {"description": "list로 현재 위임을 확인한다. 실행 중인 subagent_id에 steer로 message를 "
                                              "추가하거나 stop으로 중단 요청한다. 나머지는 null. 반복 조회하지 마라.",
                               "parameters": parameters | {"properties": properties}}
            elif limit < tasks["maxItems"]:
                properties = parameters["properties"] | {"tasks": tasks | {"maxItems": limit}}
                tool = tool | {"parameters": parameters | {"properties": properties}}
        visible.append(tool)
    return visible


def exposure(history, registry):
    from ..tools.deferral import assemble_tool_defs
    return assemble_tool_defs(eligible_tools(history, registry), registry.discovery, registry.model_limits)


def active_tools(history, registry):
    return exposure(history, registry)[0]


def assemble_api_request(model: str, history: History, registry: ToolRegistry, *, provider="openai") -> dict:
    items = []
    reminder = registry.reminder(history)
    for item in history:
        if isinstance(item, Question):
            items.extend(item.api_rows())
        elif isinstance(item, Summary):
            items.append({"role": "assistant", "content": item.content})
        elif isinstance(item, Answer):
            items.append({"role": "assistant", "content": item.text})
        elif isinstance(item, ToolCall):
            if item.origin and item.origin != f"{provider}/{model}":
                items.extend({k: row[k] for k in ("type", "name", "call_id", "arguments")}
                             for row in item.output_items if row.get("type") == "function_call")
            else:
                items.extend(item.output_items)
        elif isinstance(item, ToolResult):
            items.append({"type": "function_call_output", "call_id": item.call_id,
                          "output": tool_output(item, registry),
                          **({"is_error": not item.success} if provider in {"gemini", "anthropic"} else {})})
        else:
            raise TurnError("실모드에 대역용 기록이 포함되어 있습니다")
    if registry.loop_notice:
        items.append({"role": "developer", "content": registry.loop_notice})
    if reminder:
        # 기존 요약보다 최신인 상태를 마지막 질문 직전에 한 번만 전달한다.
        index = max((i for i, item in enumerate(items) if item.get("role") == "user"), default=len(items))
        items.insert(index, {"role": "assistant", "content": reminder})
    return {
        "model": model, "input": items, "store": False, "instructions": instructions(registry, history),
        "tools": active_tools(history, registry), "tool_choice": "auto", "parallel_tool_calls": True,
        "include": ["reasoning.encrypted_content"],
    }
