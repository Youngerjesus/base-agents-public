"""같은 제공자 호출에 결과 한 개를 연결하고 내부 작업은 기존 실행기로 처리한다."""

import json
from uuid import uuid4

from jsonschema import Draft202012Validator

from ..tools.deferral import BRIDGE
from ..tools.registry import InvalidToolArguments, UnknownTool
from ..tools.tool_search_catalog import describe, resolve_search
from .messages import ToolCall, ToolResult, ToolErrorType, TurnError
from .turn_observer_lifecycle import current_turn
from .turn_request_assembly import exposure


def validate_batch(registry, catalog, entries):
    calls = []
    for i, entry in enumerate(entries):
        name, args = entry["name"], entry["arguments"]
        if name in BRIDGE:
            raise InvalidToolArguments("도구 검색·호출 자체를 다시 호출할 수 없습니다")
        if name not in catalog:
            if name not in registry.registered_names:
                raise InvalidToolArguments("미등록 도구")
            if name not in registry.discovery.defer_tools:
                raise InvalidToolArguments("직접 공개된 도구는 이름으로 호출하세요")
            raise InvalidToolArguments("현재 사용할 수 없는 도구")
        registry.prepare(name, args)
        calls.append(ToolCall(uuid4().hex, name, args, batch_index=i))
    return calls


def dispatch(history, call, trace, registry, guardrails, used_ids, record):
    from .turn_tool_round import run_tool_batch, run_tool_round
    observer = current_turn.get()
    name = registry.resolve_name(call.name)
    direct, catalog = exposure(history, registry)
    inactive = (name in registry.registered_names and name not in catalog
                and not any(t["name"] == name for t in direct)
                and (not registry.gate or registry.gate.policy.rule(name) != "deny"))
    if not inactive and name not in BRIDGE and name not in catalog:
        return None
    args = call.arguments
    try:
        if inactive:
            raise InvalidToolArguments("현재 사용할 수 없는 도구입니다")
        if name in catalog:
            raise InvalidToolArguments("지연 도구입니다. tool_call의 calls로 실행하세요")
        definition = next((t for t in direct if t["name"] == name), None)
        if not definition:
            raise InvalidToolArguments("현재 지연 도구가 없습니다")
        if name == "tool_search":
            args = {"limit": None} | args
        if not Draft202012Validator(definition["parameters"]).is_valid(args):
            raise InvalidToolArguments("도구 검색·호출 인자 형식 오류")
        if name == "tool_search":
            data = resolve_search(catalog, args["queries"], args["limit"] or registry.discovery.default_limit)
        elif name == "tool_describe":
            data = describe(catalog, args["names"])
        else:
            calls = validate_batch(registry, catalog, args["calls"])
            if record:
                record(call)
            if observer:
                observer.emit("DeferredToolBatch", index=call.batch_index, model_id=observer._model_id,
                              targets=[item.name for item in calls])
            rows = []

            def collect(message):
                if isinstance(message, ToolResult):
                    rows.append(dict(name=calls[len(rows)].name, index=len(rows), success=message.success,
                                     output=message.output, error_type=message.error_type))

            def combined():
                return ToolResult(call.call_id, json.dumps({"results": rows}, ensure_ascii=False),
                                  exclude_recall=any(c.name == "session_search" for c in calls))

            try:
                run_tool_batch(history, calls, trace, registry, guardrails, used_ids, collect, nested=True)
            except (KeyboardInterrupt, TurnError):
                if record and rows:
                    record(combined())
                raise
            outcome = combined()
            if record:
                record(outcome)
            return history + (call, outcome)
        outcome = ToolResult(call.call_id, json.dumps(data, ensure_ascii=False))
    except (InvalidToolArguments, UnknownTool) as error:
        outcome = ToolResult(call.call_id, str(error), ToolErrorType.INVALID_ARGUMENTS)
    if observer:
        observer.start_tool(call)
    history = run_tool_round(history, call, trace, registry, guardrails, record=record, outcome=outcome)
    if observer:
        observer.end_tool(call, history[-1])
    return history
