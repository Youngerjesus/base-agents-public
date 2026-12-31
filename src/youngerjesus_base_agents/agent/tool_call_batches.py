"""한 응답의 제공자 출력과 개별 요청을 저장·재생 가능한 형태로 정리한다."""

from dataclasses import replace
import json

from .messages import ToolCall, ToolResult, TurnError
from .turn_tool_validation import BrokenCall, parse_arguments


def normalize_calls(output) -> tuple[ToolCall, ...]:
    items, calls = [], []
    ids, seen = set(), set()
    for item in output:
        if item.type == "function_call":
            key = item.call_id
            if item.status == "incomplete":
                from .turn_truncation import OutputLimit
                raise OutputLimit("", tools=True)
            if (item.status not in (None, "completed") or not isinstance(key, str) or not key.strip()
                    or not isinstance(item.name, str) or not item.name.strip()):
                raise BrokenCall("도구 호출 정보가 불완전합니다")
            if key in ids:
                raise TurnError(f"중복 도구 호출 ID [{key}]")
            ids.add(key)
            args = parse_arguments(item.arguments, key)
            signature = item.name, json.dumps(args, sort_keys=True)
            if signature in seen:
                continue
            seen.add(signature)
            calls.append(ToolCall(key, item.name, args, batch_index=len(calls)))
        items.append(item.model_dump(mode="json", exclude_none=True))
    calls[0] = replace(calls[0], output_items=tuple(items))
    return tuple(calls)


def restore_complete_calls(history):
    """재개할 때 중간에 중단된 묶음에서 실제 결과가 남은 호출만 재전송한다."""
    for i, item in enumerate(history):
        if not isinstance(item, ToolCall) or item.batch_index:
            continue
        completed = set()
        for j in range(i, len(history) - 1, 2):
            call = history[j]
            if not isinstance(call, ToolCall) or (j != i and not call.batch_index):
                break
            if isinstance(history[j + 1], ToolResult):
                completed.add(call.call_id)
        items = tuple(x for x in item.output_items
                      if x.get("type") != "function_call" or x["call_id"] in completed)
        if len(items) != len(item.output_items):
            history[i] = replace(item, output_items=items)
    return tuple(history)
