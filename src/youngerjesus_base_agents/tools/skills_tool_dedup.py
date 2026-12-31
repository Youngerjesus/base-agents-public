"""영속 기록 대신 모델이 현재 받는 문맥에서만 동일한 원문을 찾는다."""

from dataclasses import replace
import json

from ..agent.messages import History, ToolCall, ToolResult
from ..agent.skill_commands import render
from ..agent.turn_observer_lifecycle import current_turn
from .registry import ToolRegistry


def _unchanged(registry: ToolRegistry, history: History, call: ToolCall, content: str, data: dict) -> bool:
    if "file" not in data:
        block = render(data)
        if registry.skills and registry.skills.invocation == block:
            return True
        if registry.prompt and any(s.status == "자동 로딩" and s.text == block for s in registry.prompt.sources):
            return True
    # A → B → A로 바뀐 경우 가장 최근에 전달한 B와 비교해야 한다.
    for i in range(len(history) - 1, 0, -1):
        prior, row = history[i - 1:i + 1]
        if (not isinstance(prior, ToolCall) or prior.name != call.name or prior.arguments != call.arguments
                or not isinstance(row, ToolResult) or not row.success or row.call_id != prior.call_id):
            continue
        if row.content == content:
            return True
        try:
            if not json.loads(row.content).get("unchanged"):
                return False
        except ValueError:  # 압축으로 대체된 결과
            return False
    return False


def dedup_skill_view(registry: ToolRegistry, history: History, call: ToolCall, result: ToolResult) -> ToolResult:
    if call.name != "skill_view" or not result.success:
        return result
    data = json.loads(result.content)
    duplicate = _unchanged(registry, history, call, result.content, data)
    kind = data["file"].split("/")[0] if "file" in data else "body"
    if observer := current_turn.get():
        observer.tool_event("SkillLoaded", skill=data["name"], mode="model", kind=kind, duplicate=duplicate)
    if duplicate:
        return replace(result, content=json.dumps(dict(
            success=True, name=data["name"], file=data.get("file"), unchanged=True,
            message="현재 문맥에 같은 원문이 있습니다. 제공된 내용을 사용하세요."), ensure_ascii=False))
    return result
