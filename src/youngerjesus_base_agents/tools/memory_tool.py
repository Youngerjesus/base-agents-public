"""한 프로필 대상의 operations 한 묶음만 모델에 공개한다."""

from functools import partial

from ..agent.inline_tool_executors import memory
from .registry import ToolRegistry


def _operation(action, *keys):
    props = {"action": {"type": "string", "enum": [action]}}
    props.update({key: {"type": "string", "minLength": 1} for key in keys})
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def register_memory(registry: ToolRegistry):
    store = registry.gate.memory.store
    targets = {"memory": "모든 작업에 공통인 환경 사실", "user": "사용자의 지속적인 사실·선호"}
    meanings = ", ".join(f"{k} = {targets[k]}" for k in store.settings.limits)
    registry.register_builtin(
        "memory",
        f"세션 간 유지되는 프로필을 편집한다. {meanings}. 한 대상의 모든 변경을 operations 한 묶음으로 "
        "요청한다. add는 항목 추가, patch는 고유한 old_text 구간만 교체, remove는 일치하는 항목 전체 삭제. "
        "한도 초과 시 현재 항목을 참고해 중요한 사실을 보존하며 줄이고 새 항목을 함께 추가한다. "
        "한도는 최종 결과에만 적용한다. 성공하거나 승인 대기라면 반복하지 않는다.",
        {
            "target": {"type": "string", "enum": list(store.settings.limits)},
            "operations": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "anyOf": [
                        _operation("add", "content"),
                        _operation("patch", "old_text", "content"),
                        _operation("remove", "old_text"),
                    ]
                },
            },
        },
        partial(memory, store),
    )
