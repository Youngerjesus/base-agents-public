"""도구 요청과 결과를 안전하게 연결할 수 있는지 먼저 확인한다."""

import json

from .messages import History, ToolCall, TurnError


class BrokenCall(TurnError):
    """도구 실행 전 모델이 호출 전체를 다시 작성할 수 있는 형식 오류."""


def parse_arguments(raw: str, call_id: str) -> dict:
    try:
        arguments = json.loads(raw)
    except (ValueError, TypeError) as error:
        raise BrokenCall("도구 인자 JSON 오류") from error
    if not isinstance(arguments, dict):
        raise BrokenCall("도구 인자는 객체여야 합니다")
    return arguments


def validate_tool_call(request: ToolCall, history: History) -> None:
    if not request.call_id.strip() or not request.name.strip():
        raise TurnError("도구 호출 정보가 불완전합니다")
    if any(isinstance(item, ToolCall) and item.call_id == request.call_id for item in history):
        raise TurnError(f"중복 도구 호출 ID [{request.call_id}]")
