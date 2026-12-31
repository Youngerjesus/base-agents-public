"""공통 요청은 공개 대화, 함수 호출·결과, 지시와 도구로 구성한다."""

from typing import Protocol

from ..messages import ToolCall, TurnError


class ProviderTransport(Protocol):
    def send(self, client, request: dict, preview, trace) -> str | ToolCall | tuple[ToolCall, ...]: ...


def transport(provider: str) -> ProviderTransport:
    if provider == "anthropic":
        from . import anthropic
        return anthropic
    if provider == "gemini":
        from . import gemini
        return gemini
    from . import codex
    return codex


def validate_history(history, provider, model):
    for item in history:
        if not isinstance(item, ToolCall) or not item.output_items:
            continue
        if item.origin and item.origin != f"{provider}/{model}":
            if all(row.get("type") == "function_call" and "native" not in row for row in item.output_items):
                continue
            raise TurnError("기존 도구 호출과 서명은 원래 제공자와 모델에서만 재개할 수 있습니다")
