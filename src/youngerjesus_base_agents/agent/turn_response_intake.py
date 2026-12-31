"""모델 응답을 최종 텍스트 또는 도구 요청 목록으로 변환한다."""

from openai.types.responses import Response

from .messages import ToolCall, TurnError
from .turn_empty_response import EmptyResponse
from .tool_call_batches import normalize_calls


def normalize_model_response(response: Response) -> str | ToolCall | tuple[ToolCall, ...]:
    if getattr(getattr(response, "error", None), "code", None) in {
        "context_length_exceeded", "context_window_exceeded"
    }:
        from .turn_overflow import ProviderOverflow
        raise ProviderOverflow("제공자가 문맥 한도 초과로 입력을 거절했습니다")
    if any(getattr(part, "type", None) == "refusal" for item in response.output or ()
           if item.type == "message" for part in item.content or []):
        raise TurnError("모델이 응답을 거절했습니다")
    if (response.status == "incomplete" and
            getattr(response.incomplete_details, "reason", None) in (None, "max_output_tokens")):
        from .turn_truncation import OutputLimit
        text = response.output_text if response.output else ""
        raise OutputLimit(text, codex=True, tools=any(i.type == "function_call" for i in response.output or ()))
    if response.status == "completed" and not response.output:
        raise EmptyResponse("모델 응답 미완료 (빈 응답)")
    if response.status != "completed":
        raise TurnError(f"모델 응답 미완료 ({response.status})")
    calls = [item for item in response.output if item.type == "function_call"]
    if not calls:
        if not response.output_text.strip():
            raise EmptyResponse("모델 응답에 답변이나 도구 요청이 없습니다")
        return response.output_text
    requests = normalize_calls(response.output)
    return requests[0] if len(requests) == 1 else requests
