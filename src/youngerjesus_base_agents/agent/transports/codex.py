"""OpenAI 키로 Responses API를 호출한다. Codex 로그인 세션은 쓰지 않는다."""

from openai import APIConnectionError, APIStatusError, OpenAIError

from .. import transcript
from ..messages import TurnError
from ..retry_utils import RateLimited, TransientError, retry_seconds
from ..stream_delivery import receive
from ..turn_observer_lifecycle import current_turn
from ..turn_overflow import ProviderOverflow
from ..turn_response_intake import normalize_model_response


def send(client, request, preview, trace):
    try:
        streaming = bool(preview and isinstance(request["input"], list))
        body = {k: v for k, v in request.items() if k != "timeout"}
        if streaming:
            body["stream"] = True
        with transcript.exchange("openai", body):
            response = receive(client, request, preview) if streaming else client.responses.create(**request)
            transcript.record("ModelResponse", body=response)
    except APIStatusError as error:
        if error.status_code == 401:
            from ..credential_auth_recovery import AuthenticationFailed
            raise AuthenticationFailed("OpenAI 인증 실패 (HTTP 401)") from error
        if error.code in ("context_length_exceeded", "context_window_exceeded"):
            raise ProviderOverflow("제공자가 문맥 한도 초과로 입력을 거절했습니다") from error
        if (error.status_code in {408, 429, 502, 503, 504} or error.code == "server_error") and (
            error.code not in {"insufficient_quota", "billing_hard_limit_reached"}
        ):
            failure = RateLimited if error.status_code == 429 else TransientError
            raise failure(f"OpenAI 요청 실패 (HTTP {error.status_code})",
                                 retry_after=retry_seconds(error.response.headers.get("retry-after"))) from error
        # 원본 오류 본문에 키나 전송한 파일 내용이 들어갈 수 있다.
        raise TurnError(f"OpenAI 요청 실패 (HTTP {error.status_code})") from error
    except APIConnectionError as error:
        raise TransientError(f"OpenAI 요청 실패 ({type(error).__name__})") from error
    except OpenAIError as error:
        raise TurnError(f"OpenAI 요청 실패 ({type(error).__name__})") from error
    if response.usage:
        if observer := current_turn.get():
            observer.record_usage(response.usage.input_tokens, response.usage.output_tokens,
                                  getattr(response.usage.input_tokens_details, "cached_tokens", None))
        trace(f"토큰 입력 {response.usage.input_tokens} · 출력 {response.usage.output_tokens}")
    return normalize_model_response(response)
