"""Responses의 공개 텍스트만 미리 보여 주고 확정 응답으로 루프를 진행한다."""

from collections.abc import Callable

import httpx

from .interrupt_control import poll_stop
from .messages import TurnError
from .retry_utils import TransientError
from .turn_observer_lifecycle import current_turn


class IncompleteStream(TransientError):
    pass


def receive(client, request: dict, preview: Callable[[str], None]):
    observer = current_turn.get()
    parts = size = 0
    completed = False
    if observer:
        observer.emit("StreamStarted")
    try:
        from .transcript import streamed
        with client.responses.create(**request, stream=True) as raw, streamed(raw) as events:
            for event in events:
                poll_stop()
                if event.type == "response.output_text.delta" and event.delta:
                    parts += 1
                    size += len(event.delta)
                    preview(event.delta)
                    if observer and parts == 1:
                        observer.emit("StreamFirstText", chars=size)
                elif event.type == "response.completed" and event.response.status == "completed":
                    completed = True
                    return event.response
                elif event.type == "response.incomplete" and getattr(event, "response", None):
                    return event.response
                elif event.type in {"error", "response.failed", "response.incomplete"}:
                    code = getattr(getattr(getattr(event, "response", None), "error", None), "code", None)
                    if code in {"rate_limit_exceeded", "server_error"}:
                        raise IncompleteStream("일시적인 스트림 오류")
                    if code in {"context_length_exceeded", "context_window_exceeded"}:
                        from .turn_overflow import ProviderOverflow
                        raise ProviderOverflow("스트림 문맥 한도 초과")
                    raise TurnError(f"스트림 미완료 ({event.type})")
        raise IncompleteStream("완료 사건 없이 스트림이 끊겼습니다")
    except (httpx.TransportError, ValueError, UnicodeError) as error:
        raise IncompleteStream("스트림을 끝까지 읽지 못했습니다") from error
    finally:
        preview("")
        if observer:
            observer.emit("StreamCompleted" if completed else "StreamFailed", parts=parts, chars=size)
