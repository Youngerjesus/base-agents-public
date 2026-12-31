"""외부 업체의 비공개 오류 본문을 대화와 추적에 흘리지 않는다."""

from dataclasses import dataclass, field
import httpx

from .interrupt_control import poll_stop
from .turn_observer_lifecycle import current_turn


class WebError(Exception):
    def __init__(self, reason, recoverable=False):
        super().__init__(reason)
        self.recoverable = recoverable


def event(name, **fields):
    if observer := current_turn.get():
        observer.tool_event(name, **fields)


@dataclass(frozen=True)
class Provider:
    name: str
    timeout: float
    key: str = field(repr=False, default="")

    @property
    def label(self):
        return self.name + ("-api" if self.key else "")

    def request(self, url, *, headers=None, params=None, data=None):
        poll_stop()
        try:
            with httpx.Client(timeout=self.timeout, follow_redirects=False) as client:
                reply = client.request("POST" if data is not None else "GET", url, headers=headers,
                                       params=params, json=data)
        except httpx.TransportError as exc:
            raise WebError("전송 장애", True) from exc
        code = reply.status_code
        if not 200 <= code < 300:
            raise WebError({401: "인증 실패", 403: "접근 거부", 429: "할당량 초과"}.get(
                code, f"HTTP {code}"), code in (408, 429) or code >= 500)
        return reply

    def call(self, operation, value, limit=None):
        from importlib import import_module
        adapter = import_module(f"youngerjesus_base_agents.plugins.web.{self.name}.provider")
        poll_stop()
        event("WebRequest", provider=self.label, operation=operation)
        try:
            return getattr(adapter, operation)(self, value, limit)
        except (KeyError, TypeError, ValueError, AttributeError, IndexError) as exc:
            raise WebError("업체 응답 형식 오류") from exc
