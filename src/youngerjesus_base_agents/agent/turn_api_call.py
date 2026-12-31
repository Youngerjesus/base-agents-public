"""선택한 제공자에 한 번 요청한다. 반복 여부와 호출 한도는 대화 루프가 정한다."""

from collections.abc import Callable
from dataclasses import dataclass, replace

import httpx
from openai import OpenAI

from ..tools.registry import ToolRegistry
from .agent_init_fallback import Route, validate_route
from .context_compressor_summary import summary_instructions
from .transports.base import transport, validate_history
from .prompt_caching import cache_key
from .retry_utils import RetryPolicy
from .messages import History, ToolCall, TurnError
from .turn_request_assembly import assemble_api_request


@dataclass(frozen=True)
class ResponsesModel:
    client: OpenAI | httpx.Client | None
    model: str
    registry: ToolRegistry
    trace: Callable[[str], None]
    reasoning_effort: str | None = None
    preview: Callable[[str], None] | None = None
    retry: RetryPolicy | None = None
    provider: str = "openai"
    fallbacks: tuple[Route, ...] = ()
    output_cap: int = 0
    prices: dict | None = None

    def __post_init__(self):
        if self.provider in ("gemini", "anthropic") and self.reasoning_effort is not None:
            validate_route(self.provider, self.model, self.reasoning_effort)

    def failover(self):
        route, *tail = self.fallbacks
        return replace(self, client=route.client, provider=route.provider, model=route.model,
                       reasoning_effort=route.effort, fallbacks=tuple(tail))

    def __call__(self, history: History) -> str | ToolCall | tuple[ToolCall, ...]:
        validate_history(history, self.provider, self.model)
        request = assemble_api_request(self.model, history, self.registry, provider=self.provider)
        key = cache_key(self.registry.cache_scope, self.provider, self.model, self.registry.prompt, request["tools"])
        if self.output_cap:
            request["max_output_tokens"] = self.output_cap
        if key:
            request["prompt_cache_key"] = key
        return self._send(request)

    def summarize(self, payload: str, max_tokens: int) -> str:
        result = self._send({"model": self.model, "store": False, "instructions": summary_instructions(payload),
                             "input": payload, "max_output_tokens": max_tokens})
        if not isinstance(result, str):
            raise TurnError("요약 모델이 도구를 요청했습니다")
        return result

    def _send(self, request: dict) -> str | ToolCall | tuple[ToolCall, ...]:
        if self.client is None:
            raise TurnError("로컬 조회에서는 모델을 호출할 수 없습니다")
        if self.retry:
            request["timeout"] = self.retry.timeout_seconds
        if self.registry.run_budget:
            timeout = self.registry.run_budget.reserve(request.get("timeout", float("inf")))
            if timeout != float("inf"):
                request["timeout"] = timeout
        if self.reasoning_effort:
            request["reasoning"] = {"effort": self.reasoning_effort}
        from .turn_observer_lifecycle import current_turn
        if observer := current_turn.get():
            price = (self.prices or {}).get(f"{self.provider}/{self.model}")
            observer.route(self.provider, self.model, price, observer.turn_id if self.registry.depth else "main")
        result = transport(self.provider).send(self.client, request, self.preview, self.trace)
        if isinstance(result, str):
            return result
        origin = f"{self.provider}/{self.model}"
        if isinstance(result, ToolCall):
            return replace(result, origin=origin)
        return tuple(replace(call, origin=origin) for call in result)
