"""기능별 우선 경로, 명시적으로 허용된 전송 대상과 한 번의 장애 대체."""

from dataclasses import dataclass
from importlib.util import find_spec
from itertools import cycle
import os

from dotenv import dotenv_values

from .web_search_provider import Provider, WebError, event
from ..tools.web_result_cache import WebCache

RING = ("exa", "parallel", "firecrawl", "keenable")


@dataclass(frozen=True)
class WebSettings:
    allowed: list[str]
    keyless_fallback: bool
    keyless_rescue: bool
    cache_minutes: int
    timeout_seconds: int
    default_limit: int
    max_limit: int
    buckets: list[int]
    max_urls: int
    min_chars: int
    default_chars: int
    max_chars: int
    store_chars: int
    backend: str = ""
    search_backend: str = ""
    extract_backend: str = ""

    def __post_init__(self):
        if (not isinstance(self.allowed, list) or any(v not in (*RING, "ddgs") for v in self.allowed)
                or any(type(v) is not bool for v in (self.keyless_rescue, self.keyless_fallback))
                or type(self.cache_minutes) is not int or self.cache_minutes < 0
                or not isinstance(self.buckets, list) or not self.buckets
                or any(type(v) is not int or v < 1 for v in
                       (self.timeout_seconds, self.default_limit, self.max_limit, self.max_urls,
                        self.min_chars, self.default_chars, self.max_chars, self.store_chars, *self.buckets))
                or not self.min_chars <= self.default_chars <= self.max_chars <= self.store_chars
                or self.default_limit > self.max_limit or max(self.buckets) < self.max_limit):
            raise ValueError("web 허용 업체, 검색 한도와 시간을 확인하세요")
        for capability in ("search", "extract"):
            name = getattr(self, capability + "_backend") or self.backend
            if name and (name not in self.allowed or name == "ddgs" and capability == "extract"):
                raise ValueError(f"web.{capability}_backend에 허용된 지원 업체를 지정하세요")


class WebProviders:
    def __init__(self, settings, home, env_file):
        self.settings = s = settings
        self.cache = WebCache(home, 60 * s.cache_minutes)
        self.ring = tuple(v for v in RING if v in s.allowed)
        self.rotation = cycle(self.ring)
        self.key = (dotenv_values(env_file, interpolate=False).get("EXA_API_KEY")
                    or os.getenv("EXA_API_KEY") or "").strip()

    def primary(self, op):
        s = self.settings
        name = getattr(s, op + "_backend") or s.backend
        if not name:
            if self.key and "exa" in self.ring:
                name = "exa"
            elif op == "search" and "ddgs" in s.allowed and find_spec("ddgs"):
                name = "ddgs"
            elif self.ring and s.keyless_fallback:
                name = "ring"
            else:
                raise WebError(f"웹 업체 미설정 · web.{op}_backend를 지정하세요")
        return Provider(name, s.timeout_seconds, self.key if name == "exa" else "")

    def fetch(self, op, value, limit, convert):
        primary = self.primary(op)
        key = (op, primary.label, value, limit, self.ring)

        def request():
            selected = primary
            if primary.name == "ring":
                selected = Provider(next(self.rotation), primary.timeout)
            try:
                payload = convert(selected.call(op, value, limit))
                return {"provider": selected.label, "value": payload}
            except WebError as exc:
                if not (exc.recoverable and self.settings.keyless_rescue and self.ring):
                    raise
                i = self.ring.index(selected.name) + 1 if selected.name in self.ring else 0
                target = self.ring[i % len(self.ring)]
                if target == selected.name:
                    raise
                rescue = Provider(target, selected.timeout)
                event("WebRescue", source=selected.label, provider=target, reason=str(exc))
                payload = convert(rescue.call(op, value, limit))
                return {"provider": target, "value": payload,
                        "rescue": {"from": selected.label, "reason": str(exc)}}

        data, state = self.cache.load(key, request)
        event("WebResult", operation=op, provider=data["provider"], cache=state)
        return data | {"cache": state}
