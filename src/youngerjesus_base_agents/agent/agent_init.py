"""CLI의 일반 작업 세션에서만 내장 기억과 승인 경로를 함께 활성화한다."""

from functools import partial

from ..approval.write_approval import MemoryApproval
from ..providers.local_memory import LocalMemoryProvider
from ..tools.memory_tool import register_memory
from ..tools.memory_tool_store import MemorySettings, MemoryStore


def init_memory(registry, db, home, config, defaults):
    try:
        options = defaults | config
        interval = options.pop("nudge_interval")
        provider = options.pop("provider")
        if provider not in ("", "local"):
            raise ValueError('memory.provider는 빈 문자열 또는 "local"로 지정하세요')
        settings = MemorySettings(**options)
    except TypeError as error:
        raise ValueError("memory 설정을 확인하세요") from error
    if registry.gate.policy.tools.get("memory") == "deny":
        return 0, None
    factory = partial(LocalMemoryProvider, db) if provider == "local" else None
    if not settings.limits:
        return 0, factory
    registry.gate.memory = MemoryApproval(db, MemoryStore(home, settings))
    register_memory(registry)
    return interval, factory
