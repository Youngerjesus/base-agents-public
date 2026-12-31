"""마지막으로 전송한 공통 구간과 제공자가 알린 캐시 적중분을 확인한다."""

from dataclasses import dataclass
from time import monotonic

from .messages import History


@dataclass(frozen=True)
class CacheObservation:
    session_id: str
    route: str
    at: float
    cached: int
    history: History
    key: tuple | None


def _key(engine, history):
    registry = engine.registry
    if not registry or not registry.prompt:
        return None
    from .turn_request_assembly import active_tools
    from .system_prompt import instructions
    return instructions(registry, history), active_tools(history, registry)


def observe(engine, history, cached):
    if engine.session and engine.budgets:
        engine.cache = CacheObservation(engine.session.session_id, engine.budgets.active,
                                        monotonic(), cached, history, _key(engine, history)) if cached else None


def retained_tokens(engine, history, candidate):
    obs = engine.cache
    cfg = engine.compressor.settings
    if (not obs or not engine.budgets or obs.session_id != engine.session.session_id
            or obs.route != engine.budgets.active or monotonic() - obs.at >= cfg.cache_seconds
            or not obs.key or obs.key != _key(engine, history)):
        return 0
    first = next(i for i, (x, y) in enumerate(zip(history, candidate)) if x != y)
    if obs.history[:first+1] != history[:first+1]:
        return 0
    prefix = engine.measure(history[:first]) - engine.budgets.margin
    return max(0, obs.cached - prefix)
