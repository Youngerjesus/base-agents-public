"""반복은 에이전트별로, 유료 전송과 경과 시간은 사용자 입력별로 계산한다."""

from dataclasses import dataclass, field
from math import isfinite
from sys import maxsize
from threading import Lock
from time import monotonic

from .messages import TurnError
from .turn_observer_lifecycle import current_turn

UNLIMITED = maxsize


def public_limit(limit):
    return None if limit == UNLIMITED else limit


def iteration_limit(value, name):
    if value is None or value == "unlimited" or type(value) is int and value in (0, -1):
        return UNLIMITED
    if type(value) is not int or not 0 < value <= UNLIMITED:
        raise ValueError(f"{name}에 양의 정수 또는 unlimited를 지정하세요")
    return value


@dataclass(frozen=True)
class RunSettings:
    max_turns: int = UNLIMITED
    budget_warning_ratio: float | None = None
    run_budget_seconds: float | None = None

    @classmethod
    def load(cls, config, seconds):
        if not isinstance(config, dict):
            raise ValueError("agent 설정은 표여야 합니다")
        ratio = config.get("budget_warning_ratio")
        duration = config.get("run_budget_seconds") if seconds is None else seconds
        for key, value in (("budget_warning_ratio", ratio), ("run_budget_seconds", duration)):
            if value is not None and (type(value) not in (int, float) or not isfinite(value) or value <= 0):
                raise ValueError(f"agent.{key}는 양수여야 합니다")
        if ratio is not None and ratio >= 1:
            raise ValueError("agent.budget_warning_ratio는 1 미만이어야 합니다")
        return cls(iteration_limit(config.get("max_turns"), "agent.max_turns"), ratio, duration)


@dataclass
class RunBudget:
    limit: int
    duration: float | None = None
    caps: dict = field(default_factory=dict, kw_only=True)
    counts: dict = field(default_factory=dict, kw_only=True)
    started: float = field(default_factory=lambda: monotonic())
    sent: int = 0
    lock: Lock = field(default_factory=Lock)

    def remaining(self, key):
        with self.lock:
            cap = self.caps.get(key, 0)
            return cap - self.counts.get(key, 0) if cap else UNLIMITED

    def claim(self, key, count=1):
        from ..tools.registry import InvalidToolArguments
        with self.lock:
            cap = self.caps.get(key, 0)
            total = self.counts.get(key, 0) + count
            if cap and total > cap:
                raise InvalidToolArguments(f"이번 턴의 {key} 한도({cap})를 넘습니다")
            self.counts[key] = total

    def check(self, wait=0):
        if self.duration is None:
            return None
        left = self.duration - (monotonic() - self.started)
        if left <= wait:
            if obs := current_turn.get():
                obs.reason = "time_limit"
            raise TurnError("실행 시간 예산을 초과합니다")
        return left

    def reserve(self, timeout):
        with self.lock:
            left = self.check()
            if self.sent >= self.limit:
                if obs := current_turn.get():
                    obs.reason = "model_call_limit"
                raise TurnError(f"모델 호출 한도 도달 ({self.limit}회)")
            self.sent += 1
            return timeout if left is None else min(left, timeout)


@dataclass
class Iterations:
    settings: RunSettings
    used: int = 0
    warned: set = field(default_factory=set)

    def notice(self, budget):
        left = budget.check()
        ratio = self.settings.budget_warning_ratio
        warnings = []
        if ratio and self.settings.max_turns != UNLIMITED and self.used >= ratio * self.settings.max_turns:
            warnings.append("iterations")
        if left is not None and left <= budget.duration * .2:
            warnings.append("time")
        new = set(warnings) - self.warned
        self.warned.update(new)
        if new:
            if obs := current_turn.get():
                obs.emit("BudgetWarning", limits=sorted(new), iterations=self.used)
            return "실행 예산이 얼마 남지 않았다. 확보한 근거와 남은 일을 정리하고 답변을 마무리하라."
        return ""
