"""모델 호출 한도는 루프에 남기고 일시 오류의 대기 시간만 계산한다."""

from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from math import isfinite
from random import uniform
import time

from .messages import TurnError


class TransientError(TurnError):
    def __init__(self, message, *, retry_after=None):
        super().__init__(message)
        self.retry_after = retry_after


class RateLimited(TransientError):
    """서버가 알려준 리셋 시각을 다음 턴에도 적용할 수 있는 제한."""


def retry_seconds(value):
    if not value:
        return None
    try:
        delay = float(value)
    except ValueError:
        try:
            delay = parsedate_to_datetime(value).timestamp() - time.time()
        except (TypeError, ValueError, OverflowError):
            return None
    return max(0, delay) if isfinite(delay) else None


@dataclass(frozen=True)
class RetryPolicy:
    retries: int
    base_seconds: float
    max_wait_seconds: float
    timeout_seconds: float
    continuations: int = 4
    empty_retries: int = 2
    tool_repairs: int = 2
    codex_continuations: int = 3
    truncated_tool_retries: int = 4
    initial_output_tokens: int = 0
    output_step_tokens: int = 4096

    def __post_init__(self):
        for name in ("tool_repairs", "continuations", "empty_retries", "retries", "codex_continuations",
                     "truncated_tool_retries", "initial_output_tokens", "output_step_tokens"):
            value = getattr(self, name)
            if type(value) is not int or value < (1 if name == "output_step_tokens" else 0):
                raise ValueError(f"api.{name} 설정을 확인하세요")
        for value in (self.base_seconds, self.max_wait_seconds, self.timeout_seconds):
            if type(value) not in (float, int) or not isfinite(value) or value <= 0:
                raise ValueError("API 대기와 제한 시간은 양수여야 합니다")

    def delay(self, attempt, error):
        if attempt >= self.retries:
            return None
        if error.retry_after is not None:
            return error.retry_after if error.retry_after <= self.max_wait_seconds else None
        return uniform(0.5, 1) * min(self.max_wait_seconds, self.base_seconds * 2**attempt)


def wait(delay):
    time.sleep(delay)
