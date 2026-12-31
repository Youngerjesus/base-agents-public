"""실패한 요청과 성공했으나 결과가 바뀌지 않는 주기를 턴마다 추적한다."""

from collections import Counter, deque
from hashlib import sha256
from dataclasses import dataclass, field, replace
import json
from pathlib import Path
import tomllib

from ..paths import DEFAULT_CONFIG
from .messages import ToolCall, ToolErrorType, ToolResult


def _signature(call: ToolCall) -> tuple[str, str]:
    return call.name, json.dumps(call.arguments, sort_keys=True)


@dataclass
class ToolGuardrails:
    max_identical_failures: int
    progress: "ProgressGuard | None" = None
    _failures: Counter = field(default_factory=Counter, init=False)

    def __post_init__(self) -> None:
        if type(self.max_identical_failures) is not int or self.max_identical_failures < 1:
            raise ValueError("max_identical_failures는 양의 정수여야 합니다.")

    @classmethod
    def from_config(cls, path: Path = DEFAULT_CONFIG) -> "ToolGuardrails":
        with path.open("rb") as config:
            return cls(tomllib.load(config)["max_identical_failures"])

    def before_call(self, call: ToolCall) -> ToolResult | None:
        if self._failures[_signature(call)] < self.max_identical_failures:
            return None
        return ToolResult(
            call.call_id, "반복 실패로 실행을 생략했습니다. 다른 방법을 쓰거나 한계를 설명하세요.",
            ToolErrorType.REPEATED_FAILURE,
        )

    def after_call(self, call: ToolCall, result: ToolResult) -> ToolResult:
        key = _signature(call)
        if result.error_type and result.error_type.approval:
            return result
        if result.success:
            self._failures.pop(key, None)
            return result
        self._failures[key] += 1
        warn = self.progress.identical_warn if self.progress else self.max_identical_failures
        if self._failures[key] in {warn, self.max_identical_failures}:
            hint = "같은 요청이 반복해서 실패했습니다. 방법을 바꾸세요."
            if result.error_type in {ToolErrorType.SUBAGENT_FAILED, ToolErrorType.CODE_FAILED, ToolErrorType.WEB_FAILED}:
                # 구조화된 결과를 유지한다.
                payload = json.loads(result.content) | {"message": hint}
                return replace(result, content=json.dumps(payload, ensure_ascii=False))
            return replace(result, content=result.content + " " + hint)
        return result

@dataclass
class ProgressGuard:
    notice_after: int
    redirect_after: int
    max_period: int
    identical_warn: int = 2
    tool_warn: int = 3
    tool_stop: int = 8
    hard_stop_enabled: bool = False
    failures: Counter = field(default_factory=Counter, init=False)

    def __post_init__(self):
        values = (self.notice_after, self.redirect_after, self.max_period,
                  self.identical_warn, self.tool_warn, self.tool_stop)
        if type(self.hard_stop_enabled) is not bool or self.tool_warn > self.tool_stop:
            raise ValueError("도구 실패 경고와 중단 설정을 확인하세요")
        if (any(type(v) is not int or v < 1 for v in values)
                or not 2 <= self.notice_after <= self.redirect_after):
            raise ValueError("반복 감지 설정은 양의 정수이며 2 ≤ 경고 ≤ 방향 전환이어야 합니다")
        self.history = deque(maxlen=self.redirect_after * self.max_period)

    def observe(self, call, result):
        from .turn_observer_lifecycle import current_turn
        if result.success:
            self.failures.pop(call.name, None)
        elif not result.error_type.skipped:
            self.failures[call.name] += 1
            count = self.failures[call.name]
            if count >= self.tool_warn:
                from .messages import TurnError
                self.history.clear()
                if self.hard_stop_enabled and count >= self.tool_stop:
                    raise TurnError("동일 도구 반복 실패로 중단했습니다")
                return f"같은 도구가 {count}번 실패했다. 원인을 확인하고 다른 방법을 사용하라."
        # 부작용이 있는 도구의 같은 반환값은 실제 진행을 나타낼 수도 있다.
        if not result.success or call.name not in {
            "read_file", "search_files", "read_tool_result", "session_search",
            "read_delegation_result", "skill_view", "skills_list",
        }:
            self.history.clear()
            return ""
        signature = json.dumps([*_signature(call), result.content], ensure_ascii=True)
        self.history.append(sha256(signature.encode()).digest())
        recent = list(self.history)
        for period in range(1, min(self.max_period, len(recent) // self.notice_after) + 1):
            pattern = recent[-period:]
            laps = 1
            while laps < self.redirect_after and recent[-(laps+1)*period:-laps*period] == pattern:
                laps += 1
            if laps >= self.notice_after:
                redirect = laps >= self.redirect_after
                if observer := current_turn.get():
                    observer.emit("ToolLoopDetected", period=period, laps=laps, redirect=redirect)
                action = "다른 방법을 택하거나 한계를 밝히고 답하라." if redirect else "기존 결과를 활용하라."
                return f"동일한 {period}개 조회와 결과가 {laps}회 이상 반복됐다. {action}"
        return ""
