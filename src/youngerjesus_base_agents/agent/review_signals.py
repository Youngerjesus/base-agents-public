"""기억은 질문 단위, 스킬은 메인 루프 반복 단위로 검토한다."""

from dataclasses import dataclass
from enum import StrEnum
from itertools import pairwise

from .messages import DelegationNotice, ToolCall, ToolErrorType, ToolResult


class ReviewScope(StrEnum):
    MEMORY = "memory"
    SKILLS = "skills"
    COMBINED = "combined"

    @property
    def memory(self):
        return self != self.SKILLS

    @property
    def skills(self):
        return self != self.MEMORY


@dataclass(frozen=True)
class ReviewSettings:
    enabled: bool
    max_iterations: int
    interval: int
    memory_interval: int = 0

    def __post_init__(self):
        if type(self.enabled) is not bool or type(self.max_iterations) is not int or self.max_iterations < 1:
            raise ValueError("background_review에는 enabled 불리언과 양수 max_iterations가 필요합니다")
        if type(self.interval) is not int or self.interval < 0:
            raise ValueError("skills.creation_nudge_interval은 0 이상의 정수여야 합니다")
        if type(self.memory_interval) is not int or self.memory_interval < 0:
            raise ValueError("memory.nudge_interval은 0 이상의 정수여야 합니다")


@dataclass
class ReviewSignals:
    settings: ReviewSettings
    iterations: int = 0
    turns: int = 0
    memory_due: bool = False
    tool: str | None = None

    def restore(self, chat):
        """압축 전 이력까지 포함해 마지막 memory 실행 이후의 질문 수를 복원한다."""
        if not self.settings.enabled or not self.settings.memory_interval:
            return
        for turn in chat.turns.values():
            self.begin_turn(automatic=isinstance(turn[0], DelegationNotice))
            for call, result in pairwise(turn):
                if (isinstance(call, ToolCall) and call.name == "memory"
                        and isinstance(result, ToolResult) and result.call_id == call.call_id
                        and result.error_type in (None, ToolErrorType.MEMORY_WRITE_FAILED)):
                    self.turns = 0
                    break
        self.memory_due = False

    def begin_turn(self, *, automatic=False):
        self.tool = None
        self.memory_due = False
        if not automatic and self.settings.enabled and self.settings.memory_interval:
            self.turns += 1
            if self.turns >= self.settings.memory_interval:
                self.memory_due = True
                self.turns = 0

    def observe(self, row):
        match row["event"]:
            case "ModelCallStarted" if row.get("purpose") != "summary":
                self.iterations += 1
            case "ToolCallRequested":
                self.tool = row["tool"]
            case "ExecutionStarted":
                if self.tool == "skill_manage":
                    self.iterations = 0
                elif self.tool == "memory":
                    # 턴 시작에 결정한 이번 검토는 유지하고 다음 주기만 초기화한다.
                    self.turns = 0
            case "ToolCallFailed" | "ToolCallCompleted" | "ToolCallSkipped":
                self.tool = None

    def due(self) -> ReviewScope | None:
        skills = self.settings.enabled and 0 < self.settings.interval <= self.iterations
        if self.memory_due:
            return ReviewScope.COMBINED if skills else ReviewScope.MEMORY
        return ReviewScope.SKILLS if skills else None
