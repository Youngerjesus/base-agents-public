"""모델과 실행 설정을 묶어 CLI와 Python에서 같은 루프를 사용한다."""

from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass

from .agent import conversation_loop
from .agent.transcript import Transcript
from .agent.context_engine import ContextEngine
from .agent.messages import DelegationNotice, History, Model, Recorder
from .tools.registry import ToolRegistry
from .paths import project_home


@dataclass(frozen=True)
class AIAgent:
    model: Model
    max_model_calls: int
    trace: Callable[[str], None] = print
    registry: ToolRegistry | None = None
    context: ContextEngine | None = None
    max_identical_failures: int | None = None
    project_name: str | None = None
    transcript: Transcript | None = None

    def __post_init__(self):
        if self.project_name is not None:
            if self.transcript is None:
                object.__setattr__(self, "transcript", Transcript.for_project(self.project_name))
            elif self.transcript.profile != project_home(self.project_name):
                raise ValueError("프로젝트와 상세 기록 위치가 다릅니다")

    def run_conversation(
        self, user_message: str | DelegationNotice, *, conversation_history: History = (), record: Recorder | None = None,
    ) -> str:
        """완료한 대화가 있으면 이어서 한 턴을 실행한다."""
        try:
            with self.transcript.run() if self.transcript else nullcontext():
                return conversation_loop.run_conversation(
                    user_message, self.model, max_model_calls=self.max_model_calls, trace=self.trace,
                    max_identical_failures=self.max_identical_failures,
                    registry=self.registry, conversation_history=conversation_history, record=record, context=self.context,
                )
        finally:
            if self.registry and self.registry.skills:
                self.registry.skills.invocation = self.registry.skills.requested = ""
            if self.registry and self.registry.gate:
                self.registry.gate.state.end_turn()
            if self.registry and self.registry.finish_turn:
                self.registry.finish_turn()
