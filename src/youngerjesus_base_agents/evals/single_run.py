"""모델이 볼 수 없는 기대 답변으로 형식이 정해진 과제만 채점한다."""

from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
import tomllib
from typing import TextIO

from ..agent.transcript import main_run, TranscriptError
from ..agent.messages import DelegationNotice, TurnError
from ..agent.session_persistence import Conversation
from ..agent.turn_observer_lifecycle import EventHandler, TurnObserver, observe_turn
from ..agent.verification_stop import LabVerification
from ..run_agent import AIAgent


@dataclass(frozen=True)
class Task:
    question: str | DelegationNotice
    expected_answer: str | None = None

    @classmethod
    def load(cls, path: Path) -> "Task":
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        if (set(data) - {"question", "expected_answer"} or "question" not in data
                or any(not isinstance(value, str) or not value.strip() for value in data.values())):
            raise ValueError("과제에는 문자열 question과 선택 항목 expected_answer만 사용하세요")
        return cls(**data)


@dataclass(frozen=True)
class RunResult:
    answer: str | None
    error: str | None
    metrics: dict


def single_run(
    agent: AIAgent, task: Task, model: str, stream: TextIO | None, *,
    on_event: EventHandler | None = None, conversation: Conversation | None = None, control=None,
) -> RunResult:
    observer = TurnObserver(stream, on_event, control=control)
    if conversation and conversation.store.scope.backend == 'lab':
        observer.lab = LabVerification()
    fields = {"session_id": conversation.session_id} if conversation else {}
    if hasattr(agent.model, "provider"):
        fields["provider"] = agent.model.provider
    if isinstance(task.question, DelegationNotice):
        fields.update(source="async_delegation", delegation_id=task.question.delegation_id)
    from ..agent.iteration_budget import public_limit
    observer.emit("TurnStarted", model=model, max_model_calls=public_limit(agent.max_model_calls), **fields)
    answer = error = None
    # 도구가 만든 새 목록은 이번 턴에서만 먼저 보인다. 최종 답변까지 저장해야 확정된다.
    if conversation:
        committed = conversation.todos
        conversation.todos = replace(committed)
    with observe_turn(observer):
        try:
            with main_run(conversation, observer):
                answer = agent.run_conversation(
                    task.question,
                    conversation_history=conversation.context() if conversation else (),
                    record=partial(conversation.record, observer.turn_id) if conversation else None,
                )
        except TranscriptError as exc:
            observer.reason = "transcript_error"
            answer, error = None, str(exc)
        except TurnError as exc:
            error = str(exc)
        except KeyboardInterrupt:
            observer.reason = "interrupted"
            observer.finish(False)
            raise
        except Exception:
            observer.reason = "internal_error"
            observer.finish(False)
            raise
        finally:
            if conversation and answer is None:
                conversation.todos = committed
    if conversation and any(row["event"] == "ModelCallStarted" for row in observer.events):
        conversation.last_usage = observer.last_usage
    success = None if task.expected_answer is None else answer == task.expected_answer
    return RunResult(answer, error, observer.finish(False if error is not None else success))
