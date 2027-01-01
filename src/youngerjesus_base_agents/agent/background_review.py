"""답변을 전달한 뒤 메인 세션과 분리된 AIAgent로 검증된 경험을 검토한다."""

from contextlib import ExitStack, contextmanager
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import partial
import os
from threading import Event, RLock, Thread
from time import perf_counter
from uuid import uuid4

from ..approval.write_approval import PendingStore
from ..run_agent import AIAgent
from ..tools.builtin.files.tool import file_tools
from ..tools.registry import ToolRegistry
from ..tools.skill_manager_tool import register_skill_manage
from ..tools.skills_tool import register_skill_readers
from .context_engine import ContextEngine
from .messages import History, TurnError
from .review_memory import PROMPT as MEMORY_PROMPT, bind_memory
from .review_signals import ReviewScope, ReviewSettings
from .review_skills import ReviewDraft, ReviewGate, evidence_map
from .system_prompt import SystemPrompt
from .turn_observer_lifecycle import TurnObserver, observe_turn
from .turn_usage import summarize


@dataclass
class ReviewRun:
    draft: ReviewDraft
    history: History
    prompt: str
    system: SystemPrompt
    scope: ReviewScope = ReviewScope.SKILLS
    archived: tuple = ()
    identifier: str = field(default_factory=lambda: uuid4().hex)
    cancelled: Event = field(default_factory=Event)
    started: float = field(default_factory=perf_counter)
    events: list[dict] = field(default_factory=list)

    @classmethod
    def capture(cls, chat, parent, focus, scope=ReviewScope.SKILLS):
        turns = chat.completed_ids()
        if not turns:
            raise ValueError("검토할 완료 턴이 없습니다")
        history = deepcopy(chat.context())
        if cp := chat.checkpoint:
            turns = turns[:cp.head] + turns[cp.through:]
        draft = ReviewDraft(chat.session_id, turns[-1], evidence_map(history, turns))
        prompts = []
        if scope.memory:
            prompts.append(MEMORY_PROMPT)
        if scope.skills:
            prompts.append(draft.prompt(chat.todos.snapshot(), focus))
        if scope == ReviewScope.COMBINED:
            prompts.append("기억과 스킬을 둘 다 검토한 뒤 종료하라. 한쪽에 변경이 없어도 다른 쪽을 확인한다.")
        library = getattr(parent.registry, "skills", None) if scope.skills else None
        ledger = library.ledger if library else None
        archived = tuple(name for name, state in ledger.states().items()
                         if state["status"] == "archived") if ledger else ()
        return cls(draft, history, "\n\n".join(prompts), deepcopy(parent.registry.prompt), scope, archived)


@contextmanager
def build_review_agent(parent: AIAgent, run: ReviewRun, settings: ReviewSettings, database, execution_scope):
    from openai import OpenAI

    gate = ReviewGate(parent.registry.gate, run.draft, memory=run.scope.memory)
    with ExitStack() as stack:
        if run.scope.skills:
            original = parent.registry.skills
            registry = stack.enter_context(file_tools(original.root, excluded=gate.excluded, gate=gate))
            if not os.path.samestat(os.fstat(registry.workspace_fd), os.fstat(original.root_fd)):
                raise PermissionError("작업 폴더 변경")
            library = replace(original, root_fd=registry.workspace_fd, tools=set(original.tools))
            library.trusted = original.trusted
            library.disabled = [*original.disabled, *run.archived]
            register_skill_readers(registry, library)
            register_skill_manage(registry, propose=partial(run.draft.stage, library))
        else:
            registry = ToolRegistry(gate=gate)
        if run.scope.memory:
            stack.enter_context(bind_memory(registry, parent.registry, database))
            registry.execution_scope = execution_scope
        registry.prompt = run.system
        context = ContextEngine(parent.context.limits, registry, None)
        # 부모가 먼저 종료하거나 새 질문을 받아도 전송 자원을 함께 닫지 않는다.
        client = parent.model.client
        import httpx
        if isinstance(client, httpx.Client):
            connection = httpx.Client(base_url=client.base_url, headers=client.headers, follow_redirects=False)
            if hasattr(client, "max_output"):
                connection.max_output = client.max_output
        else:
            connection = OpenAI(api_key=client.api_key, base_url=client.base_url, max_retries=0,
                                http_client=httpx.Client(follow_redirects=False))
        with connection as isolated:
            model = replace(parent.model, registry=registry, client=isolated)
            yield AIAgent(model, settings.max_iterations, parent.trace, registry, context,
                          parent.max_identical_failures)


class BackgroundReview:
    """검토 취소와 기억 쓰기·스킬 제안 공개는 같은 잠금으로 순서를 정한다."""

    def __init__(self, parent, settings, store: PendingStore | None, publish, database):
        self.parent = parent
        self.settings = settings
        self.store = store
        self.publish = publish
        self.database = database
        self.scope = None
        self.last_result = None
        self.lock = RLock()
        self.current = None
        self.status = "idle"
        self.thread = None

    @contextmanager
    def _execution_scope(self, run, name):
        if name != "memory":
            yield
            return
        # 승인 대기 생성과 파일 저장 모두 포함한다. 모델 응답을 기다리는 동안에는 잡지 않는다.
        with self.lock:
            if self.current is not run:
                raise TurnError("검토 취소")
            yield

    def start(self, chat, focus="", *, manual=False, scope=ReviewScope.SKILLS):
        with self.lock:
            if self.current:
                return False
            if (scope.skills and self.store is None) or (scope.memory and not self.parent.registry.memory_store):
                raise ValueError("검토 권한이 없습니다")
            run = ReviewRun.capture(chat, self.parent, focus, scope)
            self.scope = scope
            self.last_result = None
            self.current = run
            self.status = "running"
            self.thread = Thread(target=self._run, args=(run,), daemon=True, name="bg-review")
            try:
                self._emit(run, event="ReviewStarted", trigger="manual" if manual else "auto",
                           model=self.parent.model.model, max_model_calls=self.settings.max_iterations)
                self.thread.start()
            except (OSError, RuntimeError):
                self.current = None
                self.status = "failed"
                raise ValueError("백그라운드 검토를 시작하지 못했습니다")
            return True

    def _emit(self, run, **row):
        event = dict(row, turn_id=run.identifier, seq=len(run.events) + 1, purpose="review", scope=run.scope,
                     review_id=run.identifier, session_id=run.draft.session_id, parent_turn_id=run.draft.turn_id)
        run.events.append(event)
        if event["event"] == "ReviewFinished":
            self.last_result = event
        self.publish(event)

    def _observe(self, run, row, request):
        with self.lock:
            if run.cancelled.is_set():
                raise TurnError("검토 취소")
            self._emit(run, **row)

    def cancel(self):
        with self.lock:
            if run := self.current:
                run.cancelled.set()
                self._finish(run, "cancelled")

    def _finish(self, run, status, error=None):
        self.status = status
        self.current = None
        writes = [row["status"] for row in run.events if row["event"] == "MemoryWrite"]
        memory_ids = {row["tool_id"] for row in run.events if row.get("tool") == "memory"}
        failures = sum(row["event"] in {"ToolCallFailed", "ToolCallSkipped"} and row["tool_id"] in memory_ids
                       for row in run.events)
        details = dict(memory_failed=failures, memory_saved=writes.count("saved"), memory_pending=writes.count("pending"),
                       memory_unchanged=writes.count("unchanged"))
        if status == "proposed":
            details["operations"] = [{"action": op["action"], "name": op["name"]}
                                     for op in run.draft.proposal.operations]
        self._emit(run, event="ReviewFinished", status=status, error=error, **details,
                   duration_seconds=perf_counter() - run.started, **summarize(run.events))

    def _run(self, run):
        observer = TurnObserver(on_event=partial(self._observe, run), turn_id=run.identifier)
        try:
            if run.cancelled.is_set():
                return
            with build_review_agent(self.parent, run, self.settings, self.database,
                                    partial(self._execution_scope, run)) as agent, observe_turn(observer):
                from .transcript import Transcript
                log = Transcript(self.database.parent, run.draft.session_id, "review", run.identifier, "main")
                with log.run(run.identifier, parent_turn_id=run.draft.turn_id):
                    agent.run_conversation(run.prompt, conversation_history=run.history, record=run.draft.record)
            with self.lock:
                if self.current is not run:
                    return
                if proposal := run.draft.proposal:
                    self.store.save(run.identifier, proposal)
                    self._finish(run, "proposed")
                elif any(row.get("tool") == "skill_manage" for row in run.events):
                    self._finish(run, "failed", "변경안 검증 실패")
                elif any(row["event"] == "MemoryWrite" and row["status"] != "unchanged" for row in run.events):
                    self._finish(run, "reviewed")
                elif any(row.get("tool") == "memory" for row in run.events) and not any(
                    row["event"] == "MemoryWrite" for row in run.events
                ):
                    self._finish(run, "failed", "기억 변경 실패")
                else:
                    self._finish(run, "no_change")
        except Exception as error:
            with self.lock:
                if self.current is not run:
                    return
                status = "budget_exhausted" if observer.reason == "model_call_limit" else "failed"
                reason = "제안 저장" if observer.reason == "final_answer" else observer.reason
                self._finish(run, status, f"{reason} · {type(error).__name__}")
