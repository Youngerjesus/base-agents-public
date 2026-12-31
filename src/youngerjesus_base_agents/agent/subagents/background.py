"""한 CLI가 소유하는 비동기 위임. 워커는 완료를 발행하고 부모만 대화를 바꾼다."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from contextvars import Context
from dataclasses import dataclass, field
from queue import Empty, SimpleQueue
from threading import Event, Lock
from uuid import uuid4

from ...tools.registry import InvalidToolArguments
from .registry import ChildControl
from .live_log import describe
from ..turn_observer_lifecycle import TurnObserver, current_turn
from ..turn_usage import summarize
from .batch import Child, execute_and_aggregate


@dataclass
class CallBudget:
    # 사용자 입력마다 하나. 그 입력이 낳은 모든 자동 턴이 같은 잔액을 쓴다.
    available: int
    run: object = None


@dataclass
class Delegation:
    session_id: str
    goals: list[str]
    ids: list[str]
    before: dict
    budget: CallBudget
    reserved: int
    identifier: str = field(default_factory=lambda: "dg-" + uuid4().hex)
    stopped: Event = field(default_factory=Event)
    controls: dict[str, ChildControl] = field(default_factory=dict)
    states: dict = field(default_factory=dict)
    progress: dict = field(default_factory=dict)
    user_controls: list[dict] = field(default_factory=list)
    payload: dict = field(default_factory=dict)
    calls: int = 0


class BackgroundDelegations:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.pool = ThreadPoolExecutor(max_workers=capacity, thread_name_prefix="async-delegate")
        self.jobs: dict[str, Delegation] = {}
        self.completed = SimpleQueue()
        self.budget = CallBudget(0)
        self.wake = None
        self.display = None
        self._writes = Lock()
        self._states = Lock()

    def tool_scope(self, name):
        # 동일한 폴더에서 부모와 여러 묶음의 버전 확인·교체를 직렬화한다.
        return self._writes if name in {"write_file", "patch"} else nullcontext()

    def list_children(self, session_id):
        with self._states:
            return [{"delegation_id": job.identifier, "subagent_id": sid,
                     "goal": goal, "progress": job.progress.get(sid, "준비 중"), "status": job.states.get(sid, "running"), **job.controls[sid].state()}
                    for job in self.jobs.values() if job.session_id == session_id
                    for sid, goal in zip(job.ids, job.goals)]

    def job_for(self, session_id, sid):
        # 접수와 세션 전환은 같은 CLI 스레드에서만 수행한다.
        for job in self.jobs.values():
            if job.session_id == session_id and sid in job.controls:
                return job
        raise InvalidToolArguments("현재 세션의 실행 중인 자식 ID를 지정하세요. list로 확인하세요")

    def control(self, session_id, action, sid, message):
        job = self.job_for(session_id, sid)
        return job.controls[sid].request(action, sid, message)

    def fallback(self, count, child_budget):
        if child_budget <= count:
            return "자동 후속 답변 몫이 부족해 이번 호출에서 결과를 모았습니다."
        if len(self.jobs) >= self.capacity:
            return "백그라운드 묶음 한도에 도달해 이번 호출에서 결과를 모았습니다."
        return None

    def dispatch(self, session_id, children: list[Child], goals, before, resources: ExitStack, registry):
        # 자식별 최댓값과 자동 후속 호출 1회를 선점한다. 잔액은 CLI 스레드만 변경한다.
        from ..iteration_budget import UNLIMITED
        reserved = (0 if self.budget.available == UNLIMITED else
                    sum(child.agent.max_model_calls for child in children) + 1)
        job = Delegation(session_id, goals, [child.identifier for child in children], before, self.budget, reserved)
        for child in children:
            registry_child = child.agent.registry
            control = ChildControl(child.agent.context.lifecycle.run_id, registry_child.cancel_commands)
            registry_child.child_control = job.controls[child.identifier] = control
        origin = current_turn.get()
        if origin:
            origin.tool_event("DelegationDispatched", delegation_id=job.identifier, count=len(children),
                              reserved_calls=reserved)
        observer = origin.delegation(job.identifier, self.display) if origin else TurnObserver(turn_id=job.identifier)
        self.jobs[job.identifier] = job
        owned = resources.pop_all()
        try:
            self.pool.submit(Context().run, self._run, job, children, owned, observer)
        except BaseException:
            self.jobs.pop(job.identifier)
            owned.close()
            raise
        self.budget.available -= reserved
        registry.delegated_calls += reserved
        return {"mode": "background", "status": "dispatched", "delegation_id": job.identifier,
                "count": len(children), "subagent_ids": job.ids, "goals": goals,
                "note": "모든 결과는 현재 턴을 끝낸 뒤 한 번에 도착한다. 독립 작업을 먼저 하고 진행 상황만 짧게 "
                        "답하고 턴을 끝내라. 결과를 기다리며 반복 조회하지 마라."}

    def _run(self, job, children, owned, observer):
        def emit(event, **fields):
            detail = describe(fields["child"] if event == "SubagentEvent" else {"event": event})
            with self._states:
                if detail:
                    job.progress[fields["subagent_id"]] = detail
                if event == "SubagentFinished":
                    job.states[fields["subagent_id"]] = fields["status"]
            observer.tool_event(event, **fields)

        try:
            with owned:
                job.payload = execute_and_aggregate(children, emit=emit, stopped=job.stopped,
                                                    scope=self.tool_scope)
        except (Exception, KeyboardInterrupt):
            # 예외 본문과 경로는 대화·추적에 싣지 않는다.
            job.payload = {"results": [], "status": "interrupted" if job.stopped.is_set() else "failed",
                           "error": "위임 실행을 마치지 못했습니다. 파일 변경을 확인하세요."}
        finally:
            for control in job.controls.values():
                control.close()
            usage = summarize(observer.events)
            job.calls = usage["model_calls"]
            try:
                completed = sum(entry["status"] == "completed" for entry in job.payload.get("results", ()))
                interrupted = sum(entry["status"] == "interrupted" for entry in job.payload.get("results", ()))
                observer.emit("DelegationFinished", count=len(children), completed=completed, interrupted=interrupted,
                              failed=len(children) - completed - interrupted, **usage)
            finally:
                self.completed.put(job)
                if wake := self.wake:
                    wake()

    def take(self, session_id):
        """이벤트 루프에서만 호출한다. 같은 묶음은 한 번만 꺼낼 수 있다."""
        while True:
            try:
                job = self.completed.get_nowait()
            except Empty:
                return None
            if self.jobs.pop(job.identifier, None) is job and job.session_id == session_id:
                if job.reserved:
                    job.budget.available += job.reserved - job.calls
                return job

    def reset(self):
        # 사용 중인 SQLite 연결과 파일은 워커가 먼저 닫는다. 큐에 있던 이전 세션 결과도 폐기한다.
        for job in self.jobs.values():
            job.stopped.set()
            for control in job.controls.values():
                if control.cancel_commands:
                    control.cancel_commands()
        while self.jobs:
            self.jobs.pop(self.completed.get().identifier, None)

    def close(self):
        self.wake = None
        self.reset()
        self.pool.shutdown(wait=True)
