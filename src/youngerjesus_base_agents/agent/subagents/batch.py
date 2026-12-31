"""동기·비동기 위임이 같은 자식 실행과 결과 취합 경로를 쓴다."""

from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from contextvars import copy_context
from dataclasses import dataclass
from queue import SimpleQueue
from threading import Event, Lock
from time import perf_counter

from ...run_agent import AIAgent
from ..turn_observer_lifecycle import current_turn
from .child_run import run_single_child


@dataclass
class Child:
    index: int
    identifier: str
    message: str
    agent: AIAgent
    resources: ExitStack

    def run(self, emit, stopped: Event):
        # 부모의 ExitStack도 미시작 자식의 자원을 회수한다. 실행한 자식은 종료 즉시 닫는다.
        with self.resources:
            return run_single_child(self.agent, self.message, self.identifier, self.index, emit, stopped)


def _run_children_parallel(children: list[Child], emit, stopped, scope) -> list[dict]:
    # CLI 출력과 추적의 순번 부여는 한 스레드에서 한다. 각 완료 신호는 그 자식의 마지막 사건 뒤에 온다.
    inbox = SimpleQueue()
    writes = Lock()

    def relay(event, **fields):
        inbox.put((event, fields))

    def tool_scope(name):
        # 동일 파일에 대한 두 편집의 버전 확인과 게시가 서로 교차하지 않도록 한다.
        return writes if name in {"write_file", "patch"} else nullcontext()

    results = []
    pool = ThreadPoolExecutor(max_workers=len(children), thread_name_prefix="subagent")
    try:
        for child in children:
            child.agent.registry.execution_scope = scope or tool_scope
            job = pool.submit(copy_context().run, child.run, relay, stopped)
            job.add_done_callback(inbox.put)
        while len(results) < len(children):
            item = inbox.get()
            if isinstance(item, Future):
                results.append(item.result())
            else:
                event, fields = item
                emit(event, **fields)
    except BaseException:
        stopped.set()
        raise
    finally:
        # 중단 시 진행 중이던 호출의 종료까지 관측해야 토큰과 종료 상태가 남는다.
        pool.shutdown(wait=True, cancel_futures=stopped.is_set())
        while not inbox.empty():
            item = inbox.get()
            if not isinstance(item, Future):
                event, fields = item
                emit(event, **fields)
    return sorted(results, key=lambda row: row["task_index"])


def execute_and_aggregate(children: list[Child], *, emit=None, stopped=None, scope=None) -> dict:
    parent = current_turn.get()

    def relay(event, **fields):
        if parent:
            parent.tool_event(event, **fields)

    emit = emit or relay
    stopped = stopped or Event()
    if len(children) == 1:
        if scope:
            children[0].agent.registry.execution_scope = scope
        return {"results": [children[0].run(emit, stopped)]}
    start = perf_counter()
    results = _run_children_parallel(children, emit, stopped, scope)
    return {"results": results, "total_duration_seconds": perf_counter() - start}
