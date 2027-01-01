"""한 턴의 사건만 관측한다. 원본 대화와 모델이 보낸 식별자는 파일에 쓰지 않는다."""

from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import json
from threading import Lock
from time import perf_counter
from typing import TextIO
from uuid import uuid4

from ..tools.toolsets import KNOWN
from .verification_stop import LabVerification
from .messages import FileResult, ReadFile, ToolCall, ToolResult


_trace_lock = Lock()


def write_event(stream: TextIO, row: dict):
    # 검토·위임 워커와 부모가 같은 JSONL에 기록한다.
    with _trace_lock:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stream.flush()


type EventHandler = Callable[[dict, ReadFile | ToolCall | None], None]


@dataclass
class TurnObserver:
    stream: TextIO | None = None
    on_event: EventHandler | None = None
    turn_id: str = field(default_factory=lambda: uuid4().hex)
    started: float = field(default_factory=perf_counter)
    events: list[dict] = field(default_factory=list)
    _requests: dict[tuple[str, str], int] = field(default_factory=dict, repr=False)
    _usage: tuple[int, int] | None = None
    cached_tokens: int | None = None
    _route: tuple | None = None
    _purpose: str = "answer"
    cache_writes: int = 0
    _model_id: int = 0
    _tool_id: int = 0
    lab: LabVerification | None = None
    reason: str = "model_error"
    control: object = None

    def emit(self, event: str, *, request: ReadFile | ToolCall | None = None, **fields) -> None:
        row = dict(turn_id=self.turn_id, seq=len(self.events) + 1, event=event, **fields)
        if event in ("ModelCallCompleted", "ModelCallFailed", "ApiRetry", "ProviderSwitched",
                     "ContextCompressed", "SubagentStarted", "SubagentFinished", "MainResponseSuperseded",
                     "ResponseContinuation", "DelegationDispatched", "SubagentSteerMissed"):
            from .transcript import record
            record(event, **fields)
        if self.stream is not None:
            write_event(self.stream, row)
        self.events.append(row)
        if self.on_event is not None:
            self.on_event(row, request)

    @property
    def last_usage(self) -> tuple[int, int, int | None] | None:
        return (*self._usage, self.cached_tokens) if self._usage else None

    def start_model(self, number: int, *, summary: bool = False) -> None:
        self._model_id = number
        self._purpose = "summary" if summary else "answer"
        self._route = None
        self.cache_writes = 0
        self._usage = None
        self.cached_tokens = None
        self.reason = "model_error"
        self.emit("ModelCallStarted", model_id=number, **({"purpose": "summary"} if summary else {}))

    def route(self, provider, model, price, actor):
        self._route = (provider, model, price, actor)

    def record_usage(self, inputs: int, outputs: int, cached: int | None = None) -> None:
        self._usage = inputs, outputs
        self.cached_tokens = cached

    def end_model(self, decision: str | None) -> None:
        inputs, outputs = self._usage or (None, None)
        details = {}
        if self._route:
            from .usage_pricing import estimate
            provider, model, price, actor = self._route
            details = dict(provider=provider, model=model, usage_purpose=self._purpose, actor=actor,
                           cache_write_tokens=self.cache_writes,
                           estimated_usd=estimate(price, inputs, outputs, self.cached_tokens, self.cache_writes))
        self.emit("ModelCallCompleted" if decision else "ModelCallFailed", **details,
                  model_id=self._model_id, decision=decision, input_tokens=inputs, output_tokens=outputs,
                  cached_tokens=self.cached_tokens)

    def start_tool(self, request: ReadFile | ToolCall) -> None:
        self.reason = "tool_error"
        self._tool_id += 1
        if isinstance(request, ReadFile):
            name, args = "read_file", {"path": str(request.path)}
        else:
            name, args = request.name, request.arguments
        key = (name, json.dumps(args, sort_keys=True))
        previous = self._requests.get(key)
        self._requests.setdefault(key, self._tool_id)
        self.emit("ToolCallRequested", request=request, model_id=self._model_id, tool_id=self._tool_id,
                  tool=name if name in KNOWN else "unknown",
                  repeat_of=previous)

    def delegation(self, identifier, on_event):
        # 앞선 턴의 사건·콜백은 보유하지 않는다. 원래 도구 번호만 함께 보여 준다.
        return TurnObserver(self.stream, on_event, turn_id=identifier, _tool_id=self._tool_id)

    def tool_event(self, event, **fields):
        self.emit(event, tool_id=self._tool_id, **fields)

    def end_tool(self, request: ReadFile | ToolCall, result: FileResult | ToolResult | None, *,
                 builtin: bool = False) -> None:
        event = "ToolCallFailed" if result is None else "ToolCallCompleted"
        error = "tool_error" if result is None else None
        if isinstance(result, ToolResult) and not result.success:
            error = result.error_type
            event = "ToolCallSkipped" if error.skipped else "ToolCallFailed"
        self.emit(event, request=request, tool_id=self._tool_id, error_type=error)
        if error:
            return

        if not builtin or not isinstance(request, ToolCall) or not isinstance(result, ToolResult):
            return
        if request.name in {"terminal", "process", "process_manage"}:
            data = json.loads(result.content)
            self.emit("CommandResult", tool_id=self._tool_id, status=data["status"],
                      exit_code=data["exit_code"], truncated=data["truncated"])
        if self.lab and request.name == "write_file":
            self.lab.changed()
        if request.name == "run_tests":
            data = json.loads(result.content)
            suite = request.arguments["suite"]
            if self.lab:
                self.lab.observe(suite, data["passed"], data["total"])
            self.emit("LabTests", suite=suite, passed=data["passed"], total=data["total"])
        if request.name == "todo_list":
            data = json.loads(result.content)
            counts = {status: sum(t["status"] == status for t in data["todos"])
                      for status in ("pending", "in_progress", "completed", "cancelled")}
            self.emit("TodoSnapshot", revision=data["revision"], **counts)

    def finish(self, task_success: bool | None) -> dict:
        from .turn_usage import summarize

        if self.lab and (self.lab.checks or self.lab.writes):
            self.emit("LabVerification", **self.lab.report())
        metrics = summarize(self.events)
        metrics.update(duration_seconds=perf_counter() - self.started,
                       termination_reason=self.reason, task_success=task_success)
        completed = self.reason in {"final_answer", "compressed", "nothing_to_compress", "compression_skipped"}
        self.emit("TurnCompleted" if completed else "TurnFailed", **metrics)
        return metrics


# SDK와 도구 실행기가 같은 관측자를 보되 대화 이력·모델 요청에는 넣지 않는다.
current_turn: ContextVar[TurnObserver | None] = ContextVar("current_turn", default=None)


@contextmanager
def observe_turn(observer: TurnObserver):
    token = current_turn.set(observer)
    try:
        yield
    finally:
        current_turn.reset(token)
