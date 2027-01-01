"""같은 호출 ID에 성공, 실패 또는 반복 생략 결과 하나를 연결한다."""

from collections.abc import Callable
import json

from ..tools.skills_tool_dedup import dedup_skill_view
from ..tools.registry import ToolRegistry
from .messages import History, ReadFile, Recorder, ToolCall, ToolErrorType, TurnError
from .subdirectory_hints import attach_hints
from .tool_dispatch_helpers import plan_tool_batch_segments
from .tool_executor import execute_concurrent, execute_tool_call
from .tool_guardrails import ToolGuardrails
from .turn_observer_lifecycle import current_turn
from .turn_tool_validation import validate_tool_call
from .turn_overflow import exceeded
from . import transcript


def run_tool_round(
    history: History, request: ReadFile | ToolCall, trace: Callable[[str], None],
    registry: ToolRegistry | None, guardrails: ToolGuardrails | None, *, record: Recorder | None = None, batch_size=1,
    outcome=None, already_recorded=False,
) -> History:
    if record and not already_recorded:
        record(request)
    if isinstance(request, ReadFile):
        trace(f"파일 읽기 요청 [{request.call_id}] {request.path}")
        result = execute_tool_call(request, registry)
        if record:
            record(result)
        trace(f"파일 읽기 완료 [{result.call_id}]")
        return history + (request, result)

    if guardrails is None:
        raise TurnError("사용할 도구가 등록되지 않았습니다")
    hidden = request.name in {"memory", "skill_manage", "delegate_task", "read_delegation_result",
                              "read_tool_result", "execute_code", "tool_call", "tool_search", "tool_describe",
                              "web_search", "web_extract"}
    args = "" if hidden else json.dumps(request.arguments, ensure_ascii=False)
    trace(f"{request.name} 요청 [{request.call_id}] {args}")
    result = guardrails.before_call(request)
    if result is None:
        result = outcome if outcome is not None else execute_tool_call(request, registry)
        transcript.record("ToolOutput", result=result)
        if registry and registry.is_builtin(request.name) and registry.reports and (
                result.success or result.error_type == ToolErrorType.SUBAGENT_FAILED):
            if request.name == "delegate_task":
                result = registry.reports.fit(history, request, result)
            elif request.name == "read_delegation_result":
                result = registry.reports.fit_page(history, request, result)
        result = guardrails.after_call(request, result)
        if guardrails.progress:
            registry.loop_notice = guardrails.progress.observe(request, result)
    if registry:
        if registry.is_builtin(request.name):
            result = dedup_skill_view(registry, history, request, result)
            result = attach_hints(registry, history, request, result)
        if registry.result_budget:
            budget = registry.result_budget
            try:
                result = budget.fit(request, result, batch_size=batch_size)
            except TurnError as error:
                full = history + (request, result)
                if budget.engine.measure(full) > budget.engine.limits.budget:
                    raise TurnError(f"{error}. {exceeded(budget.engine, full, source='storage')}") from error
                raise
    if record:
        record(result)
    if result.success:
        trace(f"{request.name} 완료 [{result.call_id}]")
    else:
        status = "실행 생략" if result.error_type.skipped else "실패"
        detail = "" if request.name in {"memory", "delegate_task", "execute_code"} else f" — {result.content}"
        trace(f"{request.name} {status} [{result.call_id}] {result.error_type}{detail}")
    return history + (request, result)


def run_tool_batch(history, calls, trace, registry, guardrails, used_ids, record, *, nested=False):
    observer = current_turn.get()
    # 압축된 과거 호출과 같은 ID도 재사용할 수 없다. 전체 검증 뒤에만 실행한다.
    for call in calls:
        try:
            if call.call_id in used_ids:
                raise TurnError(f"중복 도구 호출 ID [{call.call_id}]")
            if isinstance(call, ToolCall):
                validate_tool_call(call, history)
        except TurnError:
            # 이전 턴과 ID가 충돌한 요청도 미완료 이력과 도구 실패 추적에는 남긴다.
            if observer:
                observer.start_tool(call)
                observer.end_tool(call, None)
            if record:
                record(call)
            raise
        used_ids.add(call.call_id)
    if observer and len(calls) > 1:
        observer.emit("ToolBatchStarted", count=len(calls))
    from .iteration_budget import UNLIMITED
    from .interrupt_control import poll_stop
    for segment in plan_tool_batch_segments(calls, registry):
        poll_stop()
        if registry and registry.run_budget:
            registry.run_budget.check()
        if registry and registry.child_control:
            registry.child_control.check()
        parallel = len(segment) > 1
        if observer and len(calls) > 1:
            observer.emit("ToolSegment", mode="parallel" if parallel else "sequential",
                          count=len(segment), offset=segment[0].batch_index)
        if parallel:
            # 첫 요청에 제공자 전체 호출 목록이 있다. 저장 실패 시 제출도 하지 않는다.
            if record:
                record(segment[0])
            outcomes = execute_concurrent(segment, registry, guardrails)
        for index, call in enumerate(segment):
            if not nested and isinstance(call, ToolCall) and registry and registry.discovery:
                from .deferred_execution import dispatch
                handled = dispatch(history, call, trace, registry, guardrails, used_ids, record)
                if handled is not None:
                    history = handled
                    continue
            if observer:
                observer.start_tool(call)
            reserved = registry.delegated_calls if registry else 0
            try:
                result = None
                if parallel:
                    result, events = outcomes[index]
                    if observer:
                        for event in events:
                            observer.tool_event(event["event"], **event["fields"])
                    if isinstance(result, BaseException):
                        raise result
                history = run_tool_round(history, call, trace, registry, guardrails, record=record,
                                         batch_size=len(calls), outcome=result,
                                         already_recorded=parallel and index == 0)
            except (Exception, KeyboardInterrupt):
                if observer:
                    observer.end_tool(call, None)
                raise
            if registry and registry.remaining_calls != UNLIMITED:
                registry.remaining_calls -= registry.delegated_calls - reserved
            if observer:
                builtin = bool(registry and isinstance(call, ToolCall) and registry.is_builtin(registry.resolve_name(call.name)))
                observer.end_tool(call, history[-1], builtin=builtin)
    return history
