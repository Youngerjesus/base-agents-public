"""한 자식의 실행을 관찰하고 종료 시 부모의 관측자로 돌아간다."""

import sqlite3
from dataclasses import replace
from threading import Event
from time import perf_counter

from ...run_agent import AIAgent
from ...tools.registry import InvalidToolArguments
from ..messages import ToolCall, TurnError
from ..turn_observer_lifecycle import TurnObserver, observe_turn
from ..retry_utils import TransientError
from ..iteration_budget import public_limit
from . import auto_resume, live_log
from .results import result_entry
from ..transcript import Transcript, TranscriptError


def run_single_child(child: AIAgent, message: str, identifier: str, index: int, emit, stopped: Event) -> dict:
    def notify(event, **fields):
        if event in {"SubagentResumeScheduled", "SubagentSteerMissed"}:
            live_log.record(session, {"event": event})
        emit(event, subagent_id=identifier, task_index=index, run_id=session.run_id, **fields)

    partial = ""

    def relay(row, request):
        nonlocal partial
        if row["event"] == "ToolCallRequested" and isinstance(request, ToolCall):
            partial = "\n".join(request.spoken_text()) or partial
        # 요청 객체와 모델이 보낸 호출 ID를 전달하지 않는다.
        live_log.record(session, row)
        notify("SubagentEvent", child=row)
        if stopped.is_set() and row["event"] in {
            "ModelCallCompleted", "ExecutionStarted", "ToolCallCompleted", "ToolCallFailed", "ToolCallSkipped",
        }:
            raise KeyboardInterrupt

    session = child.context.lifecycle
    observer = TurnObserver(on_event=relay, turn_id=identifier)
    answer = ""

    control = child.registry.child_control
    missed = []

    def settle():
        if control and not resuming:
            stopped_here, pending = control.close()
            if stopped_here:
                observer.reason = "interrupted"
            if pending:
                missed.extend(pending)
                notify("SubagentSteerMissed", count=len(pending))
        summary = answer or (partial if observer.reason == "interrupted" else "")
        result = result_entry(observer, child.model.model, summary, index)
        result.update(run_id=session.run_id, resumed=bool(session.prior_run))
        if route := session.options.get("route"):
            result.update(profile=route["profile"], reasoning_effort=route["reasoning_effort"])
        if contract := child.registry.output_contract:
            result.update(schema_valid=contract.valid and result["status"] == "completed",
                          schema_retries=contract.retries, schema_errors=contract.errors)
        if tree := session.options.get("worktree"):
            result["worktree"] = {k: tree[k] for k in ("path", "base")}
        if missed:
            result["missed_steer"] = "\n".join(missed)
        return result

    entry = None
    started = observer.started
    attempts = []
    resuming = False
    try:
        while True:
            resuming = False
            with session.opened(), observe_turn(observer):
                notify("SubagentStarted", max_model_calls=public_limit(min(child.max_model_calls, child.registry.run_settings.max_turns)), resumed=bool(session.prior_run),
                       depth=child.registry.depth, role=session.options.get("role", "leaf"))
                try:
                    if stopped.is_set():
                        raise KeyboardInterrupt
                    log = Transcript(session.path.parent, session.parent, session.options.get("role", "leaf"),
                                     identifier, session.options.get("owner") or "main")
                    with log.run(session.run_id, child_session_id=session.session_id, prior_run=session.prior_run,
                                 automatic=session.automatic, model=child.model.model):
                        answer = child.run_conversation(message, conversation_history=session.history, record=session.record)
                except TranscriptError:
                    observer.reason = "transcript_error"
                    answer = ""
                except TransientError as error:
                    resuming = observer.reason == "api_transient" and auto_resume.can_resume(
                        child, observer, error, len(attempts), stopped, notify)
                except TurnError:
                    pass
                except KeyboardInterrupt:
                    stopped.set()
                    observer.reason = "interrupted"
                    raise
                except Exception:
                    observer.reason = "internal_error"
                finally:
                    entry = settle()
                    session.finish(entry)
            if not resuming:
                break
            attempts.append(entry)
            child = replace(child, max_model_calls=child.max_model_calls - entry["api_calls"])
            auto_resume.advance(session, control)
            observer = TurnObserver(on_event=relay, turn_id=identifier)
            message = auto_resume.CONTINUE
    except (OSError, sqlite3.Error, InvalidToolArguments) as error:
        if isinstance(error, InvalidToolArguments) and not control:
            raise
        # 한 자식의 세션을 열거나 마치지 못해도 형제의 결과는 끝까지 회수한다.
        resuming = False
        observer.reason = "child_session_error"
        answer = ""
        entry = settle()
    finally:
        if entry:
            entry = auto_resume.combine([*attempts, entry])
            entry["duration_seconds"] = perf_counter() - started
            notify("SubagentFinished", status=entry["status"], exit_reason=entry["exit_reason"],
                   api_calls=entry["api_calls"], tokens=entry["tokens"], duration_seconds=entry["duration_seconds"])
    return entry
