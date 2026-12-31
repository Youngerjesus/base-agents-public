"""등록된 도구를 실행하고 같은 요청 ID의 결과를 반환한다."""

import json

from ..approval.gate import Refused
from ..tools.memory_tool_store import MemoryWriteError
from ..tools.builtin.files.tool import read_file_tool
from ..tools.skill_manager_batch import SkillWriteError
from ..tools.registry import InvalidToolArguments, ToolRegistry, UnknownTool
from .messages import FileResult, ReadFile, ToolCall, ToolErrorType, ToolResult, TurnError


def execute_tool_call(
    request: ReadFile | ToolCall, registry: ToolRegistry | None = None,
) -> FileResult | ToolResult:
    if isinstance(request, ReadFile):
        if registry is not None:
            raise TurnError("실모드에서 대역용 파일 요청을 실행할 수 없습니다")
        try:
            return FileResult(request.call_id, read_file_tool(request.path))
        except (OSError, UnicodeError) as error:
            raise TurnError(
                f"파일 읽기 실패 [{request.call_id}] {request.path} ({error})"
            ) from error

    if registry is None:
        raise TurnError("사용할 도구가 등록되지 않았습니다")
    try:
        content = registry.execute(request.name, request.arguments)
    except Refused as error:
        code, reason = {
            "deny": (ToolErrorType.USER_DENIED, "사용자가 거부했습니다."),
            "timeout": (ToolErrorType.APPROVAL_TIMEOUT, "승인 시간이 지났습니다."),
            "unavailable": (ToolErrorType.APPROVAL_UNAVAILABLE, "대화형 승인을 받을 수 없습니다."),
            "changed": (ToolErrorType.APPROVAL_CHANGED, "승인 중 대상이 변경됐습니다."),
            "previous_refusal": (ToolErrorType.USER_DENIED, "이 턴에서 거부된 작업과 충돌합니다."),
        }.get(error.cause, (ToolErrorType.USER_DENIED, "승인이 취소됐습니다."))
        return ToolResult(request.call_id, reason + " 실행하지 않았습니다. 다른 도구로도 재시도하지 말고 "
                          "허용된 작업만 수행한 뒤 제한을 보고하세요.", code)
    except FileNotFoundError:
        return ToolResult(request.call_id, "파일 또는 폴더가 없습니다. 경로를 확인하세요.",
                          ToolErrorType.FILE_NOT_FOUND)
    except UnknownTool:
        return ToolResult(request.call_id, "미등록 도구입니다. 제공된 도구 목록에서 선택하세요.",
                          ToolErrorType.UNKNOWN_TOOL)
    except MemoryWriteError as error:
        message = json.dumps({"error": str(error), **error.details}, ensure_ascii=False)
        return ToolResult(request.call_id, message, ToolErrorType.MEMORY_WRITE_FAILED)
    except SkillWriteError as error:
        return ToolResult(request.call_id, str(error), ToolErrorType.SKILL_WRITE_FAILED)
    except InvalidToolArguments as error:
        return ToolResult(request.call_id, f"{error}. 도구 명세에 맞게 인자를 수정하세요.",
                          ToolErrorType.INVALID_ARGUMENTS)
    except (PermissionError, ValueError) as error:
        raise TurnError(f"도구 실행 거부 [{request.call_id}] {request.name} ({error})") from error
    except Exception as error:
        raise TurnError(f"도구 실행 실패 [{request.call_id}] {request.name} ({type(error).__name__})") from error
    if not registry.is_builtin(request.name):
        return ToolResult(request.call_id, content)
    if request.name in {"web_search", "web_extract"} and not json.loads(content)["success"]:
        return ToolResult(request.call_id, content, ToolErrorType.WEB_FAILED)
    if request.name == "execute_code" and json.loads(content)["status"] != "ok":
        return ToolResult(request.call_id, content, ToolErrorType.CODE_FAILED)
    if request.name == "delegate_task" and any(r["status"] != "completed" for r in json.loads(content).get("results", ())):
        return ToolResult(request.call_id, content, ToolErrorType.SUBAGENT_FAILED)
    return ToolResult(request.call_id, content)


def execute_concurrent(calls, registry, guardrails):
    """파일·웹 I/O를 분산한다. 완료 순서와 무관하게 요청 순서로 호출자에게 돌려준다."""
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import nullcontext
    from contextvars import copy_context
    from dataclasses import replace

    from .tool_dispatch_helpers import WRITES
    from .turn_observer_lifecycle import TurnObserver, observe_turn

    def worker(call):
        local = TurnObserver()
        with observe_turn(local):
            try:
                result = guardrails.before_call(call) or execute_tool_call(call, files)
            except TurnError as error:
                result = error
        # 호출 ID·순번 부여와 출력, SQLite 쓰기는 원래 스레드에서만 한다.
        return result, [{"event": row["event"], "fields": {
            k: v for k, v in row.items() if k not in {"event", "turn_id", "seq", "tool_id"}
        }} for row in local.events]

    # 부모와 다른 자식의 쓰기 잠금은 구간 전체가 공유한다. 내부 경로 충돌은 계획에서 분리했다.
    writing = any(call.name in WRITES for call in calls)
    scope = registry.execution_scope("write_file") if writing else nullcontext()
    files = replace(registry, execution_scope=nullcontext)
    with scope:
        if registry.child_control:
            registry.child_control.check()
        pool = ThreadPoolExecutor(max_workers=min(registry.parallel_workers, len(calls)),
                                  thread_name_prefix="hermes-tool")
        try:
            jobs = [pool.submit(copy_context().run, worker, call) for call in calls]
            return [job.result() for job in jobs]
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
