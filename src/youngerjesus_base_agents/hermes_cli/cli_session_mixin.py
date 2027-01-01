"""모델을 호출하지 않고 현재 대화와 저장된 세션을 다룬다."""

import shlex
import sys

from ..agent.messages import Answer, DelegationNotice, Question, ReadFile, ToolCall
from ..agent.session_persistence import Conversation
from ..hermes_state import SessionDB
from ..tools.session_search_tool import search
from .cli_output import Output, plain

COMMANDS = "/config · /tools · /memory [pending | approve ID/all | reject ID/all | approval on/off] · /improve [status | run ID | cancel ID | wait] · /benchmark [list | generate | import | inspect | validate | stats | versions] · /curator [status | dry-run | run | consolidate] · /skills usage | history | rollback | pin/unpin | lock/unlock | archive/restore · /experience · /skills [pending | diff ID | approve ID | reject ID | evaluate/optimize ID [벤치폴더]] · /refine [초점] · /review status · /스킬명 질문 · /prompt [refresh] · /agents [log [ID] | steer ID 지시 | stop ID] · /permissions · /yolo · /todo · /context · /compress · /search 검색어 · /search-page 번호 검색어 · /history · /sessions · /new · /resume ID · /exit"


def list_sessions(store: SessionDB, emit: Output = plain) -> None:
    rows = store.list_sessions()
    if not rows:
        emit("meta", "저장된 세션이 없습니다.")
    for session_id, count in rows:
        emit("meta", f"{session_id} · {count}턴")


def show_history(conversation: Conversation, emit: Output = plain) -> None:
    emit("meta", f"세션 {conversation.session_id} · {len(conversation.turns)}턴")
    show_turns(conversation, emit)


def show_turns(conversation: Conversation, emit: Output) -> None:
    for number, turn in enumerate(conversation.turns.values(), 1):
        status = "완료" if isinstance(turn[-1], Answer) else "미완료"
        emit("meta", f"[{number} · {status}]")
        for item in turn:
            if isinstance(item, DelegationNotice):
                emit("meta", f"위임 완료 · {item.delegation_id}")
            elif isinstance(item, Question):
                emit("question", item.text)
            elif isinstance(item, Answer):
                emit("history_answer", item.text)
            elif isinstance(item, (ReadFile, ToolCall)):
                emit("meta", "도구 — " + ("read_file" if isinstance(item, ReadFile) else item.name))


def show_exit_summary(current: Conversation, *, trust_project: bool | None = None, auto_improve: bool = False) -> None:
    """단일 질문의 표준 출력은 답변으로만 유지한다."""
    print(f"세션 ID — {current.session_id}", file=sys.stderr)
    if not current.turns:
        print("빈 세션은 저장되지 않았습니다.", file=sys.stderr)
        return
    scope = current.store.scope
    args = ["agents"]
    if project := getattr(current.store, "explicit_project", None):
        args.extend(["--project-name", project])
    if scope.backend == "live":
        args.extend(["--live", scope.workspace])
    elif scope.backend in {"workspace", "terminal"}:
        args.extend(["--workspace", scope.workspace])
        args.append("--terminal" if scope.backend == "terminal" else "--no-terminal")
    elif scope.backend == "lab":
        args.extend(["--coding-lab", scope.workspace])
    elif scope.backend == "demo":
        args.extend(["--demo", scope.model.removeprefix("demo:")])
    if getattr(current.store, "explicit_route", False):
        provider, _, model = scope.model.rpartition("/")
        args.extend(["--provider", provider or "openai", "--model", model])
    if effort := getattr(current.store, "explicit_effort", None):
        args.extend(["--effort", effort])
    if trust_project is not None:
        args.append("--trust-project-skills" if trust_project else "--no-trust-project-skills")
    if scope.backend == "terminal":
        args.append("--auto-improve" if auto_improve else "--no-auto-improve")
    print("재개 —", shlex.join([*args, "--resume", current.session_id]), file=sys.stderr)


def session_command(line: str, current: Conversation, page_chars: int, emit: Output = plain) -> Conversation:
    parts = line.split()
    match parts:
        case ["/search", _, *_]:
            emit("info", search(current, line.split(maxsplit=1)[1], 1, page_chars))
        case ["/search-page", number, _, *_]:
            try:
                emit("info", search(current, line.split(maxsplit=2)[2], int(number), page_chars))
            except ValueError:
                emit("error", "사용법 — /search-page 페이지번호 검색어")
        case ["/todo"]:
            emit("info", current.todos.render())
        case ["/help"]:
            emit("info", COMMANDS)
        case ["/history"]:
            show_history(current, emit)
        case ["/sessions"]:
            list_sessions(current.store, emit)
        case ["/new" | "/reset"]:
            current = Conversation(current.store)
            emit("info", f"새 세션 {current.session_id}")
        case ["/resume", session_id]:
            try:
                current = Conversation.resume(current.store, session_id)
            except ValueError as error:
                emit("error", f"재개 실패 — {error}")
            else:
                show_history(current, emit)
        case _:
            emit("error", "사용법 — " + COMMANDS)
    return current
