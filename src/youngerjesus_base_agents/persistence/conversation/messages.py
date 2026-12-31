"""메시지 한 건씩 저장하고 턴별 순서대로 복원한다."""

from dataclasses import asdict
import json
from pathlib import Path
import sqlite3

from ...agent.messages import Answer, DelegationNotice, FileResult, Message, Question, Steer, ReadFile, ToolCall, ToolResult

_TYPES = {kind.__name__: kind for kind in (Question, Steer, DelegationNotice, Answer, ReadFile, FileResult, ToolCall, ToolResult)}


def append(db: sqlite3.Connection, session_id: str, turn_id: str, message: Message) -> None:
    data = asdict(message)
    if isinstance(message, Answer) and not message.tool_summary:
        data = {"text": message.text}
    if isinstance(message, ReadFile):
        data["path"] = str(message.path)
    db.execute(
        "INSERT INTO messages(session_id, turn_id, kind, payload) VALUES (?, ?, ?, ?)",
        (session_id, turn_id, type(message).__name__, json.dumps(data, ensure_ascii=False)),
    )


def decode(kind: str, payload: str) -> Message:
    try:
        data = json.loads(payload)
        if kind == "ReadFile":
            data["path"] = Path(data["path"])
        if kind == "ToolCall":
            data["output_items"] = tuple(data["output_items"])
        item = _TYPES[kind](**data)
        if isinstance(item, Answer) and (
            not all(isinstance(x, str) for x in (item.tool_summary, item.keep_from))
            or bool(item.tool_summary.strip()) != bool(item.keep_from)
        ):
            raise ValueError("잘못된 도구 요약")
        return item
    except (TypeError, KeyError, ValueError) as exc:
        raise ValueError("세션 메시지를 복원할 수 없습니다") from exc


def load(db: sqlite3.Connection, session_id: str) -> dict[str, list[Message]]:
    turns = {}
    rows = db.execute(
        "SELECT turn_id, kind, payload FROM messages WHERE session_id = ? ORDER BY id", (session_id,),
    )
    for turn_id, kind, payload in rows:
        turns.setdefault(turn_id, []).append(decode(kind, payload))
    for turn in turns.values():
        validate_turn(turn)
    return turns


def validate_turn(turn: list[Message]) -> None:
    """중단된 턴은 마지막 요청 또는 결과에서 끝날 수 있다."""
    if not isinstance(turn[0], Question) or isinstance(turn[0], Steer):
        raise ValueError("세션에 질문이 누락됐습니다")
    for index, item in enumerate(turn):
        if isinstance(item, Steer) and (not item.text or item.count < 1 or
                                       not isinstance(turn[index-1], (Question, ToolResult, FileResult))):
            raise ValueError("세션의 추가 지시 위치가 잘못됐습니다")
    turn = [item for item in turn if not isinstance(item, Steer)]
    for index in range(1, len(turn), 2):
        call = turn[index]
        if isinstance(call, Answer) and index == len(turn) - 1:
            return
        if not isinstance(call, (ReadFile, ToolCall)):
            raise ValueError("세션의 도구 요청 순서가 잘못됐습니다")
        if index + 1 < len(turn):
            result = turn[index + 1]
            kind = FileResult if isinstance(call, ReadFile) else ToolResult
            if not isinstance(result, kind) or result.call_id != call.call_id:
                raise ValueError("세션의 도구 요청과 결과가 일치하지 않습니다")
