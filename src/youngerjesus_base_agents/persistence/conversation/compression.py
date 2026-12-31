"""원문과 분리한 활성 요약 한 건. 동일 세션의 완료 턴만 경계로 삼는다."""

import sqlite3

from ...agent.context_compressor_window import Checkpoint


def load(db: sqlite3.Connection, session_id: str, completed: list[str]) -> Checkpoint | None:
    row = db.execute("""
        SELECT head, through_turn, prune_min_chars, summary FROM context_checkpoints
        WHERE session_id = ?
    """, (session_id,)).fetchone()
    if not row:
        return None
    head, turn_id, minimum, summary = row
    if turn_id not in completed:
        raise ValueError("압축 경계가 완료한 턴에 없습니다")
    checkpoint = Checkpoint(head, completed.index(turn_id) + 1, minimum, summary)
    checkpoint.validate(len(completed))
    return checkpoint


def save(db: sqlite3.Connection, session_id: str, through_turn: str, checkpoint: Checkpoint) -> None:
    """호출자가 같은 트랜잭션에 갱신된 시스템 지침도 저장한다."""
    db.execute("""
        INSERT INTO context_checkpoints(session_id, head, through_turn, prune_min_chars, summary)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(session_id) DO UPDATE SET
            head=excluded.head, through_turn=excluded.through_turn,
            prune_min_chars=excluded.prune_min_chars, summary=excluded.summary
    """, (session_id, checkpoint.head, through_turn, checkpoint.prune_min_chars, checkpoint.summary))
