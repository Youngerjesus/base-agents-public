"""세션을 선택할 때 실행 방식, 모델과 작업 폴더를 함께 확인한다."""

from dataclasses import dataclass
import sqlite3
import time


@dataclass(frozen=True)
class Scope:
    backend: str
    model: str
    workspace: str

    def query_params(self) -> tuple[str, str, str, str]:
        # 이전 일반 대화(chat)도 현재 폴더의 실모드(live)에서 이어간다.
        previous = "chat" if self.backend == "live" else self.backend
        return self.backend, previous, self.model, self.workspace


def create(db: sqlite3.Connection, scope: Scope, session_id: str) -> None:
    db.execute("INSERT INTO sessions(id, backend, model, workspace, started_at) VALUES (?, ?, ?, ?, ?)",
               (session_id, scope.backend, scope.model, scope.workspace, time.time()))


def recent(db: sqlite3.Connection, scope: Scope) -> list[tuple[str, int]]:
    return db.execute("""
        SELECT s.id, count(DISTINCT m.turn_id)
        FROM sessions s JOIN messages m ON m.session_id = s.id
        WHERE s.backend IN (?, ?) AND s.model = ? AND s.workspace = ?
        GROUP BY s.id ORDER BY max(m.id) DESC
    """, scope.query_params()).fetchall()


def resolve(db: sqlite3.Connection, scope: Scope, session_id: str | None) -> str:
    row = db.execute("""
        SELECT s.id FROM sessions s JOIN messages m ON m.session_id = s.id
        WHERE s.backend IN (?, ?) AND s.model = ? AND s.workspace = ?
          AND (? IS NULL OR s.id = ?)
        ORDER BY m.id DESC LIMIT 1
    """, (*scope.query_params(), session_id, session_id)).fetchone()
    if row is not None:
        return row[0]
    if session_id is not None:
        saved = db.execute("SELECT backend, model, workspace FROM sessions WHERE id = ?",
                           (session_id,)).fetchone()
        if saved:
            backend, model, workspace = saved
            if workspace != scope.workspace:
                raise ValueError(f"세션을 저장한 폴더에서 다시 실행하세요 — {workspace}")
            raise ValueError(f"저장한 세션과 실행 설정이 다릅니다 — {backend} · {model}")
    if not db.execute("SELECT 1 FROM sessions LIMIT 1").fetchone():
        path = db.execute("PRAGMA database_list").fetchone()[2]
        raise ValueError(f"저장된 세션이 없습니다 — {path}. 먼저 질문을 입력하세요")
    raise ValueError("현재 모드·모델·폴더에서 재개할 세션을 찾을 수 없습니다. --list-sessions로 확인하세요")
