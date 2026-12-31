"""외부 서비스 없이 압축 전 체크포인트 계약을 실행하는 SQLite 제공자."""

from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
import json
import sqlite3

from ..agent.memory_provider import MemoryProvider, PRE_COMPRESS_CHECKPOINT_API_VERSION


@dataclass(frozen=True)
class LocalMemoryProvider(MemoryProvider):
    db: sqlite3.Connection
    session_id: str
    name = "local"
    pre_compress_checkpoint_api_version = PRE_COMPRESS_CHECKPOINT_API_VERSION

    def for_child(self, child_id: str):
        # 부모 스레드에서만 원래 연결을 사용한다. 자식은 저장할 때 자신의 연결을 연다.
        path = Path(self.db.execute("PRAGMA database_list").fetchone()[2])
        return ChildMemoryProvider(path, self.session_id, child_id)

    def on_pre_compress(self, messages: list[dict], *, require_checkpoint: bool = False) -> str:
        # 세션별 마지막 사본 하나만 보관한다. 활성 요약의 채택 여부와 독립된 트랜잭션이다.
        with self.db:
            self.db.execute("""
                CREATE TABLE IF NOT EXISTS memory_checkpoints (
                    session_id TEXT PRIMARY KEY REFERENCES sessions(id), evidence TEXT NOT NULL
                )
            """)
            self.db.execute("""
                INSERT INTO memory_checkpoints(session_id, evidence) VALUES (?, ?)
                ON CONFLICT(session_id) DO UPDATE SET evidence=excluded.evidence
            """, (self.session_id, json.dumps(messages, ensure_ascii=False)))
        # 보호 구간의 첫 요청을 중간 구간만 읽는 요약 모델에도 보여 준다.
        return messages[0]["content"] if messages and messages[0]["role"] == "user" else ""

    def checkpoint_count(self) -> int:
        if not self.db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='memory_checkpoints'").fetchone():
            return 0
        row = self.db.execute(
            "SELECT json_array_length(evidence) FROM memory_checkpoints WHERE session_id=?", (self.session_id,)
        ).fetchone()
        return row[0] if row else 0


@dataclass(frozen=True)
class ChildMemoryProvider(MemoryProvider):
    """필수 보관 시 자식별로 직접 발언만 저장한다. 부모의 조회와 세션 검색에서 분리한다."""

    path: Path
    session_id: str
    child_id: str
    name = "local"
    pre_compress_checkpoint_api_version = PRE_COMPRESS_CHECKPOINT_API_VERSION

    def on_pre_compress(self, messages: list[dict], *, require_checkpoint: bool = False) -> str:
        from ..hermes_state import private_database

        private_database(self.path)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("PRAGMA foreign_keys = ON")
            db.execute("""
                CREATE TABLE IF NOT EXISTS child_memory_checkpoints (
                    session_id TEXT NOT NULL REFERENCES sessions(id), child_id TEXT NOT NULL,
                    evidence TEXT NOT NULL, PRIMARY KEY (session_id, child_id)
                )
            """)
            db.execute("""
                INSERT INTO child_memory_checkpoints VALUES (?, ?, ?)
                ON CONFLICT(session_id, child_id) DO UPDATE SET evidence=excluded.evidence
            """, (self.session_id, self.child_id, json.dumps(messages, ensure_ascii=False)))
        return ""
