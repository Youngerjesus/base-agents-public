"""CLI가 사용하는 SQLite 연결과 세션 저장 경계."""

from contextlib import closing, contextmanager
import os
from pathlib import Path
import sqlite3
import stat

from .agent.messages import Message
from .agent.context_compressor_window import Checkpoint
from .persistence.conversation import compression, messages, sessions
from .persistence.sqlite._schema_ddl import install_search


class SessionDB:
    def __init__(self, db: sqlite3.Connection, scope: sessions.Scope):
        self.db = db
        self.scope = scope
        db.executescript("""
            PRAGMA foreign_keys = ON;
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY, backend TEXT NOT NULL, model TEXT NOT NULL, workspace TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions(id),
                turn_id TEXT NOT NULL, kind TEXT NOT NULL, payload TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS system_prompts (
                session_id TEXT PRIMARY KEY REFERENCES sessions(id),
                runtime TEXT NOT NULL, payload TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS context_checkpoints (
                session_id TEXT PRIMARY KEY REFERENCES sessions(id),
                head INTEGER NOT NULL, through_turn TEXT NOT NULL,
                prune_min_chars INTEGER NOT NULL, summary TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS pending_skill_writes (
                id TEXT PRIMARY KEY, workspace TEXT NOT NULL, payload TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS session_messages ON messages(session_id, id);
        """)
        install_search(db)

    def list_sessions(self) -> list[tuple[str, int]]:
        return sessions.recent(self.db, self.scope)

    def resume(self, session_id: str | None) -> tuple[str, dict[str, list[Message]]]:
        selected = sessions.resolve(self.db, self.scope, session_id)
        return selected, messages.load(self.db, selected)

    def checkpoint(self, session_id: str, completed: list[str]) -> Checkpoint | None:
        return compression.load(self.db, session_id, completed)

    def save_checkpoint(self, session_id: str, through_turn: str, checkpoint: Checkpoint,
                        prompt_payload: str | None = None) -> None:
        with self.db:
            compression.save(self.db, session_id, through_turn, checkpoint)
            if prompt_payload is not None:
                updated = self.db.execute("UPDATE system_prompts SET payload=? WHERE session_id=?",
                                          (prompt_payload, session_id))
                if updated.rowcount != 1:
                    raise sqlite3.IntegrityError("압축할 세션의 지침이 없습니다")

    def prompt(self, session_id: str) -> tuple[str, str] | None:
        return self.db.execute("SELECT runtime, payload FROM system_prompts WHERE session_id=?",
                               (session_id,)).fetchone()

    def _put_prompt(self, session_id: str, record: tuple[str, str]) -> None:
        self.db.execute("INSERT OR REPLACE INTO system_prompts VALUES (?, ?, ?)", (session_id, *record))

    def save_prompt(self, session_id: str, record: tuple[str, str]) -> None:
        with self.db:
            self._put_prompt(session_id, record)

    def append(self, session_id: str, turn_id: str, message: Message, *, first: bool,
               prompt: tuple[str, str] | None = None) -> None:
        with self.db:
            if first:
                sessions.create(self.db, self.scope, session_id)
                if prompt:
                    self._put_prompt(session_id, prompt)
            messages.append(self.db, session_id, turn_id, message)


def private_database(path: Path) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    # 기존 파일의 권한이나 링크 대상을 변경하지 않는다.
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                or info.st_uid != os.getuid() or info.st_mode & 0o077):
            raise ValueError("세션 DB는 소유자만 접근하는 일반 파일이어야 합니다")
    finally:
        os.close(fd)


@contextmanager
def open_session_db(path: Path | None, scope: sessions.Scope):
    if path is not None:
        private_database(path)
    with closing(sqlite3.connect(path if path is not None else ":memory:")) as db:
        yield SessionDB(db, scope)
