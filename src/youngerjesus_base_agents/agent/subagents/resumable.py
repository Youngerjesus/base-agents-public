"""자식 대화는 부모의 세션 목록과 전문 검색에 들어가지 않는다. 작업 스레드마다 DB 연결을 연다."""

from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import sqlite3
from uuid import uuid4

from ...approval.detection.secrets import safe_text
from . import live_log
from ...hermes_state import private_database
from ...persistence.conversation.messages import decode, validate_turn
from ...tools.registry import InvalidToolArguments
from ..tool_call_batches import restore_complete_calls
from ..messages import Answer, ChildSummary, History, Question, Steer, ToolCall, ToolResult


SCHEMA = """
CREATE TABLE IF NOT EXISTS resumable_subagents (
    subagent_id TEXT NOT NULL, session_id TEXT NOT NULL UNIQUE,
    parent_id TEXT NOT NULL REFERENCES sessions(id), model TEXT NOT NULL, tools TEXT NOT NULL,
    state TEXT NOT NULL, run_id TEXT NOT NULL, owner_pid INTEGER, PRIMARY KEY(parent_id, subagent_id)
);
CREATE TABLE IF NOT EXISTS subagent_options (
    session_id TEXT PRIMARY KEY REFERENCES resumable_subagents(session_id), data TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS subagent_runs (
    run_id TEXT PRIMARY KEY, session_id TEXT NOT NULL REFERENCES resumable_subagents(session_id),
    origin TEXT NOT NULL, state TEXT NOT NULL, exit_reason TEXT, api_calls INTEGER, tokens TEXT
);
CREATE TABLE IF NOT EXISTS subagent_messages (
    id INTEGER PRIMARY KEY, run_id TEXT NOT NULL REFERENCES subagent_runs(run_id),
    kind TEXT NOT NULL, payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS subagent_runs_session ON subagent_runs(session_id);
CREATE INDEX IF NOT EXISTS subagent_messages_run ON subagent_messages(run_id, id);
""" + live_log.SCHEMA


def _alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _history(db, session_id) -> History:
    turns = {}
    projected = []
    for run, kind, payload in db.execute("""
        SELECT m.run_id, m.kind, m.payload FROM subagent_messages m
        JOIN subagent_runs r USING(run_id) WHERE r.session_id=? ORDER BY m.id
    """, (session_id,)):
        if kind == "ChildSummary":
            data = json.loads(payload)
            tail = data["tail"]
            if not projected or not 0 < tail < len(projected):
                raise ValueError
            projected = [projected[0], ChildSummary(data["text"], tuple(data["reads"])), *projected[-tail:]]
            continue
        if kind == "Steer":
            # 부모 대화의 공용 검증은 그대로 둔다. 같은 실행의 완성된 도구 쌍 뒤에만 삽입한다.
            if not turns.get(run) or not isinstance(projected[-1], ToolResult):
                raise ValueError
            steer = Steer(**json.loads(payload))
            if not isinstance(steer.text, str) or not steer.text.strip() or type(steer.count) is not int or steer.count < 1:
                raise ValueError
            projected.append(steer)
            continue
        item = decode(kind, payload)
        if run not in turns and projected and isinstance(projected[-1], ToolCall):
            projected.pop()  # 중단 직전 결과가 없던 실행은 재전송하거나 다시 실행하지 않는다.
        turns.setdefault(run, []).append(item)
        projected.append(item)
    for turn in turns.values():
        validate_turn(turn)
    if not projected or not isinstance(projected[0], Question):
        raise ValueError
    if isinstance(projected[-1], ToolCall):
        projected.pop()
    return restore_complete_calls(projected)


@dataclass
class ChildSession:
    path: Path
    parent: str
    identifier: str
    model: str
    tools: list[str]
    prior_run: str | None = None
    session_id: str = field(default_factory=lambda: uuid4().hex)
    run_id: str = field(default_factory=lambda: uuid4().hex)
    history: History = ()
    db: sqlite3.Connection | None = None
    options: dict = field(default_factory=dict)
    automatic: bool = False

    def _start(self, db):
        if self.prior_run is None:
            db.execute("INSERT INTO resumable_subagents VALUES (?,?,?,?,?,'running',?,?)",
                       (self.identifier, self.session_id, self.parent, self.model, json.dumps(self.tools),
                        self.run_id, os.getpid()))
            db.execute("INSERT INTO subagent_options VALUES (?,?)",
                       (self.session_id, json.dumps(self.options, ensure_ascii=False)))
        else:
            # 같은 부모의 직전 실행만 인수한다. 복원 오류 시 상태 변경도 취소된다.
            row = db.execute("""SELECT state, owner_pid FROM resumable_subagents
                WHERE subagent_id=? AND parent_id=? AND session_id=? AND run_id=? AND model=?""",
                (self.identifier, self.parent, self.session_id, self.prior_run, self.model)).fetchone()
            if not row or (row[0] == "running" and _alive(row[1])):
                raise InvalidToolArguments("이 자식은 이미 재개 중이거나 상태가 바뀌었습니다")
            if row[0] == "running":
                live_log.append(db, self.prior_run, "SubagentFinished", "interrupted · process_exit")
                db.execute("UPDATE subagent_runs SET state='interrupted', exit_reason='process_exit' WHERE run_id=?",
                           (self.prior_run,))
            try:
                self.history = _history(db, self.session_id)
            except (TypeError, ValueError, KeyError, IndexError):
                raise InvalidToolArguments("저장한 자식의 대화를 복원할 수 없습니다") from None
            db.execute("UPDATE resumable_subagents SET state='running', run_id=?, owner_pid=? WHERE session_id=?",
                       (self.run_id, os.getpid(), self.session_id))
        db.execute("INSERT INTO subagent_runs(run_id, session_id, origin, state) VALUES (?,?,?,'running')",
                   (self.run_id, self.session_id, "auto" if self.automatic else "continue" if self.prior_run else "spawn"))

        label = "자동 재개" if self.automatic else "재개" if self.prior_run else "시작"
        live_log.append(db, self.run_id, "SubagentStarted", f"{label} · {self.model}")

    @contextmanager
    def opened(self):
        private_database(self.path)
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("PRAGMA foreign_keys=ON")
            with db:
                db.execute("BEGIN IMMEDIATE")
                self._start(db)
            self.db = db
            try:
                yield self
            finally:
                if self.db is not None:
                    self.finish(dict(status="interrupted", exit_reason="interrupted", api_calls=None, tokens=None))

    def _write(self, kind, data):
        with self.db:
            self.db.execute("INSERT INTO subagent_messages(run_id,kind,payload) VALUES(?,?,?)",
                            (self.run_id, kind, json.dumps(data, ensure_ascii=False)))

    def record(self, item):
        if isinstance(item, Answer) and not safe_text(item.text):
            return
        if isinstance(item, ToolResult) and not safe_text(item.content):
            item = ToolResult(item.call_id, "민감한 도구 출력은 복원하지 않습니다.", item.error_type)
        if isinstance(item, Steer):
            from ..transcript import record
            record("Steer", message=item)
        self._write(type(item).__name__, asdict(item))

    def compressed(self, summary, tail):
        from ..transcript import record
        record("ChildSummary", message=summary, tail=tail)
        self._write("ChildSummary", asdict(summary) | {"tail": tail})

    def finish(self, entry):
        state = entry["status"]
        with self.db:
            live_log.append(self.db, self.run_id, "SubagentFinished",
                            f"{state} · {entry['exit_reason']} · 모델 {entry['api_calls']}회")
            self.db.execute("UPDATE subagent_runs SET state=?,exit_reason=?,api_calls=?,tokens=? WHERE run_id=?",
                            (state, entry["exit_reason"], entry["api_calls"], json.dumps(entry["tokens"]), self.run_id))
            self.db.execute("UPDATE resumable_subagents SET state=?,owner_pid=NULL WHERE run_id=?",
                            (state, self.run_id))
        self.db = None
