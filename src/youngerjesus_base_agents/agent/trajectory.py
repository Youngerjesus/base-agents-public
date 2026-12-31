"""메인 대화에서만 경험을 수집한다. 대화 원문은 005의 턴으로 연결한다."""

from dataclasses import dataclass
from hashlib import sha256
import json
import sqlite3
import time
from uuid import uuid4

from .experience_replay import safe_text


def encode(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True)


def fingerprint(data):
    return sha256(encode(data).encode()).hexdigest()


def verdict(checks):
    if not checks:
        return "unknown"
    passed = sum(r["exit_code"] == 0 for r in checks)
    return "success" if passed == len(checks) else "partial" if passed else "failure"


@dataclass
class ExperienceStore:
    db: sqlite3.Connection
    workspace: str

    def __post_init__(self):
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS experiences(
            id TEXT PRIMARY KEY, workspace TEXT NOT NULL, session TEXT, label TEXT NOT NULL,
            state TEXT NOT NULL, outcome TEXT NOT NULL, detail TEXT NOT NULL);
        CREATE UNIQUE INDEX IF NOT EXISTS experience_open ON experiences(workspace) WHERE state='open';
        CREATE TABLE IF NOT EXISTS experience_turns(
            turn TEXT PRIMARY KEY, experience TEXT NOT NULL REFERENCES experiences(id), data TEXT NOT NULL);
        CREATE INDEX IF NOT EXISTS experience_log ON experience_turns(experience);
        """)

    def begin(self, label, files, paths, checks, initial):
        if not label.strip() or not safe_text(label):
            raise ValueError("비밀 없는 작업 이름이 필요합니다")
        detail = dict(before=files, paths=paths, checks=checks, initial=initial)
        key = uuid4().hex
        try:
            with self.db:
                self.db.execute(
                    "INSERT INTO experiences VALUES(?,?,NULL,?,'open','unknown',?)",
                    (key, self.workspace, label, encode(detail)),
                )
        except sqlite3.IntegrityError as exc:
            raise ValueError("열린 작업을 먼저 /experience end 또는 cancel로 닫으세요") from exc
        return key

    def active(self):
        row = self.db.execute(
            "SELECT id FROM experiences WHERE workspace=? AND state='open'", (self.workspace,)
        ).fetchone()
        return self.get(row[0]) if row else None

    def get(self, key):
        row = self.db.execute(
            "SELECT session,label,state,outcome,detail FROM experiences WHERE workspace=? AND id=?",
            (self.workspace, key),
        ).fetchone()
        if not row:
            raise ValueError("현재 작업 폴더에서 경험을 찾을 수 없습니다")
        turns = [
            json.loads(data)
            for (data,) in self.db.execute(
                "SELECT data FROM experience_turns WHERE experience=? ORDER BY rowid", (key,)
            )
        ]
        return dict(
            id=key,
            session=row[0],
            label=row[1],
            state=row[2],
            outcome=row[3],
            turns=turns,
            detail=json.loads(row[4]),
        )

    def update(self, record, **fields):
        previous = record["detail"]
        with self.db:
            if not self.db.execute(
                "UPDATE experiences SET detail=? WHERE workspace=? AND id=? AND detail=? AND state=?",
                (encode(previous | fields), self.workspace, record["id"], encode(previous), record["state"]),
            ).rowcount:
                raise ValueError("경험이 바뀌어 저장하지 않았습니다")

    def finish(self, record, after, final, *, cancelled=False):
        state = "cancelled" if cancelled else "closed"
        outcome = "unknown" if cancelled or not record["turns"] else verdict(final)
        detail = record["detail"] | dict(after=after, final=final)
        with self.db:
            if not self.db.execute(
                """UPDATE experiences SET state=?,outcome=?,detail=?
                    WHERE workspace=? AND id=? AND state='open' AND detail=?
                    AND (SELECT COUNT(*) FROM experience_turns WHERE experience=?)=?""",
                (
                    state,
                    outcome,
                    encode(detail),
                    self.workspace,
                    record["id"],
                    encode(record["detail"]),
                    record["id"],
                    len(record["turns"]),
                ),
            ).rowcount:
                raise ValueError("작업이 변경되어 다시 확인해야 합니다")

    def record(self, session, question, events):
        start, end = events[0], events[-1]
        key = turn = start["turn_id"]
        with self.db:
            if self.db.execute("SELECT 1 FROM experience_turns WHERE turn=?", (turn,)).fetchone():
                return
            active = self.active()
            if active and active["session"] in (None, session):
                key = active["id"]
                self.db.execute("UPDATE experiences SET session=? WHERE id=?", (session, key))
            else:
                label = "자동 기록"
                outcome = "failure" if end["event"] == "TurnFailed" else "unknown"
                self.db.execute(
                    "INSERT INTO experiences VALUES(?,?,?,?,'closed',?,'{}')",
                    (key, self.workspace, session, label, outcome),
                )
            data = dict(at=time.time(), turn=turn, model=start["model"], metrics=end, events=events[1:-1])
            self.db.execute("INSERT INTO experience_turns VALUES(?,?,?)", (turn, key, encode(data)))

    def recent(self, query="", failed=False):
        rows = self.db.execute(
            """SELECT id,label,state,outcome FROM experiences WHERE workspace=?
            AND (?=0 OR outcome IN ('failure','partial') OR EXISTS (
              SELECT 1 FROM json_each(detail,'$.initial') WHERE json_extract(value,'$.exit_code')!=0))
            AND (instr(lower(label||detail),lower(?)) OR EXISTS (
              SELECT 1 FROM experience_turns t LEFT JOIN messages m ON m.turn_id=t.turn AND m.kind='Question'
              WHERE t.experience=experiences.id AND instr(lower(t.data||coalesce(m.payload,'')),lower(?))))
            ORDER BY rowid DESC""",
            (self.workspace, failed, query, query),
        )
        return list(rows)


def capture_event(library, row):
    if row["event"] == "SkillLoaded":
        name = row["skill"]
        skill = library.entries.get(name)
        try:
            from ..tools.skill_ledger import package

            data = package(library, skill.directory) if skill and skill.project else library.view(name)
            return row | dict(version=fingerprint(data), project=bool(skill and skill.project))
        except (OSError, ValueError):
            return row | dict(version=None, project=False)
    # 파일 내용, 요청 인자, 모델 본문은 저장하지 않는다.
    return {k: v for k, v in row.items() if k not in ("added", "removed", "operations", "arguments")}


def observations(record):
    """외부 분석용. 원본 대화, 파일, 명령, 식별자를 보내지 않는다."""
    return dict(
        outcome=record["outcome"],
        checks={key: [r["exit_code"] for r in record["detail"].get(key, [])] for key in ("initial", "final")},
        turns=[
            dict(
                termination=t["metrics"]["termination_reason"],
                events=[
                    {
                        k: e[k]
                        for k in ("event", "tool_id", "tool", "error_type", "exit_code", "skill")
                        if k in e
                    }
                    for e in t["events"]
                    if e["event"]
                    in (
                        "ToolCallRequested",
                        "ToolCallFailed",
                        "CommandResult",
                        "SkillLoaded",
                        "ToolCallSkipped",
                    )
                ],
            )
            for t in record["turns"]
        ],
    )
