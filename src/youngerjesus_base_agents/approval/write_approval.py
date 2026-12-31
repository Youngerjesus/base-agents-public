"""스킬·기억 변경안을 비공개 세션 DB에 보관하고 직접 승인된 묶음만 반영한다."""

from contextlib import closing
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import TYPE_CHECKING
import sqlite3

from ..hermes_state import private_database
from ..tools.registry import InvalidToolArguments
from ..tools.skill_manager_batch import Batch, apply_batch, prepare
from .gate import Refused

if TYPE_CHECKING:
    from ..tools.memory_tool_store import MemoryStore


def fingerprint(batch: Batch) -> dict:
    # 원문 교체 구간 밖의 변경과 상위 폴더 교체도 충돌로 취급한다.
    return {
        "files": {str(p): list(s) for p, s in batch.snapshots.items()},
        "original": {str(p): sha256(change.before).hexdigest() if change.before is not None else None
                     for p, change in batch.files.items()},
    }


@dataclass(frozen=True)
class Proposal:
    session_id: str
    turn_id: str
    reason: str
    evidence: list[str]
    operations: list[dict]
    original: dict

    def summary(self) -> str:
        names = ", ".join(dict.fromkeys(op["name"] for op in self.operations))
        return f"{names} · {self.reason}"

    def describe(self) -> str:
        return (f"{self.summary()}\n세션 {self.session_id} · 턴 {self.turn_id}\n"
                f"근거 · {', '.join(self.evidence)}")

    def prepare(self, library) -> Batch:
        try:
            batch = prepare(library, self.operations)
        except (OSError, ValueError, InvalidToolArguments) as exc:
            raise ValueError("원본 또는 권한 충돌 · 제안을 다시 검토하세요") from exc
        if fingerprint(batch) != self.original:
            raise ValueError("원본 변경 충돌 · 제안을 다시 검토하세요")
        return batch


@dataclass(frozen=True)
class PendingStore:
    path: Path
    workspace: str
    on_save: object = None

    def save(self, review_id: str, proposal: Proposal):
        # 백그라운드 스레드는 부모의 SQLite 연결을 사용하지 않는다.
        private_database(self.path)
        with closing(sqlite3.connect(self.path, timeout=0)) as db, db:
            db.execute("INSERT INTO pending_skill_writes VALUES (?, ?, ?)",
                       (review_id, self.workspace, json.dumps(asdict(proposal), ensure_ascii=False)))
            if self.on_save:
                self.on_save(db,review_id,proposal)

    def list(self, db):
        rows = db.execute("SELECT id, payload FROM pending_skill_writes WHERE workspace=? ORDER BY rowid",
                          (self.workspace,))
        return {identifier: Proposal(**json.loads(payload)) for identifier, payload in rows}

    def update_pending(self, db, identifier, original, candidate, *, job=None):
        """동일한 원본 제안에 한해서만 승인 대기 내용을 교체한다."""
        with db:
            if job:
                # 취소가 먼저 들어오면 승인 대기 내용도 바꾸지 않는다.
                changed = db.execute("""UPDATE improvement_jobs SET status='committing'
                    WHERE id=? AND workspace=? AND status='running'""",(identifier,self.workspace))
                if not changed.rowcount:
                    from ..evals.budget import BudgetStop
                    raise BudgetStop("cancelled")
            updated = db.execute(
                "UPDATE pending_skill_writes SET payload=? WHERE id=? AND workspace=? AND payload=?",
                (json.dumps(asdict(candidate), ensure_ascii=False), identifier, self.workspace,
                 json.dumps(asdict(original), ensure_ascii=False)))
            if updated.rowcount != 1:
                raise ValueError("대기 제안이 이미 처리되었거나 변경됐습니다")

    def resolve(self, db, registry, identifier, proposal, action, detail):
        if action == "diff":
            return proposal.describe() + "\n" + proposal.prepare(registry.skills).preview()
        if action not in {"approve", "reject"}:
            raise ValueError("알 수 없는 승인 명령")
        if action == "approve":
            detail(proposal.describe())
            batch = proposal.prepare(registry.skills)
            gate = registry.gate
            try:
                prepared = gate.authorize("skill_manage", {"operations": proposal.operations},
                                          expected_batch=batch)
            except Refused as error:
                raise ValueError(f"승인 미완료 ({error.cause}) · 제안 유지") from error
            finally:
                gate.state.end_turn()
        # 승인 입력 동안 DB를 잠그지 않는다. 다른 창에서 이미 처리한 제안을 재사용하지 않는다.
        with db:
            removed = db.execute("DELETE FROM pending_skill_writes WHERE id=? AND workspace=? AND payload=?",
                                 (identifier, self.workspace, json.dumps(asdict(proposal), ensure_ascii=False)))
            if not removed.rowcount:
                raise ValueError("대기 제안이 이미 처리되었거나 변경됐습니다")
            if action == "approve":
                gate.execution_started()
                edited = prepared["batch"]
                edited.actor, edited.reason = "review", proposal.reason
                edited.evidence = [identifier, proposal.turn_id, *proposal.evidence]
                apply_batch(**prepared)
                return "스킬 변경 적용 완료"
        return "스킬 제안 거부 완료"


@dataclass
class MemoryApproval:
    """프로필 단위로 승인 설정과 대기 중인 기억 변경을 보존한다."""

    db: sqlite3.Connection
    store: "MemoryStore"

    def __post_init__(self):
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS memory_approval (
                id INTEGER PRIMARY KEY CHECK (id=1), enabled INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS pending_memory_writes (
                id TEXT PRIMARY KEY, payload TEXT NOT NULL
            );
        """)

    @property
    def enabled(self):
        row = self.db.execute("SELECT enabled FROM memory_approval WHERE id=1").fetchone()
        return bool(row[0]) if row else self.store.settings.write_approval

    def set_enabled(self, enabled):
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO memory_approval VALUES(1,?)", (enabled,))

    def prepare(self, args):
        return dict(**args, matched=self.store.apply_batch(**args, preview=True))

    @staticmethod
    def describe(payload):
        from ..tools.memory_tool_store import FILES

        rows = [f"프로필 · {FILES[payload['target']]}"]
        for op, entry in zip(payload["operations"], payload["matched"], strict=True):
            if entry is not None:
                rows.append("기존 항목 " + json.dumps(entry, ensure_ascii=False))
            rows.append(json.dumps(op, ensure_ascii=False))
        return "\n".join(rows)

    def stage(self, payload):
        from uuid import uuid4

        key = uuid4().hex
        with self.db:
            self.db.execute("INSERT INTO pending_memory_writes VALUES(?,?)",
                            (key, json.dumps(payload, ensure_ascii=False)))
        return key

    def pending(self):
        return {key: json.loads(raw) for key, raw in self.db.execute(
            "SELECT id, payload FROM pending_memory_writes ORDER BY rowid")}

    def resolve(self, key, payload, *, approve):
        # 먼저 대기 행을 선점한다. 파일 적용에 실패하면 같은 행을 유지한다.
        with self.db:
            row = self.db.execute("DELETE FROM pending_memory_writes WHERE id=? AND payload=?",
                                  (key, json.dumps(payload, ensure_ascii=False)))
            if row.rowcount != 1:
                raise ValueError("이미 처리되었거나 변경된 제안입니다")
            if approve:
                self.store.apply_batch(**payload)
