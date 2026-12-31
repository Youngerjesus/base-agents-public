"""검토 제안과 함께 등록한다. 같은 프로필의 워커가 동시에 예산을 예약하지 않는다."""

from contextlib import closing
from dataclasses import dataclass
import math
import os
import sqlite3
import time

from ..evals.budget import BudgetStop
from ..evals.skill_benchmark import digest
from ..hermes_state import private_database


def initialize(db):
    db.execute("""CREATE TABLE IF NOT EXISTS improvement_jobs(
        id TEXT PRIMARY KEY, workspace TEXT NOT NULL, skill TEXT, source TEXT, version TEXT, method TEXT,
        status TEXT, created REAL, started REAL, owner INTEGER, cost REAL DEFAULT 0, calls INTEGER DEFAULT 0,
        detail TEXT DEFAULT '', report TEXT DEFAULT '', UNIQUE(workspace,source,version))""")


def proposal_key(proposal):
    return digest([proposal.operations, proposal.original])


@dataclass
class Job:
    db: sqlite3.Connection
    id: str
    version: str
    method: str
    available: float
    pause: object
    experiment: object = None
    observed: tuple = ()

    def attach(self, experiment):
        self.experiment = experiment
        settings = experiment.budget.settings
        settings["max_cost_usd"] = min(settings["max_cost_usd"], self.available)
        with self.db:
            self.db.execute(
                "UPDATE improvement_jobs SET report=? WHERE id=?",
                (str(experiment.folder / "summary.json"), self.id),
            )

    def checkpoint(self, budget):
        current = (budget.spent, len(budget.ledger))
        if self.observed != current:
            with self.db:
                self.db.execute("UPDATE improvement_jobs SET cost=?,calls=? WHERE id=?", (*current, self.id))
            self.observed = current
        while True:
            state = self.db.execute("SELECT status FROM improvement_jobs WHERE id=?", (self.id,)).fetchone()
            if not state or state[0] != "running":
                raise BudgetStop("cancelled")
            if self.pause.wait(0.2):
                return


class Queue:
    def __init__(self, store, datasets, limits, method):
        self.store, self.data, self.limits, self.method = store, datasets, limits, method
        self.workspace = store.workspace
        if (
            any(type(limits[k]) is not int or limits[k] < 1 for k in ("max_jobs_per_day", "minibatch"))
            or type(limits["min_interval_seconds"]) is not int
            or limits["min_interval_seconds"] < 0
            or any(
                type(limits[k]) not in (float, int) or not math.isfinite(limits[k]) or limits[k] <= 0
                for k in ("max_daily_cost_usd", "alpha")
            )
            or limits["alpha"] >= 1
        ):
            raise ValueError("optimization 설정 오류")

    def connect(self):
        private_database(self.store.path)
        return closing(sqlite3.connect(self.store.path))

    def enqueue(self, db, identifier, proposal):
        names = {op["name"] for op in proposal.operations}
        name = next(iter(names)) if len(names) == 1 else ""
        state, version, detail = "queued", "", ""
        try:
            info, _, _ = self.data.load(name)
            if info["missing"]:
                raise ValueError("자료 부족")
            version = info["version"]
        except (ValueError, KeyError, TypeError, OSError) as error:
            state, detail = "held", "스킬별 평가 자료 확인 필요 · " + str(error)
        inserted = db.execute(
            """INSERT OR IGNORE INTO improvement_jobs
            (id,workspace,skill,source,version,method,status,created,detail) VALUES(?,?,?,?,?,?,?,?,?)""",
            (
                identifier,
                self.workspace,
                name,
                proposal_key(proposal),
                version,
                self.method,
                state,
                time.time(),
                detail,
            ),
        )
        return bool(inserted.rowcount)

    def recover(self, db):
        with db:
            for key, pid in db.execute(
                "SELECT id,owner FROM improvement_jobs WHERE status IN ('running','stopping','committing')"
            ):
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    db.execute(
                        """UPDATE improvement_jobs SET status='interrupted',detail='이전 프로세스 종료'
                                  WHERE id=? AND owner=? AND status IN ('running','stopping','committing')""",
                        (key, pid),
                    )

    def claim(self, db, pause):
        with db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute(
                "SELECT 1 FROM improvement_jobs WHERE status IN ('running','stopping','committing')"
            ).fetchone():
                return
            now = time.time()
            start = now - now % 86400
            jobs, spent = db.execute(
                "SELECT COUNT(*),COALESCE(SUM(cost),0) FROM improvement_jobs WHERE started>=?", (start,)
            ).fetchone()
            left = self.limits["max_daily_cost_usd"] - spent
            if jobs >= self.limits["max_jobs_per_day"] or left <= 0:
                db.execute(
                    "UPDATE improvement_jobs SET status='daily_limit' WHERE workspace=? AND status='queued'",
                    (self.workspace,),
                )
                return
            row = db.execute(
                """SELECT id,version,method,skill,source FROM improvement_jobs
                WHERE workspace=? AND status='queued' ORDER BY created LIMIT 1""",
                (self.workspace,),
            ).fetchone()
            if not row:
                return
            key, version, method, name, source = row
            last = db.execute(
                "SELECT MAX(started) FROM improvement_jobs WHERE workspace=? AND skill=?",
                (self.workspace, name),
            ).fetchone()[0]
            proposal = self.store.list(db).get(key)
            if not proposal or proposal_key(proposal) != source:
                db.execute("UPDATE improvement_jobs SET status='superseded' WHERE id=?", (key,))
                return False
            if last and now - last < self.limits["min_interval_seconds"]:
                db.execute("UPDATE improvement_jobs SET status='cooldown' WHERE id=?", (key,))
                return False
            db.execute(
                "UPDATE improvement_jobs SET status='running',started=?,owner=? WHERE id=?",
                (now, os.getpid(), key),
            )
            return Job(db, key, version, method, left, pause)

    def finish(self, job, status, detail):
        with job.db:
            job.db.execute(
                """UPDATE improvement_jobs SET status=CASE WHEN status='stopping'
                THEN 'cancelled' ELSE ? END,detail=?,owner=NULL WHERE id=?""",
                (status, detail, job.id),
            )

    def cancel(self, db, key):
        with db:
            changed = db.execute(
                """UPDATE improvement_jobs SET status=CASE WHEN status='running'
                THEN 'stopping' ELSE 'cancelled' END WHERE workspace=? AND id=? AND status IN
                ('queued','running','held','cooldown','daily_limit')""",
                (self.workspace, key),
            )
            if not changed.rowcount:
                raise ValueError("취소 가능한 작업이 없습니다")

    def status(self, db):
        jobs = db.execute(
            """SELECT id,skill,method,status,calls,cost,detail,report FROM improvement_jobs
            WHERE workspace=? ORDER BY created DESC""",
            (self.workspace,),
        )
        return (
            "\n".join(
                f"{k} · {s} · {m} · {state} · {calls}회 · ${cost:.4f} · {d} {path}"
                for k, s, m, state, calls, cost, d, path in jobs
            )
            or "개선 작업 없음"
        )
