"""승인 대기 제안의 백그라운드 평가. 대화 턴과 별도 DB 연결과 도구 객체를 사용한다."""

from contextlib import contextmanager
from dataclasses import replace
import os
import sqlite3
import sys
from threading import Event, Lock, Thread

from ..agent.optimization_queue import Queue, initialize
from ..agent.session_persistence import Conversation
from ..approval.gate import ApprovalGate
from ..evals.skill_evaluation import command as evaluate
from ..hermes_state import SessionDB
from ..tools.builtin.files.tool import file_tools
from ..tools.skill_ledger import SkillLedger
from ..tools.skills_tool import register_skill_readers
from .benchmark import datasets
from .cli_modern_layout import visible


class Worker:
    def __init__(self, cli, queue):
        self.cli, self.queue = cli, queue
        self.lock = Lock()
        self.ready = Event()
        self.ready.set()
        self.thread = None
        self.closing = False
        self.active = None

    @contextmanager
    def isolated(self, db):
        cli = self.cli
        lib = cli.agent.registry.skills
        gate = ApprovalGate(lib.root, cli.gate.policy, excluded=lib.excluded)
        gate.protect_skills = True
        with file_tools(lib.root, excluded=lib.excluded, gate=gate) as registry:
            if not os.path.samestat(os.fstat(lib.root_fd), os.fstat(registry.workspace_fd)):
                raise ValueError("작업 폴더 변경")
            copy = replace(lib, root_fd=registry.workspace_fd, tools=set(lib.tools))
            copy.trusted = True
            copy.ledger = SkillLedger(db, copy)
            register_skill_readers(registry, copy)
            chat = Conversation(SessionDB(db, cli.conversation.store.scope))
            agent = replace(cli.agent, registry=registry, model=replace(cli.agent.model, registry=registry))
            child = replace(cli, agent=agent, conversation=chat, interactive=False, stream=None)
            child.near_duplicate = cli.near_duplicate
            yield child

    def start(self):
        with self.lock:
            if self.closing:
                return
            if self.thread and self.thread.is_alive():
                return
            self.thread = Thread(target=self.run, name="skill-optimization")
            self.thread.start()

    def run(self):
        try:
            with self.queue.connect() as db:
                while True:
                    with self.lock:
                        if self.closing:
                            return
                        job = self.queue.claim(db, self.ready)
                        if job is None:
                            self.thread = None
                            return
                        if not job:
                            continue
                        self.active = job.id
                    status, detail = "FAILED", ""
                    try:
                        with self.isolated(db) as child:
                            evaluate(child, "optimize", job.id, job=job)
                            report = job.experiment.report
                            status, detail = report["verdict"], report["status"]
                    except Exception as error:
                        detail = f"{type(error).__name__} · {error}"
                    finally:
                        self.queue.finish(job, status, detail)
                        with self.lock:
                            self.active = None
                    self.cli.emit(
                        "error" if status == "FAILED" else "info",
                        visible(f"자동 평가 {job.id} · {status} · {detail}"),
                    )
        except (sqlite3.Error, OSError, ValueError) as error:
            self.cli.emit("error", visible(f"개선 큐 오류 · {error}"))

    def wait(self):
        thread = self.thread
        if thread:
            thread.join()

    def close(self):
        with self.lock:
            self.closing = True
            if self.active:
                with self.queue.connect() as db, db:
                    db.execute(
                        "UPDATE improvement_jobs SET status='stopping' WHERE id=? AND status='running'",
                        (self.active,),
                    )
        self.ready.set()
        self.wait()


def configure(cli, config, enabled, method):
    if not cli.finalizer or not cli.finalizer.review.store:
        if enabled:
            raise ValueError("--auto-improve에는 신뢰한 --workspace --terminal이 필요합니다")
        return
    if cli.conversation.store.scope.backend != "terminal" and not enabled:
        return
    db = cli.conversation.store.db
    initialize(db)
    review = cli.finalizer.review
    queue = cli.improvements = Queue(review.store, datasets(cli), config, method)
    queue.recover(db)
    if enabled:
        if cli.conversation.store.scope.backend != "terminal":
            raise ValueError("자동 평가에는 --terminal이 필요합니다")
        if cli.agent.model.client is None:
            raise ValueError("자동 평가에는 실제 모델 연결이 필요합니다")
        review.store = replace(review.store, on_save=queue.enqueue)
        cli.optimizer_worker = Worker(cli, queue)
        print(
            f"유료 자동 평가 · {method} · 실습 과제와 스킬, 도구 결과 전송 · "
            f"UTC 하루 {config['max_jobs_per_day']}건 · 추정 ${config['max_daily_cost_usd']} 이내", file=sys.stderr,
        )


def command(cli, words):
    try:
        queue = getattr(cli, "improvements", None)
        if not queue:
            raise ValueError("신뢰한 --workspace --terminal이 필요합니다")
        db = cli.conversation.store.db
        if words[1:] == ["status"]:
            queue.recover(db)
        elif len(words) == 3 and words[1] == "cancel":
            queue.cancel(db, words[2])
        elif words[1:] == ["wait"] and cli.optimizer_worker:
            cli.optimizer_worker.wait()
        elif len(words) == 3 and words[1] == "run" and cli.optimizer_worker:
            key = words[2]
            proposal = queue.store.list(db).get(key)
            if not proposal:
                raise ValueError("대기 제안이 없습니다")
            with db:
                db.execute(
                    """DELETE FROM improvement_jobs WHERE workspace=? AND id=?
                    AND status IN ('held','cooldown','daily_limit') AND started IS NULL""",
                    (queue.workspace, key),
                )
                if not queue.enqueue(db, key, proposal):
                    raise ValueError("이미 등록된 제안입니다")
            cli.optimizer_worker.start()
            if not cli.interactive:
                cli.optimizer_worker.wait()
        else:
            raise ValueError("/improve status | cancel ID · --auto-improve에서 run ID | wait")
        cli.emit("info", visible(queue.status(db)))
        if words[1:2] == ["run"] and not cli.interactive:
            state = db.execute(
                "SELECT status FROM improvement_jobs WHERE id=? AND workspace=?", (key, queue.workspace)
            ).fetchone()
            return int(not state or state[0] not in ("TIED", "IMPROVED"))
        return 0
    except (sqlite3.Error, ValueError, OSError) as error:
        cli.emit("error", visible(str(error)))
        return 1
