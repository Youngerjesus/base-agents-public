"""검토 스레드는 사용자 입력을 받지 않는다. 승인·거부는 CLI에서 처리한다."""

from dataclasses import replace
import sqlite3

from ..agent.background_review import BackgroundReview
from ..agent.review_signals import ReviewScope, ReviewSettings
from ..agent.turn_finalizer import TurnFinalizer
from ..agent.turn_observer_lifecycle import TurnObserver, observe_turn, write_event
from ..approval.write_approval import PendingStore
from ..tools.registry import InvalidToolArguments
from ..tools.skill_manager_batch import SkillWriteError
from .cli_modern_layout import visible

STATUS = {"idle": "대기 중", "running": "실행 중", "cancelled": "취소",
          "failed": "실패", "no_change": "변경 없음", "proposed": "제안 생성",
          "budget_exhausted": "모델 호출 한도 도달", "reviewed": "완료"}
LABEL = {ReviewScope.MEMORY: "기억 검토", ReviewScope.SKILLS: "스킬 검토",
         ReviewScope.COMBINED: "기억·스킬 검토", None: "백그라운드 검토"}


def is_experiment(words):
    return words[:2] in (["/skills", "evaluate"], ["/skills", "optimize"])


def configure(cli, database, settings: ReviewSettings):
    registry = cli.agent.registry
    if not registry:
        return
    store = None
    if registry.skills and "skill_manage" in registry.skills.tools:
        store = PendingStore(database, str(registry.skills.root))
    else:
        settings = replace(settings, interval=0)
    if not store and not registry.memory_store:
        return
    worker = BackgroundReview(cli.agent, settings, store, lambda row: publish(cli, row), database)
    cli.finalizer = TurnFinalizer(worker, cli.conversation)


def notice(cli):
    settings = cli.finalizer.review.settings
    memory = settings.enabled and settings.memory_interval
    skills = settings.enabled and settings.interval
    parts = ["기억 자동 검토 " + (f"질문 {memory}턴마다" if memory else "꺼짐"),
             "스킬 자동 검토 " + (f"루프 {skills}회마다" if skills else "꺼짐")]
    if memory or skills:
        parts.append("답변 후 대화·도구 결과를 같은 모델에 전송하며 추가 과금")
    if memory:
        approval = cli.gate.memory.enabled or cli.gate.policy.tools.get("memory") == "ask"
        parts.append("기억 변경 승인 대기" if approval else "기억 추가 자동 저장, 수정·삭제 승인 대기")
    if skills:
        parts.append("스킬 적용 전 직접 승인")
    return " · ".join(parts)


def show_status(cli):
    worker = cli.finalizer.review
    signals = cli.finalizer.signals

    def cadence(count, interval):
        return f"{count}/{interval}" if signals.settings.enabled and interval else "꺼짐"

    with worker.lock:
        status = f"{LABEL[worker.scope]} {STATUS[worker.status]}"
        if worker.last_result:
            status += usage_and_memory(worker.last_result)
    cli.emit("info", status)
    if cli.gate.memory:
        cli.emit("info", f"기억 자동 검토 {cadence(signals.turns, signals.settings.memory_interval)} · "
                 f"승인 대기 {len(cli.gate.memory.pending())}건 · /memory pending")
    if worker.store:
        cli.emit("info", f"스킬 자동 검토 {cadence(signals.iterations, signals.settings.interval)} · "
                 f"승인 대기 {len(worker.store.list(cli.conversation.store.db))}건 · /skills pending")


def usage_and_memory(row):
    text = f" · 모델 {row['model_calls']}회 · {row['duration_seconds']:.2f}초"
    if row.get("input_tokens") is not None:
        text += f" · 입력/출력 토큰 {row['input_tokens']}/{row['output_tokens']}"
    if row.get("memory_saved"):
        text += f" · 기억 저장 {row['memory_saved']}건"
    if row.get("memory_pending"):
        text += f" · 기억 승인 대기 {row['memory_pending']}건 · /memory pending"
    if row.get("memory_failed"):
        text += f" · 기억 호출 실패·생략 {row['memory_failed']}건"
    return text


def publish(cli, row):
    if cli.stream:
        write_event(cli.stream, row)
    prefix = LABEL[row.get("scope", ReviewScope.SKILLS)]
    if row["event"] == "ReviewStarted":
        cli.emit("meta", f"{prefix} 실행 중 · /review status")
    elif row["event"] == "ReviewFinished":
        state = row["status"]
        text = f"{prefix} {STATUS[state]}" + usage_and_memory(row)
        if state == "proposed":
            text += " · " + ", ".join(dict.fromkeys(op["name"] for op in row["operations"]))
            text += f" · 승인 대기 {row['review_id']} · /skills pending"
        if row["error"]:
            text += " · " + row["error"]
        cli.emit("error" if row["error"] else "info", text)
        if state == "proposed" and getattr(cli, "optimizer_worker", None):
            cli.optimizer_worker.start()
    if cli.show_trace:
        info = [str(row[key]) for key in ("tool", "status", "action", "error_type") if row.get(key)]
        if row["event"] == "MemoryWrite":
            info.extend([row["target"], ", ".join(row["actions"])])
        if row.get("input_tokens") is not None:
            info.append(f"입력/출력 토큰 {row['input_tokens']}/{row['output_tokens']}")
        cli.emit("trace", " · ".join([f"[{row['event']}] 검토 {row['review_id']}", *info]))


def resolve(cli, action, identifier):
    worker = cli.finalizer.review
    db = cli.conversation.store.db
    store = worker.store
    proposal = store.list(db).get(identifier)
    if not proposal:
        raise ValueError("이 작업 폴더에 해당 대기 제안이 없습니다")

    def send(row, request):
        publish(cli, dict(row, review_id=identifier, parent_turn_id=proposal.turn_id,
                          session_id=proposal.session_id, purpose="proposal"))

    observer = TurnObserver(on_event=send)
    outcome = "failed"
    try:
        with observe_turn(observer):
            result = store.resolve(db, cli.agent.registry, identifier, proposal, action,
                                   lambda text: cli.emit("info", visible(text)))
        outcome = "ok"
        cli.emit("info", visible(result))
    finally:
        observer.emit("ProposalCommand", action=action, status=outcome)


def command(cli, line):
    try:
        words = line.split()
        if words == ["/review", "status"] and cli.finalizer:
            show_status(cli)
            return 0
        if not cli.finalizer or not cli.finalizer.review.store:
            raise ValueError("스킬 검토에는 신뢰한 --workspace와 skill_manage 권한이 필요합니다")
        worker = cli.finalizer.review
        if words[0] == "/refine":
            cli.finalizer.start(cli.conversation, line.removeprefix("/refine").strip(), manual=True)
        elif is_experiment(words):
            from ..evals.skill_evaluation import command as evaluate
            words = line.split(maxsplit=3)
            if len(words) not in (3, 4):
                raise ValueError("/skills evaluate|optimize ID [벤치폴더]")
            return evaluate(cli, *words[1:])
        elif words == ["/skills", "pending"]:
            rows = worker.store.list(cli.conversation.store.db)
            cli.emit("info", f"승인 대기 {len(rows)}건")
            for identifier, proposal in rows.items():
                cli.emit("info", visible(f"{identifier} · {proposal.summary()}"))
        elif len(words) == 3 and words[0] == "/skills" and words[1] in {"diff", "approve", "reject"}:
            resolve(cli, words[1], words[2])
        else:
            raise ValueError("/review status · /skills pending · /skills diff|approve|reject|evaluate|optimize ID")
    except (ValueError, OSError, InvalidToolArguments, SkillWriteError, sqlite3.Error) as error:
        cli.emit("error", visible(str(error)))
        return 1
    return 0
