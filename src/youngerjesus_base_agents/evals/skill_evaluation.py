"""승인 대기 변경의 A/B 평가. 실험 기록은 사용자의 작업 폴더 밖에 둔다."""

from dataclasses import asdict, replace
import json
from pathlib import Path
from time import monotonic
import tomllib
from uuid import uuid4

from ..approval.context import Decision
from ..approval.detection.patterns import inspect_command
from . import promptfoo
from .budget import Budget, BudgetStop
from .skill_benchmark import compare, digest, proposal_suite, skill_files, version
from .skill_trial import trial

# 018·019의 저장된 실행을 재검산하는 audit.py가 이 이름으로 실습 자료를 읽는다.
DEFAULT_SUITE = Path(__file__).resolve().parents[3] / "benchmarks/skills/change-verification"
OUTCOMES = {
    "cancelled": "취소", "tie": "통과 · 기존과 동률", "improved": "통과 · 표본 내 개선", "failed": "미통과",
    "inconclusive": "기준선 변동으로 판정 보류", "holdout_failed": "최종 시험 미통과",
    "holdout_inconclusive": "최종 시험 기준선 변동으로 판정 보류", "stagnant": "점수 정체",
    "no_change": "추가 변경 없음", "duplicate": "같은 후보 반복", "candidate_limit": "후보 수 한도",
    "call_limit": "모델 호출 한도", "cost_limit": "추정 비용 한도", "time_limit": "시간 한도",
}


def write(path, value):
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    staging.replace(path)


class Experiment:
    def __init__(self, cli, folder, identifier, proposal, batch, suites, config):
        self.cli, self.folder, self.config = cli, folder, config
        self.library = cli.agent.registry.skills
        self.suites = suites
        self.identifier = identifier
        self.proposal = proposal
        self.policy = replace(cli.gate.policy, mode="manual", tools=cli.gate.policy.tools | {"skill_manage": "deny"})
        self.baseline, self.initial = skill_files(self.library, batch)
        trial_limit = config["workspace"].get("max_model_calls", config["skill_evaluation"].get("max_calls_per_trial"))
        if type(trial_limit) is not int or trial_limit < 1:
            raise ValueError("평가 과제당 모델 호출 한도가 필요합니다")
        self.config = config | {"workspace": config["workspace"] | {"max_model_calls": trial_limit}}
        self.budget = Budget(cli.agent.model.client, config["skill_evaluation"], cli.model,
                             3 * len(suites["holdout"]) * trial_limit)
        self.report = dict(status="running", proposal=identifier, model=cli.model,
                           effort=config["workspace"].get("reasoning_effort"),
                           limits=self.budget.settings, baseline=version(self.baseline),
                           initial=version(self.initial), policy=asdict(self.policy),
                           benchmark=digest({k: [asdict(c) for c in v] for k, v in suites.items()}),
                           phases=[], ledger=self.budget.ledger)
        self.references = {}

    def save(self):
        self.report.update(duration_seconds=monotonic() - self.budget.started,
                           model_calls=len(self.budget.ledger), estimated_usd=self.budget.spent)
        write(self.folder / "summary.json", self.report)

    def check_source(self):
        store = self.cli.finalizer.review.store
        if store.list(self.cli.conversation.store.db).get(self.identifier) != self.proposal:
            raise ValueError("대기 제안 변경 또는 처리 완료")
        if skill_files(self.library, self.proposal.prepare(self.library)) != (self.baseline, self.initial):
            raise ValueError("평가 중 스킬 원본이 변경됐습니다")

    def evaluate(self, candidate, *, final=False, validation=False):
        if self.budget.final:
            raise ValueError("최종 시험은 한 번만 실행합니다")
        self.check_source()
        split = "holdout" if final else "validation" if validation else "development"
        self.budget.final = final
        reference = None if final else self.references.get(split)
        index = len(self.report["phases"]) + 1
        name = f"{index:02}-{split}"
        variants = {} if reference else {"baseline": self.baseline, "repeat": self.baseline}
        variants["candidate"] = candidate
        phase = dict(stage=name, version=version(candidate), status="running")
        self.report["phases"].append(phase)
        self.save()

        def execute(variant, case, folder):
            self.budget.purpose = f"{name}/{variant}/{case.id}"
            path = folder / f"{variant}-{case.id}.jsonl"
            result = trial(case, variants[variant], self.config, self.policy, self.budget, path)
            self.save()
            return result

        results = promptfoo.run(self.folder / name, variants, self.suites[split], execute, self.budget)
        self.budget.remaining()
        if reference:
            results = reference | results
        elif not final:
            self.references[split] = {k: results[k] for k in ("baseline", "repeat")}
        phase.update(compare(results), records=results)
        self.save()
        n = phase["count"]
        a, b, c = (phase["success"][v] for v in ("baseline", "repeat", "candidate"))
        label = "최종 시험" if final else "검증" if validation else "개발 평가"
        self.cli.emit("info", f"{label} {index} · 기존 {a}/{n} · 재실행 {b}/{n} · 후보 {c}/{n} · "
                      f"후퇴 {len(phase['regressions'])}건 · 변동 {len(phase['unstable'])}건")
        return phase

    def compare_once(self):
        dev = self.evaluate(self.initial)
        validation = self.evaluate(self.initial, validation=True) if "validation" in self.suites else None
        final = self.evaluate(self.initial, final=True)
        self.check_source()
        statuses = {dev["status"], final["status"]}
        if validation:
            statuses.add(validation["status"])
        for status in ("failed", "inconclusive", "improved", "tie"):
            if status in statuses:
                return status


def command(cli, action, identifier, suite=None, *, job=None):
    from .. import cli as entry

    if cli.conversation.store.scope.backend != "terminal":
        raise ValueError("스킬 평가에는 --terminal이 필요합니다")
    worker = cli.finalizer.review
    if not job:
        worker.cancel()
    proposal = worker.store.list(cli.conversation.store.db).get(identifier)
    if not proposal:
        raise ValueError("이 작업 폴더에 해당 대기 제안이 없습니다")
    if any(cli.gate.policy.tools.get(name) != "allow" for name in ("read_file", "skill_view", "terminal")):
        raise ValueError("평가에는 파일·스킬 읽기와 격리 명령 허용이 필요합니다")
    if cli.agent.model.client is None:
        raise ValueError("평가에는 OpenAI 모델이 필요합니다")
    config = tomllib.loads(entry.CONFIG.read_text(encoding="utf-8"))
    if "optimization" not in config:
        config["optimization"] = tomllib.loads(entry.DEFAULT_CONFIG.read_text(encoding="utf-8"))["optimization"]
    batch = proposal.prepare(cli.agent.registry.skills)
    from ..hermes_cli.benchmark import datasets
    names = {op["name"] for op in batch.operations}
    source = datasets(cli) if not suite and len(names) == 1 else None
    if source and (job or (source.directory(next(iter(names))) / "current.json").exists()):
        name, = names
        info, splits, meta = source.load(name, job.version if job else None)
        if any(meta[c.id]["family"] == digest(proposal.session_id)
               for split in ("validation","holdout") for c in splits[split]):
            raise ValueError("평가 보류 · 제안을 작성한 세션은 검증·최종 시험에 사용할 수 없습니다")
        if info["missing"]:
            raise ValueError("평가 보류 · 분할 부족 " + str(info["missing"]))
        if any(inspect_command(cmd,cli.gate.policy.deny)[0] != Decision.ALLOW
               for cases in splits.values() for c in cases for cmd in c.checks):
            raise ValueError("평가 보류 · 허용되지 않은 검사 명령")
        data = source.path(name, info["version"])
        suites = {"development": splits["train"], "holdout": splits["holdout"], "validation": splits["validation"]}
    else:
        if job or (getattr(cli,"optimizer",None)=="gepa" and action=="optimize"):
            raise ValueError("GEPA와 자동 평가에는 023의 세 분할이 필요합니다")
        data, suites = proposal_suite(entry.ROOT, batch, suite)
    base = worker.store.path.parent / "skill-evaluations"
    if base.is_symlink() or base.resolve().is_relative_to(cli.gate.state.root):
        raise ValueError("검증 기록은 작업 폴더 밖에 보관하세요")
    folder = base / uuid4().hex
    experiment = Experiment(cli, folder, identifier, proposal, batch, suites, config)
    experiment.job = job
    if job:
        experiment.budget.checkpoint = job.checkpoint
        job.attach(experiment)
    folder.mkdir(parents=True, mode=0o700)
    cli.emit("info", f"벤치마크 · {data}")
    cli.emit("info", f"유료 스킬 평가 · {cli.model} · 모델 최대 {experiment.budget.settings['max_model_calls']}회 · {folder}")
    experiment.report.update(action=action, suite=str(data))
    experiment.save()
    status = "error"
    try:
        if action == "optimize" and "validation" in suites:
            from .evolve_skill import evolve
            status = evolve(experiment,job.method if job else cli.optimizer,meta)
        elif action == "optimize":
            from .skill_optimizer import optimize
            status = optimize(experiment)
        else:
            status = experiment.compare_once()
    except BudgetStop as error:
        status = str(error)
    except KeyboardInterrupt:
        status = "interrupted"
        raise
    except Exception as error:
        experiment.report["error"] = type(error).__name__
        if isinstance(error, (OSError, ValueError)):
            raise
        raise ValueError(f"스킬 평가 오류 · {type(error).__name__}") from error
    finally:
        experiment.report["status"] = status
        if "validation" in suites:
            label = ("BUDGET_EXHAUSTED" if status in ("call_limit","cost_limit","time_limit") else
                     "FAILED" if status=="error" else "CANCELLED" if status in ("cancelled","interrupted") else
                     "REGRESSED" if any(p.get("regressions") for p in experiment.report["phases"]) else "INCONCLUSIVE")
            if status in ("error","cancelled","interrupted","time_limit","cost_limit","call_limit"):
                experiment.report["verdict"] = label
            else:
                experiment.report.setdefault("verdict",label)
        for phase in experiment.report["phases"]:
            if phase["status"] == "running":
                phase["status"] = status
        experiment.save()
    budget = experiment.budget
    cli.emit("info", f"스킬 평가 {OUTCOMES[status]} · 모델 {len(budget.ledger)}회 · 추정 ${budget.spent:.4f} · "
             f"결과 {folder / 'summary.json'}")
    if experiment.report.get("pending"):
        cli.emit("info", f"승인 대기 · /skills diff {identifier} · /skills approve {identifier}")
    elif action == "optimize":
        cli.emit("info", "채택한 후보가 없습니다. 기존 스킬과 원래 제안을 유지합니다.")
    return int(status not in ("improved", "tie"))
