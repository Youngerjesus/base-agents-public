"""스킬 목록과 같은 CLI에서 이력·수명 주기·통합 제안을 조회한다."""

import sqlite3
import time

from openai import OpenAIError
from ..agent.curator import Curator
from ..tools.skill_ledger import SkillLedger
from ..tools.skill_manager_batch import SkillWriteError
from ..tools.registry import InvalidToolArguments
from ..tools.skill_usage import usage
from .cli_modern_layout import visible
from .experience import store_for

FLAGS = {
    "pin": ("pinned", True),
    "unpin": ("pinned", False),
    "lock": ("locked", True),
    "unlock": ("locked", False),
}


def handles(words):
    return words[0] == "/curator" or (
        words[0] == "/skills"
        and len(words) > 1
        and words[1] in {*FLAGS, "history", "usage", "rollback", "archive", "restore"}
    )


def configure(cli, settings, evaluation, words):
    if store := store_for(cli):
        lib = cli.agent.registry.skills
        lib.ledger = SkillLedger(store.db, lib)
        cli.curator = Curator(lib.ledger, store, settings, evaluation["prices"])
        if words[:1] != ["/curator"] and "skill_manage" in lib.tools:
            for update in cli.curator.run(periodic=True):
                cli.emit("info", visible("스킬 점검 · " + update))


def report(curator):
    log = curator.log
    states = log.states()
    stats = usage(curator.store, curator.prices)
    lines = []
    for name in sorted(set(states) | {n for n, _ in stats} | log.lib.project_names):
        state = states.get(name, {})
        history = log.history(name)
        patches = sum(r["actions"].count("patch") for r in history)
        flags = " ".join(k for k in ("locked", "pinned") if state.get(k))
        lines.append(
            f"{name} · {state.get('status', 'active')} {flags} · 변경 {len(history)} · 패치 {patches}"
        )
        for (key, version), c in stats.items():
            if name != key:
                continue
            price = "미상" if c["unpriced"] else f"${c['usd']:.5f}"
            lines.append(
                f"  {version[:10]} · 열람 {c['views']} · 사용 {c['uses']} · 재사용 {c['tasks'] - 1} · "
                f"작업 {c['tasks']} · 성공 {c['success']} 실패 {c['failure']} 부분 {c['partial']} "
                f"미정 {c['unknown']} · {c['tokens']} 토큰 · 추정 {price} · 마지막 {c['last']:.0f}"
            )
    return "\n".join(lines) or "기록 없음"


def execute(cli, words):
    curator = getattr(cli, "curator", None)
    if not curator or "skill_manage" not in curator.log.lib.tools:
        raise ValueError("신뢰한 --workspace와 skill_manage 권한이 필요합니다")
    log = curator.log
    if words[0] == "/curator":
        if words[1:] == ["status"]:
            last, suggestion = curator.previous()
            return f"최근 점검 {last} · 제안 {suggestion or '없음'}\n" + report(curator)
        if words[1:] == ["consolidate"]:
            if cli.gate.policy.tools.get("skills_list", "allow") != "allow":
                raise ValueError("통합 제안에는 스킬 목록 조회 허용이 필요합니다")
            return "검토용 통합 제안 · " + curator.consolidate(cli)
        if words[1:] in (["dry-run"], ["run"]):
            return "\n".join(curator.run(dry=words[1] == "dry-run")) or "변경 없음"
        raise ValueError("/curator status | run | dry-run | consolidate")
    if words[1:] == ["usage"]:
        return report(curator)
    if len(words) != (4 if words[1] == "rollback" else 3):
        raise ValueError("/skills 동작 이름 [복구 버전]")
    action, name = words[1:3]
    if action == "history":
        return (
            "\n".join(
                f"v{r['version']} · {r['digest'][:10]} · {r['actor']} · {r['at']:.0f} · "
                f"{r['reason']} · {r['actions']} · 근거 {r['evidence']}"
                for r in log.history(name)
            )
            or "이력 없음"
        )
    if action == "rollback":
        log.rollback(cli.gate, name, int(words[3]))
    else:
        state = log.states().get(name, {})
        if name not in log.lib.project_names:
            raise ValueError("프로젝트 스킬을 찾을 수 없습니다")
        entry = log.lib.entries.get(name)
        if not state and (not entry or not entry.project):
            raise ValueError("사용할 수 없는 스킬입니다")
        fields = {} if state else dict(status="active", folder=str(entry.directory))
        if action in FLAGS:
            key, value = FLAGS[action]
            fields[key] = value
        elif state.get("locked"):
            raise ValueError("잠긴 스킬입니다")
        else:
            fields.update(status="active" if action == "restore" else "archived", activity=time.time())
        with log.db:
            log.set_state(name, **fields)
    log.lib.refresh()
    if name in log.lib.auto_load:
        cli.activate(cli.conversation, refresh=True)
    return f"{name} · {action} 완료"


def command(cli, words):
    try:
        cli.emit("info", visible(execute(cli, words)))
        return 0
    except (ValueError, OSError, InvalidToolArguments, SkillWriteError, sqlite3.Error, OpenAIError) as exc:
        cli.emit("error", visible(str(exc)))
        return 1
