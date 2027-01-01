"""경험 조회는 로컬에서, 선택한 경험의 가설 생성만 유료로 실행한다."""

import json
import shlex
import sqlite3
import tomllib

from openai import OpenAIError
from ..agent.experience_replay import capture, replay, safe_text
from ..agent.trajectory import ExperienceStore, observations
from .cli_modern_layout import visible

USAGE = "/experience list | failures | search 검색어 | show ID | feedback ID 내용 | analyze ID | replay ID | begin 이름 파일... --check '검사' | end | cancel"


def store_for(cli):
    library = cli.agent.registry and cli.agent.registry.skills
    if (
        cli.conversation
        and library
        and library.trusted
        and cli.conversation.store.scope.backend in ("terminal", "workspace")
    ):
        return ExperienceStore(cli.conversation.store.db, str(library.root))
    return None


def inspect(cli, files, checks):
    from ..cli import CONFIG

    if not checks:
        return []
    if cli.conversation.store.scope.backend != "terminal":
        raise ValueError("검사에는 --terminal이 필요합니다")
    cfg = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
    return replay(files, checks, cli.gate.policy, cfg["terminal"])


def handle(cli, store, args):
    library = cli.agent.registry.skills
    if args and args[0] == "begin" and len(args) >= 2:
        if store.active():
            raise ValueError("열린 작업을 먼저 닫으세요")
        paths, checks = [], []
        it = iter(args[2:])
        for arg in it:
            if arg == "--check":
                checks.append(next(it, ""))
            else:
                paths.append(arg)
        files = capture(library, [p for p in paths if not p.startswith("+")])
        paths = [p.removeprefix("+") for p in paths]
        if len(set(paths)) != len(paths) or capture(library, paths, missing_ok=True) != files:
            raise ValueError("새로 만들 파일은 +경로, 기존 파일은 경로로 한 번씩 지정하세요")
        initial = inspect(cli, files, checks)
        return f"작업 시작 · {store.begin(args[1], files, paths, checks, initial)} · 초기 검사 {initial}"
    if args in (["end"], ["cancel"]):
        row = store.active()
        if not row:
            raise ValueError("열린 작업이 없습니다")
        cancel = args == ["cancel"]
        d = row["detail"]
        after = {} if cancel else capture(library, d["paths"], missing_ok=True)
        if not cancel:
            for check in d["checks"]:
                for name in shlex.split(check):
                    if (
                        name in d["before"]
                        and name.endswith((".sh", ".py"))
                        and after.get(name) != d["before"][name]
                    ):
                        raise ValueError("검사 파일이 변경됐습니다. 원래 파일을 복원하거나 작업을 취소하세요")
        tests = [] if cancel else inspect(cli, after, d["checks"])
        store.finish(row, after, tests, cancelled=cancel)
        return f"{row['id']} · {store.get(row['id'])['outcome']} · 결과 {tests}"
    if args in ([], ["list"], ["failures"]) or (args[0] == "search" and len(args) > 1):
        return (
            "\n".join(" · ".join(row) for row in store.recent(" ".join(args[1:]), args == ["failures"]))
            or "경험 없음"
        )
    if len(args) < 2:
        raise ValueError(USAGE)
    action, key, *rest = args
    row = store.get(key)
    d = row["detail"]
    if action == "feedback" and rest:
        note = " ".join(rest)
        if not note.strip() or not safe_text(note):
            raise ValueError("비밀 없는 교정 내용을 입력하세요")
        store.update(row, feedback=list(dict.fromkeys([*d.get("feedback", []), note])))
        return f"사용자 교정 기록 · {key}"
    if action == "show":
        return json.dumps(row, ensure_ascii=False, indent=2)
    if action == "replay":
        if row["state"] != "closed" or not d.get("checks"):
            raise ValueError("검사와 파일이 지정된 완료 작업만 재현할 수 있습니다")
        return json.dumps(
            {k: inspect(cli, d[k], d["checks"]) for k in ("before", "after")}, ensure_ascii=False
        )
    if action == "analyze":
        if row["state"] != "closed" or not row["turns"]:
            raise ValueError("종료된 경험이 필요합니다")
        model = cli.agent.model
        cli.emit("info", "유료 경험 분석 · 도구 이름, 상태, 스킬 이름과 종료 코드를 전송합니다.")
        from ..agent.transcript import auxiliary
        response = auxiliary(cli, "analyze",
            model=cli.model,
            reasoning={"effort": model.reasoning_effort},
            store=False,
            instructions="도구 순서와 검사 상태에서 실패 원인과 복구 방법의 가설을 한국어로 간결하게 작성해. "
            "관측으로 확인할 수 없는 것은 명시하고 작업 성공 판정은 바꾸지 마.",
            input=json.dumps(observations(row), ensure_ascii=False),
        )
        if response.status != "completed" or not response.output_text.strip():
            raise ValueError("경험 분석 미완료")
        store.update(row, hypothesis=response.output_text)
        return "모델 가설 · " + response.output_text
    raise ValueError(USAGE)


def command(cli, line):
    try:
        store = store_for(cli)
        if not store:
            raise ValueError("경험에는 신뢰한 --workspace와 스킬 읽기 권한이 필요합니다")
        cli.emit("info", visible(handle(cli, store, shlex.split(line)[1:])))
        return 0
    except (OSError, ValueError, sqlite3.Error, OpenAIError) as exc:
        cli.emit("error", type(exc).__name__ if isinstance(exc, OpenAIError) else str(exc))
        return 1
