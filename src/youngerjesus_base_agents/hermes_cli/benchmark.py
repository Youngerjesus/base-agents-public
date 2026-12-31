"""사용자가 고른 실습 기록 또는 별도 출제한 자료로 검증용 세트를 만든다."""

import json
from pathlib import Path
import shlex

from openai import OpenAIError
from ..evals.dataset_builder import Datasets, distribute, generate, golden
from .cli_modern_layout import visible
from .experience import inspect, store_for


def datasets(cli):
    if not cli.finalizer or not cli.finalizer.review.store:
        raise ValueError("신뢰한 작업 폴더가 필요합니다")
    store = cli.finalizer.review.store
    return Datasets(store.path.parent.resolve(), store.workspace, cli.near_duplicate)


def describe(info):
    return json.dumps(info, ensure_ascii=False) + (
        " · 자료 부족, 평가 보류" if info["missing"] else " · 분할 완료"
    )


def execute(cli, args):
    data = datasets(cli)
    if not args or args == ["list"]:
        if not data.base.exists():
            return "평가 세트 없음"
        return (
            "\n".join(
                describe(data.load(p.name)[0])
                for p in sorted(data.base.iterdir())
                if (p / "current.json").is_file()
            )
            or "평가 세트 없음"
        )
    usage = "/benchmark generate | import | inspect | stats | validate | versions 스킬 [인자]"
    if len(args) < 2:
        raise ValueError(usage)
    action, name, *rest = args
    folder = data.directory(name)

    def replay(files, checks):
        return inspect(cli, files, checks)

    if action == "generate":
        origin = "practice" if "--practice" in rest else "experience"
        variants = "--variants" in rest
        ids = list(dict.fromkeys(x for x in rest if x not in ("--practice", "--variants")))
        store = store_for(cli)
        if not ids:
            ids = [k for k, _, state, outcome in store.recent() if state == "closed" and outcome == "success"]
        cli.emit("info", f"유료 실습 문제 생성 · 최대 {len(ids)}회 · 선택한 질문과 경로, 도구 상태 전송")
        items = []
        for key in ids:
            row = store.get(key)
            try:
                items.extend(generate(cli, name, store, row, replay, origin, variants))
            except ValueError as exc:
                cli.emit("error", visible(f"{key} 제외 · {exc}"))
        info = data.publish(name, *distribute(items))
    elif action == "import" and rest and rest[1:] in ([], ["--practice"]):
        source = Path(rest[0]).expanduser().resolve()
        if source.is_relative_to(cli.gate.state.root):
            raise ValueError("독립 출제 자료는 작업 폴더 밖에서 지정하세요")
        info = data.publish(name, *golden(source, "practice" if rest[1:] else "golden"))
    elif action == "versions" and not rest:
        return "\n".join(p.name for p in sorted(folder.iterdir()) if p.is_dir())
    elif action in ("stats", "inspect", "validate") and len(rest) <= 1:
        info, suites, meta = data.load(name, *rest)
        if action == "inspect":
            return (
                describe(info)
                + "\n"
                + "\n".join(
                    f"{s} · {c.id} · {c.group} · {c.source} · {meta[c.id]['rubric']}"
                    for s, cases in suites.items()
                    for c in cases
                )
            )
        if action == "validate":
            for cases in suites.values():
                for case in cases:
                    item = meta[case.id]
                    if "positive" in item:
                        if not any(r["exit_code"] for r in replay(item["negative"], case.checks)) or any(
                            r["exit_code"] for r in replay(item["positive"], case.checks)
                        ):
                            raise ValueError("검사가 원본과 복구본을 구별하지 못합니다")
            if info["missing"]:
                raise ValueError("구조와 재현 검사 완료 · 분할 부족 " + str(info["missing"]))
    else:
        raise ValueError(usage)
    return describe(info) + "\n" + str(data.path(name, info["version"]))


def command(cli, line):
    try:
        cli.emit("info", visible(execute(cli, shlex.split(line)[1:])))
        return 0
    except (ValueError, OSError, KeyError, TypeError, OpenAIError) as exc:
        cli.emit("error", visible(str(exc)))
        return 1
