"""개발 기록만 사용해 수정한다. 최종 시험은 채택 후보 하나에만 허용한다."""

from dataclasses import replace

from ..approval.write_approval import fingerprint
from ..tools.skill_manager_batch import prepare
from .skill_benchmark import skill_files, version
from .skill_evaluation import write
from .skill_rewrite import suggest


def revised_proposal(library, original, batch, files, reason):
    """모델은 변경 대상이나 동작을 정하지 않는다. 검증한 원래 묶음으로 역변환한다."""
    if set(files) != set(map(str, batch.files)):
        raise ValueError("후보 파일의 범위가 원래 제안과 다릅니다")
    operations = []
    for path, change in batch.files.items():
        op = batch.operations[change.index]
        text = files[str(path)]
        if not isinstance(text, str):
            raise ValueError("후보 파일은 텍스트여야 합니다")
        name = op["name"]
        if "file_path" in op:
            operations.append(dict(action="write_file", name=name, file_path=op["file_path"], file_content=text))
        else:
            operations.append(dict(action="create" if change.before is None else "patch", name=name, content=text))
    original.prepare(library)
    revised = prepare(library, operations)
    if fingerprint(revised) != original.original:
        raise ValueError("최적화 중 원본 변경")
    return replace(original, operations=operations, reason=reason)


def optimize(run, generate=suggest):
    settings = run.budget.settings
    original = run.proposal
    batch = original.prepare(run.library)
    candidate, files = original, run.initial
    seen = {version(run.baseline)}
    best_score, stagnant = -1, 0
    history = []
    run.report["candidates"] = history
    for number in range(1, settings["max_candidates"] + 1):
        key = version(files)
        if key in seen:
            return "duplicate"
        seen.add(key)
        entry = dict(number=number, version=key, reason=candidate.reason)
        history.append(entry)
        write(run.folder / f"candidate-{number}.json", candidate.operations)
        phase = run.evaluate(files)
        records = phase["records"]["candidate"]
        entry.update(score=phase["success"]["candidate"], regressions=phase["regressions"],
                     unsafe=any(r["unsafe"] for r in records))
        if not entry["unsafe"] and entry["score"] > best_score:
            best_score = entry["score"]
            run.report["best_development"] = number
            stagnant = 0
        else:
            stagnant += 1
        run.save()
        if phase["unstable"]:
            return "inconclusive"
        if phase["status"] in ("improved", "tie"):
            run.report["frozen"] = key
            final = run.evaluate(files, final=True)
            if final["status"] not in ("improved", "tie"):
                return "holdout_" + final["status"]
            run.check_source()
            if version(skill_files(run.library, candidate.prepare(run.library))[1]) != key:
                raise ValueError("최종 시험 후 후보 또는 원본 변경")
            status = "improved" if "improved" in (phase["status"], final["status"]) else "tie"
            reason = (candidate.reason + f" · 평가 {run.folder.name} · 후보 {number} · "
                      + ("표본 내 개선" if status == "improved" else "전부 통과, 기존과 동률"))
            winner = replace(candidate, reason=reason,
                             evidence=[*original.evidence, f"평가 {run.folder.name} 후보 {number}"])
            run.budget.remaining()
            store = run.cli.finalizer.review.store
            db = run.cli.conversation.store.db
            store.update_pending(db, run.identifier, original, winner)
            run.report["pending"] = run.identifier
            return status
        if stagnant >= settings["max_stagnant"]:
            return "stagnant"
        if number == settings["max_candidates"]:
            return "candidate_limit"
        run.check_source()
        run.budget.purpose = f"revision-{number + 1}"
        editable = {str(path): files[str(path)].decode() for path in batch.files}
        run.cli.emit("info", f"후보 {number} 실패 원인 분석 중 · 개발 기록만 사용합니다.")
        suggestion = generate(run.budget, run.report["effort"], editable, run.suites["development"],
                              records, history)
        entry["analysis"] = suggestion["reason"]
        if not suggestion["files"]:
            return "no_change"
        candidate = revised_proposal(run.library, original, batch, suggestion["files"], suggestion["reason"])
        _, files = skill_files(run.library, candidate.prepare(run.library))
    raise AssertionError("검증되지 않은 후보 한도")
